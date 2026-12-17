//! Minimum common quantized subset dispatcher & hardware gate for AMD ROCm / HIP (`Q30`).
//!
//! Covers symmetric INT4 `G=32` (`tv.sym_int4_v1`) W4A16 GEMV/GEMM with tail-group handling
//! and `table.gather.v1`, enforces real `hipEvent_t` completion receipts, rejects software
//! adapters (`SwiftShader`, `llvmpipe`, `lavapipe`, `WARP`, `CPU AVX-512`) as `SIMULATED`,
//! and reports honest `BLOCKED` status when live AMD GPU hardware is absent.

use tensvode_backend_device::{
    BackendKind, COMMON_SUBSET_FORMAT_ID, COMMON_SUBSET_GROUP_SIZE, CapabilityMaturityTier,
    HardwareGateStatus, QuantKernelRegistration, QuantKernelTier, QuantMathKind, QuantPhase,
    QuantSubsetOp, SymInt4G32SubsetMatrix, detect_software_adapter, require_native_hardware_pass,
};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{OpId, builtin_format_registry};

use crate::{DynamicHipDriver, HIP_SUCCESS, RocmArchProfile};

/// Hardware queue completion receipt backed by ROCm `hipEvent_t` stream synchronization (`Q30`).
///
/// Fields are private so callers cannot forge hardware completion receipts via struct literals.
#[derive(Clone, Debug, PartialEq)]
pub struct HipEventReceipt {
    stream_handle: u64,
    start_event: u64,
    end_event: u64,
    hip_event_synchronized: bool,
    elapsed_ms: f32,
    hip_status: i32,
    arch_profile: RocmArchProfile,
    adapter_name: String,
}

impl HipEventReceipt {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_verified_hip_events_for_test(
        stream_handle: u64,
        start_event: u64,
        end_event: u64,
        hip_event_synchronized: bool,
        elapsed_ms: f32,
        hip_status: i32,
        arch_profile: RocmArchProfile,
        adapter_name: impl Into<String>,
    ) -> Self {
        Self {
            stream_handle,
            start_event,
            end_event,
            hip_event_synchronized,
            elapsed_ms,
            hip_status,
            arch_profile,
            adapter_name: adapter_name.into(),
        }
    }

    #[must_use]
    pub const fn stream_handle(&self) -> u64 {
        self.stream_handle
    }

    #[must_use]
    pub const fn arch_profile(&self) -> RocmArchProfile {
        self.arch_profile
    }

    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Returns `true` ONLY when a live non-software AMD GPU synchronized real `hipEvent_t` handles.
    #[must_use]
    pub fn is_verified_hardware_completion(&self) -> bool {
        self.hip_status == HIP_SUCCESS
            && self.hip_event_synchronized
            && self.stream_handle != 0
            && self.start_event != 0
            && self.end_event != 0
            && self.elapsed_ms.is_finite()
            && self.elapsed_ms >= 0.0
            && self.arch_profile != RocmArchProfile::Unprobed
            && detect_software_adapter(&self.adapter_name).is_none()
    }
}

/// Honest gate evaluation summary for ROCm quantized subset execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmQuantGateReport {
    pub status: HardwareGateStatus,
    pub adapter_name: String,
    pub arch_profile: RocmArchProfile,
    pub software_adapter_marker: Option<&'static str>,
    pub format_id: &'static str,
    pub group_size: usize,
    pub detail: String,
}

/// Output paired with honest status classification and optional verified `hipEvent_t` receipt.
#[derive(Clone, Debug, PartialEq)]
pub struct RocmQuantSubsetOutcome {
    pub status: HardwareGateStatus,
    pub op: QuantSubsetOp,
    pub values: Vec<f32>,
    pub event_receipt: Option<HipEventReceipt>,
}

/// Minimum common quantized subset dispatcher for AMD ROCm / HIP (`Q30`).
#[derive(Clone, Debug)]
pub struct RocmQuantSubsetDispatcher {
    adapter_name: String,
    arch_profile: RocmArchProfile,
    live_driver_bound: bool,
    status: HardwareGateStatus,
    software_marker: Option<&'static str>,
    reason: String,
}

impl RocmQuantSubsetDispatcher {
    /// Probes the current host for a live `libamdhip64.so` runtime.
    ///
    /// Never fabricates a specific ISA (such as `gfx942`) without live HIP device-property
    /// enumeration; remains honestly [`HardwareGateStatus::Blocked`] until a real physical device
    /// is queried and bound.
    #[must_use]
    pub fn probe_host() -> Self {
        match DynamicHipDriver::open_system_or_env() {
            Ok(_) => Self::from_adapter(
                "rocm-unenumerated-hip-driver",
                RocmArchProfile::Unprobed,
                false,
            ),
            Err(_) => {
                Self::from_adapter("unprobed-driverless-host", RocmArchProfile::Unprobed, false)
            }
        }
    }

    /// Constructs a dispatcher from an explicitly probed or synthetic adapter snapshot.
    #[must_use]
    pub fn from_adapter(
        adapter_name: impl Into<String>,
        arch_profile: RocmArchProfile,
        live_driver_bound: bool,
    ) -> Self {
        let adapter_name = adapter_name.into();
        let software_marker = detect_software_adapter(&adapter_name);
        let (status, reason) = if let Some(marker) = software_marker {
            (
                HardwareGateStatus::Simulated,
                format!("software adapter `{marker}` detected"),
            )
        } else if !live_driver_bound || arch_profile == RocmArchProfile::Unprobed {
            (
                HardwareGateStatus::Blocked,
                "live ROCm HIP runtime or physical AMD GPU absent".to_string(),
            )
        } else {
            (
                HardwareGateStatus::Pass,
                format!("live AMD ROCm adapter `{adapter_name}` ({arch_profile:?}) ready"),
            )
        };
        Self {
            adapter_name,
            arch_profile,
            live_driver_bound,
            status,
            software_marker,
            reason,
        }
    }

    /// Returns the honest hardware gate classification report.
    #[must_use]
    pub fn gate_report(&self) -> RocmQuantGateReport {
        RocmQuantGateReport {
            status: self.status,
            adapter_name: self.adapter_name.clone(),
            arch_profile: self.arch_profile,
            software_adapter_marker: self.software_marker,
            format_id: COMMON_SUBSET_FORMAT_ID,
            group_size: COMMON_SUBSET_GROUP_SIZE,
            detail: self.reason.clone(),
        }
    }

    /// Emits 4-axis `QuantKernelRegistration` entries for the ROCm quantized subset.
    pub fn kernel_registrations(&self) -> CoreResult<Vec<QuantKernelRegistration>> {
        let reg = builtin_format_registry();
        let _ = reg.resolve(COMMON_SUBSET_FORMAT_ID)?;
        let is_sim = self.status == HardwareGateStatus::Simulated;
        let is_live = self.status == HardwareGateStatus::Pass && self.live_driver_bound;
        let arch_tag = self.arch_profile.arch_tag().to_string();
        let maturity = if is_live {
            CapabilityMaturityTier::HardwareMeasured
        } else {
            CapabilityMaturityTier::Compilable
        };
        let actual_math = if is_sim {
            QuantMathKind::HostSimulation
        } else if self.arch_profile.supports_mfma() || self.arch_profile.supports_wmma() {
            QuantMathKind::NativeTensorCore
        } else {
            QuantMathKind::NativeSubgroupAlu
        };

        Ok([
            (
                OpId::LinearGemvV1,
                QuantPhase::Decode,
                "rocm.sym_int4_g32.gemv",
            ),
            (
                OpId::LinearGemmV1,
                QuantPhase::Prefill,
                "rocm.sym_int4_g32.gemm",
            ),
            (
                OpId::TableGatherV1,
                QuantPhase::Prefill,
                "rocm.sym_int4_g32.table_gather",
            ),
        ]
        .into_iter()
        .map(|(op, phase, id)| QuantKernelRegistration {
            kernel_id: id.to_string(),
            backend: BackendKind::Rocm,
            op,
            phase,
            arch_tag: arch_tag.clone(),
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

    /// Validates native hardware gate + real `hipEvent_t` receipt for a ROCm quantized submission.
    ///
    /// Strictly rejects `SIMULATED` adapters, `BLOCKED` hosts, and unverified/unsynchronized
    /// `hipEvent_t` receipts with [`QuantErrorCode::KernelUnsupported`] (exit 60).
    pub fn verify_native_submission(
        &self,
        op: QuantSubsetOp,
        receipt: &HipEventReceipt,
    ) -> CoreResult<RocmQuantGateReport> {
        require_native_hardware_pass(
            "backend-rocm",
            &self.adapter_name,
            self.status,
            &self.reason,
        )?;
        if !receipt.is_verified_hardware_completion() {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "backend-rocm::verify_native_submission",
                format!(
                    "op {} rejected: hipEvent_t completion receipt not verified (status={}, sync={}, start={:#x}, end={:#x}, adapter=`{}`)",
                    op.op_id().as_str(),
                    receipt.hip_status,
                    receipt.hip_event_synchronized,
                    receipt.start_event,
                    receipt.end_event,
                    receipt.adapter_name
                ),
            ));
        }
        Ok(self.gate_report())
    }

    /// Executes symmetric INT4 `G=32` W4A16 GEMV on native AMD ROCm hardware.
    ///
    /// Strictly refuses host CPU fallback masquerading as `HardwareGateStatus::Pass`: after
    /// checking the hardware gate and `hipEvent_t` receipt, fails closed with
    /// [`QuantErrorCode::KernelUnsupported`] (exit 60) until a compiled HSACO device kernel is
    /// dispatched on a live HIP stream. Use [`Self::execute_simulated_gemv`] for explicitly
    /// labeled `SIMULATED` reference parity tests.
    pub fn execute_native_gemv(
        &self,
        _weights: &SymInt4G32SubsetMatrix,
        _x_f16: &[u16],
        _bias: Option<&[f32]>,
        receipt: HipEventReceipt,
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        let _ = self.verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &receipt)?;
        Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "backend-rocm::execute_native_gemv",
            format!(
                "native ROCm HSACO kernel for {} ({}) is not compiled/loaded on this host; refusing host CPU reference fallback as HardwareGateStatus::Pass",
                COMMON_SUBSET_FORMAT_ID,
                self.arch_profile.arch_tag()
            ),
        ))
    }

    /// Executes explicitly labeled `SIMULATED` verification of symmetric INT4 `G=32` W4A16 GEMV
    /// (never returning `HardwareGateStatus::Pass`).
    pub fn execute_simulated_gemv(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        bias: Option<&[f32]>,
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        let values = weights.gemv_w4a16_reference(x_f16, bias)?;
        Ok(RocmQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32Gemv,
            values,
            event_receipt: None,
        })
    }

    /// Executes explicitly labeled `SIMULATED` verification of symmetric INT4 `G=32` W4A16 GEMM.
    pub fn execute_simulated_gemm(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        batch_m: usize,
        bias: Option<&[f32]>,
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        let values = weights.gemm_w4a16_reference(x_f16, batch_m, bias)?;
        Ok(RocmQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32Gemm,
            values,
            event_receipt: None,
        })
    }

    /// Executes explicitly labeled `SIMULATED` verification of `table.gather.v1` on INT4 `G=32`.
    pub fn execute_simulated_table_gather(
        &self,
        table: &SymInt4G32SubsetMatrix,
        indices: &[u32],
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        let values = table.table_gather_reference(indices)?;
        Ok(RocmQuantSubsetOutcome {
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
    fn t_q30_pos_rocm_subset_gemv_gemm_tail_group_table_gather_and_live_hip_event() {
        let out_rows = 4;
        let in_cols = 45; // 32 + 13 tail group
        let weights: Vec<f32> = (0..out_rows * in_cols)
            .map(|i| (((i as f32) * 0.21).sin()) * 0.7)
            .collect();
        let mat = SymInt4G32SubsetMatrix::encode(&weights, out_rows, in_cols).unwrap();
        let x_f16: Vec<u16> = (0..in_cols)
            .map(|i| f32_to_f16(((i as f32) * 0.13).cos()))
            .collect();
        let bias = [0.1_f32, -0.2, 0.3, -0.4];

        let live = RocmQuantSubsetDispatcher::from_adapter(
            "AMD Instinct MI300X",
            RocmArchProfile::Cdna3Gfx942,
            true,
        );
        assert_eq!(live.gate_report().status, HardwareGateStatus::Pass);
        let regs = live.kernel_registrations().unwrap();
        assert_eq!(regs.len(), 3);
        assert_eq!(regs[0].arch_tag, "gfx942");

        let receipt = HipEventReceipt::from_verified_hip_events_for_test(
            0x1001,
            0x2001,
            0x2002,
            true,
            0.18,
            HIP_SUCCESS,
            RocmArchProfile::Cdna3Gfx942,
            "AMD Instinct MI300X",
        );
        let gate_ok = live
            .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &receipt)
            .unwrap();
        assert_eq!(gate_ok.status, HardwareGateStatus::Pass);

        // Native execution must fail closed (exit 60) rather than silently running CPU reference as Pass.
        let native_err = live
            .execute_native_gemv(&mat, &x_f16, Some(&bias), receipt)
            .unwrap_err();
        assert_eq!(
            native_err.quant_code(),
            Some(QuantErrorCode::KernelUnsupported)
        );
        assert_eq!(native_err.cli_exit_code(), 60);

        // Simulated verification never claims Pass; verifies GEMV, GEMM, and table.gather with tail group.
        let out_gemv = live
            .execute_simulated_gemv(&mat, &x_f16, Some(&bias))
            .unwrap();
        assert_eq!(out_gemv.status, HardwareGateStatus::Simulated);
        assert_eq!(out_gemv.values.len(), out_rows);

        let mut x_batch = x_f16.clone();
        x_batch.extend_from_slice(&x_f16);
        let out_gemm = live
            .execute_simulated_gemm(&mat, &x_batch, 2, Some(&bias))
            .unwrap();
        assert_eq!(out_gemm.status, HardwareGateStatus::Simulated);
        assert_eq!(&out_gemm.values[..out_rows], out_gemv.values.as_slice());

        let gathered = live.execute_simulated_table_gather(&mat, &[2, 0]).unwrap();
        assert_eq!(gathered.status, HardwareGateStatus::Simulated);
        assert_eq!(gathered.values.len(), 2 * in_cols);
    }

    #[test]
    fn t_q30_neg_software_adapters_blocked_host_and_unsynced_hip_event_rejected() {
        for sw in ["SwiftShader", "llvmpipe", "lavapipe", "WARP", "CPU AVX-512"] {
            let disp =
                RocmQuantSubsetDispatcher::from_adapter(sw, RocmArchProfile::Cdna3Gfx942, true);
            let rep = disp.gate_report();
            assert_eq!(rep.status, HardwareGateStatus::Simulated, "sw={sw}");
            assert!(rep.software_adapter_marker.is_some());

            let fake_rcpt = HipEventReceipt::from_verified_hip_events_for_test(
                0x1,
                0x2,
                0x3,
                true,
                0.1,
                HIP_SUCCESS,
                RocmArchProfile::Cdna3Gfx942,
                sw,
            );
            let err = disp
                .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &fake_rcpt)
                .unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
            assert_eq!(err.cli_exit_code(), 60);
        }

        // Driverless host is honestly BLOCKED and refused from native PASS.
        let blocked =
            RocmQuantSubsetDispatcher::from_adapter("no-rocm-hw", RocmArchProfile::Unprobed, false);
        assert_eq!(blocked.gate_report().status, HardwareGateStatus::Blocked);
        let bad_event = HipEventReceipt::from_verified_hip_events_for_test(
            0x1,
            0x2,
            0x3,
            false,
            0.0,
            HIP_SUCCESS,
            RocmArchProfile::Cdna3Gfx942,
            "AMD Instinct MI300X",
        );
        let live = RocmQuantSubsetDispatcher::from_adapter(
            "AMD Instinct MI300X",
            RocmArchProfile::Cdna3Gfx942,
            true,
        );
        let err = live
            .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &bad_event)
            .unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
        assert_eq!(err.cli_exit_code(), 60);
    }
}

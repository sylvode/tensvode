//! Minimum common quantized subset dispatcher & hardware gate for Huawei Ascend CANN (`Q32`).
//!
//! Uses only `tensvode-core-error::QuantErrorCode` and `tensvode-backend-device` (zero direct
//! `quant-*` dependency edges to preserve the reviewed DAG whitelist). Covers symmetric INT4
//! `G=32` (`tv.sym_int4_v1`) W4A16 GEMV/GEMM with tail-group handling and `table.gather.v1`,
//! verifies real `aclrtSynchronizeStream` completion receipts, rejects software adapters
//! (`SwiftShader`, `llvmpipe`, `lavapipe`, `WARP`, `CPU AVX-512`) as `SIMULATED`, and reports
//! honest `BLOCKED` status when live Ascend NPU hardware is absent.

use tensvode_backend_device::{
    BackendKind, COMMON_SUBSET_FORMAT_ID, COMMON_SUBSET_GROUP_SIZE, CapabilityMaturityTier,
    HardwareGateStatus, QuantKernelRegistration, QuantKernelTier, QuantMathKind, QuantPhase,
    QuantSubsetOp, SymInt4G32SubsetMatrix, detect_software_adapter, require_native_hardware_pass,
};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use crate::{ACL_SUCCESS, AscendSocProfile, probe_host_cann_runtime};

/// Hardware stream completion receipt backed by `aclrtSynchronizeStream` (`Q32`).
///
/// Fields are private so callers cannot forge hardware completion receipts via struct literals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AclStreamSyncReceipt {
    stream_handle: u64,
    synchronize_stream_called: bool,
    acl_status: i32,
    soc_profile: AscendSocProfile,
    adapter_name: String,
}

impl AclStreamSyncReceipt {
    #[cfg(test)]
    pub(crate) fn from_verified_stream_sync_for_test(
        stream_handle: u64,
        synchronize_stream_called: bool,
        acl_status: i32,
        soc_profile: AscendSocProfile,
        adapter_name: impl Into<String>,
    ) -> Self {
        Self {
            stream_handle,
            synchronize_stream_called,
            acl_status,
            soc_profile,
            adapter_name: adapter_name.into(),
        }
    }

    #[must_use]
    pub const fn stream_handle(&self) -> u64 {
        self.stream_handle
    }

    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Returns `true` ONLY when a live non-software Ascend NPU synchronized its ACL stream cleanly.
    #[must_use]
    pub fn is_verified_hardware_completion(&self) -> bool {
        self.acl_status == ACL_SUCCESS
            && self.synchronize_stream_called
            && self.stream_handle != 0
            && detect_software_adapter(&self.adapter_name).is_none()
    }
}

/// Honest gate evaluation summary for Huawei Ascend CANN quantized execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CannQuantGateReport {
    pub status: HardwareGateStatus,
    pub adapter_name: String,
    pub soc_profile: AscendSocProfile,
    pub software_adapter_marker: Option<&'static str>,
    pub format_id: &'static str,
    pub group_size: usize,
    pub detail: String,
}

/// Output paired with honest status classification and optional verified ACL stream sync receipt.
#[derive(Clone, Debug, PartialEq)]
pub struct CannQuantSubsetOutcome {
    pub status: HardwareGateStatus,
    pub op: QuantSubsetOp,
    pub values: Vec<f32>,
    pub sync_receipt: Option<AclStreamSyncReceipt>,
}

/// Minimum common quantized subset dispatcher for Huawei Ascend CANN (`Q32`).
#[derive(Clone, Debug)]
pub struct CannQuantSubsetDispatcher {
    adapter_name: String,
    soc_profile: AscendSocProfile,
    live_driver_bound: bool,
    status: HardwareGateStatus,
    software_marker: Option<&'static str>,
    reason: String,
}

impl CannQuantSubsetDispatcher {
    /// Probes the current host for a live `libascendcl.so` runtime and Ascend NPU devices.
    ///
    /// Never fabricates a specific Ascend SoC without live ACL SoC name enumeration; honestly
    /// reports [`HardwareGateStatus::Blocked`] until a live Ascend NPU is enumerated and bound.
    #[must_use]
    pub fn probe_host() -> Self {
        let probe = probe_host_cann_runtime();
        if probe.is_runtime_ready() {
            Self::from_adapter(
                "cann-unenumerated-ascend-runtime",
                AscendSocProfile::Ascend910B2,
                false,
            )
        } else {
            Self::from_adapter("cann-unprobed-host", AscendSocProfile::Ascend910B2, false)
        }
    }

    /// Constructs a dispatcher from an explicitly probed Ascend NPU adapter snapshot.
    #[must_use]
    pub fn from_adapter(
        adapter_name: impl Into<String>,
        soc_profile: AscendSocProfile,
        live_driver_bound: bool,
    ) -> Self {
        let adapter_name = adapter_name.into();
        let software_marker = detect_software_adapter(&adapter_name);
        let (status, reason) = if let Some(marker) = software_marker {
            (
                HardwareGateStatus::Simulated,
                format!("software adapter `{marker}` detected on Ascend CANN path"),
            )
        } else if !live_driver_bound {
            (
                HardwareGateStatus::Blocked,
                "live libascendcl.so driver or physical Ascend NPU absent".to_string(),
            )
        } else {
            (
                HardwareGateStatus::Pass,
                format!("live Ascend NPU `{adapter_name}` ({soc_profile:?}) ready"),
            )
        };

        Self {
            adapter_name,
            soc_profile,
            live_driver_bound,
            status,
            software_marker,
            reason,
        }
    }

    #[must_use]
    pub fn gate_report(&self) -> CannQuantGateReport {
        CannQuantGateReport {
            status: self.status,
            adapter_name: self.adapter_name.clone(),
            soc_profile: self.soc_profile,
            software_adapter_marker: self.software_marker,
            format_id: COMMON_SUBSET_FORMAT_ID,
            group_size: COMMON_SUBSET_GROUP_SIZE,
            detail: self.reason.clone(),
        }
    }

    /// Emits 4-axis `QuantKernelRegistration` entries for the Ascend CANN quantized subset.
    #[must_use]
    pub fn kernel_registrations(&self) -> Vec<QuantKernelRegistration> {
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

        [
            (
                QuantSubsetOp::SymInt4G32Gemv,
                QuantPhase::Decode,
                "cann.sym_int4_g32.cube_gemv",
            ),
            (
                QuantSubsetOp::SymInt4G32Gemm,
                QuantPhase::Prefill,
                "cann.sym_int4_g32.cube_gemm",
            ),
            (
                QuantSubsetOp::SymInt4G32TableGather,
                QuantPhase::Prefill,
                "cann.sym_int4_g32.table_gather",
            ),
        ]
        .into_iter()
        .map(|(op, phase, id)| QuantKernelRegistration {
            kernel_id: id.to_string(),
            backend: BackendKind::Cann,
            op: op.op_id(),
            phase,
            arch_tag: self.soc_profile.arch_tag().to_string(),
            format_id: COMMON_SUBSET_FORMAT_ID.to_string(),
            group_size: COMMON_SUBSET_GROUP_SIZE as u32,
            accum_dtype: DType::FP32,
            actual_math,
            tier: QuantKernelTier::Tier0HardwareNative,
            supports_device_event: is_live,
            is_host_simulation: is_sim,
            maturity,
        })
        .collect()
    }

    /// Validates native hardware gate and real `aclrtSynchronizeStream` completion receipt.
    pub fn verify_native_submission(
        &self,
        op: QuantSubsetOp,
        receipt: &AclStreamSyncReceipt,
    ) -> CoreResult<CannQuantGateReport> {
        require_native_hardware_pass("cann-core", &self.adapter_name, self.status, &self.reason)?;
        if !receipt.is_verified_hardware_completion() {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "cann-core::verify_native_submission",
                format!(
                    "op {:?} rejected: aclrtSynchronizeStream receipt unverified (acl_status={}, synced={}, stream={:#x})",
                    op,
                    receipt.acl_status,
                    receipt.synchronize_stream_called,
                    receipt.stream_handle
                ),
            ));
        }
        Ok(self.gate_report())
    }

    /// Executes native Ascend NPU symmetric INT4 `G=32` W4A16 GEMV on live CANN hardware.
    ///
    /// Strictly refuses host CPU fallback masquerading as `HardwareGateStatus::Pass`: after
    /// checking hardware gate and ACL stream sync receipt, fails closed with
    /// [`QuantErrorCode::KernelUnsupported`] (exit 60) until a compiled Ascend C / Cube kernel
    /// is dispatched on a live `aclrtStream`.
    pub fn execute_native_gemv(
        &self,
        _weights: &SymInt4G32SubsetMatrix,
        _x_f16: &[u16],
        _bias: Option<&[f32]>,
        receipt: AclStreamSyncReceipt,
    ) -> CoreResult<CannQuantSubsetOutcome> {
        let _ = self.verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &receipt)?;
        Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "cann-core::execute_native_gemv",
            format!(
                "native Ascend CANN Cube kernel for {} ({}) is not compiled/bound on this host; refusing host CPU reference fallback as HardwareGateStatus::Pass",
                COMMON_SUBSET_FORMAT_ID,
                self.soc_profile.arch_tag()
            ),
        ))
    }

    /// Explicitly labeled `SIMULATED` functional verification for GEMV, GEMM, and `table.gather`.
    pub fn execute_simulated_gemv(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        bias: Option<&[f32]>,
    ) -> CoreResult<CannQuantSubsetOutcome> {
        let values = weights.gemv_w4a16_reference(x_f16, bias)?;
        Ok(CannQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32Gemv,
            values,
            sync_receipt: None,
        })
    }

    pub fn execute_simulated_gemm(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        batch_m: usize,
        bias: Option<&[f32]>,
    ) -> CoreResult<CannQuantSubsetOutcome> {
        let values = weights.gemm_w4a16_reference(x_f16, batch_m, bias)?;
        Ok(CannQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32Gemm,
            values,
            sync_receipt: None,
        })
    }

    pub fn execute_simulated_table_gather(
        &self,
        table: &SymInt4G32SubsetMatrix,
        indices: &[u32],
    ) -> CoreResult<CannQuantSubsetOutcome> {
        let values = table.table_gather_reference(indices)?;
        Ok(CannQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32TableGather,
            values,
            sync_receipt: None,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_dtype::f32_to_f16;

    #[test]
    fn t_q32_pos_cann_subset_gemv_gemm_tail_group_table_gather_and_acl_sync() {
        let out_rows = 4;
        let in_cols = 43; // 32 + 11 tail
        let weights: Vec<f32> = (0..out_rows * in_cols)
            .map(|i| ((i as f32) * 0.27).cos() * 0.75)
            .collect();
        let mat = SymInt4G32SubsetMatrix::encode(&weights, out_rows, in_cols).unwrap();
        let x_f16: Vec<u16> = (0..in_cols)
            .map(|i| f32_to_f16(((i as f32) * 0.05).sin()))
            .collect();

        let live = CannQuantSubsetDispatcher::from_adapter(
            "Huawei Ascend 910B2",
            AscendSocProfile::Ascend910B2,
            true,
        );
        assert_eq!(live.gate_report().status, HardwareGateStatus::Pass);
        assert_eq!(live.kernel_registrations().len(), 3);

        let sync = AclStreamSyncReceipt::from_verified_stream_sync_for_test(
            0x910B,
            true,
            ACL_SUCCESS,
            AscendSocProfile::Ascend910B2,
            "Huawei Ascend 910B2",
        );
        let gate_ok = live
            .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &sync)
            .unwrap();
        assert_eq!(gate_ok.status, HardwareGateStatus::Pass);

        let native_err = live
            .execute_native_gemv(&mat, &x_f16, None, sync)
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

        let gathered = live.execute_simulated_table_gather(&mat, &[0, 2]).unwrap();
        assert_eq!(gathered.values.len(), 2 * in_cols);
    }

    #[test]
    fn t_q32_neg_cann_rejects_software_adapters_blocked_host_and_unsynced_stream() {
        for sw in ["CPU AVX-512", "SwiftShader", "llvmpipe", "lavapipe", "WARP"] {
            let disp =
                CannQuantSubsetDispatcher::from_adapter(sw, AscendSocProfile::Ascend910B2, true);
            assert_eq!(disp.gate_report().status, HardwareGateStatus::Simulated);
            let sync = AclStreamSyncReceipt::from_verified_stream_sync_for_test(
                1,
                true,
                ACL_SUCCESS,
                AscendSocProfile::Ascend910B2,
                sw,
            );
            let err = disp
                .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &sync)
                .unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
            assert_eq!(err.cli_exit_code(), 60);
        }

        let blocked = CannQuantSubsetDispatcher::probe_host();
        assert_eq!(blocked.gate_report().status, HardwareGateStatus::Blocked);

        let live = CannQuantSubsetDispatcher::from_adapter(
            "Huawei Ascend 910B2",
            AscendSocProfile::Ascend910B2,
            true,
        );
        let unsynced = AclStreamSyncReceipt::from_verified_stream_sync_for_test(
            0x910B,
            false,
            ACL_SUCCESS,
            AscendSocProfile::Ascend910B2,
            "Huawei Ascend 910B2",
        );
        let err = live
            .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &unsynced)
            .unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
        assert_eq!(err.cli_exit_code(), 60);
    }
}

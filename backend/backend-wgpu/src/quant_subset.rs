//! Minimum common quantized subset dispatcher & hardware gate for WebGPU / WGSL (`Q31`).
//!
//! Covers symmetric INT4 `G=32` (`tv.sym_int4_v1`) W4A16 GEMV/GEMM with tail-group handling
//! and `table.gather.v1`, enforces `WgpuDeviceLimits` storage buffer ceilings, verifies real
//! `wgpu` `on_submitted_work_done` callback receipts, rejects fallback/software adapters
//! (`SwiftShader`, `llvmpipe`, `lavapipe`, `WARP`, `CPU AVX-512`) as `SIMULATED`, and reports
//! honest `BLOCKED` status in zero-SDK mode when live hardware is absent.

use tensvode_backend_device::{
    BackendKind, COMMON_SUBSET_FORMAT_ID, COMMON_SUBSET_GROUP_SIZE, CapabilityMaturityTier,
    HardwareGateStatus, QuantKernelRegistration, QuantKernelTier, QuantMathKind, QuantPhase,
    QuantSubsetOp, SymInt4G32SubsetMatrix, detect_software_adapter, require_native_hardware_pass,
};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{OpId, builtin_format_registry};

use crate::WgpuDeviceLimits;

/// Hardware queue completion receipt backed by `wgpu` `on_submitted_work_done` callback (`Q31`).
///
/// Fields are private so callers cannot forge hardware completion receipts via struct literals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WgpuQueueCallbackReceipt {
    queue_id: u64,
    submission_index: u64,
    on_submitted_work_done_invoked: bool,
    callback_status_ok: bool,
    adapter_name: String,
    is_fallback_adapter: bool,
}

impl WgpuQueueCallbackReceipt {
    #[cfg(test)]
    pub(crate) fn from_verified_callback_for_test(
        queue_id: u64,
        submission_index: u64,
        on_submitted_work_done_invoked: bool,
        callback_status_ok: bool,
        adapter_name: impl Into<String>,
        is_fallback_adapter: bool,
    ) -> Self {
        Self {
            queue_id,
            submission_index,
            on_submitted_work_done_invoked,
            callback_status_ok,
            adapter_name: adapter_name.into(),
            is_fallback_adapter,
        }
    }

    #[must_use]
    pub const fn submission_index(&self) -> u64 {
        self.submission_index
    }

    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Returns `true` ONLY when a live non-fallback GPU adapter invoked its queue completion callback cleanly.
    #[must_use]
    pub fn is_verified_hardware_completion(&self) -> bool {
        self.queue_id != 0
            && self.submission_index != 0
            && self.on_submitted_work_done_invoked
            && self.callback_status_ok
            && !self.is_fallback_adapter
            && detect_software_adapter(&self.adapter_name).is_none()
    }
}

/// Honest gate evaluation summary for WebGPU WGSL quantized execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WgpuQuantGateReport {
    pub status: HardwareGateStatus,
    pub adapter_name: String,
    pub is_fallback_adapter: bool,
    pub software_adapter_marker: Option<&'static str>,
    pub limits: WgpuDeviceLimits,
    pub format_id: &'static str,
    pub group_size: usize,
    pub detail: String,
}

/// Output paired with honest gate classification and optional verified `wgpu` callback receipt.
#[derive(Clone, Debug, PartialEq)]
pub struct WgpuQuantSubsetOutcome {
    pub status: HardwareGateStatus,
    pub op: QuantSubsetOp,
    pub values: Vec<f32>,
    pub callback_receipt: Option<WgpuQueueCallbackReceipt>,
}

/// Minimum common quantized subset dispatcher for WebGPU / WGSL (`Q31`).
#[derive(Clone, Debug)]
pub struct WgpuQuantSubsetDispatcher {
    adapter_name: String,
    is_fallback_adapter: bool,
    limits: WgpuDeviceLimits,
    live_adapter_bound: bool,
    status: HardwareGateStatus,
    software_marker: Option<&'static str>,
    reason: String,
}

impl WgpuQuantSubsetDispatcher {
    /// Zero-SDK host probe: honestly classifies as [`HardwareGateStatus::Blocked`] when no
    /// live Dawn/wgpu GPU adapter is bound.
    #[must_use]
    pub fn probe_host() -> Self {
        Self::from_adapter(
            "wgpu-zero-sdk-unprobed",
            false,
            WgpuDeviceLimits::default(),
            false,
        )
    }

    /// Constructs a dispatcher from an explicitly probed WebGPU adapter snapshot.
    #[must_use]
    pub fn from_adapter(
        adapter_name: impl Into<String>,
        is_fallback_adapter: bool,
        limits: WgpuDeviceLimits,
        live_adapter_bound: bool,
    ) -> Self {
        let adapter_name = adapter_name.into();
        let software_marker = detect_software_adapter(&adapter_name).or(if is_fallback_adapter {
            Some("wgpu-fallback-adapter")
        } else {
            None
        });
        let (status, reason) = if let Some(marker) = software_marker {
            (
                HardwareGateStatus::Simulated,
                format!("WebGPU software/fallback adapter `{marker}` detected"),
            )
        } else if !live_adapter_bound {
            (
                HardwareGateStatus::Blocked,
                "live WebGPU/Dawn hardware adapter absent in zero-SDK mode".to_string(),
            )
        } else {
            (
                HardwareGateStatus::Pass,
                format!("live WebGPU hardware adapter `{adapter_name}` ready"),
            )
        };

        Self {
            adapter_name,
            is_fallback_adapter,
            limits,
            live_adapter_bound,
            status,
            software_marker,
            reason,
        }
    }

    #[must_use]
    pub fn gate_report(&self) -> WgpuQuantGateReport {
        WgpuQuantGateReport {
            status: self.status,
            adapter_name: self.adapter_name.clone(),
            is_fallback_adapter: self.is_fallback_adapter,
            software_adapter_marker: self.software_marker,
            limits: self.limits,
            format_id: COMMON_SUBSET_FORMAT_ID,
            group_size: COMMON_SUBSET_GROUP_SIZE,
            detail: self.reason.clone(),
        }
    }

    /// Checks that a quantized buffer fits within WebGPU `max_storage_buffer_binding_size`.
    pub fn validate_storage_binding(&self, byte_size: u64) -> CoreResult<()> {
        if byte_size > self.limits.max_storage_buffer_binding_size {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "backend-wgpu::validate_storage_binding",
                format!(
                    "quantized storage binding {byte_size} bytes exceeds WebGPU max_storage_buffer_binding_size {}",
                    self.limits.max_storage_buffer_binding_size
                ),
            ));
        }
        Ok(())
    }

    /// Emits 4-axis `QuantKernelRegistration` entries for the WebGPU WGSL quantized subset.
    pub fn kernel_registrations(&self) -> CoreResult<Vec<QuantKernelRegistration>> {
        let reg = builtin_format_registry();
        let _ = reg.resolve(COMMON_SUBSET_FORMAT_ID)?;
        let is_sim = self.status == HardwareGateStatus::Simulated;
        let is_live = self.status == HardwareGateStatus::Pass && self.live_adapter_bound;
        let actual_math = if is_sim {
            QuantMathKind::HostSimulation
        } else if self.limits.subgroups_enabled {
            QuantMathKind::NativeSubgroupAlu
        } else {
            QuantMathKind::DequantToFp32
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
                "wgpu.sym_int4_g32.gemv",
            ),
            (
                OpId::LinearGemmV1,
                QuantPhase::Prefill,
                "wgpu.sym_int4_g32.gemm",
            ),
            (
                OpId::TableGatherV1,
                QuantPhase::Prefill,
                "wgpu.sym_int4_g32.table_gather",
            ),
        ]
        .into_iter()
        .map(|(op, phase, id)| QuantKernelRegistration {
            kernel_id: id.to_string(),
            backend: BackendKind::Wgpu,
            op,
            phase,
            arch_tag: "wgsl-1.0".to_string(),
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

    /// Validates native hardware gate and real `wgpu` queue callback completion receipt.
    pub fn verify_native_submission(
        &self,
        op: QuantSubsetOp,
        receipt: &WgpuQueueCallbackReceipt,
    ) -> CoreResult<WgpuQuantGateReport> {
        require_native_hardware_pass(
            "backend-wgpu",
            &self.adapter_name,
            self.status,
            &self.reason,
        )?;
        if !receipt.is_verified_hardware_completion() {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "backend-wgpu::verify_native_submission",
                format!(
                    "op {} rejected: wgpu queue callback receipt unverified (sub={}, invoked={}, ok={}, fallback={})",
                    op.op_id().as_str(),
                    receipt.submission_index,
                    receipt.on_submitted_work_done_invoked,
                    receipt.callback_status_ok,
                    receipt.is_fallback_adapter
                ),
            ));
        }
        Ok(self.gate_report())
    }

    /// Executes native WebGPU symmetric INT4 `G=32` W4A16 GEMV on live WebGPU hardware.
    ///
    /// Strictly refuses host CPU fallback masquerading as `HardwareGateStatus::Pass`: after
    /// checking storage limits, hardware gate, and callback receipt, fails closed with
    /// [`QuantErrorCode::KernelUnsupported`] (exit 60) until a live WGSL compute pipeline is
    /// dispatched on a hardware `wgpu::Queue`.
    pub fn execute_native_gemv(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        _x_f16: &[u16],
        _bias: Option<&[f32]>,
        receipt: WgpuQueueCallbackReceipt,
    ) -> CoreResult<WgpuQuantSubsetOutcome> {
        self.validate_storage_binding(weights.total_bytes())?;
        let _ = self.verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &receipt)?;
        Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "backend-wgpu::execute_native_gemv",
            format!(
                "native WebGPU WGSL compute pipeline for {} is not compiled/bound in zero-SDK mode; refusing host CPU reference fallback as HardwareGateStatus::Pass",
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
    ) -> CoreResult<WgpuQuantSubsetOutcome> {
        self.validate_storage_binding(weights.total_bytes())?;
        let values = weights.gemv_w4a16_reference(x_f16, bias)?;
        Ok(WgpuQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32Gemv,
            values,
            callback_receipt: None,
        })
    }

    pub fn execute_simulated_gemm(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        batch_m: usize,
        bias: Option<&[f32]>,
    ) -> CoreResult<WgpuQuantSubsetOutcome> {
        self.validate_storage_binding(weights.total_bytes())?;
        let values = weights.gemm_w4a16_reference(x_f16, batch_m, bias)?;
        Ok(WgpuQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32Gemm,
            values,
            callback_receipt: None,
        })
    }

    pub fn execute_simulated_table_gather(
        &self,
        table: &SymInt4G32SubsetMatrix,
        indices: &[u32],
    ) -> CoreResult<WgpuQuantSubsetOutcome> {
        self.validate_storage_binding(table.total_bytes())?;
        let values = table.table_gather_reference(indices)?;
        Ok(WgpuQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32TableGather,
            values,
            callback_receipt: None,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_dtype::f32_to_f16;

    #[test]
    fn t_q31_pos_wgpu_subset_gemv_gemm_tail_group_table_gather_and_callback_receipt() {
        let out_rows = 4;
        let in_cols = 37; // 32 + 5 tail
        let weights: Vec<f32> = (0..out_rows * in_cols)
            .map(|i| ((i as f32) * 0.19).cos() * 0.5)
            .collect();
        let mat = SymInt4G32SubsetMatrix::encode(&weights, out_rows, in_cols).unwrap();
        let x_f16: Vec<u16> = (0..in_cols)
            .map(|i| f32_to_f16(((i as f32) * 0.11).sin()))
            .collect();

        let limits = WgpuDeviceLimits {
            shader_f16_enabled: true,
            subgroups_enabled: true,
            ..WgpuDeviceLimits::default()
        };
        let live = WgpuQuantSubsetDispatcher::from_adapter(
            "Apple M4 Max (Metal Dawn)",
            false,
            limits,
            true,
        );
        assert_eq!(live.gate_report().status, HardwareGateStatus::Pass);
        assert_eq!(live.kernel_registrations().unwrap().len(), 3);

        let cb = WgpuQueueCallbackReceipt::from_verified_callback_for_test(
            7,
            42,
            true,
            true,
            "Apple M4 Max (Metal Dawn)",
            false,
        );
        let gate_ok = live
            .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &cb)
            .unwrap();
        assert_eq!(gate_ok.status, HardwareGateStatus::Pass);

        let native_err = live
            .execute_native_gemv(&mat, &x_f16, None, cb)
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

        let gathered = live.execute_simulated_table_gather(&mat, &[0, 3]).unwrap();
        assert_eq!(gathered.values.len(), 2 * in_cols);
    }

    #[test]
    fn t_q31_neg_wgpu_rejects_warp_swiftshader_fallback_adapter_and_blocked_host() {
        for sw in [
            "SwiftShader",
            "llvmpipe",
            "lavapipe",
            "Microsoft Basic Render Driver (WARP)",
            "CPU AVX-512",
        ] {
            let disp = WgpuQuantSubsetDispatcher::from_adapter(
                sw,
                false,
                WgpuDeviceLimits::default(),
                true,
            );
            assert_eq!(disp.gate_report().status, HardwareGateStatus::Simulated);
            let cb = WgpuQueueCallbackReceipt::from_verified_callback_for_test(
                1, 1, true, true, sw, false,
            );
            let err = disp
                .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &cb)
                .unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
            assert_eq!(err.cli_exit_code(), 60);
        }

        // Zero-SDK probe is honestly BLOCKED.
        let blocked = WgpuQuantSubsetDispatcher::probe_host();
        assert_eq!(blocked.gate_report().status, HardwareGateStatus::Blocked);

        // Storage binding limit violation rejected with BudgetInfeasible (exit 61).
        let tiny_limits = WgpuDeviceLimits {
            max_storage_buffer_binding_size: 16,
            ..WgpuDeviceLimits::default()
        };
        let disp_tiny =
            WgpuQuantSubsetDispatcher::from_adapter("Apple M4 Max", false, tiny_limits, true);
        let err = disp_tiny.validate_storage_binding(1024).unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::BudgetInfeasible));
        assert_eq!(err.cli_exit_code(), 61);
    }
}

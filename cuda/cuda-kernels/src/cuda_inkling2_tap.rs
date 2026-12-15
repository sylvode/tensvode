//! Session-level `CudaInkling2TapPlan`, `(plan_digest, loop_passes)` CUDA Graph cache isolation,
//! and two-phase transactional rollback guard for `CudaResidentInkling2Session` (`C12`).

use std::collections::BTreeMap;

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_cuda_device::SmVersion;

use crate::cuda_device_receipt::{CudaActualBackend, CudaDeviceReceipt, DeviceExecutionMode};
use crate::cuda_resident::CudaResidentPrecision;

/// CUDA Graph cache isolation key ensuring changing plan or loop depth NEVER replays a stale graph.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CudaGraphDepthKey {
    pub plan_digest: String,
    pub loop_passes: usize,
    pub skip_lm_head: bool,
    pub tap_mask: u32,
}

/// Bitmask flags for the 4 canonical Inkling 2 CUDA observation sites.
pub const CUDA_TAP_BIT_PRELUDE_OUT: u32 = 1 << 0;
pub const CUDA_TAP_BIT_LOOP_PASS_END: u32 = 1 << 1;
pub const CUDA_TAP_BIT_LOOP_MSG: u32 = 1 << 2;
pub const CUDA_TAP_BIT_EPILOGUE_POST_MIX_NORM: u32 = 1 << 3;

/// Session-level CUDA Inkling 2 tap & execution plan (`C12`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaInkling2TapPlan {
    pub plan_digest: String,
    pub loop_passes: usize,
    pub tap_mask: u32,
    pub skip_lm_head: bool,
    pub max_total_bytes: usize,
}

impl CudaInkling2TapPlan {
    /// Returns the isolated CUDA Graph cache key for this plan and depth.
    #[must_use]
    pub fn graph_cache_key(&self) -> CudaGraphDepthKey {
        CudaGraphDepthKey {
            plan_digest: self.plan_digest.clone(),
            loop_passes: self.loop_passes,
            skip_lm_head: self.skip_lm_head,
            tap_mask: self.tap_mask,
        }
    }

    /// Validates that requested CUDA tap readback bytes fit within `max_total_bytes` (`E_TAP_LIMIT`).
    pub fn validate_readback_bytes(&self, total_bytes: usize) -> CoreResult<()> {
        if total_bytes > self.max_total_bytes {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::TapLimit,
                &self.plan_digest,
                Some("cuda_inkling2_tap".to_string()),
                Some("max_total_bytes".to_string()),
                format!("<= {} bytes", self.max_total_bytes),
                format!("{total_bytes} bytes"),
                "reduce active CUDA tap sites or raise CudaInkling2TapPlan.max_total_bytes",
            )));
        }
        Ok(())
    }
}

/// Two-phase state, KV/slot, live-device proof, and graph-epoch coordinator for CUDA Inkling 2
/// sessions (`C12`/`A3.08`/`TV-16`).
#[derive(Clone, Debug, Default)]
pub struct CudaInkling2TxnCoordinator {
    pub committed_pos: usize,
    pub staged_pos: Option<usize>,
    pub active_graph_key: Option<CudaGraphDepthKey>,
    pub graph_rebuilds: u64,
    pub lm_head_gemv_calls: u64,
    pub staged_taps: BTreeMap<String, Vec<f32>>,
    pub committed_kv_slots: BTreeMap<(usize, usize), Vec<f32>>,
    pub staged_kv_slots: BTreeMap<(usize, usize), Vec<f32>>,
    pub accumulated_tap_bytes: usize,
    pub rollback_count: u64,
    pub last_rollback_clean: bool,
    pub execution_mode: DeviceExecutionMode,
    pub live_device_probe_ok: bool,
    pub live_kernel_launches: u64,
    pub numerical_max_abs_diff: Option<f64>,
    pub world_gpu_count: usize,
}

impl CudaInkling2TxnCoordinator {
    /// Invalidates cached CUDA Graph whenever `(plan_digest, loop_passes, skip_lm_head, tap_mask)` changes.
    pub fn bind_plan(&mut self, plan: &CudaInkling2TapPlan) -> bool {
        let key = plan.graph_cache_key();
        if self.active_graph_key.as_ref() != Some(&key) {
            self.active_graph_key = Some(key);
            self.graph_rebuilds = self.graph_rebuilds.saturating_add(1);
            true
        } else {
            false
        }
    }

    pub fn stage_step(&mut self, next_pos: usize, lm_head_executed: bool) {
        self.staged_pos = Some(next_pos);
        self.staged_taps.clear();
        self.staged_kv_slots.clear();
        self.accumulated_tap_bytes = 0;
        if lm_head_executed {
            self.lm_head_gemv_calls = self.lm_head_gemv_calls.saturating_add(1);
        }
    }

    /// Starts an RAII stage guard that reverts staged KV slots, taps, and position on drop.
    pub fn begin_stage_guard(
        &mut self,
        next_pos: usize,
        lm_head_executed: bool,
    ) -> CudaInkling2TapStageGuard<'_> {
        self.stage_step(next_pos, lm_head_executed);
        CudaInkling2TapStageGuard {
            coord: self,
            committed: false,
        }
    }

    /// Stages a KV/slot tensor update for `(physical_layer, pass)` inside the active step.
    pub fn stage_kv_slot(
        &mut self,
        physical_layer: usize,
        pass: usize,
        values: Vec<f32>,
    ) -> CoreResult<()> {
        if self.staged_pos.is_none() {
            return Err(CoreError::InvalidLayout(
                "CudaInkling2TxnCoordinator::stage_kv_slot without active stage",
            ));
        }
        self.staged_kv_slots.insert((physical_layer, pass), values);
        Ok(())
    }

    /// Validates cumulative tap readback budget against `plan.max_total_bytes`; on overflow
    /// (`E_TAP_LIMIT`), rolls back ALL staged taps, KV slots, and position cleanly.
    pub fn record_tap_checked(
        &mut self,
        plan: &CudaInkling2TapPlan,
        site_name: impl Into<String>,
        values: Vec<f32>,
    ) -> CoreResult<()> {
        if self.staged_pos.is_none() {
            return Err(CoreError::InvalidLayout(
                "CudaInkling2TxnCoordinator::record_tap_checked without active stage",
            ));
        }
        let next_bytes = values.len().saturating_mul(core::mem::size_of::<f32>());
        let total_bytes = self.accumulated_tap_bytes.saturating_add(next_bytes);
        if let Err(err) = plan.validate_readback_bytes(total_bytes) {
            self.rollback();
            return Err(err);
        }
        self.accumulated_tap_bytes = total_bytes;
        self.staged_taps.insert(site_name.into(), values);
        Ok(())
    }

    pub fn commit(&mut self) -> CoreResult<BTreeMap<String, Vec<f32>>> {
        let pos = self.staged_pos.take().ok_or(CoreError::InvalidLayout(
            "CudaInkling2TxnCoordinator::commit without active stage",
        ))?;
        self.committed_pos = pos;
        let staged_kv = std::mem::take(&mut self.staged_kv_slots);
        for (slot_key, vals) in staged_kv {
            self.committed_kv_slots.insert(slot_key, vals);
        }
        self.accumulated_tap_bytes = 0;
        self.last_rollback_clean = true;
        Ok(std::mem::take(&mut self.staged_taps))
    }

    pub fn rollback(&mut self) {
        self.staged_pos = None;
        self.staged_taps.clear();
        self.staged_kv_slots.clear();
        self.accumulated_tap_bytes = 0;
        self.rollback_count = self.rollback_count.saturating_add(1);
        self.last_rollback_clean = true;
    }

    #[must_use]
    pub fn is_rollback_clean(&self) -> bool {
        self.staged_pos.is_none()
            && self.staged_taps.is_empty()
            && self.staged_kv_slots.is_empty()
            && self.accumulated_tap_bytes == 0
            && (self.rollback_count == 0 || self.last_rollback_clean)
    }

    /// Records verified live NVIDIA GPU execution metrics on this coordinator (`TV-16`).
    /// Transitions `execution_mode` to [`DeviceExecutionMode::LiveNvidiaGpu`] ONLY when a live
    /// device probe succeeded, at least one kernel launch occurred, and `world_gpu_count >= 1`.
    pub fn record_live_gpu_execution(
        &mut self,
        live_device_probe_ok: bool,
        launches: u64,
        numerical_max_abs_diff: Option<f64>,
        world_gpu_count: usize,
    ) {
        self.live_device_probe_ok = live_device_probe_ok;
        self.live_kernel_launches = self.live_kernel_launches.saturating_add(launches);
        self.numerical_max_abs_diff = numerical_max_abs_diff;
        self.world_gpu_count = world_gpu_count;
        if live_device_probe_ok && self.live_kernel_launches > 0 && world_gpu_count >= 1 {
            self.execution_mode = DeviceExecutionMode::LiveNvidiaGpu;
        } else {
            self.execution_mode = DeviceExecutionMode::HostUnitOnly;
        }
    }

    /// Emits a structured [`CudaDeviceReceipt`] reflecting whether this coordinator executed on
    /// real live NVIDIA GPU hardware or strictly in host-only unit mode (`TV-16`).
    #[must_use]
    pub fn build_device_receipt(
        &self,
        device_name: impl Into<String>,
        sm_version: SmVersion,
        precision: CudaResidentPrecision,
    ) -> CudaDeviceReceipt {
        if self.execution_mode != DeviceExecutionMode::LiveNvidiaGpu {
            return CudaDeviceReceipt::host_unit_only(
                sm_version,
                precision,
                self.is_rollback_clean(),
            );
        }
        CudaDeviceReceipt {
            device_name: device_name.into(),
            sm_version,
            precision,
            execution_mode: DeviceExecutionMode::LiveNvidiaGpu,
            live_device_probe_ok: self.live_device_probe_ok,
            live_kernel_launches: self.live_kernel_launches,
            numerical_max_abs_diff: self.numerical_max_abs_diff,
            world_gpu_count: self.world_gpu_count,
            kernel_dispatches: self.live_kernel_launches,
            actual_backend: CudaActualBackend::NvidiaCudaGpu,
            layer_diffs: Vec::new(),
            bytes_transferred: self.accumulated_tap_bytes as u64,
            lm_head_invocations: self.lm_head_gemv_calls,
            tap_rollback_clean: self.is_rollback_clean(),
            event_fences: self.graph_rebuilds.max(1),
            step_control: None,
        }
    }
}

/// RAII transactional staging guard for CUDA Inkling 2 steps (`A3.08`).
pub struct CudaInkling2TapStageGuard<'a> {
    coord: &'a mut CudaInkling2TxnCoordinator,
    committed: bool,
}

impl CudaInkling2TapStageGuard<'_> {
    pub fn stage_kv_slot(
        &mut self,
        physical_layer: usize,
        pass: usize,
        values: Vec<f32>,
    ) -> CoreResult<()> {
        self.coord.stage_kv_slot(physical_layer, pass, values)
    }

    pub fn record_tap_checked(
        &mut self,
        plan: &CudaInkling2TapPlan,
        site_name: impl Into<String>,
        values: Vec<f32>,
    ) -> CoreResult<()> {
        self.coord.record_tap_checked(plan, site_name, values)
    }

    pub fn commit(mut self) -> CoreResult<BTreeMap<String, Vec<f32>>> {
        let out = self.coord.commit()?;
        self.committed = true;
        Ok(out)
    }
}

impl Drop for CudaInkling2TapStageGuard<'_> {
    fn drop(&mut self) {
        if !self.committed && self.coord.staged_pos.is_some() {
            self.coord.rollback();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::cuda_device_receipt::{CudaReceiptExpectation, verify_cuda_receipt_authentic};

    #[test]
    fn cuda_graph_cache_key_isolates_loop_depths_and_rolls_back_atomically() {
        let mut coord = CudaInkling2TxnCoordinator::default();
        let p3 = CudaInkling2TapPlan {
            plan_digest: "plan-a".to_string(),
            loop_passes: 3,
            tap_mask: CUDA_TAP_BIT_EPILOGUE_POST_MIX_NORM,
            skip_lm_head: true,
            max_total_bytes: 8192,
        };
        let p5 = CudaInkling2TapPlan {
            loop_passes: 5,
            ..p3.clone()
        };
        assert!(coord.bind_plan(&p3));
        assert!(!coord.bind_plan(&p3));
        assert!(coord.bind_plan(&p5));
        assert_eq!(coord.graph_rebuilds, 2);

        coord.stage_step(10, false);
        coord.rollback();
        assert_eq!(coord.committed_pos, 0);
        assert_eq!(coord.lm_head_gemv_calls, 0);

        // TV-16: Host-only unit execution MUST NOT claim live CUDA GPU release eligibility.
        assert_eq!(coord.execution_mode, DeviceExecutionMode::HostUnitOnly);
        let host_receipt = coord.build_device_receipt(
            "Tesla V100-SXM2-32GB",
            SmVersion::VOLTA_SM70,
            CudaResidentPrecision::Fp16,
        );
        assert_eq!(
            host_receipt.execution_mode,
            DeviceExecutionMode::HostUnitOnly
        );
        assert_eq!(host_receipt.live_kernel_launches, 0);
        assert!(!host_receipt.is_release_eligible_for_cuda_gpu());
        assert_eq!(
            verify_cuda_receipt_authentic(&host_receipt, &CudaReceiptExpectation::default())
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendFallback)
        );

        // Recording zero live launches keeps coordinator strictly HostUnitOnly.
        coord.record_live_gpu_execution(true, 0, Some(1e-5), 1);
        assert_eq!(coord.execution_mode, DeviceExecutionMode::HostUnitOnly);
        assert!(
            !coord
                .build_device_receipt(
                    "Tesla V100-SXM2-32GB",
                    SmVersion::VOLTA_SM70,
                    CudaResidentPrecision::Fp16
                )
                .is_release_eligible_for_cuda_gpu()
        );

        // Live single-GPU (V04) passes single-GPU release gate and fails multi-GPU (V05) gate.
        coord.record_live_gpu_execution(true, 12, Some(2e-4), 1);
        let v04_receipt = coord.build_device_receipt(
            "Tesla V100-SXM2-32GB",
            SmVersion::VOLTA_SM70,
            CudaResidentPrecision::Fp16,
        );
        assert!(v04_receipt.is_release_eligible_for_cuda_gpu());
        assert!(v04_receipt.is_release_eligible_for_v04_single_gpu());
        assert!(!v04_receipt.is_release_eligible_for_v05_multi_gpu());
        verify_cuda_receipt_authentic(&v04_receipt, &CudaReceiptExpectation::default()).unwrap();

        // Live multi-GPU (V05, world_gpu_count >= 2) passes both V04 and V05 gates.
        coord.record_live_gpu_execution(true, 12, Some(2e-4), 2);
        let v05_receipt = coord.build_device_receipt(
            "NVIDIA H100 80GB HBM3",
            SmVersion::HOPPER_SM90,
            CudaResidentPrecision::Fp8E4M3,
        );
        assert!(v05_receipt.is_release_eligible_for_v05_multi_gpu());
        verify_cuda_receipt_authentic(
            &v05_receipt,
            &CudaReceiptExpectation {
                min_world_gpu_count: 2,
                ..CudaReceiptExpectation::default()
            },
        )
        .unwrap();
    }
}

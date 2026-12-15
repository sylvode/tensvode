//! Native NVIDIA CUDA device execution receipts, context-bound staging allocation guard,
//! and multi-rank synchronized step control (`A3.08`).
//!
//! Fixes the `v3training.md` P0 staging-leak & step-control findings:
//! 1. [`StagedAllocationGuard`] registers EVERY raw `u64` device pointer immediately upon
//!    allocation with its owning `(rank_idx, CUcontext)` so a mid-copy or final stream-sync
//!    failure releases ALL allocations across ALL ranks without leaking, and explicitly records
//!    every deferred-free error instead of silently discarding it.
//! 2. [`CudaStepControlCoordinator`] validates and broadcasts `(token_id, position, route_digest,
//!    depth_cfg, epoch)` across all TP ranks and aborts BEFORE commit on any rank divergence.
//! 3. [`verify_cuda_receipt_authentic`] rejects CPU simulation, zero-kernel dispatch, and
//!    mismatched GPU SM architecture or unsupported hardware precision claims.

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_cuda_device::SmVersion;

use crate::cuda_resident::CudaResidentPrecision;

/// Recorded failure when releasing a staged or retired device pointer on its owning `CUcontext`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDeferredFreeError {
    pub rank_idx: usize,
    pub ctx: usize,
    pub device_ptr: u64,
    pub reason: String,
}

/// One context-bound staged device pointer tracked by [`StagedAllocationGuard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StagedDeviceAllocEntry {
    pub rank_idx: usize,
    pub ctx: usize,
    pub device_ptr: u64,
}

/// Context-bound RAII guard registering every raw CUDA `u64` device pointer IMMEDIATELY upon
/// allocation so any allocation, copy, or final stream-synchronization failure releases ALL
/// ranks' allocations cleanly and records any deferred-free errors explicitly (`A3.08`).
pub struct StagedAllocationGuard<F>
where
    F: FnMut(usize, u64) -> CoreResult<()>,
{
    entries: Vec<StagedDeviceAllocEntry>,
    free_fn: F,
    committed: bool,
    deferred_free_errors: Vec<CudaDeferredFreeError>,
}

impl<F> StagedAllocationGuard<F>
where
    F: FnMut(usize, u64) -> CoreResult<()>,
{
    /// Creates an armed staging guard backed by a context-bound release closure `(ctx, ptr)`.
    #[must_use]
    pub fn new(free_fn: F) -> Self {
        Self {
            entries: Vec::new(),
            free_fn,
            committed: false,
            deferred_free_errors: Vec::new(),
        }
    }

    /// Registers a newly allocated `device_ptr` immediately upon allocation.
    pub fn register(&mut self, rank_idx: usize, ctx: usize, device_ptr: u64) {
        if device_ptr != 0 {
            self.entries.push(StagedDeviceAllocEntry {
                rank_idx,
                ctx,
                device_ptr,
            });
        }
    }

    #[must_use]
    pub fn staged_count(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn deferred_free_errors(&self) -> &[CudaDeferredFreeError] {
        &self.deferred_free_errors
    }

    /// Disarms the guard and transfers ownership of all staged device pointers after all ranks
    /// have finished copies and final stream synchronization.
    pub fn commit_and_disarm(&mut self) -> Vec<StagedDeviceAllocEntry> {
        self.committed = true;
        std::mem::take(&mut self.entries)
    }

    /// Immediately rolls back and frees EVERY staged pointer across all ranks in reverse (LIFO)
    /// order, explicitly recording any free failures instead of silently ignoring them.
    pub fn rollback_now(&mut self) -> Vec<CudaDeferredFreeError> {
        let mut errs = Vec::new();
        while let Some(entry) = self.entries.pop() {
            if let Err(err) = (self.free_fn)(entry.ctx, entry.device_ptr) {
                errs.push(CudaDeferredFreeError {
                    rank_idx: entry.rank_idx,
                    ctx: entry.ctx,
                    device_ptr: entry.device_ptr,
                    reason: err.to_string(),
                });
            }
        }
        self.deferred_free_errors.extend(errs.iter().cloned());
        errs
    }
}

impl<F> Drop for StagedAllocationGuard<F>
where
    F: FnMut(usize, u64) -> CoreResult<()>,
{
    fn drop(&mut self) {
        if !self.committed && !self.entries.is_empty() {
            let _ = self.rollback_now();
        }
    }
}

/// Synchronized multi-rank CUDA step control payload validated and broadcast across all ranks
/// before committing KV updates or launching kernels (`A3.08`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CudaStepControlFrame {
    pub token_id: u32,
    pub position: usize,
    pub route_digest: u64,
    pub depth_cfg: usize,
    pub epoch: u64,
}

impl CudaStepControlFrame {
    /// Validates basic structural bounds before broadcast.
    pub fn validate(&self, vocab_size: usize, max_seq_len: usize) -> CoreResult<()> {
        if self.depth_cfg == 0 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                "",
                Some("cuda_step_control".to_string()),
                Some("depth_cfg".to_string()),
                ">= 1",
                "0",
                "step control depth_cfg must be >= 1",
            )));
        }
        if self.position >= max_seq_len {
            return Err(CoreError::InvalidLayout(
                "CudaStepControlFrame position exceeds max_seq_len",
            ));
        }
        if vocab_size > 0 && (self.token_id as usize) >= vocab_size {
            return Err(CoreError::InvalidLayout(
                "CudaStepControlFrame token_id exceeds vocab_size",
            ));
        }
        Ok(())
    }

    /// Encodes the step control frame into 32 little-endian bytes compatible with `d_step_state`
    /// (`[0..4] = token_id`, `[4..8] = position_u32`, `[8..16] = route_digest`,
    /// `[16..20] = depth_cfg_u32`, `[24..32] = epoch`).
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 32] {
        let mut buf = [0_u8; 32];
        buf[0..4].copy_from_slice(&self.token_id.to_le_bytes());
        buf[4..8].copy_from_slice(&(self.position as u32).to_le_bytes());
        buf[8..16].copy_from_slice(&self.route_digest.to_le_bytes());
        buf[16..20].copy_from_slice(&(self.depth_cfg as u32).to_le_bytes());
        buf[24..32].copy_from_slice(&self.epoch.to_le_bytes());
        buf
    }
}

/// Multi-rank step control coordinator ensuring every TP rank agrees on `(token_id, position,
/// route_digest, depth_cfg, epoch)` and aborting BEFORE commit on any rank divergence (`A3.08`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaStepControlCoordinator {
    tp_size: usize,
    committed_frame: Option<CudaStepControlFrame>,
    aborted_steps: u64,
}

impl CudaStepControlCoordinator {
    pub fn new(tp_size: usize) -> CoreResult<Self> {
        if tp_size == 0 {
            return Err(CoreError::Config(
                "CudaStepControlCoordinator requires tp_size >= 1",
            ));
        }
        Ok(Self {
            tp_size,
            committed_frame: None,
            aborted_steps: 0,
        })
    }

    #[must_use]
    pub const fn tp_size(&self) -> usize {
        self.tp_size
    }

    #[must_use]
    pub const fn committed_frame(&self) -> Option<CudaStepControlFrame> {
        self.committed_frame
    }

    #[must_use]
    pub const fn aborted_steps(&self) -> u64 {
        self.aborted_steps
    }

    /// Validates that all `rank_proposals` match `expected` exactly on `(token_id, position,
    /// route_digest, depth_cfg, epoch)` and returns the canonical broadcast frame.
    pub fn validate_and_broadcast(
        expected: CudaStepControlFrame,
        rank_proposals: &[CudaStepControlFrame],
    ) -> CoreResult<CudaStepControlFrame> {
        if rank_proposals.is_empty() {
            return Err(CoreError::InvalidLayout(
                "CudaStepControlCoordinator requires at least one rank proposal",
            ));
        }
        if expected.depth_cfg == 0 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                "",
                Some("cuda_step_control".to_string()),
                Some("depth_cfg".to_string()),
                ">= 1",
                "0",
                "step control depth_cfg must be >= 1",
            )));
        }
        for (rank_idx, &proposal) in rank_proposals.iter().enumerate() {
            if proposal != expected {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    "",
                    Some(format!("cuda_tp.rank.{rank_idx}")),
                    Some("step_control_frame".to_string()),
                    format!(
                        "token={} pos={} route={:#x} depth={} epoch={}",
                        expected.token_id,
                        expected.position,
                        expected.route_digest,
                        expected.depth_cfg,
                        expected.epoch
                    ),
                    format!(
                        "token={} pos={} route={:#x} depth={} epoch={}",
                        proposal.token_id,
                        proposal.position,
                        proposal.route_digest,
                        proposal.depth_cfg,
                        proposal.epoch
                    ),
                    "broadcast Rank-0 control frame and abort all ranks on any control divergence",
                )));
            }
        }
        Ok(expected)
    }

    /// Validates rank-wide consensus and monotonic epoch, committing ONLY if every rank agrees.
    /// Any rank divergence aborts BEFORE commit leaving `committed_frame` untouched.
    pub fn stage_and_commit_step(
        &mut self,
        expected: CudaStepControlFrame,
        rank_proposals: &[CudaStepControlFrame],
    ) -> CoreResult<CudaStepControlFrame> {
        if rank_proposals.len() != self.tp_size {
            self.aborted_steps = self.aborted_steps.saturating_add(1);
            return Err(CoreError::InvalidLayout(
                "CudaStepControlCoordinator rank proposal count does not match tp_size",
            ));
        }
        if let Some(prev) = self.committed_frame {
            if expected.epoch <= prev.epoch {
                self.aborted_steps = self.aborted_steps.saturating_add(1);
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StaleSnapshot,
                    "",
                    Some("cuda_step_control".to_string()),
                    Some("epoch".to_string()),
                    format!("> {}", prev.epoch),
                    expected.epoch.to_string(),
                    "advance step control epoch monotonically on every committed step",
                )));
            }
        }
        match Self::validate_and_broadcast(expected, rank_proposals) {
            Ok(frame) => {
                self.committed_frame = Some(frame);
                Ok(frame)
            }
            Err(err) => {
                self.aborted_steps = self.aborted_steps.saturating_add(1);
                Err(err)
            }
        }
    }
}

/// Actual compute backend that produced a CUDA execution receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CudaActualBackend {
    NvidiaCudaGpu,
    CpuReferenceFallback,
    SimulatedStub,
}

/// Per-layer numerical parity measurement against a reference path.
#[derive(Clone, Debug, PartialEq)]
pub struct CudaLayerDiff {
    pub layer_idx: usize,
    pub pass_idx: usize,
    pub max_abs_diff: f32,
    pub cosine_similarity: f32,
    pub finite: bool,
}

/// Structured native CUDA execution receipt (`A3.08`).
#[derive(Clone, Debug, PartialEq)]
pub struct CudaExecutionReceipt {
    pub device_name: String,
    pub sm_version: SmVersion,
    pub precision: CudaResidentPrecision,
    pub kernel_dispatches: u64,
    pub actual_backend: CudaActualBackend,
    pub layer_diffs: Vec<CudaLayerDiff>,
    pub bytes_transferred: u64,
    pub lm_head_invocations: u64,
    pub tap_rollback_clean: bool,
    pub event_fences: u64,
    pub step_control: Option<CudaStepControlFrame>,
}

/// Hardware & authenticity policy for verifying a [`CudaExecutionReceipt`].
#[derive(Clone, Debug, PartialEq)]
pub struct CudaReceiptExpectation {
    pub min_sm: SmVersion,
    pub expected_sm: Option<SmVersion>,
    pub expected_precision: Option<CudaResidentPrecision>,
    pub min_kernel_dispatches: u64,
    pub min_event_fences: u64,
    pub max_allowed_abs_diff: f32,
    pub require_clean_rollback: bool,
}

impl Default for CudaReceiptExpectation {
    fn default() -> Self {
        Self {
            min_sm: SmVersion::VOLTA_SM70,
            expected_sm: None,
            expected_precision: None,
            min_kernel_dispatches: 1,
            min_event_fences: 1,
            max_allowed_abs_diff: 1e-2,
            require_clean_rollback: true,
        }
    }
}

/// Returns true iff `sm` natively supports `precision` in Tensvode's CUDA resident kernel suite.
#[must_use]
pub fn precision_supported_on_sm(sm: SmVersion, precision: CudaResidentPrecision) -> bool {
    match precision {
        CudaResidentPrecision::Fp16
        | CudaResidentPrecision::Q4_0
        | CudaResidentPrecision::Q4_0Dp4a => sm >= SmVersion::VOLTA_SM70,
        CudaResidentPrecision::Fp8E4M3 => sm >= SmVersion::ADA_SM89,
        CudaResidentPrecision::Nvfp4 => sm >= SmVersion::BLACKWELL_SM100,
    }
}

/// Computes exact `max_abs_diff`, `cosine_similarity`, and finiteness between two activation vectors.
pub fn compute_cuda_layer_diff(
    layer_idx: usize,
    pass_idx: usize,
    actual: &[f32],
    reference: &[f32],
) -> CoreResult<CudaLayerDiff> {
    if actual.len() != reference.len() || actual.is_empty() {
        return Err(CoreError::InvalidLayout(
            "compute_cuda_layer_diff requires non-empty equal-length slices",
        ));
    }
    let mut max_abs_diff = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_r = 0.0_f64;
    let mut finite = true;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        if !a.is_finite() || !r.is_finite() {
            finite = false;
            continue;
        }
        let d = (a - r).abs();
        if d > max_abs_diff {
            max_abs_diff = d;
        }
        let af = f64::from(a);
        let rf = f64::from(r);
        dot += af * rf;
        norm_a += af * af;
        norm_r += rf * rf;
    }
    let denom = norm_a.sqrt() * norm_r.sqrt();
    let cosine_similarity = if !finite {
        f32::NAN
    } else if denom == 0.0 {
        if max_abs_diff == 0.0 { 1.0_f32 } else { 0.0_f32 }
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    };
    Ok(CudaLayerDiff {
        layer_idx,
        pass_idx,
        max_abs_diff,
        cosine_similarity,
        finite,
    })
}

fn cuda_name_looks_simulated(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }
    ["cpu", "simulat", "mock", "stub", "fallback", "software"]
        .iter()
        .any(|tok| lower.contains(tok))
}

/// Strictly validates that `receipt` represents genuine native NVIDIA CUDA GPU execution
/// and rejects CPU simulation, zero-kernel dispatch, SM architecture mismatches, impossible
/// SM+precision claims, dirty rollback flags, or numerical faults (`A3.08`).
pub fn verify_cuda_receipt_authentic(
    receipt: &CudaExecutionReceipt,
    expectation: &CudaReceiptExpectation,
) -> CoreResult<()> {
    if receipt.actual_backend != CudaActualBackend::NvidiaCudaGpu {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendFallback,
            "",
            Some("cuda_device_receipt".to_string()),
            Some("actual_backend".to_string()),
            "NvidiaCudaGpu",
            format!("{:?}", receipt.actual_backend),
            "CPU fallback or simulated execution must never claim native CUDA GPU execution",
        )));
    }
    if cuda_name_looks_simulated(&receipt.device_name) {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            "",
            Some("cuda_device_receipt".to_string()),
            Some("device_name".to_string()),
            "real NVIDIA CUDA GPU device name",
            receipt.device_name.clone(),
            "populate device_name from cuDeviceGetName on a live CUDA GPU",
        )));
    }
    let min_dispatches = expectation.min_kernel_dispatches.max(1);
    if receipt.kernel_dispatches < min_dispatches {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            "",
            Some("cuda_device_receipt".to_string()),
            Some("kernel_dispatches".to_string()),
            format!(">= {min_dispatches}"),
            receipt.kernel_dispatches.to_string(),
            "record real cuLaunchKernel dispatches; zero-kernel receipts cannot pass GPU verification",
        )));
    }
    if receipt.event_fences < expectation.min_event_fences {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            "",
            Some("cuda_device_receipt".to_string()),
            Some("event_fences".to_string()),
            format!(">= {}", expectation.min_event_fences),
            receipt.event_fences.to_string(),
            "record CUDA event/stream synchronization fence before validating outputs",
        )));
    }
    if receipt.sm_version < expectation.min_sm {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            "",
            Some("cuda_device_receipt".to_string()),
            Some("sm_version".to_string()),
            format!(">= {}", expectation.min_sm.sm_arch_tag()),
            receipt.sm_version.sm_arch_tag(),
            "run on a CUDA GPU meeting the required compute capability",
        )));
    }
    if let Some(expected_sm) = expectation.expected_sm {
        if receipt.sm_version != expected_sm {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BackendCap,
                "",
                Some("cuda_device_receipt".to_string()),
                Some("sm_version".to_string()),
                expected_sm.sm_arch_tag(),
                receipt.sm_version.sm_arch_tag(),
                "do not promote receipts collected on a different CUDA SM architecture",
            )));
        }
    }
    if !precision_supported_on_sm(receipt.sm_version, receipt.precision) {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            "",
            Some("cuda_device_receipt".to_string()),
            Some("precision".to_string()),
            format!("precision supported on {}", receipt.sm_version.sm_arch_tag()),
            format!(
                "{:?} on {}",
                receipt.precision,
                receipt.sm_version.sm_arch_tag()
            ),
            "use a resident weight precision natively supported by the target SM architecture",
        )));
    }
    if let Some(expected_prec) = expectation.expected_precision {
        if receipt.precision != expected_prec {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BackendCap,
                "",
                Some("cuda_device_receipt".to_string()),
                Some("precision".to_string()),
                format!("{expected_prec:?}"),
                format!("{:?}", receipt.precision),
                "ensure executed CUDA kernel precision matches the requested precision contract",
            )));
        }
    }
    if expectation.require_clean_rollback && !receipt.tap_rollback_clean {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::StateIncompatible,
            "",
            Some("cuda_device_receipt".to_string()),
            Some("tap_rollback_clean".to_string()),
            "true",
            "false",
            "rollback staged CUDA allocations and taps cleanly before advancing state",
        )));
    }
    for diff in &receipt.layer_diffs {
        if !diff.finite
            || !diff.max_abs_diff.is_finite()
            || !diff.cosine_similarity.is_finite()
            || diff.max_abs_diff > expectation.max_allowed_abs_diff
        {
            return Err(CoreError::NumericalFault(
                "CUDA execution receipt layer diff failed finiteness or tolerance check",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::cuda_inkling2_tap::{
        CUDA_TAP_BIT_EPILOGUE_POST_MIX_NORM, CUDA_TAP_BIT_PRELUDE_OUT, CudaInkling2TapPlan,
        CudaInkling2TxnCoordinator,
    };

    fn sample_cuda_receipt(
        name: &str,
        sm: SmVersion,
        precision: CudaResidentPrecision,
    ) -> CudaExecutionReceipt {
        let diff = compute_cuda_layer_diff(0, 0, &[2.0, -1.0002, 0.5], &[2.0, -1.0, 0.5]).unwrap();
        CudaExecutionReceipt {
            device_name: name.to_string(),
            sm_version: sm,
            precision,
            kernel_dispatches: 64,
            actual_backend: CudaActualBackend::NvidiaCudaGpu,
            layer_diffs: vec![diff],
            bytes_transferred: 131_072,
            lm_head_invocations: 1,
            tap_rollback_clean: true,
            event_fences: 4,
            step_control: Some(CudaStepControlFrame {
                token_id: 42,
                position: 7,
                route_digest: 0xdead_beef,
                depth_cfg: 3,
                epoch: 1,
            }),
        }
    }

    #[test]
    fn t_a3_08_pos() {
        // 1) Authentic per-device CUDA receipts pass strict verification on Volta, Ada, and Blackwell.
        let v100 = sample_cuda_receipt(
            "Tesla V100-SXM2-32GB",
            SmVersion::VOLTA_SM70,
            CudaResidentPrecision::Fp16,
        );
        verify_cuda_receipt_authentic(
            &v100,
            &CudaReceiptExpectation {
                expected_sm: Some(SmVersion::VOLTA_SM70),
                expected_precision: Some(CudaResidentPrecision::Fp16),
                ..CudaReceiptExpectation::default()
            },
        )
        .unwrap();

        let l40 = sample_cuda_receipt(
            "NVIDIA L40S",
            SmVersion::ADA_SM89,
            CudaResidentPrecision::Fp8E4M3,
        );
        verify_cuda_receipt_authentic(&l40, &CudaReceiptExpectation::default()).unwrap();

        let b200 = sample_cuda_receipt(
            "NVIDIA B200",
            SmVersion::BLACKWELL_SM100,
            CudaResidentPrecision::Nvfp4,
        );
        verify_cuda_receipt_authentic(&b200, &CudaReceiptExpectation::default()).unwrap();

        // 2) StagedAllocationGuard commits cleanly when all ranks succeed, and releases EVERY
        //    allocated pointer across ALL ranks when final sync fails (zero leaks!).
        let mut freed: Vec<(usize, u64)> = Vec::new();
        {
            let mut guard = StagedAllocationGuard::new(|ctx, ptr| {
                freed.push((ctx, ptr));
                Ok(())
            });
            guard.register(0, 100, 0x1000);
            guard.register(0, 100, 0x1008);
            guard.register(1, 200, 0x2000);
            guard.register(1, 200, 0x2008);
            let committed = guard.commit_and_disarm();
            assert_eq!(committed.len(), 4);
        }
        assert!(freed.is_empty(), "committed guard must not free committed pointers");

        // Mid-sync failure on rank 1 after allocating pointers on ranks 0 and 1:
        let mut freed_on_abort: Vec<(usize, u64)> = Vec::new();
        {
            let mut guard = StagedAllocationGuard::new(|ctx, ptr| {
                freed_on_abort.push((ctx, ptr));
                Ok(())
            });
            guard.register(0, 100, 0x3000);
            guard.register(0, 100, 0x3008);
            guard.register(1, 200, 0x4000);
            guard.register(1, 200, 0x4008);
            // Simulate rank-1 final stream synchronize failure before commit:
            let errs = guard.rollback_now();
            assert!(errs.is_empty());
        }
        assert_eq!(
            freed_on_abort,
            vec![(200, 0x4008), (200, 0x4000), (100, 0x3008), (100, 0x3000)]
        );

        // 3) Synchronized step control commits across all TP ranks when proposals match.
        let mut coord = CudaStepControlCoordinator::new(4).unwrap();
        let f1 = CudaStepControlFrame {
            token_id: 101,
            position: 0,
            route_digest: 0xabcd_0001,
            depth_cfg: 3,
            epoch: 1,
        };
        let committed_f1 = coord.stage_and_commit_step(f1, &[f1, f1, f1, f1]).unwrap();
        assert_eq!(committed_f1, f1);
        assert_eq!(coord.committed_frame(), Some(f1));
        assert_eq!(f1.to_le_bytes()[0..4], 101_u32.to_le_bytes());

        // 4) CUDA Inkling 2 tap+KV rollback guard recovers cleanly after tap overflow.
        let plan = CudaInkling2TapPlan {
            plan_digest: "cuda-a308".to_string(),
            loop_passes: 3,
            tap_mask: CUDA_TAP_BIT_PRELUDE_OUT | CUDA_TAP_BIT_EPILOGUE_POST_MIX_NORM,
            skip_lm_head: true,
            max_total_bytes: 16,
        };
        let mut tap_txn = CudaInkling2TxnCoordinator::default();
        assert!(tap_txn.bind_plan(&plan));
        {
            let mut g = tap_txn.begin_stage_guard(1, false);
            g.stage_kv_slot(23, 0, vec![7.0, 8.0]).unwrap();
            let err = g.record_tap_checked(&plan, "epilogue.post_mix_norm", vec![1.0; 8]);
            assert_eq!(
                err.unwrap_err().compose_code(),
                Some(ComposeErrorCode::TapLimit)
            );
        }
        assert_eq!(tap_txn.committed_pos, 0);
        assert!(tap_txn.committed_kv_slots.is_empty());
        assert!(tap_txn.is_rollback_clean());
    }

    #[test]
    fn t_a3_08_neg() {
        let base = sample_cuda_receipt(
            "Tesla V100-SXM2-32GB",
            SmVersion::VOLTA_SM70,
            CudaResidentPrecision::Fp16,
        );
        let exp = CudaReceiptExpectation::default();

        // 1) CPU simulation masquerading as CUDA GPU MUST be rejected.
        let mut cpu_fake = base.clone();
        cpu_fake.actual_backend = CudaActualBackend::CpuReferenceFallback;
        assert_eq!(
            verify_cuda_receipt_authentic(&cpu_fake, &exp)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendFallback)
        );

        // 2) Zero kernel dispatches MUST be rejected.
        let mut zero_k = base.clone();
        zero_k.kernel_dispatches = 0;
        assert_eq!(
            verify_cuda_receipt_authentic(&zero_k, &exp)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 3) Hardware SM mismatch & impossible precision on Volta SM70 MUST be rejected.
        let wrong_sm = CudaReceiptExpectation {
            expected_sm: Some(SmVersion::HOPPER_SM90),
            ..exp.clone()
        };
        assert_eq!(
            verify_cuda_receipt_authentic(&base, &wrong_sm)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );
        let mut impossible_nvfp4 = base.clone();
        impossible_nvfp4.precision = CudaResidentPrecision::Nvfp4;
        assert_eq!(
            verify_cuda_receipt_authentic(&impossible_nvfp4, &exp)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );
        let mut impossible_fp8 = base.clone();
        impossible_fp8.precision = CudaResidentPrecision::Fp8E4M3;
        assert_eq!(
            verify_cuda_receipt_authentic(&impossible_fp8, &exp)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 4) Precision mismatch against expectation MUST be rejected.
        let wrong_prec = CudaReceiptExpectation {
            expected_precision: Some(CudaResidentPrecision::Q4_0),
            ..exp.clone()
        };
        assert_eq!(
            verify_cuda_receipt_authentic(&base, &wrong_prec)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 5) Rank step-control divergence MUST abort BEFORE commit, preserving prior state!
        let mut coord = CudaStepControlCoordinator::new(4).unwrap();
        let f1 = CudaStepControlFrame {
            token_id: 10,
            position: 0,
            route_digest: 0x1111,
            depth_cfg: 3,
            epoch: 1,
        };
        coord.stage_and_commit_step(f1, &[f1, f1, f1, f1]).unwrap();

        let f2 = CudaStepControlFrame {
            token_id: 11,
            position: 1,
            route_digest: 0x2222,
            depth_cfg: 3,
            epoch: 2,
        };
        let mut f2_diverged = f2;
        f2_diverged.route_digest = 0x9999; // Rank 2 diverged on route_digest!
        let div_err = coord
            .stage_and_commit_step(f2, &[f2, f2, f2_diverged, f2])
            .unwrap_err();
        assert_eq!(
            div_err.compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
        assert_eq!(coord.committed_frame(), Some(f1));
        assert_eq!(coord.aborted_steps(), 1);

        // 6) Mid-sync failure rollback explicitly tracks deferred-free errors instead of dropping them!
        let mut freed_ptrs = Vec::new();
        let mut guard = StagedAllocationGuard::new(|ctx, ptr| {
            freed_ptrs.push((ctx, ptr));
            if ptr == 0xdead {
                return Err(CoreError::InvalidLayout("simulated cuMemFree_v2 failure"));
            }
            Ok(())
        });
        guard.register(0, 10, 0xaaaa);
        guard.register(1, 20, 0xdead);
        guard.register(1, 20, 0xbbbb);
        let free_errs = guard.rollback_now();
        assert_eq!(free_errs.len(), 1);
        assert_eq!(free_errs[0].rank_idx, 1);
        assert_eq!(free_errs[0].device_ptr, 0xdead);
        assert_eq!(guard.deferred_free_errors().len(), 1);
        drop(guard);
        assert_eq!(freed_ptrs.len(), 3);
    }
}

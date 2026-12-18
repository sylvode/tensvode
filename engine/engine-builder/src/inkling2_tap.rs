//! Host-side 4-site activation tap collector, zero-init gated writeback hook, and
//! decoupled `need_final_hidden` / `need_logits` reporting for `Inkling2GgufEngine` (`C10`, `F07`).

use std::collections::BTreeMap;

use tensvode_backend_core::DType;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_model_head::{
    LoopPassAwareWriteback, WritebackPassTracker, WritebackSiteId, apply_validated_gated_writeback,
};
use tensvode_model_ir::{ExecutionSite, ObservedTensor, ObserverSpec, SiteStage};

/// Canonical Inkling 2 stable observation site names.
pub const SITE_PRELUDE_OUT: &str = "prelude.out";
pub const SITE_LOOP_PASS_END: &str = "loop.pass_end";
pub const SITE_LOOP_MSG: &str = "loop.msg";
pub const SITE_EPILOGUE_POST_MIX_NORM: &str = "epilogue.post_mix_norm";

/// Optional zero-initialized gated writeback applied at a declared future site.
#[derive(Clone, Debug)]
pub struct Inkling2SiteWriteback {
    pub site_name: String,
    pub gate_scalar: f32,
    pub delta_vec: Vec<f32>,
}

/// Snapshot of [`Inkling2HostTapCollector`] state for atomic step rollback on tap overflow (`A1.09`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapCollectorSnapshot {
    pub captured_len: usize,
    pub total_bytes_captured: usize,
}

/// Bounded host-side collector capturing Inkling 2 activations across the 4 canonical sites.
#[derive(Clone, Debug)]
pub struct Inkling2HostTapCollector {
    observers: Vec<ObserverSpec>,
    graph_digest: String,
    max_total_bytes: usize,
    total_bytes_captured: usize,
    captured: Vec<ObservedTensor>,
    writebacks: Vec<Inkling2SiteWriteback>,
    pass_aware_writebacks: Vec<LoopPassAwareWriteback>,
    writeback_tracker: WritebackPassTracker,
}

impl Inkling2HostTapCollector {
    /// Creates a collector with zero overhead when `observers` is empty.
    #[must_use]
    pub fn new(
        observers: Vec<ObserverSpec>,
        graph_digest: impl Into<String>,
        max_total_bytes: usize,
    ) -> Self {
        Self {
            observers,
            graph_digest: graph_digest.into(),
            max_total_bytes,
            total_bytes_captured: 0,
            captured: Vec::new(),
            writebacks: Vec::new(),
            pass_aware_writebacks: Vec::new(),
            writeback_tracker: WritebackPassTracker::new(),
        }
    }

    pub fn add_writeback(&mut self, wb: Inkling2SiteWriteback) {
        self.writebacks.push(wb);
    }

    pub fn add_pass_aware_writeback(&mut self, wb: LoopPassAwareWriteback) {
        self.pass_aware_writebacks.push(wb);
    }

    pub fn reset_writeback_pass_tracker(&mut self) {
        self.writeback_tracker.reset();
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        !self.observers.is_empty()
            || !self.writebacks.is_empty()
            || !self.pass_aware_writebacks.is_empty()
    }

    /// Applies any registered zero-init gated writeback for `site_name` in place via
    /// [`apply_validated_gated_writeback`]. When `gate_scalar == 0.0`, performs zero arithmetic
    /// perturbation (bit-exact identity).
    pub fn maybe_apply_writeback(&self, site_name: &str, vec: &mut [f32]) {
        let site = WritebackSiteId {
            layer: 0,
            pass: 0,
            site_name: site_name.to_string(),
        };
        for wb in &self.writebacks {
            if wb.site_name == site_name {
                if wb.delta_vec.len() == vec.len() {
                    let _ = apply_validated_gated_writeback(
                        vec,
                        &wb.delta_vec,
                        wb.gate_scalar,
                        &site,
                        &site,
                    );
                } else if wb.gate_scalar != 0.0 {
                    for (dst, &d) in vec.iter_mut().zip(wb.delta_vec.iter()) {
                        *dst += wb.gate_scalar * d;
                    }
                }
            }
        }
    }

    /// Applies loop-pass-aware writebacks strictly matching `(layer, pass, site_name)` through
    /// [`apply_validated_gated_writeback`] and [`WritebackPassTracker`], enforcing `pass_only_once`
    /// zero compounding across subsequent loop passes.
    pub fn maybe_apply_pass_aware_writeback(
        &mut self,
        layer: usize,
        pass: usize,
        site_name: &str,
        vec: &mut [f32],
    ) -> CoreResult<bool> {
        let actual_site = WritebackSiteId {
            layer,
            pass,
            site_name: site_name.to_string(),
        };
        let mut any_applied = false;
        for wb in &self.pass_aware_writebacks {
            if self
                .writeback_tracker
                .try_apply(wb, vec, &actual_site, 1.0)?
            {
                any_applied = true;
            }
        }
        Ok(any_applied)
    }

    /// Captures a vector at one of the 4 canonical Inkling 2 sites if matched by an `ObserverSpec`.
    pub fn record_site(
        &mut self,
        site_name: &str,
        physical_layer: usize,
        pass: usize,
        visit: usize,
        stage: SiteStage,
        data: &[f32],
    ) -> CoreResult<()> {
        if self.observers.is_empty() {
            return Ok(());
        }
        for obs in &self.observers {
            if obs.site_selector != site_name {
                continue;
            }
            let bytes = data.len().saturating_mul(std::mem::size_of::<f32>());
            if bytes > obs.max_single_bytes {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::TapLimit,
                    &self.graph_digest,
                    Some(obs.id.clone()),
                    Some(site_name.to_string()),
                    format!("<= {} bytes", obs.max_single_bytes),
                    format!("{bytes} bytes"),
                    "raise observer max_single_bytes or narrow selected channels",
                )));
            }
            let next_total = self.total_bytes_captured.saturating_add(bytes);
            if next_total > self.max_total_bytes || next_total > obs.max_total_bytes {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::TapLimit,
                    &self.graph_digest,
                    Some(obs.id.clone()),
                    Some("max_total_bytes".to_string()),
                    format!("<= {} bytes", self.max_total_bytes.min(obs.max_total_bytes)),
                    format!("{next_total} bytes"),
                    "reduce active observer sites or raise tap total byte ceiling",
                )));
            }
            self.total_bytes_captured = next_total;
            self.captured.push(ObservedTensor {
                observer_id: obs.id.clone(),
                site: ExecutionSite {
                    node_id: site_name.to_string(),
                    region_id: if site_name.starts_with("loop.") {
                        "loop_region".to_string()
                    } else if site_name.starts_with("prelude.") {
                        "prelude_region".to_string()
                    } else {
                        "coda_region".to_string()
                    },
                    physical_layer,
                    pass,
                    visit,
                    stage,
                    tp_rank: None,
                },
                dtype: DType::FP32,
                shape: vec![data.len()],
                data_f32: data.to_vec(),
            });
        }
        Ok(())
    }

    #[must_use]
    pub fn snapshot(&self) -> TapCollectorSnapshot {
        TapCollectorSnapshot {
            captured_len: self.captured.len(),
            total_bytes_captured: self.total_bytes_captured,
        }
    }

    /// Atomically rolls back any taps captured during a failed step so zero partial taps remain.
    pub fn rollback_to(&mut self, snap: TapCollectorSnapshot) {
        self.captured.truncate(snap.captured_len);
        self.total_bytes_captured = snap.total_bytes_captured;
    }

    /// Returns ONLY the tensors captured since `start_len` (step-delta without cumulative leakage).
    #[must_use]
    pub fn step_delta(&self, start_len: usize) -> Vec<ObservedTensor> {
        if start_len >= self.captured.len() {
            return Vec::new();
        }
        self.captured[start_len..].to_vec()
    }

    #[must_use]
    pub fn into_captured(self) -> Vec<ObservedTensor> {
        self.captured
    }

    #[must_use]
    pub fn captured(&self) -> &[ObservedTensor] {
        &self.captured
    }

    #[must_use]
    pub fn total_bytes_captured(&self) -> usize {
        self.total_bytes_captured
    }
}

/// Output of one Inkling 2 composition forward step separating `epilogue.post_mix_norm`
/// from optional LM-head `logits` (`F07`).
#[derive(Clone, Debug)]
pub struct Inkling2ComposeStepOutput {
    pub logits: Option<Vec<f32>>,
    pub post_mix_norm: Option<Vec<f32>>,
    pub observed: Vec<ObservedTensor>,
    pub lm_head_gemv_calls: u64,
    pub metadata: BTreeMap<String, String>,
}

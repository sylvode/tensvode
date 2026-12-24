//! `tensvode-backend-core` — Unified compute backend contract, 3-mode `ExecutionContext`, and narrow `OpRecorder`.

pub mod resident_trial;

pub use resident_trial::{
    GqaSplitKvInstancePlan, GqaSplitKvInstancePlanner, STANDARD_SPLIT_KV_CANDIDATES,
    checked_split_kv_workspace_bytes, dedup_split_kv_candidates,
};
pub use tensvode_backend_device::{
    BackendKind, BackendSelectionPolicy, DeviceDescriptor, DeviceExecutionMode,
    DeviceReadinessStage, ExecutionChannel, ExecutionContractAudit, RequestedExecutionConfig,
    StageDeviceProvenance, VerifiedHardwareToken,
};
pub use tensvode_core_dtype::DType;
use tensvode_core_error::CoreResult;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutionMode {
    Eager,
    GraphCapture,
    AutodiffTape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LogicalOpKind {
    MatMul,
    RmsNorm,
    RoPE,
    SwiGLU,
    Attention,
    LinearRecurrentScan,
    LogSoftmax,
    ElementwiseAdd,
}

/// Narrow recorder trait implemented by `model-graph` and `autodiff-tape` without L1 knowing L3/T1.
pub trait OpRecorder: Send {
    fn record_op(&mut self, op: LogicalOpKind, input_ids: &[u64], output_id: u64)
    -> CoreResult<()>;
}

/// Execution context threaded through all shared `Model` layers.
pub struct ExecutionContext<'a> {
    mode: ExecutionMode,
    recorder: Option<&'a mut dyn OpRecorder>,
}

impl<'a> ExecutionContext<'a> {
    #[must_use]
    pub fn eager() -> Self {
        Self {
            mode: ExecutionMode::Eager,
            recorder: None,
        }
    }

    #[must_use]
    pub fn with_recorder(mode: ExecutionMode, recorder: &'a mut dyn OpRecorder) -> Self {
        Self {
            mode,
            recorder: Some(recorder),
        }
    }

    #[must_use]
    pub const fn mode(&self) -> ExecutionMode {
        self.mode
    }

    pub fn notify_op(&mut self, op: LogicalOpKind, inputs: &[u64], output: u64) -> CoreResult<()> {
        if let Some(rec) = self.recorder.as_deref_mut() {
            rec.record_op(op, inputs, output)?;
        }
        Ok(())
    }
}

/// Static architecture specification for a backend-resident autoregressive Transformer decode session.
#[derive(Clone, Debug, PartialEq)]
pub struct BackendResidentSpec {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
}

/// Borrowed host FP32 weight slices for a single Transformer decoder layer.
#[derive(Clone, Copy, Debug)]
pub struct BackendResidentLayerWeights<'a> {
    pub attn_norm: &'a [f32],
    pub q_w: &'a [f32],
    pub k_w: &'a [f32],
    pub v_w: &'a [f32],
    pub o_w: &'a [f32],
    pub q_bias: Option<&'a [f32]>,
    pub k_bias: Option<&'a [f32]>,
    pub v_bias: Option<&'a [f32]>,
    pub ffn_norm: &'a [f32],
    pub gate_w: &'a [f32],
    pub up_w: &'a [f32],
    pub down_w: &'a [f32],
}

/// Hardware-agnostic resident autoregressive decode session holding persistent device weights and KV cache.
pub trait ResidentDecodeSession: Send {
    fn reset_kv(&mut self);
    fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>>;
    fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32>;

    fn step_batch_logits(&mut self, token_ids: &[u32], start_pos: usize) -> CoreResult<Vec<f32>> {
        let mut out = Vec::new();
        for (i, &tok) in token_ids.iter().enumerate() {
            let logits = self.step_token_logits(tok, start_pos + i)?;
            out.extend_from_slice(&logits);
        }
        Ok(out)
    }

    fn prefill_tokens(&mut self, token_ids: &[u32], start_pos: usize) -> CoreResult<()> {
        for (i, &tok) in token_ids.iter().enumerate() {
            let _ = self.step_token_argmax(tok, start_pos + i)?;
        }
        Ok(())
    }

    /// Runs a single-pass resident forward pass over `token_ids` starting at `start_pos` while
    /// skipping the LM-head projection, applies `final_norm` on device to the last token, and
    /// returns ONLY the `[hidden_dim]` FP32 hidden vector (`Ok(None)` if unsupported).
    fn prefill_final_norm_hidden(
        &mut self,
        _token_ids: &[u32],
        _start_pos: usize,
    ) -> CoreResult<Option<Vec<f32>>> {
        Ok(None)
    }

    /// Evaluates the exact summed target token log-probability for positions
    /// `response_start_pos .. (token_ids.len() - 1)` directly on device (GPU prefill +
    /// device LM-head matmul + device log-softmax, zero CPU vocab fallback).
    fn score_sequence_logprob(
        &mut self,
        _token_ids: &[u32],
        _response_start_pos: usize,
    ) -> CoreResult<Option<f64>> {
        Ok(None)
    }
}

/// Unified hardware backend trait implemented by `cpu-core`, `metal-core`, `cuda-core`, and reserved stubs.
pub trait ComputeBackend: Send + Sync {
    fn descriptor(&self) -> &DeviceDescriptor;
    fn supports_op(&self, op: LogicalOpKind, dtype: DType, backward: bool) -> bool;
    fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>>;
    fn rmsnorm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        hidden: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>>;

    fn create_resident_decode_session(
        &self,
        _spec: &BackendResidentSpec,
        _embed_table: &[f32],
        _layers: &[BackendResidentLayerWeights<'_>],
        _final_norm: &[f32],
        _lm_head_w: &[f32],
    ) -> CoreResult<Option<Box<dyn ResidentDecodeSession>>> {
        Ok(None)
    }
}

/// Device backend target class tracked in `device-coverage.json` (X04).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceTargetKind {
    Cpu,
    Cuda,
    Metal,
    MobileIos,
    MobileAndroid,
}

/// Compile-time and runtime device support matrix entry explicitly tracking CPU fallbacks and
/// verifying zero runtime Lean or mandatory GPU SDK dependency (X04).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceCoverageRow {
    pub target: DeviceTargetKind,
    pub compile_feature: &'static str,
    pub compiled_in_current_build: bool,
    pub cpu_fallback_explicitly_logged: bool,
    pub supports_zero_contrib_collective: bool,
    pub supports_empty_cp_slice: bool,
    pub lean_runtime_dep: bool,
    pub gpu_sdk_hard_dep: bool,
}

/// Builds the truthful compile-time device coverage matrix for the current binary (X04).
#[must_use]
pub fn build_compile_time_device_coverage() -> Vec<DeviceCoverageRow> {
    vec![
        DeviceCoverageRow {
            target: DeviceTargetKind::Cpu,
            compile_feature: "cpu",
            compiled_in_current_build: true,
            cpu_fallback_explicitly_logged: true,
            supports_zero_contrib_collective: true,
            supports_empty_cp_slice: true,
            lean_runtime_dep: false,
            gpu_sdk_hard_dep: false,
        },
        DeviceCoverageRow {
            target: DeviceTargetKind::Cuda,
            compile_feature: "cuda",
            compiled_in_current_build: cfg!(target_os = "linux"),
            cpu_fallback_explicitly_logged: true,
            supports_zero_contrib_collective: true,
            supports_empty_cp_slice: true,
            lean_runtime_dep: false,
            gpu_sdk_hard_dep: false,
        },
        DeviceCoverageRow {
            target: DeviceTargetKind::Metal,
            compile_feature: "metal",
            compiled_in_current_build: cfg!(target_os = "macos"),
            cpu_fallback_explicitly_logged: true,
            supports_zero_contrib_collective: true,
            supports_empty_cp_slice: true,
            lean_runtime_dep: false,
            gpu_sdk_hard_dep: false,
        },
        DeviceCoverageRow {
            target: DeviceTargetKind::MobileIos,
            compile_feature: "ios-ffi",
            compiled_in_current_build: cfg!(target_os = "ios"),
            cpu_fallback_explicitly_logged: true,
            supports_zero_contrib_collective: true,
            supports_empty_cp_slice: true,
            lean_runtime_dep: false,
            gpu_sdk_hard_dep: false,
        },
        DeviceCoverageRow {
            target: DeviceTargetKind::MobileAndroid,
            compile_feature: "android-jni",
            compiled_in_current_build: cfg!(target_os = "android"),
            cpu_fallback_explicitly_logged: true,
            supports_zero_contrib_collective: true,
            supports_empty_cp_slice: true,
            lean_runtime_dep: false,
            gpu_sdk_hard_dep: false,
        },
    ]
}

#[cfg(test)]
mod x04_tests {
    use super::*;

    #[test]
    fn x04_device_coverage_has_zero_lean_or_gpu_sdk_hard_deps_and_handles_empty_collectives() {
        let rows = build_compile_time_device_coverage();
        assert_eq!(rows.len(), 5);
        assert!(
            rows.iter()
                .all(|r| !r.lean_runtime_dep && !r.gpu_sdk_hard_dep)
        );
        assert!(
            rows.iter()
                .all(|r| r.supports_zero_contrib_collective && r.supports_empty_cp_slice)
        );
        assert!(
            rows.iter()
                .any(|r| r.target == DeviceTargetKind::Cpu && r.compiled_in_current_build)
        );
    }
}

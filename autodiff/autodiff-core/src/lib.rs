//! `tensvode-autodiff-core` — `AutodiffBackend<B: ComputeBackend>` decorator, `no_grad`
//! zero-overhead inference stripping, and unified reverse-mode autodiff facade.

use tensvode_backend_core::{ComputeBackend, ExecutionContext, LogicalOpKind};
use tensvode_backend_device::DeviceDescriptor;
use tensvode_core_dtype::DType;
use tensvode_core_error::CoreResult;

pub use tensvode_autodiff_checkpoint::{
    CheckpointRngCursor, CheckpointSegmentPlan, checkpoint_segment, plan_activation_checkpoints,
    recompute_checkpoint_segment_with_rng,
};
pub use tensvode_autodiff_grad::{GradStore, backward};
pub use tensvode_autodiff_higher::{
    ScaledBackwardReport, backward_with_loss_scale, directional_derivative_fd,
    hessian_vector_product_fd,
};
pub use tensvode_autodiff_nn::{var_global_cross_entropy, var_rmsnorm, var_swiglu};
pub use tensvode_autodiff_ops::{var_add, var_matmul, var_mul, var_scale, var_sum_all};
pub use tensvode_autodiff_recurrent::{var_chunked_recurrent_bptt, var_linear_recurrent_scan};
pub use tensvode_autodiff_tape::{AutodiffTape, TapeOp, VarId};

/// Controls whether reverse-mode Wengert tape recording is active or stripped at zero graph cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutodiffMode {
    InferenceNoGrad,
    RecordReverseTape,
}

/// Decorator over any `B: ComputeBackend` allowing seamless stripping of autodiff tape recording
/// when entering evaluation / inference phases without altering underlying kernel dispatch.
pub struct AutodiffBackend<B: ComputeBackend> {
    inner: B,
    mode: AutodiffMode,
    active_tape: AutodiffTape,
}

impl<B: ComputeBackend> AutodiffBackend<B> {
    #[must_use]
    pub fn new_training(inner: B) -> Self {
        Self {
            inner,
            mode: AutodiffMode::RecordReverseTape,
            active_tape: AutodiffTape::new(),
        }
    }

    #[must_use]
    pub fn new_inference_no_grad(inner: B) -> Self {
        Self {
            inner,
            mode: AutodiffMode::InferenceNoGrad,
            active_tape: AutodiffTape::new(),
        }
    }

    #[must_use]
    pub const fn mode(&self) -> AutodiffMode {
        self.mode
    }

    #[must_use]
    pub const fn is_grad_enabled(&self) -> bool {
        matches!(self.mode, AutodiffMode::RecordReverseTape)
    }

    /// Strips the autodiff decorator down to the raw inference `ComputeBackend`.
    #[must_use]
    pub fn strip_for_inference(self) -> B {
        self.inner
    }

    /// Runs a closure with `InferenceNoGrad` temporarily enforced (e.g., validation / teacher pass),
    /// guaranteeing zero new grad-requiring nodes on `active_tape` and restoring the prior mode on exit.
    pub fn with_no_grad<R, F: FnOnce(&mut Self) -> CoreResult<R>>(
        &mut self,
        f: F,
    ) -> CoreResult<R> {
        let prev = self.mode;
        self.mode = AutodiffMode::InferenceNoGrad;
        let res = f(self);
        self.mode = prev;
        res
    }

    pub fn record_leaf(&mut self, values: Vec<f64>, requested_grad: bool) -> VarId {
        let effective_grad = self.is_grad_enabled() && requested_grad;
        self.active_tape.leaf(values, effective_grad)
    }

    pub fn reset_step_tape(&mut self) {
        self.active_tape = AutodiffTape::new();
    }

    #[must_use]
    pub const fn tape(&self) -> &AutodiffTape {
        &self.active_tape
    }

    pub fn tape_mut(&mut self) -> &mut AutodiffTape {
        &mut self.active_tape
    }

    #[must_use]
    pub const fn inner_backend(&self) -> &B {
        &self.inner
    }
}

impl<B: ComputeBackend> ComputeBackend for AutodiffBackend<B> {
    fn descriptor(&self) -> &DeviceDescriptor {
        self.inner.descriptor()
    }

    fn supports_op(&self, op: LogicalOpKind, dtype: DType, backward: bool) -> bool {
        self.inner.supports_op(op, dtype, backward)
    }

    fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        self.inner.matmul_f32(a, b, m, k, n, ctx)
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        hidden: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        self.inner.rmsnorm_f32(x, weight, eps, hidden, ctx)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_device::BackendKind;
    use tensvode_core_types::{ByteSize, DeviceId};

    struct DummyBackend {
        desc: DeviceDescriptor,
    }
    impl DummyBackend {
        fn new() -> Self {
            Self {
                desc: DeviceDescriptor {
                    id: DeviceId(0),
                    generation: 1,
                    kind: BackendKind::Cpu,
                    name: "dummy-cpu".to_string(),
                    arch_tag: "x86_64".to_string(),
                    unified_memory: true,
                    total_memory: ByteSize(1024 * 1024),
                    warp_or_simd_width: 8,
                    supported_dtypes: vec![DType::FP32],
                },
            }
        }
    }
    impl ComputeBackend for DummyBackend {
        fn descriptor(&self) -> &DeviceDescriptor {
            &self.desc
        }
        fn supports_op(&self, _op: LogicalOpKind, dtype: DType, _backward: bool) -> bool {
            dtype == DType::FP32
        }
        fn matmul_f32(
            &self,
            a: &[f32],
            b: &[f32],
            m: usize,
            k: usize,
            n: usize,
            _ctx: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            let mut c = vec![0.0; m * n];
            for r in 0..m {
                for col in 0..n {
                    for p in 0..k {
                        c[r * n + col] += a[r * k + p] * b[p * n + col];
                    }
                }
            }
            Ok(c)
        }
        fn rmsnorm_f32(
            &self,
            x: &[f32],
            _w: &[f32],
            _eps: f32,
            _hidden: usize,
            _ctx: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            Ok(x.to_vec())
        }
    }

    #[test]
    fn autodiff_backend_strips_grad_recording_under_with_no_grad_and_restores_mode() {
        let mut ad = AutodiffBackend::new_training(DummyBackend::new());
        let v_train = ad.record_leaf(vec![1.0, 2.0], true);
        assert!(ad.tape().node(v_train).unwrap().requires_grad);

        let v_eval = ad
            .with_no_grad(|ctx| Ok(ctx.record_leaf(vec![3.0, 4.0], true)))
            .unwrap();
        assert!(!ad.tape().node(v_eval).unwrap().requires_grad);
        assert!(ad.is_grad_enabled());

        let mut exec_ctx = ExecutionContext::eager();
        let prod = ad
            .matmul_f32(&[1.0, 2.0], &[3.0, 4.0], 1, 2, 1, &mut exec_ctx)
            .unwrap();
        assert_eq!(prod, vec![11.0]);

        let raw = ad.strip_for_inference();
        assert_eq!(raw.descriptor().kind, BackendKind::Cpu);
    }
}

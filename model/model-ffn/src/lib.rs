//! `tensvode-model-ffn` — Dense feed-forward blocks (`SwiGLU`, `GeGLU`) and residual scaling topology.

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_activation::{apply_geglu, apply_swiglu};
use tensvode_model_linear::LinearLayer;

#[derive(Clone, Debug)]
pub struct SwiGluFfn {
    pub gate_proj: LinearLayer,
    pub up_proj: LinearLayer,
    pub down_proj: LinearLayer,
}

impl SwiGluFfn {
    pub fn forward(
        &self,
        x: &[f32],
        rows: usize,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        let gate = self.gate_proj.forward(x, rows, None, backend, ctx)?;
        let up = self.up_proj.forward(x, rows, None, backend, ctx)?;
        let act = apply_swiglu(&gate, &up)?;
        self.down_proj.forward(&act, rows, None, backend, ctx)
    }

    /// Evaluates `residual + residual_scale * FFN(normed_x)` for deep sub-billion security architectures (e.g. `1 / sqrt(2 * num_layers)`).
    pub fn forward_with_scaled_residual(
        &self,
        normed_x: &[f32],
        residual: &[f32],
        residual_scale: f32,
        rows: usize,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        if normed_x.len() != residual.len() {
            return Err(CoreError::InvalidLayout(
                "SwiGluFfn residual length mismatch",
            ));
        }
        let delta = self.forward(normed_x, rows, backend, ctx)?;
        Ok(residual
            .iter()
            .zip(delta.iter())
            .map(|(&r, &d)| d.mul_add(residual_scale, r))
            .collect())
    }
}

#[derive(Clone, Debug)]
pub struct GeGluFfn {
    pub gate_proj: LinearLayer,
    pub up_proj: LinearLayer,
    pub down_proj: LinearLayer,
}

impl GeGluFfn {
    pub fn forward(
        &self,
        x: &[f32],
        rows: usize,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        let gate = self.gate_proj.forward(x, rows, None, backend, ctx)?;
        let up = self.up_proj.forward(x, rows, None, backend, ctx)?;
        let act = apply_geglu(&gate, &up)?;
        self.down_proj.forward(&act, rows, None, backend, ctx)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_device::{BackendKind, DeviceDescriptor};
    use tensvode_core_dtype::DType;
    use tensvode_core_types::{ByteSize, DeviceId};

    struct MiniBackend(DeviceDescriptor);
    impl ComputeBackend for MiniBackend {
        fn descriptor(&self) -> &DeviceDescriptor {
            &self.0
        }
        fn supports_op(&self, _: tensvode_backend_core::LogicalOpKind, _: DType, _: bool) -> bool {
            true
        }
        fn matmul_f32(
            &self,
            a: &[f32],
            b: &[f32],
            m: usize,
            k: usize,
            n: usize,
            _: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            let mut out = vec![0.0; m * n];
            for r in 0..m {
                for c in 0..n {
                    for p in 0..k {
                        out[r * n + c] += a[r * k + p] * b[p * n + c];
                    }
                }
            }
            Ok(out)
        }
        fn rmsnorm_f32(
            &self,
            x: &[f32],
            _: &[f32],
            _: f32,
            _: usize,
            _: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            Ok(x.to_vec())
        }
    }

    #[test]
    fn swiglu_ffn_with_scaled_residual_combines_cleanly() {
        let b = MiniBackend(DeviceDescriptor {
            id: DeviceId(0),
            generation: 1,
            kind: BackendKind::Cpu,
            name: "mini".to_string(),
            arch_tag: "scalar".to_string(),
            unified_memory: true,
            total_memory: ByteSize(1024),
            warp_or_simd_width: 1,
            supported_dtypes: vec![DType::FP32],
        });
        let id2 = LinearLayer {
            weight: vec![1.0, 0.0, 0.0, 1.0],
            in_features: 2,
            out_features: 2,
        };
        let ffn = SwiGluFfn {
            gate_proj: id2.clone(),
            up_proj: id2.clone(),
            down_proj: id2,
        };
        let mut ctx = ExecutionContext::eager();
        let res = ffn
            .forward_with_scaled_residual(&[0.0, 2.0], &[10.0, 10.0], 0.5, 1, &b, &mut ctx)
            .unwrap();
        assert!((res[0] - 10.0).abs() < 1e-6 && res[1] > 11.5);
    }
}

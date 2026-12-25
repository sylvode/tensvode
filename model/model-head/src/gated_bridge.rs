//! Shared gated low-rank residual bridge (`D06`, `F09`).
//!
//! Placed in `tensvode-model-head` (`data_model` domain) so `model-jam`, `distillation-feature`,
//! and `engine-plan` (`CrossModelBridge` / `LowRankBridge`) share one verified numerical kernel
//! without cross-layer dependency cycles:
//!   `delta = U * (V * x_src) + c`
//!   `y     = b + g * delta`
//! - Inference at `g == 0.0`: returns `b` bit-identically (preserving IEEE-754 `-0.0`).
//! - Training at `g == 0.0`: computes `delta` and exact analytical `dL/dg = <dL/dy, delta>`
//!   so zero-initialized gates open smoothly without short-circuiting gradients.

use tensvode_core_error::{CoreError, CoreResult};

/// Causal span and provenance alignment contract for two-input cross-model bridges (`D06`).
#[derive(Clone, Debug, PartialEq)]
pub struct SpanAlignmentSpec {
    pub source_span: (usize, usize),
    pub target_span: (usize, usize),
    pub source_digest: String,
    pub target_digest: String,
    pub source_site: String,
    pub target_site: String,
    pub device: String,
    pub precision: String,
    pub coverage_ratio: f64,
}

impl SpanAlignmentSpec {
    /// Verifies causal visibility (`source_span.1 <= target_span.1`), non-empty spans/digests,
    /// and valid coverage ratio in `(0.0, 1.0]`.
    pub fn validate_causal(&self) -> CoreResult<()> {
        if self.source_digest.trim().is_empty()
            || self.target_digest.trim().is_empty()
            || self.source_site.trim().is_empty()
            || self.target_site.trim().is_empty()
            || self.device.trim().is_empty()
            || self.precision.trim().is_empty()
        {
            return Err(CoreError::Config(
                "SpanAlignmentSpec requires non-empty digests, sites, device, and precision",
            ));
        }
        let (s0, s1) = self.source_span;
        let (t0, t1) = self.target_span;
        if s0 >= s1 || t0 >= t1 {
            return Err(CoreError::InvalidLayout(
                "SpanAlignmentSpec spans must be non-empty (start < end)",
            ));
        }
        if s1 > t1 {
            return Err(CoreError::ArtifactVerify(
                "future-span leakage rejected in SpanAlignmentSpec (source_end > target_end)",
            ));
        }
        if !self.coverage_ratio.is_finite()
            || self.coverage_ratio <= 0.0
            || self.coverage_ratio > 1.0
        {
            return Err(CoreError::NumericalFault(
                "SpanAlignmentSpec coverage_ratio must be finite in (0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Analytical gradients for [`GatedLowRankBridgeKernel::forward_train_and_backward`].
#[derive(Clone, Debug, PartialEq)]
pub struct GatedBridgeBackward {
    pub output: Vec<f32>,
    pub delta: Vec<f32>,
    pub d_base: Vec<f32>,
    pub d_source: Vec<f32>,
    pub d_v_mat: Vec<f32>,
    pub d_u_mat: Vec<f32>,
    pub d_bias: Vec<f32>,
    pub d_gate: f32,
}

/// Gated low-rank residual bridge: `y = b + g * (U * V * x_src + c)`.
/// `U` has shape `[dst_dim, rank]`, `V` has shape `[rank, src_dim]`, `c` (`bias`) has shape `[dst_dim]`.
#[derive(Clone, Debug, PartialEq)]
pub struct GatedLowRankBridgeKernel {
    pub src_dim: usize,
    pub dst_dim: usize,
    pub rank: usize,
    pub v_mat: Vec<f32>, // [rank, src_dim]
    pub u_mat: Vec<f32>, // [dst_dim, rank]
    pub bias: Vec<f32>,  // [dst_dim]
    pub gate: f32,
}

impl GatedLowRankBridgeKernel {
    /// Initializes `gate = 0.0`, `bias = 0.0`, and seeded non-zero `U`/`V` so `dL/dg != 0` at step 0
    /// while inference output at step 0 is bit-identical to `b`.
    pub fn try_new_zero_gate(
        src_dim: usize,
        dst_dim: usize,
        rank: usize,
        seed: u64,
    ) -> CoreResult<Self> {
        if src_dim == 0 || dst_dim == 0 || rank == 0 {
            return Err(CoreError::InvalidLayout(
                "GatedLowRankBridgeKernel requires positive src_dim, dst_dim, and rank",
            ));
        }
        let v_len = rank
            .checked_mul(src_dim)
            .ok_or(CoreError::InvalidLayout("bridge V shape overflow"))?;
        let u_len = dst_dim
            .checked_mul(rank)
            .ok_or(CoreError::InvalidLayout("bridge U shape overflow"))?;
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut draw = |scale: f32| -> f32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0;
            unit * scale
        };
        let v_scale = (1.0 / (src_dim as f32).sqrt()) * 0.25;
        let u_scale = (1.0 / (rank as f32).sqrt()) * 0.25;
        let v_mat = (0..v_len).map(|_| draw(v_scale)).collect();
        let u_mat = (0..u_len).map(|_| draw(u_scale)).collect();
        Ok(Self {
            src_dim,
            dst_dim,
            rank,
            v_mat,
            u_mat,
            bias: vec![0.0_f32; dst_dim],
            gate: 0.0,
        })
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.src_dim == 0
            || self.dst_dim == 0
            || self.rank == 0
            || self.v_mat.len() != self.rank * self.src_dim
            || self.u_mat.len() != self.dst_dim * self.rank
            || self.bias.len() != self.dst_dim
        {
            return Err(CoreError::InvalidLayout(
                "GatedLowRankBridgeKernel dimension mismatch",
            ));
        }
        if !self.gate.is_finite()
            || self
                .v_mat
                .iter()
                .chain(&self.u_mat)
                .chain(&self.bias)
                .any(|v| !v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "GatedLowRankBridgeKernel contains non-finite weights",
            ));
        }
        Ok(())
    }

    /// Computes `delta = U * (V * x_src) + c` in FP64 accumulation.
    pub fn compute_delta(&self, x_src: &[f32]) -> CoreResult<Vec<f32>> {
        self.validate()?;
        if x_src.len() != self.src_dim {
            return Err(CoreError::InvalidLayout(
                "GatedLowRankBridgeKernel x_src dimension mismatch",
            ));
        }
        if x_src.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite x_src in GatedLowRankBridgeKernel",
            ));
        }
        let mut lat = vec![0.0_f64; self.rank];
        for (r, slot) in lat.iter_mut().enumerate() {
            let v_row = &self.v_mat[r * self.src_dim..(r + 1) * self.src_dim];
            *slot = v_row
                .iter()
                .zip(x_src.iter())
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
        }
        let mut delta = Vec::with_capacity(self.dst_dim);
        for d in 0..self.dst_dim {
            let u_row = &self.u_mat[d * self.rank..(d + 1) * self.rank];
            let proj: f64 = u_row
                .iter()
                .zip(lat.iter())
                .map(|(&u, &z)| f64::from(u) * z)
                .sum();
            delta.push((proj + f64::from(self.bias[d])) as f32);
        }
        Ok(delta)
    }

    /// Inference residual composition `y = b + g * delta`.
    /// At `self.gate == 0.0`, returns `base.to_vec()` bit-for-bit identically (`D06` §6.2).
    pub fn forward_infer(&self, base: &[f32], x_src: &[f32]) -> CoreResult<Vec<f32>> {
        self.validate()?;
        if base.len() != self.dst_dim || x_src.len() != self.src_dim {
            return Err(CoreError::InvalidLayout(
                "GatedLowRankBridgeKernel forward_infer dimension mismatch",
            ));
        }
        if base.iter().chain(x_src.iter()).any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite input in GatedLowRankBridgeKernel::forward_infer",
            ));
        }
        if self.gate == 0.0 {
            return Ok(base.to_vec());
        }
        let delta = self.compute_delta(x_src)?;
        let g = f64::from(self.gate);
        Ok(base
            .iter()
            .zip(delta.iter())
            .map(|(&b, &d)| (f64::from(b) + g * f64::from(d)) as f32)
            .collect())
    }

    /// Two-input causal aligned inference execution for `CrossModelBridge` (`D06`).
    pub fn forward_aligned_infer(
        &self,
        base: &[f32],
        x_src: &[f32],
        alignment: &SpanAlignmentSpec,
    ) -> CoreResult<Vec<f32>> {
        alignment.validate_causal()?;
        self.forward_infer(base, x_src)
    }

    /// Full training forward + analytical backward pass (`d_out` is `dL/dy` of length `dst_dim`).
    /// Never short-circuits when `gate == 0.0`: computes `delta` and exact `d_gate`.
    pub fn forward_train_and_backward(
        &self,
        base: &[f32],
        x_src: &[f32],
        d_out: &[f32],
    ) -> CoreResult<GatedBridgeBackward> {
        self.validate()?;
        if base.len() != self.dst_dim || x_src.len() != self.src_dim || d_out.len() != self.dst_dim
        {
            return Err(CoreError::InvalidLayout(
                "GatedLowRankBridgeKernel backward dimension mismatch",
            ));
        }
        if base
            .iter()
            .chain(x_src.iter())
            .chain(d_out.iter())
            .any(|v| !v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "non-finite tensor in GatedLowRankBridgeKernel::forward_train_and_backward",
            ));
        }
        // z = V * x_src  ([rank])
        let mut z = vec![0.0_f64; self.rank];
        for (r, slot) in z.iter_mut().enumerate() {
            let v_row = &self.v_mat[r * self.src_dim..(r + 1) * self.src_dim];
            *slot = v_row
                .iter()
                .zip(x_src.iter())
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
        }
        // delta = U * z + bias ([dst_dim])
        let mut delta = vec![0.0_f32; self.dst_dim];
        let mut output = vec![0.0_f32; self.dst_dim];
        let g = f64::from(self.gate);
        for d in 0..self.dst_dim {
            let u_row = &self.u_mat[d * self.rank..(d + 1) * self.rank];
            let proj: f64 = u_row
                .iter()
                .zip(z.iter())
                .map(|(&u, &zr)| f64::from(u) * zr)
                .sum();
            let del = proj + f64::from(self.bias[d]);
            delta[d] = del as f32;
            output[d] = if self.gate == 0.0 {
                base[d]
            } else {
                (f64::from(base[d]) + g * del) as f32
            };
        }

        // d_gate = sum_d d_out[d] * delta[d]
        let d_gate: f64 = d_out
            .iter()
            .zip(delta.iter())
            .map(|(&dy, &del)| f64::from(dy) * f64::from(del))
            .sum();

        // d_delta[d] = gate * d_out[d]
        let d_delta: Vec<f64> = d_out.iter().map(|&dy| g * f64::from(dy)).collect();
        let d_bias: Vec<f32> = d_delta.iter().map(|&dd| dd as f32).collect();

        // d_u_mat[d, r] = d_delta[d] * z[r]; d_z[r] = sum_d U[d, r] * d_delta[d]
        let mut d_u_mat = vec![0.0_f32; self.dst_dim * self.rank];
        let mut d_z = vec![0.0_f64; self.rank];
        for d in 0..self.dst_dim {
            let dd = d_delta[d];
            for r in 0..self.rank {
                d_u_mat[d * self.rank + r] = (dd * z[r]) as f32;
                d_z[r] += f64::from(self.u_mat[d * self.rank + r]) * dd;
            }
        }

        // d_v_mat[r, s] = d_z[r] * x_src[s]; d_source[s] = sum_r V[r, s] * d_z[r]
        let mut d_v_mat = vec![0.0_f32; self.rank * self.src_dim];
        let mut d_source_f64 = vec![0.0_f64; self.src_dim];
        for r in 0..self.rank {
            let dzr = d_z[r];
            for s in 0..self.src_dim {
                d_v_mat[r * self.src_dim + s] = (dzr * f64::from(x_src[s])) as f32;
                d_source_f64[s] += f64::from(self.v_mat[r * self.src_dim + s]) * dzr;
            }
        }
        let d_source = d_source_f64.into_iter().map(|v| v as f32).collect();

        Ok(GatedBridgeBackward {
            output,
            delta,
            d_base: d_out.to_vec(),
            d_source,
            d_v_mat,
            d_u_mat,
            d_bias,
            d_gate: d_gate as f32,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn zero_gate_is_bit_exact_and_training_has_nonzero_gate_gradient() {
        let br = GatedLowRankBridgeKernel::try_new_zero_gate(6, 4, 3, 2026).unwrap();
        let base = vec![-0.0_f32, 0.25, -1.5, 3.125];
        let src = vec![0.4_f32, -0.7, 1.1, 0.2, -0.9, 0.5];
        let y = br.forward_infer(&base, &src).unwrap();
        for (a, b) in base.iter().zip(y.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "g=0 must preserve IEEE-754 bits");
        }
        let d_out = vec![0.5_f32, -0.3, 0.8, -0.2];
        let bwd = br.forward_train_and_backward(&base, &src, &d_out).unwrap();
        assert!(
            bwd.d_gate.abs() > 1e-4,
            "d_gate at g=0 must be non-zero: {}",
            bwd.d_gate
        );

        // Central finite-difference verification of d_gate
        let eps = 1e-3_f32;
        let mut br_p = br.clone();
        br_p.gate = eps;
        let mut br_m = br;
        br_m.gate = -eps;
        let yp = br_p.forward_infer(&base, &src).unwrap();
        let ym = br_m.forward_infer(&base, &src).unwrap();
        let lp: f64 = yp
            .iter()
            .zip(d_out.iter())
            .map(|(&v, &g)| f64::from(v) * f64::from(g))
            .sum();
        let lm: f64 = ym
            .iter()
            .zip(d_out.iter())
            .map(|(&v, &g)| f64::from(v) * f64::from(g))
            .sum();
        let fd = ((lp - lm) / (2.0 * f64::from(eps))) as f32;
        assert!((bwd.d_gate - fd).abs() <= 1e-4, "{} vs {}", bwd.d_gate, fd);
    }
}

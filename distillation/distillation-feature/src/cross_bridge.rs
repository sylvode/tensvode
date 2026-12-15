//! Cross-family span-aligned gated low-rank feature bridge (`A3.05`):
//! `h_out = h_base + g * (U (V h_source) + b)` with zero-gate identity, single-factor
//! non-zero `U`/`V` initialization so opening `g` immediately receives non-zero gradients,
//! strict causal span & length validation, and `NoBridge` / `RandomBridge` / `LearnedBridge` controls.

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

/// Provenance & causal alignment record pairing a source-family span with a target-family position.
#[derive(Clone, Debug, PartialEq)]
pub struct SpanAlignmentRecord {
    /// Half-open byte/event span `[start, end)` in the shared source text/event stream.
    pub source_span: (usize, usize),
    /// Half-open target span `[start, end)` whose `end` is the causal target position.
    pub target_span: (usize, usize),
    pub source_tokenizer_digest: String,
    pub target_tokenizer_digest: String,
    pub source_layer: usize,
    pub source_pass: usize,
    pub target_layer: usize,
    pub target_pass: usize,
    pub alignment_method: String,
    /// Fraction of target tokens covered by valid source span mapping (`(0.0, 1.0]`).
    pub coverage_ratio: f64,
}

impl SpanAlignmentRecord {
    /// Enforces causal non-leakage (`source_end <= target_pos`), non-empty valid spans,
    /// non-empty tokenizer digests, and positive alignment coverage (`coverage_ratio > 0`).
    pub fn causal_check(&self) -> CoreResult<()> {
        if self.source_tokenizer_digest.trim().is_empty()
            || self.target_tokenizer_digest.trim().is_empty()
            || self.alignment_method.trim().is_empty()
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                "",
                None,
                Some("span_alignment".to_string()),
                "non-empty source/target tokenizer digests and alignment_method",
                "missing digest or alignment_method",
                "bind both family tokenizer digests before bridging hidden states",
            )));
        }
        let (s_start, s_end) = self.source_span;
        let (t_start, t_end) = self.target_span;
        if s_start >= s_end || t_start >= t_end {
            return Err(CoreError::InvalidLayout(
                "SpanAlignmentRecord requires non-empty half-open spans (start < end)",
            ));
        }
        if s_end > t_end {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                "",
                None,
                Some("causal_span".to_string()),
                format!("source_end <= target_pos ({t_end})"),
                format!("source_end={s_end} > target_pos={t_end}"),
                "reject future-leaking source spans whose end exceeds causal target position",
            )));
        }
        if !self.coverage_ratio.is_finite()
            || self.coverage_ratio <= 0.0
            || self.coverage_ratio > 1.0
        {
            return Err(CoreError::InvalidLayout(
                "unmapped span rejected: coverage_ratio must be finite in (0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Forward + analytical backward outputs for [`GatedLowRankBridge`].
#[derive(Clone, Debug, PartialEq)]
pub struct GatedBridgeFwdBwd {
    pub h_out: Vec<f32>,
    pub delta: Vec<f32>,
    pub d_h_base: Vec<f32>,
    pub d_h_source: Vec<f32>,
    pub d_gate: f32,
    pub d_u: Vec<f32>,
    pub d_v: Vec<f32>,
    pub d_bias: Vec<f32>,
}

/// Gated low-rank cross-family residual bridge:
/// `h_out = h_base + gate * (U (V h_source) + bias)`
/// where `V: [rank, src_dim]`, `U: [dst_dim, rank]`, `bias: [dst_dim]`.
/// `gate` initializes to exact `0.0` while `U` and `V` initialize non-zero (single-factor zero at
/// `gate` ONLY) so `gate == 0.0` is bit-for-bit identity on `h_base` AND `dL/dgate` is immediately
/// non-zero at step 0!
#[derive(Clone, Debug, PartialEq)]
pub struct GatedLowRankBridge {
    pub src_dim: usize,
    pub dst_dim: usize,
    pub rank: usize,
    /// `V` matrix `[rank, src_dim]` (row-major).
    pub v_mat: Vec<f32>,
    /// `U` matrix `[dst_dim, rank]` (row-major).
    pub u_mat: Vec<f32>,
    /// Output bias `[dst_dim]`.
    pub bias: Vec<f32>,
    /// Scalar residual gate initialized to exact `0.0`.
    pub gate: f32,
}

impl GatedLowRankBridge {
    /// Creates a deterministic bridge with `gate == 0.0` and non-zero bounded `U`, `V`.
    pub fn new_zero_gate(
        src_dim: usize,
        dst_dim: usize,
        rank: usize,
        seed: u64,
    ) -> CoreResult<Self> {
        if src_dim == 0 || dst_dim == 0 || rank == 0 {
            return Err(CoreError::InvalidLayout(
                "GatedLowRankBridge requires src_dim, dst_dim, rank >= 1",
            ));
        }
        let v_scale = (1.0_f32 / (src_dim as f32).sqrt()).min(0.25);
        let u_scale = (1.0_f32 / (rank as f32).sqrt()).min(0.25);
        let mut rng = seed ^ 0xA305_9E37_79B9_7F4A;
        let mut next_signed = || -> f32 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1_u32 << 24) as f32);
            let val = u * 2.0 - 1.0;
            if val.abs() < 0.05 { 0.25 } else { val }
        };
        let v_mat: Vec<f32> = (0..rank * src_dim)
            .map(|_| next_signed() * v_scale)
            .collect();
        let u_mat: Vec<f32> = (0..dst_dim * rank)
            .map(|_| next_signed() * u_scale)
            .collect();
        Ok(Self {
            src_dim,
            dst_dim,
            rank,
            v_mat,
            u_mat,
            bias: vec![0.0_f32; dst_dim],
            gate: 0.0_f32,
        })
    }

    /// Computes `delta = U (V h_source) + bias` validating exact source dimension and finiteness.
    pub fn compute_delta(&self, h_source: &[f32]) -> CoreResult<Vec<f32>> {
        if h_source.len() != self.src_dim {
            return Err(CoreError::InvalidLayout(
                "GatedLowRankBridge h_source length mismatch",
            ));
        }
        if h_source.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault("non-finite h_source in bridge"));
        }
        let mut mid = vec![0.0_f64; self.rank];
        for r in 0..self.rank {
            let row = &self.v_mat[r * self.src_dim..(r + 1) * self.src_dim];
            let mut acc = 0.0_f64;
            for c in 0..self.src_dim {
                acc += f64::from(row[c]) * f64::from(h_source[c]);
            }
            mid[r] = acc;
        }
        let mut delta = vec![0.0_f32; self.dst_dim];
        for d in 0..self.dst_dim {
            let row = &self.u_mat[d * self.rank..(d + 1) * self.rank];
            let mut acc = f64::from(self.bias[d]);
            for r in 0..self.rank {
                acc += f64::from(row[r]) * mid[r];
            }
            delta[d] = acc as f32;
        }
        Ok(delta)
    }

    /// Strictly applies residual writeback `h_out = h_base + gate * delta` without silent truncation!
    pub fn apply_delta(&self, h_base: &[f32], delta: &[f32]) -> CoreResult<Vec<f32>> {
        if h_base.len() != self.dst_dim || delta.len() != h_base.len() {
            return Err(CoreError::InvalidLayout(
                "bridge writeback length mismatch (silent truncation forbidden)",
            ));
        }
        if h_base.iter().any(|v| !v.is_finite())
            || delta.iter().any(|v| !v.is_finite())
            || !self.gate.is_finite()
        {
            return Err(CoreError::NumericalFault(
                "non-finite values in bridge writeback",
            ));
        }
        // Zero-gate bit-for-bit identity on h_base (even preserving -0.0 bit pattern).
        if self.gate == 0.0 {
            return Ok(h_base.to_vec());
        }
        Ok(h_base
            .iter()
            .zip(delta.iter())
            .map(|(&b, &d)| b + self.gate * d)
            .collect())
    }

    /// Causal span-verified forward pass.
    pub fn forward_aligned(
        &self,
        h_base: &[f32],
        h_source: &[f32],
        alignment: &SpanAlignmentRecord,
    ) -> CoreResult<Vec<f32>> {
        alignment.causal_check()?;
        let delta = self.compute_delta(h_source)?;
        self.apply_delta(h_base, &delta)
    }

    /// Unified causal-checked forward + exact analytical backward for `h_out = h_base + g * (U(V h_src) + b)`.
    pub fn forward_backward_aligned(
        &self,
        h_base: &[f32],
        h_source: &[f32],
        d_out: &[f32],
        alignment: &SpanAlignmentRecord,
    ) -> CoreResult<GatedBridgeFwdBwd> {
        alignment.causal_check()?;
        if h_base.len() != self.dst_dim
            || h_source.len() != self.src_dim
            || d_out.len() != self.dst_dim
        {
            return Err(CoreError::InvalidLayout(
                "GatedLowRankBridge forward_backward dimension mismatch",
            ));
        }
        if h_base.iter().any(|v| !v.is_finite())
            || h_source.iter().any(|v| !v.is_finite())
            || d_out.iter().any(|v| !v.is_finite())
            || !self.gate.is_finite()
        {
            return Err(CoreError::NumericalFault(
                "non-finite inputs in GatedLowRankBridge forward_backward",
            ));
        }

        let mut mid = vec![0.0_f64; self.rank];
        for r in 0..self.rank {
            let mut acc = 0.0_f64;
            for c in 0..self.src_dim {
                acc += f64::from(self.v_mat[r * self.src_dim + c]) * f64::from(h_source[c]);
            }
            mid[r] = acc;
        }
        let mut delta_f64 = vec![0.0_f64; self.dst_dim];
        for d in 0..self.dst_dim {
            let mut acc = f64::from(self.bias[d]);
            for r in 0..self.rank {
                acc += f64::from(self.u_mat[d * self.rank + r]) * mid[r];
            }
            delta_f64[d] = acc;
        }
        let delta: Vec<f32> = delta_f64.iter().map(|&v| v as f32).collect();
        let h_out = self.apply_delta(h_base, &delta)?;

        let g = f64::from(self.gate);
        let d_gate_f64: f64 = d_out
            .iter()
            .zip(&delta_f64)
            .map(|(&go, &del)| f64::from(go) * del)
            .sum();

        let mut d_bias = vec![0.0_f32; self.dst_dim];
        let mut d_u = vec![0.0_f32; self.dst_dim * self.rank];
        let mut d_mid = vec![0.0_f64; self.rank];
        for d in 0..self.dst_dim {
            let gd = g * f64::from(d_out[d]);
            d_bias[d] = gd as f32;
            for r in 0..self.rank {
                d_u[d * self.rank + r] = (gd * mid[r]) as f32;
                d_mid[r] += gd * f64::from(self.u_mat[d * self.rank + r]);
            }
        }

        let mut d_v = vec![0.0_f32; self.rank * self.src_dim];
        let mut d_h_source = vec![0.0_f32; self.src_dim];
        for r in 0..self.rank {
            for c in 0..self.src_dim {
                d_v[r * self.src_dim + c] = (d_mid[r] * f64::from(h_source[c])) as f32;
                d_h_source[c] += (d_mid[r] * f64::from(self.v_mat[r * self.src_dim + c])) as f32;
            }
        }

        Ok(GatedBridgeFwdBwd {
            h_out,
            delta,
            d_h_base: d_out.to_vec(),
            d_h_source,
            d_gate: d_gate_f64 as f32,
            d_u,
            d_v,
            d_bias,
        })
    }

    /// Runs one SGD update step minimizing MSE against `target_h`, returning MSE loss and `d_gate`.
    pub fn train_mse_step_aligned(
        &mut self,
        h_base: &[f32],
        h_source: &[f32],
        target_h: &[f32],
        alignment: &SpanAlignmentRecord,
        lr: f32,
    ) -> CoreResult<(f32, f32)> {
        if target_h.len() != self.dst_dim || !lr.is_finite() || lr <= 0.0 {
            return Err(CoreError::InvalidLayout(
                "invalid target_h or lr in GatedLowRankBridge::train_mse_step_aligned",
            ));
        }
        let pred = self.forward_aligned(h_base, h_source, alignment)?;
        let inv_d = 2.0_f32 / (self.dst_dim as f32);
        let mut loss = 0.0_f32;
        let mut d_out = vec![0.0_f32; self.dst_dim];
        for i in 0..self.dst_dim {
            let diff = pred[i] - target_h[i];
            loss += diff * diff / (self.dst_dim as f32);
            d_out[i] = diff * inv_d;
        }
        let bwd = self.forward_backward_aligned(h_base, h_source, &d_out, alignment)?;
        self.gate -= lr * bwd.d_gate;
        for (p, &g) in self.u_mat.iter_mut().zip(&bwd.d_u) {
            *p -= lr * g;
        }
        for (p, &g) in self.v_mat.iter_mut().zip(&bwd.d_v) {
            *p -= lr * g;
        }
        for (p, &g) in self.bias.iter_mut().zip(&bwd.d_bias) {
            *p -= lr * g;
        }
        Ok((loss, bwd.d_gate))
    }
}

/// Evaluation control variant required by `A3.05`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BridgeEvalVariant {
    NoBridge,
    RandomBridge,
    LearnedBridge,
}

/// Paired evaluation metrics for one bridge variant across transfer and retained domains.
#[derive(Clone, Debug, PartialEq)]
pub struct BridgeVariantScore {
    pub variant: BridgeEvalVariant,
    pub transfer_domain_mse: f64,
    pub retained_domain_mse: f64,
    pub gate_value: f32,
}

/// Side-by-side control evaluation comparing `NoBridge`, `RandomBridge`, and `LearnedBridge`.
#[derive(Clone, Debug, PartialEq)]
pub struct BridgeControlReport {
    pub no_bridge: BridgeVariantScore,
    pub random_bridge: BridgeVariantScore,
    pub learned_bridge: BridgeVariantScore,
}

/// Evaluates `NoBridge` (zero-gate identity), `RandomBridge` (untrained non-zero gate), and
/// `LearnedBridge` separately on transfer-domain and retained-domain samples.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_bridge_controls(
    transfer_samples: &[(Vec<f32>, Vec<f32>, Vec<f32>)], // (h_base, h_source, target)
    retained_samples: &[(Vec<f32>, Vec<f32>, Vec<f32>)], // (h_base, h_source, retained_target)
    alignment: &SpanAlignmentRecord,
    learned: &GatedLowRankBridge,
    random_seed: u64,
) -> CoreResult<BridgeControlReport> {
    alignment.causal_check()?;
    if transfer_samples.is_empty() || retained_samples.is_empty() {
        return Err(CoreError::InvalidLayout(
            "bridge control evaluation requires non-empty transfer and retained datasets",
        ));
    }
    let no_bridge_model = GatedLowRankBridge::new_zero_gate(
        learned.src_dim,
        learned.dst_dim,
        learned.rank,
        random_seed,
    )?;
    let mut random_bridge_model = GatedLowRankBridge::new_zero_gate(
        learned.src_dim,
        learned.dst_dim,
        learned.rank,
        random_seed.wrapping_add(1),
    )?;
    random_bridge_model.gate = 0.5_f32;

    let eval_one = |variant: BridgeEvalVariant,
                    model: &GatedLowRankBridge|
     -> CoreResult<BridgeVariantScore> {
        let mse_of = |rows: &[(Vec<f32>, Vec<f32>, Vec<f32>)]| -> CoreResult<f64> {
            let mut sum = 0.0_f64;
            for (hb, hs, tgt) in rows {
                let pred = model.forward_aligned(hb, hs, alignment)?;
                if pred.len() != tgt.len() {
                    return Err(CoreError::InvalidLayout("eval target length mismatch"));
                }
                let row_mse: f64 = pred
                    .iter()
                    .zip(tgt)
                    .map(|(&a, &b)| {
                        let d = f64::from(a) - f64::from(b);
                        d * d
                    })
                    .sum::<f64>()
                    / (pred.len() as f64);
                sum += row_mse;
            }
            Ok(sum / (rows.len() as f64))
        };
        Ok(BridgeVariantScore {
            variant,
            transfer_domain_mse: mse_of(transfer_samples)?,
            retained_domain_mse: mse_of(retained_samples)?,
            gate_value: model.gate,
        })
    };

    Ok(BridgeControlReport {
        no_bridge: eval_one(BridgeEvalVariant::NoBridge, &no_bridge_model)?,
        random_bridge: eval_one(BridgeEvalVariant::RandomBridge, &random_bridge_model)?,
        learned_bridge: eval_one(BridgeEvalVariant::LearnedBridge, learned)?,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn valid_alignment() -> SpanAlignmentRecord {
        SpanAlignmentRecord {
            source_span: (0, 8),
            target_span: (0, 8),
            source_tokenizer_digest: "sha256:src-tok".to_string(),
            target_tokenizer_digest: "sha256:tgt-tok".to_string(),
            source_layer: 4,
            source_pass: 0,
            target_layer: 6,
            target_pass: 0,
            alignment_method: "utf8_event_span_v1".to_string(),
            coverage_ratio: 0.95,
        }
    }

    #[test]
    fn t_a3_05_pos() {
        let align = valid_alignment();
        let mut bridge = GatedLowRankBridge::new_zero_gate(5, 4, 2, 42).unwrap();
        assert_eq!(bridge.gate, 0.0);

        let h_base = vec![0.3_f32, -0.0_f32, 1.25, -0.75];
        let h_src = vec![0.8_f32, -0.4, 0.6, 0.2, -0.9];
        let target = vec![0.9_f32, 0.5, 0.6, -0.1];

        // 1. At g == 0.0, forward is bit-for-bit identical to h_base (even preserving -0.0)!
        let out0 = bridge.forward_aligned(&h_base, &h_src, &align).unwrap();
        assert_eq!(
            out0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            h_base.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // 2. Single-factor non-zero U/V init -> opening g immediately yields non-zero d_gate!
        let (loss0, d_gate0) = bridge
            .train_mse_step_aligned(&h_base, &h_src, &target, &align, 0.1)
            .unwrap();
        assert!(d_gate0.abs() > 1e-4, "d_gate0 must be non-zero at g=0 init");
        assert!(bridge.gate != 0.0);

        // 3. Verify unified forward_backward at non-zero gate against central finite differences!
        let d_out = vec![0.4_f32, -0.6, 0.8, -0.3];
        let bwd = bridge
            .forward_backward_aligned(&h_base, &h_src, &d_out, &align)
            .unwrap();
        let eps = 1e-4_f32;
        let eval_dot = |b: &GatedLowRankBridge| -> f64 {
            let y = b.forward_aligned(&h_base, &h_src, &align).unwrap();
            y.iter()
                .zip(&d_out)
                .map(|(&a, &c)| f64::from(a) * f64::from(c))
                .sum()
        };
        let mut bp = bridge.clone();
        let mut bm = bridge.clone();
        bp.gate += eps;
        bm.gate -= eps;
        let fd_gate = (eval_dot(&bp) - eval_dot(&bm)) / (2.0 * f64::from(eps));
        assert!((f64::from(bwd.d_gate) - fd_gate).abs() < 1e-3);

        // 4. Train bridge and compare NoBridge, RandomBridge, LearnedBridge on transfer & retained!
        let mut last_loss = loss0;
        for _ in 0..200 {
            let (l, _) = bridge
                .train_mse_step_aligned(&h_base, &h_src, &target, &align, 0.35)
                .unwrap();
            last_loss = l;
        }
        assert!(
            last_loss < loss0 * 0.1,
            "expected convergence: loss0={loss0} last_loss={last_loss} gate={}",
            bridge.gate
        );

        let transfer = vec![(h_base.clone(), h_src.clone(), target.clone())];
        let retained = vec![(
            vec![0.1, 0.2, 0.3, 0.4],
            vec![0.0; 5],
            vec![0.1, 0.2, 0.3, 0.4],
        )];
        let report = evaluate_bridge_controls(&transfer, &retained, &align, &bridge, 99).unwrap();
        assert_eq!(report.no_bridge.variant, BridgeEvalVariant::NoBridge);
        assert_eq!(
            report.random_bridge.variant,
            BridgeEvalVariant::RandomBridge
        );
        assert_eq!(
            report.learned_bridge.variant,
            BridgeEvalVariant::LearnedBridge
        );
        assert!(report.learned_bridge.transfer_domain_mse < report.no_bridge.transfer_domain_mse);
        assert!(
            report.learned_bridge.transfer_domain_mse < report.random_bridge.transfer_domain_mse
        );
        assert_eq!(report.no_bridge.retained_domain_mse, 0.0);
    }

    #[test]
    fn t_a3_05_neg() {
        let bridge = GatedLowRankBridge::new_zero_gate(5, 4, 2, 7).unwrap();
        let h_base = vec![0.3_f32, -0.2, 1.0, -0.5];
        let h_src = vec![0.5_f32; 5];

        // 1. Future information leakage (source_end > target_pos) rejected!
        let mut leaky = valid_alignment();
        leaky.source_span = (0, 12);
        leaky.target_span = (0, 8);
        assert_eq!(
            bridge
                .forward_aligned(&h_base, &h_src, &leaky)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );

        // 2. Unmapped spans (coverage_ratio == 0.0) rejected!
        let mut unmapped = valid_alignment();
        unmapped.coverage_ratio = 0.0;
        assert!(bridge.forward_aligned(&h_base, &h_src, &unmapped).is_err());

        // 3. Silent length truncation (delta.len() != h_base.len()) rejected!
        assert!(bridge.apply_delta(&h_base, &[0.1, 0.2, 0.3]).is_err());
        assert!(
            bridge
                .apply_delta(&[0.1, 0.2, 0.3], &[0.1, 0.2, 0.3, 0.4])
                .is_err()
        );
    }
}

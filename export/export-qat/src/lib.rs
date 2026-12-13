//! `tensvode-export-qat` — Learned Step-Size Quantization (`LSQ` / Straight-Through Estimator `STE`)
//! forward+backward operators and read-only QAT fake-quantize export folder.

use tensvode_core_error::{CoreError, CoreResult};

#[must_use]
pub fn fake_quantize_ste_int8(x: f32, scale: f32) -> f32 {
    if scale <= 0.0 {
        return x;
    }
    (x / scale).round().clamp(-127.0, 127.0) * scale
}

#[derive(Clone, Debug, PartialEq)]
pub struct LsqSteForwardBackward {
    pub fake_quant_weights: Vec<f32>,
    /// Straight-Through Estimator weight gradient (`dy` inside `[q_min, q_max]`, `0` outside clip bounds).
    pub d_weights: Vec<f32>,
    /// Exact LSQ step-size gradient $\frac{\partial \mathcal{L}}{\partial s}$ normalized by $1 / \sqrt{N \cdot Q_{\max}}$.
    pub d_scale: f32,
}

/// Evaluates symmetric `bits`-bit (`4` or `8`) Learned Step-Size FakeQuant forward AND exact LSQ+STE
/// backward gradients `(d_weights, d_scale)` for Quantization-Aware Training!
pub fn lsq_fake_quantize_forward_backward(
    weights: &[f32],
    d_out: &[f32],
    scale: f32,
    bits: u8,
) -> CoreResult<LsqSteForwardBackward> {
    if weights.is_empty()
        || weights.len() != d_out.len()
        || !scale.is_finite()
        || scale <= 0.0
        || (bits != 4 && bits != 8)
    {
        return Err(CoreError::Config(
            "lsq_fake_quantize_forward_backward requires matching non-empty slices, scale > 0, and bits in {4, 8}",
        ));
    }
    let (q_min, q_max) = if bits == 4 {
        (-8.0_f64, 7.0_f64)
    } else {
        (-127.0_f64, 127.0_f64)
    };
    let s = f64::from(scale);
    let grad_scale_norm = 1.0 / ((weights.len() as f64) * q_max).sqrt();

    let mut fq = Vec::with_capacity(weights.len());
    let mut dw = Vec::with_capacity(weights.len());
    let mut ds_acc = 0.0_f64;

    for (&w_f32, &dy_f32) in weights.iter().zip(d_out.iter()) {
        let w = f64::from(w_f32);
        let dy = f64::from(dy_f32);
        let scaled = w / s;
        if scaled < q_min {
            fq.push((q_min * s) as f32);
            dw.push(0.0);
            ds_acc += dy * q_min;
        } else if scaled > q_max {
            fq.push((q_max * s) as f32);
            dw.push(0.0);
            ds_acc += dy * q_max;
        } else {
            let rounded = scaled.round();
            fq.push((rounded * s) as f32);
            dw.push(dy_f32);
            // Inside linear range: d(round(w/s)*s)/ds ≈ round(w/s) - w/s
            ds_acc += dy * (rounded - scaled);
        }
    }

    Ok(LsqSteForwardBackward {
        fake_quant_weights: fq,
        d_weights: dw,
        d_scale: (ds_acc * grad_scale_norm) as f32,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct FoldedQatInt8Tensor {
    pub scale: f32,
    pub int8_weights: Vec<i8>,
    pub max_fold_abs_diff: f32,
}

/// Read-only folding of a QAT FakeQuant weight tensor and its learned positive `scale` into true
/// `INT8` deployment storage (`[-127, 127]`), verifying `|dequant(int8) - fake_quant(w)| == 0`
/// while leaving the training `qat_weights` slice 100% unmutated!
pub fn fold_qat_to_int8_readonly(
    qat_weights: &[f32],
    learned_scale: f32,
) -> CoreResult<FoldedQatInt8Tensor> {
    if qat_weights.is_empty() || !learned_scale.is_finite() || learned_scale <= 0.0 {
        return Err(CoreError::Config(
            "fold_qat_to_int8_readonly requires non-empty weights and finite positive learned_scale",
        ));
    }
    let mut int8_weights = Vec::with_capacity(qat_weights.len());
    let mut max_diff = 0.0_f32;
    for &w in qat_weights {
        if !w.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite weight encountered during QAT export fold",
            ));
        }
        let q = (w / learned_scale).round().clamp(-127.0, 127.0) as i8;
        let deq = f32::from(q) * learned_scale;
        let fq = fake_quantize_ste_int8(w, learned_scale);
        max_diff = max_diff.max((deq - fq).abs());
        int8_weights.push(q);
    }
    Ok(FoldedQatInt8Tensor {
        scale: learned_scale,
        int8_weights,
        max_fold_abs_diff: max_diff,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn lsq_ste_clips_out_of_range_weight_gradients_and_folds_qat_losslessly_to_int8() {
        let w = vec![-2.0_f32, -0.25, 0.31, 5.0];
        let dy = vec![1.0_f32, -0.5, 0.8, 1.2];
        // With 4-bit (`[-8, 7]`) and scale = 0.1 -> range is `[-0.8, 0.7]`, so idx 0 & 3 clip!
        let step = lsq_fake_quantize_forward_backward(&w, &dy, 0.1, 4).unwrap();
        assert_eq!(step.d_weights[0], 0.0);
        assert_eq!(step.d_weights[1], -0.5);
        assert_eq!(step.d_weights[2], 0.8);
        assert_eq!(step.d_weights[3], 0.0);
        assert!(step.d_scale.is_finite());

        let w_orig = w.clone();
        let folded = fold_qat_to_int8_readonly(&w, 0.05).unwrap();
        assert_eq!(w, w_orig);
        assert_eq!(folded.max_fold_abs_diff, 0.0);
        assert_eq!(folded.int8_weights, vec![-40, -5, 6, 100]);
    }
}

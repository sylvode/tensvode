//! `tensvode-export-qat` — Learned Step-Size Quantization (`LSQ` / Straight-Through Estimator `STE`),
//! zero-folding-drift FP16-scale QAT folding (`Q37`), and frozen-base / bare-GGUF training guards.

use std::collections::BTreeMap;

use tensvode_core_dtype::f16_to_f32;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
pub use tensvode_quant_recovery::{
    BaseSourceKind, CancelToken, FrozenBaseGuard, QatForwardSaved, QatGroupConfig, QatSteGrads,
    TRAIN_LORA_OR_SFT_DIRECT_ON_GGUF, guard_base_source_for_training, qat_fake_quant,
    qat_fake_quant_with_frozen_codes, qat_fake_quant_with_scales, qat_ste_backward,
};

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
        (-7.0_f64, 7.0_f64)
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
            let rounded = scaled.round_ties_even();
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

/// Zero-folding-drift FP16-scale grouped QAT export artifact (`Q37`).
#[derive(Clone, Debug, PartialEq)]
pub struct ZeroDriftFoldedQatArtifact {
    pub bits: u8,
    pub group_size: usize,
    pub num_elements: usize,
    pub saved_f16_scales: Vec<u16>,
    pub quantized_codes: Vec<i8>,
    pub scales_f16_le: Vec<u8>,
    pub packed_codes: Vec<u8>,
    pub max_fold_abs_diff: f32,
    pub discrete_codes_digest_hex: String,
}

/// Performs read-only FP16-scale grouped QAT folding via `tensvode_quant_recovery::qat_fake_quant`,
/// proving exact `0.0` bit-identical folding drift against packed FP16 scales & integer codes and
/// enforcing [`FrozenBaseGuard`] (blocking bare-GGUF training with `LossyNotAuthorized`, exit 59).
pub fn fold_qat_zero_drift_fp16(
    master_weights: &[f32],
    cfg: &QatGroupConfig,
    base_guard: Option<&FrozenBaseGuard>,
    trainable_param_name: Option<&str>,
) -> CoreResult<ZeroDriftFoldedQatArtifact> {
    if let Some(guard) = base_guard {
        guard.validate()?;
        if let Some(name) = trainable_param_name {
            guard.assert_trainable_param(name)?;
        }
    }
    let cancel = CancelToken::new();
    let (fq_weights, saved) = qat_fake_quant(master_weights, cfg, &cancel)?;
    let sym = saved.to_sym_int_tensor()?;

    let mut max_fold_abs_diff = 0.0_f32;
    for (g, chunk) in saved.quantized_codes.chunks(saved.group_size).enumerate() {
        let s = f16_to_f32(saved.saved_f16_scales[g]);
        for (j, &q) in chunk.iter().enumerate() {
            let idx = g * saved.group_size + j;
            let deployed = f32::from(q) * s;
            let fq = fq_weights[idx];
            max_fold_abs_diff = max_fold_abs_diff.max((deployed - fq).abs());
            if deployed.to_bits() != fq.to_bits() {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "export_qat::fold_qat_zero_drift_fp16",
                    format!(
                        "non-zero QAT folding drift at index {idx}: deployed={deployed} vs fq={fq}"
                    ),
                ));
            }
        }
    }

    Ok(ZeroDriftFoldedQatArtifact {
        bits: sym.bits,
        group_size: sym.group_size,
        num_elements: sym.num_elements,
        discrete_codes_digest_hex: saved.discrete_codes_digest().to_hex(),
        saved_f16_scales: saved.saved_f16_scales,
        quantized_codes: saved.quantized_codes,
        scales_f16_le: sym.scales_f16_le,
        packed_codes: sym.packed_codes,
        max_fold_abs_diff,
    })
}

/// Runs one guarded QAT forward (`qat_fake_quant`) + analytical STE/LSQ backward (`qat_ste_backward`)
/// step while enforcing [`FrozenBaseGuard`] (blocking bare-GGUF with exit 59 `LossyNotAuthorized`
/// and verifying frozen base SHA-256 invariance with exit 62 `MerkleVerifyFailed`).
pub fn run_guarded_qat_ste_step(
    master_weights: &[f32],
    grad_y: &[f32],
    cfg: &QatGroupConfig,
    lr_scale: f32,
    base_guard: &FrozenBaseGuard,
    trainable_param_name: &str,
    current_base_segments: &BTreeMap<String, Vec<u8>>,
) -> CoreResult<(Vec<f32>, QatForwardSaved, QatSteGrads)> {
    base_guard.validate()?;
    base_guard.assert_trainable_param(trainable_param_name)?;
    let cancel = CancelToken::new();
    let (fq, saved) = qat_fake_quant(master_weights, cfg, &cancel)?;
    let grads = qat_ste_backward(grad_y, master_weights, &saved, cfg, lr_scale)?;
    base_guard.verify_base_unchanged(current_base_segments)?;
    Ok((fq, saved, grads))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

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

    #[test]
    fn t_q37_export_qat_pos() {
        let base_segs = BTreeMap::from([("blk.0.base".to_owned(), vec![1_u8, 2, 3, 4, 5, 6])]);
        let whitelist = BTreeSet::from(["blk.0.head".to_owned()]);
        let guard = FrozenBaseGuard::from_raw_segments(
            BaseSourceKind::SignedTvqpack,
            &base_segs,
            whitelist,
        )
        .unwrap();
        let w = vec![6.9986_f32, 2.5, -2.5, 0.125, -1.75, 2.875, -0.05, 4.2];
        let gy = vec![0.2_f32, -0.1, 0.3, -0.2, 0.4, -0.3, 0.1, 0.25];
        for bits in [2_u8, 3, 4, 6, 8] {
            let cfg = QatGroupConfig {
                bits,
                group_size: 4,
                s_min: 1e-4,
                freeze_discrete_indices: false,
            };
            let art = fold_qat_zero_drift_fp16(&w, &cfg, Some(&guard), Some("blk.0.head")).unwrap();
            assert_eq!(art.max_fold_abs_diff, 0.0_f32);
            let (_fq, _saved, grads) =
                run_guarded_qat_ste_step(&w, &gy, &cfg, 0.01, &guard, "blk.0.head", &base_segs)
                    .unwrap();
            assert_eq!(grads.grad_weights.len(), w.len());
            assert_eq!(grads.updated_f16_scales.len(), 2);
        }
        assert_eq!(TRAIN_LORA_OR_SFT_DIRECT_ON_GGUF, "unsupported");
    }

    #[test]
    fn t_q37_export_qat_neg() {
        let base_segs = BTreeMap::from([("blk.0.base".to_owned(), vec![10_u8, 20, 30, 40])]);
        let whitelist = BTreeSet::from(["blk.0.head".to_owned()]);

        // 1. Bare GGUF base training blocked with LossyNotAuthorized (exit 59).
        let gguf_err = FrozenBaseGuard::from_raw_segments(
            BaseSourceKind::BareGguf,
            &base_segs,
            whitelist.clone(),
        )
        .unwrap_err();
        assert_eq!(
            gguf_err.quant_code(),
            Some(QuantErrorCode::LossyNotAuthorized)
        );
        assert_eq!(gguf_err.cli_exit_code(), 59);
        assert_eq!(
            guard_base_source_for_training(BaseSourceKind::BareGguf)
                .unwrap_err()
                .cli_exit_code(),
            59
        );

        // 2. Frozen base mutation detected during QAT step -> MerkleVerifyFailed (exit 62).
        let guard = FrozenBaseGuard::from_raw_segments(
            BaseSourceKind::LockedSafetensors,
            &base_segs,
            whitelist,
        )
        .unwrap();
        let cfg = QatGroupConfig {
            bits: 4,
            group_size: 4,
            s_min: 1e-4,
            freeze_discrete_indices: false,
        };
        let mut mutated = base_segs.clone();
        mutated.get_mut("blk.0.base").unwrap()[0] ^= 0x01;
        let mut_err = run_guarded_qat_ste_step(
            &[0.5, -0.5, 1.0, -1.0],
            &[0.1; 4],
            &cfg,
            0.01,
            &guard,
            "blk.0.head",
            &mutated,
        )
        .unwrap_err();
        assert_eq!(
            mut_err.quant_code(),
            Some(QuantErrorCode::MerkleVerifyFailed)
        );
        assert_eq!(mut_err.cli_exit_code(), 62);

        // 3. Frozen base param passed as trainable -> DomainMismatch (exit 54).
        let dom_err = fold_qat_zero_drift_fp16(
            &[0.5, -0.5, 1.0, -1.0],
            &cfg,
            Some(&guard),
            Some("blk.0.base"),
        )
        .unwrap_err();
        assert_eq!(dom_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(dom_err.cli_exit_code(), 54);
    }
}

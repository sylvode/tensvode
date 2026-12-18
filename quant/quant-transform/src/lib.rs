//! `tensvode-quant-transform` — AWQ paired channel scaling (`channel.scale_pair.v1`) and
//! deterministic block Walsh-Hadamard + `ChaCha8` random sign rotation
//! (`rotation.forward.v1`, `rotation.inverse.v1`, `Q11`).

pub mod awq;
pub mod cayley_rotation;
pub mod evidence_steer;
pub mod hadamard;
pub mod ortho_project;

pub use awq::{
    ChannelScalePairSpec, DEFAULT_AWQ_GROUP_SIZE, apply_channel_scale_pair,
    apply_channel_scale_pair_cancellable, search_awq_scales, search_awq_scales_cancellable,
};
pub use cayley_rotation::{
    CAYLEY_ROTATION_DOMAIN, CayleyFitResult, CayleyRotationSpec, apply_cayley_rotation_forward,
    apply_cayley_rotation_inverse, cayley_transform_f64, fit_cayley_rotation,
};
pub use evidence_steer::{EvidenceSteerConfig, EvidenceSteerOutcome, apply_evidence_steer};
pub use hadamard::{
    HadamardOrder, HadamardRotationSpec, fwht_normalized_inplace, rotation_forward,
    rotation_forward_cancellable, rotation_inverse, rotation_inverse_cancellable,
    rotation_inverse_with_tol,
};
pub use ortho_project::{
    LoopSafetyMode, ORTHO_PROJECT_PATCH_DOMAIN, OrthoProjectPatch, OrthoProjectResult,
    OrthoProjectSpec, apply_residual_ortho_project, compute_biprojected_refusal_basis,
};
pub use tensvode_quant_core::{CancelToken, CoreError, CoreResult, Digest, OpId, QuantErrorCode};

/// Canonical versioned operator IDs implemented by `tensvode-quant-transform` (§5.1 rows 16–18).
pub const TRANSFORM_OP_IDS: [OpId; 3] = [
    OpId::ChannelScalePairV1,
    OpId::RotationForwardV1,
    OpId::RotationInverseV1,
];

/// Extended Phase 1 surgical & learnable rotation operator IDs owned by `tensvode-quant-transform`.
pub const SURGERY_AND_CAYLEY_OP_IDS: [OpId; 3] = [
    OpId::ResidualOrthoProjectV1,
    OpId::ResidualEvidenceSteerV1,
    OpId::RotationCayleyFitV1,
];

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::awq::sim_int4_group_error;

    fn matmul_ab_t(a: &[f32], b: &[f32], rows_m: usize, rows_n: usize, cols_k: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(rows_m * rows_n);
        for m in 0..rows_m {
            for n in 0..rows_n {
                let mut acc = 0.0_f64;
                for k in 0..cols_k {
                    acc += f64::from(a[m * cols_k + k]) * f64::from(b[n * cols_k + k]);
                }
                out.push(acc);
            }
        }
        out
    }

    fn synthetic_matrix(rows: usize, cols: usize, seed_bias: i32) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| (((i as i32 + seed_bias) * 37 + 11) % 97 - 48) as f32 * 0.0625_f32)
            .collect()
    }

    #[test]
    fn t_q11_pos() {
        assert_eq!(TRANSFORM_OP_IDS[0].as_str(), "channel.scale_pair.v1");
        assert_eq!(TRANSFORM_OP_IDS[1].as_str(), "rotation.forward.v1");
        assert_eq!(TRANSFORM_OP_IDS[2].as_str(), "rotation.inverse.v1");

        // Exact 4-point normalized FWHT golden check.
        let mut h4 = [1.0_f32, -1.0, 2.0, 0.0];
        fwht_normalized_inplace(&mut h4).unwrap();
        assert_eq!(h4, [1.0, 2.0, -1.0, 0.0]);
        fwht_normalized_inplace(&mut h4).unwrap();
        assert_eq!(h4, [1.0, -1.0, 2.0, 0.0]);

        // 1. AWQ paired scaling invariance + deterministic grid search reducing INT4 error.
        let (rows_n, rows_m, cols_k) = (4, 3, 70);
        let weights = synthetic_matrix(rows_n, cols_k, 3);
        let acts = synthetic_matrix(rows_m, cols_k, 19);
        let mut act_abs_mean = vec![0.25_f32; cols_k];
        act_abs_mean[0] = 64.0;
        act_abs_mean[33] = 48.0;

        let searched_a = search_awq_scales(&weights, &act_abs_mean, rows_n, cols_k, 20).unwrap();
        let searched_b = search_awq_scales(&weights, &act_abs_mean, rows_n, cols_k, 20).unwrap();
        assert_eq!(searched_a, searched_b);
        assert!(searched_a[0] > searched_a[1]);

        let ones = vec![1.0_f32; cols_k];
        let base_err = sim_int4_group_error(&weights, &act_abs_mean, cols_k, &ones, 32);
        let awq_err = sim_int4_group_error(&weights, &act_abs_mean, cols_k, &searched_a, 32);
        assert!(
            awq_err < base_err,
            "awq_err={awq_err} should beat base_err={base_err}"
        );

        let scale_spec = ChannelScalePairSpec::new(searched_a).unwrap();
        let (w_scaled, x_scaled) =
            apply_channel_scale_pair(&weights, &acts, rows_n, rows_m, cols_k, &scale_spec).unwrap();
        let ref_prod = matmul_ab_t(&acts, &weights, rows_m, rows_n, cols_k);
        let scaled_prod = matmul_ab_t(&x_scaled, &w_scaled, rows_m, rows_n, cols_k);
        for (&r, &s) in ref_prod.iter().zip(scaled_prod.iter()) {
            assert!(
                (r - s).abs() <= 1e-4 + 1e-5 * r.abs(),
                "ref={r}, scaled={s}"
            );
        }

        // 2. Both Hadamard orders on non-multiple logical_cols=70, block_size=64 -> padded_cols=128.
        assert_eq!(HadamardOrder::default(), HadamardOrder::SignsThenHadamardV1);
        let seed = 0x51A7_C0DE_1234_5678_u64;
        let spec_sth_1 =
            HadamardRotationSpec::new(cols_k, 64, seed, HadamardOrder::SignsThenHadamardV1)
                .unwrap();
        let spec_sth_2 =
            HadamardRotationSpec::new(cols_k, 64, seed, HadamardOrder::SignsThenHadamardV1)
                .unwrap();
        let spec_hts =
            HadamardRotationSpec::new(cols_k, 64, seed, HadamardOrder::HadamardThenSignsV1)
                .unwrap();
        let spec_diff =
            HadamardRotationSpec::new(cols_k, 64, seed + 1, HadamardOrder::SignsThenHadamardV1)
                .unwrap();
        assert_eq!(spec_sth_1.padded_cols, 128);
        assert_eq!(spec_sth_1.sign_digest, spec_sth_2.sign_digest);
        assert_eq!(spec_sth_1.transform_id, spec_sth_2.transform_id);
        assert_eq!(spec_sth_1.sign_digest, spec_hts.sign_digest);
        assert_ne!(spec_sth_1.transform_id, spec_hts.transform_id);
        assert_ne!(spec_sth_1.sign_digest, spec_diff.sign_digest);

        // Trailing unused sign bits for sub-byte padded_cols=4 are masked to zero.
        let sub_byte =
            HadamardRotationSpec::new(3, 2, 7, HadamardOrder::SignsThenHadamardV1).unwrap();
        assert_eq!(sub_byte.padded_cols, 4);
        assert_eq!(sub_byte.sign_bits().unwrap()[0] & 0xF0, 0);

        for spec in [&spec_sth_1, &spec_hts] {
            let w_rot = rotation_forward(&w_scaled, rows_n, spec).unwrap();
            let x_rot = rotation_forward(&x_scaled, rows_m, spec).unwrap();
            assert_eq!(w_rot.len(), rows_n * 128);
            assert!(w_rot[70..128].iter().map(|v| v.abs()).sum::<f32>() > 1e-2);

            let rot_prod = matmul_ab_t(&x_rot, &w_rot, rows_m, rows_n, 128);
            for (&r, &rp) in ref_prod.iter().zip(rot_prod.iter()) {
                assert!((r - rp).abs() <= 1e-4 + 1e-4 * r.abs(), "ref={r}, rot={rp}");
            }

            let w_rec = rotation_inverse(&w_rot, rows_n, spec).unwrap();
            assert_eq!(w_rec.len(), rows_n * cols_k);
            for (&orig, &rec) in w_scaled.iter().zip(w_rec.iter()) {
                assert!((orig - rec).abs() <= 1e-5 + 1e-5 * orig.abs());
            }
        }
    }

    #[test]
    fn t_q11_neg() {
        let (rows_n, rows_m, cols_k) = (2, 2, 70);
        let weights = synthetic_matrix(rows_n, cols_k, 5);
        let acts = synthetic_matrix(rows_m, cols_k, 13);

        // 1. Double-folded paired scale rejected with DomainMismatch (exit 54).
        let folded = ChannelScalePairSpec::new(vec![1.0_f32; cols_k])
            .unwrap()
            .into_folded();
        let err =
            apply_channel_scale_pair(&weights, &acts, rows_n, rows_m, cols_k, &folded).unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(err.cli_exit_code(), 54);

        // 2. Non-positive / NaN / Inf / reciprocal-overflow scales rejected (exit 53).
        for bad_val in [0.0_f32, -0.0, -1.5, f32::NAN, f32::INFINITY, 1e-44_f32] {
            let mut scales = vec![1.0_f32; cols_k];
            scales[3] = bad_val;
            let bad = ChannelScalePairSpec {
                scales,
                already_folded: false,
            };
            let err = apply_channel_scale_pair(&weights, &acts, rows_n, rows_m, cols_k, &bad)
                .unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::ScaleUnderflowOrNan));
            assert_eq!(err.cli_exit_code(), 53);
        }

        // 3. Non-power-of-2 (or < 2) block sizes rejected with BlockGeometry (exit 52).
        for bad_block in [0_usize, 1, 3, 6, 48, 100] {
            let err = HadamardRotationSpec::new(
                cols_k,
                bad_block,
                42,
                HadamardOrder::SignsThenHadamardV1,
            )
            .unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::BlockGeometry));
            assert_eq!(err.cli_exit_code(), 52);
        }

        // 4. Truncated padded_cols and zeroed pad columns rejected with DomainMismatch (exit 54).
        let spec_sth =
            HadamardRotationSpec::new(cols_k, 64, 99, HadamardOrder::SignsThenHadamardV1).unwrap();
        let rotated = rotation_forward(&weights, rows_n, &spec_sth).unwrap();
        let truncated: Vec<f32> = rotated
            .chunks_exact(128)
            .flat_map(|row| row[..cols_k].iter().copied())
            .collect();
        let trunc_err = rotation_inverse(&truncated, rows_n, &spec_sth).unwrap_err();
        assert_eq!(trunc_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(trunc_err.cli_exit_code(), 54);

        let mut zeroed_pad = rotated.clone();
        for row in zeroed_pad.chunks_exact_mut(128) {
            row[cols_k..].fill(0.0);
        }
        assert_eq!(
            rotation_inverse(&zeroed_pad, rows_n, &spec_sth)
                .unwrap_err()
                .cli_exit_code(),
            54
        );

        // 5. Wrong Hadamard order mismatch fails recovery (padded -> exit 54; exact -> corrupted).
        let spec_hts =
            HadamardRotationSpec::new(cols_k, 64, 99, HadamardOrder::HadamardThenSignsV1).unwrap();
        let ord_err = rotation_inverse(&rotated, rows_n, &spec_hts).unwrap_err();
        assert_eq!(ord_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(ord_err.cli_exit_code(), 54);

        let exact_w = synthetic_matrix(2, 64, 7);
        let exact_sth =
            HadamardRotationSpec::new(64, 64, 99, HadamardOrder::SignsThenHadamardV1).unwrap();
        let exact_hts =
            HadamardRotationSpec::new(64, 64, 99, HadamardOrder::HadamardThenSignsV1).unwrap();
        let exact_rot = rotation_forward(&exact_w, 2, &exact_sth).unwrap();
        let wrong_rec = rotation_inverse(&exact_rot, 2, &exact_hts).unwrap();
        let max_err = exact_w
            .iter()
            .zip(wrong_rec.iter())
            .fold(0.0_f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            max_err > 0.5,
            "wrong order unexpectedly recovered input ({max_err})"
        );

        // Missing order tag, tampered digest, and cancellation checks.
        assert_eq!(HadamardOrder::parse("").unwrap_err().cli_exit_code(), 54);
        let mut tampered = spec_sth.clone();
        tampered.sign_digest = Digest::zero();
        assert_eq!(
            rotation_forward(&weights, rows_n, &tampered)
                .unwrap_err()
                .cli_exit_code(),
            54
        );

        let cancel = CancelToken::new();
        cancel.cancel();
        assert!(matches!(
            rotation_forward_cancellable(&weights, rows_n, &spec_sth, &cancel).unwrap_err(),
            CoreError::Cancelled(_)
        ));
    }
}

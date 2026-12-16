//! Unit tests for `tensvode-quant-vector` (`Q13` & `Q53`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use tensvode_core_dtype::{f16_to_f32, f32_to_f16};

fn synthetic_vq_samples(num_vecs: usize, dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(num_vecs * dim);
    for i in 0..num_vecs {
        let cluster = (i % 16) as f32;
        for d in 0..dim {
            let base = ((cluster - 7.5) * 0.5) + (d as f32) * 0.125;
            let jitter = ((((i * 17 + d * 31) % 13) as f32) - 6.0) * 0.015;
            out.push(base + jitter);
        }
    }
    out
}

fn mse(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    sum / (a.len() as f64)
}

#[test]
fn t_q13_pos() {
    assert_eq!(VECTOR_OP_IDS[0].as_str(), "vq.train.v1");
    assert_eq!(VECTOR_OP_IDS[1].as_str(), "vq.assign.v1");
    assert_eq!(VECTOR_OP_IDS[2].as_str(), "vq.gather.v1");

    let cancel = CancelToken::new();

    // 1. Deterministic ChaCha8 training across dim in {4, 8, 16} and size in {16, 256}.
    let samples_d4 = synthetic_vq_samples(128, 4);
    let cb1 = vq_train(&samples_d4, 4, 16, 42, 30, 1e-5, Some(7), &cancel).unwrap();
    let cb2 = vq_train(&samples_d4, 4, 16, 42, 30, 1e-5, Some(7), &cancel).unwrap();
    assert_eq!(cb1, cb2);
    assert_eq!(cb1.digest, cb2.digest);
    assert_eq!(cb1.centroids_f16.len(), 16 * 4);
    assert_eq!(cb1.codebook_bytes(), 128);

    let idx1 = vq_assign(&samples_d4, &cb1, Some(7)).unwrap();
    let rec1 = vq_gather(&idx1, &cb1, Some(7)).unwrap();
    assert_eq!(idx1.len(), 128);
    assert_eq!(rec1.len(), samples_d4.len());
    let signal_power = mse(&samples_d4, &vec![0.0_f32; samples_d4.len()]);
    let recon_mse = mse(&samples_d4, &rec1);
    assert!(
        recon_mse < 0.01 * signal_power,
        "VQ MSE too large: mse={recon_mse} vs signal_power={signal_power}"
    );

    // Also validate dim=8 / size=16 and dim=16 / size=256.
    let samples_d8 = synthetic_vq_samples(64, 8);
    let cb_d8 = vq_train(&samples_d8, 8, 16, 99, 10, 1e-4, None, &cancel).unwrap();
    let rec_d8 = vq_gather(&vq_assign(&samples_d8, &cb_d8, None).unwrap(), &cb_d8, None).unwrap();
    assert_eq!(rec_d8.len(), samples_d8.len());

    let samples_d16 = synthetic_vq_samples(300, 16);
    let cb_256 = vq_train(&samples_d16, 16, 256, 7, 3, 1e-3, Some(12), &cancel).unwrap();
    assert_eq!(cb_256.centroids_f16.len(), 256 * 16);
    let idx_256 = vq_assign(&samples_d16, &cb_256, Some(12)).unwrap();
    let rec_256 = vq_gather(&idx_256, &cb_256, Some(12)).unwrap();
    assert_eq!(rec_256.len(), samples_d16.len());

    // 2. Strict minimum-centroid-index tie-breaking on exact equidistant vectors.
    let mut tie_centroids = vec![f32_to_f16(100.0); 16 * 4];
    // Centroid 3 = [-1, 0, 0, 0], Centroid 9 = [+1, 0, 0, 0] -> [0,0,0,0] equidistant (d2=1.0).
    tie_centroids[3 * 4] = f32_to_f16(-1.0);
    tie_centroids[3 * 4 + 1..3 * 4 + 4].fill(0x0000);
    tie_centroids[9 * 4] = f32_to_f16(1.0);
    tie_centroids[9 * 4 + 1..9 * 4 + 4].fill(0x0000);
    let tie_cb = VqCodebook::new(4, 16, tie_centroids, Some(1), 0).unwrap();
    let tie_idx = vq_assign(&[0.0, 0.0, 0.0, 0.0], &tie_cb, Some(1)).unwrap();
    assert_eq!(tie_idx, vec![3_u16]);

    // 3. Deterministic empty-cluster refill with max-squared-error sample (lowest index tie-break).
    // 20 identical zero vectors + 4 distinct outliers -> initial sampling produces duplicate zero
    // centroids -> empty clusters are deterministically refilled with all outliers!
    let mut refill_samples = vec![0.0_f32; 24 * 4];
    for i in 0..4 {
        let base = (20 + i) * 4;
        refill_samples[base] = (i as f32 + 1.0) * 4.0;
        refill_samples[base + 1] = -((i as f32 + 1.0) * 2.0);
    }
    let refill_cb = vq_train(&refill_samples, 4, 16, 123, 15, 0.0, None, &cancel).unwrap();
    let refill_idx = vq_assign(&refill_samples, &refill_cb, None).unwrap();
    let refill_rec = vq_gather(&refill_idx, &refill_cb, None).unwrap();
    assert!(
        mse(&refill_samples, &refill_rec) < 1e-6,
        "empty-cluster refill failed to capture outliers: mse={}",
        mse(&refill_samples, &refill_rec)
    );

    // 4. Residual VQ with independent per-stage codebooks strictly lowers reconstruction error.
    let rvq_stages = rvq_train(&samples_d4, 4, 16, 3, 2026, 20, 1e-5, Some(5), &cancel).unwrap();
    assert_eq!(rvq_stages.len(), 3);
    assert_ne!(rvq_stages[0].codebook.digest, rvq_stages[1].codebook.digest);
    assert_ne!(rvq_stages[1].codebook.digest, rvq_stages[2].codebook.digest);

    let rvq_1 = rvq_gather(&rvq_stages[..1], Some(5)).unwrap();
    let rvq_3 = rvq_gather(&rvq_stages, Some(5)).unwrap();
    assert!(
        mse(&samples_d4, &rvq_3) < mse(&samples_d4, &rvq_1),
        "3-stage RVQ ({}) should beat 1-stage ({})",
        mse(&samples_d4, &rvq_3),
        mse(&samples_d4, &rvq_1)
    );
}

#[test]
fn t_q13_neg() {
    let cancel = CancelToken::new();
    let samples = synthetic_vq_samples(64, 4);
    let cb = vq_train(&samples, 4, 16, 11, 10, 1e-4, Some(3), &cancel).unwrap();

    // 1. Empty samples -> CodebookInvalid (exit 57).
    let err = vq_train(&[], 4, 16, 1, 5, 1e-4, None, &cancel).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::CodebookInvalid));
    assert_eq!(err.cli_exit_code(), 57);

    // 2. Fewer samples than codebook_size (15 * 4 < 16 * 4) -> exit 57.
    let too_few = vec![0.5_f32; 15 * 4];
    let err = vq_train(&too_few, 4, 16, 1, 5, 1e-4, None, &cancel).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::CodebookInvalid));
    assert_eq!(err.cli_exit_code(), 57);

    // 3. Non-finite sample input -> exit 57.
    let mut bad_samples = samples.clone();
    bad_samples[7] = f32::NAN;
    let err = vq_train(&bad_samples, 4, 16, 1, 5, 1e-4, None, &cancel).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::CodebookInvalid));
    assert_eq!(err.cli_exit_code(), 57);

    // 4. Unsupported dim or codebook size -> exit 57.
    assert_eq!(
        vq_train(&samples, 6, 16, 1, 5, 1e-4, None, &cancel)
            .unwrap_err()
            .cli_exit_code(),
        57
    );
    assert_eq!(
        vq_train(&samples, 4, 32, 1, 5, 1e-4, None, &cancel)
            .unwrap_err()
            .cli_exit_code(),
        57
    );

    // 5. Cross-layer codebook misuse in vq_assign and vq_gather -> CodebookInvalid (exit 57).
    let err = vq_assign(&samples, &cb, Some(4)).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::CodebookInvalid));
    assert_eq!(err.cli_exit_code(), 57);

    let err = vq_assign(&samples, &cb, None).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::CodebookInvalid));
    assert_eq!(err.cli_exit_code(), 57);

    let err = vq_gather(&[0_u16], &cb, Some(4)).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::CodebookInvalid));
    assert_eq!(err.cli_exit_code(), 57);

    // 6. Out-of-range index (>= codebook.size) in vq_gather -> CodebookInvalid (exit 57).
    let err = vq_gather(&[0_u16, 16_u16], &cb, Some(3)).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::CodebookInvalid));
    assert_eq!(err.cli_exit_code(), 57);

    // 7. Unverified shared codebook across RVQ stages -> CodebookInvalid (exit 57).
    let mut rvq = rvq_train(&samples, 4, 16, 2, 55, 5, 1e-4, Some(3), &cancel).unwrap();
    rvq[1].codebook = rvq[0].codebook.clone();
    let err = rvq_gather(&rvq, Some(3)).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::CodebookInvalid));
    assert_eq!(err.cli_exit_code(), 57);

    // 8. Cooperative cancellation.
    let cancelled = CancelToken::new();
    cancelled.cancel();
    assert!(matches!(
        vq_train(&samples, 4, 16, 1, 5, 1e-4, None, &cancelled).unwrap_err(),
        CoreError::Cancelled(_)
    ));
}

#[test]
fn t_q53_pos() {
    assert_eq!(VECTOR_OP_IDS[3].as_str(), "vq.pair_pack.v1");
    let cancel = CancelToken::new();

    // 1. Exact Q53 golden vector:
    //    rows=4, cols=2, b=6 (64 2D centroids), indices=[0, 1, 2, 63]
    //    -> packed_indices = [0x40, 0x20, 0xfc] (3 B)
    //    -> row_scales_f16 = [1.0, 2.0, 0.5, 1.0] (8 B)
    //    -> codebook_f16[i] = [i, -i] for i in 0..64 (256 B)
    //    -> total payload = 3 + 8 + 256 = 267 B
    //    -> exact reconstruction = [[0.0, 1.0], [0.0, -2.0], [1.0, 31.5], [-2.0, -63.0]]
    let row_scales = [
        f32_to_f16(1.0),
        f32_to_f16(2.0),
        f32_to_f16(0.5),
        f32_to_f16(1.0),
    ];
    let codebook_64: Vec<[u16; 2]> = (0..64)
        .map(|i| [f32_to_f16(i as f32), f32_to_f16(-(i as f32))])
        .collect();
    let golden_indices = [0_u16, 1, 2, 63];

    let mat = pack_out_pair(4, 2, 6, &golden_indices, &row_scales, &codebook_64).unwrap();
    assert_eq!(mat.packed_indices, vec![0x40, 0x20, 0xfc]);
    assert_eq!(exact_payload_bytes(4, 2, 6).unwrap(), 267);
    assert_eq!(mat.payload_bytes().unwrap(), 267);

    let decoded = decode_out_pair(&mat).unwrap();
    assert_eq!(
        decoded,
        vec![0.0_f32, 1.0, 0.0, -2.0, 1.0, 31.5, -2.0, -63.0]
    );

    // 2. b=9 (512 centroids): index 511 roundtrips cleanly without u8 truncation!
    let codebook_512: Vec<[u16; 2]> = (0..512)
        .map(|i| [f32_to_f16((i as f32) * 0.25), f32_to_f16(-(i as f32) * 0.5)])
        .collect();
    let scales_4 = [
        f32_to_f16(1.0),
        f32_to_f16(1.0),
        f32_to_f16(2.0),
        f32_to_f16(0.5),
    ];
    let idx_b9 = [0_u16, 255, 256, 511];
    let mat_b9 = pack_out_pair(4, 2, 9, &idx_b9, &scales_4, &codebook_512).unwrap();
    // ceil(2 * 2 * 9 / 8) = 5 B + 8 B scales + 2048 B codebook = 2061 B.
    assert_eq!(mat_b9.packed_indices.len(), 5);
    assert_eq!(exact_payload_bytes(4, 2, 9).unwrap(), 2061);
    assert_eq!(unpack_out_pair_indices(&mat_b9).unwrap(), idx_b9.to_vec());

    let dec_b9 = decode_out_pair(&mat_b9).unwrap();
    // Pair (p=1, k=1) has index 511: c0 = 127.75 * 2.0 = 255.5, c1 = -255.5 * 0.5 = -127.75.
    assert_eq!(dec_b9[2 * 2 + 1], f16_to_f32(codebook_512[511][0]) * 2.0);
    assert_eq!(dec_b9[3 * 2 + 1], f16_to_f32(codebook_512[511][1]) * 0.5);
    assert_eq!(dec_b9[2 * 2 + 1], 255.5_f32);
    assert_eq!(dec_b9[3 * 2 + 1], -127.75_f32);

    // 3. Odd logical rows (N=3, K=3): dummy row 3 masked out on decode even with non-zero c1.
    let codebook_4: Vec<[u16; 2]> = vec![
        [f32_to_f16(1.0), f32_to_f16(99.0)],
        [f32_to_f16(-1.0), f32_to_f16(-99.0)],
        [f32_to_f16(2.0), f32_to_f16(50.0)],
        [f32_to_f16(-2.0), f32_to_f16(-50.0)],
    ];
    let scales_3 = [f32_to_f16(1.0), f32_to_f16(0.5), f32_to_f16(3.0)];
    let odd_indices = [0_u16, 1, 2, 3, 0, 2]; // ceil(3/2)*3 = 6 indices
    let mat_odd = pack_out_pair(3, 3, 2, &odd_indices, &scales_3, &codebook_4).unwrap();
    let dec_odd = decode_out_pair(&mat_odd).unwrap();
    assert_eq!(dec_odd.len(), 9);
    assert_eq!(
        dec_odd,
        vec![
            1.0, -1.0, 2.0, // row 0: scale 1.0 * [1, -1, 2]
            49.5, -49.5, 25.0, // row 1: scale 0.5 * [99, -99, 50]
            -6.0, 3.0, 6.0, // row 2: scale 3.0 * [-2, 1, 2] (dummy row 3 masked out)
        ]
    );

    // 4. End-to-end deterministic train_out_pair_matrix on odd rows + zero row across b in {1, 4, 6, 9}.
    let (n_rows, n_cols) = (7, 16);
    let mut weights = Vec::with_capacity(n_rows * n_cols);
    for r in 0..n_rows {
        for k in 0..n_cols {
            if r == 3 {
                weights.push(0.0_f32);
            } else {
                let v = (((r * 13 + k * 7) % 19) as f32 - 9.0) * 0.25;
                weights.push(v);
            }
        }
    }
    let trained_a = train_out_pair_matrix(&weights, n_rows, n_cols, 4, 777, 15, &cancel).unwrap();
    let trained_b = train_out_pair_matrix(&weights, n_rows, n_cols, 4, 777, 15, &cancel).unwrap();
    assert_eq!(trained_a, trained_b);
    assert_eq!(trained_a.digest(), trained_b.digest());
    let rec_trained = decode_out_pair(&trained_a).unwrap();
    assert_eq!(rec_trained.len(), n_rows * n_cols);
    assert!(
        rec_trained[3 * n_cols..4 * n_cols]
            .iter()
            .all(|&v| v == 0.0)
    );
    assert!(
        mse(&weights, &rec_trained) < 0.25,
        "trained OutPair b=4 MSE too high: {}",
        mse(&weights, &rec_trained)
    );

    // Higher b=9 on the same matrix recovers with near-zero FP16 error.
    let trained_b9 = train_out_pair_matrix(&weights, n_rows, n_cols, 9, 777, 10, &cancel).unwrap();
    let rec_b9 = decode_out_pair(&trained_b9).unwrap();
    assert!(
        mse(&weights, &rec_b9) < 1e-5,
        "trained OutPair b=9 MSE too high: {}",
        mse(&weights, &rec_b9)
    );
}

#[test]
fn t_q53_neg() {
    let codebook_4 = vec![[f32_to_f16(1.0), f32_to_f16(-1.0)]; 4];
    let scales_3 = [f32_to_f16(1.0); 3];

    // 1. Pairing along K instead of output rows N: N=3, K=4 has ceil(3/2)*4 = 8 indices,
    //    NOT 3*ceil(4/2) = 6 -> BlockGeometry (exit 52).
    let k_paired_indices = vec![0_u16; 6];
    let err = pack_out_pair(3, 4, 2, &k_paired_indices, &scales_3, &codebook_4).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(err.cli_exit_code(), 52);

    // 2. Dirty non-zero trailing padding bits in packed_indices -> BlockGeometry (exit 52).
    //    N=3, K=3, b=2 -> 6 indices = 12 bits -> 2 bytes, top 4 bits of byte 1 MUST be 0.
    let mut dirty = pack_out_pair(3, 3, 2, &[0, 1, 2, 3, 0, 1], &scales_3, &codebook_4).unwrap();
    dirty.packed_indices[1] |= 0x80;
    let err = decode_out_pair(&dirty).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(err.cli_exit_code(), 52);

    // 3. Invalid bits_per_pair (0 or 10) -> CodebookInvalid (exit 57).
    for bad_b in [0_u8, 10, 16] {
        let err = exact_payload_bytes(4, 2, bad_b).unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::CodebookInvalid));
        assert_eq!(err.cli_exit_code(), 57);
    }

    // 4. Empty codebook -> CodebookInvalid (exit 57).
    let err = pack_out_pair(2, 2, 2, &[0, 0], &[f32_to_f16(1.0); 2], &[]).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::CodebookInvalid));
    assert_eq!(err.cli_exit_code(), 57);

    // 5. Out-of-range index (>= 2^b) -> CodebookInvalid (exit 57).
    let err = pack_out_pair(2, 2, 2, &[0, 4], &[f32_to_f16(1.0); 2], &codebook_4).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::CodebookInvalid));
    assert_eq!(err.cli_exit_code(), 57);

    // 6. b=9 stream truncated to u8 length (1 byte per index instead of ceil(9*N/8)) -> exit 57.
    let codebook_512 = vec![[f32_to_f16(1.0), f32_to_f16(-1.0)]; 512];
    let mut trunc_b9 = pack_out_pair(
        4,
        2,
        9,
        &[0, 1, 2, 511],
        &[f32_to_f16(1.0); 4],
        &codebook_512,
    )
    .unwrap();
    trunc_b9.packed_indices.truncate(4); // 4 bytes = u8-truncated length for 4 indices
    let err = decode_out_pair(&trunc_b9).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::CodebookInvalid));
    assert_eq!(err.cli_exit_code(), 57);

    // 7. Overflow in exact_payload_bytes_u64 -> BlockGeometry (exit 52).
    let err = exact_payload_bytes_u64(u64::MAX, u64::MAX, 6).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(err.cli_exit_code(), 52);

    // 8. Negative / -0.0 FP16 row scale -> ScaleUnderflowOrNan (exit 53).
    let err = pack_out_pair(
        2,
        2,
        2,
        &[0, 1],
        &[0x8000_u16, f32_to_f16(1.0)],
        &codebook_4,
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ScaleUnderflowOrNan));
    assert_eq!(err.cli_exit_code(), 53);
}

//! Zero-allocation fused GGML quantized row dot products and parallel row-sharded CPU GEMV.
//!
//! Eliminates per-row `Vec<f32>` dequantization buffers, factors sub-block scales & mins outside
//! inner loops (`d * sum(q_i * x_i) - min * sum(x_i)`), uses 4-way unrolled accumulators for
//! ARM NEON / x86 AVX2+FMA auto-vectorization, and parallelizes large GEMVs across CPU cores
//! using `std::thread::scope` with zero `unsafe` code and zero external dependencies.

use tensvode_core_dtype::{bf16_to_f32, f16_to_f32};
use tensvode_core_error::{CoreError, CoreResult};

use crate::iq2s_grid::IQ2S_GRID;
use crate::kquants::{
    GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL,
    GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0, KVALUES_IQ4NL, QK_K, decode_ggml_bytes_to_f32, dot_nvfp4_f32, get_scale_min_k4,
    ggml_tensor_byte_len, unpack_q3_k_scales,
};

/// Computes `dot(dequant(row_bytes), x)` directly over a single GGML quantized or dense row
/// without heap allocation.
pub fn dot_ggml_row_f32(ggml_type: u32, row_bytes: &[u8], x: &[f32]) -> CoreResult<f32> {
    let n = x.len();
    let expected = ggml_tensor_byte_len(ggml_type, n)?;
    if row_bytes.len() != expected {
        return Err(CoreError::ArtifactCorrupted(
            "dot_ggml_row_f32 row byte length mismatch",
        ));
    }

    match ggml_type {
        GGML_TYPE_F32 => Ok(dot_f32_bytes(row_bytes, x)),
        GGML_TYPE_F16 => Ok(dot_f16_bytes(row_bytes, x)),
        GGML_TYPE_BF16 => Ok(dot_bf16_bytes(row_bytes, x)),
        GGML_TYPE_Q4_0 => Ok(dot_q4_0_row(row_bytes, x)),
        GGML_TYPE_Q4_1 => Ok(dot_q4_1_row(row_bytes, x)),
        GGML_TYPE_Q5_0 => Ok(dot_q5_0_row(row_bytes, x)),
        GGML_TYPE_Q5_1 => Ok(dot_q5_1_row(row_bytes, x)),
        GGML_TYPE_Q8_0 => Ok(dot_q8_0_row(row_bytes, x)),
        GGML_TYPE_Q2_K => Ok(dot_q2_k_row(row_bytes, x)),
        GGML_TYPE_Q3_K => Ok(dot_q3_k_row(row_bytes, x)),
        GGML_TYPE_Q4_K => Ok(dot_q4_k_row(row_bytes, x)),
        GGML_TYPE_Q5_K => Ok(dot_q5_k_row(row_bytes, x)),
        GGML_TYPE_Q6_K => Ok(dot_q6_k_row(row_bytes, x)),
        GGML_TYPE_IQ4_NL => Ok(dot_iq4_nl_row(row_bytes, x)),
        GGML_TYPE_IQ2_S => Ok(dot_iq2_s_row(row_bytes, x)),
        GGML_TYPE_IQ4_XS => Ok(dot_iq4_xs_row(row_bytes, x)),
        GGML_TYPE_NVFP4 => dot_nvfp4_f32(row_bytes, x),
        _ => {
            let decoded = decode_ggml_bytes_to_f32(ggml_type, row_bytes, n)?;
            let mut acc = 0.0_f32;
            for (&w, &xv) in decoded.iter().zip(x.iter()) {
                acc = w.mul_add(xv, acc);
            }
            Ok(acc)
        }
    }
}

/// Executes `out[r] = scale * dot(W[r, :], x)` over a row-major quantized matrix using
/// zero-allocation fused dot products and multi-threaded row sharding for large matrices.
pub fn gemv_ggml_parallel_into(
    ggml_type: u32,
    raw_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
    x: &[f32],
    scale: f32,
    out: &mut [f32],
) -> CoreResult<()> {
    if x.len() != in_dim || out.len() != out_dim {
        return Err(CoreError::InvalidLayout(
            "gemv_ggml_parallel_into dimension mismatch",
        ));
    }
    let row_bytes = ggml_tensor_byte_len(ggml_type, in_dim)?;
    let expected = row_bytes
        .checked_mul(out_dim)
        .ok_or(CoreError::InvalidLayout("matrix byte size overflow"))?;
    if raw_bytes.len() != expected {
        return Err(CoreError::ArtifactCorrupted(
            "gemv_ggml_parallel_into matrix payload length mismatch",
        ));
    }
    if out_dim == 0 {
        return Ok(());
    }

    let work_elements = in_dim.saturating_mul(out_dim);
    let max_threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(16);

    if max_threads <= 1 || out_dim < 128 || work_elements < 65_536 {
        for (row_idx, dst) in out.iter_mut().enumerate() {
            let row = &raw_bytes[row_idx * row_bytes..(row_idx + 1) * row_bytes];
            *dst = scale * dot_ggml_row_f32(ggml_type, row, x)?;
        }
        return Ok(());
    }

    let num_workers = max_threads.min(out_dim.div_ceil(32));
    let rows_per_chunk = out_dim.div_ceil(num_workers);

    let first_err: std::sync::Mutex<Option<CoreError>> = std::sync::Mutex::new(None);
    std::thread::scope(|scope| {
        for (chunk_idx, out_chunk) in out.chunks_mut(rows_per_chunk).enumerate() {
            let row_start = chunk_idx * rows_per_chunk;
            let mat_slice =
                &raw_bytes[row_start * row_bytes..(row_start + out_chunk.len()) * row_bytes];
            let err_ref = &first_err;
            scope.spawn(move || {
                for (local_r, dst) in out_chunk.iter_mut().enumerate() {
                    let row = &mat_slice[local_r * row_bytes..(local_r + 1) * row_bytes];
                    match dot_ggml_row_f32(ggml_type, row, x) {
                        Ok(dot) => *dst = scale * dot,
                        Err(e) => {
                            if let Ok(mut guard) = err_ref.lock() {
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                            }
                            return;
                        }
                    }
                }
            });
        }
    });

    if let Ok(mut guard) = first_err.lock() {
        if let Some(err) = guard.take() {
            return Err(err);
        }
    }
    Ok(())
}

#[inline]
fn dot_f32_bytes(row: &[u8], x: &[f32]) -> f32 {
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let chunks_r = row.chunks_exact(16);
    let chunks_x = x.chunks_exact(4);
    let rem_r = chunks_r.remainder();
    let rem_x = chunks_x.remainder();
    for (rb, xb) in chunks_r.zip(chunks_x) {
        let w0 = f32::from_le_bytes([rb[0], rb[1], rb[2], rb[3]]);
        let w1 = f32::from_le_bytes([rb[4], rb[5], rb[6], rb[7]]);
        let w2 = f32::from_le_bytes([rb[8], rb[9], rb[10], rb[11]]);
        let w3 = f32::from_le_bytes([rb[12], rb[13], rb[14], rb[15]]);
        s0 = w0.mul_add(xb[0], s0);
        s1 = w1.mul_add(xb[1], s1);
        s2 = w2.mul_add(xb[2], s2);
        s3 = w3.mul_add(xb[3], s3);
    }
    let mut tail = 0.0_f32;
    for (rb, &xv) in rem_r.chunks_exact(4).zip(rem_x.iter()) {
        let w = f32::from_le_bytes([rb[0], rb[1], rb[2], rb[3]]);
        tail = w.mul_add(xv, tail);
    }
    (s0 + s1) + (s2 + s3) + tail
}

#[inline]
fn dot_f16_bytes(row: &[u8], x: &[f32]) -> f32 {
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let chunks_r = row.chunks_exact(8);
    let chunks_x = x.chunks_exact(4);
    let rem_r = chunks_r.remainder();
    let rem_x = chunks_x.remainder();
    for (rb, xb) in chunks_r.zip(chunks_x) {
        s0 = f16_to_f32(u16::from_le_bytes([rb[0], rb[1]])).mul_add(xb[0], s0);
        s1 = f16_to_f32(u16::from_le_bytes([rb[2], rb[3]])).mul_add(xb[1], s1);
        s2 = f16_to_f32(u16::from_le_bytes([rb[4], rb[5]])).mul_add(xb[2], s2);
        s3 = f16_to_f32(u16::from_le_bytes([rb[6], rb[7]])).mul_add(xb[3], s3);
    }
    let mut tail = 0.0_f32;
    for (rb, &xv) in rem_r.chunks_exact(2).zip(rem_x.iter()) {
        tail = f16_to_f32(u16::from_le_bytes([rb[0], rb[1]])).mul_add(xv, tail);
    }
    (s0 + s1) + (s2 + s3) + tail
}

#[inline]
fn dot_bf16_bytes(row: &[u8], x: &[f32]) -> f32 {
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let chunks_r = row.chunks_exact(8);
    let chunks_x = x.chunks_exact(4);
    let rem_r = chunks_r.remainder();
    let rem_x = chunks_x.remainder();
    for (rb, xb) in chunks_r.zip(chunks_x) {
        s0 = bf16_to_f32(u16::from_le_bytes([rb[0], rb[1]])).mul_add(xb[0], s0);
        s1 = bf16_to_f32(u16::from_le_bytes([rb[2], rb[3]])).mul_add(xb[1], s1);
        s2 = bf16_to_f32(u16::from_le_bytes([rb[4], rb[5]])).mul_add(xb[2], s2);
        s3 = bf16_to_f32(u16::from_le_bytes([rb[6], rb[7]])).mul_add(xb[3], s3);
    }
    let mut tail = 0.0_f32;
    for (rb, &xv) in rem_r.chunks_exact(2).zip(rem_x.iter()) {
        tail = bf16_to_f32(u16::from_le_bytes([rb[0], rb[1]])).mul_add(xv, tail);
    }
    (s0 + s1) + (s2 + s3) + tail
}

#[inline]
fn dot_q4_0_row(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.chunks_exact(18).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut s_lo = 0.0_f32;
        let mut s_hi = 0.0_f32;
        for j in 0..16 {
            let byte = qs[j];
            let lo = (i32::from(byte & 0x0f) - 8) as f32;
            let hi = (i32::from(byte >> 4) - 8) as f32;
            s_lo = lo.mul_add(xb[j], s_lo);
            s_hi = hi.mul_add(xb[j + 16], s_hi);
        }
        total = d.mul_add(s_lo + s_hi, total);
    }
    total
}

#[inline]
fn dot_q4_1_row(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.chunks_exact(20).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qs = &blk[4..20];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut sq = 0.0_f32;
        let mut sx = 0.0_f32;
        for j in 0..16 {
            let byte = qs[j];
            let x0 = xb[j];
            let x1 = xb[j + 16];
            sq = f32::from(byte & 0x0f).mul_add(x0, sq);
            sq = f32::from(byte >> 4).mul_add(x1, sq);
            sx += x0 + x1;
        }
        total += d.mul_add(sq, m * sx);
    }
    total
}

#[inline]
fn dot_q5_0_row(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.chunks_exact(22).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut s = 0.0_f32;
        for j in 0..16 {
            let byte = qs[j];
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let q0 = ((u32::from(byte & 0x0f) | xh0) as i32 - 16) as f32;
            let q1 = ((u32::from(byte >> 4) | xh1) as i32 - 16) as f32;
            s = q0.mul_add(xb[j], s);
            s = q1.mul_add(xb[j + 16], s);
        }
        total = d.mul_add(s, total);
    }
    total
}

#[inline]
fn dot_q5_1_row(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.chunks_exact(24).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut sq = 0.0_f32;
        let mut sx = 0.0_f32;
        for j in 0..16 {
            let byte = qs[j];
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let q0 = (u32::from(byte & 0x0f) | xh0) as f32;
            let q1 = (u32::from(byte >> 4) | xh1) as f32;
            let x0 = xb[j];
            let x1 = xb[j + 16];
            sq = q0.mul_add(x0, sq);
            sq = q1.mul_add(x1, sq);
            sx += x0 + x1;
        }
        total += d.mul_add(sq, m * sx);
    }
    total
}

#[inline]
fn dot_q8_0_row(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.chunks_exact(34).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut s0 = 0.0_f32;
        let mut s1 = 0.0_f32;
        let mut s2 = 0.0_f32;
        let mut s3 = 0.0_f32;
        for j in (0..32).step_by(4) {
            s0 = f32::from(qs[j] as i8).mul_add(xb[j], s0);
            s1 = f32::from(qs[j + 1] as i8).mul_add(xb[j + 1], s1);
            s2 = f32::from(qs[j + 2] as i8).mul_add(xb[j + 2], s2);
            s3 = f32::from(qs[j + 3] as i8).mul_add(xb[j + 3], s3);
        }
        total = d.mul_add((s0 + s1) + (s2 + s3), total);
    }
    total
}

#[inline]
fn dot_q2_k_row(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.chunks_exact(84).enumerate() {
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let xb = &x[b * QK_K..(b + 1) * QK_K];

        let mut is = 0_usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let base = half * 128 + j * 32;

                let sc0 = scales[is];
                is += 1;
                let dl0 = d * f32::from(sc0 & 0x0f);
                let ml0 = dmin * f32::from(sc0 >> 4);
                let mut sq0 = 0.0_f32;
                let mut sx0 = 0.0_f32;
                for l in 0..16 {
                    let xv = xb[base + l];
                    sq0 = f32::from((q[l] >> shift) & 0x03).mul_add(xv, sq0);
                    sx0 += xv;
                }
                total += dl0.mul_add(sq0, -ml0 * sx0);

                let sc1 = scales[is];
                is += 1;
                let dl1 = d * f32::from(sc1 & 0x0f);
                let ml1 = dmin * f32::from(sc1 >> 4);
                let mut sq1 = 0.0_f32;
                let mut sx1 = 0.0_f32;
                for l in 0..16 {
                    let xv = xb[base + 16 + l];
                    sq1 = f32::from((q[16 + l] >> shift) & 0x03).mul_add(xv, sq1);
                    sx1 += xv;
                }
                total += dl1.mul_add(sq1, -ml1 * sx1);
            }
        }
    }
    total
}

#[inline]
fn dot_q3_k_row(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.chunks_exact(110).enumerate() {
        let hm = &blk[0..32];
        let qs = &blk[32..96];
        let mut raw_scales = [0_u8; 12];
        raw_scales.copy_from_slice(&blk[96..108]);
        let scales = unpack_q3_k_scales(&raw_scales);
        let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
        let xb = &x[b * QK_K..(b + 1) * QK_K];

        let mut is = 0_usize;
        let mut m = 1_u8;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let base = half * 128 + j * 32;

                let dl0 = d_all * ((i32::from(scales[is]) - 32) as f32);
                is += 1;
                let mut sq0 = 0.0_f32;
                for l in 0..16 {
                    let qv = (i32::from((q[l] >> shift) & 0x03)
                        - if (hm[l] & m) != 0 { 0 } else { 4 }) as f32;
                    sq0 = qv.mul_add(xb[base + l], sq0);
                }
                total = dl0.mul_add(sq0, total);

                let dl1 = d_all * ((i32::from(scales[is]) - 32) as f32);
                is += 1;
                let mut sq1 = 0.0_f32;
                for l in 0..16 {
                    let qv = (i32::from((q[l + 16] >> shift) & 0x03)
                        - if (hm[l + 16] & m) != 0 { 0 } else { 4 })
                        as f32;
                    sq1 = qv.mul_add(xb[base + 16 + l], sq1);
                }
                total = dl1.mul_add(sq1, total);

                m = m.wrapping_shl(1);
            }
        }
    }
    total
}

#[inline]
fn dot_q4_k_row(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.chunks_exact(144).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let mut scales = [0_u8; 12];
        scales.copy_from_slice(&blk[4..16]);
        let qs = &blk[16..144];
        let xb = &x[b * QK_K..(b + 1) * QK_K];

        let mut is = 0_usize;
        for chunk_idx in 0..4 {
            let q = &qs[chunk_idx * 32..(chunk_idx + 1) * 32];
            let x_lo = &xb[chunk_idx * 64..chunk_idx * 64 + 32];
            let x_hi = &xb[chunk_idx * 64 + 32..(chunk_idx + 1) * 64];
            let (sc1, m1_raw) = get_scale_min_k4(is, &scales);
            let (sc2, m2_raw) = get_scale_min_k4(is + 1, &scales);
            let d1 = d * f32::from(sc1);
            let m1 = dmin * f32::from(m1_raw);
            let d2 = d * f32::from(sc2);
            let m2 = dmin * f32::from(m2_raw);

            let mut sq1 = 0.0_f32;
            let mut sx1 = 0.0_f32;
            let mut sq2 = 0.0_f32;
            let mut sx2 = 0.0_f32;
            for l in 0..32 {
                let byte = q[l];
                let xv1 = x_lo[l];
                let xv2 = x_hi[l];
                sq1 = f32::from(byte & 0x0f).mul_add(xv1, sq1);
                sx1 += xv1;
                sq2 = f32::from(byte >> 4).mul_add(xv2, sq2);
                sx2 += xv2;
            }
            total += d1.mul_add(sq1, -m1 * sx1) + d2.mul_add(sq2, -m2 * sx2);
            is += 2;
        }
    }
    total
}

#[inline]
fn dot_q5_k_row(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.chunks_exact(176).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let mut scales = [0_u8; 12];
        scales.copy_from_slice(&blk[4..16]);
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let xb = &x[b * QK_K..(b + 1) * QK_K];

        let mut is = 0_usize;
        let mut u1 = 1_u8;
        let mut u2 = 2_u8;
        for chunk_idx in 0..4 {
            let ql = &qs[chunk_idx * 32..(chunk_idx + 1) * 32];
            let x_lo = &xb[chunk_idx * 64..chunk_idx * 64 + 32];
            let x_hi = &xb[chunk_idx * 64 + 32..(chunk_idx + 1) * 64];
            let (sc1, m1_raw) = get_scale_min_k4(is, &scales);
            let (sc2, m2_raw) = get_scale_min_k4(is + 1, &scales);
            let d1 = d * f32::from(sc1);
            let m1 = dmin * f32::from(m1_raw);
            let d2 = d * f32::from(sc2);
            let m2 = dmin * f32::from(m2_raw);

            let mut sq1 = 0.0_f32;
            let mut sx1 = 0.0_f32;
            let mut sq2 = 0.0_f32;
            let mut sx2 = 0.0_f32;
            for l in 0..32 {
                let hi1 = if (qh[l] & u1) != 0 { 16_u8 } else { 0_u8 };
                let hi2 = if (qh[l] & u2) != 0 { 16_u8 } else { 0_u8 };
                let xv1 = x_lo[l];
                let xv2 = x_hi[l];
                sq1 = f32::from((ql[l] & 0x0f) + hi1).mul_add(xv1, sq1);
                sx1 += xv1;
                sq2 = f32::from((ql[l] >> 4) + hi2).mul_add(xv2, sq2);
                sx2 += xv2;
            }
            total += d1.mul_add(sq1, -m1 * sx1) + d2.mul_add(sq2, -m2 * sx2);
            is += 2;
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);
        }
    }
    total
}

#[inline]
fn dot_q6_k_row(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.chunks_exact(210).enumerate() {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let xb = &x[b * QK_K..(b + 1) * QK_K];

        let mut blk_acc = 0.0_f32;
        for half in 0..2 {
            let y_base = half * 128;
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];

            for l in 0..32 {
                let is = l / 16;
                let q1 = (i32::from((ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4)) - 32) as f32;
                let q2 =
                    (i32::from((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4)) - 32) as f32;
                let q3 = (i32::from((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) - 32) as f32;
                let q4 =
                    (i32::from((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) - 32) as f32;

                blk_acc = (f32::from(sc_h[is] as i8) * q1).mul_add(xb[y_base + l], blk_acc);
                blk_acc =
                    (f32::from(sc_h[is + 2] as i8) * q2).mul_add(xb[y_base + l + 32], blk_acc);
                blk_acc =
                    (f32::from(sc_h[is + 4] as i8) * q3).mul_add(xb[y_base + l + 64], blk_acc);
                blk_acc =
                    (f32::from(sc_h[is + 6] as i8) * q4).mul_add(xb[y_base + l + 96], blk_acc);
            }
        }
        total = d.mul_add(blk_acc, total);
    }
    total
}

#[inline]
fn dot_iq4_nl_row(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.chunks_exact(18).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut s = 0.0_f32;
        for j in 0..16 {
            let lo = usize::from(qs[j] & 0x0f);
            let hi = usize::from(qs[j] >> 4);
            s = f32::from(KVALUES_IQ4NL[lo]).mul_add(xb[j], s);
            s = f32::from(KVALUES_IQ4NL[hi]).mul_add(xb[j + 16], s);
        }
        total = d.mul_add(s, total);
    }
    total
}

#[inline]
fn dot_iq2_s_row(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.chunks_exact(82).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs_lo = &blk[2..34];
        let signs = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let xb = &x[b * QK_K..(b + 1) * QK_K];

        for ib32 in 0..8 {
            let db0 = d * (0.5_f32 + f32::from(scales[ib32] & 0x0f)) * 0.25_f32;
            let db1 = d * (0.5_f32 + f32::from(scales[ib32] >> 4)) * 0.25_f32;
            let qs_grp = &qs_lo[ib32 * 4..(ib32 + 1) * 4];
            let signs_grp = &signs[ib32 * 4..(ib32 + 1) * 4];
            let qh_byte = usize::from(qh[ib32]);

            let mut s0 = 0.0_f32;
            let mut s1 = 0.0_f32;
            for l in 0..4 {
                let grid_idx = usize::from(qs_grp[l]) | ((qh_byte << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[grid_idx].to_le_bytes();
                let sign_mask = signs_grp[l];
                let x_sub = &xb[ib32 * 32 + l * 8..ib32 * 32 + (l + 1) * 8];
                let mut acc = 0.0_f32;
                for j in 0..8 {
                    let g = if (sign_mask & (1_u8 << j)) != 0 {
                        -f32::from(grid[j])
                    } else {
                        f32::from(grid[j])
                    };
                    acc = g.mul_add(x_sub[j], acc);
                }
                if l < 2 {
                    s0 += acc;
                } else {
                    s1 += acc;
                }
            }
            total = db0.mul_add(s0, db1.mul_add(s1, total));
        }
    }
    total
}

#[inline]
fn dot_iq4_xs_row(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.chunks_exact(136).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let xb = &x[b * QK_K..(b + 1) * QK_K];

        for ib in 0..8 {
            let ls_lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f;
            let ls_hi = (((scales_h >> (2 * ib)) & 0x03) as u8) << 4;
            let ls = i32::from(ls_lo | ls_hi);
            let dl = d * ((ls - 32) as f32);
            let q4 = &qs[ib * 16..(ib + 1) * 16];
            let base = ib * 32;
            let mut s = 0.0_f32;
            for j in 0..16 {
                let lo = usize::from(q4[j] & 0x0f);
                let hi = usize::from(q4[j] >> 4);
                s = f32::from(KVALUES_IQ4NL[lo]).mul_add(xb[base + j], s);
                s = f32::from(KVALUES_IQ4NL[hi]).mul_add(xb[base + j + 16], s);
            }
            total = dl.mul_add(s, total);
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensvode_core_dtype::f32_to_f16;

    fn make_deterministic_row(ggml_type: u32, in_dim: usize, seed: u64) -> Vec<u8> {
        let byte_len = ggml_tensor_byte_len(ggml_type, in_dim).unwrap_or(0);
        let mut raw = vec![0_u8; byte_len];
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        for b in &mut raw {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = ((s >> 33) & 0xff) as u8;
        }
        // Keep FP16/F32/BF16 scales strictly finite and modest so reference vs fused dot is well-conditioned.
        let finite_scale = f32_to_f16(0.0625).to_le_bytes();
        let finite_min = f32_to_f16(0.03125).to_le_bytes();
        match ggml_type {
            GGML_TYPE_F32 => {
                for (i, ch) in raw.chunks_exact_mut(4).enumerate() {
                    let v = (((i as i32 % 17) - 8) as f32) * 0.05;
                    ch.copy_from_slice(&v.to_le_bytes());
                }
            }
            GGML_TYPE_F16 => {
                for (i, ch) in raw.chunks_exact_mut(2).enumerate() {
                    let v = (((i as i32 % 13) - 6) as f32) * 0.05;
                    ch.copy_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            }
            GGML_TYPE_BF16 => {
                for (i, ch) in raw.chunks_exact_mut(2).enumerate() {
                    let v = (((i as i32 % 13) - 6) as f32) * 0.05;
                    let bits = (v.to_bits() >> 16) as u16;
                    ch.copy_from_slice(&bits.to_le_bytes());
                }
            }
            GGML_TYPE_Q4_0 | GGML_TYPE_IQ4_NL => {
                for blk in raw.chunks_exact_mut(18) {
                    blk[0..2].copy_from_slice(&finite_scale);
                }
            }
            GGML_TYPE_Q4_1 => {
                for blk in raw.chunks_exact_mut(20) {
                    blk[0..2].copy_from_slice(&finite_scale);
                    blk[2..4].copy_from_slice(&finite_min);
                }
            }
            GGML_TYPE_Q5_0 => {
                for blk in raw.chunks_exact_mut(22) {
                    blk[0..2].copy_from_slice(&finite_scale);
                }
            }
            GGML_TYPE_Q5_1 => {
                for blk in raw.chunks_exact_mut(24) {
                    blk[0..2].copy_from_slice(&finite_scale);
                    blk[2..4].copy_from_slice(&finite_min);
                }
            }
            GGML_TYPE_Q8_0 => {
                for blk in raw.chunks_exact_mut(34) {
                    blk[0..2].copy_from_slice(&finite_scale);
                }
            }
            GGML_TYPE_Q2_K => {
                for blk in raw.chunks_exact_mut(84) {
                    blk[80..82].copy_from_slice(&finite_scale);
                    blk[82..84].copy_from_slice(&finite_min);
                }
            }
            GGML_TYPE_Q3_K => {
                for blk in raw.chunks_exact_mut(110) {
                    blk[108..110].copy_from_slice(&finite_scale);
                }
            }
            GGML_TYPE_Q4_K => {
                for blk in raw.chunks_exact_mut(144) {
                    blk[0..2].copy_from_slice(&finite_scale);
                    blk[2..4].copy_from_slice(&finite_min);
                }
            }
            GGML_TYPE_Q5_K => {
                for blk in raw.chunks_exact_mut(176) {
                    blk[0..2].copy_from_slice(&finite_scale);
                    blk[2..4].copy_from_slice(&finite_min);
                }
            }
            GGML_TYPE_Q6_K => {
                for blk in raw.chunks_exact_mut(210) {
                    blk[208..210].copy_from_slice(&finite_scale);
                }
            }
            GGML_TYPE_IQ2_S => {
                for blk in raw.chunks_exact_mut(82) {
                    blk[0..2].copy_from_slice(&finite_scale);
                }
            }
            GGML_TYPE_IQ4_XS => {
                for blk in raw.chunks_exact_mut(136) {
                    blk[0..2].copy_from_slice(&finite_scale);
                }
            }
            GGML_TYPE_NVFP4 => {
                for blk in raw.chunks_exact_mut(36) {
                    blk[0..4].copy_from_slice(&[0x38, 0x38, 0x38, 0x38]);
                }
            }
            _ => {}
        }
        raw
    }

    #[test]
    fn fused_dot_and_parallel_gemv_match_reference_across_all_ggml_quants() {
        let in_dim = 512;
        let x: Vec<f32> = (0..in_dim)
            .map(|i| (((i as i32 % 19) - 9) as f32) * 0.03)
            .collect();
        let types = [
            GGML_TYPE_F32,
            GGML_TYPE_F16,
            GGML_TYPE_BF16,
            GGML_TYPE_Q4_0,
            GGML_TYPE_Q4_1,
            GGML_TYPE_Q5_0,
            GGML_TYPE_Q5_1,
            GGML_TYPE_Q8_0,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
            GGML_TYPE_Q4_K,
            GGML_TYPE_Q5_K,
            GGML_TYPE_Q6_K,
            GGML_TYPE_IQ4_NL,
            GGML_TYPE_IQ2_S,
            GGML_TYPE_IQ4_XS,
            GGML_TYPE_NVFP4,
        ];
        for &ty in &types {
            let row = make_deterministic_row(ty, in_dim, u64::from(ty) + 17);
            let decoded = decode_ggml_bytes_to_f32(ty, &row, in_dim).unwrap_or_default();
            let ref_dot: f32 = decoded.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
            let fused_dot = dot_ggml_row_f32(ty, &row, &x).unwrap_or(f32::NAN);
            let diff = (ref_dot - fused_dot).abs();
            assert!(
                diff <= 1e-3,
                "ggml_type={ty} fused dot mismatch: ref={ref_dot} fused={fused_dot} diff={diff}"
            );
        }

        // Verify multi-threaded parallel GEMV (`out_dim = 256`, `in_dim = 512`, `131_072 >= 65_536`).
        let out_dim = 256;
        let row_bytes = ggml_tensor_byte_len(GGML_TYPE_Q4_K, in_dim).unwrap_or(0);
        let mut mat = Vec::with_capacity(out_dim * row_bytes);
        for r in 0..out_dim {
            mat.extend_from_slice(&make_deterministic_row(
                GGML_TYPE_Q4_K,
                in_dim,
                r as u64 + 3,
            ));
        }
        let mut par_out = vec![0.0_f32; out_dim];
        assert!(
            gemv_ggml_parallel_into(
                GGML_TYPE_Q4_K,
                &mat,
                in_dim,
                out_dim,
                &x,
                0.75,
                &mut par_out
            )
            .is_ok()
        );
        for (r, &got) in par_out.iter().enumerate() {
            let row = &mat[r * row_bytes..(r + 1) * row_bytes];
            let dec = decode_ggml_bytes_to_f32(GGML_TYPE_Q4_K, row, in_dim).unwrap_or_default();
            let expected: f32 = 0.75 * dec.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum::<f32>();
            assert!(
                (got - expected).abs() <= 1e-3,
                "parallel Q4_K GEMV mismatch at row {r}: got={got} expected={expected}"
            );
        }
    }
}

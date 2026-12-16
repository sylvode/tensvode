//! Target quantizer reverse-LDLQ passes (`Ih4Swar`, `OutPair`, `ScalarSymInt`) for `ldlq.fit_pairs.v1`.

use crate::fp16::{
    bits_pack_lsb0, canonical_f16_bits, f16_to_f32, f32_to_f16_rne, ih4_bit_allocation,
    ih4_decode_coord_alu, ih4_decode_quad_alu, ih4_encode_coord_alu, ih4_ortho_transform_4,
    pack_ih4_swar_words, store_then_read_positive_f16_scale,
};
use crate::ldlq::{
    DownActivationProvenance, LdlqConfig, LdlqEncodedPayload, LdlqFeedbackMode, LdlqQuantTarget,
};
use tensvode_quant_core::{
    CancelToken, CoreError, CoreResult, QuantErrorCode, checked_groups_per_row,
};

pub(crate) fn validate_ldlq_config(cfg: &LdlqConfig, cols_k: usize) -> CoreResult<()> {
    if cols_k == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ldlq.fit_pairs.v1",
            "cols_k must be >= 1",
        ));
    }
    if !cfg.damp_ratio.is_finite() || cfg.damp_ratio < 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ldlq.fit_pairs.v1",
            format!("invalid damp_ratio {}", cfg.damp_ratio),
        ));
    }
    match cfg.provenance {
        DownActivationProvenance::StandardLinear => {}
        DownActivationProvenance::PostClampPreWeightedDown { clamp_limit } => {
            if !clamp_limit.is_finite() || clamp_limit <= 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "ldlq.fit_pairs.v1",
                    format!("invalid down activation clamp_limit {clamp_limit}"),
                ));
            }
        }
        DownActivationProvenance::UnclampedOrUnweightedDown => {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "ldlq.fit_pairs.v1",
                "w2/down LDLQ fit requires PostClampPreWeightedDown activations",
            ));
        }
    }
    if cfg.feedback_mode == LdlqFeedbackMode::BlockDiagonal && cfg.block_diag_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ldlq.fit_pairs.v1",
            "BlockDiagonal mode requires block_diag_size >= 1",
        ));
    }
    match &cfg.target {
        LdlqQuantTarget::Ih4Swar { rate_bits_per_4 } => {
            let _ = ih4_bit_allocation(*rate_bits_per_4)?;
            if !cols_k.is_multiple_of(4) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "ldlq.fit_pairs.v1",
                    format!("IH-4 SWAR requires cols_k ({cols_k}) divisible by 4"),
                ));
            }
            if cfg.ih4_group_size == 0 || !cfg.ih4_group_size.is_multiple_of(4) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "ldlq.fit_pairs.v1",
                    format!(
                        "IH-4 group_size ({}) must be positive multiple of 4",
                        cfg.ih4_group_size
                    ),
                ));
            }
            if cfg.feedback_mode == LdlqFeedbackMode::BlockDiagonal
                && !cfg.block_diag_size.is_multiple_of(4)
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "ldlq.fit_pairs.v1",
                    "IH-4 BlockDiagonal block_diag_size must be a positive multiple of 4",
                ));
            }
        }
        LdlqQuantTarget::OutPair {
            bits_per_pair,
            codebook,
        } => {
            if !(1..=9).contains(bits_per_pair) {
                return Err(CoreError::quant(
                    QuantErrorCode::CodebookInvalid,
                    "ldlq.fit_pairs.v1",
                    format!("OutPair bits_per_pair must be in 1..=9, got {bits_per_pair}"),
                ));
            }
            let expected_len = 1_usize << usize::from(*bits_per_pair);
            if codebook.is_empty() || codebook.len() != expected_len {
                return Err(CoreError::quant(
                    QuantErrorCode::CodebookInvalid,
                    "ldlq.fit_pairs.v1",
                    format!(
                        "OutPair codebook len {} != expected 2^{bits_per_pair} = {expected_len}",
                        codebook.len()
                    ),
                ));
            }
            for (idx, &[c0, c1]) in codebook.iter().enumerate() {
                if !c0.is_finite() || !c1.is_finite() {
                    return Err(CoreError::quant(
                        QuantErrorCode::CodebookInvalid,
                        "ldlq.fit_pairs.v1",
                        format!("non-finite OutPair centroid at index {idx}"),
                    ));
                }
            }
        }
        LdlqQuantTarget::ScalarSymInt { bits, group_size } => {
            if !matches!(bits, 2 | 3 | 4 | 6 | 8) || *group_size == 0 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "ldlq.fit_pairs.v1",
                    format!("invalid ScalarSymInt bits={bits}, group_size={group_size}"),
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn explicit_product_loss_f64(
    w_orig: &[f32],
    w_quant: &[f32],
    activations: &[f32],
    rows_n: usize,
    cols_k: usize,
    num_samples: usize,
    damping_lambda: f64,
) -> CoreResult<(f64, f64)> {
    let mut sum_sq_y = 0.0_f64;
    let mut sum_sq_e = 0.0_f64;
    let mut diff = vec![0.0_f64; cols_k];

    for r in 0..rows_n {
        let base = r * cols_k;
        for k in 0..cols_k {
            let e = f64::from(w_orig[base + k]) - f64::from(w_quant[base + k]);
            diff[k] = e;
            sum_sq_e += e * e;
        }
        for s in 0..num_samples {
            let x_row = &activations[s * cols_k..(s + 1) * cols_k];
            let mut dot = 0.0_f64;
            for k in 0..cols_k {
                dot += diff[k] * f64::from(x_row[k]);
            }
            sum_sq_y += dot * dot;
        }
    }
    let act_loss = sum_sq_y / (num_samples as f64);
    let damped_loss = act_loss + damping_lambda * sum_sq_e;
    if !act_loss.is_finite() || !damped_loss.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ldlq.fit_pairs.v1",
            "non-finite explicit matrix product loss",
        ));
    }
    Ok((act_loss, damped_loss))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_ih4_swar_reverse(
    weights: &[f32],
    rows_n: usize,
    cols_k: usize,
    rate_bits_per_4: u8,
    group_size: usize,
    l_mat: &[f64],
    d_vec: &[f64],
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, LdlqEncodedPayload, f64)> {
    let bit_alloc = ih4_bit_allocation(rate_bits_per_4)?;
    let num_groups = cols_k.div_ceil(group_size);
    let num_quads = cols_k / 4;
    let quads_per_group = group_size / 4;

    let mut scales_f16_le = Vec::with_capacity(rows_n * num_groups * 2);
    let mut all_swar_words = Vec::new();
    let mut quantized_w = vec![0.0_f32; rows_n * cols_k];
    let mut total_ldl_loss = 0.0_f64;

    for r in 0..rows_n {
        cancel.check("ldlq.fit_pairs.v1")?;
        let w_row = &weights[r * cols_k..(r + 1) * cols_k];
        let mut row_scales_eff = Vec::with_capacity(num_groups);
        for g in 0..num_groups {
            let start = g * group_size;
            let end = (start + group_size).min(cols_k);
            let (s_bits, s_eff) =
                compute_ih4_group_scale_f16(&w_row[start..end], rate_bits_per_4, bit_alloc)?;
            scales_f16_le.extend_from_slice(&s_bits.to_le_bytes());
            row_scales_eff.push(s_eff);
        }

        let mut row_err = vec![0.0_f64; cols_k];
        let mut row_codes = vec![0_u32; num_quads];
        let q_row = &mut quantized_w[r * cols_k..(r + 1) * cols_k];

        // Reverse scan over 4D micro-blocks q_idx = num_quads - 1 down to 0.
        for q_idx in (0..num_quads).rev() {
            let c0 = q_idx * 4;
            let scale_eff = row_scales_eff[q_idx / quads_per_group];
            let mut ext = [0.0_f64; 4];
            for (t, ext_slot) in ext.iter_mut().enumerate() {
                let col = c0 + t;
                let mut acc = 0.0_f64;
                for i in (c0 + 4)..cols_k {
                    acc += l_mat[i * cols_k + col] * row_err[i];
                }
                *ext_slot = acc;
            }
            let w_quad = [
                f64::from(w_row[c0]),
                f64::from(w_row[c0 + 1]),
                f64::from(w_row[c0 + 2]),
                f64::from(w_row[c0 + 3]),
            ];
            let (best_code, best_q, best_loss) = select_best_ih4_quad(
                w_quad,
                ext,
                c0,
                cols_k,
                l_mat,
                d_vec,
                rate_bits_per_4,
                bit_alloc,
                scale_eff,
            );
            row_codes[q_idx] = best_code;
            for t in 0..4 {
                q_row[c0 + t] = best_q[t];
                row_err[c0 + t] = w_quad[t] - f64::from(best_q[t]);
            }
            total_ldl_loss += best_loss;
        }
        let words = pack_ih4_swar_words(&row_codes, rate_bits_per_4)?;
        all_swar_words.extend_from_slice(&words);
    }

    Ok((
        quantized_w,
        LdlqEncodedPayload::Ih4Swar {
            rate_bits_per_4,
            group_size,
            scales_f16_le,
            swar_words: all_swar_words,
        },
        total_ldl_loss,
    ))
}

fn compute_ih4_group_scale_f16(
    group: &[f32],
    rate_bits_per_4: u8,
    bit_alloc: [u8; 4],
) -> CoreResult<(u16, f32)> {
    let [b0, b1, b2, b3] = bit_alloc;
    let b_max = b0;
    let max_grid = ((1_u32 << b_max) - 1) as f32;
    let active_coords = if rate_bits_per_4 == 2 { 2 } else { 4 };
    let mut transformed = Vec::with_capacity(group.len() / 4);
    let mut max_c_active = 0.0_f32;
    let mut sum_abs_active = 0.0_f64;

    for quad in group.as_chunks::<4>().0 {
        let c = ih4_ortho_transform_4([quad[0], quad[1], quad[2], quad[3]]);
        for &cv in c.iter().take(active_coords) {
            let a = cv.abs();
            max_c_active = max_c_active.max(a);
            sum_abs_active += f64::from(a);
        }
        transformed.push(c);
    }
    if max_c_active == 0.0 {
        return Ok((0x0000, 0.0));
    }
    let s_raw = if rate_bits_per_4 <= 4 {
        (sum_abs_active / ((transformed.len() * active_coords) as f64)) as f32
    } else {
        let mut s = max_c_active / max_grid;
        for _ in 0..3 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for c in &transformed {
                let qs = [
                    ih4_encode_coord_alu(c[0], s, b0, b_max),
                    ih4_encode_coord_alu(c[1], s, b1, b_max),
                    ih4_encode_coord_alu(c[2], s, b2, b_max),
                    ih4_encode_coord_alu(c[3], s, b3, b_max),
                ];
                let gs = [
                    ih4_decode_coord_alu(qs[0], b0, b_max),
                    ih4_decode_coord_alu(qs[1], b1, b_max),
                    ih4_decode_coord_alu(qs[2], b2, b_max),
                    ih4_decode_coord_alu(qs[3], b3, b_max),
                ];
                for t in 0..4 {
                    num += f64::from(c[t]) * f64::from(gs[t]);
                    den += f64::from(gs[t]) * f64::from(gs[t]);
                }
            }
            if den > 0.0 && num > 0.0 {
                s = (num / den) as f32;
            }
        }
        s
    };
    store_then_read_positive_f16_scale(s_raw, false, "ldlq.fit_pairs.v1")
}

#[allow(clippy::too_many_arguments)]
fn eval_ih4_quad_loss(
    w_quad: [f64; 4],
    q_quad: [f32; 4],
    ext: [f64; 4],
    c0: usize,
    cols_k: usize,
    l_mat: &[f64],
    d_vec: &[f64],
) -> f64 {
    let e = [
        w_quad[0] - f64::from(q_quad[0]),
        w_quad[1] - f64::from(q_quad[1]),
        w_quad[2] - f64::from(q_quad[2]),
        w_quad[3] - f64::from(q_quad[3]),
    ];
    let mut loss = 0.0_f64;
    for t in 0..4 {
        let mut r_t = e[t] + ext[t];
        for s in (t + 1)..4 {
            r_t += l_mat[(c0 + s) * cols_k + (c0 + t)] * e[s];
        }
        loss += d_vec[c0 + t] * r_t * r_t;
    }
    loss
}

#[allow(clippy::too_many_arguments)]
fn select_best_ih4_quad(
    w_quad: [f64; 4],
    ext: [f64; 4],
    c0: usize,
    cols_k: usize,
    l_mat: &[f64],
    d_vec: &[f64],
    rate_bits_per_4: u8,
    bit_alloc: [u8; 4],
    scale_eff: f32,
) -> (u32, [f32; 4], f64) {
    if scale_eff == 0.0 {
        let q = [0.0_f32; 4];
        let loss = eval_ih4_quad_loss(w_quad, q, ext, c0, cols_k, l_mat, d_vec);
        return (0, q, loss);
    }
    if rate_bits_per_4 <= 8 {
        let num_codes = 1_u32 << u32::from(rate_bits_per_4);
        let mut best_code = 0_u32;
        let mut best_q = [0.0_f32; 4];
        let mut best_loss = f64::INFINITY;
        for code in 0..num_codes {
            let q = ih4_decode_quad_alu(code, rate_bits_per_4, bit_alloc, scale_eff);
            let loss = eval_ih4_quad_loss(w_quad, q, ext, c0, cols_k, l_mat, d_vec);
            if loss < best_loss {
                best_loss = loss;
                best_code = code;
                best_q = q;
            }
        }
        return (best_code, best_q, best_loss);
    }

    // Solve exact unconstrained 4D target u_target where L_J^T (w - u) + ext == 0.
    let mut e_opt = [0.0_f64; 4];
    for t in (0..4).rev() {
        let mut acc = ext[t];
        for s in (t + 1)..4 {
            acc += l_mat[(c0 + s) * cols_k + (c0 + t)] * e_opt[s];
        }
        e_opt[t] = -acc;
    }
    let u_target = [
        (w_quad[0] - e_opt[0]) as f32,
        (w_quad[1] - e_opt[1]) as f32,
        (w_quad[2] - e_opt[2]) as f32,
        (w_quad[3] - e_opt[3]) as f32,
    ];
    let [b0, b1, b2, b3] = bit_alloc;
    let b_max = b0;
    let c_t = ih4_ortho_transform_4(u_target);
    let mut best_coords = [
        ih4_encode_coord_alu(c_t[0], scale_eff, b0, b_max),
        ih4_encode_coord_alu(c_t[1], scale_eff, b1, b_max),
        ih4_encode_coord_alu(c_t[2], scale_eff, b2, b_max),
        ih4_encode_coord_alu(c_t[3], scale_eff, b3, b_max),
    ];
    let pack = |qs: [u32; 4]| -> u32 {
        qs[0] | (qs[1] << b0) | (qs[2] << (b0 + b1)) | (qs[3] << (b0 + b1 + b2))
    };
    let mut best_code = pack(best_coords);
    let mut best_q = ih4_decode_quad_alu(best_code, rate_bits_per_4, bit_alloc, scale_eff);
    let mut best_loss = eval_ih4_quad_loss(w_quad, best_q, ext, c0, cols_k, l_mat, d_vec);

    let limits = [
        (1_u32 << b0) - 1,
        (1_u32 << b1) - 1,
        (1_u32 << b2) - 1,
        (1_u32 << b3) - 1,
    ];
    for _ in 0..3 {
        let base = best_coords;
        let mut improved = false;
        for d0 in -1_i32..=1 {
            let n0 = (base[0] as i32 + d0).clamp(0, limits[0] as i32) as u32;
            for d1 in -1_i32..=1 {
                let n1 = (base[1] as i32 + d1).clamp(0, limits[1] as i32) as u32;
                for d2 in -1_i32..=1 {
                    let n2 = (base[2] as i32 + d2).clamp(0, limits[2] as i32) as u32;
                    for d3 in -1_i32..=1 {
                        let n3 = (base[3] as i32 + d3).clamp(0, limits[3] as i32) as u32;
                        let cand_coords = [n0, n1, n2, n3];
                        let code = pack(cand_coords);
                        let q = ih4_decode_quad_alu(code, rate_bits_per_4, bit_alloc, scale_eff);
                        let loss = eval_ih4_quad_loss(w_quad, q, ext, c0, cols_k, l_mat, d_vec);
                        if loss < best_loss || (loss == best_loss && code < best_code) {
                            best_loss = loss;
                            best_code = code;
                            best_coords = cand_coords;
                            best_q = q;
                            improved = true;
                        }
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }
    (best_code, best_q, best_loss)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_out_pair_reverse(
    weights: &[f32],
    rows_n: usize,
    cols_k: usize,
    bits_per_pair: u8,
    codebook: &[[f32; 2]],
    l_mat: &[f64],
    d_vec: &[f64],
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, LdlqEncodedPayload, f64)> {
    // Store-then-read FP16 codebook centroids matching `tv.ds_pair_v1`.
    let mut codebook_f16 = Vec::with_capacity(codebook.len());
    let mut codebook_eff = Vec::with_capacity(codebook.len());
    for (idx, &[c0, c1]) in codebook.iter().enumerate() {
        let b0 = canonical_f16_bits(f32_to_f16_rne(c0));
        let b1 = canonical_f16_bits(f32_to_f16_rne(c1));
        let e0 = f16_to_f32(b0);
        let e1 = f16_to_f32(b1);
        if !e0.is_finite() || !e1.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::CodebookInvalid,
                "ldlq.fit_pairs.v1",
                format!("OutPair centroid[{idx}] overflowed FP16"),
            ));
        }
        codebook_f16.push([b0, b1]);
        codebook_eff.push([e0, e1]);
    }

    // Per-row RMS scale narrowed to FP16 store-then-read.
    let mut row_scales_f16 = Vec::with_capacity(rows_n);
    let mut row_scales_eff = Vec::with_capacity(rows_n);
    for r in 0..rows_n {
        let row = &weights[r * cols_k..(r + 1) * cols_k];
        let mut sum_sq = 0.0_f64;
        for &v in row {
            let fv = f64::from(v);
            sum_sq += fv * fv;
        }
        if sum_sq == 0.0 {
            row_scales_f16.push(0x0000_u16);
            row_scales_eff.push(0.0_f32);
        } else {
            let rms = (sum_sq / (cols_k as f64)).sqrt() as f32;
            let (s_bits, s_eff) =
                store_then_read_positive_f16_scale(rms, false, "ldlq.fit_pairs.v1")?;
            row_scales_f16.push(s_bits);
            row_scales_eff.push(s_eff);
        }
    }

    let pair_rows = rows_n.div_ceil(2);
    let mut indices_u16 = vec![0_u16; pair_rows * cols_k];
    let mut quantized_w = vec![0.0_f32; rows_n * cols_k];
    let mut total_ldl_loss = 0.0_f64;

    for p in 0..pair_rows {
        cancel.check("ldlq.fit_pairs.v1")?;
        let r0 = p * 2;
        let r1 = r0 + 1;
        let has_r1 = r1 < rows_n;
        let s0 = row_scales_eff[r0];
        let s1 = if has_r1 { row_scales_eff[r1] } else { 0.0_f32 };

        let mut err0 = vec![0.0_f64; cols_k];
        let mut err1 = vec![0.0_f64; cols_k];

        for j in (0..cols_k).rev() {
            let mut fb0 = 0.0_f64;
            let mut fb1 = 0.0_f64;
            for i in (j + 1)..cols_k {
                let lij = l_mat[i * cols_k + j];
                fb0 += err0[i] * lij;
                if has_r1 {
                    fb1 += err1[i] * lij;
                }
            }
            let t0 = f64::from(weights[r0 * cols_k + j]) + fb0;
            let t1 = if has_r1 {
                f64::from(weights[r1 * cols_k + j]) + fb1
            } else {
                0.0_f64
            };

            let mut best_idx = 0_usize;
            let mut best_dist = f64::INFINITY;
            let mut best_q0 = 0.0_f32;
            let mut best_q1 = 0.0_f32;

            // Strict `<` guarantees deterministic min-index tie-breaking.
            for (c_idx, &[c0, c1]) in codebook_eff.iter().enumerate() {
                let q0 = s0 * c0;
                let d0 = t0 - f64::from(q0);
                let (dist, q1) = if has_r1 {
                    let q1_val = s1 * c1;
                    let d1 = t1 - f64::from(q1_val);
                    (d0 * d0 + d1 * d1, q1_val)
                } else {
                    (d0 * d0, 0.0_f32)
                };
                if dist < best_dist {
                    best_dist = dist;
                    best_idx = c_idx;
                    best_q0 = q0;
                    best_q1 = q1;
                }
            }

            indices_u16[p * cols_k + j] = best_idx as u16;
            quantized_w[r0 * cols_k + j] = best_q0;
            err0[j] = f64::from(weights[r0 * cols_k + j]) - f64::from(best_q0);
            if has_r1 {
                quantized_w[r1 * cols_k + j] = best_q1;
                err1[j] = f64::from(weights[r1 * cols_k + j]) - f64::from(best_q1);
            }
            total_ldl_loss += d_vec[j] * best_dist;
        }
    }

    let codes_u32: Vec<u32> = indices_u16.iter().map(|&v| u32::from(v)).collect();
    let packed_indices = bits_pack_lsb0(&codes_u32, bits_per_pair, "ldlq.fit_pairs.v1")?;

    Ok((
        quantized_w,
        LdlqEncodedPayload::OutPair {
            bits_per_pair,
            row_scales_f16,
            codebook_f16,
            indices_u16,
            packed_indices,
        },
        total_ldl_loss,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_sym_int_reverse(
    weights: &[f32],
    rows_n: usize,
    cols_k: usize,
    bits: u8,
    group_size: usize,
    l_mat: &[f64],
    d_vec: &[f64],
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, LdlqEncodedPayload, f64)> {
    let max_q = (1_i32 << (bits - 1)) - 1;
    let m_f32 = max_q as f32;
    let m_f64 = f64::from(max_q);
    let groups_per_row = checked_groups_per_row(cols_k as u64, group_size as u64)? as usize;

    let mut scales_f16_le = Vec::with_capacity(rows_n * groups_per_row * 2);
    let mut scales_eff = Vec::with_capacity(rows_n * groups_per_row);
    for r in 0..rows_n {
        let row = &weights[r * cols_k..(r + 1) * cols_k];
        for g in 0..groups_per_row {
            let start = g * group_size;
            let end = (start + group_size).min(cols_k);
            let mut max_abs = 0.0_f32;
            for &v in &row[start..end] {
                max_abs = max_abs.max(v.abs());
            }
            let (s_bits, s_eff) = if max_abs == 0.0 {
                (0x0000_u16, 0.0_f32)
            } else {
                store_then_read_positive_f16_scale(max_abs / m_f32, false, "ldlq.fit_pairs.v1")?
            };
            scales_f16_le.extend_from_slice(&s_bits.to_le_bytes());
            scales_eff.push(s_eff);
        }
    }

    let mut quantized_w = vec![0.0_f32; rows_n * cols_k];
    let mut q_ints = vec![0_i32; rows_n * cols_k];
    let mut total_ldl_loss = 0.0_f64;

    for r in 0..rows_n {
        cancel.check("ldlq.fit_pairs.v1")?;
        let mut err = vec![0.0_f64; cols_k];
        for j in (0..cols_k).rev() {
            let mut fb = 0.0_f64;
            for i in (j + 1)..cols_k {
                fb += err[i] * l_mat[i * cols_k + j];
            }
            let t_j = f64::from(weights[r * cols_k + j]) + fb;
            let g = j / group_size;
            let s_eff = scales_eff[r * groups_per_row + g];
            let (q_i, q_val) = if s_eff == 0.0 {
                (0_i32, 0.0_f32)
            } else {
                let qi = (t_j / f64::from(s_eff))
                    .round_ties_even()
                    .clamp(-m_f64, m_f64) as i32;
                (qi, (qi as f32) * s_eff)
            };
            q_ints[r * cols_k + j] = q_i;
            quantized_w[r * cols_k + j] = q_val;
            err[j] = f64::from(weights[r * cols_k + j]) - f64::from(q_val);
            let res = t_j - f64::from(q_val);
            total_ldl_loss += d_vec[j] * res * res;
        }
    }

    let mask = (1_u32 << bits) - 1;
    let mut packed_codes = Vec::new();
    let mut group_codes = vec![0_u32; group_size];
    for r in 0..rows_n {
        for g in 0..groups_per_row {
            group_codes.fill(0);
            let start = g * group_size;
            let end = (start + group_size).min(cols_k);
            for (pos, col) in (start..end).enumerate() {
                group_codes[pos] = (q_ints[r * cols_k + col] as u32) & mask;
            }
            let packed = bits_pack_lsb0(&group_codes, bits, "ldlq.fit_pairs.v1")?;
            packed_codes.extend_from_slice(&packed);
        }
    }

    Ok((
        quantized_w,
        LdlqEncodedPayload::ScalarSymInt {
            bits,
            group_size,
            scales_f16_le,
            packed_codes,
        },
        total_ldl_loss,
    ))
}

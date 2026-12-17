//! `Q45` ultra-low-bit stress experiment: 1-bit sign + sparse residual + Hadamard rotation + VQ
//! + on-demand `table_gather`, with strict full-overhead `bpw_package` auditing.

use serde::{Deserialize, Serialize};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, DType, Digest, OpId, QuantDomain,
    QuantErrorCode, checked_align_up,
};
use tensvode_quant_ir::{
    ActivationQuantProtocol, QuantPortSpec, validate_no_host_path, validate_non_empty_id,
};
use tensvode_quant_ops::{
    CallShape, HostQuantCall, OpAttrs, OpCatalog, QuantWeightMatrix, linear_gemv, table_gather,
};
use tensvode_quant_planner::{CapacityInput, CapacityReport};

/// Canonical `TVQ1:` domain tag for [`UltraLowBitStressReport`] digests (`Q45`).
pub const ULTRA_LOW_BIT_STRESS_DOMAIN: &str = "ultra_low_bit_stress_q45_v1";

/// Single layer input for the `Q45` ultra-low-bit stress experiment.
#[derive(Clone, Debug, PartialEq)]
pub struct StressLayerInput {
    pub layer_name: String,
    pub rows: usize,
    pub cols: usize,
    pub weights: Vec<f32>,
    pub activation_x: Vec<f32>,
    /// Row IDs queried via on-demand `table_gather` (may contain duplicates to verify dedup).
    pub gather_row_ids: Vec<u32>,
}

/// Configuration for the `Q45` 1-bit + sparse residual + Hadamard + VQ + gather stress pipeline.
#[derive(Clone, Debug, PartialEq)]
pub struct UltraLowBitStressConfig {
    pub group_size: usize,
    pub hadamard_block_size: usize,
    pub sign_seed: u64,
    pub sparse_group_fraction: f64,
    pub sparse_residual_bits: u8,
    pub vq_bits_per_pair: u8,
    pub vq_max_iters: usize,
    pub alignment_bytes: u64,
    pub package_metadata_bytes: u64,
    pub cold_read_ns_per_byte: f64,
    pub warm_compute_ns_per_elem: f64,
    /// Optional claimed bpw checked against true `bpw_package` (omitting aux overhead -> exit 52!).
    pub claimed_bpw: Option<f64>,
}

/// Exact byte-level overhead breakdown audited for `Q45` (zero hidden metadata).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UltraLowBitOverheadBytes {
    pub total_scalars: u64,
    pub total_groups: u64,
    pub base_sign_bits_bytes: u64,
    pub base_scales_bytes: u64,
    pub sparse_residual_bytes: u64,
    pub residual_bitmap_bytes: u64,
    pub rank_512_index_bytes: u64,
    pub vq_codebook_bytes: u64,
    pub alignment_overhead_bytes: u64,
    pub package_metadata_bytes: u64,
    pub total_auxiliary_overhead_bytes: u64,
}

/// Per-layer distortion and on-demand table gather telemetry emitted by `Q45`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerStressDistortion {
    pub layer_name: String,
    pub rows: usize,
    pub cols: usize,
    pub hadamard_roundtrip_max_abs: f64,
    pub bin1_mse: f64,
    pub bin1_plus_sparse_mse: f64,
    pub vq_out_pair_mse: f64,
    pub bin1_gemv_max_abs: f64,
    pub sparse_selected_groups: usize,
    pub gather_requested_rows: usize,
    pub gather_unique_fetches: usize,
}

/// Complete honest disclosure report produced by [`run_ultra_low_bit_stress_q45`] (`Q45`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UltraLowBitStressReport {
    pub layers: Vec<LayerStressDistortion>,
    pub overhead: UltraLowBitOverheadBytes,
    pub capacity: CapacityReport,
    pub cold_tpot_us: f64,
    pub warm_tpot_us: f64,
    pub report_digest: Digest,
}

/// Runs the real `Q45` ultra-low-bit stress pipeline:
/// Hadamard rotation -> 1-bit sign base -> sparse residual + bitmap + per-512-group `popcnt` rank
/// index -> `OutPair` VQ -> on-demand deduplicated `table_gather` -> full `bpw_package` audit.
///
/// Rejects claiming `claimed_bpw` (e.g. `1.0 bpw`) below the true full-overhead `bpw_package`
/// with [`QuantErrorCode::BlockGeometry`] (exit 52).
pub fn run_ultra_low_bit_stress_q45(
    layers: &[StressLayerInput],
    cfg: &UltraLowBitStressConfig,
    cancel: &CancelToken,
) -> CoreResult<UltraLowBitStressReport> {
    cancel.check("run_ultra_low_bit_stress_q45")?;
    validate_stress_config(layers, cfg)?;

    let catalog = OpCatalog::builtin();
    let mut layer_reports = Vec::with_capacity(layers.len());
    let mut total_scalars = 0_u64;
    let mut total_groups = 0_u64;
    let mut base_sign_bits_bytes = 0_u64;
    let mut base_scales_bytes = 0_u64;
    let mut sparse_residual_bytes = 0_u64;
    let mut vq_codebook_bytes = 0_u64;
    let mut total_gather_unique_bytes = 0_u64;
    let mut total_compute_elems = 0_u64;

    for (layer_idx, layer) in layers.iter().enumerate() {
        cancel.check("run_ultra_low_bit_stress_q45")?;
        validate_stress_layer(layer, cfg)?;

        let seed = cfg.sign_seed.wrapping_add(layer_idx as u64);
        let (w_rot, padded_cols, roundtrip_err) = rotate_matrix_via_ops(
            &catalog,
            &layer.weights,
            layer.rows,
            layer.cols,
            cfg.hadamard_block_size,
            seed,
            cancel,
        )?;
        let (x_rot, _, _) = rotate_matrix_via_ops(
            &catalog,
            &layer.activation_x,
            1,
            layer.cols,
            cfg.hadamard_block_size,
            seed,
            cancel,
        )?;

        let bin1_mat =
            QuantWeightMatrix::encode_bin1(&w_rot, layer.rows, padded_cols, cfg.group_size)?;
        let (layer_scales_b, layer_bits_b) = match &bin1_mat {
            QuantWeightMatrix::Bin1 {
                scales_f16_le,
                packed_bits,
                ..
            } => (scales_f16_le.len() as u64, packed_bits.len() as u64),
            _ => (0, 0),
        };
        base_scales_bytes += layer_scales_b;
        base_sign_bits_bytes += layer_bits_b;

        let mut bin1_dense = vec![0.0_f32; layer.rows * padded_cols];
        for r in 0..layer.rows {
            bin1_mat.decode_row_into(r, &mut bin1_dense[r * padded_cols..(r + 1) * padded_cols])?;
        }
        let bin1_mse = compute_mse_f64(&w_rot, &bin1_dense);

        let ref_y = dense_matvec_f64(&w_rot, &x_rot, layer.rows, padded_cols);
        let bin1_y = linear_gemv(&x_rot, &bin1_mat, cancel)?;
        let bin1_gemv_max_abs = ref_y
            .iter()
            .zip(bin1_y.iter())
            .map(|(&r, &q)| (r - f64::from(q)).abs())
            .fold(0.0_f64, f64::max);

        let (sparse_selected, sparse_bytes, merged_mse) = fit_sparse_outlier_residual(
            &w_rot,
            &bin1_dense,
            layer.rows,
            padded_cols,
            cfg.group_size,
            cfg.sparse_group_fraction,
            cfg.sparse_residual_bits,
        )?;
        sparse_residual_bytes += sparse_bytes;

        let vq_mat = QuantWeightMatrix::encode_out_pair(
            &w_rot,
            layer.rows,
            padded_cols,
            cfg.vq_bits_per_pair,
            cfg.sign_seed.wrapping_add(100 + layer_idx as u64),
            cfg.vq_max_iters,
            cancel,
        )?;
        let mut vq_dense = vec![0.0_f32; layer.rows * padded_cols];
        for r in 0..layer.rows {
            vq_mat.decode_row_into(r, &mut vq_dense[r * padded_cols..(r + 1) * padded_cols])?;
        }
        let vq_out_pair_mse = compute_mse_f64(&w_rot, &vq_dense);
        vq_codebook_bytes += (1_u64 << u32::from(cfg.vq_bits_per_pair)) * 4;

        let (gathered, unique_fetches) = table_gather(&layer.gather_row_ids, &bin1_mat, cancel)?;
        if gathered.len() != layer.gather_row_ids.len() * padded_cols {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "run_ultra_low_bit_stress_q45",
                "table_gather returned unexpected element count",
            ));
        }
        let row_bytes = (layer_bits_b + layer_scales_b).div_ceil(layer.rows as u64);
        total_gather_unique_bytes += (unique_fetches as u64) * row_bytes;

        let groups_per_row = padded_cols.div_ceil(cfg.group_size) as u64;
        total_groups += (layer.rows as u64) * groups_per_row;
        // A2-M3: Use logical unpadded `layer.cols` as the bpw denominator (never diluting bpw with
        // Hadamard zero-padding!), while counting padded elements in compute volume.
        let logical_scalars = (layer.rows as u64) * (layer.cols as u64);
        let compute_scalars = (layer.rows as u64) * (padded_cols as u64);
        total_scalars += logical_scalars;
        total_compute_elems += compute_scalars;

        layer_reports.push(LayerStressDistortion {
            layer_name: layer.layer_name.clone(),
            rows: layer.rows,
            cols: padded_cols,
            hadamard_roundtrip_max_abs: roundtrip_err,
            bin1_mse,
            bin1_plus_sparse_mse: merged_mse,
            vq_out_pair_mse,
            bin1_gemv_max_abs,
            sparse_selected_groups: sparse_selected,
            gather_requested_rows: layer.gather_row_ids.len(),
            gather_unique_fetches: unique_fetches,
        });
    }

    let residual_bitmap_bytes = total_groups.div_ceil(8);
    let rank_512_index_bytes = total_groups.div_ceil(512) * 4;
    let raw_weight_bytes = base_sign_bits_bytes
        + base_scales_bytes
        + sparse_residual_bytes
        + residual_bitmap_bytes
        + rank_512_index_bytes
        + vq_codebook_bytes;
    let aligned_weight_bytes = checked_align_up(raw_weight_bytes, cfg.alignment_bytes)?;
    let alignment_overhead_bytes = aligned_weight_bytes - raw_weight_bytes;
    let total_auxiliary_overhead_bytes = base_scales_bytes
        + sparse_residual_bytes
        + residual_bitmap_bytes
        + rank_512_index_bytes
        + vq_codebook_bytes
        + alignment_overhead_bytes
        + cfg.package_metadata_bytes;

    let capacity = CapacityReport::compute(CapacityInput {
        routed_scalars: total_scalars,
        index_bits: u128::from(total_scalars),
        routed_weight_bytes: aligned_weight_bytes,
        resident_fixed_bytes: 0,
        resident_aux_bytes: 0,
        non_resident_package_bytes: cfg.package_metadata_bytes,
    })?;

    let overhead = UltraLowBitOverheadBytes {
        total_scalars,
        total_groups,
        base_sign_bits_bytes,
        base_scales_bytes,
        sparse_residual_bytes,
        residual_bitmap_bytes,
        rank_512_index_bytes,
        vq_codebook_bytes,
        alignment_overhead_bytes,
        package_metadata_bytes: cfg.package_metadata_bytes,
        total_auxiliary_overhead_bytes,
    };

    let warm_tpot_us = ((total_compute_elems as f64) * cfg.warm_compute_ns_per_elem) / 1_000.0;
    let cold_io_us = (((aligned_weight_bytes + total_gather_unique_bytes) as f64)
        * cfg.cold_read_ns_per_byte)
        / 1_000.0;
    let cold_tpot_us = warm_tpot_us + cold_io_us;

    let mut enc = CanonicalEncoder::new();
    enc.write_u64(total_scalars);
    enc.write_u64(aligned_weight_bytes);
    enc.write_u64(total_auxiliary_overhead_bytes);
    enc.write_finite_f64(capacity.bpw_index)?;
    enc.write_finite_f64(capacity.bpw_weights)?;
    enc.write_finite_f64(capacity.bpw_package)?;
    enc.write_finite_f64(cold_tpot_us)?;
    enc.write_finite_f64(warm_tpot_us)?;
    let report_digest = enc.finish_domain(ULTRA_LOW_BIT_STRESS_DOMAIN);

    let report = UltraLowBitStressReport {
        layers: layer_reports,
        overhead,
        capacity,
        cold_tpot_us,
        warm_tpot_us,
        report_digest,
    };

    if let Some(claimed) = cfg.claimed_bpw {
        audit_bpw_claim_against_overhead(&report, claimed, true)?;
    }

    Ok(report)
}

/// Audits a claimed effective bit-width (`claimed_bpw`) against a real [`UltraLowBitStressReport`].
///
/// Rejects claiming `1.0 bpw` (or any value `< capacity.bpw_package`) OR setting
/// `includes_aux_overhead == false` with [`QuantErrorCode::BlockGeometry`] (exit 52).
pub fn audit_bpw_claim_against_overhead(
    report: &UltraLowBitStressReport,
    claimed_bpw: f64,
    includes_aux_overhead: bool,
) -> CoreResult<()> {
    if !claimed_bpw.is_finite() || claimed_bpw <= 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "audit_bpw_claim_against_overhead",
            "claimed_bpw must be positive finite",
        ));
    }
    if !includes_aux_overhead {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "audit_bpw_claim_against_overhead",
            format!(
                "omitted auxiliary overhead ({} B: scales + bitmap + rank_512 + codebook + alignment + metadata) cannot support claimed {:.4} bpw (true bpw_package={:.4})",
                report.overhead.total_auxiliary_overhead_bytes,
                claimed_bpw,
                report.capacity.bpw_package
            ),
        ));
    }
    if claimed_bpw + 1e-9 < report.capacity.bpw_package {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "audit_bpw_claim_against_overhead",
            format!(
                "understated bpw claim {:.4} < true full-overhead bpw_package {:.4} (aux_overhead={} B across bitmap={} B, rank_512={} B, codebook={} B, scales={} B, align={} B)",
                claimed_bpw,
                report.capacity.bpw_package,
                report.overhead.total_auxiliary_overhead_bytes,
                report.overhead.residual_bitmap_bytes,
                report.overhead.rank_512_index_bytes,
                report.overhead.vq_codebook_bytes,
                report.overhead.base_scales_bytes,
                report.overhead.alignment_overhead_bytes,
            ),
        ));
    }
    Ok(())
}

fn validate_stress_config(
    layers: &[StressLayerInput],
    cfg: &UltraLowBitStressConfig,
) -> CoreResult<()> {
    if layers.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "run_ultra_low_bit_stress_q45",
            "layers must be non-empty",
        ));
    }
    if cfg.group_size == 0
        || !cfg.hadamard_block_size.is_power_of_two()
        || !cfg.alignment_bytes.is_power_of_two()
        || !matches!(cfg.sparse_residual_bits, 2 | 3 | 4 | 6 | 8)
        || !(1..=9).contains(&cfg.vq_bits_per_pair)
        || !cfg.sparse_group_fraction.is_finite()
        || !(0.0..=1.0).contains(&cfg.sparse_group_fraction)
        || !cfg.cold_read_ns_per_byte.is_finite()
        || cfg.cold_read_ns_per_byte < 0.0
        || !cfg.warm_compute_ns_per_elem.is_finite()
        || cfg.warm_compute_ns_per_elem < 0.0
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "run_ultra_low_bit_stress_q45",
            "invalid Q45 stress pipeline configuration parameters",
        ));
    }
    Ok(())
}

fn validate_stress_layer(
    layer: &StressLayerInput,
    cfg: &UltraLowBitStressConfig,
) -> CoreResult<()> {
    validate_non_empty_id("StressLayerInput.layer_name", &layer.layer_name)?;
    validate_no_host_path("StressLayerInput.layer_name", &layer.layer_name)?;
    if layer.rows == 0
        || layer.cols == 0
        || layer.weights.len() != layer.rows.saturating_mul(layer.cols)
        || layer.activation_x.len() != layer.cols
        || layer.gather_row_ids.is_empty()
        || cfg.hadamard_block_size == 0
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "run_ultra_low_bit_stress_q45",
            format!(
                "layer `{}` has invalid dimensions or empty gather_row_ids",
                layer.layer_name
            ),
        ));
    }
    Ok(())
}

fn rotate_matrix_via_ops(
    catalog: &OpCatalog,
    data: &[f32],
    rows: usize,
    cols: usize,
    block_size: usize,
    sign_seed: u64,
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, usize, f64)> {
    let padded_cols = checked_align_up(cols as u64, block_size as u64)? as usize;
    let in_port = QuantPortSpec {
        dtype: DType::FP32,
        shape: vec![rows as u64, cols as u64],
        domain: QuantDomain::Weight,
        device: "cpu:0".to_string(),
        layout_id: "row_major".to_string(),
        activation_protocol: ActivationQuantProtocol::None,
        unfolded_paired_scale: None,
        hadamard_domain: None,
    };
    let fwd_attrs = OpAttrs::new()
        .with_u64("block_size", block_size as u64)
        .with_u64("sign_seed", sign_seed);
    let mut rotated = vec![0.0_f32; rows * padded_cols];
    let mut scratch = vec![0_u8; padded_cols * 8];
    let mut fwd_call = HostQuantCall {
        shape: CallShape {
            inputs: vec![in_port],
            outputs: Vec::new(),
            attrs: fwd_attrs,
            max_scratch_bytes: None,
        },
        inputs_f32: vec![data],
        inputs_bytes: Vec::new(),
        outputs_f32: vec![&mut rotated],
        outputs_bytes: Vec::new(),
        scratch: &mut scratch,
    };
    let _ = catalog.execute(OpId::RotationForwardV1, &mut fwd_call, cancel)?;

    let inv_port = QuantPortSpec {
        dtype: DType::FP32,
        shape: vec![rows as u64, padded_cols as u64],
        domain: QuantDomain::Weight,
        device: "cpu:0".to_string(),
        layout_id: "row_major".to_string(),
        activation_protocol: ActivationQuantProtocol::None,
        unfolded_paired_scale: None,
        hadamard_domain: None,
    };
    let inv_attrs = OpAttrs::new()
        .with_u64("logical_cols", cols as u64)
        .with_u64("block_size", block_size as u64)
        .with_u64("sign_seed", sign_seed);
    let mut restored = vec![0.0_f32; rows * cols];
    let mut inv_call = HostQuantCall {
        shape: CallShape {
            inputs: vec![inv_port],
            outputs: Vec::new(),
            attrs: inv_attrs,
            max_scratch_bytes: None,
        },
        inputs_f32: vec![&rotated],
        inputs_bytes: Vec::new(),
        outputs_f32: vec![&mut restored],
        outputs_bytes: Vec::new(),
        scratch: &mut scratch,
    };
    let _ = catalog.execute(OpId::RotationInverseV1, &mut inv_call, cancel)?;

    let max_abs = data
        .iter()
        .zip(restored.iter())
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .fold(0.0_f64, f64::max);
    Ok((rotated, padded_cols, max_abs))
}

fn fit_sparse_outlier_residual(
    target: &[f32],
    base_approx: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
    sparse_fraction: f64,
    residual_bits: u8,
) -> CoreResult<(usize, u64, f64)> {
    let groups_per_row = cols.div_ceil(group_size);
    let total_groups = rows * groups_per_row;
    let mut group_energies: Vec<(usize, f64)> = Vec::with_capacity(total_groups);
    let mut residuals = vec![0.0_f32; target.len()];
    for i in 0..target.len() {
        residuals[i] = target[i] - base_approx[i];
    }
    for r in 0..rows {
        for g in 0..groups_per_row {
            let c0 = g * group_size;
            let c1 = (c0 + group_size).min(cols);
            let mut energy = 0.0_f64;
            for c in c0..c1 {
                let d = f64::from(residuals[r * cols + c]);
                energy += d * d;
            }
            group_energies.push((r * groups_per_row + g, energy));
        }
    }
    group_energies.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let select_count = if sparse_fraction == 0.0 {
        0
    } else {
        ((total_groups as f64) * sparse_fraction)
            .ceil()
            .max(1.0)
            .min(total_groups as f64) as usize
    };
    let mut selected_mask = vec![false; total_groups];
    for &(gid, _) in group_energies.iter().take(select_count) {
        selected_mask[gid] = true;
    }

    let mut merged = base_approx.to_vec();
    let mut sparse_payload_bytes = 0_u64;
    for r in 0..rows {
        for g in 0..groups_per_row {
            let gid = r * groups_per_row + g;
            if !selected_mask[gid] {
                continue;
            }
            let c0 = g * group_size;
            let c1 = (c0 + group_size).min(cols);
            let slice = &residuals[r * cols + c0..r * cols + c1];
            let q_res = QuantWeightMatrix::encode_sym_int(
                slice,
                1,
                slice.len(),
                residual_bits,
                slice.len(),
            )?;
            sparse_payload_bytes += q_res.encoded_payload_bytes();
            let mut dec = vec![0.0_f32; slice.len()];
            q_res.decode_row_into(0, &mut dec)?;
            for (idx, &d) in dec.iter().enumerate() {
                merged[r * cols + c0 + idx] += d;
            }
        }
    }

    Ok((
        select_count,
        sparse_payload_bytes,
        compute_mse_f64(target, &merged),
    ))
}

fn compute_mse_f64(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    sum_sq / (a.len() as f64)
}

fn dense_matvec_f64(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut acc = 0.0_f64;
        for c in 0..cols {
            acc += f64::from(w[r * cols + c]) * f64::from(x[c]);
        }
        out.push(acc);
    }
    out
}

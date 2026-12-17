//! Host-side multi-threaded weight packers for `FP8 E4M3FN` and Blackwell `NVFP4` (`E2M1` + `E4M3`
//! micro-block scale), SM90/SM100 dispatch-plan packing bridge, plus CPU reference decoders.

use tensvode_core_dtype::{
    f32_to_fp4_e2m1_rne, f32_to_fp8_e4m3 as core_f32_to_fp8_e4m3,
    f32_to_fp8_e5m2 as core_f32_to_fp8_e5m2, fp4_e2m1_to_f32 as core_fp4_e2m1_to_f32,
    fp8_e4m3_to_f32 as core_fp8_e4m3_to_f32,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_cuda_device::SmVersion;

use crate::cuda_sm90_sm100_tc::{
    CudaQuantMode, TensorCoreDispatchPlan, select_tensor_core_tier, validate_tc_dispatch_for_sm,
};

/// Number of weights per Blackwell NVFP4 micro-block.
pub const CUDA_NVFP4_BLOCK_ELEMS: usize = 16;

/// Converts an `f32` value into saturating OCP FP8 `E4M3FN` via canonical single-step bit-level RNE (D04).
#[must_use]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    core_f32_to_fp8_e4m3(val)
}

/// Converts an `f32` value into OCP FP8 `E5M2` via canonical single-step bit-level RNE (D04).
#[must_use]
pub fn f32_to_fp8_e5m2(val: f32) -> u8 {
    core_f32_to_fp8_e5m2(val)
}

/// Decodes OCP FP8 `E4M3FN` byte to `f32` via canonical `tensvode_core_dtype::fp8_e4m3_to_f32`
/// (preserving `NaN` on `0x7F`/`0xFF` and signed zero on `0x80`, D04).
#[must_use]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    core_fp8_e4m3_to_f32(b)
}

/// Strictly quantizes a finite `f32` value into a 4-bit OCP `E2M1` nibble via IEEE-754 RNE,
/// failing closed with [`QuantErrorCode::ScaleUnderflowOrNan`] on `NaN` or `±Inf` (`A1-M5`).
pub fn try_f32_to_fp4_e2m1(val: f32) -> CoreResult<u8> {
    f32_to_fp4_e2m1_rne(val).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "cuda-kernels::try_f32_to_fp4_e2m1",
            "non-finite value cannot be encoded to FP4 E2M1",
        )
    })
}

/// Quantizes a single `f32` value (pre-scaled into `[-6.0, 6.0]`) to a 4-bit OCP `E2M1` nibble
/// using exact IEEE-754 RNE (ties to even LSB, D04). Non-finite infinities saturate to `±6.0`
/// and `NaN` maps to `0` for non-fallible CUDA packing call sites; use [`try_f32_to_fp4_e2m1`]
/// when strict `NaN`/`Inf` rejection is required.
#[must_use]
pub fn f32_to_fp4_e2m1(val: f32) -> u8 {
    if let Some(nib) = f32_to_fp4_e2m1_rne(val) {
        return nib;
    }
    if val.is_nan() {
        0
    } else if val.is_sign_negative() {
        0x0f
    } else {
        0x07
    }
}

/// Decodes a 4-bit OCP `E2M1` nibble to `f32` via canonical `tensvode_core_dtype::fp4_e2m1_to_f32` (D04).
#[must_use]
pub fn fp4_e2m1_to_f32(nib: u8) -> f32 {
    core_fp4_e2m1_to_f32(nib)
}

/// Multi-threaded transpose + pack of `[in_features, out_features]` FP32 weights into
/// `[out_features, in_features]` FP8 E4M3FN bytes + `[out_features]` FP32 per-row scales.
#[must_use]
pub fn pack_f32_transposed_to_fp8_e4m3(
    weight_in_out: &[f32],
    in_features: usize,
    out_features: usize,
) -> (Vec<u8>, Vec<u8>) {
    let mut fp8_bytes = vec![0_u8; out_features * in_features];
    let mut scale_bytes = vec![0_u8; out_features * 4];

    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(16);
    if workers <= 1 || out_features < 64 {
        pack_fp8_rows(
            weight_in_out,
            in_features,
            out_features,
            0,
            &mut fp8_bytes,
            &mut scale_bytes,
        );
        return (fp8_bytes, scale_bytes);
    }

    let rows_per_chunk = out_features.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut rem_fp8 = fp8_bytes.as_mut_slice();
        let mut rem_sc = scale_bytes.as_mut_slice();
        let mut row_start = 0_usize;
        while row_start < out_features {
            let take = rows_per_chunk.min(out_features - row_start);
            let (fp8_chunk, next_fp8) = rem_fp8.split_at_mut(take * in_features);
            let (sc_chunk, next_sc) = rem_sc.split_at_mut(take * 4);
            rem_fp8 = next_fp8;
            rem_sc = next_sc;
            let rs = row_start;
            scope.spawn(move || {
                pack_fp8_rows(
                    weight_in_out,
                    in_features,
                    out_features,
                    rs,
                    fp8_chunk,
                    sc_chunk,
                );
            });
            row_start += take;
        }
    });

    (fp8_bytes, scale_bytes)
}

fn pack_fp8_rows(
    weight_in_out: &[f32],
    in_features: usize,
    out_features: usize,
    row_start: usize,
    fp8_chunk: &mut [u8],
    scale_chunk: &mut [u8],
) {
    let num_rows = scale_chunk.len() / 4;
    let mut row_buf = vec![0.0_f32; in_features];
    for local_r in 0..num_rows {
        let r = row_start + local_r;
        let mut amax = 0.0_f32;
        for (c, slot) in row_buf.iter_mut().enumerate() {
            let v = weight_in_out[c * out_features + r];
            *slot = v;
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = if amax > 0.0 { amax / 448.0_f32 } else { 0.0 };
        let inv_scale = if scale > 0.0 { 1.0_f32 / scale } else { 0.0 };
        scale_chunk[local_r * 4..(local_r + 1) * 4].copy_from_slice(&scale.to_le_bytes());
        let dst = &mut fp8_chunk[local_r * in_features..(local_r + 1) * in_features];
        for (c, &v) in row_buf.iter().enumerate() {
            dst[c] = f32_to_fp8_e4m3(v * inv_scale);
        }
    }
}

/// Multi-threaded transpose + pack of `[in_features, out_features]` FP32 weights into
/// Blackwell NVFP4 split-array layout:
/// - `scales`: `[out_features * blocks16_per_row]` `u8` (FP8 E4M3 micro-block scales)
/// - `qs`: `[out_features * blocks16_per_row * 8]` `u8` (16 packed E2M1 nibbles per block, 8B-aligned `uint2`)
#[must_use]
pub fn pack_f32_transposed_to_nvfp4_split(
    weight_in_out: &[f32],
    in_features: usize,
    out_features: usize,
) -> (Vec<u8>, Vec<u8>) {
    let blocks_per_row = in_features.div_ceil(CUDA_NVFP4_BLOCK_ELEMS);
    let mut scales = vec![0_u8; out_features * blocks_per_row];
    let mut qs = vec![0_u8; out_features * blocks_per_row * 8];

    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(16);
    if workers <= 1 || out_features < 64 {
        pack_nvfp4_rows(
            weight_in_out,
            in_features,
            out_features,
            blocks_per_row,
            0,
            &mut scales,
            &mut qs,
        );
        return (scales, qs);
    }

    let rows_per_chunk = out_features.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut rem_sc = scales.as_mut_slice();
        let mut rem_qs = qs.as_mut_slice();
        let mut row_start = 0_usize;
        while row_start < out_features {
            let take = rows_per_chunk.min(out_features - row_start);
            let (sc_chunk, next_sc) = rem_sc.split_at_mut(take * blocks_per_row);
            let (qs_chunk, next_qs) = rem_qs.split_at_mut(take * blocks_per_row * 8);
            rem_sc = next_sc;
            rem_qs = next_qs;
            let rs = row_start;
            scope.spawn(move || {
                pack_nvfp4_rows(
                    weight_in_out,
                    in_features,
                    out_features,
                    blocks_per_row,
                    rs,
                    sc_chunk,
                    qs_chunk,
                );
            });
            row_start += take;
        }
    });

    (scales, qs)
}

fn pack_nvfp4_rows(
    weight_in_out: &[f32],
    in_features: usize,
    out_features: usize,
    blocks_per_row: usize,
    row_start: usize,
    sc_chunk: &mut [u8],
    qs_chunk: &mut [u8],
) {
    let num_rows = sc_chunk.len() / blocks_per_row;
    let mut row_buf = vec![0.0_f32; in_features];
    for local_r in 0..num_rows {
        let r = row_start + local_r;
        for (c, slot) in row_buf.iter_mut().enumerate() {
            *slot = weight_in_out[c * out_features + r];
        }
        for b in 0..blocks_per_row {
            let base = b * CUDA_NVFP4_BLOCK_ELEMS;
            let mut amax = 0.0_f32;
            for j in 0..CUDA_NVFP4_BLOCK_ELEMS {
                let idx = base + j;
                if idx < in_features {
                    let a = row_buf[idx].abs();
                    if a > amax {
                        amax = a;
                    }
                }
            }
            let raw_scale = amax / 6.0_f32;
            let sc_fp8 = f32_to_fp8_e4m3(raw_scale);
            let eff_scale = fp8_e4m3_to_f32(sc_fp8);
            let inv_scale = if eff_scale > 0.0 {
                1.0_f32 / eff_scale
            } else {
                0.0
            };
            sc_chunk[local_r * blocks_per_row + b] = sc_fp8;
            let dst_q = &mut qs_chunk
                [(local_r * blocks_per_row + b) * 8..(local_r * blocks_per_row + b + 1) * 8];
            for j in 0..8 {
                let v0 = if base + j * 2 < in_features {
                    row_buf[base + j * 2] * inv_scale
                } else {
                    0.0
                };
                let v1 = if base + j * 2 + 1 < in_features {
                    row_buf[base + j * 2 + 1] * inv_scale
                } else {
                    0.0
                };
                let n0 = f32_to_fp4_e2m1(v0) & 0x0F;
                let n1 = f32_to_fp4_e2m1(v1) & 0x0F;
                dst_q[j] = n0 | (n1 << 4);
            }
        }
    }
}

/// Packed quantized weight buffers paired with their validated SM Tensor Core dispatch plan.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedQuantizedTensorPlan {
    pub dispatch: TensorCoreDispatchPlan,
    pub primary_bytes: Vec<u8>,
    pub scale_bytes: Vec<u8>,
    pub in_features: usize,
    pub out_features: usize,
    pub tensor_scale: f32,
}

/// Selects and validates the SM Tensor Core dispatch plan for `(sm, quant)` and packs an
/// `[in_features, out_features]` FP32 weight matrix into the matching FP8 E4M3FN or NVFP4
/// transposed device upload layout.
pub fn pack_weight_for_sm_dispatch(
    weight_in_out: &[f32],
    in_features: usize,
    out_features: usize,
    sm: SmVersion,
    quant: CudaQuantMode,
) -> CoreResult<PackedQuantizedTensorPlan> {
    if in_features == 0
        || out_features == 0
        || weight_in_out.len() != in_features.saturating_mul(out_features)
    {
        return Err(CoreError::InvalidLayout(
            "pack_weight_for_sm_dispatch matrix shape mismatch",
        ));
    }
    let dispatch = select_tensor_core_tier(u32::from(sm.major), u32::from(sm.minor), quant);
    validate_tc_dispatch_for_sm(sm, &dispatch, None)?;
    let (primary_bytes, scale_bytes) = match quant {
        CudaQuantMode::Fp8E4M3 => {
            pack_f32_transposed_to_fp8_e4m3(weight_in_out, in_features, out_features)
        }
        CudaQuantMode::Nvfp4 => {
            let (scales, qs) =
                pack_f32_transposed_to_nvfp4_split(weight_in_out, in_features, out_features);
            (qs, scales)
        }
        _ => {
            return Err(CoreError::Unsupported(
                "pack_weight_for_sm_dispatch supports Fp8E4M3 and Nvfp4 quant modes",
            ));
        }
    };
    Ok(PackedQuantizedTensorPlan {
        dispatch,
        primary_bytes,
        scale_bytes,
        in_features,
        out_features,
        tensor_scale: 1.0,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn fp8_e4m3_and_nvfp4_roundtrip_accuracy() {
        for v in [
            -448.0_f32, -320.0, -256.0, -12.5, -1.0, -0.0625, 0.0, 0.00390625, 0.5, 3.5, 128.0,
            256.0, 320.0, 384.0, 416.0, 448.0,
        ] {
            let enc = f32_to_fp8_e4m3(v);
            let dec = fp8_e4m3_to_f32(enc);
            let err = (dec - v).abs();
            assert!(
                err <= v.abs() * 0.125 + 0.002,
                "fp8 roundtrip mismatch for {v}: got {dec} (err={err})"
            );
        }

        let in_f = 32;
        let out_f = 8;
        let mut w = vec![0.0_f32; in_f * out_f];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = ((i as f32 * 0.37).sin()) * 0.8;
        }
        let (sc, qs) = pack_f32_transposed_to_nvfp4_split(&w, in_f, out_f);
        assert_eq!(sc.len(), out_f * 2);
        assert_eq!(qs.len(), out_f * 2 * 8);
        let mut max_err = 0.0_f32;
        for r in 0..out_f {
            for b in 0..2 {
                let d = fp8_e4m3_to_f32(sc[r * 2 + b]);
                for j in 0..8 {
                    let byte = qs[(r * 2 + b) * 8 + j];
                    let v0 = fp4_e2m1_to_f32(byte & 0x0F) * d;
                    let v1 = fp4_e2m1_to_f32(byte >> 4) * d;
                    let ref0 = w[(b * 16 + j * 2) * out_f + r];
                    let ref1 = w[(b * 16 + j * 2 + 1) * out_f + r];
                    max_err = max_err.max((v0 - ref0).abs()).max((v1 - ref1).abs());
                }
            }
        }
        assert!(max_err < 0.25, "nvfp4 max_err too high: {max_err}");

        let fp8_plan = pack_weight_for_sm_dispatch(
            &w,
            in_f,
            out_f,
            SmVersion::HOPPER_SM90,
            CudaQuantMode::Fp8E4M3,
        )
        .unwrap();
        assert!(fp8_plan.dispatch.uses_native_tensor_core);
        assert_eq!(fp8_plan.primary_bytes.len(), in_f * out_f);
        assert_eq!(fp8_plan.scale_bytes.len(), out_f * 4);

        let nv4_v100 = pack_weight_for_sm_dispatch(
            &w,
            in_f,
            out_f,
            SmVersion::VOLTA_SM70,
            CudaQuantMode::Nvfp4,
        )
        .unwrap();
        assert!(!nv4_v100.dispatch.uses_native_tensor_core);
        assert_eq!(nv4_v100.primary_bytes.len(), out_f * 2 * 8);
        assert_eq!(nv4_v100.scale_bytes.len(), out_f * 2);
    }

    #[test]
    fn d04_fp8_and_fp4_e2m1_match_core_dtype_rne_and_preserve_nan_and_neg_zero() {
        // FP8 E4M3FN RNE tie-to-even, subnormal carry, NaN, signed zero, saturation.
        assert_eq!(f32_to_fp8_e4m3(1.0625), 0x38);
        assert_eq!(f32_to_fp8_e4m3(0.015_136_719), 0x08);
        assert_eq!(f32_to_fp8_e4m3(-0.0), 0x80);
        assert_eq!(f32_to_fp8_e4m3(f32::NAN), 0x7f);
        assert_eq!(f32_to_fp8_e4m3(f32::INFINITY), 0x7e);
        assert_eq!(f32_to_fp8_e4m3(f32::NEG_INFINITY), 0xfe);
        assert!(fp8_e4m3_to_f32(0x7f).is_nan());
        assert!(fp8_e4m3_to_f32(0xff).is_nan());
        assert!(fp8_e4m3_to_f32(0x80).is_sign_negative() && fp8_e4m3_to_f32(0x80) == 0.0);

        // FP8 E5M2 exact single-step RNE delegation.
        assert_eq!(f32_to_fp8_e5m2(1.0), 0x3c);
        assert_eq!(f32_to_fp8_e5m2(f32::INFINITY), 0x7c);

        // FP4 E2M1 all 7 positive and negative midpoints tie-break to even-LSB codepoints!
        let midpoints = [
            (0.25_f32, 0.0_f32),
            (0.75, 1.0),
            (1.25, 1.0),
            (1.75, 2.0),
            (2.5, 2.0),
            (3.5, 4.0),
            (5.0, 4.0),
        ];
        for (mid, expected) in midpoints {
            assert_eq!(
                fp4_e2m1_to_f32(f32_to_fp4_e2m1(mid)),
                expected,
                "positive E2M1 midpoint {mid}"
            );
            assert_eq!(
                fp4_e2m1_to_f32(f32_to_fp4_e2m1(-mid)),
                -expected,
                "negative E2M1 midpoint -{mid}"
            );
        }
        assert_eq!(f32_to_fp4_e2m1_rne(f32::NAN), None);
    }
}

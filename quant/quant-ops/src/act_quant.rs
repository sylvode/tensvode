//! Dynamic activation quantization and dequantization (`activation.quantize.v1`,
//! `activation.dequantize.v1`, `Q14`, `DS.2`, `DS.3`).

use tensvode_core_dtype::{
    f32_to_fp4_e2m1_rne, f32_to_fp8_e4m3_rne, f32_to_ue8m0_ceil_pow2, fp4_e2m1_to_f32,
    fp8_e4m3_to_f32, ue8m0_to_f32,
};
use tensvode_quant_codec::{ds_act_dequant_ue8m0, ds_act_quant_ue8m0};
use tensvode_quant_core::{CancelToken, CoreError, CoreResult, QuantErrorCode};

/// Dynamic activation quantization mode (`activation.quantize.v1` / `activation.dequantize.v1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActQuantMode {
    /// DeepSeek-V4.1 `FP8 E4M3FN`, `G=32`, bit-level `UE8M0` power-of-two scale.
    Fp8E4M3G32Ue8m0,
    /// DeepSeek-V4.1 indexer `FP4 E2M1`, `G=32`, bit-level `UE8M0` power-of-two scale.
    Fp4E2M1G32Ue8m0,
    /// Compressed KV / Blackwell `FP4 E2M1`, `G=16`, `FP8 E4M3FN` micro-scale + `FP32` global scale.
    Fp4E2M1G16E4M3,
    /// Per-row symmetric `INT8` (`[-127, 127]`, reserving `-128`).
    Int8PerRow,
    /// Per-group symmetric `INT8` (`[-127, 127]`, reserving `-128`) with explicit group size.
    Int8PerGroup(usize),
}

/// Scale storage backing a [`QuantizedActivation`].
#[derive(Clone, Debug, PartialEq)]
pub enum ActScales {
    Ue8m0(Vec<u8>),
    E4m3WithGlobal {
        micro_scales: Vec<u8>,
        global_scale: f32,
    },
    F32(Vec<f32>),
}

/// Dynamically quantized 2D `[rows, cols]` activation buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantizedActivation {
    pub mode: ActQuantMode,
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    pub codes: Vec<u8>,
    pub scales: ActScales,
}

pub(crate) fn check_finite(values: &[f32], ctx: &'static str) -> CoreResult<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            ctx,
            "non-finite float input rejected",
        ));
    }
    Ok(())
}

/// Dynamically quantizes `[rows, cols]` row-major FP32 activations (`activation.quantize.v1`).
pub fn activation_quantize(
    x: &[f32],
    rows: usize,
    cols: usize,
    mode: ActQuantMode,
    cancel: &CancelToken,
) -> CoreResult<QuantizedActivation> {
    cancel.check("activation.quantize.v1")?;
    if rows == 0 || cols == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "activation.quantize.v1",
            format!("activation shape must be positive, got [{rows}, {cols}]"),
        ));
    }
    let total = rows.checked_mul(cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "activation.quantize.v1",
            "activation element count overflow",
        )
    })?;
    if x.len() != total {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "activation.quantize.v1",
            format!("input len {} != rows*cols ({total})", x.len()),
        ));
    }
    check_finite(x, "activation.quantize.v1")?;

    match mode {
        ActQuantMode::Fp8E4M3G32Ue8m0 => quantize_act_fp8_g32(x, rows, cols),
        ActQuantMode::Fp4E2M1G32Ue8m0 => quantize_act_fp4_g32_ue8m0(x, rows, cols),
        ActQuantMode::Fp4E2M1G16E4M3 => quantize_act_fp4_g16_e4m3(x, rows, cols),
        ActQuantMode::Int8PerRow => quantize_act_int8(x, rows, cols, cols, mode),
        ActQuantMode::Int8PerGroup(g) => {
            if g == 0 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "activation.quantize.v1",
                    "Int8PerGroup group size must be >= 1",
                ));
            }
            quantize_act_int8(x, rows, cols, g, mode)
        }
    }
}

fn quantize_act_fp8_g32(x: &[f32], rows: usize, cols: usize) -> CoreResult<QuantizedActivation> {
    let gpr = cols.div_ceil(32);
    let mut codes = Vec::with_capacity(rows * cols);
    let mut scales = Vec::with_capacity(rows * gpr);
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        for chunk in row.chunks(32) {
            let (s_u8, q_bytes) = ds_act_quant_ue8m0(chunk)?;
            scales.push(s_u8);
            codes.extend_from_slice(&q_bytes);
        }
    }
    Ok(QuantizedActivation {
        mode: ActQuantMode::Fp8E4M3G32Ue8m0,
        rows,
        cols,
        group_size: 32,
        codes,
        scales: ActScales::Ue8m0(scales),
    })
}

fn quantize_act_fp4_g32_ue8m0(
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<QuantizedActivation> {
    let gpr = cols.div_ceil(32);
    let packed_row = cols.div_ceil(2);
    let mut codes = vec![0_u8; rows * packed_row];
    let mut scales = Vec::with_capacity(rows * gpr);
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let p_row = &mut codes[r * packed_row..(r + 1) * packed_row];
        for (g, chunk) in row.chunks(32).enumerate() {
            let amax = chunk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            let a = amax.max(1e-4_f32);
            let s_u8 = f32_to_ue8m0_ceil_pow2(a / 6.0_f32).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "activation.quantize.v1",
                    "FP4 UE8M0 scale outside representable range",
                )
            })?;
            scales.push(s_u8);
            let scale = ue8m0_to_f32(s_u8);
            let c_base = g * 32;
            for (idx, &v) in chunk.iter().enumerate() {
                let col = c_base + idx;
                let nib = f32_to_fp4_e2m1_rne((v / scale).clamp(-6.0, 6.0)).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "activation.quantize.v1",
                        "non-finite FP4 activation code",
                    )
                })?;
                if col % 2 == 0 {
                    p_row[col / 2] |= nib & 0x0f;
                } else {
                    p_row[col / 2] |= (nib & 0x0f) << 4;
                }
            }
        }
    }
    Ok(QuantizedActivation {
        mode: ActQuantMode::Fp4E2M1G32Ue8m0,
        rows,
        cols,
        group_size: 32,
        codes,
        scales: ActScales::Ue8m0(scales),
    })
}

fn quantize_act_fp4_g16_e4m3(
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<QuantizedActivation> {
    let gpr = cols.div_ceil(16);
    let packed_row = cols.div_ceil(2);
    let tensor_amax = x.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    let global_scale = if tensor_amax == 0.0 {
        0.0_f32
    } else {
        tensor_amax / (448.0_f32 * 6.0_f32)
    };
    if !global_scale.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "activation.quantize.v1",
            "FP4 G=16 global scale overflowed",
        ));
    }
    let mut codes = vec![0_u8; rows * packed_row];
    let mut micro_scales = Vec::with_capacity(rows * gpr);
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let p_row = &mut codes[r * packed_row..(r + 1) * packed_row];
        for (g, chunk) in row.chunks(16).enumerate() {
            let blk_amax = chunk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            if blk_amax == 0.0 || global_scale == 0.0 {
                micro_scales.push(0_u8);
                continue;
            }
            let s_raw = (blk_amax / 6.0_f32) / global_scale;
            let s_byte = f32_to_fp8_e4m3_rne(s_raw, true);
            let s_eff = fp8_e4m3_to_f32(s_byte) * global_scale;
            if !s_eff.is_finite() || s_eff <= 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "activation.quantize.v1",
                    "FP4 G=16 E4M3 micro-scale underflowed to 0",
                ));
            }
            micro_scales.push(s_byte);
            let c_base = g * 16;
            for (idx, &v) in chunk.iter().enumerate() {
                let col = c_base + idx;
                let nib = f32_to_fp4_e2m1_rne((v / s_eff).clamp(-6.0, 6.0)).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "activation.quantize.v1",
                        "non-finite FP4 G=16 code",
                    )
                })?;
                if col % 2 == 0 {
                    p_row[col / 2] |= nib & 0x0f;
                } else {
                    p_row[col / 2] |= (nib & 0x0f) << 4;
                }
            }
        }
    }
    Ok(QuantizedActivation {
        mode: ActQuantMode::Fp4E2M1G16E4M3,
        rows,
        cols,
        group_size: 16,
        codes,
        scales: ActScales::E4m3WithGlobal {
            micro_scales,
            global_scale,
        },
    })
}

fn quantize_act_int8(
    x: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
    mode: ActQuantMode,
) -> CoreResult<QuantizedActivation> {
    let gpr = cols.div_ceil(group_size);
    let mut codes = Vec::with_capacity(rows * cols);
    let mut scales = Vec::with_capacity(rows * gpr);
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        for chunk in row.chunks(group_size) {
            let amax = chunk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            let scale = if amax == 0.0 {
                0.0_f32
            } else {
                amax / 127.0_f32
            };
            scales.push(scale);
            for &v in chunk {
                let q = if scale == 0.0 {
                    0_i8
                } else {
                    (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8
                };
                codes.push(q as u8);
            }
        }
    }
    Ok(QuantizedActivation {
        mode,
        rows,
        cols,
        group_size,
        codes,
        scales: ActScales::F32(scales),
    })
}

/// Dequantizes a single row `row` of [`QuantizedActivation`] into `dst` (`len == act.cols`).
pub fn dequantize_activation_row(
    act: &QuantizedActivation,
    row: usize,
    dst: &mut [f32],
) -> CoreResult<()> {
    if act.rows == 0
        || act.cols == 0
        || act.group_size == 0
        || row >= act.rows
        || dst.len() != act.cols
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "activation.dequantize.v1",
            "invalid activation row or buffer shape",
        ));
    }
    let gpr = act.cols.div_ceil(act.group_size);
    match (act.mode, &act.scales) {
        (ActQuantMode::Fp8E4M3G32Ue8m0, ActScales::Ue8m0(scales)) => {
            if act.group_size != 32
                || act.codes.len() != act.rows * act.cols
                || scales.len() != act.rows * gpr
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "activation.dequantize.v1",
                    "FP8 activation buffer length mismatch",
                ));
            }
            let c_row = &act.codes[row * act.cols..(row + 1) * act.cols];
            let s_row = &scales[row * gpr..(row + 1) * gpr];
            for (g, &s_u8) in s_row.iter().enumerate() {
                let start = g * 32;
                let end = (start + 32).min(act.cols);
                let vals = ds_act_dequant_ue8m0(s_u8, &c_row[start..end])?;
                dst[start..end].copy_from_slice(&vals);
            }
            Ok(())
        }
        (ActQuantMode::Fp4E2M1G32Ue8m0, ActScales::Ue8m0(scales)) => {
            let packed_row = act.cols.div_ceil(2);
            if act.group_size != 32
                || act.codes.len() != act.rows * packed_row
                || scales.len() != act.rows * gpr
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "activation.dequantize.v1",
                    "FP4 UE8M0 activation buffer length mismatch",
                ));
            }
            let p_row = &act.codes[row * packed_row..(row + 1) * packed_row];
            if act.cols % 2 == 1 && (p_row[packed_row - 1] >> 4) != 0 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "activation.dequantize.v1",
                    "dirty high padding nibble in odd-length FP4 activation",
                ));
            }
            let s_row = &scales[row * gpr..(row + 1) * gpr];
            for (c, slot) in dst.iter_mut().enumerate().take(act.cols) {
                let s_u8 = s_row[c / 32];
                if s_u8 == 0xFF {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "activation.dequantize.v1",
                        "UE8M0 0xFF scale byte forbidden",
                    ));
                }
                let byte = p_row[c / 2];
                let nib = if c % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                let val = fp4_e2m1_to_f32(nib) * ue8m0_to_f32(s_u8);
                if !val.is_finite() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "activation.dequantize.v1",
                        "FP4 activation dequant overflowed f32",
                    ));
                }
                *slot = val;
            }
            Ok(())
        }
        (
            ActQuantMode::Fp4E2M1G16E4M3,
            ActScales::E4m3WithGlobal {
                micro_scales,
                global_scale,
            },
        ) => {
            let packed_row = act.cols.div_ceil(2);
            if act.group_size != 16
                || act.codes.len() != act.rows * packed_row
                || micro_scales.len() != act.rows * gpr
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "activation.dequantize.v1",
                    "FP4 E4M3 activation buffer length mismatch",
                ));
            }
            if !global_scale.is_finite() || global_scale.is_sign_negative() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "activation.dequantize.v1",
                    "invalid FP4 E4M3 global_scale",
                ));
            }
            let p_row = &act.codes[row * packed_row..(row + 1) * packed_row];
            if act.cols % 2 == 1 && (p_row[packed_row - 1] >> 4) != 0 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "activation.dequantize.v1",
                    "dirty high padding nibble in odd-length FP4 E4M3 activation",
                ));
            }
            let s_row = &micro_scales[row * gpr..(row + 1) * gpr];
            for (c, slot) in dst.iter_mut().enumerate().take(act.cols) {
                let sb = s_row[c / 16];
                if sb == 0x7F || (sb & 0x80) != 0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "activation.dequantize.v1",
                        format!("invalid FP8 E4M3 micro-scale 0x{sb:02x}"),
                    ));
                }
                let s_eff = fp8_e4m3_to_f32(sb) * *global_scale;
                let byte = p_row[c / 2];
                let nib = if c % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                let val = fp4_e2m1_to_f32(nib) * s_eff;
                if !val.is_finite() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "activation.dequantize.v1",
                        "FP4 E4M3 activation dequant overflowed f32",
                    ));
                }
                *slot = val;
            }
            Ok(())
        }
        (ActQuantMode::Int8PerRow | ActQuantMode::Int8PerGroup(_), ActScales::F32(scales)) => {
            if act.codes.len() != act.rows * act.cols || scales.len() != act.rows * gpr {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "activation.dequantize.v1",
                    "INT8 activation buffer length mismatch",
                ));
            }
            let c_row = &act.codes[row * act.cols..(row + 1) * act.cols];
            let s_row = &scales[row * gpr..(row + 1) * gpr];
            for (c, (&raw_q, slot)) in c_row.iter().zip(dst.iter_mut()).enumerate() {
                let q = raw_q as i8;
                if q == i8::MIN {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "activation.dequantize.v1",
                        "reserved symmetric INT8 sentinel -128 rejected",
                    ));
                }
                let s = s_row[c / act.group_size];
                if !s.is_finite() || s.is_sign_negative() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "activation.dequantize.v1",
                        "invalid INT8 activation scale",
                    ));
                }
                *slot = f32::from(q) * s;
            }
            Ok(())
        }
        _ => Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "activation.dequantize.v1",
            "activation mode and scale buffer variant mismatch",
        )),
    }
}

/// Dequantizes a [`QuantizedActivation`] back into row-major FP32 (`activation.dequantize.v1`).
pub fn activation_dequantize(
    act: &QuantizedActivation,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    cancel.check("activation.dequantize.v1")?;
    let total = act.rows.checked_mul(act.cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "activation.dequantize.v1",
            "element count overflow",
        )
    })?;
    if total == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "activation.dequantize.v1",
            "empty activation rejected",
        ));
    }
    let mut out = vec![0.0_f32; total];
    for r in 0..act.rows {
        if r.is_multiple_of(64) {
            cancel.check("activation.dequantize.v1")?;
        }
        dequantize_activation_row(act, r, &mut out[r * act.cols..(r + 1) * act.cols])?;
    }
    Ok(out)
}

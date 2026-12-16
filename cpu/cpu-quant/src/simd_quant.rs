//! CPU SIMD quantized GEMV/GEMM micro-kernels (`Q27`, `Q75` CPU), physically isolated from
//! `quant-ops` scalar reference implementations.
//!
//! Provides:
//! - Blocked symmetric INT4 `G=32` (`tv.sym_int4_v1`) W4A16 GEMV & GEMM with full tail-group
//!   handling (`K % 32 != 0`) and on-the-fly 32-element register tile unpacking.
//! - Zero-LUT pure-ALU 4-point Hadamard butterfly GEMV & GEMM for `tv.ds_ih4_swar_v1` across
//!   all 9 half-bit rates (`0.5..=4.5 bpw`), invoking `tensvode_quant_codec::ih4_swar`.
//! - Cooperative [`CancelToken`] and [`CpuIsaMask`] (`disable_neon`, `disable_avx2`,
//!   `disable_avx512`) with deterministic ISA fallback chain resolution and env overrides.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_cpu_simd::{CpuSimdCaps, SimdIsaTier, SimdKernelTable};
use tensvode_quant_codec::ih4_swar::{
    Ih4Rate, Ih4SwarTensor, decode_ih4_swar, encode_ih4_swar, ih4_decode_quad_alu,
};
use tensvode_quant_codec::{SymIntBlockTensor, quantize_sym_int};

/// Group size `G=32` for canonical blocked symmetric INT4 W4A16 kernels.
pub const SYM_INT4_GROUP_SIZE: usize = 32;

/// Packed LSB0 nibble byte width per `G=32` group (`32 * 4 / 8 = 16`).
pub const SYM_INT4_GROUP_BYTES: usize = 16;

/// Cooperative cancellation token checked across row/tile boundaries in CPU SIMD kernels.
#[derive(Clone, Debug, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn check(&self, context: &'static str) -> CoreResult<()> {
        if self.is_cancelled() {
            return Err(CoreError::Cancelled(context));
        }
        Ok(())
    }
}

/// Deterministic ISA masking controls (`Q27`) for testing and governing CPU SIMD fallback chains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CpuIsaMask {
    pub disable_neon: bool,
    pub disable_avx2: bool,
    pub disable_avx512: bool,
}

impl CpuIsaMask {
    /// No ISA tiers disabled (uses full host capability probe).
    #[must_use]
    pub const fn allow_all() -> Self {
        Self {
            disable_neon: false,
            disable_avx2: false,
            disable_avx512: false,
        }
    }

    /// Forces deterministic scalar fallback regardless of host SIMD features.
    #[must_use]
    pub const fn force_scalar() -> Self {
        Self {
            disable_neon: true,
            disable_avx2: true,
            disable_avx512: true,
        }
    }

    /// Reads `TV_CPU_DISABLE_NEON`, `TV_CPU_DISABLE_AVX2`, and `TV_CPU_DISABLE_AVX512` from env.
    #[must_use]
    pub fn from_env() -> Self {
        Self {
            disable_neon: parse_env_flag("TV_CPU_DISABLE_NEON"),
            disable_avx2: parse_env_flag("TV_CPU_DISABLE_AVX2"),
            disable_avx512: parse_env_flag("TV_CPU_DISABLE_AVX512"),
        }
    }

    /// Applies this mask to a host capability snapshot and resolves the effective `SimdIsaTier`.
    #[must_use]
    pub const fn resolve_tier(self, host_caps: CpuSimdCaps) -> SimdIsaTier {
        let masked = CpuSimdCaps {
            avx512f: host_caps.avx512f && !self.disable_avx512,
            avx2: host_caps.avx2 && !self.disable_avx2,
            neon: host_caps.neon && !self.disable_neon,
        };
        masked.best_tier()
    }

    /// Resolves the effective `SimdIsaTier` on the live host CPU.
    #[must_use]
    pub fn resolve_host_tier(self) -> SimdIsaTier {
        self.resolve_tier(CpuSimdCaps::probe_host())
    }

    /// Produces the full ordered fallback degradation chain from `host_caps` down to `Scalar`.
    #[must_use]
    pub fn fallback_chain(host_caps: CpuSimdCaps) -> Vec<(Self, SimdIsaTier)> {
        let mut chain = Vec::new();
        let mut mask = Self::allow_all();
        loop {
            let tier = mask.resolve_tier(host_caps);
            chain.push((mask, tier));
            match tier {
                SimdIsaTier::Avx512F => mask.disable_avx512 = true,
                SimdIsaTier::Avx2Fma => mask.disable_avx2 = true,
                SimdIsaTier::Neon => mask.disable_neon = true,
                SimdIsaTier::Scalar => break,
            }
        }
        chain
    }
}

fn parse_env_flag(key: &str) -> bool {
    std::env::var(key)
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

/// Execution telemetry receipt recording the exact SIMD ISA tier and micro-kernel width executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimdQuantDispatchReceipt {
    pub effective_tier: SimdIsaTier,
    pub lane_width: u32,
    pub rows_computed: usize,
    pub cols_computed: usize,
    pub batch_m: usize,
    pub format_tag: &'static str,
}

/// Row-major blocked symmetric INT4 `G=32` weight matrix (`tv.sym_int4_v1`) supporting
/// arbitrary non-multiple-of-32 `in_cols` via validated zero-padded tail groups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymInt4MatrixG32 {
    pub out_rows: usize,
    pub in_cols: usize,
    pub groups_per_row: usize,
    /// Per-row canonical `SymIntBlockTensor` encoded by `tensvode_quant_codec::quantize_sym_int`.
    pub rows: Vec<SymIntBlockTensor>,
}

impl SymInt4MatrixG32 {
    /// Encodes a row-major `[out_rows, in_cols]` FP32 matrix into canonical `tv.sym_int4_v1` `G=32`.
    pub fn encode(weights: &[f32], out_rows: usize, in_cols: usize) -> CoreResult<Self> {
        if out_rows == 0 || in_cols == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4MatrixG32::encode",
                "out_rows and in_cols must be non-zero",
            ));
        }
        let expected = out_rows.checked_mul(in_cols).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4MatrixG32::encode",
                "matrix element count overflow",
            )
        })?;
        if weights.len() != expected {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4MatrixG32::encode",
                format!("weights len {} != expected {expected}", weights.len()),
            ));
        }
        let mut rows = Vec::with_capacity(out_rows);
        for r in 0..out_rows {
            let row_slice = &weights[r * in_cols..(r + 1) * in_cols];
            rows.push(quantize_sym_int(row_slice, 4, SYM_INT4_GROUP_SIZE)?);
        }
        Ok(Self {
            out_rows,
            in_cols,
            groups_per_row: in_cols.div_ceil(SYM_INT4_GROUP_SIZE),
            rows,
        })
    }

    /// Validates matrix geometry, per-row scale finiteness/non-negativity, reserved `-8` sentinels,
    /// and strict zero-padding of tail-group elements.
    pub fn validate(&self) -> CoreResult<()> {
        if self.out_rows == 0 || self.in_cols == 0 || self.rows.len() != self.out_rows {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4MatrixG32::validate",
                "invalid SymInt4MatrixG32 dimensions or row count",
            ));
        }
        let expected_groups = self.in_cols.div_ceil(SYM_INT4_GROUP_SIZE);
        if self.groups_per_row != expected_groups {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4MatrixG32::validate",
                format!(
                    "groups_per_row {} != expected {expected_groups}",
                    self.groups_per_row
                ),
            ));
        }
        for (r, row) in self.rows.iter().enumerate() {
            if row.bits != 4
                || row.group_size != SYM_INT4_GROUP_SIZE
                || row.num_elements != self.in_cols
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "SymInt4MatrixG32::validate",
                    format!("row {r} metadata mismatch for SymInt4 G=32"),
                ));
            }
            if row.scales_f16_le.len() != expected_groups * 2
                || row.packed_codes.len() != expected_groups * SYM_INT4_GROUP_BYTES
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "SymInt4MatrixG32::validate",
                    format!("row {r} scale/code buffer length mismatch"),
                ));
            }
            for g in 0..expected_groups {
                let s_bits =
                    u16::from_le_bytes([row.scales_f16_le[g * 2], row.scales_f16_le[g * 2 + 1]]);
                let _ = validate_f16_scale(s_bits, "SymInt4MatrixG32::validate")?;
                let raw =
                    &row.packed_codes[g * SYM_INT4_GROUP_BYTES..(g + 1) * SYM_INT4_GROUP_BYTES];
                let valid_len = (self.in_cols - g * SYM_INT4_GROUP_SIZE).min(SYM_INT4_GROUP_SIZE);
                for (bi, &byte) in raw.iter().enumerate() {
                    check_sym4_nibble(byte & 0x0f, bi * 2, valid_len, r, g)?;
                    check_sym4_nibble((byte >> 4) & 0x0f, bi * 2 + 1, valid_len, r, g)?;
                }
            }
        }
        Ok(())
    }
}

/// Blocked symmetric INT4 `G=32` W4A16 GEMV (`y[N] = W[N, K] * x_f16[K] + bias`) with
/// tail-group handling, cooperative cancellation, and `CpuIsaMask`-governed SIMD dispatch.
pub fn simd_gemv_sym_int4_g32_w4a16(
    weights: &SymInt4MatrixG32,
    x_f16: &[u16],
    bias: Option<&[f32]>,
    mask: CpuIsaMask,
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, SimdQuantDispatchReceipt)> {
    simd_gemv_sym_int4_g32_with_caps(
        weights,
        x_f16,
        bias,
        CpuSimdCaps::probe_host(),
        mask,
        cancel,
    )
}

/// Same as [`simd_gemv_sym_int4_g32_w4a16`] with explicit capability injection for deterministic
/// cross-ISA fallback testing.
pub fn simd_gemv_sym_int4_g32_with_caps(
    weights: &SymInt4MatrixG32,
    x_f16: &[u16],
    bias: Option<&[f32]>,
    caps: CpuSimdCaps,
    mask: CpuIsaMask,
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, SimdQuantDispatchReceipt)> {
    cancel.check("simd_gemv_sym_int4_g32_w4a16:entry")?;
    weights.validate()?;
    if x_f16.len() != weights.in_cols {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "simd_gemv_sym_int4_g32_w4a16",
            format!("x_f16 len {} != in_cols {}", x_f16.len(), weights.in_cols),
        ));
    }
    validate_optional_bias(bias, weights.out_rows, "simd_gemv_sym_int4_g32_w4a16")?;

    let mut x_f32 = Vec::with_capacity(weights.in_cols);
    for &bits in x_f16 {
        let v = f16_to_f32(bits);
        if !v.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "simd_gemv_sym_int4_g32_w4a16",
                "non-finite FP16 activation rejected",
            ));
        }
        x_f32.push(v);
    }

    let tier = mask.resolve_tier(caps);
    let table = SimdKernelTable::for_tier(tier);
    let mut out = vec![0.0_f32; weights.out_rows];
    let mut w_tile = [0.0_f32; SYM_INT4_GROUP_SIZE];

    for (r, row) in weights.rows.iter().enumerate() {
        cancel.check("simd_gemv_sym_int4_g32_w4a16:row")?;
        let mut acc = 0.0_f64;
        for g in 0..weights.groups_per_row {
            let s_bits =
                u16::from_le_bytes([row.scales_f16_le[g * 2], row.scales_f16_le[g * 2 + 1]]);
            let scale = f16_to_f32(s_bits);
            let raw = &row.packed_codes[g * SYM_INT4_GROUP_BYTES..(g + 1) * SYM_INT4_GROUP_BYTES];
            let base_col = g * SYM_INT4_GROUP_SIZE;
            let valid_len = (weights.in_cols - base_col).min(SYM_INT4_GROUP_SIZE);

            // Unpack 32-element register tile without ever materializing a full weight matrix.
            for (bi, &byte) in raw.iter().enumerate() {
                let p0 = bi * 2;
                let p1 = p0 + 1;
                w_tile[p0] = if p0 < valid_len {
                    decode_sym4_signed(byte & 0x0f) as f32
                } else {
                    0.0
                };
                w_tile[p1] = if p1 < valid_len {
                    decode_sym4_signed((byte >> 4) & 0x0f) as f32
                } else {
                    0.0
                };
            }

            let dot =
                (table.dot_f32)(&w_tile[..valid_len], &x_f32[base_col..base_col + valid_len])?;
            acc += f64::from(dot) * f64::from(scale);
        }
        if let Some(b) = bias {
            acc += f64::from(b[r]);
        }
        out[r] = acc as f32;
    }

    Ok((
        out,
        SimdQuantDispatchReceipt {
            effective_tier: tier,
            lane_width: tier.f32_lanes(),
            rows_computed: weights.out_rows,
            cols_computed: weights.in_cols,
            batch_m: 1,
            format_tag: "tv.sym_int4_v1",
        },
    ))
}

/// Blocked symmetric INT4 `G=32` W4A16 GEMM (`Y[M, N] = X_f16[M, K] * W[N, K]^T + bias`)
/// using 4-row activation blocking over stack-resident unpacked 32-weight tiles.
pub fn simd_gemm_sym_int4_g32_w4a16(
    weights: &SymInt4MatrixG32,
    x_f16: &[u16],
    batch_m: usize,
    bias: Option<&[f32]>,
    mask: CpuIsaMask,
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, SimdQuantDispatchReceipt)> {
    simd_gemm_sym_int4_g32_with_caps(
        weights,
        x_f16,
        batch_m,
        bias,
        CpuSimdCaps::probe_host(),
        mask,
        cancel,
    )
}

/// Explicit-capability variant of [`simd_gemm_sym_int4_g32_w4a16`] for fallback-chain verification.
pub fn simd_gemm_sym_int4_g32_with_caps(
    weights: &SymInt4MatrixG32,
    x_f16: &[u16],
    batch_m: usize,
    bias: Option<&[f32]>,
    caps: CpuSimdCaps,
    mask: CpuIsaMask,
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, SimdQuantDispatchReceipt)> {
    cancel.check("simd_gemm_sym_int4_g32_w4a16:entry")?;
    weights.validate()?;
    if batch_m == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "simd_gemm_sym_int4_g32_w4a16",
            "batch_m must be non-zero",
        ));
    }
    let expected_x = batch_m.checked_mul(weights.in_cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "simd_gemm_sym_int4_g32_w4a16",
            "activation element count overflow",
        )
    })?;
    if x_f16.len() != expected_x {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "simd_gemm_sym_int4_g32_w4a16",
            format!("x_f16 len {} != expected {expected_x}", x_f16.len()),
        ));
    }
    validate_optional_bias(bias, weights.out_rows, "simd_gemm_sym_int4_g32_w4a16")?;

    let mut x_f32 = Vec::with_capacity(expected_x);
    for &bits in x_f16 {
        let v = f16_to_f32(bits);
        if !v.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "simd_gemm_sym_int4_g32_w4a16",
                "non-finite FP16 activation rejected",
            ));
        }
        x_f32.push(v);
    }

    let tier = mask.resolve_tier(caps);
    let table = SimdKernelTable::for_tier(tier);
    let mut out = vec![0.0_f32; batch_m * weights.out_rows];
    let mut w_tile = [0.0_f32; SYM_INT4_GROUP_SIZE];

    // Weight-stationary over output rows, tiled across up to 4 activation rows at a time.
    for (r, row) in weights.rows.iter().enumerate() {
        cancel.check("simd_gemm_sym_int4_g32_w4a16:row")?;
        let mut accs = vec![0.0_f64; batch_m];
        for g in 0..weights.groups_per_row {
            let s_bits =
                u16::from_le_bytes([row.scales_f16_le[g * 2], row.scales_f16_le[g * 2 + 1]]);
            let scale = f64::from(f16_to_f32(s_bits));
            let raw = &row.packed_codes[g * SYM_INT4_GROUP_BYTES..(g + 1) * SYM_INT4_GROUP_BYTES];
            let base_col = g * SYM_INT4_GROUP_SIZE;
            let valid_len = (weights.in_cols - base_col).min(SYM_INT4_GROUP_SIZE);

            for (bi, &byte) in raw.iter().enumerate() {
                let p0 = bi * 2;
                let p1 = p0 + 1;
                w_tile[p0] = if p0 < valid_len {
                    decode_sym4_signed(byte & 0x0f) as f32
                } else {
                    0.0
                };
                w_tile[p1] = if p1 < valid_len {
                    decode_sym4_signed((byte >> 4) & 0x0f) as f32
                } else {
                    0.0
                };
            }

            for (m, acc_m) in accs.iter_mut().enumerate() {
                let x_row = &x_f32
                    [m * weights.in_cols + base_col..m * weights.in_cols + base_col + valid_len];
                let dot = (table.dot_f32)(&w_tile[..valid_len], x_row)?;
                *acc_m += f64::from(dot) * scale;
            }
        }
        let b_val = bias.map_or(0.0_f64, |b| f64::from(b[r]));
        for (m, &acc_m) in accs.iter().enumerate() {
            out[m * weights.out_rows + r] = (acc_m + b_val) as f32;
        }
    }

    Ok((
        out,
        SimdQuantDispatchReceipt {
            effective_tier: tier,
            lane_width: tier.f32_lanes(),
            rows_computed: weights.out_rows,
            cols_computed: weights.in_cols,
            batch_m,
            format_tag: "tv.sym_int4_v1",
        },
    ))
}

/// Row-major `tv.ds_ih4_swar_v1` weight matrix encoded via `tensvode_quant_codec::ih4_swar`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ih4SwarMatrix {
    pub out_rows: usize,
    pub in_cols: usize,
    pub group_size: usize,
    pub rate: Ih4Rate,
    pub rows: Vec<Ih4SwarTensor>,
}

impl Ih4SwarMatrix {
    /// Encodes a row-major `[out_rows, in_cols]` FP32 matrix into `tv.ds_ih4_swar_v1` at `rate`.
    pub fn encode(
        weights: &[f32],
        out_rows: usize,
        in_cols: usize,
        rate: Ih4Rate,
        group_size: usize,
    ) -> CoreResult<Self> {
        if out_rows == 0 || in_cols == 0 || !in_cols.is_multiple_of(4) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ih4SwarMatrix::encode",
                format!(
                    "out_rows ({out_rows}) must be > 0 and in_cols ({in_cols}) a positive multiple of 4"
                ),
            ));
        }
        let expected = out_rows.checked_mul(in_cols).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ih4SwarMatrix::encode",
                "matrix element count overflow",
            )
        })?;
        if weights.len() != expected {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ih4SwarMatrix::encode",
                format!("weights len {} != expected {expected}", weights.len()),
            ));
        }
        let mut rows = Vec::with_capacity(out_rows);
        for r in 0..out_rows {
            rows.push(encode_ih4_swar(
                &weights[r * in_cols..(r + 1) * in_cols],
                rate,
                group_size,
            )?);
        }
        Ok(Self {
            out_rows,
            in_cols,
            group_size,
            rate,
            rows,
        })
    }

    /// Decodes all rows back to dense FP32 via `tensvode_quant_codec::ih4_swar::decode_ih4_swar`.
    pub fn decode_dense(&self) -> CoreResult<Vec<f32>> {
        let mut out = Vec::with_capacity(self.out_rows * self.in_cols);
        for row in &self.rows {
            out.extend_from_slice(&decode_ih4_swar(row)?);
        }
        Ok(out)
    }
}

/// Zero-LUT pure-ALU 4-point butterfly GEMV (`tv.ds_ih4_swar_v1`, `Q75` CPU).
///
/// Decodes 4-weight SWAR quads directly in registers via [`ih4_decode_quad_alu`] in small
/// 32-element SIMD micro-tiles (8 quads per tile) and accumulates through the masked CPU SIMD
/// dot-product table without any lookup tables or full-matrix dequantization.
pub fn simd_gemv_ih4_swar_pure_alu(
    weights: &Ih4SwarMatrix,
    x: &[f32],
    bias: Option<&[f32]>,
    mask: CpuIsaMask,
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, SimdQuantDispatchReceipt)> {
    simd_gemv_ih4_swar_with_caps(weights, x, bias, CpuSimdCaps::probe_host(), mask, cancel)
}

/// Explicit-capability variant of [`simd_gemv_ih4_swar_pure_alu`] for ISA fallback verification.
pub fn simd_gemv_ih4_swar_with_caps(
    weights: &Ih4SwarMatrix,
    x: &[f32],
    bias: Option<&[f32]>,
    caps: CpuSimdCaps,
    mask: CpuIsaMask,
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, SimdQuantDispatchReceipt)> {
    cancel.check("simd_gemv_ih4_swar_pure_alu:entry")?;
    if weights.out_rows == 0
        || weights.in_cols == 0
        || !weights.in_cols.is_multiple_of(4)
        || weights.rows.len() != weights.out_rows
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "simd_gemv_ih4_swar_pure_alu",
            "invalid Ih4SwarMatrix geometry",
        ));
    }
    if x.len() != weights.in_cols {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "simd_gemv_ih4_swar_pure_alu",
            format!("activation len {} != in_cols {}", x.len(), weights.in_cols),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "simd_gemv_ih4_swar_pure_alu",
            "non-finite activation vector rejected",
        ));
    }
    validate_optional_bias(bias, weights.out_rows, "simd_gemv_ih4_swar_pure_alu")?;

    let tier = mask.resolve_tier(caps);
    let table = SimdKernelTable::for_tier(tier);
    let mut out = vec![0.0_f32; weights.out_rows];
    let mut tile_buf = [0.0_f32; 32];

    for (r, row) in weights.rows.iter().enumerate() {
        cancel.check("simd_gemv_ih4_swar_pure_alu:row")?;
        validate_ih4_row_header(row, weights.in_cols, weights.rate, weights.group_size)?;

        let num_groups = row.num_elements.div_ceil(row.group_size);
        let mut scales = Vec::with_capacity(num_groups);
        for g in 0..num_groups {
            let s_bits =
                u16::from_le_bytes([row.scales_f16_le[g * 2], row.scales_f16_le[g * 2 + 1]]);
            scales.push(validate_f16_scale(s_bits, "simd_gemv_ih4_swar_pure_alu")?);
        }

        let b4 = u32::from(row.rate.bits_per_4());
        let quads_per_group = row.group_size / 4;
        let total_quads = row.num_elements / 4;

        let mut word_idx = 0_usize;
        let mut bit_acc = 0_u64;
        let mut bit_cnt = 0_u32;
        let mut acc = 0.0_f64;

        let mut q_idx = 0_usize;
        while q_idx < total_quads {
            let tile_quads = (total_quads - q_idx).min(8);
            let elem_start = q_idx * 4;
            let tile_elems = tile_quads * 4;

            for tq in 0..tile_quads {
                if bit_cnt < b4 {
                    bit_acc |= u64::from(row.swar_words[word_idx]) << bit_cnt;
                    word_idx += 1;
                    bit_cnt += 32;
                }
                let code = (bit_acc & ((1_u64 << b4) - 1)) as u32;
                bit_acc >>= b4;
                bit_cnt -= b4;

                let scale = scales[(q_idx + tq) / quads_per_group];
                let quad = ih4_decode_quad_alu(code, row.rate, scale);
                let dst = tq * 4;
                tile_buf[dst] = quad[0];
                tile_buf[dst + 1] = quad[1];
                tile_buf[dst + 2] = quad[2];
                tile_buf[dst + 3] = quad[3];
            }

            let dot = (table.dot_f32)(
                &tile_buf[..tile_elems],
                &x[elem_start..elem_start + tile_elems],
            )?;
            acc += f64::from(dot);
            q_idx += tile_quads;
        }

        if let Some(b) = bias {
            acc += f64::from(b[r]);
        }
        out[r] = acc as f32;
    }

    Ok((
        out,
        SimdQuantDispatchReceipt {
            effective_tier: tier,
            lane_width: tier.f32_lanes(),
            rows_computed: weights.out_rows,
            cols_computed: weights.in_cols,
            batch_m: 1,
            format_tag: "tv.ds_ih4_swar_v1",
        },
    ))
}

/// Converts a finite `f32` activation slice into little-endian IEEE-754 FP16 bits (`W4A16` helper).
pub fn pack_activations_f16(src: &[f32]) -> CoreResult<Vec<u16>> {
    let mut out = Vec::with_capacity(src.len());
    for &v in src {
        if !v.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "pack_activations_f16",
                "non-finite activation rejected",
            ));
        }
        let bits = f32_to_f16(v);
        if !f16_to_f32(bits).is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "pack_activations_f16",
                "activation overflowed FP16 to infinity",
            ));
        }
        out.push(bits);
    }
    Ok(out)
}

#[inline]
fn decode_sym4_signed(nib: u8) -> i32 {
    if (nib & 0x08) != 0 {
        i32::from(nib) - 16
    } else {
        i32::from(nib)
    }
}

fn check_sym4_nibble(
    nib: u8,
    pos: usize,
    valid_len: usize,
    row: usize,
    group: usize,
) -> CoreResult<()> {
    if nib == 0x08 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "SymInt4MatrixG32::validate",
            format!("reserved symmetric min code -8 (0x8) at row {row} group {group} pos {pos}"),
        ));
    }
    if pos >= valid_len && nib != 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "SymInt4MatrixG32::validate",
            format!(
                "dirty non-zero tail padding nibble 0x{nib:x} at row {row} group {group} pos {pos}"
            ),
        ));
    }
    Ok(())
}

fn validate_f16_scale(bits: u16, context: &'static str) -> CoreResult<f32> {
    if bits == 0x8000 || (bits & 0x8000) != 0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("negative or -0.0 FP16 scale 0x{bits:04x} rejected"),
        ));
    }
    let s = f16_to_f32(bits);
    if !s.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("non-finite FP16 scale 0x{bits:04x} rejected"),
        ));
    }
    Ok(s)
}

fn validate_optional_bias(
    bias: Option<&[f32]>,
    out_rows: usize,
    context: &'static str,
) -> CoreResult<()> {
    if let Some(b) = bias {
        if b.len() != out_rows {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                context,
                format!("bias len {} != out_rows {out_rows}", b.len()),
            ));
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                context,
                "non-finite bias rejected",
            ));
        }
    }
    Ok(())
}

fn validate_ih4_row_header(
    row: &Ih4SwarTensor,
    expected_cols: usize,
    expected_rate: Ih4Rate,
    expected_group_size: usize,
) -> CoreResult<()> {
    if row.num_elements != expected_cols
        || row.rate != expected_rate
        || row.group_size != expected_group_size
        || row.group_size == 0
        || !row.group_size.is_multiple_of(4)
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "simd_gemv_ih4_swar_pure_alu",
            "IH-4 row metadata mismatch",
        ));
    }
    let expected_words = Ih4SwarTensor::expected_swar_words(row.num_elements, row.rate)?;
    if row.swar_words.len() != expected_words {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "simd_gemv_ih4_swar_pure_alu",
            format!(
                "IH-4 swar_words len {} != expected {expected_words}",
                row.swar_words.len()
            ),
        ));
    }
    let num_groups = row.num_elements.div_ceil(row.group_size);
    if row.scales_f16_le.len() != num_groups * 2 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "simd_gemv_ih4_swar_pure_alu",
            "IH-4 scales byte length mismatch",
        ));
    }
    let total_bits = (row.num_elements / 4) * usize::from(row.rate.bits_per_4());
    let rem_bits = total_bits % 32;
    if rem_bits != 0
        && let Some(&last_word) = row.swar_words.last()
    {
        let tail_mask = !((1_u32 << rem_bits) - 1);
        if (last_word & tail_mask) != 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "simd_gemv_ih4_swar_pure_alu",
                format!("dirty non-zero IH-4 SWAR tail bits in word 0x{last_word:08x}"),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_quant_codec::dequantize_sym_int;
    use tensvode_quant_codec::ih4_swar::ih4_swar_dot_f32;

    #[test]
    fn t_q27_pos_sym_int4_g32_gemv_gemm_tail_group_and_isa_fallback_chain() {
        let out_rows = 6;
        // K=45 exercises 1 full G=32 group + 13-element tail group.
        let in_cols = 45;
        let weights: Vec<f32> = (0..out_rows * in_cols)
            .map(|i| (((i as f32) * 0.23).sin()) * 0.8)
            .collect();
        let w_q = SymInt4MatrixG32::encode(&weights, out_rows, in_cols).unwrap();
        let bias: Vec<f32> = (0..out_rows).map(|r| (r as f32) * 0.05 - 0.1).collect();

        // Reference via canonical dequantize_sym_int + FP16 activations.
        let x_raw: Vec<f32> = (0..in_cols).map(|i| ((i as f32) * 0.17).cos()).collect();
        let x_f16 = pack_activations_f16(&x_raw).unwrap();
        let x_eff: Vec<f32> = x_f16.iter().map(|&b| f16_to_f32(b)).collect();
        let mut ref_gemv = vec![0.0_f32; out_rows];
        for r in 0..out_rows {
            let deq = dequantize_sym_int(&w_q.rows[r]).unwrap();
            let dot: f64 = deq
                .iter()
                .zip(x_eff.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            ref_gemv[r] = (dot + f64::from(bias[r])) as f32;
        }

        // Verify entire ISA fallback chain: AVX-512 -> AVX2 -> NEON -> Scalar.
        let full_caps = CpuSimdCaps {
            avx512f: true,
            avx2: true,
            neon: true,
        };
        let chain = CpuIsaMask::fallback_chain(full_caps);
        assert_eq!(chain.len(), 4);
        assert_eq!(chain[0].1, SimdIsaTier::Avx512F);
        assert_eq!(chain[1].1, SimdIsaTier::Avx2Fma);
        assert_eq!(chain[2].1, SimdIsaTier::Neon);
        assert_eq!(chain[3].1, SimdIsaTier::Scalar);

        let cancel = CancelToken::new();
        for (mask, expected_tier) in chain {
            let (y, rcpt) = simd_gemv_sym_int4_g32_with_caps(
                &w_q,
                &x_f16,
                Some(&bias),
                full_caps,
                mask,
                &cancel,
            )
            .unwrap();
            assert_eq!(rcpt.effective_tier, expected_tier);
            assert_eq!(rcpt.format_tag, "tv.sym_int4_v1");
            for (u, v) in y.iter().zip(ref_gemv.iter()) {
                assert!((u - v).abs() < 1e-4, "tier={expected_tier:?} u={u} v={v}");
            }
        }

        // Verify batched W4A16 GEMM (M=3) matches per-row GEMV across host SIMD and forced scalar.
        let batch_m = 3;
        let x_batch_f32: Vec<f32> = (0..batch_m * in_cols)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let x_batch_f16 = pack_activations_f16(&x_batch_f32).unwrap();
        let (y_host, _) = simd_gemm_sym_int4_g32_w4a16(
            &w_q,
            &x_batch_f16,
            batch_m,
            Some(&bias),
            CpuIsaMask::allow_all(),
            &cancel,
        )
        .unwrap();
        let (y_scalar, rcpt_s) = simd_gemm_sym_int4_g32_w4a16(
            &w_q,
            &x_batch_f16,
            batch_m,
            Some(&bias),
            CpuIsaMask::force_scalar(),
            &cancel,
        )
        .unwrap();
        assert_eq!(rcpt_s.effective_tier, SimdIsaTier::Scalar);
        assert_eq!(rcpt_s.batch_m, batch_m);
        for (u, v) in y_host.iter().zip(y_scalar.iter()) {
            assert!((u - v).abs() < 1e-4, "gemm mismatch u={u} v={v}");
        }
    }

    #[test]
    fn t_q27_pos_ih4_swar_pure_alu_butterfly_all_9_rates() {
        let out_rows = 4;
        let in_cols = 64;
        let weights: Vec<f32> = (0..out_rows * in_cols)
            .map(|i| (((i as f32) * 0.19).cos()) * 0.6)
            .collect();
        let x: Vec<f32> = (0..in_cols).map(|i| ((i as f32) * 0.11).sin()).collect();
        let bias = [0.25_f32, -0.5, 0.125, 0.75];
        let cancel = CancelToken::new();

        for rate in Ih4Rate::ALL {
            let mat = Ih4SwarMatrix::encode(&weights, out_rows, in_cols, rate, 32).unwrap();
            let (y_simd, rcpt) = simd_gemv_ih4_swar_pure_alu(
                &mat,
                &x,
                Some(&bias),
                CpuIsaMask::allow_all(),
                &cancel,
            )
            .unwrap();
            assert_eq!(rcpt.format_tag, "tv.ds_ih4_swar_v1");

            for r in 0..out_rows {
                let ref_dot = ih4_swar_dot_f32(&mat.rows[r], &x).unwrap() + bias[r];
                assert!(
                    (y_simd[r] - ref_dot).abs() < 1e-4,
                    "rate={rate:?} row={r} simd={} ref={ref_dot}",
                    y_simd[r]
                );
            }
        }
    }

    #[test]
    fn t_q27_neg_cancel_token_dirty_tail_reserved_min_and_bad_scales_rejected() {
        let out_rows = 2;
        let in_cols = 45;
        let weights: Vec<f32> = (0..out_rows * in_cols)
            .map(|i| ((i as f32) * 0.07).sin())
            .collect();
        let base = SymInt4MatrixG32::encode(&weights, out_rows, in_cols).unwrap();
        let x_f16 = pack_activations_f16(&vec![0.5_f32; in_cols]).unwrap();

        // 1. Pre-cancelled CancelToken fails immediately with CoreError::Cancelled.
        let cancelled = CancelToken::new();
        cancelled.cancel();
        let c_err =
            simd_gemv_sym_int4_g32_w4a16(&base, &x_f16, None, CpuIsaMask::allow_all(), &cancelled)
                .unwrap_err();
        assert!(matches!(c_err, CoreError::Cancelled(_)));

        // 2. Dirty non-zero tail padding nibble in K=45 tail group -> BlockGeometry (exit 52).
        let active = CancelToken::new();
        let mut dirty_tail = base.clone();
        // Group 1 covers cols 32..45 (valid_len=13); byte 15 holds positions 30, 31 (tail!).
        let last_idx = dirty_tail.rows[0].packed_codes.len() - 1;
        dirty_tail.rows[0].packed_codes[last_idx] = 0x01;
        let tail_err = simd_gemv_sym_int4_g32_w4a16(
            &dirty_tail,
            &x_f16,
            None,
            CpuIsaMask::allow_all(),
            &active,
        )
        .unwrap_err();
        assert_eq!(tail_err.quant_code(), Some(QuantErrorCode::BlockGeometry));
        assert_eq!(tail_err.cli_exit_code(), 52);

        // 3. Reserved symmetric min code -8 (0x08) -> BlockGeometry (exit 52).
        let mut reserved = base.clone();
        reserved.rows[0].packed_codes[0] = 0x08;
        let res_err =
            simd_gemv_sym_int4_g32_w4a16(&reserved, &x_f16, None, CpuIsaMask::allow_all(), &active)
                .unwrap_err();
        assert_eq!(res_err.quant_code(), Some(QuantErrorCode::BlockGeometry));

        // 4. Negative-zero FP16 scale (0x8000) -> ScaleUnderflowOrNan (exit 53).
        let mut neg_zero_scale = base;
        neg_zero_scale.rows[0].scales_f16_le[0] = 0x00;
        neg_zero_scale.rows[0].scales_f16_le[1] = 0x80;
        let sc_err = simd_gemv_sym_int4_g32_w4a16(
            &neg_zero_scale,
            &x_f16,
            None,
            CpuIsaMask::allow_all(),
            &active,
        )
        .unwrap_err();
        assert_eq!(
            sc_err.quant_code(),
            Some(QuantErrorCode::ScaleUnderflowOrNan)
        );
        assert_eq!(sc_err.cli_exit_code(), 53);

        // 5. IH-4 dirty SWAR tail bits rejected -> BlockGeometry (exit 52).
        let ih4_w = vec![0.25_f32; 2 * 12]; // 3 quads * 6 bits = 18 bits -> 14 trailing padding bits.
        let mut ih4_mat = Ih4SwarMatrix::encode(&ih4_w, 2, 12, Ih4Rate::Bpw15, 12).unwrap();
        let last_w = ih4_mat.rows[0].swar_words.len() - 1;
        ih4_mat.rows[0].swar_words[last_w] |= 0x8000_0000;
        let ih4_err = simd_gemv_ih4_swar_pure_alu(
            &ih4_mat,
            &[1.0_f32; 12],
            None,
            CpuIsaMask::allow_all(),
            &active,
        )
        .unwrap_err();
        assert_eq!(ih4_err.quant_code(), Some(QuantErrorCode::BlockGeometry));
    }
}

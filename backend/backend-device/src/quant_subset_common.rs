//! Shared minimum quantized subset specification, software-adapter detection, and
//! symmetric INT4 `G=32` W4A16 + tail-group + `table.gather` verification contract
//! consumed by ROCm (`Q30`), Vulkan/WGPU (`Q31`), Intel XPU, and Ascend CANN (`Q32`).

use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{OpId, checked_groups_per_row};

/// Canonical format key for the minimum common cross-backend quantized subset.
pub const COMMON_SUBSET_FORMAT_ID: &str = "tv.sym_int4_v1";

/// Canonical group size `G=32` for the minimum common quantized subset.
pub const COMMON_SUBSET_GROUP_SIZE: usize = 32;

/// Packed nibble bytes per `G=32` INT4 group (`32 * 4 / 8 = 16`).
pub const COMMON_SUBSET_GROUP_CODE_BYTES: usize = 16;

/// Honest hardware gate status for cross-backend quantized execution (`Q30`–`Q32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HardwareGateStatus {
    /// Verified live native hardware execution with a real queue completion receipt.
    Pass,
    /// Software renderer, CPU emulator, or CI-simulated adapter (strictly rejected from native `PASS`).
    Simulated,
    /// Live hardware or runtime driver is absent on the current host.
    Blocked,
}

impl HardwareGateStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Simulated => "SIMULATED",
            Self::Blocked => "BLOCKED",
        }
    }
}

/// Minimum common quantized subset operator kinds required on non-CUDA/Metal backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantSubsetOp {
    /// Symmetric INT4 `G=32` W4A16 matrix-vector product (`M=1`, tail-group aware).
    SymInt4G32Gemv,
    /// Symmetric INT4 `G=32` W4A16 matrix-matrix product (`M>=1`, tail-group aware).
    SymInt4G32Gemm,
    /// Quantized embedding / vocabulary table row gather (`table.gather.v1`).
    SymInt4G32TableGather,
}

impl QuantSubsetOp {
    #[must_use]
    pub const fn op_id(self) -> OpId {
        match self {
            Self::SymInt4G32Gemv => OpId::LinearGemvV1,
            Self::SymInt4G32Gemm => OpId::LinearGemmV1,
            Self::SymInt4G32TableGather => OpId::TableGatherV1,
        }
    }
}

/// Known software renderer / CPU emulation adapter markers that MUST NEVER achieve native `PASS`.
const SOFTWARE_ADAPTER_PATTERNS: &[(&str, &str)] = &[
    ("swiftshader", "SwiftShader"),
    ("llvmpipe", "llvmpipe"),
    ("lavapipe", "lavapipe"),
    ("microsoft basic render", "WARP"),
    ("warp", "WARP"),
    ("cpu avx-512", "CPU AVX-512"),
    ("cpu avx512", "CPU AVX-512"),
    ("avx-512", "CPU AVX-512"),
    ("softpipe", "softpipe"),
    ("software rasterizer", "SoftwareRasterizer"),
    ("cpu emulation", "CpuEmulation"),
    ("ci-simulated", "CiSimulated"),
];

/// Detects whether an adapter/device name denotes a software renderer or CPU emulator.
#[must_use]
pub fn detect_software_adapter(adapter_name: &str) -> Option<&'static str> {
    let lower = adapter_name.to_ascii_lowercase();
    for &(needle, canonical) in SOFTWARE_ADAPTER_PATTERNS {
        if lower.contains(needle) {
            return Some(canonical);
        }
    }
    None
}

/// Enforces that `status == HardwareGateStatus::Pass`, rejecting `Simulated` and `Blocked`
/// with [`QuantErrorCode::KernelUnsupported`] (exit 60).
pub fn require_native_hardware_pass(
    backend_label: &str,
    adapter_name: &str,
    status: HardwareGateStatus,
    reason: &str,
) -> CoreResult<()> {
    match status {
        HardwareGateStatus::Pass => Ok(()),
        HardwareGateStatus::Simulated => Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            backend_label,
            format!(
                "adapter `{adapter_name}` classified SIMULATED ({reason}); strictly rejected from native hardware PASS"
            ),
        )),
        HardwareGateStatus::Blocked => Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            backend_label,
            format!("backend `{backend_label}` is BLOCKED ({reason}); live hardware absent"),
        )),
    }
}

/// Canonical row-major symmetric INT4 `G=32` matrix with full tail-group support (`K % 32 != 0`).
///
/// Each row stores `ceil(in_cols / 32)` groups of:
/// - 1 little-endian FP16 scale (`2` bytes), rejecting negative, `-0.0`, NaN, and Inf scales
/// - 16 LSB0-packed 4-bit two's-complement codes in `[-7, +7]` (reserving `-8` = `0x8` as illegal
///   and requiring strict zero padding for tail elements beyond `in_cols`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymInt4G32SubsetMatrix {
    pub out_rows: usize,
    pub in_cols: usize,
    pub groups_per_row: usize,
    /// Little-endian FP16 scales: `out_rows * groups_per_row * 2` bytes.
    pub scales_f16_le: Vec<u8>,
    /// LSB0-packed 4-bit codes: `out_rows * groups_per_row * 16` bytes.
    pub packed_codes: Vec<u8>,
}

impl SymInt4G32SubsetMatrix {
    /// Encodes a row-major `[out_rows, in_cols]` FP32 matrix into `tv.sym_int4_v1` `G=32`.
    pub fn encode(weights: &[f32], out_rows: usize, in_cols: usize) -> CoreResult<Self> {
        if out_rows == 0 || in_cols == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4G32SubsetMatrix::encode",
                "out_rows and in_cols must be non-zero",
            ));
        }
        let expected_len = out_rows.checked_mul(in_cols).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4G32SubsetMatrix::encode",
                "matrix element count overflow",
            )
        })?;
        if weights.len() != expected_len {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4G32SubsetMatrix::encode",
                format!("weights len {} != expected {expected_len}", weights.len()),
            ));
        }

        let groups_per_row =
            checked_groups_per_row(in_cols as u64, COMMON_SUBSET_GROUP_SIZE as u64)? as usize;
        let total_groups = out_rows.checked_mul(groups_per_row).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4G32SubsetMatrix::encode",
                "total group count overflow",
            )
        })?;

        let mut scales_f16_le = Vec::with_capacity(total_groups * 2);
        let mut packed_codes = Vec::with_capacity(total_groups * COMMON_SUBSET_GROUP_CODE_BYTES);

        for r in 0..out_rows {
            let row = &weights[r * in_cols..(r + 1) * in_cols];
            for chunk in row.chunks(COMMON_SUBSET_GROUP_SIZE) {
                let mut max_abs = 0.0_f32;
                for &v in chunk {
                    if !v.is_finite() {
                        return Err(CoreError::quant(
                            QuantErrorCode::ScaleUnderflowOrNan,
                            "SymInt4G32SubsetMatrix::encode",
                            "non-finite weight rejected",
                        ));
                    }
                    max_abs = max_abs.max(v.abs());
                }

                let (scale_bits, scale_eff) = if max_abs == 0.0 {
                    (0_u16, 0.0_f32)
                } else {
                    let s_raw = max_abs / 7.0_f32;
                    let bits = f32_to_f16(s_raw);
                    let eff = validate_f16_scale(bits, "SymInt4G32SubsetMatrix::encode")?;
                    if eff == 0.0 {
                        return Err(CoreError::quant(
                            QuantErrorCode::ScaleUnderflowOrNan,
                            "SymInt4G32SubsetMatrix::encode",
                            format!("non-zero group scale {s_raw:e} underflowed FP16 to 0"),
                        ));
                    }
                    (bits, eff)
                };
                scales_f16_le.extend_from_slice(&scale_bits.to_le_bytes());

                let mut nibbles = [0_u8; COMMON_SUBSET_GROUP_SIZE];
                if scale_eff > 0.0 {
                    for (dst, &v) in nibbles.iter_mut().zip(chunk.iter()) {
                        let q = (v / scale_eff).round_ties_even().clamp(-7.0, 7.0) as i32;
                        *dst = (q as u8) & 0x0f;
                    }
                }
                for pair in nibbles.as_chunks::<2>().0 {
                    packed_codes.push((pair[0] & 0x0f) | ((pair[1] & 0x0f) << 4));
                }
            }
        }

        Ok(Self {
            out_rows,
            in_cols,
            groups_per_row,
            scales_f16_le,
            packed_codes,
        })
    }

    /// Validates storage lengths, FP16 scales, reserved `-8` sentinels, and tail-group zero padding.
    pub fn validate(&self) -> CoreResult<()> {
        if self.out_rows == 0 || self.in_cols == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4G32SubsetMatrix::validate",
                "out_rows and in_cols must be non-zero",
            ));
        }
        let expected_groups =
            checked_groups_per_row(self.in_cols as u64, COMMON_SUBSET_GROUP_SIZE as u64)? as usize;
        if self.groups_per_row != expected_groups {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4G32SubsetMatrix::validate",
                format!(
                    "groups_per_row {} != expected {expected_groups}",
                    self.groups_per_row
                ),
            ));
        }
        let total_groups = self.out_rows.checked_mul(expected_groups).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4G32SubsetMatrix::validate",
                "total group count overflow",
            )
        })?;
        if self.scales_f16_le.len() != total_groups * 2
            || self.packed_codes.len() != total_groups * COMMON_SUBSET_GROUP_CODE_BYTES
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4G32SubsetMatrix::validate",
                "quantized matrix scale or packed code buffer length mismatch",
            ));
        }

        for r in 0..self.out_rows {
            for g in 0..self.groups_per_row {
                let g_idx = r * self.groups_per_row + g;
                let s_bits = u16::from_le_bytes([
                    self.scales_f16_le[g_idx * 2],
                    self.scales_f16_le[g_idx * 2 + 1],
                ]);
                let _ = validate_f16_scale(s_bits, "SymInt4G32SubsetMatrix::validate")?;
                let code_off = g_idx * COMMON_SUBSET_GROUP_CODE_BYTES;
                let raw = &self.packed_codes[code_off..code_off + COMMON_SUBSET_GROUP_CODE_BYTES];
                let valid_len =
                    (self.in_cols - g * COMMON_SUBSET_GROUP_SIZE).min(COMMON_SUBSET_GROUP_SIZE);
                for (byte_i, &byte) in raw.iter().enumerate() {
                    let lo = byte & 0x0f;
                    let hi = (byte >> 4) & 0x0f;
                    let pos0 = byte_i * 2;
                    let pos1 = pos0 + 1;
                    check_nibble(lo, pos0, valid_len, r, g)?;
                    check_nibble(hi, pos1, valid_len, r, g)?;
                }
            }
        }
        Ok(())
    }

    /// Returns total serialized weight byte footprint (scales + packed nibbles).
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        (self.scales_f16_le.len() + self.packed_codes.len()) as u64
    }

    /// Reference W4A16 GEMV (`y[N] = W[N, K] * x_f16[K] + bias`) with exact tail-group handling.
    ///
    /// Intended strictly for explicit `SIMULATED` verification or cross-checking live hardware output.
    pub fn gemv_w4a16_reference(
        &self,
        x_f16: &[u16],
        bias: Option<&[f32]>,
    ) -> CoreResult<Vec<f32>> {
        self.validate()?;
        if x_f16.len() != self.in_cols {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4G32SubsetMatrix::gemv_w4a16_reference",
                format!("activation len {} != in_cols {}", x_f16.len(), self.in_cols),
            ));
        }
        if let Some(b) = bias {
            if b.len() != self.out_rows {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "SymInt4G32SubsetMatrix::gemv_w4a16_reference",
                    format!("bias len {} != out_rows {}", b.len(), self.out_rows),
                ));
            }
            if b.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "SymInt4G32SubsetMatrix::gemv_w4a16_reference",
                    "non-finite bias rejected",
                ));
            }
        }

        let mut x_f32 = Vec::with_capacity(self.in_cols);
        for &bits in x_f16 {
            let v = f16_to_f32(bits);
            if !v.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "SymInt4G32SubsetMatrix::gemv_w4a16_reference",
                    "non-finite FP16 activation rejected",
                ));
            }
            x_f32.push(v);
        }

        let mut out = vec![0.0_f32; self.out_rows];
        for (r, dst) in out.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for g in 0..self.groups_per_row {
                let g_idx = r * self.groups_per_row + g;
                let s_bits = u16::from_le_bytes([
                    self.scales_f16_le[g_idx * 2],
                    self.scales_f16_le[g_idx * 2 + 1],
                ]);
                let scale = f64::from(f16_to_f32(s_bits));
                let code_off = g_idx * COMMON_SUBSET_GROUP_CODE_BYTES;
                let raw = &self.packed_codes[code_off..code_off + COMMON_SUBSET_GROUP_CODE_BYTES];
                let base_col = g * COMMON_SUBSET_GROUP_SIZE;
                let valid_len = (self.in_cols - base_col).min(COMMON_SUBSET_GROUP_SIZE);
                let mut g_sum = 0.0_f64;
                for pos in 0..valid_len {
                    let byte = raw[pos / 2];
                    let nib = if pos % 2 == 0 {
                        byte & 0x0f
                    } else {
                        (byte >> 4) & 0x0f
                    };
                    let q = decode_signed_nibble(nib);
                    g_sum += f64::from(q) * f64::from(x_f32[base_col + pos]);
                }
                acc += g_sum * scale;
            }
            if let Some(b) = bias {
                acc += f64::from(b[r]);
            }
            *dst = acc as f32;
        }
        Ok(out)
    }

    /// Reference W4A16 GEMM (`Y[M, N] = X_f16[M, K] * W[N, K]^T + bias`) with tail-group handling.
    pub fn gemm_w4a16_reference(
        &self,
        x_f16: &[u16],
        batch_m: usize,
        bias: Option<&[f32]>,
    ) -> CoreResult<Vec<f32>> {
        if batch_m == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4G32SubsetMatrix::gemm_w4a16_reference",
                "batch_m must be non-zero",
            ));
        }
        let expected = batch_m.checked_mul(self.in_cols).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4G32SubsetMatrix::gemm_w4a16_reference",
                "batch activation size overflow",
            )
        })?;
        if x_f16.len() != expected {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SymInt4G32SubsetMatrix::gemm_w4a16_reference",
                format!("x_f16 len {} != expected {expected}", x_f16.len()),
            ));
        }
        let mut out = Vec::with_capacity(batch_m * self.out_rows);
        for m in 0..batch_m {
            let row =
                self.gemv_w4a16_reference(&x_f16[m * self.in_cols..(m + 1) * self.in_cols], bias)?;
            out.extend_from_slice(&row);
        }
        Ok(out)
    }

    /// Reference `table.gather.v1`: gathers and dequantizes rows `indices` (`[indices.len(), in_cols]`).
    pub fn table_gather_reference(&self, indices: &[u32]) -> CoreResult<Vec<f32>> {
        self.validate()?;
        let mut out = Vec::with_capacity(indices.len() * self.in_cols);
        for &idx in indices {
            let row = idx as usize;
            if row >= self.out_rows {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "table.gather.v1",
                    format!(
                        "gather index {idx} out of bounds for table with {} rows",
                        self.out_rows
                    ),
                ));
            }
            for g in 0..self.groups_per_row {
                let g_idx = row * self.groups_per_row + g;
                let s_bits = u16::from_le_bytes([
                    self.scales_f16_le[g_idx * 2],
                    self.scales_f16_le[g_idx * 2 + 1],
                ]);
                let scale = f16_to_f32(s_bits);
                let code_off = g_idx * COMMON_SUBSET_GROUP_CODE_BYTES;
                let raw = &self.packed_codes[code_off..code_off + COMMON_SUBSET_GROUP_CODE_BYTES];
                let base_col = g * COMMON_SUBSET_GROUP_SIZE;
                let valid_len = (self.in_cols - base_col).min(COMMON_SUBSET_GROUP_SIZE);
                for pos in 0..valid_len {
                    let byte = raw[pos / 2];
                    let nib = if pos % 2 == 0 {
                        byte & 0x0f
                    } else {
                        (byte >> 4) & 0x0f
                    };
                    out.push((decode_signed_nibble(nib) as f32) * scale);
                }
            }
        }
        Ok(out)
    }
}

#[inline]
fn decode_signed_nibble(nib: u8) -> i32 {
    if (nib & 0x08) != 0 {
        i32::from(nib) - 16
    } else {
        i32::from(nib)
    }
}

fn check_nibble(nib: u8, pos: usize, valid_len: usize, row: usize, group: usize) -> CoreResult<()> {
    if nib == 0x08 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "SymInt4G32SubsetMatrix::validate",
            format!("reserved symmetric min code -8 (0x8) at row {row} group {group} pos {pos}"),
        ));
    }
    if pos >= valid_len && nib != 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "SymInt4G32SubsetMatrix::validate",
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

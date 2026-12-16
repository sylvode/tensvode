//! Block Walsh-Hadamard + deterministic `ChaCha8` random sign rotation
//! (`rotation.forward.v1`, `rotation.inverse.v1`, `Q11`).

use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};

const OP_ROT_FWD: &str = "rotation.forward.v1";
const OP_ROT_INV: &str = "rotation.inverse.v1";
const TAG_SIGN_DIGEST: &str = "rotation.signs.v1";
const TAG_TRANSFORM_ID: &str = "rotation.transform_id.v1";

fn qerr(code: QuantErrorCode, ctx: &'static str, detail: impl Into<String>) -> CoreError {
    CoreError::quant(code, ctx, detail)
}

/// Ordering between random `±1` diagonal signs `S` and normalized block FWHT `H_B / sqrt(B)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HadamardOrder {
    /// Default protocol (`signs_then_hadamard.v1`): `R = S H_B / sqrt(B)`.
    #[default]
    SignsThenHadamardV1,
    /// Compatibility protocol (`hadamard_then_signs.v1`): `R = H_B S / sqrt(B)`.
    HadamardThenSignsV1,
}

impl HadamardOrder {
    /// Canonical versioned protocol identifier tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SignsThenHadamardV1 => "signs_then_hadamard.v1",
            Self::HadamardThenSignsV1 => "hadamard_then_signs.v1",
        }
    }

    /// Parses a versioned protocol tag, rejecting missing or unknown order tags without guessing.
    pub fn parse(tag: &str) -> CoreResult<Self> {
        match tag {
            "signs_then_hadamard.v1" => Ok(Self::SignsThenHadamardV1),
            "hadamard_then_signs.v1" => Ok(Self::HadamardThenSignsV1),
            _ => Err(qerr(
                QuantErrorCode::DomainMismatch,
                OP_ROT_FWD,
                format!("unknown or missing Hadamard order tag `{tag}`"),
            )),
        }
    }
}

/// Deterministic block Walsh-Hadamard + `ChaCha8` sign rotation specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HadamardRotationSpec {
    pub block_size: usize,
    pub sign_seed: u64,
    pub order: HadamardOrder,
    pub logical_cols: usize,
    pub padded_cols: usize,
    pub sign_digest: Digest,
    pub transform_id: Digest,
}

impl HadamardRotationSpec {
    /// Constructs and validates a deterministic block Walsh-Hadamard rotation spec.
    pub fn new(
        logical_cols: usize,
        block_size: usize,
        sign_seed: u64,
        order: HadamardOrder,
    ) -> CoreResult<Self> {
        let padded_cols = checked_padded_cols(logical_cols, block_size)?;
        let packed_bits = generate_packed_sign_bits(padded_cols, sign_seed);
        let sign_digest = compute_sign_digest(padded_cols, &packed_bits);
        let transform_id = compute_transform_id(
            order,
            block_size,
            logical_cols,
            padded_cols,
            sign_seed,
            &sign_digest,
        );
        Ok(Self {
            block_size,
            sign_seed,
            order,
            logical_cols,
            padded_cols,
            sign_digest,
            transform_id,
        })
    }

    /// Validates geometry, packed sign digest, and transform identity against canonical derivation.
    pub fn validate(&self) -> CoreResult<()> {
        let expected_padded = checked_padded_cols(self.logical_cols, self.block_size)?;
        if self.padded_cols != expected_padded {
            return Err(qerr(
                QuantErrorCode::DomainMismatch,
                OP_ROT_FWD,
                format!(
                    "padded_cols {} != expected {expected_padded}",
                    self.padded_cols
                ),
            ));
        }
        let packed = generate_packed_sign_bits(self.padded_cols, self.sign_seed);
        let expected_sign = compute_sign_digest(self.padded_cols, &packed);
        if self.sign_digest != expected_sign {
            return Err(qerr(
                QuantErrorCode::DomainMismatch,
                OP_ROT_FWD,
                "sign_digest does not match deterministic ChaCha8 sign bits",
            ));
        }
        let expected_id = compute_transform_id(
            self.order,
            self.block_size,
            self.logical_cols,
            self.padded_cols,
            self.sign_seed,
            &expected_sign,
        );
        if self.transform_id != expected_id {
            return Err(qerr(
                QuantErrorCode::DomainMismatch,
                OP_ROT_FWD,
                "transform_id does not match rotation specification parameters",
            ));
        }
        Ok(())
    }

    /// Returns the deterministic packed `±1` sign bitvector (exact `padded_cols` bits, trailing bits zeroed).
    pub fn sign_bits(&self) -> CoreResult<Vec<u8>> {
        self.validate()?;
        Ok(generate_packed_sign_bits(self.padded_cols, self.sign_seed))
    }

    /// Returns the deterministic `±1.0_f32` sign vector of length `padded_cols`.
    pub fn signs_f32(&self) -> CoreResult<Vec<f32>> {
        let packed = self.sign_bits()?;
        Ok(unpack_signs_f32(&packed, self.padded_cols))
    }
}

fn checked_padded_cols(logical_cols: usize, block_size: usize) -> CoreResult<usize> {
    if logical_cols == 0 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_ROT_FWD,
            "logical_cols must be >= 1",
        ));
    }
    if block_size < 2 || !block_size.is_power_of_two() {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_ROT_FWD,
            format!("block_size {block_size} must be a power of two >= 2"),
        ));
    }
    logical_cols
        .div_ceil(block_size)
        .checked_mul(block_size)
        .ok_or_else(|| {
            qerr(
                QuantErrorCode::BlockGeometry,
                OP_ROT_FWD,
                "padded_cols overflow",
            )
        })
}

fn generate_packed_sign_bits(padded_cols: usize, sign_seed: u64) -> Vec<u8> {
    let mut packed = vec![0_u8; padded_cols.div_ceil(8)];
    let mut rng = ChaCha8Rng::seed_from_u64(sign_seed);
    rng.fill_bytes(&mut packed);
    let rem = padded_cols % 8;
    if rem != 0 {
        if let Some(last) = packed.last_mut() {
            *last &= (1_u8 << rem) - 1;
        }
    }
    packed
}

fn unpack_signs_f32(packed: &[u8], padded_cols: usize) -> Vec<f32> {
    (0..padded_cols)
        .map(|col| {
            if ((packed[col / 8] >> (col % 8)) & 1) == 0 {
                1.0_f32
            } else {
                -1.0_f32
            }
        })
        .collect()
}

fn compute_sign_digest(padded_cols: usize, packed_bits: &[u8]) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_u64(padded_cols as u64);
    enc.write_bytes(packed_bits);
    enc.finish_domain(TAG_SIGN_DIGEST)
}

fn compute_transform_id(
    order: HadamardOrder,
    block_size: usize,
    logical_cols: usize,
    padded_cols: usize,
    sign_seed: u64,
    sign_digest: &Digest,
) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_str(order.as_str());
    enc.write_u64(block_size as u64);
    enc.write_u64(logical_cols as u64);
    enc.write_u64(padded_cols as u64);
    enc.write_u64(sign_seed);
    enc.write_digest(sign_digest);
    enc.finish_domain(TAG_TRANSFORM_ID)
}

/// Fast in-place normalized Walsh-Hadamard transform (`O(B log B)` butterfly divided by `sqrt(B)`).
pub fn fwht_normalized_inplace(block: &mut [f32]) -> CoreResult<()> {
    let len = block.len();
    if len < 2 || !len.is_power_of_two() {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            "fwht_normalized_inplace",
            format!("FWHT block length {len} must be a power of two >= 2"),
        ));
    }
    if block.iter().any(|v| !v.is_finite()) {
        return Err(qerr(
            QuantErrorCode::ScaleUnderflowOrNan,
            "fwht_normalized_inplace",
            "non-finite FWHT input",
        ));
    }

    let mut half = 1_usize;
    while half < len {
        let step = half * 2;
        let mut base = 0_usize;
        while base < len {
            for off in 0..half {
                let (a, b) = (block[base + off], block[base + off + half]);
                block[base + off] = a + b;
                block[base + off + half] = a - b;
            }
            base += step;
        }
        half = step;
    }

    let inv_sqrt = (1.0_f64 / (len as f64).sqrt()) as f32;
    for v in block.iter_mut() {
        *v *= inv_sqrt;
        if !v.is_finite() {
            return Err(qerr(
                QuantErrorCode::ScaleUnderflowOrNan,
                "fwht_normalized_inplace",
                "non-finite FWHT output",
            ));
        }
    }
    Ok(())
}

fn apply_signs_inplace(row: &mut [f32], signs: &[f32]) {
    for (v, &s) in row.iter_mut().zip(signs.iter()) {
        *v *= s;
    }
}

fn apply_block_fwht_inplace(row: &mut [f32], block_size: usize) -> CoreResult<()> {
    for chunk in row.chunks_exact_mut(block_size) {
        fwht_normalized_inplace(chunk)?;
    }
    Ok(())
}

/// Zero-pads each row from `spec.logical_cols` to `spec.padded_cols` and applies forward rotation `R`,
/// returning `[num_rows, spec.padded_cols]` without truncating rotated pad columns.
pub fn rotation_forward(
    rows: &[f32],
    num_rows: usize,
    spec: &HadamardRotationSpec,
) -> CoreResult<Vec<f32>> {
    rotation_forward_cancellable(rows, num_rows, spec, &CancelToken::new())
}

/// Cancellable variant of [`rotation_forward`].
pub fn rotation_forward_cancellable(
    rows: &[f32],
    num_rows: usize,
    spec: &HadamardRotationSpec,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    cancel.check(OP_ROT_FWD)?;
    spec.validate()?;
    if num_rows == 0 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_ROT_FWD,
            "num_rows must be >= 1",
        ));
    }
    let expected_in = num_rows.checked_mul(spec.logical_cols).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_ROT_FWD,
            "input length overflow",
        )
    })?;
    if rows.len() != expected_in {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_ROT_FWD,
            format!("input length {} != expected {expected_in}", rows.len()),
        ));
    }
    let out_len = num_rows.checked_mul(spec.padded_cols).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_ROT_FWD,
            "output length overflow",
        )
    })?;
    if rows.iter().any(|v| !v.is_finite()) {
        return Err(qerr(
            QuantErrorCode::ScaleUnderflowOrNan,
            OP_ROT_FWD,
            "non-finite input element in rotation_forward",
        ));
    }

    let signs = unpack_signs_f32(
        &generate_packed_sign_bits(spec.padded_cols, spec.sign_seed),
        spec.padded_cols,
    );
    let mut out = vec![0.0_f32; out_len];
    for (in_row, out_row) in rows
        .chunks_exact(spec.logical_cols)
        .zip(out.chunks_exact_mut(spec.padded_cols))
    {
        cancel.check(OP_ROT_FWD)?;
        out_row[..spec.logical_cols].copy_from_slice(in_row);
        match spec.order {
            HadamardOrder::SignsThenHadamardV1 => {
                apply_signs_inplace(out_row, &signs);
                apply_block_fwht_inplace(out_row, spec.block_size)?;
            }
            HadamardOrder::HadamardThenSignsV1 => {
                apply_block_fwht_inplace(out_row, spec.block_size)?;
                apply_signs_inplace(out_row, &signs);
            }
        }
    }
    Ok(out)
}

/// Applies the exact transpose `R^T` to `[num_rows, spec.padded_cols]`, verifies that unpadded tail
/// columns vanish within numerical tolerance, and returns `[num_rows, spec.logical_cols]`.
pub fn rotation_inverse(
    rotated_rows: &[f32],
    num_rows: usize,
    spec: &HadamardRotationSpec,
) -> CoreResult<Vec<f32>> {
    rotation_inverse_cancellable(rotated_rows, num_rows, spec, &CancelToken::new())
}

/// Cancellable variant of [`rotation_inverse`].
pub fn rotation_inverse_cancellable(
    rotated_rows: &[f32],
    num_rows: usize,
    spec: &HadamardRotationSpec,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    rotation_inverse_with_tol(rotated_rows, num_rows, spec, None, cancel)
}

/// Applies `R^T` with an optional explicit absolute tail-zero tolerance override (`None` uses the
/// default scale-aware FP32 tolerance).
pub fn rotation_inverse_with_tol(
    rotated_rows: &[f32],
    num_rows: usize,
    spec: &HadamardRotationSpec,
    tail_tol_override: Option<f32>,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    cancel.check(OP_ROT_INV)?;
    spec.validate()?;
    if num_rows == 0 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_ROT_INV,
            "num_rows must be >= 1",
        ));
    }
    let expected_in = num_rows.checked_mul(spec.padded_cols).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_ROT_INV,
            "input length overflow",
        )
    })?;
    if rotated_rows.len() != expected_in {
        return Err(qerr(
            QuantErrorCode::DomainMismatch,
            OP_ROT_INV,
            format!(
                "rotated input length {} != num_rows({num_rows}) * padded_cols({}) = {expected_in}",
                rotated_rows.len(),
                spec.padded_cols
            ),
        ));
    }
    if let Some(tol) = tail_tol_override {
        if !tol.is_finite() || tol < 0.0 {
            return Err(qerr(
                QuantErrorCode::ScaleUnderflowOrNan,
                OP_ROT_INV,
                format!("tail tolerance {tol} must be finite and >= 0"),
            ));
        }
    }
    if rotated_rows.iter().any(|v| !v.is_finite()) {
        return Err(qerr(
            QuantErrorCode::ScaleUnderflowOrNan,
            OP_ROT_INV,
            "non-finite input element in rotation_inverse",
        ));
    }

    let out_len = num_rows.checked_mul(spec.logical_cols).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_ROT_INV,
            "output length overflow",
        )
    })?;
    let signs = unpack_signs_f32(
        &generate_packed_sign_bits(spec.padded_cols, spec.sign_seed),
        spec.padded_cols,
    );
    let sqrt_block = (spec.block_size as f32).sqrt();
    let mut work = vec![0.0_f32; spec.padded_cols];
    let mut out = Vec::with_capacity(out_len);

    for (row_idx, in_row) in rotated_rows.chunks_exact(spec.padded_cols).enumerate() {
        cancel.check(OP_ROT_INV)?;
        work.copy_from_slice(in_row);
        let row_max_abs = work.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        match spec.order {
            HadamardOrder::SignsThenHadamardV1 => {
                apply_block_fwht_inplace(&mut work, spec.block_size)?;
                apply_signs_inplace(&mut work, &signs);
            }
            HadamardOrder::HadamardThenSignsV1 => {
                apply_signs_inplace(&mut work, &signs);
                apply_block_fwht_inplace(&mut work, spec.block_size)?;
            }
        }
        let tol = tail_tol_override.unwrap_or(1e-4_f32 + 1e-5_f32 * sqrt_block * row_max_abs);
        for (tail_off, &v) in work[spec.logical_cols..].iter().enumerate() {
            if v.abs() > tol {
                return Err(qerr(
                    QuantErrorCode::DomainMismatch,
                    OP_ROT_INV,
                    format!(
                        "row {row_idx} tail col {} did not vanish (|v|={:.6e} > tol={:.6e})",
                        spec.logical_cols + tail_off,
                        v.abs(),
                        tol
                    ),
                ));
            }
        }
        out.extend_from_slice(&work[..spec.logical_cols]);
    }
    Ok(out)
}

//! Sparse residual stage fitting (`residual.fit.v1`) and contiguous prefix merging
//! (`residual.merge.v1`, `Q12`).

use crate::rank::{
    build_popcnt_rank_512, lookup_sparse_group_slot_validated, verify_popcnt_rank_512,
};
use tensvode_quant_codec::{
    Bin1BlockTensor, FloatFormat, SymIntBlockTensor, bits_pack_lsb0, bits_unpack_lsb0,
    cast_bits_to_f32_strict, cast_f32_to_bits_strict, quantize_sym_int,
};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
    checked_group_code_bytes,
};

/// Domain tag passed to `Digest::hash_domain` (`TVQ1:residual_stage`).
pub const RESIDUAL_STAGE_DOMAIN: &str = "residual_stage";

/// Domain tag passed to `Digest::hash_domain` for canonical base tensor digests (`TVQ1:residual_base`).
pub const RESIDUAL_BASE_DOMAIN: &str = "residual_base";

const OP_FIT: &str = "residual.fit.v1";
const OP_MERGE: &str = "residual.merge.v1";

fn qerr(code: QuantErrorCode, ctx: &'static str, detail: impl Into<String>) -> CoreError {
    CoreError::quant(code, ctx, detail)
}

fn validate_scale_f16(scale_bits: u16, ctx: &'static str) -> CoreResult<f32> {
    if scale_bits == 0x8000 {
        return Err(qerr(
            QuantErrorCode::ScaleUnderflowOrNan,
            ctx,
            "negative-zero FP16 scale (0x8000) is forbidden",
        ));
    }
    if (scale_bits & 0x8000) != 0 {
        return Err(qerr(
            QuantErrorCode::ScaleUnderflowOrNan,
            ctx,
            format!("negative FP16 scale (0x{scale_bits:04x}) is forbidden"),
        ));
    }
    cast_bits_to_f32_strict(u32::from(scale_bits), FloatFormat::Fp16)
}

fn validate_bits_per_weight(bits_per_weight: u8, ctx: &'static str) -> CoreResult<()> {
    if !matches!(bits_per_weight, 1 | 2 | 4) {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            ctx,
            format!("residual bits_per_weight must be in {{1, 2, 4}}, got {bits_per_weight}"),
        ));
    }
    Ok(())
}

/// Computes a canonical `TVQ1:residual_base` digest for a `Bin1BlockTensor` base stage.
#[must_use]
pub fn base_bin1_digest(base: &Bin1BlockTensor) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_str("tv.bin1_v1");
    enc.write_u64(base.group_size as u64);
    enc.write_u64(base.num_elements as u64);
    enc.write_bytes(&base.scales_f16_le);
    enc.write_bytes(&base.packed_bits);
    enc.finish_domain(RESIDUAL_BASE_DOMAIN)
}

/// Computes a canonical `TVQ1:residual_base` digest for a `SymIntBlockTensor` base stage.
#[must_use]
pub fn base_sym_int_digest(base: &SymIntBlockTensor) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_str("tv.sym_int_v1");
    enc.write_u8(base.bits);
    enc.write_u64(base.group_size as u64);
    enc.write_u64(base.num_elements as u64);
    enc.write_bytes(&base.scales_f16_le);
    enc.write_bytes(&base.packed_codes);
    enc.finish_domain(RESIDUAL_BASE_DOMAIN)
}

/// One immutable sparse residual stage chained to either a base tensor digest or the
/// immediately preceding [`ResidualStage::stage_digest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidualStage {
    pub stage_index: u8,
    pub parent_digest: Digest,
    pub stage_digest: Digest,
    pub group_size: usize,
    pub total_groups: usize,
    pub group_bitmap: Vec<u8>,
    pub popcnt_rank_512: Vec<u32>,
    pub active_group_count: usize,
    pub active_group_scales_f16: Vec<u16>,
    pub active_group_codes: Vec<u8>,
    pub bits_per_weight: u8,
}

impl ResidualStage {
    /// Explicitly accounts for auxiliary sparse-index overhead:
    /// `group_bitmap.len() + popcnt_rank_512.len() * 4` bytes.
    #[must_use]
    pub fn auxiliary_index_bytes(&self) -> u64 {
        (self.group_bitmap.len() as u64)
            .saturating_add((self.popcnt_rank_512.len() as u64).saturating_mul(4))
    }

    /// Total byte footprint of this residual stage including auxiliary bitmap/rank index,
    /// FP16 active group scales, and active group packed codes.
    #[must_use]
    pub fn total_payload_bytes(&self) -> u64 {
        self.auxiliary_index_bytes()
            .saturating_add((self.active_group_scales_f16.len() as u64).saturating_mul(2))
            .saturating_add(self.active_group_codes.len() as u64)
    }

    /// Recomputes the canonical `TVQ1:residual_stage` digest over all stage fields.
    #[must_use]
    pub fn compute_stage_digest(&self) -> Digest {
        compute_stage_digest_fields(
            self.stage_index,
            &self.parent_digest,
            self.group_size,
            self.total_groups,
            self.bits_per_weight,
            self.active_group_count,
            &self.group_bitmap,
            &self.popcnt_rank_512,
            &self.active_group_scales_f16,
            &self.active_group_codes,
        )
    }

    /// Validates internal geometry, bitmap tail bits, `popcnt_rank_512` exactness, buffer
    /// lengths, and canonical `stage_digest`.
    pub fn validate(&self) -> CoreResult<()> {
        if self.stage_index == 0 {
            return Err(qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_MERGE,
                "residual stage_index must be >= 1",
            ));
        }
        if self.group_size == 0 || self.total_groups == 0 {
            return Err(qerr(
                QuantErrorCode::BlockGeometry,
                OP_MERGE,
                "residual stage group_size and total_groups must be >= 1",
            ));
        }
        validate_bits_per_weight(self.bits_per_weight, OP_MERGE)?;

        let exact_active =
            verify_popcnt_rank_512(&self.group_bitmap, &self.popcnt_rank_512, self.total_groups)?;
        if self.active_group_count != exact_active {
            return Err(qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_MERGE,
                format!(
                    "active_group_count {} != bitmap popcount {exact_active}",
                    self.active_group_count
                ),
            ));
        }
        if self.active_group_scales_f16.len() != self.active_group_count {
            return Err(qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_MERGE,
                format!(
                    "active_group_scales_f16 len {} != active_group_count {}",
                    self.active_group_scales_f16.len(),
                    self.active_group_count
                ),
            ));
        }
        let group_code_bytes =
            checked_group_code_bytes(self.group_size as u64, u64::from(self.bits_per_weight))?
                as usize;
        let expected_code_bytes = self
            .active_group_count
            .checked_mul(group_code_bytes)
            .ok_or_else(|| {
                qerr(
                    QuantErrorCode::BlockGeometry,
                    OP_MERGE,
                    "active_group_codes byte count overflow",
                )
            })?;
        if self.active_group_codes.len() != expected_code_bytes {
            return Err(qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_MERGE,
                format!(
                    "active_group_codes len {} != expected {expected_code_bytes}",
                    self.active_group_codes.len()
                ),
            ));
        }
        let expected_digest = self.compute_stage_digest();
        if self.stage_digest != expected_digest {
            return Err(qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_MERGE,
                format!(
                    "stage {} digest mismatch (stored {}, computed {expected_digest})",
                    self.stage_index, self.stage_digest
                ),
            ));
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_stage_digest_fields(
    stage_index: u8,
    parent_digest: &Digest,
    group_size: usize,
    total_groups: usize,
    bits_per_weight: u8,
    active_group_count: usize,
    group_bitmap: &[u8],
    popcnt_rank_512: &[u32],
    active_group_scales_f16: &[u16],
    active_group_codes: &[u8],
) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_u8(stage_index);
    enc.write_digest(parent_digest);
    enc.write_u64(group_size as u64);
    enc.write_u64(total_groups as u64);
    enc.write_u8(bits_per_weight);
    enc.write_u64(active_group_count as u64);
    enc.write_bytes(group_bitmap);
    enc.write_u64(popcnt_rank_512.len() as u64);
    for &r in popcnt_rank_512 {
        enc.write_u32(r);
    }
    enc.write_u64(active_group_scales_f16.len() as u64);
    for &s in active_group_scales_f16 {
        enc.write_u32(u32::from(s));
    }
    enc.write_bytes(active_group_codes);
    enc.finish_domain(RESIDUAL_STAGE_DOMAIN)
}

fn fit_bin1_residual_group(
    residual: &[f32],
    group_codes_scratch: &mut [u32],
) -> CoreResult<(u16, Vec<u8>)> {
    let mut sum_abs: f64 = 0.0;
    for &v in residual {
        sum_abs += f64::from(v.abs());
    }
    let scale_f16 = if sum_abs == 0.0 {
        0x0000_u16
    } else {
        let mean_abs = (sum_abs / (residual.len() as f64)) as f32;
        let bits = cast_f32_to_bits_strict(mean_abs, FloatFormat::Fp16)? as u16;
        let eff = validate_scale_f16(bits, OP_FIT)?;
        if eff == 0.0 {
            return Err(qerr(
                QuantErrorCode::ScaleUnderflowOrNan,
                OP_FIT,
                format!("non-zero bin1 residual scale {mean_abs:e} underflowed FP16 to 0"),
            ));
        }
        bits
    };

    group_codes_scratch.fill(0);
    for (dst, &v) in group_codes_scratch.iter_mut().zip(residual.iter()) {
        *dst = u32::from(v < 0.0);
    }
    let packed = bits_pack_lsb0(group_codes_scratch, 1)?;
    Ok((scale_f16, packed))
}

fn fit_sym_residual_group(
    residual: &[f32],
    bits_per_weight: u8,
    group_size: usize,
) -> CoreResult<(u16, Vec<u8>)> {
    let encoded = quantize_sym_int(residual, bits_per_weight, group_size)?;
    if encoded.scales_f16_le.len() != 2 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_FIT,
            "single-group symmetric residual produced unexpected scale length",
        ));
    }
    let scale_f16 = u16::from_le_bytes([encoded.scales_f16_le[0], encoded.scales_f16_le[1]]);
    Ok((scale_f16, encoded.packed_codes))
}

/// Fits one sparse residual stage (`r = master_w - current_recon`) over the groups marked
/// active in `active_mask` (`residual.fit.v1`, Q12).
///
/// Supports `bits_per_weight == 1` (binary sign residual with high-precision mean-abs FP16
/// scale, bit `1` for strictly negative residual) and symmetric `2`/`4`-bit residuals.
#[allow(clippy::too_many_arguments)]
pub fn residual_fit_stage(
    master_w: &[f32],
    current_recon: &[f32],
    parent_digest: Digest,
    stage_index: u8,
    group_size: usize,
    active_mask: &[bool],
    bits_per_weight: u8,
    cancel: &CancelToken,
) -> CoreResult<ResidualStage> {
    cancel.check(OP_FIT)?;
    if stage_index == 0 {
        return Err(qerr(
            QuantErrorCode::ResidualChainBroken,
            OP_FIT,
            "stage_index must be in 1..=255",
        ));
    }
    if master_w.is_empty() || group_size == 0 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_FIT,
            "master_w and group_size must be non-empty",
        ));
    }
    if master_w.len() != current_recon.len() {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_FIT,
            format!(
                "master_w len {} != current_recon len {}",
                master_w.len(),
                current_recon.len()
            ),
        ));
    }
    validate_bits_per_weight(bits_per_weight, OP_FIT)?;

    let total_groups = master_w.len().div_ceil(group_size);
    if active_mask.len() != total_groups {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_FIT,
            format!(
                "active_mask len {} != total_groups {total_groups}",
                active_mask.len()
            ),
        ));
    }
    if master_w.iter().any(|v| !v.is_finite()) || current_recon.iter().any(|v| !v.is_finite()) {
        return Err(qerr(
            QuantErrorCode::ScaleUnderflowOrNan,
            OP_FIT,
            "non-finite input rejected in residual.fit.v1",
        ));
    }

    let mut group_bitmap = vec![0_u8; total_groups.div_ceil(8)];
    let mut active_group_count = 0_usize;
    for (g, &is_active) in active_mask.iter().enumerate() {
        if is_active {
            group_bitmap[g / 8] |= 1_u8 << (g % 8);
            active_group_count += 1;
        }
    }
    let popcnt_rank_512 = build_popcnt_rank_512(&group_bitmap, total_groups)?;

    let group_code_bytes =
        checked_group_code_bytes(group_size as u64, u64::from(bits_per_weight))? as usize;
    let total_code_bytes = active_group_count
        .checked_mul(group_code_bytes)
        .ok_or_else(|| {
            qerr(
                QuantErrorCode::BlockGeometry,
                OP_FIT,
                "active_group_codes byte count overflow",
            )
        })?;
    let mut active_group_scales_f16 = Vec::with_capacity(active_group_count);
    let mut active_group_codes = Vec::with_capacity(total_code_bytes);
    let mut residual_buf = Vec::with_capacity(group_size);
    let mut bin1_scratch = if bits_per_weight == 1 {
        vec![0_u32; group_size]
    } else {
        Vec::new()
    };

    for (g, &is_active) in active_mask.iter().enumerate() {
        if g.is_multiple_of(256) {
            cancel.check(OP_FIT)?;
        }
        if !is_active {
            continue;
        }
        let start = g * group_size;
        let end = (start + group_size).min(master_w.len());
        residual_buf.clear();
        for i in start..end {
            let r = master_w[i] - current_recon[i];
            if !r.is_finite() {
                return Err(qerr(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    OP_FIT,
                    format!("non-finite residual at element {i}"),
                ));
            }
            residual_buf.push(r);
        }
        let (scale_f16, packed) = if bits_per_weight == 1 {
            fit_bin1_residual_group(&residual_buf, &mut bin1_scratch)?
        } else {
            fit_sym_residual_group(&residual_buf, bits_per_weight, group_size)?
        };
        active_group_scales_f16.push(scale_f16);
        active_group_codes.extend_from_slice(&packed);
    }

    let stage_digest = compute_stage_digest_fields(
        stage_index,
        &parent_digest,
        group_size,
        total_groups,
        bits_per_weight,
        active_group_count,
        &group_bitmap,
        &popcnt_rank_512,
        &active_group_scales_f16,
        &active_group_codes,
    );

    Ok(ResidualStage {
        stage_index,
        parent_digest,
        stage_digest,
        group_size,
        total_groups,
        group_bitmap,
        popcnt_rank_512,
        active_group_count,
        active_group_scales_f16,
        active_group_codes,
        bits_per_weight,
    })
}

fn accumulate_decoded_group(
    dst: &mut [f32],
    stage: &ResidualStage,
    slot: usize,
    group_code_bytes: usize,
) -> CoreResult<()> {
    let scale_bits = stage.active_group_scales_f16[slot];
    let scale = validate_scale_f16(scale_bits, OP_MERGE)?;
    let raw_group =
        &stage.active_group_codes[slot * group_code_bytes..(slot + 1) * group_code_bytes];
    let codes = bits_unpack_lsb0(raw_group, stage.group_size, stage.bits_per_weight)?;
    let valid_len = dst.len();

    if stage.bits_per_weight == 1 {
        for (pos, &b) in codes.iter().enumerate() {
            if pos >= valid_len {
                if b != 0 {
                    return Err(qerr(
                        QuantErrorCode::BlockGeometry,
                        OP_MERGE,
                        format!(
                            "dirty tail sign bit at stage {} slot {slot} pos {pos}",
                            stage.stage_index
                        ),
                    ));
                }
                continue;
            }
            let delta = if b != 0 { -scale } else { scale };
            dst[pos] += delta;
            if !dst[pos].is_finite() {
                return Err(qerr(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    OP_MERGE,
                    "non-finite merged residual value",
                ));
            }
        }
        return Ok(());
    }

    let sign_bit = 1_u32 << (stage.bits_per_weight - 1);
    let modulus = 1_i32 << stage.bits_per_weight;
    for (pos, &code) in codes.iter().enumerate() {
        if code == sign_bit {
            return Err(qerr(
                QuantErrorCode::BlockGeometry,
                OP_MERGE,
                format!(
                    "reserved symmetric min code 0x{code:x} at stage {} slot {slot} pos {pos}",
                    stage.stage_index
                ),
            ));
        }
        if pos >= valid_len {
            if code != 0 {
                return Err(qerr(
                    QuantErrorCode::BlockGeometry,
                    OP_MERGE,
                    format!(
                        "dirty non-zero tail code 0x{code:x} at stage {} slot {slot} pos {pos}",
                        stage.stage_index
                    ),
                ));
            }
            continue;
        }
        let signed = if (code & sign_bit) != 0 {
            (code as i32) - modulus
        } else {
            code as i32
        };
        dst[pos] += (signed as f32) * scale;
        if !dst[pos].is_finite() {
            return Err(qerr(
                QuantErrorCode::ScaleUnderflowOrNan,
                OP_MERGE,
                "non-finite merged residual value",
            ));
        }
    }
    Ok(())
}

/// Merges a contiguous prefix `stages[0..d]` onto `base_recon` over the requested group tile
/// `[tile_start_group .. tile_start_group + tile_group_count)` (`residual.merge.v1`, Q12).
///
/// Strictly enforces contiguous stage numbering (`1..=d`), exact `parent_digest` chaining
/// starting from `base_digest`, valid `stage_digest`, clean bitmap padding, and exact
/// `popcnt_rank_512` prefix popcounts; any chain or rank violation returns
/// [`QuantErrorCode::ResidualChainBroken`] (exit 56).
pub fn residual_merge_prefix(
    base_recon: &[f32],
    base_digest: Digest,
    stages: &[ResidualStage],
    tile_start_group: usize,
    tile_group_count: usize,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    cancel.check(OP_MERGE)?;
    if base_recon.is_empty() {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_MERGE,
            "base_recon must be non-empty",
        ));
    }
    if tile_group_count == 0 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_MERGE,
            "tile_group_count must be >= 1",
        ));
    }
    if base_recon.iter().any(|v| !v.is_finite()) {
        return Err(qerr(
            QuantErrorCode::ScaleUnderflowOrNan,
            OP_MERGE,
            "non-finite element in base_recon",
        ));
    }
    if stages.is_empty() {
        if tile_start_group != 0 {
            return Err(qerr(
                QuantErrorCode::BlockGeometry,
                OP_MERGE,
                "cannot slice non-zero tile_start_group with empty residual stages",
            ));
        }
        return Ok(base_recon.to_vec());
    }

    let group_size = stages[0].group_size;
    let total_groups = stages[0].total_groups;
    if group_size == 0 || total_groups == 0 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_MERGE,
            "residual stage group_size and total_groups must be >= 1",
        ));
    }
    if base_recon.len().div_ceil(group_size) != total_groups {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_MERGE,
            format!(
                "base_recon group count {} != stage total_groups {total_groups}",
                base_recon.len().div_ceil(group_size)
            ),
        ));
    }
    let tile_end_group = tile_start_group
        .checked_add(tile_group_count)
        .ok_or_else(|| {
            qerr(
                QuantErrorCode::BlockGeometry,
                OP_MERGE,
                "tile group range overflow",
            )
        })?;
    if tile_end_group > total_groups {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_MERGE,
            format!("tile_end_group {tile_end_group} exceeds total_groups {total_groups}"),
        ));
    }

    let mut expected_parent = base_digest;
    let mut stage_code_bytes = Vec::with_capacity(stages.len());
    for (idx, stage) in stages.iter().enumerate() {
        cancel.check(OP_MERGE)?;
        let expected_index = u8::try_from(idx + 1).map_err(|_| {
            qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_MERGE,
                "residual prefix exceeds maximum 255 stages",
            )
        })?;
        if stage.stage_index != expected_index {
            return Err(qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_MERGE,
                format!(
                    "expected contiguous stage_index {expected_index}, got {}",
                    stage.stage_index
                ),
            ));
        }
        if stage.parent_digest != expected_parent {
            return Err(qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_MERGE,
                format!(
                    "stage {} parent_digest {} != expected {}",
                    stage.stage_index, stage.parent_digest, expected_parent
                ),
            ));
        }
        if stage.group_size != group_size || stage.total_groups != total_groups {
            return Err(qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_MERGE,
                format!(
                    "stage {} geometry ({}, {}) != stage 1 ({group_size}, {total_groups})",
                    stage.stage_index, stage.group_size, stage.total_groups
                ),
            ));
        }
        stage.validate()?;
        let gcb =
            checked_group_code_bytes(group_size as u64, u64::from(stage.bits_per_weight))? as usize;
        stage_code_bytes.push(gcb);
        expected_parent = stage.stage_digest;
    }

    let tile_elem_start = tile_start_group.checked_mul(group_size).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_MERGE,
            "tile start element overflow",
        )
    })?;
    let tile_elem_end = tile_end_group
        .checked_mul(group_size)
        .ok_or_else(|| {
            qerr(
                QuantErrorCode::BlockGeometry,
                OP_MERGE,
                "tile end element overflow",
            )
        })?
        .min(base_recon.len());
    let mut out = base_recon[tile_elem_start..tile_elem_end].to_vec();

    for (stage, &gcb) in stages.iter().zip(stage_code_bytes.iter()) {
        for g in tile_start_group..tile_end_group {
            if (g - tile_start_group).is_multiple_of(256) {
                cancel.check(OP_MERGE)?;
            }
            if let Some(slot) =
                lookup_sparse_group_slot_validated(&stage.group_bitmap, &stage.popcnt_rank_512, g)
            {
                let local_start = (g - tile_start_group) * group_size;
                let local_end = (local_start + group_size).min(out.len());
                accumulate_decoded_group(&mut out[local_start..local_end], stage, slot, gcb)?;
            }
        }
    }

    Ok(out)
}

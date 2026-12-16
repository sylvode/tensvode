//! Binary shard codecs and unit tests (`t_q38_ckpt_pos` / `t_q38_ckpt_neg`) for
//! `TVCKPT17` atomic sharded quantization checkpoints (`Q38`).

use std::collections::BTreeMap;

use tensvode_core_dtype::f16_to_f32;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use super::sharded_quant_state::{
    QuantCheckpointState, QuantOptimizer8BitMoments, read_str, read_u8, read_u32, read_u64,
    write_str,
};

const TVCKPT17_SHARD_SCALES_MAGIC: &[u8; 8] = b"TVQ17SC1";
const TVCKPT17_SHARD_MOMENTS_MAGIC: &[u8; 8] = b"TVQ17MM1";
const TVCKPT17_SHARD_WEIGHTS_MAGIC: &[u8; 8] = b"TVQ17WT1";

pub(crate) type WeightsMetaDecoded = (
    u64,
    u64,
    u64,
    BTreeMap<String, String>,
    BTreeMap<String, Vec<f32>>,
);

pub(crate) fn validate_f16_scale_bits(bits: u16, name: &str, group_idx: usize) -> CoreResult<f32> {
    if bits == 0x8000 || (bits & 0x8000) != 0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "validate_f16_scale_bits",
            format!("param `{name}` group {group_idx} negative/neg-zero FP16 scale 0x{bits:04x}"),
        ));
    }
    let val = f16_to_f32(bits);
    if !val.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "validate_f16_scale_bits",
            format!("param `{name}` group {group_idx} non-finite FP16 scale 0x{bits:04x}"),
        ));
    }
    Ok(val)
}

pub(crate) fn encode_tvq17_scales_shard(
    scales: &BTreeMap<String, Vec<u16>>,
) -> CoreResult<Vec<u8>> {
    let mut buf = Vec::new();
    buf.extend_from_slice(TVCKPT17_SHARD_SCALES_MAGIC);
    buf.extend_from_slice(&(scales.len() as u32).to_le_bytes());
    for (name, vec) in scales {
        write_str(&mut buf, name)?;
        buf.extend_from_slice(&(vec.len() as u32).to_le_bytes());
        for &bits in vec {
            buf.extend_from_slice(&bits.to_le_bytes());
        }
    }
    Ok(buf)
}

pub(crate) fn decode_tvq17_scales_shard(raw: &[u8]) -> CoreResult<BTreeMap<String, Vec<u16>>> {
    if raw.len() < 12 || &raw[..8] != TVCKPT17_SHARD_SCALES_MAGIC {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "decode_tvq17_scales_shard",
            "invalid TVQ17 scales shard magic",
        ));
    }
    let mut off = 8_usize;
    let count = read_u32(raw, &mut off)? as usize;
    let mut out = BTreeMap::new();
    for _ in 0..count {
        let name = read_str(raw, &mut off)?;
        let len = read_u32(raw, &mut off)? as usize;
        let mut vec = Vec::with_capacity(len);
        for g in 0..len {
            let lo = read_u8(raw, &mut off)?;
            let hi = read_u8(raw, &mut off)?;
            let bits = u16::from_le_bytes([lo, hi]);
            let _ = validate_f16_scale_bits(bits, &name, g)?;
            vec.push(bits);
        }
        if out.insert(name, vec).is_some() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "decode_tvq17_scales_shard",
                "duplicate param in TVQ17 scales shard",
            ));
        }
    }
    if off != raw.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_tvq17_scales_shard",
            "trailing bytes in TVQ17 scales shard",
        ));
    }
    Ok(out)
}

pub(crate) fn encode_tvq17_moments_shard(
    moments: &BTreeMap<String, QuantOptimizer8BitMoments>,
) -> CoreResult<Vec<u8>> {
    let mut buf = Vec::new();
    buf.extend_from_slice(TVCKPT17_SHARD_MOMENTS_MAGIC);
    buf.extend_from_slice(&(moments.len() as u32).to_le_bytes());
    for (name, mom) in moments {
        write_str(&mut buf, name)?;
        buf.extend_from_slice(&mom.m_scale.to_bits().to_le_bytes());
        buf.extend_from_slice(&mom.v_scale.to_bits().to_le_bytes());
        buf.extend_from_slice(&(mom.m_q8.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(mom.v_q8.len() as u32).to_le_bytes());
        for &m in &mom.m_q8 {
            buf.push(m as u8);
        }
        for &v in &mom.v_q8 {
            buf.push(v as u8);
        }
    }
    Ok(buf)
}

pub(crate) fn decode_tvq17_moments_shard(
    raw: &[u8],
) -> CoreResult<BTreeMap<String, QuantOptimizer8BitMoments>> {
    if raw.len() < 12 || &raw[..8] != TVCKPT17_SHARD_MOMENTS_MAGIC {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "decode_tvq17_moments_shard",
            "invalid TVQ17 moments shard magic",
        ));
    }
    let mut off = 8_usize;
    let count = read_u32(raw, &mut off)? as usize;
    let mut out = BTreeMap::new();
    for _ in 0..count {
        let name = read_str(raw, &mut off)?;
        let m_scale = f32::from_bits(read_u32(raw, &mut off)?);
        let v_scale = f32::from_bits(read_u32(raw, &mut off)?);
        let m_len = read_u32(raw, &mut off)? as usize;
        let v_len = read_u32(raw, &mut off)? as usize;
        let mut m_q8 = Vec::with_capacity(m_len);
        for _ in 0..m_len {
            m_q8.push(read_u8(raw, &mut off)? as i8);
        }
        let mut v_q8 = Vec::with_capacity(v_len);
        for _ in 0..v_len {
            v_q8.push(read_u8(raw, &mut off)? as i8);
        }
        let mom = QuantOptimizer8BitMoments {
            m_q8,
            m_scale,
            v_q8,
            v_scale,
        };
        mom.validate(&name)?;
        if out.insert(name, mom).is_some() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "decode_tvq17_moments_shard",
                "duplicate param in TVQ17 moments shard",
            ));
        }
    }
    if off != raw.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_tvq17_moments_shard",
            "trailing bytes in TVQ17 moments shard",
        ));
    }
    Ok(out)
}

pub(crate) fn encode_tvq17_weights_meta_shard(state: &QuantCheckpointState) -> CoreResult<Vec<u8>> {
    let mut buf = Vec::new();
    buf.extend_from_slice(TVCKPT17_SHARD_WEIGHTS_MAGIC);
    buf.extend_from_slice(&state.global_step.to_le_bytes());
    buf.extend_from_slice(&state.global_data_cursor.to_le_bytes());
    buf.extend_from_slice(&state.rng_state.to_le_bytes());
    buf.extend_from_slice(&(state.frozen_base_sha256.len() as u32).to_le_bytes());
    for (seg, hex) in &state.frozen_base_sha256 {
        write_str(&mut buf, seg)?;
        write_str(&mut buf, hex)?;
    }
    buf.extend_from_slice(&(state.trainable_weights.len() as u32).to_le_bytes());
    for (name, vals) in &state.trainable_weights {
        write_str(&mut buf, name)?;
        buf.extend_from_slice(&(vals.len() as u32).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    Ok(buf)
}

pub(crate) fn decode_tvq17_weights_meta_shard(raw: &[u8]) -> CoreResult<WeightsMetaDecoded> {
    if raw.len() < 32 || &raw[..8] != TVCKPT17_SHARD_WEIGHTS_MAGIC {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "decode_tvq17_weights_meta_shard",
            "invalid TVQ17 weights/meta shard magic",
        ));
    }
    let mut off = 8_usize;
    let global_step = read_u64(raw, &mut off)?;
    let global_data_cursor = read_u64(raw, &mut off)?;
    let rng_state = read_u64(raw, &mut off)?;
    let n_frozen = read_u32(raw, &mut off)? as usize;
    let mut frozen_base_sha256 = BTreeMap::new();
    for _ in 0..n_frozen {
        let seg = read_str(raw, &mut off)?;
        let hex = read_str(raw, &mut off)?;
        if frozen_base_sha256.insert(seg, hex).is_some() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "decode_tvq17_weights_meta_shard",
                "duplicate frozen base segment in TVQ17 shard",
            ));
        }
    }
    let n_weights = read_u32(raw, &mut off)? as usize;
    let mut trainable_weights = BTreeMap::new();
    for _ in 0..n_weights {
        let name = read_str(raw, &mut off)?;
        let len = read_u32(raw, &mut off)? as usize;
        let mut vals = Vec::with_capacity(len);
        for _ in 0..len {
            let v = f32::from_bits(read_u32(raw, &mut off)?);
            if !v.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "decode_tvq17_weights_meta_shard",
                    "non-finite trainable weight in TVQ17 shard",
                ));
            }
            vals.push(v);
        }
        if trainable_weights.insert(name, vals).is_some() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "decode_tvq17_weights_meta_shard",
                "duplicate trainable weight in TVQ17 shard",
            ));
        }
    }
    if off != raw.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_tvq17_weights_meta_shard",
            "trailing bytes in TVQ17 weights/meta shard",
        ));
    }
    Ok((
        global_step,
        global_data_cursor,
        rng_state,
        frozen_base_sha256,
        trainable_weights,
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod q38_tests {
    use std::collections::BTreeMap;
    use std::fs;

    use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
    use tensvode_core_error::QuantErrorCode;

    use crate::sharded::sharded_quant_state::{
        QuantCheckpointState, QuantOptimizer8BitMoments, TVCKPT17_MAGIC, hex_lower,
        load_tvckpt17_verified, save_tvckpt17_atomic, sha256_bytes,
    };

    fn quant_step(state: &mut QuantCheckpointState, batch_x: &[f32], target: &[f32]) -> f64 {
        let w = state.trainable_weights.get_mut("blk.0.head").unwrap();
        let scales = state.fp16_group_scales.get_mut("blk.0.head").unwrap();
        let mom = state.optimizer_8bit_moments.get("blk.0.head").unwrap();
        let (mut m, mut v) = mom.dequantize_moments().unwrap();

        let mut loss = 0.0_f64;
        let mut grad = vec![0.0_f32; w.len()];
        for (g, chunk) in w.chunks(4).enumerate() {
            let s = f16_to_f32(scales[g]);
            for (j, &wi) in chunk.iter().enumerate() {
                let idx = g * 4 + j;
                let q = (wi / s).round_ties_even().clamp(-7.0, 7.0);
                let fq = q * s;
                let diff = fq * batch_x[idx] - target[idx];
                loss += f64::from(diff) * f64::from(diff);
                grad[idx] = 2.0 * diff * batch_x[idx] / (w.len() as f32);
            }
        }
        loss /= w.len() as f64;

        for i in 0..w.len() {
            m[i] = 0.9 * m[i] + 0.1 * grad[i];
            v[i] = (0.99 * v[i] + 0.01 * grad[i] * grad[i]).max(0.0);
            w[i] -= 0.05 * m[i] / (v[i].sqrt() + 1e-6);
        }
        for (g, chunk) in w.chunks(4).enumerate() {
            let max_abs = chunk.iter().fold(0.0_f32, |a, &x| a.max(x.abs()));
            scales[g] = f32_to_f16((max_abs / 7.0).max(1e-3));
        }
        let next_mom = QuantOptimizer8BitMoments::from_f32_moments(&m, &v).unwrap();
        state
            .optimizer_8bit_moments
            .insert("blk.0.head".to_owned(), next_mom);
        state.global_step += 1;
        state.global_data_cursor += batch_x.len() as u64;
        state.rng_state = state
            .rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        loss
    }

    fn sample_q38_state() -> QuantCheckpointState {
        let init_w = vec![0.42_f32, -0.31, 0.85, -0.19, 0.63, -0.74, 0.22, -0.51];
        let scales = vec![f32_to_f16(0.85 / 7.0), f32_to_f16(0.74 / 7.0)];
        let mom = QuantOptimizer8BitMoments::from_f32_moments(&[0.0; 8], &[0.0; 8]).unwrap();
        QuantCheckpointState {
            global_step: 0,
            global_data_cursor: 0,
            rng_state: 0x1234_5678_9abc_def0,
            fp16_group_scales: BTreeMap::from([("blk.0.head".to_owned(), scales)]),
            frozen_base_sha256: BTreeMap::from([(
                "blk.0.base".to_owned(),
                hex_lower(&sha256_bytes(b"frozen-base-bytes-q38")),
            )]),
            optimizer_8bit_moments: BTreeMap::from([("blk.0.head".to_owned(), mom)]),
            trainable_weights: BTreeMap::from([("blk.0.head".to_owned(), init_w)]),
        }
    }

    #[test]
    fn t_q38_ckpt_pos() {
        let dir = std::env::temp_dir().join(format!("tv_q38_pos_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let x = [1.0_f32, -0.5, 0.75, 0.25, -0.8, 0.6, 0.4, -0.9];
        let y = [0.5_f32, 0.2, 0.6, -0.1, -0.4, -0.3, 0.1, 0.4];

        let mut continuous = sample_q38_state();
        for _ in 0..3 {
            let _ = quant_step(&mut continuous, &x, &y);
        }
        let manifest = save_tvckpt17_atomic(&dir, &continuous, None).unwrap();
        assert_eq!(manifest.magic, TVCKPT17_MAGIC);
        assert_eq!(manifest.global_data_cursor, 24);
        assert_eq!(manifest.shards.len(), 3);

        let next_losses_cont: Vec<u64> = (0..4)
            .map(|_| quant_step(&mut continuous, &x, &y).to_bits())
            .collect();

        let (loaded_manifest, mut resumed) = load_tvckpt17_verified(&dir).unwrap();
        assert_eq!(loaded_manifest, manifest);
        let next_losses_resumed: Vec<u64> = (0..4)
            .map(|_| quant_step(&mut resumed, &x, &y).to_bits())
            .collect();
        assert_eq!(next_losses_cont, next_losses_resumed);
        assert_eq!(continuous, resumed);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn t_q38_ckpt_neg() {
        let dir = std::env::temp_dir().join(format!("tv_q38_neg_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        // 1. Commit generation 1 with cursor = 16.
        let mut st1 = sample_q38_state();
        st1.global_step = 2;
        st1.global_data_cursor = 16;
        let m1 = save_tvckpt17_atomic(&dir, &st1, None).unwrap();
        assert_eq!(m1.global_data_cursor, 16);

        // 2. Inject shard write failure on generation 2 (cursor = 32): MUST preserve cursor = 16!
        let mut st2 = st1.clone();
        st2.global_step = 4;
        st2.global_data_cursor = 32;
        assert!(save_tvckpt17_atomic(&dir, &st2, Some(1)).is_err());
        let (loaded_m, loaded_s) = load_tvckpt17_verified(&dir).unwrap();
        assert_eq!(loaded_m.global_data_cursor, 16);
        assert_eq!(loaded_s.global_data_cursor, 16);
        assert_eq!(loaded_s, st1);

        // 3. Reject m.len() != v.len() -> BlockGeometry (exit 52).
        let len_err = QuantOptimizer8BitMoments::from_f32_moments(&[0.1, 0.2], &[0.1]).unwrap_err();
        assert_eq!(len_err.quant_code(), Some(QuantErrorCode::BlockGeometry));
        assert_eq!(len_err.cli_exit_code(), 52);

        let mut bad_len_state = st1.clone();
        bad_len_state.optimizer_8bit_moments.insert(
            "bad".to_owned(),
            QuantOptimizer8BitMoments {
                m_q8: vec![1, 2],
                m_scale: 0.1,
                v_q8: vec![1],
                v_scale: 0.1,
            },
        );
        assert_eq!(
            save_tvckpt17_atomic(&dir, &bad_len_state, None)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::BlockGeometry)
        );

        // 4. Reject v < 0 and non-finite scales -> ScaleUnderflowOrNan (exit 53).
        let neg_v_err = QuantOptimizer8BitMoments::from_f32_moments(&[0.1], &[-0.01]).unwrap_err();
        assert_eq!(
            neg_v_err.quant_code(),
            Some(QuantErrorCode::ScaleUnderflowOrNan)
        );
        assert_eq!(neg_v_err.cli_exit_code(), 53);

        let mut neg_vq8_state = st1.clone();
        neg_vq8_state.optimizer_8bit_moments.insert(
            "neg_v".to_owned(),
            QuantOptimizer8BitMoments {
                m_q8: vec![1],
                m_scale: 0.1,
                v_q8: vec![-1],
                v_scale: 0.1,
            },
        );
        assert_eq!(
            save_tvckpt17_atomic(&dir, &neg_vq8_state, None)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::ScaleUnderflowOrNan)
        );

        let mut nan_scale_state = st1.clone();
        nan_scale_state
            .fp16_group_scales
            .insert("blk.0.head".to_owned(), vec![0x8000, 0x7e00]);
        assert_eq!(
            save_tvckpt17_atomic(&dir, &nan_scale_state, None)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::ScaleUnderflowOrNan)
        );

        // 5. Corrupt a committed shard on disk -> MerkleVerifyFailed (exit 62).
        let shard_path = dir.join(&m1.shards[0].file_name);
        let mut raw = fs::read(&shard_path).unwrap();
        raw[0] ^= 0xff;
        fs::write(&shard_path, raw).unwrap();
        let corrupt_err = load_tvckpt17_verified(&dir).unwrap_err();
        assert_eq!(
            corrupt_err.quant_code(),
            Some(QuantErrorCode::MerkleVerifyFailed)
        );
        assert_eq!(corrupt_err.cli_exit_code(), 62);
        let _ = fs::remove_dir_all(&dir);
    }
}

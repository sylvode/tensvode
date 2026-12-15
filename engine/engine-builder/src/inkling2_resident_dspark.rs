//! DSpark drafter discovery and Metal GGUF tensor upload readers for Inkling 2.

use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;
use tensvode_loader_gguf::{
    GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q8_0, GgufValue, ShardedGgufReader,
    decode_ggml_bytes_to_f32,
};
use tensvode_metal_core::{
    DsparkConfig, DsparkLayerUpload, DsparkModelUpload, MetalInkling2DsparkDrafter,
    MetalResidentInkling2Session,
};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(super) fn discover_dspark_path(model_path: &Path) -> Option<std::path::PathBuf> {
    if std::env::var("TV_INKLING2_DRAFT").ok().as_deref() == Some("0") {
        return None;
    }
    if let Ok(explicit) = std::env::var("TV_INKLING2_DRAFT_GGUF") {
        let p = std::path::PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent()?
    };
    let entries = std::fs::read_dir(dir).ok()?;
    let mut candidates: Vec<std::path::PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| {
                        let lower = n.to_ascii_lowercase();
                        lower.starts_with("dspark") && lower.ends_with(".gguf")
                    })
                    .unwrap_or(false)
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(super) fn try_load_dspark_drafter(
    model_path: &Path,
    target: &MetalResidentInkling2Session,
    target_vocab_size: usize,
    max_seq_len: usize,
) -> CoreResult<Option<MetalInkling2DsparkDrafter>> {
    let Some(draft_path) = discover_dspark_path(model_path) else {
        return Ok(None);
    };
    let reader = match ShardedGgufReader::open(&draft_path) {
        Ok(r) => r,
        Err(_) => return Ok(None),
    };
    let meta = reader.metadata();
    let arch = match meta.get("general.architecture") {
        Some(GgufValue::Str(s)) => s.as_str(),
        _ => return Ok(None),
    };
    if arch != "dflash" {
        return Ok(None);
    }
    let get_usize = |key: &str, default: usize| -> usize {
        match meta.get(key) {
            Some(GgufValue::U32(v)) => *v as usize,
            Some(GgufValue::U64(v)) => *v as usize,
            Some(GgufValue::I32(v)) if *v >= 0 => *v as usize,
            _ => default,
        }
    };
    let get_f32 = |key: &str, default: f32| -> f32 {
        match meta.get(key) {
            Some(GgufValue::F32(v)) => *v,
            Some(GgufValue::F64(v)) => *v as f32,
            _ => default,
        }
    };
    let block_count = get_usize("dflash.block_count", 3);
    let n_embd = get_usize("dflash.embedding_length", 2304);
    let n_ff = get_usize("dflash.feed_forward_length", 9216);
    let n_head = get_usize("dflash.attention.head_count", 24);
    let n_head_kv = get_usize("dflash.attention.head_count_kv", 8);
    let head_dim = get_usize("dflash.attention.key_length", 128);
    let block_size = get_usize("dflash.block_size", 8);
    let sliding_window = get_usize("dflash.attention.sliding_window", 1025);
    let rms_norm_eps = get_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    let rope_freq_base = get_f32("dflash.rope.freq_base", 1_000_000.0);
    let is_swa_layer = match meta.get("dflash.attention.sliding_window_pattern") {
        Some(GgufValue::Array(arr)) if arr.len() == block_count => arr
            .iter()
            .map(|v| matches!(v, GgufValue::Bool(true)))
            .collect(),
        _ => vec![false; block_count],
    };
    let n_target = match meta.get("dflash.target_layers") {
        Some(GgufValue::Array(arr)) => arr.len(),
        _ => 4,
    };

    let w1_loc = match reader.tensor_info("markov_w1.weight") {
        Some(loc) => loc,
        None => return Ok(None),
    };
    let markov_rank = w1_loc.dims[0];
    let vocab_size = w1_loc.dims[1].min(target_vocab_size);

    let token_embd_norm = read_f32_vec(&reader, "token_embd_norm.weight")?;
    let mask_embd = read_f32_vec(&reader, "mask_embd.weight")?;
    let output_norm = read_f32_vec(&reader, "output_norm.weight")?;
    let markov_ctx_mix = read_f32_vec(&reader, "markov_ctx_mix.weight")?;
    let markov_ctx_norm = read_f32_vec(&reader, "markov_ctx_norm.weight")?;
    let joint_proj_f16 = read_tensor_as_f16_bytes(&reader, "joint_proj.weight")?;
    let joint_proj_bias = read_f32_vec(&reader, "joint_proj.bias")?;
    let markov_w1_f16 = read_tensor_as_f16_bytes(&reader, "markov_w1.weight")?;
    let markov_w2_q8 = read_tensor_as_q8_0_bytes(&reader, "markov_w2.weight", markov_rank)?;
    let markov_w2_bias = read_f32_vec(&reader, "markov_w2.bias")?;

    let mut layers = Vec::with_capacity(block_count);
    for i in 0..block_count {
        layers.push(DsparkLayerUpload {
            ctx_mix: read_f32_vec(&reader, &format!("blk.{i}.ctx_mix.weight"))?,
            ctx_norm: read_f32_vec(&reader, &format!("blk.{i}.ctx_norm.weight"))?,
            attn_k_ctx_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_k_ctx.weight"))?,
            attn_v_ctx_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_v_ctx.weight"))?,
            attn_k_ctx_norm: read_f32_vec(&reader, &format!("blk.{i}.attn_k_ctx_norm.weight"))?,
            attn_norm: read_f32_vec(&reader, &format!("blk.{i}.attn_norm.weight"))?,
            wq_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_q.weight"))?,
            wk_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_k.weight"))?,
            wv_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_v.weight"))?,
            attn_q_norm: read_f32_vec(&reader, &format!("blk.{i}.attn_q_norm.weight"))?,
            attn_k_norm: read_f32_vec(&reader, &format!("blk.{i}.attn_k_norm.weight"))?,
            wo_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_output.weight"))?,
            ffn_norm: read_f32_vec(&reader, &format!("blk.{i}.ffn_norm.weight"))?,
            ffn_gate_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.ffn_gate.weight"))?,
            ffn_up_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.ffn_up.weight"))?,
            ffn_down_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.ffn_down.weight"))?,
        });
    }

    let upload = DsparkModelUpload {
        config: DsparkConfig {
            block_count,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            vocab_size,
            block_size,
            markov_rank,
            n_target,
            sliding_window,
            is_swa_layer,
            rms_norm_eps,
            rope_freq_base,
            max_seq_len,
        },
        token_embd_norm,
        mask_embd,
        output_norm,
        markov_ctx_mix,
        markov_ctx_norm,
        joint_proj_f16,
        joint_proj_bias,
        markov_w1_f16,
        markov_w2_q8,
        markov_w2_bias,
        layers,
    };

    let drafter =
        MetalInkling2DsparkDrafter::new(target, upload).map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "MetalInkling2DsparkDrafter init failed",
        })?;
    Ok(Some(drafter))
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[inline]
pub(super) fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let shift = (14 - new_exp) as u32;
        let m = mant | 0x0080_0000;
        let half = 1_u32 << (shift - 1);
        let rem = m & ((1_u32 << shift) - 1);
        let q = m >> shift;
        let inc = u32::from(rem > half || (rem == half && (q & 1) != 0));
        return sign | ((q + inc) as u16);
    }
    let rem = mant & 0x1FFF;
    let q = mant >> 13;
    let inc = u32::from(rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0));
    let res = (((new_exp as u32) << 10) + q + inc).min(0x7C00);
    sign | (res as u16)
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(super) fn read_tensor_as_f16_bytes(
    reader: &ShardedGgufReader,
    name: &str,
) -> CoreResult<Vec<u8>> {
    let loc = reader
        .tensor_info(name)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing required dspark tensor",
        ))?;
    let raw = reader.read_tensor_raw_bytes(name)?;
    if loc.ggml_type == GGML_TYPE_F16 {
        return Ok(raw);
    }
    if loc.ggml_type == GGML_TYPE_BF16 {
        let mut out = Vec::with_capacity(raw.len());
        for chunk in raw.chunks_exact(2) {
            let bf = u16::from_le_bytes([chunk[0], chunk[1]]);
            let f = f32::from_bits((bf as u32) << 16);
            out.extend_from_slice(&f32_to_f16_bits(f).to_le_bytes());
        }
        return Ok(out);
    }
    let mut count = 1_usize;
    for &d in &loc.dims {
        count = count
            .checked_mul(d)
            .ok_or(CoreError::InvalidLayout("tensor count overflow"))?;
    }
    let vals = decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)?;
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    Ok(out)
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(super) fn read_tensor_as_q8_0_bytes(
    reader: &ShardedGgufReader,
    name: &str,
    row_len: usize,
) -> CoreResult<Vec<u8>> {
    let loc = reader
        .tensor_info(name)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing required dspark tensor",
        ))?;
    let raw = reader.read_tensor_raw_bytes(name)?;
    if loc.ggml_type == GGML_TYPE_Q8_0 {
        return Ok(raw);
    }
    let blocks_per_row = row_len.div_ceil(32);
    let n_rows = loc.dims.get(1).copied().unwrap_or(1);
    let mut out = Vec::with_capacity(n_rows * blocks_per_row * 34);
    let mut blk_vals = [0.0_f32; 32];
    if loc.ggml_type == GGML_TYPE_BF16 {
        for r in 0..n_rows {
            let row_off = r * row_len * 2;
            for b in 0..blocks_per_row {
                let mut amax = 0.0_f32;
                for (j, slot) in blk_vals.iter_mut().enumerate() {
                    let k = b * 32 + j;
                    let v = if k < row_len {
                        let o = row_off + k * 2;
                        let bf = u16::from_le_bytes([raw[o], raw[o + 1]]);
                        f32::from_bits((bf as u32) << 16)
                    } else {
                        0.0
                    };
                    *slot = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let d = amax / 127.0_f32;
                let inv_d = if d > 0.0 { 1.0_f32 / d } else { 0.0 };
                out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                for &v in &blk_vals {
                    let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
        }
        return Ok(out);
    }
    let count = n_rows * row_len;
    let vals = decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)?;
    for r in 0..n_rows {
        let row = &vals[r * row_len..(r + 1) * row_len];
        for b in 0..blocks_per_row {
            let mut amax = 0.0_f32;
            for (j, slot) in blk_vals.iter_mut().enumerate() {
                let k = b * 32 + j;
                let v = if k < row_len { row[k] } else { 0.0 };
                *slot = v;
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let d = amax / 127.0_f32;
            let inv_d = if d > 0.0 { 1.0_f32 / d } else { 0.0 };
            out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for &v in &blk_vals {
                let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
    Ok(out)
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(super) fn read_f32_vec(reader: &ShardedGgufReader, name: &str) -> CoreResult<Vec<f32>> {
    let loc = reader
        .tensor_info(name)
        .ok_or(CoreError::ArtifactCorrupted("missing required tensor"))?;
    let mut count = 1_usize;
    for &d in &loc.dims {
        count = count
            .checked_mul(d)
            .ok_or(CoreError::InvalidLayout("tensor count overflow"))?;
    }
    let raw = reader.read_tensor_raw_bytes(name)?;
    decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(super) fn try_read_f32_vec(
    reader: &ShardedGgufReader,
    name: &str,
) -> CoreResult<Option<Vec<f32>>> {
    if reader.tensor_info(name).is_none() {
        return Ok(None);
    }
    Ok(Some(read_f32_vec(reader, name)?))
}

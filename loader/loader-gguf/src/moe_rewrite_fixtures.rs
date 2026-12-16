//! Synthetic multi-shard Qwen4-compatible GGUF v3 fixture builder for MoE rewrite
//! and surgery testing.

use std::fs;
use std::path::{Path, PathBuf};
use tensvode_core_error::{CoreError, CoreResult};

use crate::kquants::{GGML_TYPE_F32, GGML_TYPE_Q4_0};
use crate::{GgufV3Writer, GgufValue, encode_q4_0_blocks};

/// Configuration for [`build_synthetic_sharded_qwen4_gguf`].
#[derive(Clone, Debug)]
pub struct SyntheticQwen4Config {
    pub main_layers: usize,
    pub nextn_predict_layers: usize,
    pub hidden_dim: usize,
    pub expert_ffn_dim: usize,
    pub shared_ffn_dim: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub vocab_size: usize,
    pub shard_count: usize,
    pub expert_ggml_type: u32,
}

impl Default for SyntheticQwen4Config {
    fn default() -> Self {
        Self {
            main_layers: 2,
            nextn_predict_layers: 1,
            hidden_dim: 64,
            expert_ffn_dim: 32,
            shared_ffn_dim: 32,
            expert_count: 8,
            expert_used_count: 2,
            vocab_size: 16,
            shard_count: 2,
            expert_ggml_type: GGML_TYPE_Q4_0,
        }
    }
}

/// Builds a real, valid, multi-shard Qwen4-compatible GGUF v3 model directory containing
/// distinct per-expert quantized/dense slabs, shared experts, 1M context metadata, and an
/// optional sparse MTP layer (`blk.M.nextn.eh_proj.weight` + `blk.M.ffn_*_exps.weight`).
pub fn build_synthetic_sharded_qwen4_gguf(
    out_dir: &Path,
    cfg: &SyntheticQwen4Config,
) -> CoreResult<Vec<PathBuf>> {
    if cfg.main_layers == 0
        || cfg.hidden_dim == 0
        || cfg.expert_ffn_dim == 0
        || cfg.shared_ffn_dim == 0
        || cfg.expert_count == 0
        || cfg.expert_used_count == 0
        || cfg.expert_used_count > cfg.expert_count
        || cfg.shard_count == 0
    {
        return Err(CoreError::Config("invalid SyntheticQwen4Config"));
    }
    fs::create_dir_all(out_dir).map_err(|e| {
        CoreError::IoError(format!(
            "failed creating synthetic GGUF dir {}: {e}",
            out_dir.display()
        ))
    })?;

    let total_layers = cfg.main_layers + cfg.nextn_predict_layers;
    let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = Vec::new();

    // Token embeddings & output norm.
    let emb: Vec<f32> = (0..cfg.hidden_dim * cfg.vocab_size)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
        .collect();
    tensors.push((
        "token_embd.weight".to_string(),
        vec![cfg.hidden_dim, cfg.vocab_size],
        GGML_TYPE_F32,
        f32_slice_to_le(&emb),
    ));
    let out_norm = vec![1.0_f32; cfg.hidden_dim];
    tensors.push((
        "output_norm.weight".to_string(),
        vec![cfg.hidden_dim],
        GGML_TYPE_F32,
        f32_slice_to_le(&out_norm),
    ));

    for l in 0..total_layers {
        let is_mtp = l >= cfg.main_layers;
        if is_mtp {
            let eh: Vec<f32> = (0..cfg.hidden_dim * cfg.hidden_dim)
                .map(|i| ((i + l * 7) % 13) as f32 * 0.02 - 0.1)
                .collect();
            tensors.push((
                format!("blk.{l}.nextn.eh_proj.weight"),
                vec![cfg.hidden_dim, cfg.hidden_dim],
                GGML_TYPE_F32,
                f32_slice_to_le(&eh),
            ));
        }

        // Router gate [H, E] (F32, last dim == E).
        let mut router = Vec::with_capacity(cfg.hidden_dim * cfg.expert_count);
        for e in 0..cfg.expert_count {
            for h in 0..cfg.hidden_dim {
                let v =
                    ((e as f32 + 1.0) * 0.13) + ((h % 7) as f32 - 3.0) * 0.02 + (l as f32) * 0.05;
                router.push(v);
            }
        }
        tensors.push((
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![cfg.hidden_dim, cfg.expert_count],
            GGML_TYPE_F32,
            f32_slice_to_le(&router),
        ));

        // 3D routed expert slabs: gate [H, F, E], up [H, F, E], down [F, H, E].
        let gate_bytes = make_expert_3d_bytes(
            l,
            1,
            cfg.hidden_dim,
            cfg.expert_ffn_dim,
            cfg.expert_count,
            cfg.expert_ggml_type,
        )?;
        let up_bytes = make_expert_3d_bytes(
            l,
            2,
            cfg.hidden_dim,
            cfg.expert_ffn_dim,
            cfg.expert_count,
            cfg.expert_ggml_type,
        )?;
        let down_bytes = make_expert_3d_bytes(
            l,
            3,
            cfg.expert_ffn_dim,
            cfg.hidden_dim,
            cfg.expert_count,
            cfg.expert_ggml_type,
        )?;
        tensors.push((
            format!("blk.{l}.ffn_gate_exps.weight"),
            vec![cfg.hidden_dim, cfg.expert_ffn_dim, cfg.expert_count],
            cfg.expert_ggml_type,
            gate_bytes,
        ));
        tensors.push((
            format!("blk.{l}.ffn_up_exps.weight"),
            vec![cfg.hidden_dim, cfg.expert_ffn_dim, cfg.expert_count],
            cfg.expert_ggml_type,
            up_bytes,
        ));
        tensors.push((
            format!("blk.{l}.ffn_down_exps.weight"),
            vec![cfg.expert_ffn_dim, cfg.hidden_dim, cfg.expert_count],
            cfg.expert_ggml_type,
            down_bytes,
        ));

        // Shared expert branch (invariant under routed expert pruning).
        let sh_gate: Vec<f32> = (0..cfg.hidden_dim * cfg.shared_ffn_dim)
            .map(|i| (((i + l * 11) % 17) as f32 - 8.0) * 0.04)
            .collect();
        let sh_up: Vec<f32> = (0..cfg.hidden_dim * cfg.shared_ffn_dim)
            .map(|i| (((i * 3 + l * 5) % 17) as f32 - 8.0) * 0.04)
            .collect();
        let sh_down: Vec<f32> = (0..cfg.shared_ffn_dim * cfg.hidden_dim)
            .map(|i| (((i * 5 + l * 7) % 17) as f32 - 8.0) * 0.04)
            .collect();
        let sh_inp: Vec<f32> = (0..cfg.hidden_dim)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.05)
            .collect();
        tensors.push((
            format!("blk.{l}.ffn_gate_shexp.weight"),
            vec![cfg.hidden_dim, cfg.shared_ffn_dim],
            GGML_TYPE_F32,
            f32_slice_to_le(&sh_gate),
        ));
        tensors.push((
            format!("blk.{l}.ffn_up_shexp.weight"),
            vec![cfg.hidden_dim, cfg.shared_ffn_dim],
            GGML_TYPE_F32,
            f32_slice_to_le(&sh_up),
        ));
        tensors.push((
            format!("blk.{l}.ffn_down_shexp.weight"),
            vec![cfg.shared_ffn_dim, cfg.hidden_dim],
            GGML_TYPE_F32,
            f32_slice_to_le(&sh_down),
        ));
        tensors.push((
            format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            vec![cfg.hidden_dim],
            GGML_TYPE_F32,
            f32_slice_to_le(&sh_inp),
        ));
    }

    let total_tensors = tensors.len();
    let per_shard = total_tensors.div_ceil(cfg.shard_count);
    let mut shard_paths = Vec::with_capacity(cfg.shard_count);

    for split_no in 0..cfg.shard_count {
        let mut writer = GgufV3Writer::new();
        if split_no == 0 {
            writer.add_metadata(
                "general.architecture",
                GgufValue::Str("qwen4exp".to_string()),
            );
            writer.add_metadata("general.alignment", GgufValue::U32(32));
            writer.add_metadata("qwen4exp.block_count", GgufValue::U32(total_layers as u32));
            writer.add_metadata(
                "qwen4exp.embedding_length",
                GgufValue::U32(cfg.hidden_dim as u32),
            );
            writer.add_metadata("qwen4exp.attention.head_count", GgufValue::U32(4));
            writer.add_metadata("qwen4exp.attention.head_count_kv", GgufValue::U32(2));
            writer.add_metadata(
                "qwen4exp.attention.key_length",
                GgufValue::U32((cfg.hidden_dim / 4).max(1) as u32),
            );
            writer.add_metadata(
                "qwen4exp.expert_feed_forward_length",
                GgufValue::U32(cfg.expert_ffn_dim as u32),
            );
            writer.add_metadata(
                "qwen4exp.expert_count",
                GgufValue::U32(cfg.expert_count as u32),
            );
            writer.add_metadata(
                "qwen4exp.expert_used_count",
                GgufValue::U32(cfg.expert_used_count as u32),
            );
            writer.add_metadata(
                "qwen4exp.nextn_predict_layers",
                GgufValue::U32(cfg.nextn_predict_layers as u32),
            );
            // 1M context baseline metadata.
            writer.add_metadata("qwen4exp.context_length", GgufValue::U32(1_048_576));
            let vocab: Vec<GgufValue> = (0..cfg.vocab_size)
                .map(|i| GgufValue::Str(format!("tok_{i}")))
                .collect();
            writer.add_metadata("tokenizer.ggml.tokens", GgufValue::Array(vocab));
        } else {
            writer.add_metadata("general.alignment", GgufValue::U32(32));
        }
        if cfg.shard_count > 1 {
            writer.add_metadata("split.no", GgufValue::U16(split_no as u16));
            writer.add_metadata("split.count", GgufValue::U16(cfg.shard_count as u16));
            writer.add_metadata("split.tensors.count", GgufValue::I32(total_tensors as i32));
        }

        let start = split_no * per_shard;
        let end = ((split_no + 1) * per_shard).min(total_tensors);
        for (name, dims, ggml_type, raw) in &tensors[start..end] {
            writer.add_raw_tensor(name.clone(), dims.clone(), *ggml_type, raw.clone())?;
        }

        let fname = if cfg.shard_count == 1 {
            "model.gguf".to_string()
        } else {
            format!("model-{:05}-of-{:05}.gguf", split_no + 1, cfg.shard_count)
        };
        let path = out_dir.join(fname);
        fs::write(&path, writer.serialize()?).map_err(|e| {
            CoreError::IoError(format!(
                "failed writing synthetic GGUF shard {}: {e}",
                path.display()
            ))
        })?;
        shard_paths.push(path);
    }

    Ok(shard_paths)
}

fn make_expert_3d_bytes(
    layer: usize,
    salt: usize,
    dim0: usize,
    dim1: usize,
    expert_count: usize,
    ggml_type: u32,
) -> CoreResult<Vec<u8>> {
    let inner = dim0
        .checked_mul(dim1)
        .ok_or(CoreError::InvalidLayout("synthetic expert inner overflow"))?;
    let mut all = Vec::new();
    for e in 0..expert_count {
        let vals: Vec<f32> = (0..inner)
            .map(|i| {
                // Distinct deterministic non-zero pattern per (layer, salt, expert_id, i)
                let code = ((i * 7 + e * 31 + layer * 13 + salt * 5) % 15) as f32 - 7.0;
                (code * 0.125) + ((e as f32 + 1.0) * 0.03)
            })
            .collect();
        match ggml_type {
            GGML_TYPE_F32 => all.extend_from_slice(&f32_slice_to_le(&vals)),
            GGML_TYPE_Q4_0 => all.extend_from_slice(&encode_q4_0_blocks(&vals)?),
            _ => {
                return Err(CoreError::Unsupported(
                    "synthetic Qwen4 builder supports F32 and Q4_0 expert tensors",
                ));
            }
        }
    }
    Ok(all)
}

fn f32_slice_to_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

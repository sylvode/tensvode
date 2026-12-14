//! Zero-FP32-inflation direct GGUF K-Quant CUDA resident loader for `EngineBuilder::build_from_gguf_file`.
//!
//! Reads raw GGML quantized tensors (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `F16`, `BF16`, `F32`)
//! straight from `ShardedGgufReader` into NVIDIA GPU VRAM via `CudaBackendHandle::create_gguf_resident_session`,
//! avoiding 28–56 GB FP32 host memory inflation on 7B–14B+ dense GGUF models.

use std::sync::Arc;
use tensvode_backend_core::{ComputeBackend, ResidentDecodeSession};
use tensvode_core_error::CoreResult;
use tensvode_loader_gguf::{GgufModelHyperparams, ShardedGgufReader};

pub(crate) type DirectCudaGgufSession = (Arc<dyn ComputeBackend>, Box<dyn ResidentDecodeSession>);

#[cfg(feature = "cuda")]
pub(crate) fn try_build_direct_cuda_gguf_session(
    reader: &ShardedGgufReader,
    hp: &GgufModelHyperparams,
    vocab_size: usize,
) -> CoreResult<Option<DirectCudaGgufSession>> {
    use tensvode_cuda_core::{
        CudaBackendHandle, CudaCoreGgufLayerRef, CudaCoreGgufMatrixRef, CudaCoreGgufResidentSpec,
        ggml_cuda_block_layout,
    };

    if matches!(
        std::env::var("TV_CUDA_DIRECT_GGUF")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    ) {
        return Ok(None);
    }
    // Let TV_CUDA_TP>1 or explicit TV_CUDA_QUANT overrides take the multi-GPU / FP8 / NVFP4 path when requested.
    if std::env::var("TV_CUDA_TP")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .is_some_and(|tp| tp > 1)
    {
        return Ok(None);
    }

    let handle = CudaBackendHandle::new_sm80();
    if handle.live_driver_and_ctx().is_none() {
        return Ok(None);
    }

    let h = hp.embedding_length;
    let q_dim = hp.head_count * hp.head_dim;
    let kv_dim = hp.head_count_kv * hp.head_dim;
    let ffn = hp.feed_forward_length;

    let read_mat =
        |name: &str, in_dim: usize, out_dim: usize| -> Option<(u32, usize, usize, Vec<u8>)> {
            let info = reader.tensor_info(name)?;
            let (be, bb) = ggml_cuda_block_layout(info.ggml_type)?;
            if in_dim == 0 || in_dim % be != 0 {
                return None;
            }
            let expected = out_dim.checked_mul((in_dim / be).checked_mul(bb)?)?;
            let raw = reader.read_tensor_raw_bytes(name).ok()?;
            if raw.len() != expected {
                return None;
            }
            Some((info.ggml_type, in_dim, out_dim, raw))
        };

    let Some(embed_owned) = read_mat("token_embd.weight", h, vocab_size) else {
        return Ok(None);
    };
    let final_norm = match reader.read_tensor_f32("output_norm.weight") {
        Ok(v) if v.len() == h => v,
        _ => return Ok(None),
    };
    let lm_head_owned = if reader.tensor_info("output.weight").is_some() {
        match read_mat("output.weight", h, vocab_size) {
            Some(m) => Some(m),
            None => return Ok(None),
        }
    } else {
        None
    };

    struct OwnedLayer {
        attn_norm: Vec<f32>,
        q_w: (u32, usize, usize, Vec<u8>),
        k_w: (u32, usize, usize, Vec<u8>),
        v_w: (u32, usize, usize, Vec<u8>),
        o_w: (u32, usize, usize, Vec<u8>),
        q_bias: Option<Vec<f32>>,
        k_bias: Option<Vec<f32>>,
        v_bias: Option<Vec<f32>>,
        ffn_norm: Vec<f32>,
        gate_w: (u32, usize, usize, Vec<u8>),
        up_w: (u32, usize, usize, Vec<u8>),
        down_w: (u32, usize, usize, Vec<u8>),
    }

    let mut owned_layers = Vec::with_capacity(hp.block_count);
    for idx in 0..hp.block_count {
        let p = format!("blk.{idx}");
        // Skip direct path if QK-norm tensors are present (requires QK-norm kernel).
        if reader
            .tensor_info(&format!("{p}.attn_q_norm.weight"))
            .is_some()
        {
            return Ok(None);
        }
        let attn_norm = match reader.read_tensor_f32(&format!("{p}.attn_norm.weight")) {
            Ok(v) if v.len() == h => v,
            _ => return Ok(None),
        };
        let ffn_norm = match reader.read_tensor_f32(&format!("{p}.ffn_norm.weight")) {
            Ok(v) if v.len() == h => v,
            _ => return Ok(None),
        };
        let (Some(q_w), Some(k_w), Some(v_w), Some(o_w), Some(gate_w), Some(up_w), Some(down_w)) = (
            read_mat(&format!("{p}.attn_q.weight"), h, q_dim),
            read_mat(&format!("{p}.attn_k.weight"), h, kv_dim),
            read_mat(&format!("{p}.attn_v.weight"), h, kv_dim),
            read_mat(&format!("{p}.attn_output.weight"), q_dim, h),
            read_mat(&format!("{p}.ffn_gate.weight"), h, ffn),
            read_mat(&format!("{p}.ffn_up.weight"), h, ffn),
            read_mat(&format!("{p}.ffn_down.weight"), ffn, h),
        ) else {
            return Ok(None);
        };
        let q_bias = reader
            .tensor_info(&format!("{p}.attn_q.bias"))
            .and_then(|_| reader.read_tensor_f32(&format!("{p}.attn_q.bias")).ok())
            .filter(|v| v.len() == q_dim);
        let k_bias = reader
            .tensor_info(&format!("{p}.attn_k.bias"))
            .and_then(|_| reader.read_tensor_f32(&format!("{p}.attn_k.bias")).ok())
            .filter(|v| v.len() == kv_dim);
        let v_bias = reader
            .tensor_info(&format!("{p}.attn_v.bias"))
            .and_then(|_| reader.read_tensor_f32(&format!("{p}.attn_v.bias")).ok())
            .filter(|v| v.len() == kv_dim);
        owned_layers.push(OwnedLayer {
            attn_norm,
            q_w,
            k_w,
            v_w,
            o_w,
            q_bias,
            k_bias,
            v_bias,
            ffn_norm,
            gate_w,
            up_w,
            down_w,
        });
    }

    fn to_ref(m: &(u32, usize, usize, Vec<u8>)) -> CudaCoreGgufMatrixRef<'_> {
        CudaCoreGgufMatrixRef {
            ggml_type: m.0,
            in_dim: m.1,
            out_dim: m.2,
            raw_bytes: &m.3,
        }
    }
    let layer_refs: Vec<CudaCoreGgufLayerRef<'_>> = owned_layers
        .iter()
        .map(|l| CudaCoreGgufLayerRef {
            attn_norm: &l.attn_norm,
            q_w: to_ref(&l.q_w),
            k_w: to_ref(&l.k_w),
            v_w: to_ref(&l.v_w),
            o_w: to_ref(&l.o_w),
            q_bias: l.q_bias.as_deref(),
            k_bias: l.k_bias.as_deref(),
            v_bias: l.v_bias.as_deref(),
            ffn_norm: &l.ffn_norm,
            gate_w: to_ref(&l.gate_w),
            up_w: to_ref(&l.up_w),
            down_w: to_ref(&l.down_w),
        })
        .collect();
    let max_seq_len = std::env::var("TV_MAX_SEQ_LEN")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or((hp.context_length as usize).clamp(512, 8192));
    let spec = CudaCoreGgufResidentSpec {
        vocab_size,
        hidden_dim: h,
        num_layers: hp.block_count,
        num_q_heads: hp.head_count,
        num_kv_heads: hp.head_count_kv,
        head_dim: hp.head_dim,
        ffn_dim: ffn,
        max_seq_len,
        rms_eps: hp.rms_norm_eps,
        rope_theta: hp.rope_freq_base,
    };
    let emb_ref = to_ref(&embed_owned);
    let lm_ref = lm_head_owned.as_ref().map_or(emb_ref, to_ref);
    match handle.create_gguf_resident_session(spec, emb_ref, &layer_refs, &final_norm, lm_ref)? {
        Some(sess) => Ok(Some((Arc::new(handle), sess))),
        None => Ok(None),
    }
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn try_build_direct_cuda_gguf_session(
    _reader: &ShardedGgufReader,
    _hp: &GgufModelHyperparams,
    _vocab_size: usize,
) -> CoreResult<Option<DirectCudaGgufSession>> {
    Ok(None)
}

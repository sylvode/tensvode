//! Low-memory streaming GGUF -> TVQPACK v5 converter and streaming Merkle-verified TVQPACK v5
//! file decoder for `Inkling-2` (`128E` peak RAM ~18 GiB instead of ~103 GiB unpacked FP32).

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use serde_json::json;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{
    Inkling2LoopMetadata, ShardedGgufReader, decode_ggml_bytes_to_f32, ggml_tensor_byte_len,
};
use tensvode_loader_manifest::sha2::{Sha256Stream, hex_lower};
use tensvode_model_head::{JevMoRDecisionHead, ZeroInitGatedWritebackModule};
use tensvode_model_ir::{HeadBundle, HeadTensorEntry, sha256_hex};

use crate::inkling2_fused_decode::{
    Inkling2CausalGlobalParams, Inkling2CausalLayerParams, Inkling2LoopControllerParams,
    Inkling2LoopLayerParams,
};
use crate::inkling2_fused_tvqpack::{INKLING2_FUSED_PAYLOAD_MAGIC, INKLING2_FUSED_TVQPACK_SCHEMA};
use crate::inkling2_group_quant::{
    Inkling2ExpertQuantFormat, Inkling2PackedExpertSlab, f16_to_f32,
};
use crate::inkling2_hf_causal_load::{
    decode_causal_global_params, decode_causal_layer_params, encode_causal_global_params,
    encode_causal_layer_params,
};
use crate::inkling2_native_bridge::{
    INKLING2_CONTEXT_BASELINE_1M, Inkling2SourceFormat, Inkling2TopologySpec, Inkling2WorkingLayer,
    Inkling2WorkingWeights,
};

/// Summary returned by [`export_gguf_to_fused_tvqpack_v5`].
#[derive(Clone, Debug)]
pub struct Inkling2GgufToTvqpackReport {
    pub payload_sha256: String,
    pub payload_bytes: u64,
    pub merkle_pages: usize,
    pub quant_codec: String,
    pub sample_expert_rms: f64,
    pub sample_expert_rmse_after: f64,
    pub sample_expert_rmse_old_1scalar_2bit: f64,
}

fn read_gguf_f32(reader: &ShardedGgufReader, name: &str) -> CoreResult<Vec<f32>> {
    let loc = reader
        .tensor_info(name)
        .ok_or(CoreError::ArtifactCorrupted(
            "required tensor missing in inkling2_loop GGUF",
        ))?;
    let mut count = 1_usize;
    for &d in &loc.dims {
        count = count
            .checked_mul(d)
            .ok_or(CoreError::InvalidLayout("GGUF tensor element overflow"))?;
    }
    let raw = reader.read_tensor_raw_bytes(name)?;
    decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)
}

fn try_read_gguf_f32(reader: &ShardedGgufReader, name: &str) -> CoreResult<Option<Vec<f32>>> {
    if reader.tensor_info(name).is_none() {
        return Ok(None);
    }
    Ok(Some(read_gguf_f32(reader, name)?))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn decode_gguf_moe_to_slab(
    reader: &ShardedGgufReader,
    weight_name: &str,
    scale_name: &str,
    n_exp: usize,
    rows: usize,
    cols: usize,
    format: Inkling2ExpertQuantFormat,
    n_threads: usize,
) -> CoreResult<(Inkling2PackedExpertSlab, Option<(f64, f64, f64)>)> {
    let loc = reader
        .tensor_info(weight_name)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing MoE expert tensor in inkling2_loop GGUF",
        ))?;
    let scales = try_read_gguf_f32(reader, scale_name)?.unwrap_or_else(|| vec![1.0_f32; n_exp]);
    let raw = reader.read_tensor_raw_bytes(weight_name)?;
    let each_elems = rows * cols;
    let exp_bytes = ggml_tensor_byte_len(loc.ggml_type, each_elems)?;
    if raw.len() < n_exp * exp_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "truncated MoE expert tensor in inkling2_loop GGUF",
        ));
    }

    // Decode all experts for THIS SINGLE LAYER in parallel (~2.5 GiB temporary), pack into
    // compact group-32 slab, then immediately drop FP32 buffers.
    let workers = n_threads.clamp(1, 12).min(n_exp.max(1));
    let chunk = n_exp.div_ceil(workers);
    let mut experts: Vec<CoreResult<Vec<f32>>> = (0..n_exp)
        .map(|_| Err(CoreError::ArtifactCorrupted("uninitialized")))
        .collect();
    std::thread::scope(|s| {
        for (c_idx, out_ch) in experts.chunks_mut(chunk).enumerate() {
            let start_e = c_idx * chunk;
            let raw_ref = &raw;
            let sc_ref = &scales;
            let gtype = loc.ggml_type;
            s.spawn(move || {
                for (off, slot) in out_ch.iter_mut().enumerate() {
                    let e = start_e + off;
                    let slice = &raw_ref[e * exp_bytes..(e + 1) * exp_bytes];
                    let res = decode_ggml_bytes_to_f32(gtype, slice, each_elems).map(|mut v| {
                        let sc = sc_ref.get(e).copied().unwrap_or(1.0_f32);
                        if (sc - 1.0_f32).abs() > 1e-12 {
                            for x in &mut v {
                                *x *= sc;
                            }
                        }
                        v
                    });
                    *slot = res;
                }
            });
        }
    });
    let mut fp32_exps = Vec::with_capacity(n_exp);
    for r in experts {
        fp32_exps.push(r?);
    }

    let slab =
        Inkling2PackedExpertSlab::pack_from_f32_experts(&fp32_exps, rows, cols, format, n_threads)?;

    // Compute exact quantization fidelity telemetry on expert 0 of this layer.
    let stats = fp32_exps.first().map(|ref_w| {
        let n = ref_w.len() as f64;
        let rms = (ref_w
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / n)
            .sqrt();
        let amax = ref_w.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
        let sc1 = if amax > 0.0 { amax / 1.5 } else { 1.0 };
        let mse_old: f64 = ref_w
            .iter()
            .map(|&v| {
                let q = (v / sc1).clamp(-1.5, 1.5);
                let lv = if q < -1.0 {
                    -1.5
                } else if q < 0.0 {
                    -0.5
                } else if q < 1.0 {
                    0.5
                } else {
                    1.5
                };
                let d = f64::from(v - lv * sc1);
                d * d
            })
            .sum::<f64>()
            / n;
        let deq = crate::inkling2_group_quant::dequantize_group32_symmetric(
            &slab.packed[..slab.expert_packed_bytes],
            &slab.scales_f16[..slab.expert_groups],
            ref_w.len(),
            format,
        );
        let mse_new: f64 = ref_w
            .iter()
            .zip(deq.iter())
            .map(|(&a, &b)| {
                let d = f64::from(a - b);
                d * d
            })
            .sum::<f64>()
            / n;
        (rms, mse_new.sqrt(), mse_old.sqrt())
    });

    Ok((slab, stats))
}

/// Streams a real `inkling2_loop` GGUF directly into a standalone Merkle-verified TVQPACK v5
/// package layer-by-layer (`< 5 GiB` peak host RAM for full 128E `Inkling-2-Mini`).
pub fn export_gguf_to_fused_tvqpack_v5(
    gguf_path: &Path,
    tokenizer_json_path: Option<&Path>,
    out_dir: &Path,
    format: Inkling2ExpertQuantFormat,
    jev_bundle: Option<&HeadBundle>,
) -> CoreResult<Inkling2GgufToTvqpackReport> {
    let reader = ShardedGgufReader::open(gguf_path)?;
    let meta = Inkling2LoopMetadata::from_metadata(reader.metadata())?;
    let h = meta.embedding_length;
    let n_layers = meta.block_count;
    let n_exp = meta.expert_count;
    let inter = meta.expert_feed_forward_length;

    let spec = Inkling2TopologySpec {
        model_type: "inkling2_loop".to_string(),
        hidden_size: h,
        num_hidden_layers: n_layers,
        loop_start: meta.loop_start,
        loop_end: meta.loop_end,
        num_passes: meta.loop_count,
        gate_rank: meta.loop_gate_rank,
        is_varloop: meta.loop_varying,
        num_attention_heads: meta.head_count.first().copied().unwrap_or(24),
        num_key_value_heads: meta.head_count_kv.first().copied().unwrap_or(8),
        head_dim: meta.key_length,
        n_routed_experts: n_exp,
        num_experts_per_tok: meta.expert_used_count,
        intermediate_size: inter,
        route_scale: meta.expert_weights_scale,
        vocab_size: meta.vocab_size,
        unpadded_vocab_size: meta.vocab_size_unpadded,
        rms_norm_eps: meta.rms_norm_eps,
        sliding_window_size: meta.sliding_window,
        attn_res_block_size: meta.attn_res_block_size,
        sconv_kernel_size: meta.shortconv_l_cache,
        vision_num_layers: None,
        vision_hidden_size: None,
        context_baseline_tokens: (meta.context_length as u64).max(INKLING2_CONTEXT_BASELINE_1M),
    };
    spec.validate()?;

    std::fs::create_dir_all(out_dir)
        .map_err(|e| CoreError::IoError(format!("create {}: {e}", out_dir.display())))?;
    let payload_path = out_dir.join("payload.tvq");
    let mut w = BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(&payload_path)
            .map_err(|e| CoreError::IoError(format!("create {}: {e}", payload_path.display())))?,
    );

    let spec_json = serde_json::to_vec(&spec)
        .map_err(|_| CoreError::Config("failed serializing Inkling2TopologySpec"))?;
    w_all(&mut w, INKLING2_FUSED_PAYLOAD_MAGIC)?;
    w_u32(&mut w, 5)?;
    w_bytes(&mut w, &spec_json)?;

    let embed_tokens = read_gguf_f32(&reader, "token_embd.weight")?;
    w_f32_slice(&mut w, &embed_tokens)?;
    drop(embed_tokens);

    let final_norm = read_gguf_f32(&reader, "output_norm.weight")?;
    w_f32_slice(&mut w, &final_norm)?;
    drop(final_norm);

    let lm_head = read_gguf_f32(&reader, "output.weight")?;
    w_f32_slice(&mut w, &lm_head)?;
    drop(lm_head);

    let embed_norm = read_gguf_f32(&reader, "token_embd_norm.weight")?;
    let output_res_query = read_gguf_f32(&reader, "output_res_query.weight")?;
    let mut loop_layers = Vec::with_capacity(meta.loop_end - meta.loop_start);
    for ip in meta.loop_start..meta.loop_end {
        let msg_query = read_gguf_f32(&reader, &format!("blk.{ip}.loop_msg_query.weight"))?;
        let mut ctrls_v = Vec::with_capacity(4);
        for cname in ["q", "k", "v", "ffn"] {
            let ctrl_down =
                read_gguf_f32(&reader, &format!("blk.{ip}.loop_{cname}_ctrl_down.weight"))?;
            let ctrl_gain =
                read_gguf_f32(&reader, &format!("blk.{ip}.loop_{cname}_ctrl_gain.weight"))?;
            let ctrl_forget = read_gguf_f32(
                &reader,
                &format!("blk.{ip}.loop_{cname}_ctrl_forget.weight"),
            )?;
            let rank = ctrl_down.len() / (2 * h).max(1);
            ctrls_v.push(Inkling2LoopControllerParams {
                rank,
                ctrl_down,
                ctrl_gain,
                ctrl_forget,
            });
        }
        let ctrls: [Inkling2LoopControllerParams; 4] = ctrls_v
            .try_into()
            .map_err(|_| CoreError::InvalidLayout("expected 4 GGUF loop controllers"))?;
        loop_layers.push(Inkling2LoopLayerParams { msg_query, ctrls });
    }
    let causal_global = Inkling2CausalGlobalParams {
        embed_norm,
        output_res_query,
        loop_layers,
        qk_clip: meta.qk_clip,
        relative_length: meta.relative_length,
        relative_clip: meta.relative_clip,
        log_scale_floor: meta.log_scale_floor,
        log_scale_alpha: meta.log_scale_alpha,
        situ_beta: meta.situ_beta,
        situ_linear_beta: meta.situ_linear_beta,
        final_logit_softcapping: meta.final_logit_softcapping,
    };
    let mut cg_buf = Vec::new();
    encode_causal_global_params(&mut cg_buf, &causal_global);
    w_all(&mut w, &cg_buf)?;
    drop(cg_buf);
    drop(causal_global);

    w_u32(&mut w, n_layers as u32)?;
    let n_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let mut sample_stats = (0.0_f64, 0.0_f64, 0.0_f64);

    for l in 0..n_layers {
        let is_swa = meta.sliding_window_pattern.get(l).copied().unwrap_or(true);
        let p = format!("blk.{l}");
        let attn_q_inp_norm = if !is_swa {
            Some(read_gguf_f32(
                &reader,
                &format!("{p}.attn_q_inp_norm.weight"),
            )?)
        } else {
            None
        };
        let attn_k_inp_norm = if !is_swa {
            Some(read_gguf_f32(
                &reader,
                &format!("{p}.attn_k_inp_norm.weight"),
            )?)
        } else {
            None
        };
        let attn_v_inp_norm = if !is_swa {
            Some(read_gguf_f32(
                &reader,
                &format!("{p}.attn_v_inp_norm.weight"),
            )?)
        } else {
            None
        };
        let attn_norm = if is_swa {
            read_gguf_f32(&reader, &format!("{p}.attn_norm.weight"))?
        } else {
            attn_q_inp_norm.clone().unwrap_or_else(|| vec![1.0_f32; h])
        };
        let mlp_norm = read_gguf_f32(&reader, &format!("{p}.ffn_norm.weight"))?;
        let wq_du = read_gguf_f32(&reader, &format!("{p}.attn_q.weight"))?;
        let wk_dv = read_gguf_f32(&reader, &format!("{p}.attn_k.weight"))?;
        let wv_dv = read_gguf_f32(&reader, &format!("{p}.attn_v.weight"))?;
        let wo_ud = read_gguf_f32(&reader, &format!("{p}.attn_output.weight"))?;
        let router_weight = read_gguf_f32(&reader, &format!("{p}.ffn_gate_inp.weight"))?;
        let router_bias = try_read_gguf_f32(&reader, &format!("{p}.exp_probs_b.bias"))?
            .unwrap_or_else(|| vec![0.0_f32; n_exp]);

        let (slab_w13, st13) = decode_gguf_moe_to_slab(
            &reader,
            &format!("{p}.ffn_gate_up_exps.weight"),
            &format!("{p}.ffn_gate_up_exps.scale"),
            n_exp,
            2 * inter,
            h,
            format,
            n_threads,
        )?;
        if l == 0
            && let Some(st) = st13
        {
            sample_stats = st;
        }
        let (slab_w2, _) = decode_gguf_moe_to_slab(
            &reader,
            &format!("{p}.ffn_down_exps.weight"),
            &format!("{p}.ffn_down_exps.scale"),
            n_exp,
            h,
            inter,
            format,
            n_threads,
        )?;

        let attn_rel_bias = read_gguf_f32(&reader, &format!("{p}.attn_rel_bias.weight"))?;
        let rel_extent = attn_rel_bias.len() / meta.relative_length.max(1);
        let causal = Inkling2CausalLayerParams {
            is_swa,
            rel_extent,
            attn_res_query: if l > 0 {
                Some(read_gguf_f32(
                    &reader,
                    &format!("{p}.attn_res_query.weight"),
                )?)
            } else {
                None
            },
            ffn_res_query: read_gguf_f32(&reader, &format!("{p}.ffn_res_query.weight"))?,
            attn_q_inp_norm,
            attn_k_inp_norm,
            attn_v_inp_norm,
            attn_k_conv: read_gguf_f32(&reader, &format!("{p}.attn_k_conv.weight"))?,
            attn_v_conv: read_gguf_f32(&reader, &format!("{p}.attn_v_conv.weight"))?,
            attn_k_conv_proj: if !is_swa {
                Some(read_gguf_f32(
                    &reader,
                    &format!("{p}.attn_k_conv_proj.weight"),
                )?)
            } else {
                None
            },
            attn_v_conv_proj: if !is_swa {
                Some(read_gguf_f32(
                    &reader,
                    &format!("{p}.attn_v_conv_proj.weight"),
                )?)
            } else {
                None
            },
            attn_post_conv: read_gguf_f32(&reader, &format!("{p}.attn_post_conv.weight"))?,
            ffn_post_conv: read_gguf_f32(&reader, &format!("{p}.ffn_post_conv.weight"))?,
            attn_sink_proj: read_gguf_f32(&reader, &format!("{p}.attn_sink_proj.weight"))?,
            attn_gate_proj: Some(read_gguf_f32(&reader, &format!("{p}.attn_gate.weight"))?),
            attn_rel_proj: Some(read_gguf_f32(&reader, &format!("{p}.attn_rel.weight"))?),
            attn_q_clip: read_gguf_f32(&reader, &format!("{p}.attn_q_clip.weight"))?,
            attn_rel_clip: read_gguf_f32(&reader, &format!("{p}.attn_rel_clip.weight"))?,
            attn_rel_bias,
        };

        w_u32(&mut w, l as u32)?;
        w_all(&mut w, &[u8::from(spec.is_loop_core_layer(l))])?;
        w_f32_slice(&mut w, &attn_norm)?;
        w_f32_slice(&mut w, &mlp_norm)?;
        w_f32_slice(&mut w, &wq_du)?;
        w_f32_slice(&mut w, &wk_dv)?;
        w_f32_slice(&mut w, &wv_dv)?;
        w_f32_slice(&mut w, &wo_ud)?;
        w_f32_slice(&mut w, &router_weight)?;
        w_f32_slice(&mut w, &router_bias)?;
        write_slab_v5(&mut w, &slab_w13)?;
        write_slab_v5(&mut w, &slab_w2)?;
        let mut cp_buf = Vec::new();
        encode_causal_layer_params(&mut cp_buf, &causal);
        w_all(&mut w, &cp_buf)?;
    }

    let mut jev_head_sha256: Option<String> = None;
    let mut writeback_enabled = false;
    let mut wb_site = None;
    let mut wb_alpha = None;
    if let Some(bundle) = jev_bundle {
        let head = JevMoRDecisionHead::from_head_bundle(bundle)?;
        head.validate()?;
        if let Some(wb) = ZeroInitGatedWritebackModule::from_head_bundle(bundle)? {
            wb.validate()?;
            writeback_enabled = true;
            wb_site = Some(wb.site_id.clone());
            wb_alpha = Some(wb.gate_alpha);
        }
        jev_head_sha256 = Some(bundle.content_sha256());
        w_all(&mut w, &[1])?;
        write_head_bundle(&mut w, bundle)?;
    } else {
        w_all(&mut w, &[0])?;
    }
    w.flush()
        .map_err(|e| CoreError::IoError(format!("flush payload.tvq: {e}")))?;
    drop(w);

    // Stream-hash payload.tvq in 16 KiB Merkle chunks.
    let (payload_sha256, payload_bytes, pages) = hash_payload_file_merkle(&payload_path)?;
    let merkle_bytes = serde_json::to_vec(&pages)
        .map_err(|_| CoreError::Config("failed serializing merkle.mrkl"))?;
    let merkle_root_sha256 = sha256_hex(&merkle_bytes);
    std::fs::write(out_dir.join("merkle.mrkl"), &merkle_bytes)
        .map_err(|e| CoreError::IoError(format!("write merkle.mrkl: {e}")))?;

    let tokenizer_sha256 = if let Some(tp) = tokenizer_json_path {
        let tb = std::fs::read(tp)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", tp.display())))?;
        let sha = sha256_hex(&tb);
        std::fs::write(out_dir.join("tokenizer.json"), &tb)
            .map_err(|e| CoreError::IoError(format!("write tokenizer.json: {e}")))?;
        Some(sha)
    } else {
        None
    };

    let base_sha256 = sha256_hex(format!("gguf:{}:{h}", gguf_path.display()).as_bytes());
    let manifest = json!({
        "schema": INKLING2_FUSED_TVQPACK_SCHEMA,
        "model_type": spec.model_type,
        "base_sha256": base_sha256,
        "context_baseline_tokens": spec.context_baseline_tokens,
        "payload_sha256": payload_sha256,
        "merkle_root_sha256": merkle_root_sha256,
        "quant_codec": format.codec_name(),
        "expert_group_size": 32,
        "expert_bits": format.bits(),
        "unpadded_vocab_size": spec.effective_unpadded_vocab(),
        "jev_head_sha256": jev_head_sha256,
        "jev_head_source": if jev_head_sha256.is_some() { "embedded" } else { "none" },
        "writeback_enabled": writeback_enabled,
        "writeback_layer": wb_site.as_ref().map(|s| s.layer),
        "writeback_pass": wb_site.as_ref().map(|s| s.pass),
        "writeback_gate_alpha": wb_alpha,
        "tokenizer_sha256": tokenizer_sha256,
    });
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|_| CoreError::Config("failed serializing quant.manifest.json"))?;
    std::fs::write(out_dir.join("quant.manifest.json"), &manifest_bytes)
        .map_err(|e| CoreError::IoError(format!("write quant.manifest.json: {e}")))?;

    Ok(Inkling2GgufToTvqpackReport {
        payload_sha256,
        payload_bytes,
        merkle_pages: pages.len(),
        quant_codec: format.codec_name().to_string(),
        sample_expert_rms: sample_stats.0,
        sample_expert_rmse_after: sample_stats.1,
        sample_expert_rmse_old_1scalar_2bit: sample_stats.2,
    })
}

/// Verifies `payload.tvq` SHA-256 and 16 KiB Merkle pages via streaming I/O (zero full-file RAM
/// copy) and decodes TVQPACK v5 directly into compact packed expert slabs.
pub(crate) fn stream_verify_and_decode_v5_file(
    payload_path: &Path,
    expected_payload_sha: &str,
    expected_pages: &[String],
    base_sha256: &str,
) -> CoreResult<(Inkling2WorkingWeights, Option<HeadBundle>, usize)> {
    let (actual_sha, total_bytes, actual_pages) = hash_payload_file_merkle(payload_path)?;
    if actual_sha != expected_payload_sha {
        return Err(CoreError::ArtifactVerify(
            "Inkling2 TVQPACK payload_sha256 mismatch",
        ));
    }
    if actual_pages != expected_pages {
        return Err(CoreError::ArtifactVerify(
            "Inkling2 TVQPACK Merkle 16 KiB page digest mismatch",
        ));
    }

    let mut r = BufReader::with_capacity(
        4 * 1024 * 1024,
        File::open(payload_path)
            .map_err(|e| CoreError::IoError(format!("open {}: {e}", payload_path.display())))?,
    );
    let mut magic = [0_u8; 8];
    r_exact(&mut r, &mut magic)?;
    if &magic != INKLING2_FUSED_PAYLOAD_MAGIC {
        return Err(CoreError::ArtifactCorrupted(
            "invalid Inkling2 TVQPACK payload magic",
        ));
    }
    let ver = r_u32(&mut r)?;
    if ver != 5 {
        return Err(CoreError::Unsupported(
            "streaming decoder requires TVQPACK v5 payload",
        ));
    }
    let spec_bytes = r_bytes(&mut r)?;
    let spec: Inkling2TopologySpec = serde_json::from_slice(&spec_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("corrupted Inkling2TopologySpec"))?;
    spec.validate()?;

    let embed_tokens = r_f32_vec(&mut r)?;
    let final_norm = r_f32_vec(&mut r)?;
    let lm_head = r_f32_vec(&mut r)?;
    let causal_global = r_causal_global(&mut r)?;
    let num_layers = r_u32(&mut r)? as usize;

    let mut layers = Vec::with_capacity(num_layers);
    for _ in 0..num_layers {
        let layer_idx = r_u32(&mut r)? as usize;
        let in_loop_core = r_u8(&mut r)? != 0;
        let attn_norm = r_f32_vec(&mut r)?;
        let mlp_norm = r_f32_vec(&mut r)?;
        let wq_du = r_f32_vec(&mut r)?;
        let wk_dv = r_f32_vec(&mut r)?;
        let wv_dv = r_f32_vec(&mut r)?;
        let wo_ud = r_f32_vec(&mut r)?;
        let router_weight = r_f32_vec(&mut r)?;
        let router_bias = r_f32_vec(&mut r)?;
        let s13 = r_slab_v5(&mut r)?;
        let s2 = r_slab_v5(&mut r)?;
        let causal = r_causal_layer(&mut r)?;
        layers.push(Inkling2WorkingLayer {
            layer_idx,
            in_loop_core,
            attn_norm,
            mlp_norm,
            wq_du,
            wk_dv,
            wv_dv,
            wo_ud,
            router_weight,
            router_bias,
            experts_w13: Vec::new(),
            experts_w2: Vec::new(),
            packed_w13: Some(s13),
            packed_w2: Some(s2),
            causal,
        });
    }

    let has_bundle = r_u8(&mut r)? != 0;
    let bundle = if has_bundle {
        Some(r_head_bundle(&mut r)?)
    } else {
        None
    };

    let weights = Inkling2WorkingWeights {
        spec,
        source_format: Inkling2SourceFormat::CompactNativeTopology,
        base_sha256: base_sha256.to_string(),
        tokenizer_json_bytes: None,
        embed_tokens,
        final_norm,
        lm_head,
        layers,
        causal_global,
    };
    Ok((weights, bundle, total_bytes as usize))
}

/// Peeks the payload version integer (`bytes 8..12`) of `payload.tvq`.
pub(crate) fn peek_payload_version(path: &Path) -> CoreResult<u32> {
    let mut f = File::open(path)
        .map_err(|e| CoreError::IoError(format!("open {}: {e}", path.display())))?;
    let mut hdr = [0_u8; 12];
    f.seek(SeekFrom::Start(0))
        .map_err(|e| CoreError::IoError(format!("seek {}: {e}", path.display())))?;
    f.read_exact(&mut hdr)
        .map_err(|_| CoreError::ArtifactCorrupted("truncated payload.tvq header"))?;
    if &hdr[..8] != INKLING2_FUSED_PAYLOAD_MAGIC {
        return Err(CoreError::ArtifactCorrupted("invalid payload.tvq magic"));
    }
    Ok(u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]))
}

fn hash_payload_file_merkle(path: &Path) -> CoreResult<(String, u64, Vec<String>)> {
    let mut r = BufReader::with_capacity(
        4 * 1024 * 1024,
        File::open(path)
            .map_err(|e| CoreError::IoError(format!("open {}: {e}", path.display())))?,
    );
    let mut full = Sha256Stream::new();
    let mut pages = Vec::new();
    let mut total = 0_u64;
    let mut chunk = vec![0_u8; 16 * 1024];
    loop {
        let mut filled = 0_usize;
        while filled < chunk.len() {
            let n = r
                .read(&mut chunk[filled..])
                .map_err(|e| CoreError::IoError(format!("read {}: {e}", path.display())))?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled == 0 {
            break;
        }
        full.update(&chunk[..filled]);
        pages.push(sha256_hex(&chunk[..filled]));
        total += filled as u64;
    }
    Ok((hex_lower(&full.finalize()), total, pages))
}

fn w_all<W: Write>(w: &mut W, b: &[u8]) -> CoreResult<()> {
    w.write_all(b)
        .map_err(|e| CoreError::IoError(format!("write payload.tvq: {e}")))
}
fn w_u32<W: Write>(w: &mut W, v: u32) -> CoreResult<()> {
    w_all(w, &v.to_le_bytes())
}
fn w_u64<W: Write>(w: &mut W, v: u64) -> CoreResult<()> {
    w_all(w, &v.to_le_bytes())
}
fn w_bytes<W: Write>(w: &mut W, b: &[u8]) -> CoreResult<()> {
    w_u32(w, b.len() as u32)?;
    w_all(w, b)
}
fn w_str<W: Write>(w: &mut W, s: &str) -> CoreResult<()> {
    w_bytes(w, s.as_bytes())
}
fn w_f32_slice<W: Write>(w: &mut W, vals: &[f32]) -> CoreResult<()> {
    w_u32(w, vals.len() as u32)?;
    let mut buf = Vec::with_capacity((vals.len().min(65536)) * 4);
    for ch in vals.chunks(65536) {
        buf.clear();
        for &v in ch {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w_all(w, &buf)?;
    }
    Ok(())
}
fn write_slab_v5<W: Write>(w: &mut W, s: &Inkling2PackedExpertSlab) -> CoreResult<()> {
    w_all(w, &[s.format as u8])?;
    w_u32(w, s.n_experts as u32)?;
    w_u32(w, s.rows as u32)?;
    w_u32(w, s.cols as u32)?;
    w_u64(w, s.packed.len() as u64)?;
    w_all(w, &s.packed)?;
    w_u64(w, s.scales_f16.len() as u64)?;
    let mut sb = Vec::with_capacity(65536 * 2);
    for ch in s.scales_f16.chunks(65536) {
        sb.clear();
        for &v in ch {
            sb.extend_from_slice(&v.to_le_bytes());
        }
        w_all(w, &sb)?;
    }
    Ok(())
}
fn write_head_bundle<W: Write>(w: &mut W, b: &HeadBundle) -> CoreResult<()> {
    w_str(w, &b.schema)?;
    w_str(w, &b.bundle_id)?;
    w_str(w, &b.base_content_sha256)?;
    w_str(w, &b.graph_semantic_digest)?;
    w_str(w, &b.observer_spec_digest)?;
    w_u32(w, b.candidate_codec_version)?;
    w_all(w, &b.calibration_temp.to_le_bytes())?;
    w_str(w, &b.provenance)?;
    match b.signature_hex.as_deref() {
        Some(sig) => {
            w_all(w, &[1])?;
            w_str(w, sig)?;
        }
        None => w_all(w, &[0])?,
    }
    w_u32(w, b.tensors.len() as u32)?;
    for t in &b.tensors {
        w_str(w, &t.name)?;
        w_u32(w, t.shape.len() as u32)?;
        for &d in &t.shape {
            w_u32(w, d as u32)?;
        }
        w_f32_slice(w, &t.values)?;
    }
    Ok(())
}

fn r_exact<R: Read>(r: &mut R, buf: &mut [u8]) -> CoreResult<()> {
    r.read_exact(buf)
        .map_err(|_| CoreError::ArtifactCorrupted("unexpected EOF reading TVQPACK v5 stream"))
}
fn r_u8<R: Read>(r: &mut R) -> CoreResult<u8> {
    let mut b = [0_u8; 1];
    r_exact(r, &mut b)?;
    Ok(b[0])
}
fn r_u32<R: Read>(r: &mut R) -> CoreResult<u32> {
    let mut b = [0_u8; 4];
    r_exact(r, &mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn r_u64<R: Read>(r: &mut R) -> CoreResult<u64> {
    let mut b = [0_u8; 8];
    r_exact(r, &mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn r_f32<R: Read>(r: &mut R) -> CoreResult<f32> {
    let v = f32::from_bits(r_u32(r)?);
    if !v.is_finite() {
        return Err(CoreError::ArtifactCorrupted("non-finite f32 in TVQPACK v5"));
    }
    Ok(v)
}
fn r_bytes<R: Read>(r: &mut R) -> CoreResult<Vec<u8>> {
    let len = r_u32(r)? as usize;
    let mut v = vec![0_u8; len];
    r_exact(r, &mut v)?;
    Ok(v)
}
fn r_str<R: Read>(r: &mut R) -> CoreResult<String> {
    let b = r_bytes(r)?;
    String::from_utf8(b).map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 in TVQPACK v5"))
}
fn r_f32_vec<R: Read>(r: &mut R) -> CoreResult<Vec<f32>> {
    let len = r_u32(r)? as usize;
    let mut out = Vec::with_capacity(len);
    let mut raw = vec![0_u8; len.min(65536) * 4];
    let mut rem = len;
    while rem > 0 {
        let take = rem.min(65536);
        r_exact(r, &mut raw[..take * 4])?;
        for c in raw[..take * 4].chunks_exact(4) {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if !v.is_finite() {
                return Err(CoreError::ArtifactCorrupted(
                    "non-finite f32 element in TVQPACK v5",
                ));
            }
            out.push(v);
        }
        rem -= take;
    }
    Ok(out)
}
fn r_opt_f32_vec<R: Read>(r: &mut R) -> CoreResult<Option<Vec<f32>>> {
    if r_u8(r)? != 0 {
        Ok(Some(r_f32_vec(r)?))
    } else {
        Ok(None)
    }
}
fn r_slab_v5<R: Read>(r: &mut R) -> CoreResult<Inkling2PackedExpertSlab> {
    let format = Inkling2ExpertQuantFormat::from_tag(r_u8(r)?)?;
    let n_experts = r_u32(r)? as usize;
    let rows = r_u32(r)? as usize;
    let cols = r_u32(r)? as usize;
    let packed_len = r_u64(r)? as usize;
    let mut packed = vec![0_u8; packed_len];
    r_exact(r, &mut packed)?;
    let scales_len = r_u64(r)? as usize;
    let mut scales_f16 = Vec::with_capacity(scales_len);
    let mut raw = vec![0_u8; scales_len.min(65536) * 2];
    let mut rem = scales_len;
    while rem > 0 {
        let take = rem.min(65536);
        r_exact(r, &mut raw[..take * 2])?;
        for c in raw[..take * 2].chunks_exact(2) {
            let h = u16::from_le_bytes([c[0], c[1]]);
            if !f16_to_f32(h).is_finite() {
                return Err(CoreError::ArtifactCorrupted("non-finite f16 scale in v5"));
            }
            scales_f16.push(h);
        }
        rem -= take;
    }
    Inkling2PackedExpertSlab::from_raw(format, n_experts, rows, cols, packed, scales_f16)
}
fn r_causal_global<R: Read>(r: &mut R) -> CoreResult<Inkling2CausalGlobalParams> {
    let embed_norm = r_f32_vec(r)?;
    let output_res_query = r_f32_vec(r)?;
    let qk_clip = r_f32(r)?;
    let relative_length = r_u32(r)? as usize;
    let relative_clip = r_f32(r)?;
    let log_scale_floor = r_u32(r)? as usize;
    let log_scale_alpha = r_f32(r)?;
    let situ_beta = r_f32(r)?;
    let situ_linear_beta = r_f32(r)?;
    let final_logit_softcapping = r_f32(r)?;
    let n_loop = r_u32(r)? as usize;
    let mut loop_layers = Vec::with_capacity(n_loop);
    for _ in 0..n_loop {
        let msg_query = r_f32_vec(r)?;
        let mut ctrls_v = Vec::with_capacity(4);
        for _ in 0..4 {
            let rank = r_u32(r)? as usize;
            let ctrl_down = r_f32_vec(r)?;
            let ctrl_gain = r_f32_vec(r)?;
            let ctrl_forget = r_f32_vec(r)?;
            ctrls_v.push(Inkling2LoopControllerParams {
                rank,
                ctrl_down,
                ctrl_gain,
                ctrl_forget,
            });
        }
        let ctrls: [Inkling2LoopControllerParams; 4] = ctrls_v
            .try_into()
            .map_err(|_| CoreError::ArtifactCorrupted("expected 4 loop controllers"))?;
        loop_layers.push(Inkling2LoopLayerParams { msg_query, ctrls });
    }
    let _ = (decode_causal_global_params, decode_causal_layer_params);
    Ok(Inkling2CausalGlobalParams {
        embed_norm,
        output_res_query,
        loop_layers,
        qk_clip,
        relative_length,
        relative_clip,
        log_scale_floor,
        log_scale_alpha,
        situ_beta,
        situ_linear_beta,
        final_logit_softcapping,
    })
}
fn r_causal_layer<R: Read>(r: &mut R) -> CoreResult<Inkling2CausalLayerParams> {
    let is_swa = r_u8(r)? != 0;
    let rel_extent = r_u32(r)? as usize;
    let attn_res_query = r_opt_f32_vec(r)?;
    let ffn_res_query = r_f32_vec(r)?;
    let attn_q_inp_norm = r_opt_f32_vec(r)?;
    let attn_k_inp_norm = r_opt_f32_vec(r)?;
    let attn_v_inp_norm = r_opt_f32_vec(r)?;
    let attn_k_conv = r_f32_vec(r)?;
    let attn_v_conv = r_f32_vec(r)?;
    let attn_post_conv = r_f32_vec(r)?;
    let ffn_post_conv = r_f32_vec(r)?;
    let attn_sink_proj = r_f32_vec(r)?;
    let attn_gate_proj = r_opt_f32_vec(r)?;
    let attn_rel_proj = r_opt_f32_vec(r)?;
    let attn_q_clip = r_f32_vec(r)?;
    let attn_rel_clip = r_f32_vec(r)?;
    let attn_rel_bias = r_f32_vec(r)?;
    let attn_k_conv_proj = r_opt_f32_vec(r)?;
    let attn_v_conv_proj = r_opt_f32_vec(r)?;
    Ok(Inkling2CausalLayerParams {
        is_swa,
        rel_extent,
        attn_res_query,
        ffn_res_query,
        attn_q_inp_norm,
        attn_k_inp_norm,
        attn_v_inp_norm,
        attn_k_conv,
        attn_v_conv,
        attn_k_conv_proj,
        attn_v_conv_proj,
        attn_post_conv,
        ffn_post_conv,
        attn_sink_proj,
        attn_gate_proj,
        attn_rel_proj,
        attn_q_clip,
        attn_rel_clip,
        attn_rel_bias,
    })
}
fn r_head_bundle<R: Read>(r: &mut R) -> CoreResult<HeadBundle> {
    let schema = r_str(r)?;
    let bundle_id = r_str(r)?;
    let base_content_sha256 = r_str(r)?;
    let graph_semantic_digest = r_str(r)?;
    let observer_spec_digest = r_str(r)?;
    let candidate_codec_version = r_u32(r)?;
    let calibration_temp = r_f32(r)?;
    let provenance = r_str(r)?;
    let signature_hex = if r_u8(r)? != 0 { Some(r_str(r)?) } else { None };
    let n_tensors = r_u32(r)? as usize;
    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = r_str(r)?;
        let nd = r_u32(r)? as usize;
        let mut shape = Vec::with_capacity(nd);
        for _ in 0..nd {
            shape.push(r_u32(r)? as usize);
        }
        let values = r_f32_vec(r)?;
        tensors.push(HeadTensorEntry {
            name,
            shape,
            values,
        });
    }
    Ok(HeadBundle {
        schema,
        bundle_id,
        base_content_sha256,
        graph_semantic_digest,
        observer_spec_digest,
        candidate_codec_version,
        calibration_temp,
        provenance,
        tensors,
        signature_hex,
    })
}

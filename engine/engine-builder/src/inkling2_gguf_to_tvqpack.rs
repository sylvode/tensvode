//! Low-memory streaming GGUF -> TVQPACK v5 converter and streaming Merkle-verified TVQPACK v5
//! file decoder for `Inkling-2` (`128E` peak RAM ~18 GiB instead of ~103 GiB unpacked FP32).

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use serde_json::json;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_loader_gguf::{
    Inkling2LoopMetadata, ShardedGgufReader, decode_ggml_bytes_to_f32, ggml_tensor_byte_len,
};
use tensvode_loader_manifest::sha2::{Sha256Stream, hex_lower};
use tensvode_model_head::{JevMoRDecisionHead, WritebackSiteId, ZeroInitGatedWritebackModule};
use tensvode_model_ir::{HeadBundle, HeadTensorEntry, sha256_hex};

use crate::inkling2_fused_decode::{
    Inkling2CausalGlobalParams, Inkling2CausalLayerParams, Inkling2LoopControllerParams,
    Inkling2LoopLayerParams,
};
use crate::inkling2_fused_math::{
    dequantize_experts_parallel, read_bytes, read_f32, read_f32_vec, read_str, read_u8, read_u32,
};
use crate::inkling2_fused_tvqpack::{
    INKLING2_FUSED_PAYLOAD_MAGIC, INKLING2_FUSED_QUANT_CODEC, INKLING2_FUSED_TVQPACK_SCHEMA,
    Inkling2FusionLineage,
};
use crate::inkling2_group_quant::{
    INKLING2_CODEC_Q2_G32, INKLING2_CODEC_Q4_G32, INKLING2_QUANT_GROUP_SIZE,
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
    let mut q4_slabs = 0_usize;
    let mut q2_slabs = 0_usize;
    let mut packed_bytes = 0_usize;
    let mut scale_bytes = 0_usize;
    let mut total_elems = 0_usize;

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
        for slab in [&slab_w13, &slab_w2] {
            match slab.format {
                Inkling2ExpertQuantFormat::Group32Q4 => q4_slabs += 1,
                Inkling2ExpertQuantFormat::Group32Q2 => q2_slabs += 1,
            }
            packed_bytes += slab.packed_bytes().len();
            scale_bytes += slab.scales_u16().len() * 2;
            total_elems += slab.n_experts * slab.rows * slab.cols;
        }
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

    let block_summary = crate::inkling2_v5_verify::Inkling2PayloadBlockSummary::from_counts(
        q4_slabs,
        q2_slabs,
        packed_bytes,
        scale_bytes,
        total_elems,
    );
    let base_sha256 = sha256_hex(format!("gguf:{}:{h}", gguf_path.display()).as_bytes());
    let manifest = json!({
        "schema": INKLING2_FUSED_TVQPACK_SCHEMA,
        "model_type": spec.model_type,
        "base_sha256": base_sha256,
        "context_baseline_tokens": spec.context_baseline_tokens,
        "physical_layers": spec.num_hidden_layers,
        "effective_layers_3pass": spec.effective_layer_count(spec.num_passes),
        "active_experts": spec.n_routed_experts,
        "payload_sha256": payload_sha256,
        "merkle_root_sha256": merkle_root_sha256,
        "quant_codec": block_summary.actual_block_codec,
        "actual_block_codec": block_summary.actual_block_codec,
        "actual_avg_bits": block_summary.actual_avg_bits,
        "actual_q4_slabs": block_summary.actual_q4_slabs,
        "actual_q2_slabs": block_summary.actual_q2_slabs,
        "actual_packed_bytes": block_summary.actual_packed_bytes,
        "actual_scale_bytes": block_summary.actual_scale_bytes,
        "actual_payload_bytes": payload_bytes,
        "moe_expert_layers_2bpw": block_summary.actual_q2_slabs / 2,
        "moe_expert_layers_4bpw": block_summary.actual_q4_slabs / 2,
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

/// Verifies `payload.tvq` SHA-256 and 16 KiB Merkle pages on a SINGLE open file descriptor
/// (rewinding the same FD without re-opening by path) and decodes TVQPACK v5 with bounded checks.
#[allow(dead_code)]
pub(crate) fn stream_verify_and_decode_v5_file(
    payload_path: &Path,
    expected_payload_sha: &str,
    expected_pages: &[String],
    base_sha256: &str,
) -> CoreResult<(Inkling2WorkingWeights, Option<HeadBundle>, usize)> {
    let mut file = File::open(payload_path)
        .map_err(|e| CoreError::IoError(format!("open {}: {e}", payload_path.display())))?;
    let file_len = file
        .metadata()
        .map_err(|e| CoreError::IoError(format!("stat {}: {e}", payload_path.display())))?
        .len();
    let expected_page_count = file_len.div_ceil(16 * 1024);
    if expected_pages.len() as u64 != expected_page_count {
        return Err(CoreError::ArtifactVerify(
            "Inkling2 TVQPACK Merkle 16 KiB page count mismatch",
        ));
    }
    let mut full = Sha256Stream::new();
    let mut chunk = vec![0_u8; 16 * 1024];
    let mut total = 0_u64;
    let mut page_idx = 0_usize;
    loop {
        let mut filled = 0_usize;
        while filled < chunk.len() {
            let n = file
                .read(&mut chunk[filled..])
                .map_err(|e| CoreError::IoError(format!("read {}: {e}", payload_path.display())))?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled == 0 {
            break;
        }
        full.update(&chunk[..filled]);
        let page_hex = sha256_hex(&chunk[..filled]);
        if expected_pages
            .get(page_idx)
            .is_none_or(|exp| !exp.eq_ignore_ascii_case(&page_hex))
        {
            return Err(CoreError::ArtifactVerify(
                "Inkling2 TVQPACK Merkle 16 KiB page digest mismatch",
            ));
        }
        page_idx += 1;
        total += filled as u64;
    }
    if total != file_len || page_idx != expected_pages.len() {
        return Err(CoreError::ArtifactVerify(
            "Inkling2 TVQPACK payload size drifted during Merkle verification",
        ));
    }
    let actual_sha = hex_lower(&full.finalize());
    if !actual_sha.eq_ignore_ascii_case(expected_payload_sha) {
        return Err(CoreError::ArtifactVerify(
            "Inkling2 TVQPACK payload_sha256 mismatch",
        ));
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|e| CoreError::IoError(format!("rewind {}: {e}", payload_path.display())))?;
    let (weights, bundle, _, _) = crate::inkling2_v5_verify::decode_v5_from_open_reader(
        &mut file,
        file_len,
        base_sha256,
        crate::inkling2_v5_verify::DEFAULT_MAX_V5_HOST_DECODE_BUDGET_BYTES,
    )?;
    Ok((weights, bundle, file_len as usize))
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

/// Actual quantized block telemetry counted directly from encoded/decoded TVQPACK v5 slabs.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Inkling2PayloadBlockSummary {
    pub actual_block_codec: String,
    pub actual_avg_bits: f64,
    pub actual_q4_slabs: usize,
    pub actual_q2_slabs: usize,
    pub actual_packed_bytes: usize,
    pub actual_scale_bytes: usize,
    pub actual_total_elems: usize,
}

impl Inkling2PayloadBlockSummary {
    #[must_use]
    pub fn from_counts(
        q4_slabs: usize,
        q2_slabs: usize,
        packed_bytes: usize,
        scale_bytes: usize,
        total_elems: usize,
    ) -> Self {
        let actual_block_codec = match (q4_slabs, q2_slabs) {
            (q4, 0) if q4 > 0 => INKLING2_CODEC_Q4_G32.to_string(),
            (0, q2) if q2 > 0 => INKLING2_CODEC_Q2_G32.to_string(),
            (q4, q2) if q4 > 0 && q2 > 0 => "tvq.inkling2.mixed_q4_q2_g32_v1".to_string(),
            _ => "tvq.inkling2.unquantized_f32_v1".to_string(),
        };
        let actual_avg_bits = if total_elems > 0 {
            ((packed_bytes + scale_bytes) as f64) * 8.0 / (total_elems as f64)
        } else {
            0.0
        };
        Self {
            actual_block_codec,
            actual_avg_bits,
            actual_q4_slabs: q4_slabs,
            actual_q2_slabs: q2_slabs,
            actual_packed_bytes: packed_bytes,
            actual_scale_bytes: scale_bytes,
            actual_total_elems: total_elems,
        }
    }

    #[must_use]
    pub fn from_weights(weights: &Inkling2WorkingWeights) -> Self {
        let mut q4 = 0_usize;
        let mut q2 = 0_usize;
        let mut packed_bytes = 0_usize;
        let mut scale_bytes = 0_usize;
        let mut total_elems = 0_usize;
        for l in &weights.layers {
            for slab in [l.packed_w13.as_ref(), l.packed_w2.as_ref()]
                .into_iter()
                .flatten()
            {
                match slab.format {
                    Inkling2ExpertQuantFormat::Group32Q4 => q4 += 1,
                    Inkling2ExpertQuantFormat::Group32Q2 => q2 += 1,
                }
                packed_bytes += slab.packed_bytes().len();
                scale_bytes += slab.scales_u16().len() * 2;
                total_elems += slab.n_experts * slab.rows * slab.cols;
            }
        }
        Self::from_counts(q4, q2, packed_bytes, scale_bytes, total_elems)
    }
}

/// Serializes full `Inkling2WorkingWeights` and optional embedded [`HeadBundle`] into a
/// self-contained `TVQINK2F` v5 binary payload.
#[allow(clippy::type_complexity)]
pub fn encode_inkling2_fused_payload(
    weights: &Inkling2WorkingWeights,
    jev_bundle: Option<&HeadBundle>,
) -> CoreResult<(
    Vec<u8>,
    Option<String>,
    bool,
    Option<WritebackSiteId>,
    Option<f32>,
    Inkling2PayloadBlockSummary,
)> {
    weights.spec.validate()?;
    let spec_json = serde_json::to_vec(&weights.spec)
        .map_err(|_| CoreError::Config("failed to serialize Inkling2TopologySpec"))?;
    let mut buf = Vec::with_capacity(64 * 1024);
    buf.extend_from_slice(INKLING2_FUSED_PAYLOAD_MAGIC);
    w_u32(&mut buf, 5)?;
    w_bytes(&mut buf, &spec_json)?;
    w_f32_slice(&mut buf, &weights.embed_tokens)?;
    w_f32_slice(&mut buf, &weights.final_norm)?;
    w_f32_slice(&mut buf, &weights.lm_head)?;
    encode_causal_global_params(&mut buf, &weights.causal_global);
    w_u32(&mut buf, weights.layers.len() as u32)?;

    let n_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let q_fmt = Inkling2ExpertQuantFormat::default_from_env();
    let h = weights.spec.hidden_size;
    let inter = weights.spec.intermediate_size;
    let mut q4_slabs = 0_usize;
    let mut q2_slabs = 0_usize;
    let mut packed_bytes = 0_usize;
    let mut scale_bytes = 0_usize;
    let mut total_elems = 0_usize;
    for l in &weights.layers {
        w_u32(&mut buf, l.layer_idx as u32)?;
        buf.push(u8::from(l.in_loop_core));
        w_f32_slice(&mut buf, &l.attn_norm)?;
        w_f32_slice(&mut buf, &l.mlp_norm)?;
        w_f32_slice(&mut buf, &l.wq_du)?;
        w_f32_slice(&mut buf, &l.wk_dv)?;
        w_f32_slice(&mut buf, &l.wv_dv)?;
        w_f32_slice(&mut buf, &l.wo_ud)?;
        w_f32_slice(&mut buf, &l.router_weight)?;
        w_f32_slice(&mut buf, &l.router_bias)?;
        let s13_owned;
        let s13_ref = if let Some(ref s13) = l.packed_w13 {
            s13
        } else {
            s13_owned = Inkling2PackedExpertSlab::pack_from_f32_experts(
                &l.experts_w13,
                2 * inter,
                h,
                q_fmt,
                n_threads,
            )?;
            &s13_owned
        };
        s13_ref.encode_v5(&mut buf);
        match s13_ref.format {
            Inkling2ExpertQuantFormat::Group32Q4 => q4_slabs += 1,
            Inkling2ExpertQuantFormat::Group32Q2 => q2_slabs += 1,
        }
        packed_bytes += s13_ref.packed_bytes().len();
        scale_bytes += s13_ref.scales_u16().len() * 2;
        total_elems += s13_ref.n_experts * s13_ref.rows * s13_ref.cols;

        let s2_owned;
        let s2_ref = if let Some(ref s2) = l.packed_w2 {
            s2
        } else {
            s2_owned = Inkling2PackedExpertSlab::pack_from_f32_experts(
                &l.experts_w2,
                h,
                inter,
                q_fmt,
                n_threads,
            )?;
            &s2_owned
        };
        s2_ref.encode_v5(&mut buf);
        match s2_ref.format {
            Inkling2ExpertQuantFormat::Group32Q4 => q4_slabs += 1,
            Inkling2ExpertQuantFormat::Group32Q2 => q2_slabs += 1,
        }
        packed_bytes += s2_ref.packed_bytes().len();
        scale_bytes += s2_ref.scales_u16().len() * 2;
        total_elems += s2_ref.n_experts * s2_ref.rows * s2_ref.cols;
        encode_causal_layer_params(&mut buf, &l.causal);
    }
    let block_summary = Inkling2PayloadBlockSummary::from_counts(
        q4_slabs,
        q2_slabs,
        packed_bytes,
        scale_bytes,
        total_elems,
    );

    let mut jev_head_sha256 = None;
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
        buf.push(1);
        write_head_bundle(&mut buf, bundle)?;
    } else {
        buf.push(0);
    }

    Ok((
        buf,
        jev_head_sha256,
        writeback_enabled,
        wb_site,
        wb_alpha,
        block_summary,
    ))
}

/// Builds the canonical `quant.manifest.json` separating planner choices from actual encoded block tags.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_inkling2_manifest_json(
    weights: &Inkling2WorkingWeights,
    lineage: &Inkling2FusionLineage,
    tokenizer_sha256: Option<&str>,
    jev_head_sha256: Option<&str>,
    writeback_enabled: bool,
    wb_site: Option<&WritebackSiteId>,
    wb_alpha: Option<f32>,
    protected_item_count: usize,
    payload_sha256: &str,
    payload_bytes: usize,
    merkle_root_sha256: &str,
    block_summary: &Inkling2PayloadBlockSummary,
    planned_choices: Vec<serde_json::Value>,
) -> serde_json::Value {
    let planned_codec = if lineage.quant_codec.trim().is_empty() {
        INKLING2_FUSED_QUANT_CODEC.to_string()
    } else {
        lineage.quant_codec.clone()
    };
    let actual_codec = block_summary.actual_block_codec.clone();
    json!({
        "schema": INKLING2_FUSED_TVQPACK_SCHEMA,
        "model_type": weights.spec.model_type,
        "source_format": weights.source_format,
        "base_sha256": weights.base_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "context_baseline_tokens": weights.spec.context_baseline_tokens,
        "physical_layers": weights.spec.num_hidden_layers,
        "effective_layers_3pass": weights.spec.effective_layer_count(weights.spec.num_passes),
        "active_experts": weights.spec.n_routed_experts,
        "abliteration_patch_sha256": lineage.abliteration_patch_sha256,
        "sft_adapter_sha256": lineage.sft_adapter_sha256,
        "rl_adapter_sha256": lineage.rl_adapter_sha256,
        "adapter_sha256": lineage.merged_adapter_sha256,
        "planned_codec": planned_codec,
        "quant_codec": actual_codec,
        "actual_block_codec": block_summary.actual_block_codec,
        "actual_avg_bits": block_summary.actual_avg_bits,
        "actual_q4_slabs": block_summary.actual_q4_slabs,
        "actual_q2_slabs": block_summary.actual_q2_slabs,
        "actual_packed_bytes": block_summary.actual_packed_bytes,
        "actual_scale_bytes": block_summary.actual_scale_bytes,
        "actual_payload_bytes": payload_bytes,
        "jev_head_sha256": jev_head_sha256,
        "jev_head_source": jev_head_sha256.map(|_| "embedded"),
        "writeback_enabled": writeback_enabled,
        "writeback_layer": wb_site.map(|s| s.layer),
        "writeback_pass": wb_site.map(|s| s.pass),
        "writeback_gate_alpha": wb_alpha,
        "protected_layers_verified": protected_item_count,
        "moe_expert_layers_2bpw": block_summary.actual_q2_slabs / 2,
        "moe_expert_layers_4bpw": block_summary.actual_q4_slabs / 2,
        "payload_sha256": payload_sha256,
        "merkle_root_sha256": merkle_root_sha256,
        "planned_choices": planned_choices,
    })
}

/// Checks whether a directory holds a `tv-tvqpack-inkling2/v1` standalone fused package.
#[must_use]
pub fn is_inkling2_fused_tvqpack_dir(dir: &Path) -> bool {
    let manifest_path = dir.join("quant.manifest.json");
    if !manifest_path.is_file() {
        return false;
    }
    let Ok(raw) = std::fs::read(&manifest_path) else {
        return false;
    };
    let Ok(doc) = serde_json::from_slice::<serde_json::Value>(&raw) else {
        return false;
    };
    doc.get("schema").and_then(serde_json::Value::as_str) == Some(INKLING2_FUSED_TVQPACK_SCHEMA)
}

fn dequantize_2bit_packed(packed: &[u8], scale: f32, expected_len: usize) -> CoreResult<Vec<f32>> {
    if !scale.is_finite() {
        return Err(CoreError::ArtifactCorrupted(
            "non-finite 2-bit group scale in Inkling2 TVQPACK payload",
        ));
    }
    if packed.len() < expected_len.div_ceil(4) {
        return Err(CoreError::ArtifactCorrupted(
            "truncated 2-bit packed expert weights in Inkling2 TVQPACK payload",
        ));
    }
    let levels = [-1.5_f32, -0.5_f32, 0.5_f32, 1.5_f32];
    Ok((0..expected_len)
        .map(|i| levels[((packed[i / 4] >> ((i % 4) * 2)) & 0x03) as usize] * scale)
        .collect())
}

pub(crate) fn decode_inkling2_fused_payload(
    raw: &[u8],
    base_sha256: &str,
) -> CoreResult<(Inkling2WorkingWeights, Option<HeadBundle>)> {
    if raw.len() < 12 || &raw[..8] != INKLING2_FUSED_PAYLOAD_MAGIC {
        return Err(CoreError::ArtifactCorrupted(
            "invalid Inkling2 TVQPACK payload magic (expected TVQINK2F)",
        ));
    }
    let mut cur = 8_usize;
    let ver = read_u32(raw, &mut cur)?;
    if !(1..=5).contains(&ver) {
        return Err(CoreError::Unsupported(
            "unsupported Inkling2 fused TVQPACK payload version",
        ));
    }
    let spec: Inkling2TopologySpec = serde_json::from_slice(read_bytes(raw, &mut cur)?)
        .map_err(|_| CoreError::ArtifactCorrupted("corrupted Inkling2TopologySpec in payload"))?;
    spec.validate()?;

    let embed_tokens = read_f32_vec(raw, &mut cur)?;
    let final_norm = read_f32_vec(raw, &mut cur)?;
    let lm_head = read_f32_vec(raw, &mut cur)?;
    let causal_global = if ver >= 3 {
        decode_causal_global_params(raw, &mut cur)?
    } else {
        Inkling2CausalGlobalParams::default_for_spec(&spec)
    };
    let num_layers = read_u32(raw, &mut cur)? as usize;

    let mut layers = Vec::with_capacity(num_layers);
    for _ in 0..num_layers {
        let layer_idx = read_u32(raw, &mut cur)? as usize;
        let in_loop_core = read_u8(raw, &mut cur)? != 0;
        let attn_norm = read_f32_vec(raw, &mut cur)?;
        let mlp_norm = read_f32_vec(raw, &mut cur)?;
        let wq_du = read_f32_vec(raw, &mut cur)?;
        let wk_dv = read_f32_vec(raw, &mut cur)?;
        let wv_dv = read_f32_vec(raw, &mut cur)?;
        let wo_ud = read_f32_vec(raw, &mut cur)?;
        let router_weight = read_f32_vec(raw, &mut cur)?;
        let router_bias = read_f32_vec(raw, &mut cur)?;
        let (experts_w13, experts_w2, packed_w13, packed_w2) = if ver >= 5 {
            let s13 = Inkling2PackedExpertSlab::decode_v5(raw, &mut cur)?;
            let s2 = Inkling2PackedExpertSlab::decode_v5(raw, &mut cur)?;
            (Vec::new(), Vec::new(), Some(s13), Some(s2))
        } else {
            let n_w13 = read_u32(raw, &mut cur)? as usize;
            let w13 = if ver >= 2 {
                let mut items = Vec::with_capacity(n_w13);
                for _ in 0..n_w13 {
                    let expected_len = read_u32(raw, &mut cur)? as usize;
                    let scale = read_f32(raw, &mut cur)?;
                    let packed = read_bytes(raw, &mut cur)?;
                    items.push((packed, scale, expected_len));
                }
                dequantize_experts_parallel(&items, dequantize_2bit_packed)?
            } else {
                let mut exps = Vec::with_capacity(n_w13);
                for _ in 0..n_w13 {
                    exps.push(read_f32_vec(raw, &mut cur)?);
                }
                exps
            };
            let n_w2 = read_u32(raw, &mut cur)? as usize;
            let mut w2_items = Vec::with_capacity(n_w2);
            for _ in 0..n_w2 {
                let expected_len = read_u32(raw, &mut cur)? as usize;
                let scale = read_f32(raw, &mut cur)?;
                let packed = read_bytes(raw, &mut cur)?;
                w2_items.push((packed, scale, expected_len));
            }
            let w2 = dequantize_experts_parallel(&w2_items, dequantize_2bit_packed)?;
            (w13, w2, None, None)
        };
        let causal = if ver >= 3 {
            decode_causal_layer_params(raw, &mut cur, ver)?
        } else {
            Inkling2CausalLayerParams::default_for_layer(&spec, layer_idx)
        };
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
            experts_w13,
            experts_w2,
            packed_w13,
            packed_w2,
            causal,
        });
    }

    let bundle = if read_u8(raw, &mut cur)? != 0 {
        Some(decode_head_bundle_slice(raw, &mut cur)?)
    } else {
        None
    };
    if cur != raw.len() {
        return Err(CoreError::ArtifactCorrupted(
            "trailing unparsed bytes at end of Inkling2 TVQPACK payload",
        ));
    }
    let _ = (
        Inkling2LoopControllerParams::zero_identity,
        Inkling2LoopLayerParams::identity_default,
    );
    Ok((
        Inkling2WorkingWeights {
            spec,
            source_format: Inkling2SourceFormat::CompactNativeTopology,
            base_sha256: base_sha256.to_string(),
            tokenizer_json_bytes: None,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            causal_global,
        },
        bundle,
    ))
}

fn decode_head_bundle_slice(raw: &[u8], cur: &mut usize) -> CoreResult<HeadBundle> {
    let schema = read_str(raw, cur)?;
    let bundle_id = read_str(raw, cur)?;
    let base_content_sha256 = read_str(raw, cur)?;
    let graph_semantic_digest = read_str(raw, cur)?;
    let observer_spec_digest = read_str(raw, cur)?;
    let candidate_codec_version = read_u32(raw, cur)?;
    let calibration_temp = read_f32(raw, cur)?;
    let provenance = read_str(raw, cur)?;
    let signature_hex = if read_u8(raw, cur)? != 0 {
        Some(read_str(raw, cur)?)
    } else {
        None
    };
    let n_tensors = read_u32(raw, cur)? as usize;
    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = read_str(raw, cur)?;
        let n_dims = read_u32(raw, cur)? as usize;
        let mut shape = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            shape.push(read_u32(raw, cur)? as usize);
        }
        let values = read_f32_vec(raw, cur)?;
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

pub(crate) const MAX_V5_INLINE_META_BYTES: usize = 1024 * 1024;

pub(crate) struct V5BoundedReader<R> {
    inner: R,
    remaining_bytes: u64,
    host_budget_remaining: u64,
}

impl<R: Read + Seek> V5BoundedReader<R> {
    pub(crate) fn new(inner: R, file_len: u64, host_budget_cap: u64) -> Self {
        Self {
            inner,
            remaining_bytes: file_len,
            host_budget_remaining: host_budget_cap,
        }
    }

    fn consume_stream_bytes(&mut self, n: u64) -> CoreResult<()> {
        self.remaining_bytes =
            self.remaining_bytes
                .checked_sub(n)
                .ok_or(CoreError::ArtifactCorrupted(
                    "v5 field exceeds remaining payload.tvq bytes",
                ))?;
        Ok(())
    }

    fn charge_host_alloc(&mut self, n: u64) -> CoreResult<()> {
        self.host_budget_remaining =
            self.host_budget_remaining.checked_sub(n).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BudgetInfeasible,
                    "V5BoundedReader::charge_host_alloc",
                    "TVQPACK v5 decode allocation exceeds host memory budget ceiling",
                )
            })?;
        Ok(())
    }

    pub(crate) fn read_exact_checked(&mut self, dst: &mut [u8]) -> CoreResult<()> {
        self.consume_stream_bytes(dst.len() as u64)?;
        self.inner
            .read_exact(dst)
            .map_err(|_| CoreError::ArtifactCorrupted("unexpected EOF reading TVQPACK v5 stream"))
    }

    pub(crate) fn skip_bytes_checked(&mut self, n: u64) -> CoreResult<()> {
        self.consume_stream_bytes(n)?;
        let step =
            i64::try_from(n).map_err(|_| CoreError::ArtifactCorrupted("seek i64 overflow"))?;
        self.inner
            .seek(SeekFrom::Current(step))
            .map_err(|e| CoreError::IoError(format!("seek payload.tvq: {e}")))?;
        Ok(())
    }

    pub(crate) fn read_u8(&mut self) -> CoreResult<u8> {
        let mut b = [0_u8; 1];
        self.read_exact_checked(&mut b)?;
        Ok(b[0])
    }

    pub(crate) fn read_bool_u8(&mut self) -> CoreResult<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(CoreError::ArtifactCorrupted(
                "invalid boolean tag in TVQPACK v5",
            )),
        }
    }

    pub(crate) fn read_u32(&mut self) -> CoreResult<u32> {
        let mut b = [0_u8; 4];
        self.read_exact_checked(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    pub(crate) fn read_u64(&mut self) -> CoreResult<u64> {
        let mut b = [0_u8; 8];
        self.read_exact_checked(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    pub(crate) fn read_f32(&mut self) -> CoreResult<f32> {
        let v = f32::from_bits(self.read_u32()?);
        if !v.is_finite() {
            return Err(CoreError::ArtifactCorrupted(
                "non-finite f32 scalar in TVQPACK v5",
            ));
        }
        Ok(v)
    }

    pub(crate) fn read_bytes_capped(&mut self, max_len: usize) -> CoreResult<Vec<u8>> {
        let len = self.read_u32()? as usize;
        if len > max_len || (len as u64) > self.remaining_bytes {
            return Err(CoreError::ArtifactCorrupted(
                "TVQPACK v5 metadata blob exceeds bounds",
            ));
        }
        self.charge_host_alloc(len as u64)?;
        let mut out = vec![0_u8; len];
        self.read_exact_checked(&mut out)?;
        Ok(out)
    }

    pub(crate) fn read_str_capped(&mut self, max_len: usize) -> CoreResult<String> {
        String::from_utf8(self.read_bytes_capped(max_len)?)
            .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 string in TVQPACK v5"))
    }

    pub(crate) fn f32_vec_checked(
        &mut self,
        expected_len: Option<usize>,
        load: bool,
    ) -> CoreResult<Vec<f32>> {
        let len = self.read_u32()? as usize;
        if expected_len.is_some_and(|exp| len != exp) {
            return Err(CoreError::ArtifactCorrupted(
                "v5 f32 tensor length mismatches topology",
            ));
        }
        let byte_len = (len as u64)
            .checked_mul(4)
            .ok_or(CoreError::ArtifactCorrupted("v5 f32 byte overflow"))?;
        if !load {
            self.skip_bytes_checked(byte_len)?;
            return Ok(Vec::new());
        }
        if byte_len > self.remaining_bytes {
            return Err(CoreError::ArtifactCorrupted(
                "v5 f32 tensor exceeds remaining bytes",
            ));
        }
        self.charge_host_alloc(byte_len)?;
        let mut out = Vec::with_capacity(len);
        let mut raw = vec![0_u8; len.min(65_536) * 4];
        let mut rem = len;
        while rem > 0 {
            let take = rem.min(65_536);
            self.read_exact_checked(&mut raw[..take * 4])?;
            for c in raw[..take * 4].chunks_exact(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if !v.is_finite() {
                    return Err(CoreError::ArtifactCorrupted(
                        "non-finite f32 element in v5 tensor",
                    ));
                }
                out.push(v);
            }
            rem -= take;
        }
        Ok(out)
    }

    pub(crate) fn opt_f32_vec_checked(
        &mut self,
        exp: Option<usize>,
        load: bool,
    ) -> CoreResult<Option<Vec<f32>>> {
        if self.read_bool_u8()? {
            Ok(Some(self.f32_vec_checked(exp, load)?))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn slab_v5_checked(
        &mut self,
        exp_experts: usize,
        exp_rows: usize,
        exp_cols: usize,
        load: bool,
    ) -> CoreResult<(
        Option<Inkling2PackedExpertSlab>,
        Inkling2ExpertQuantFormat,
        usize,
        usize,
        usize,
    )> {
        let format = Inkling2ExpertQuantFormat::from_tag(self.read_u8()?)?;
        let (n_experts, rows, cols) = (
            self.read_u32()? as usize,
            self.read_u32()? as usize,
            self.read_u32()? as usize,
        );
        if (n_experts, rows, cols) != (exp_experts, exp_rows, exp_cols) {
            return Err(CoreError::ArtifactCorrupted(
                "v5 expert slab dimensions mismatch spec",
            ));
        }
        let each = rows
            .checked_mul(cols)
            .ok_or(CoreError::ArtifactCorrupted("v5 slab rows*cols overflow"))?;
        let total_elems = n_experts
            .checked_mul(each)
            .ok_or(CoreError::ArtifactCorrupted("v5 slab total_elems overflow"))?;
        let expected_packed_len = n_experts
            .checked_mul(format.packed_bytes_for_elems(each))
            .ok_or(CoreError::ArtifactCorrupted("v5 slab packed_len overflow"))?;
        let packed_len_u64 = self.read_u64()?;
        if packed_len_u64 != expected_packed_len as u64 || packed_len_u64 > self.remaining_bytes {
            return Err(CoreError::ArtifactCorrupted(
                "v5 packed code length mismatch",
            ));
        }
        let packed = if load {
            self.charge_host_alloc(packed_len_u64)?;
            let mut p = vec![0_u8; expected_packed_len];
            self.read_exact_checked(&mut p)?;
            p
        } else {
            self.skip_bytes_checked(packed_len_u64)?;
            Vec::new()
        };

        let expected_scales_len = n_experts
            .checked_mul(each.div_ceil(INKLING2_QUANT_GROUP_SIZE))
            .ok_or(CoreError::ArtifactCorrupted("v5 slab scales_len overflow"))?;
        let scales_len_u64 = self.read_u64()?;
        let scales_bytes_u64 = scales_len_u64
            .checked_mul(2)
            .ok_or(CoreError::ArtifactCorrupted("v5 slab scale bytes overflow"))?;
        if scales_len_u64 != expected_scales_len as u64 || scales_bytes_u64 > self.remaining_bytes {
            return Err(CoreError::ArtifactCorrupted("v5 scale length mismatch"));
        }
        if !load {
            self.skip_bytes_checked(scales_bytes_u64)?;
            return Ok((
                None,
                format,
                expected_packed_len,
                scales_bytes_u64 as usize,
                total_elems,
            ));
        }

        self.charge_host_alloc(scales_bytes_u64)?;
        let mut scales_f16 = Vec::with_capacity(expected_scales_len);
        let mut raw = vec![0_u8; expected_scales_len.min(65_536) * 2];
        let mut rem = expected_scales_len;
        while rem > 0 {
            let take = rem.min(65_536);
            self.read_exact_checked(&mut raw[..take * 2])?;
            for c in raw[..take * 2].chunks_exact(2) {
                let h = u16::from_le_bytes([c[0], c[1]]);
                if !f16_to_f32(h).is_finite() {
                    return Err(CoreError::ArtifactCorrupted(
                        "non-finite FP16 scale in v5 slab",
                    ));
                }
                scales_f16.push(h);
            }
            rem -= take;
        }
        let slab =
            Inkling2PackedExpertSlab::from_raw(format, n_experts, rows, cols, packed, scales_f16)?;
        Ok((
            Some(slab),
            format,
            expected_packed_len,
            scales_bytes_u64 as usize,
            total_elems,
        ))
    }

    pub(crate) fn read_head_bundle_checked(&mut self) -> CoreResult<HeadBundle> {
        let schema = self.read_str_capped(MAX_V5_INLINE_META_BYTES)?;
        let bundle_id = self.read_str_capped(MAX_V5_INLINE_META_BYTES)?;
        let base_content_sha256 = self.read_str_capped(MAX_V5_INLINE_META_BYTES)?;
        let graph_semantic_digest = self.read_str_capped(MAX_V5_INLINE_META_BYTES)?;
        let observer_spec_digest = self.read_str_capped(MAX_V5_INLINE_META_BYTES)?;
        let candidate_codec_version = self.read_u32()?;
        let calibration_temp = self.read_f32()?;
        let provenance = self.read_str_capped(MAX_V5_INLINE_META_BYTES)?;
        let signature_hex = if self.read_bool_u8()? {
            Some(self.read_str_capped(MAX_V5_INLINE_META_BYTES)?)
        } else {
            None
        };
        let n_tensors = self.read_u32()? as usize;
        if n_tensors > 4096 {
            return Err(CoreError::ArtifactCorrupted(
                "HeadBundle tensor count > 4096",
            ));
        }
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = self.read_str_capped(MAX_V5_INLINE_META_BYTES)?;
            let nd = self.read_u32()? as usize;
            if nd > 16 {
                return Err(CoreError::ArtifactCorrupted("HeadBundle tensor rank > 16"));
            }
            let mut shape = Vec::with_capacity(nd);
            let mut expected_elems = 1_usize;
            for _ in 0..nd {
                let d = self.read_u32()? as usize;
                expected_elems = expected_elems
                    .checked_mul(d)
                    .ok_or(CoreError::ArtifactCorrupted("HeadBundle shape overflow"))?;
                shape.push(d);
            }
            let values = self.f32_vec_checked((nd > 0).then_some(expected_elems), true)?;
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

    pub(crate) fn finish_at_exact_eof(&mut self) -> CoreResult<()> {
        if self.remaining_bytes != 0 {
            return Err(CoreError::ArtifactCorrupted(
                "trailing unparsed bytes detected at end of TVQPACK v5 payload.tvq",
            ));
        }
        let mut probe = [0_u8; 1];
        if self
            .inner
            .read(&mut probe)
            .map_err(|e| CoreError::IoError(format!("EOF probe failed: {e}")))?
            != 0
        {
            return Err(CoreError::ArtifactCorrupted(
                "payload.tvq grew past verified EOF",
            ));
        }
        Ok(())
    }
}

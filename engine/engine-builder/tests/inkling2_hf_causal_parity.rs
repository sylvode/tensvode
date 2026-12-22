//! Verification suite for `Inkling-2` HuggingFace SafeTensors causal loading,
//! exact numerical logits parity against `Inkling2GgufEngine`, fail-closed missing-tensor
//! rejection, standalone TVQPACK v4 3-way writeback ablation, and `Inkling2CausalComputeAccel`
//! fail-closed dispatch.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_builder::inkling2_fused_decode::{
    Inkling2CausalComputeAccel, Inkling2CausalDecodeSession,
};
use tensvode_engine_builder::inkling2_fused_tvqpack::{
    Inkling2FusedRuntime, Inkling2WritebackEvalMode,
};
use tensvode_engine_builder::inkling2_gguf::Inkling2GgufEngine;
use tensvode_engine_builder::inkling2_hf_causal_load::{
    transpose_and_reverse_static_sconv, transpose_rel_bias_drel_by_extent,
};
use tensvode_engine_builder::inkling2_native_bridge::Inkling2WorkingWeights;
use tensvode_loader_gguf::{GgufV3Writer, GgufValue};
use tensvode_model_head::{JevMoRDecisionHead, WritebackSiteId, ZeroInitGatedWritebackModule};

const H: usize = 16;
const N_LAYERS: usize = 6;
const LOOP_START: usize = 2;
const LOOP_END: usize = 4;
const NUM_PASSES: usize = 3;
const GATE_RANK: usize = 4;
const N_HEAD: usize = 2;
const N_HEAD_KV: usize = 2;
const HEAD_DIM: usize = 8;
const Q_DIM: usize = N_HEAD * HEAD_DIM;
const KV_DIM: usize = N_HEAD_KV * HEAD_DIM;
const N_EXP: usize = 4;
const TOP_K: usize = 2;
const INTER: usize = 8;
const VOCAB: usize = 32;
const D_REL: usize = 4;
const REL_EXTENT: usize = 8;
const N_CONV: usize = 4;
const ATTN_RES_BLOCK: usize = 4; // layer 3 is global (`(3+1) % 4 == 0`), others SWA

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((s >> 33) as f32) / ((1_u64 << 31) as f32) - 0.5_f32;
        out.push(u * 2.0_f32 * scale);
    }
    out
}

fn build_safetensors_bytes(tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, (shape, vals)) in tensors {
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&data);
    out
}

fn hf_config_json() -> String {
    serde_json::json!({
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "model_max_length": 1_048_576,
            "hidden_size": H,
            "num_hidden_layers": N_LAYERS,
            "vocab_size": VOCAB,
            "unpadded_vocab_size": VOCAB,
            "num_attention_heads": N_HEAD,
            "num_key_value_heads": N_HEAD_KV,
            "head_dim": HEAD_DIM,
            "d_rel": D_REL,
            "rel_extent": REL_EXTENT,
            "log_scaling_n_floor": 16,
            "log_scaling_alpha": 0.15,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 12.0,
            "rel_l2_clip_threshold": 6.0,
            "local_layer_ids": [0, 1, 2, 4, 5],
            "sconv_kernel_size": N_CONV,
            "final_logit_softcapping": 30.0,
            "sliding_window_size": 8,
            "n_layers_per_attn_res_block": ATTN_RES_BLOCK,
            "n_routed_experts": N_EXP,
            "num_experts_per_tok": TOP_K,
            "intermediate_size": INTER,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": true,
            "loop_config": {
                "core_start": LOOP_START,
                "core_end": LOOP_END,
                "num_passes": NUM_PASSES,
                "gate_rank": GATE_RANK,
                "is_varloop": false
            }
        }
    })
    .to_string()
}

/// Builds a full synthetic HF tensor map matching exact `thinkingmachines/Inkling-2-Mini` keys.
fn build_synthetic_hf_tensors() -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
    let mut t: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    t.insert(
        "model.llm.embed.weight".into(),
        (vec![VOCAB, H], det_vec(VOCAB * H, 10, 0.35)),
    );
    t.insert(
        "model.llm.embed_norm.weight".into(),
        (vec![H], vec![1.05; H]),
    );
    t.insert("model.llm.norm.weight".into(), (vec![H], vec![0.95; H]));
    t.insert(
        "model.llm.unembed.weight".into(),
        (vec![VOCAB, H], det_vec(VOCAB * H, 20, 0.4)),
    );
    t.insert(
        "model.llm.attn_res.output_query".into(),
        (vec![H], det_vec(H, 30, 0.25)),
    );

    let core_len = LOOP_END - LOOP_START;
    t.insert(
        "model.llm.middle_cycle_cross_pass_queries".into(),
        (vec![2 * core_len, H], det_vec(2 * core_len * H, 40, 0.3)),
    );
    t.insert(
        "model.llm.middle_cycle_cross_pass_kv_queries".into(),
        (vec![2 * core_len, H], det_vec(2 * core_len * H, 50, 0.3)),
    );

    for l in 0..N_LAYERS {
        let p = format!("model.llm.layers.{l}");
        let is_swa = l != 3;
        let seed_base = (l as u64 + 1) * 1000;

        if l > 0 {
            let q_rows = if is_swa { 1 } else { 3 };
            t.insert(
                format!("model.llm.attn_res.attn_queries.{}", l - 1),
                (
                    if is_swa { vec![H] } else { vec![3, H] },
                    det_vec(q_rows * H, seed_base + 1, 0.2),
                ),
            );
        }
        t.insert(
            format!("model.llm.attn_res.mlp_queries.{l}"),
            (vec![H], det_vec(H, seed_base + 2, 0.2)),
        );

        if is_swa {
            t.insert(
                format!("{p}.attn_norm.weight"),
                (vec![H], vec![1.0 + 0.01 * l as f32; H]),
            );
            t.insert(
                format!("{p}.attn.k_sconv.weight"),
                (
                    vec![KV_DIM, 1, N_CONV],
                    det_vec(KV_DIM * N_CONV, seed_base + 3, 0.25),
                ),
            );
            t.insert(
                format!("{p}.attn.v_sconv.weight"),
                (
                    vec![KV_DIM, 1, N_CONV],
                    det_vec(KV_DIM * N_CONV, seed_base + 4, 0.25),
                ),
            );
        } else {
            t.insert(format!("{p}.q_input_norm.weight"), (vec![H], vec![1.02; H]));
            t.insert(format!("{p}.k_input_norm.weight"), (vec![H], vec![0.98; H]));
            t.insert(format!("{p}.v_input_norm.weight"), (vec![H], vec![1.04; H]));
            t.insert(
                format!("{p}.attn.k_sconv.static_w"),
                (
                    vec![N_CONV, KV_DIM],
                    det_vec(N_CONV * KV_DIM, seed_base + 3, 0.25),
                ),
            );
            t.insert(
                format!("{p}.attn.v_sconv.static_w"),
                (
                    vec![N_CONV, KV_DIM],
                    det_vec(N_CONV * KV_DIM, seed_base + 4, 0.25),
                ),
            );
            t.insert(
                format!("{p}.attn.k_sconv.weight_proj"),
                (
                    vec![N_HEAD_KV * N_CONV, H],
                    det_vec(N_HEAD_KV * N_CONV * H, seed_base + 5, 0.2),
                ),
            );
            t.insert(
                format!("{p}.attn.v_sconv.weight_proj"),
                (
                    vec![N_HEAD_KV * N_CONV, H],
                    det_vec(N_HEAD_KV * N_CONV * H, seed_base + 6, 0.2),
                ),
            );
        }

        t.insert(
            format!("{p}.mlp_norm.weight"),
            (vec![H], vec![0.97 + 0.01 * l as f32; H]),
        );
        t.insert(
            format!("{p}.attn.wq_du.weight"),
            (vec![Q_DIM, H], det_vec(Q_DIM * H, seed_base + 10, 0.2)),
        );
        t.insert(
            format!("{p}.attn.wk_dv.weight"),
            (vec![KV_DIM, H], det_vec(KV_DIM * H, seed_base + 11, 0.2)),
        );
        t.insert(
            format!("{p}.attn.wv_dv.weight"),
            (vec![KV_DIM, H], det_vec(KV_DIM * H, seed_base + 12, 0.2)),
        );
        t.insert(
            format!("{p}.attn.wo_ud.weight"),
            (vec![H, Q_DIM], det_vec(H * Q_DIM, seed_base + 13, 0.2)),
        );
        t.insert(
            format!("{p}.attn.attn_sink_proj.weight"),
            (vec![N_HEAD, H], det_vec(N_HEAD * H, seed_base + 14, 0.2)),
        );
        t.insert(
            format!("{p}.attn.gate_attn.weight"),
            (vec![Q_DIM, H], det_vec(Q_DIM * H, seed_base + 15, 0.2)),
        );
        t.insert(
            format!("{p}.attn.wr_du.weight"),
            (
                vec![N_HEAD * D_REL, H],
                det_vec(N_HEAD * D_REL * H, seed_base + 16, 0.2),
            ),
        );
        t.insert(
            format!("{p}.attn.q_l2_clip.scale"),
            (vec![N_HEAD, HEAD_DIM], vec![0.9; Q_DIM]),
        );
        t.insert(
            format!("{p}.attn.rel_l2_clip.scale"),
            (vec![N_HEAD, D_REL], vec![0.85; N_HEAD * D_REL]),
        );
        t.insert(
            format!("{p}.attn.rel_logits_proj.proj"),
            (
                vec![D_REL, REL_EXTENT],
                det_vec(D_REL * REL_EXTENT, seed_base + 17, 0.25),
            ),
        );
        t.insert(
            format!("{p}.attn_sconv.weight"),
            (vec![H, 1, N_CONV], det_vec(H * N_CONV, seed_base + 18, 0.2)),
        );
        t.insert(
            format!("{p}.mlp_sconv.weight"),
            (vec![H, 1, N_CONV], det_vec(H * N_CONV, seed_base + 19, 0.2)),
        );
        t.insert(
            format!("{p}.mlp.gate.weight"),
            (vec![N_EXP, H], det_vec(N_EXP * H, seed_base + 20, 0.25)),
        );
        t.insert(
            format!("{p}.mlp.gate.bias"),
            (vec![N_EXP], det_vec(N_EXP, seed_base + 21, 0.1)),
        );
        t.insert(
            format!("{p}.mlp.experts.w13_weight"),
            (
                vec![N_EXP, 2 * INTER, H],
                det_vec(N_EXP * 2 * INTER * H, seed_base + 22, 0.2),
            ),
        );
        t.insert(
            format!("{p}.mlp.experts.w2_weight"),
            (
                vec![N_EXP, H, INTER],
                det_vec(N_EXP * H * INTER, seed_base + 23, 0.2),
            ),
        );

        if (LOOP_START..LOOP_END).contains(&l) {
            for (ci, cname) in ["attn", "k", "v", "mlp"].iter().enumerate() {
                let cseed = seed_base + 100 + (ci as u64) * 10;
                t.insert(
                    format!("{p}.controllers.{cname}.down_weight"),
                    (
                        vec![GATE_RANK, 2 * H],
                        det_vec(GATE_RANK * 2 * H, cseed + 1, 0.3),
                    ),
                );
                t.insert(
                    format!("{p}.controllers.{cname}.gain_weight"),
                    (vec![H, GATE_RANK], det_vec(H * GATE_RANK, cseed + 2, 0.35)),
                );
                t.insert(
                    format!("{p}.controllers.{cname}.forget_weight"),
                    (vec![H, GATE_RANK], det_vec(H * GATE_RANK, cseed + 3, 0.35)),
                );
            }
        }
    }
    t
}

fn write_hf_dir(dir: &Path, tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), hf_config_json()).unwrap();
    std::fs::write(
        dir.join("model.safetensors"),
        build_safetensors_bytes(tensors),
    )
    .unwrap();
}

/// Writes the exact same weights into an `inkling2_loop` GGUF opened by `Inkling2GgufEngine`.
fn write_matching_gguf(path: &Path, w: &Inkling2WorkingWeights) {
    let mut g = GgufV3Writer::new();
    g.add_metadata(
        "general.architecture",
        GgufValue::Str("inkling2_loop".into()),
    );
    g.add_metadata("inkling2_loop.block_count", GgufValue::U32(N_LAYERS as u32));
    g.add_metadata("inkling2_loop.context_length", GgufValue::U32(1_048_576));
    g.add_metadata("inkling2_loop.embedding_length", GgufValue::U32(H as u32));
    g.add_metadata(
        "inkling2_loop.feed_forward_length",
        GgufValue::U32(INTER as u32),
    );
    g.add_metadata(
        "inkling2_loop.expert_feed_forward_length",
        GgufValue::U32(INTER as u32),
    );
    g.add_metadata("inkling2_loop.expert_count", GgufValue::U32(N_EXP as u32));
    g.add_metadata(
        "inkling2_loop.expert_used_count",
        GgufValue::U32(TOP_K as u32),
    );
    g.add_metadata(
        "inkling2_loop.attention.head_count",
        GgufValue::U32(N_HEAD as u32),
    );
    g.add_metadata(
        "inkling2_loop.attention.head_count_kv",
        GgufValue::U32(N_HEAD_KV as u32),
    );
    g.add_metadata(
        "inkling2_loop.attention.key_length",
        GgufValue::U32(HEAD_DIM as u32),
    );
    g.add_metadata(
        "inkling2_loop.attention.value_length",
        GgufValue::U32(HEAD_DIM as u32),
    );
    g.add_metadata(
        "inkling2_loop.attention.layer_norm_rms_epsilon",
        GgufValue::F32(1e-6),
    );
    g.add_metadata("inkling2_loop.attention.sliding_window", GgufValue::U32(8));
    g.add_metadata(
        "inkling2_loop.attention.sliding_window_pattern",
        GgufValue::Array((0..N_LAYERS).map(|l| GgufValue::Bool(l != 3)).collect()),
    );
    g.add_metadata(
        "inkling2_loop.attention.relative_length",
        GgufValue::U32(D_REL as u32),
    );
    g.add_metadata(
        "inkling2_loop.attention.relative_extent",
        GgufValue::U32(REL_EXTENT as u32),
    );
    g.add_metadata("inkling2_loop.attention.qk_clip", GgufValue::F32(12.0));
    g.add_metadata("inkling2_loop.attention.relative_clip", GgufValue::F32(6.0));
    g.add_metadata(
        "inkling2_loop.attention.log_scale_floor",
        GgufValue::U32(16),
    );
    g.add_metadata(
        "inkling2_loop.attention.log_scale_alpha",
        GgufValue::F32(0.15),
    );
    g.add_metadata(
        "inkling2_loop.shortconv.l_cache",
        GgufValue::U32(N_CONV as u32),
    );
    g.add_metadata(
        "inkling2_loop.loop.start",
        GgufValue::U32(LOOP_START as u32),
    );
    g.add_metadata("inkling2_loop.loop.end", GgufValue::U32(LOOP_END as u32));
    g.add_metadata(
        "inkling2_loop.loop.count",
        GgufValue::U32(NUM_PASSES as u32),
    );
    g.add_metadata(
        "inkling2_loop.loop.gate_rank",
        GgufValue::U32(GATE_RANK as u32),
    );
    g.add_metadata("inkling2_loop.loop.varying", GgufValue::Bool(false));
    g.add_metadata(
        "inkling2_loop.attn_res.block_size",
        GgufValue::U32(ATTN_RES_BLOCK as u32),
    );
    g.add_metadata(
        "inkling2_loop.final_logit_softcapping",
        GgufValue::F32(30.0),
    );
    g.add_metadata("inkling2_loop.expert_weights_scale", GgufValue::F32(8.0));
    g.add_metadata("inkling2_loop.activation.situ_beta", GgufValue::F32(4.0));
    g.add_metadata(
        "inkling2_loop.activation.situ_linear_beta",
        GgufValue::F32(25.0),
    );
    g.add_metadata("inkling2_loop.vocab_size", GgufValue::U32(VOCAB as u32));
    g.add_metadata(
        "inkling2_loop.vocab_size_unpadded",
        GgufValue::U32(VOCAB as u32),
    );
    g.add_metadata(
        "tokenizer.ggml.tokens",
        GgufValue::Array(
            (0..VOCAB)
                .map(|i| GgufValue::Str(format!("t{i}")))
                .collect(),
        ),
    );
    g.add_metadata(
        "tokenizer.ggml.token_type",
        GgufValue::Array(
            (0..VOCAB)
                .map(|i| GgufValue::I32(if i == 0 { 3 } else { 1 }))
                .collect(),
        ),
    );
    g.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(0));

    g.add_f32_tensor("token_embd.weight", vec![H, VOCAB], &w.embed_tokens)
        .unwrap();
    g.add_f32_tensor(
        "token_embd_norm.weight",
        vec![H],
        &w.causal_global.embed_norm,
    )
    .unwrap();
    g.add_f32_tensor("output_norm.weight", vec![H], &w.final_norm)
        .unwrap();
    g.add_f32_tensor(
        "output_res_query.weight",
        vec![H],
        &w.causal_global.output_res_query,
    )
    .unwrap();
    g.add_f32_tensor("output.weight", vec![H, VOCAB], &w.lm_head)
        .unwrap();

    for (i, layer) in w.layers.iter().enumerate() {
        let cp = &layer.causal;
        if let Some(ref rq) = cp.attn_res_query {
            let dims = if cp.is_swa { vec![H] } else { vec![H, 3] };
            g.add_f32_tensor(format!("blk.{i}.attn_res_query.weight"), dims, rq)
                .unwrap();
        }
        if cp.is_swa {
            g.add_f32_tensor(
                format!("blk.{i}.attn_norm.weight"),
                vec![H],
                &layer.attn_norm,
            )
            .unwrap();
        } else {
            g.add_f32_tensor(
                format!("blk.{i}.attn_q_inp_norm.weight"),
                vec![H],
                cp.attn_q_inp_norm.as_ref().unwrap(),
            )
            .unwrap();
            g.add_f32_tensor(
                format!("blk.{i}.attn_k_inp_norm.weight"),
                vec![H],
                cp.attn_k_inp_norm.as_ref().unwrap(),
            )
            .unwrap();
            g.add_f32_tensor(
                format!("blk.{i}.attn_v_inp_norm.weight"),
                vec![H],
                cp.attn_v_inp_norm.as_ref().unwrap(),
            )
            .unwrap();
            g.add_f32_tensor(
                format!("blk.{i}.attn_k_conv_proj.weight"),
                vec![H, N_HEAD_KV * N_CONV],
                cp.attn_k_conv_proj.as_ref().unwrap(),
            )
            .unwrap();
            g.add_f32_tensor(
                format!("blk.{i}.attn_v_conv_proj.weight"),
                vec![H, N_HEAD_KV * N_CONV],
                cp.attn_v_conv_proj.as_ref().unwrap(),
            )
            .unwrap();
        }
        g.add_f32_tensor(
            format!("blk.{i}.attn_q.weight"),
            vec![H, Q_DIM],
            &layer.wq_du,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.attn_k.weight"),
            vec![H, KV_DIM],
            &layer.wk_dv,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.attn_v.weight"),
            vec![H, KV_DIM],
            &layer.wv_dv,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.attn_output.weight"),
            vec![Q_DIM, H],
            &layer.wo_ud,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.attn_gate.weight"),
            vec![H, Q_DIM],
            cp.attn_gate_proj.as_ref().unwrap(),
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.attn_rel.weight"),
            vec![H, N_HEAD * D_REL],
            cp.attn_rel_proj.as_ref().unwrap(),
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.attn_sink_proj.weight"),
            vec![H, N_HEAD],
            &cp.attn_sink_proj,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.attn_q_clip.weight"),
            vec![Q_DIM],
            &cp.attn_q_clip,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.attn_rel_clip.weight"),
            vec![N_HEAD * D_REL],
            &cp.attn_rel_clip,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.attn_rel_bias.weight"),
            vec![D_REL, REL_EXTENT],
            &cp.attn_rel_bias,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.attn_k_conv.weight"),
            vec![N_CONV, KV_DIM],
            &cp.attn_k_conv,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.attn_v_conv.weight"),
            vec![N_CONV, KV_DIM],
            &cp.attn_v_conv,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.attn_post_conv.weight"),
            vec![N_CONV, H],
            &cp.attn_post_conv,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.ffn_res_query.weight"),
            vec![H],
            &cp.ffn_res_query,
        )
        .unwrap();
        g.add_f32_tensor(format!("blk.{i}.ffn_norm.weight"), vec![H], &layer.mlp_norm)
            .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.ffn_gate_inp.weight"),
            vec![H, N_EXP],
            &layer.router_weight,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.exp_probs_b.bias"),
            vec![N_EXP],
            &layer.router_bias,
        )
        .unwrap();
        let flat_w13: Vec<f32> = layer.experts_w13.iter().flatten().copied().collect();
        let flat_w2: Vec<f32> = layer.experts_w2.iter().flatten().copied().collect();
        g.add_f32_tensor(
            format!("blk.{i}.ffn_gate_up_exps.weight"),
            vec![H, 2 * INTER, N_EXP],
            &flat_w13,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.ffn_down_exps.weight"),
            vec![INTER, H, N_EXP],
            &flat_w2,
        )
        .unwrap();
        g.add_f32_tensor(
            format!("blk.{i}.ffn_post_conv.weight"),
            vec![N_CONV, H],
            &cp.ffn_post_conv,
        )
        .unwrap();
    }

    for (idx, lw) in w.causal_global.loop_layers.iter().enumerate() {
        let ip = LOOP_START + idx;
        g.add_f32_tensor(
            format!("blk.{ip}.loop_msg_query.weight"),
            vec![H, 4],
            &lw.msg_query,
        )
        .unwrap();
        for (ci, cname) in ["q", "k", "v", "ffn"].iter().enumerate() {
            let c = &lw.ctrls[ci];
            g.add_f32_tensor(
                format!("blk.{ip}.loop_{cname}_ctrl_down.weight"),
                vec![2 * H, GATE_RANK],
                &c.ctrl_down,
            )
            .unwrap();
            g.add_f32_tensor(
                format!("blk.{ip}.loop_{cname}_ctrl_gain.weight"),
                vec![GATE_RANK, H],
                &c.ctrl_gain,
            )
            .unwrap();
            g.add_f32_tensor(
                format!("blk.{ip}.loop_{cname}_ctrl_forget.weight"),
                vec![GATE_RANK, H],
                &c.ctrl_forget,
            )
            .unwrap();
        }
    }
    std::fs::write(path, g.serialize().unwrap()).unwrap();
}

#[test]
fn hf_safetensors_full_load_orientations_and_missing_tensor_fail_closed() {
    let base = std::env::temp_dir().join(format!("tv_ink2_hf_load_{}", std::process::id()));
    let tensors = build_synthetic_hf_tensors();
    write_hf_dir(&base, &tensors);

    let loaded = Inkling2WorkingWeights::open_hf_safetensors(&base, None)
        .expect("complete synthetic HF Inkling-2 directory must load cleanly");

    assert_eq!(loaded.layers.len(), N_LAYERS);
    assert!(loaded.layers[0].causal.is_swa);
    assert!(!loaded.layers[3].causal.is_swa, "layer 3 must be global");
    assert!(loaded.layers[3].causal.attn_k_conv_proj.is_some());
    assert!(loaded.layers[3].causal.attn_v_conv_proj.is_some());
    assert!(loaded.layers[3].causal.attn_q_inp_norm.is_some());
    assert_eq!(
        loaded.layers[3]
            .causal
            .attn_res_query
            .as_ref()
            .unwrap()
            .len(),
        3 * H
    );
    assert_eq!(
        loaded.layers[1]
            .causal
            .attn_res_query
            .as_ref()
            .unwrap()
            .len(),
        H
    );
    assert!(loaded.layers[0].causal.attn_res_query.is_none());

    // Verify rel_logits_proj.proj [d_rel, rel_extent] -> [rel_extent, d_rel] transpose.
    let raw_rel = &tensors["model.llm.layers.0.attn.rel_logits_proj.proj"].1;
    let exp_rel = transpose_rel_bias_drel_by_extent(raw_rel, D_REL, REL_EXTENT).unwrap();
    assert_eq!(loaded.layers[0].causal.attn_rel_bias, exp_rel);

    // Verify global layer static_w [n_conv, kv_dim] lag-0..lag-3 -> chronological [kv_dim, n_conv].
    let raw_k_static = &tensors["model.llm.layers.3.attn.k_sconv.static_w"].1;
    let exp_k_conv = transpose_and_reverse_static_sconv(raw_k_static, N_CONV, KV_DIM).unwrap();
    assert_eq!(loaded.layers[3].causal.attn_k_conv, exp_k_conv);

    // Verify non-zero controllers loaded for core layers.
    let ctrl_norm: f32 = loaded.causal_global.loop_layers[0].ctrls[0]
        .ctrl_gain
        .iter()
        .map(|v| v * v)
        .sum();
    assert!(ctrl_norm > 0.1, "loop controllers must be non-zero");

    // Negative controls: removing ANY required tensor MUST fail closed (never silent zero-fill).
    let required_keys = [
        "model.llm.layers.0.attn.k_sconv.weight",
        "model.llm.layers.3.attn.k_sconv.weight_proj",
        "model.llm.layers.3.q_input_norm.weight",
        "model.llm.layers.2.controllers.attn.gain_weight",
        "model.llm.attn_res.output_query",
        "model.llm.middle_cycle_cross_pass_queries",
        "model.llm.layers.0.attn.rel_logits_proj.proj",
    ];
    for missing_key in required_keys {
        let mut broken = tensors.clone();
        assert!(broken.remove(missing_key).is_some());
        let bad_dir = base.join("broken");
        write_hf_dir(&bad_dir, &broken);
        let err = Inkling2WorkingWeights::open_hf_safetensors(&bad_dir, None)
            .expect_err(&format!("missing {missing_key} must fail closed"));
        assert!(
            matches!(err, CoreError::ArtifactCorrupted(_)),
            "expected ArtifactCorrupted for missing {missing_key}, got {err:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn causal_decode_session_matches_gguf_engine_logits_and_passes_3way_ablation() {
    let base = std::env::temp_dir().join(format!("tv_ink2_hf_parity_{}", std::process::id()));
    let hf_dir = base.join("hf");
    let gguf_path = base.join("inkling2.gguf");
    let tvq_dir = base.join("tvqpack");

    let tensors = build_synthetic_hf_tensors();
    write_hf_dir(&hf_dir, &tensors);
    let weights = Inkling2WorkingWeights::open_hf_safetensors(&hf_dir, None).unwrap();
    write_matching_gguf(&gguf_path, &weights);

    let gguf_engine = Inkling2GgufEngine::open(&gguf_path).unwrap();
    let mut gguf_sess = gguf_engine.start_chat_session();
    let mut causal_sess = Inkling2CausalDecodeSession::new(&weights);

    // 1. Multi-token exact numerical parity (prelude + 3-pass looped core incl. global layer 3 + postlude).
    let seq = [3_u32, 7, 11, 5];
    for (step_idx, &tok) in seq.iter().enumerate() {
        let ref_out = gguf_engine
            .compose_step_token(&mut gguf_sess, tok, true, true, None)
            .unwrap();
        let ref_logits = ref_out.logits.expect("gguf reference logits");
        let got_out = causal_sess
            .step_token(
                &weights,
                tok,
                Inkling2WritebackEvalMode::TrainedEmbedded,
                None,
                None,
                true,
            )
            .unwrap();
        assert_eq!(got_out.logits.len(), ref_logits.len());
        let max_diff = got_out
            .logits
            .iter()
            .zip(ref_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "step {step_idx} logit parity failed: max_diff={max_diff:.6} (got={:?}, ref={:?})",
            &got_out.logits[..6],
            &ref_logits[..6]
        );
    }

    // 2. Export standalone TVQPACK v4 with embedded JEV head + layer=3 pass=2 writeback, reload, and prove 3-way ablation.
    let mut head = JevMoRDecisionHead::try_new_zero_init(H, 4, 2.0, 0.70).unwrap();
    for (idx, w) in head.domain_weight.iter_mut().enumerate() {
        *w += 0.25 * (((idx % 7) as f32) - 3.0) / 3.0;
    }
    for (idx, w) in head.query_weight.iter_mut().enumerate() {
        *w += 0.20 * (((idx % 5) as f32) - 2.0) / 2.0;
    }
    for (idx, w) in head.expert_proj.iter_mut().enumerate() {
        *w += 0.15 * (((idx % 9) as f32) - 4.0) / 4.0;
    }
    let site = WritebackSiteId {
        layer: LOOP_END - 1,
        pass: 2,
        site_name: "loop.pass_end".to_string(),
    };
    let mut wb = ZeroInitGatedWritebackModule::try_new_zero_init(H, 16, site).unwrap();
    wb.gate_alpha = 0.25;
    for (idx, v) in wb.proj_weight.iter_mut().enumerate() {
        *v = (((idx * 13 + 5) % 19) as f32 - 9.0) * 0.08;
    }
    let mut bundle = head
        .to_head_bundle(
            "ink2-parity-head",
            &weights.base_sha256,
            "graph-digest-ink2-parity",
            "obs-digest-ink2-parity",
            "ink2-parity-test",
        )
        .unwrap();
    wb.append_to_head_bundle(&mut bundle).unwrap();

    weights
        .export_to_tvqpack(&tvq_dir, None, Some(&bundle))
        .unwrap();
    let rt = Inkling2FusedRuntime::open_tvqpack_dir(&tvq_dir).unwrap();
    assert_eq!(rt.parent_reads(), 0);
    assert!(
        matches!(
            rt.causal_decode_device(),
            "cpu" | "cuda-resident" | "metal-resident"
        ),
        "unexpected causal_decode_device: {}",
        rt.causal_decode_device()
    );
    let abl = rt
        .run_writeback_ablation_harness("explain tcp three way handshake")
        .unwrap();
    assert!(
        abl.ablation_passed,
        "3-way writeback ablation must pass with real HF controllers loaded: {abl:?}"
    );
    assert!(abl.l2_diff_trained_vs_alpha0 > 1e-4);
    assert!(abl.l2_diff_trained_vs_perturbed_head > 1e-4);

    // 3. Full GPU-resident (Metal/CUDA) vs CPU parity over SWA (`rel` + `gate`) & Global (`gate`
    //    only, `rel=None`) layers with distinct `rel_dim != q_dim` — catches `(rel, gate)` swaps!
    let (gpu_l1, used_gpu) = rt
        .extract_loop1_decision_hidden("explain tcp three way handshake")
        .unwrap();
    let cpu_l1 = rt
        .extract_loop1_decision_hidden_cpu_ref("explain tcp three way handshake")
        .unwrap();
    let l1_diff = gpu_l1
        .iter()
        .zip(cpu_l1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(used_gpu, rt.causal_decode_device() != "cpu");
    if used_gpu {
        assert!(
            l1_diff <= 5e-3,
            "GPU-resident ({}) vs CPU Loop-1 parity failed across SWA+Global rel/gate layers: max_diff={l1_diff:.6}",
            rt.causal_decode_device()
        );
    } else {
        assert_eq!(gpu_l1, cpu_l1);
    }

    let prompt_toks = [3_u32, 7, 11, 5];
    let gpu_fwd = rt
        .forward_causal_tokens_with_mode(&prompt_toks, Inkling2WritebackEvalMode::AblateAlphaZero)
        .unwrap();
    let mut cpu_ref_sess = Inkling2CausalDecodeSession::new(rt.weights());
    let mut cpu_last_logits = Vec::new();
    for (idx, &tok) in prompt_toks.iter().enumerate() {
        let step = cpu_ref_sess
            .step_token(
                rt.weights(),
                tok,
                Inkling2WritebackEvalMode::AblateAlphaZero,
                None,
                None,
                idx + 1 == prompt_toks.len(),
            )
            .unwrap();
        if idx + 1 == prompt_toks.len() {
            cpu_last_logits = step.logits;
        }
    }
    let logit_diff = gpu_fwd
        .logits
        .iter()
        .zip(cpu_last_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let max_abs_logit = cpu_last_logits
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f32, f32::max);
    let gpu_argmax = gpu_fwd
        .logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let cpu_argmax = cpu_last_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    eprintln!(
        "[GPU-vs-CPU parity] device={} l1_diff={l1_diff:.6} logit_max_diff={logit_diff:.6} max_abs_logit={max_abs_logit:.4} gpu_argmax={gpu_argmax} cpu_argmax={cpu_argmax}",
        rt.causal_decode_device()
    );
    assert_eq!(
        gpu_argmax,
        cpu_argmax,
        "GPU-resident ({}) argmax {gpu_argmax} != CPU argmax {cpu_argmax} (max_diff={logit_diff:.6})",
        rt.causal_decode_device()
    );
    // Also verify exact numerical agreement against CPU with BF16-rounded dense weights (< 1e-3),
    // proving the GPU-vs-FP32 delta is strictly BF16 weight rounding and zero kernel/layout drift.
    let round_bf16 = |xs: &mut [f32]| {
        for v in xs.iter_mut() {
            let bits = v.to_bits();
            if (bits & 0x7FFF_FFFF) <= 0x7F80_0000 {
                let lsb = (bits >> 16) & 1;
                let r = bits.wrapping_add(0x7FFF_u32 + lsb) & 0xFFFF_0000;
                *v = f32::from_bits(r);
            }
        }
    };
    let mut bf16_weights = rt.weights().clone();
    round_bf16(&mut bf16_weights.lm_head);
    for l in &mut bf16_weights.layers {
        round_bf16(&mut l.wq_du);
        round_bf16(&mut l.wk_dv);
        round_bf16(&mut l.wv_dv);
        round_bf16(&mut l.wo_ud);
        round_bf16(&mut l.router_weight);
        round_bf16(&mut l.causal.attn_sink_proj);
        if let Some(ref mut r) = l.causal.attn_rel_proj {
            round_bf16(r);
        }
        if let Some(ref mut g) = l.causal.attn_gate_proj {
            round_bf16(g);
        }
    }
    for lw in &mut bf16_weights.causal_global.loop_layers {
        for c in &mut lw.ctrls {
            round_bf16(&mut c.ctrl_down);
            round_bf16(&mut c.ctrl_gain);
            round_bf16(&mut c.ctrl_forget);
        }
    }
    let mut bf16_cpu_sess = Inkling2CausalDecodeSession::new(&bf16_weights);
    let mut bf16_cpu_logits = Vec::new();
    for (idx, &tok) in prompt_toks.iter().enumerate() {
        let step = bf16_cpu_sess
            .step_token(
                &bf16_weights,
                tok,
                Inkling2WritebackEvalMode::AblateAlphaZero,
                None,
                None,
                idx + 1 == prompt_toks.len(),
            )
            .unwrap();
        if idx + 1 == prompt_toks.len() {
            bf16_cpu_logits = step.logits;
        }
    }
    let bf16_diff = gpu_fwd
        .logits
        .iter()
        .zip(bf16_cpu_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!("[GPU-vs-BF16-CPU parity] bf16_max_diff={bf16_diff:.6}");
    if used_gpu {
        assert!(
            bf16_diff <= 1e-3,
            "GPU-resident ({}) vs BF16-rounded CPU parity failed: bf16_diff={bf16_diff:.6}",
            rt.causal_decode_device()
        );
    }
    assert!(
        logit_diff <= 0.15,
        "GPU-resident ({}) vs FP32 CPU full 3-pass causal logit parity failed: max_diff={logit_diff:.6}",
        rt.causal_decode_device()
    );

    let _ = std::fs::remove_dir_all(&base);
}

fn matvec_ref(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows)
        .map(|r| {
            w[r * cols..(r + 1) * cols]
                .iter()
                .zip(x.iter())
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

struct CountingRefAccel<'a> {
    weights: &'a Inkling2WorkingWeights,
    calls_attn: usize,
    calls_wo: usize,
    calls_router: usize,
    calls_moe: usize,
    calls_ctrl: usize,
    calls_lm_head: usize,
}

impl Inkling2CausalComputeAccel for CountingRefAccel<'_> {
    fn device_label(&self) -> &'static str {
        "ref-test-accel"
    }

    fn project_attn_inputs(
        &mut self,
        layer_idx: usize,
        q_in: &[f32],
        k_in: &[f32],
        v_in: &[f32],
    ) -> CoreResult<(
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Option<Vec<f32>>,
        Option<Vec<f32>>,
    )> {
        self.calls_attn += 1;
        let l = &self.weights.layers[layer_idx];
        let cp = &l.causal;
        let q = matvec_ref(&l.wq_du, q_in, Q_DIM, H);
        let k = matvec_ref(&l.wk_dv, k_in, KV_DIM, H);
        let v = matvec_ref(&l.wv_dv, v_in, KV_DIM, H);
        let s = matvec_ref(&cp.attn_sink_proj, q_in, N_HEAD, H);
        let r = cp
            .attn_rel_proj
            .as_deref()
            .map(|rw| matvec_ref(rw, q_in, N_HEAD * D_REL, H));
        let g = cp
            .attn_gate_proj
            .as_deref()
            .map(|gw| matvec_ref(gw, q_in, Q_DIM, H));
        Ok((q, k, v, s, r, g))
    }

    fn project_wo(&mut self, layer_idx: usize, attn_out: &[f32]) -> CoreResult<Vec<f32>> {
        self.calls_wo += 1;
        Ok(matvec_ref(
            &self.weights.layers[layer_idx].wo_ud,
            attn_out,
            H,
            Q_DIM,
        ))
    }

    fn project_router(&mut self, layer_idx: usize, ffn_normed: &[f32]) -> CoreResult<Vec<f32>> {
        self.calls_router += 1;
        Ok(matvec_ref(
            &self.weights.layers[layer_idx].router_weight,
            ffn_normed,
            N_EXP,
            H,
        ))
    }

    fn run_moe_2bit_situ(
        &mut self,
        layer_idx: usize,
        x: &[f32],
        exp_ids: &[usize],
        exp_weights: &[f32],
        situ_beta: f32,
        situ_linear_beta: f32,
    ) -> CoreResult<Vec<f32>> {
        self.calls_moe += 1;
        let l = &self.weights.layers[layer_idx];
        let mut acc = vec![0.0_f32; H];
        for (&eid, &rw) in exp_ids.iter().zip(exp_weights.iter()) {
            let w13 = &l.experts_w13[eid];
            let w2 = &l.experts_w2[eid];
            let mut mid = [0.0_f32; INTER];
            for j in 0..INTER {
                let gv: f32 = w13[j * H..(j + 1) * H]
                    .iter()
                    .zip(x.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                let uv: f32 = w13[(INTER + j) * H..(INTER + j + 1) * H]
                    .iter()
                    .zip(x.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                let sig = 1.0_f32 / (1.0_f32 + (-gv).exp());
                let ga = situ_beta * (gv / situ_beta).tanh() * sig;
                let ua = situ_linear_beta * (uv / situ_linear_beta).tanh();
                mid[j] = ga * ua;
            }
            for (r, dst) in acc.iter_mut().enumerate() {
                let d: f32 = w2[r * INTER..(r + 1) * INTER]
                    .iter()
                    .zip(mid.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                *dst += rw * d;
            }
        }
        Ok(acc)
    }

    fn run_loop_controller(
        &mut self,
        core_idx: usize,
        slot: usize,
        gate_in_2h: &[f32],
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        self.calls_ctrl += 1;
        let c = &self.weights.causal_global.loop_layers[core_idx].ctrls[slot];
        let h = matvec_ref(&c.ctrl_down, gate_in_2h, c.rank, 2 * H);
        Ok((
            matvec_ref(&c.ctrl_gain, &h, H, c.rank),
            matvec_ref(&c.ctrl_forget, &h, H, c.rank),
        ))
    }

    fn project_lm_head(&mut self, final_hidden: &[f32]) -> CoreResult<Vec<f32>> {
        self.calls_lm_head += 1;
        Ok(matvec_ref(&self.weights.lm_head, final_hidden, VOCAB, H))
    }
}

struct FailingAccel;

impl Inkling2CausalComputeAccel for FailingAccel {
    fn device_label(&self) -> &'static str {
        "failing-gpu"
    }
    fn project_attn_inputs(
        &mut self,
        _: usize,
        _: &[f32],
        _: &[f32],
        _: &[f32],
    ) -> CoreResult<(
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Option<Vec<f32>>,
        Option<Vec<f32>>,
    )> {
        Err(CoreError::NumericalFault("injected GPU fault"))
    }
    fn project_wo(&mut self, _: usize, _: &[f32]) -> CoreResult<Vec<f32>> {
        Err(CoreError::NumericalFault("injected GPU fault"))
    }
    fn project_router(&mut self, _: usize, _: &[f32]) -> CoreResult<Vec<f32>> {
        Err(CoreError::NumericalFault("injected GPU fault"))
    }
    fn run_moe_2bit_situ(
        &mut self,
        _: usize,
        _: &[f32],
        _: &[usize],
        _: &[f32],
        _: f32,
        _: f32,
    ) -> CoreResult<Vec<f32>> {
        Err(CoreError::NumericalFault("injected GPU fault"))
    }
    fn run_loop_controller(
        &mut self,
        _: usize,
        _: usize,
        _: &[f32],
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        Err(CoreError::NumericalFault("injected GPU fault"))
    }
    fn project_lm_head(&mut self, _: &[f32]) -> CoreResult<Vec<f32>> {
        Err(CoreError::NumericalFault("injected GPU fault"))
    }
}

#[test]
fn causal_compute_accel_trait_parity_and_fail_closed_fault_propagation() {
    let base = std::env::temp_dir().join(format!("tv_ink2_accel_{}", std::process::id()));
    let tensors = build_synthetic_hf_tensors();
    write_hf_dir(&base, &tensors);
    let weights = Inkling2WorkingWeights::open_hf_safetensors(&base, None).unwrap();

    let mut cpu_sess = Inkling2CausalDecodeSession::new(&weights);
    let mut acc_sess = Inkling2CausalDecodeSession::new(&weights);
    let mut accel = CountingRefAccel {
        weights: &weights,
        calls_attn: 0,
        calls_wo: 0,
        calls_router: 0,
        calls_moe: 0,
        calls_ctrl: 0,
        calls_lm_head: 0,
    };

    for &tok in &[2_u32, 9, 4] {
        let cpu_out = cpu_sess
            .step_token(
                &weights,
                tok,
                Inkling2WritebackEvalMode::TrainedEmbedded,
                None,
                None,
                true,
            )
            .unwrap();
        let acc_out = acc_sess
            .step_token_with_accel(
                &weights,
                tok,
                Inkling2WritebackEvalMode::TrainedEmbedded,
                None,
                None,
                true,
                Some(&mut accel),
            )
            .unwrap();
        let max_diff = cpu_out
            .logits
            .iter()
            .zip(acc_out.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-5, "accel parity diff={max_diff}");
    }
    // 6 physical + 2 extra passes * 2 core layers = 10 effective layers per token * 3 tokens = 30.
    assert_eq!(accel.calls_attn, 30);
    assert_eq!(accel.calls_wo, 30);
    assert_eq!(accel.calls_router, 30);
    assert_eq!(accel.calls_moe, 30);
    assert_eq!(accel.calls_ctrl, 3 * 2 * 2 * 4); // 3 tokens * 2 extra passes * 2 core layers * 4 slots
    assert_eq!(accel.calls_lm_head, 3);

    // Negative control: injected GPU error must fail closed (NEVER silent CPU fallback).
    let mut fail_sess = Inkling2CausalDecodeSession::new(&weights);
    let mut failing = FailingAccel;
    let err = fail_sess
        .step_token_with_accel(
            &weights,
            2,
            Inkling2WritebackEvalMode::TrainedEmbedded,
            None,
            None,
            true,
            Some(&mut failing),
        )
        .expect_err("GPU fault must fail closed");
    assert!(matches!(err, CoreError::NumericalFault(_)));

    // Negative control 2: a buggy accelerator that swaps `(rel, gate)` tuple positions MUST fail
    // closed with `CoreError::InvalidLayout` instead of silently corrupting attention & output gates.
    struct SwappedRelGateAccel<'a>(CountingRefAccel<'a>);
    impl Inkling2CausalComputeAccel for SwappedRelGateAccel<'_> {
        fn device_label(&self) -> &'static str {
            "swapped-rel-gate-bug"
        }
        fn project_attn_inputs(
            &mut self,
            layer_idx: usize,
            q_in: &[f32],
            k_in: &[f32],
            v_in: &[f32],
        ) -> CoreResult<(
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Option<Vec<f32>>,
            Option<Vec<f32>>,
        )> {
            let (q, k, v, sink, rel, gate) =
                self.0.project_attn_inputs(layer_idx, q_in, k_in, v_in)?;
            Ok((q, k, v, sink, gate, rel))
        }
        fn project_wo(&mut self, layer_idx: usize, attn_out: &[f32]) -> CoreResult<Vec<f32>> {
            self.0.project_wo(layer_idx, attn_out)
        }
        fn project_router(&mut self, layer_idx: usize, ffn_normed: &[f32]) -> CoreResult<Vec<f32>> {
            self.0.project_router(layer_idx, ffn_normed)
        }
        fn run_moe_2bit_situ(
            &mut self,
            layer_idx: usize,
            x: &[f32],
            exp_ids: &[usize],
            exp_weights: &[f32],
            situ_beta: f32,
            situ_linear_beta: f32,
        ) -> CoreResult<Vec<f32>> {
            self.0.run_moe_2bit_situ(
                layer_idx,
                x,
                exp_ids,
                exp_weights,
                situ_beta,
                situ_linear_beta,
            )
        }
        fn run_loop_controller(
            &mut self,
            core_idx: usize,
            slot: usize,
            gate_in_2h: &[f32],
        ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
            self.0.run_loop_controller(core_idx, slot, gate_in_2h)
        }
        fn project_lm_head(&mut self, final_hidden: &[f32]) -> CoreResult<Vec<f32>> {
            self.0.project_lm_head(final_hidden)
        }
    }
    let mut swap_sess = Inkling2CausalDecodeSession::new(&weights);
    let mut swapped = SwappedRelGateAccel(CountingRefAccel {
        weights: &weights,
        calls_attn: 0,
        calls_wo: 0,
        calls_router: 0,
        calls_moe: 0,
        calls_ctrl: 0,
        calls_lm_head: 0,
    });
    let swap_err = swap_sess
        .step_token_with_accel(
            &weights,
            2,
            Inkling2WritebackEvalMode::TrainedEmbedded,
            None,
            None,
            true,
            Some(&mut swapped),
        )
        .expect_err("swapped (rel, gate) outputs must fail closed");
    assert!(matches!(swap_err, CoreError::InvalidLayout(_)));

    let _ = std::fs::remove_dir_all(&base);
}

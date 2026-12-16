#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_loader_gguf::GgufV3Writer;

use super::*;

static FAM_TEST_NONCE: AtomicU64 = AtomicU64::new(1);

fn temp_test_dir(tag: &str) -> std::path::PathBuf {
    let n = FAM_TEST_NONCE.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("tv_fam_adapt_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[allow(clippy::too_many_arguments)]
fn write_complete_gguf(
    path: &Path,
    arch: &str,
    family: SupportedModelFamily,
    layers: usize,
    hidden: usize,
    qh: usize,
    kvh: usize,
    exps: usize,
    k: usize,
    ctx: usize,
) {
    let vocab = 16_usize;
    let hd = hidden / qh;
    let q_out = qh * hd;
    let kv_out = kvh * hd;
    let inter = 16_usize;

    let mut w = GgufV3Writer::new();
    w.add_metadata("general.architecture", GgufValue::Str(arch.to_string()));
    w.add_metadata("general.alignment", GgufValue::U32(32));
    w.add_metadata(format!("{arch}.block_count"), GgufValue::U32(layers as u32));
    w.add_metadata(
        format!("{arch}.embedding_length"),
        GgufValue::U32(hidden as u32),
    );
    w.add_metadata(
        format!("{arch}.attention.head_count"),
        GgufValue::U32(qh as u32),
    );
    w.add_metadata(
        format!("{arch}.attention.head_count_kv"),
        GgufValue::U32(kvh as u32),
    );
    w.add_metadata(
        format!("{arch}.attention.key_length"),
        GgufValue::U32(hd as u32),
    );
    w.add_metadata(format!("{arch}.context_length"), GgufValue::U32(ctx as u32));
    if exps > 0 {
        w.add_metadata(format!("{arch}.expert_count"), GgufValue::U32(exps as u32));
        w.add_metadata(
            format!("{arch}.expert_used_count"),
            GgufValue::U32(k as u32),
        );
    }
    if family == SupportedModelFamily::NemotronH {
        w.add_metadata(
            format!("{arch}.hybrid_override_pattern"),
            GgufValue::Str("M*EM".chars().take(layers).collect()),
        );
    }
    let toks: Vec<GgufValue> = (0..vocab)
        .map(|i| GgufValue::Str(format!("t{i}")))
        .collect();
    w.add_metadata("tokenizer.ggml.tokens", GgufValue::Array(toks));

    w.add_f32_tensor(
        "token_embd.weight",
        vec![hidden, vocab],
        &vec![0.1; hidden * vocab],
    )
    .unwrap();
    w.add_f32_tensor("output_norm.weight", vec![hidden], &vec![1.0; hidden])
        .unwrap();
    w.add_f32_tensor(
        "output.weight",
        vec![hidden, vocab],
        &vec![0.1; hidden * vocab],
    )
    .unwrap();

    for l in 0..layers {
        let p = format!("blk.{l}");
        w.add_f32_tensor(
            format!("{p}.attn_norm.weight"),
            vec![hidden],
            &vec![1.0; hidden],
        )
        .unwrap();
        if family != SupportedModelFamily::NemotronH {
            w.add_f32_tensor(
                format!("{p}.ffn_norm.weight"),
                vec![hidden],
                &vec![1.0; hidden],
            )
            .unwrap();
        }
        match family {
            SupportedModelFamily::Qwen4Exp => {
                // Legitimate hybrid: layer 0 complete Gated DeltaNet, layer 1 FullAttn GQA.
                if l % 2 == 0 {
                    let conv_ch = q_out + 2 * kv_out;
                    let conv_k = 4_usize;
                    w.add_f32_tensor(
                        format!("{p}.attn_qkv.weight"),
                        vec![hidden, conv_ch],
                        &vec![0.05; hidden * conv_ch],
                    )
                    .unwrap();
                    w.add_f32_tensor(
                        format!("{p}.attn_gate.weight"),
                        vec![hidden, q_out],
                        &vec![0.05; hidden * q_out],
                    )
                    .unwrap();
                    w.add_f32_tensor(
                        format!("{p}.ssm_alpha.weight"),
                        vec![hidden, qh],
                        &vec![0.05; hidden * qh],
                    )
                    .unwrap();
                    w.add_f32_tensor(
                        format!("{p}.ssm_beta.weight"),
                        vec![hidden, qh],
                        &vec![0.05; hidden * qh],
                    )
                    .unwrap();
                    w.add_f32_tensor(
                        format!("{p}.ssm_conv1d.weight"),
                        vec![conv_k, conv_ch],
                        &vec![0.05; conv_k * conv_ch],
                    )
                    .unwrap();
                    w.add_f32_tensor(format!("{p}.ssm_a"), vec![qh], &vec![-0.5; qh])
                        .unwrap();
                    w.add_f32_tensor(format!("{p}.ssm_dt.bias"), vec![qh], &vec![0.1; qh])
                        .unwrap();
                    w.add_f32_tensor(format!("{p}.ssm_norm.weight"), vec![hd], &vec![1.0; hd])
                        .unwrap();
                    w.add_f32_tensor(
                        format!("{p}.ssm_out.weight"),
                        vec![q_out, hidden],
                        &vec![0.05; q_out * hidden],
                    )
                    .unwrap();
                } else {
                    w.add_f32_tensor(
                        format!("{p}.attn_q.weight"),
                        vec![hidden, q_out],
                        &vec![0.05; hidden * q_out],
                    )
                    .unwrap();
                    w.add_f32_tensor(
                        format!("{p}.attn_k.weight"),
                        vec![hidden, kv_out],
                        &vec![0.05; hidden * kv_out],
                    )
                    .unwrap();
                    w.add_f32_tensor(
                        format!("{p}.attn_v.weight"),
                        vec![hidden, kv_out],
                        &vec![0.05; hidden * kv_out],
                    )
                    .unwrap();
                    w.add_f32_tensor(
                        format!("{p}.attn_output.weight"),
                        vec![q_out, hidden],
                        &vec![0.05; q_out * hidden],
                    )
                    .unwrap();
                }
                w.add_f32_tensor(
                    format!("{p}.ffn_gate_inp.weight"),
                    vec![hidden, exps],
                    &vec![0.05; hidden * exps],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_gate_exps.weight"),
                    vec![hidden, inter, exps],
                    &vec![0.05; hidden * inter * exps],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_up_exps.weight"),
                    vec![hidden, inter, exps],
                    &vec![0.05; hidden * inter * exps],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_down_exps.weight"),
                    vec![inter, hidden, exps],
                    &vec![0.05; inter * hidden * exps],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_gate_shexp.weight"),
                    vec![hidden, inter],
                    &vec![0.05; hidden * inter],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_up_shexp.weight"),
                    vec![hidden, inter],
                    &vec![0.05; hidden * inter],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_down_shexp.weight"),
                    vec![inter, hidden],
                    &vec![0.05; inter * hidden],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_gate_inp_shexp.weight"),
                    vec![hidden],
                    &vec![0.05; hidden],
                )
                .unwrap();
            }
            SupportedModelFamily::DeepSeekV3 => {
                w.add_f32_tensor(
                    format!("{p}.attn_q_a.weight"),
                    vec![hidden, 16],
                    &vec![0.05; hidden * 16],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.attn_q_b.weight"),
                    vec![16, q_out],
                    &vec![0.05; 16 * q_out],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.attn_kv_a_mqa.weight"),
                    vec![hidden, 16],
                    &vec![0.05; hidden * 16],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.attn_kv_b.weight"),
                    vec![16, 2 * kv_out],
                    &vec![0.05; 16 * 2 * kv_out],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.attn_output.weight"),
                    vec![q_out, hidden],
                    &vec![0.05; q_out * hidden],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_gate_inp.weight"),
                    vec![hidden, exps],
                    &vec![0.05; hidden * exps],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_gate_exps.weight"),
                    vec![hidden, inter, exps],
                    &vec![0.05; hidden * inter * exps],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_up_exps.weight"),
                    vec![hidden, inter, exps],
                    &vec![0.05; hidden * inter * exps],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_down_exps.weight"),
                    vec![inter, hidden, exps],
                    &vec![0.05; inter * hidden * exps],
                )
                .unwrap();
            }
            SupportedModelFamily::NemotronH => {
                let role = "M*EM".chars().nth(l).unwrap_or('M');
                match role {
                    'M' => {
                        w.add_f32_tensor(
                            format!("{p}.ssm_in.weight"),
                            vec![hidden, 2 * hidden],
                            &vec![0.05; hidden * 2 * hidden],
                        )
                        .unwrap();
                        w.add_f32_tensor(
                            format!("{p}.ssm_out.weight"),
                            vec![hidden, hidden],
                            &vec![0.05; hidden * hidden],
                        )
                        .unwrap();
                    }
                    '*' => {
                        w.add_f32_tensor(
                            format!("{p}.attn_q.weight"),
                            vec![hidden, q_out],
                            &vec![0.05; hidden * q_out],
                        )
                        .unwrap();
                        w.add_f32_tensor(
                            format!("{p}.attn_k.weight"),
                            vec![hidden, kv_out],
                            &vec![0.05; hidden * kv_out],
                        )
                        .unwrap();
                        w.add_f32_tensor(
                            format!("{p}.attn_v.weight"),
                            vec![hidden, kv_out],
                            &vec![0.05; hidden * kv_out],
                        )
                        .unwrap();
                        w.add_f32_tensor(
                            format!("{p}.attn_output.weight"),
                            vec![q_out, hidden],
                            &vec![0.05; q_out * hidden],
                        )
                        .unwrap();
                    }
                    'E' => {
                        w.add_f32_tensor(
                            format!("{p}.ffn_gate_inp.weight"),
                            vec![hidden, exps],
                            &vec![0.05; hidden * exps],
                        )
                        .unwrap();
                        w.add_f32_tensor(
                            format!("{p}.ffn_up_exps.weight"),
                            vec![hidden, inter, exps],
                            &vec![0.05; hidden * inter * exps],
                        )
                        .unwrap();
                        w.add_f32_tensor(
                            format!("{p}.ffn_down_exps.weight"),
                            vec![inter, hidden, exps],
                            &vec![0.05; inter * hidden * exps],
                        )
                        .unwrap();
                    }
                    _ => {}
                }
            }
            SupportedModelFamily::Qwen3MoE
            | SupportedModelFamily::DeepSeekV41Flash
            | SupportedModelFamily::Mixtral
            | SupportedModelFamily::Inkling2 => {
                w.add_f32_tensor(
                    format!("{p}.attn_q.weight"),
                    vec![hidden, q_out],
                    &vec![0.05; hidden * q_out],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.attn_k.weight"),
                    vec![hidden, kv_out],
                    &vec![0.05; hidden * kv_out],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.attn_v.weight"),
                    vec![hidden, kv_out],
                    &vec![0.05; hidden * kv_out],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.attn_output.weight"),
                    vec![q_out, hidden],
                    &vec![0.05; q_out * hidden],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_gate_inp.weight"),
                    vec![hidden, exps],
                    &vec![0.05; hidden * exps],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_gate_exps.weight"),
                    vec![hidden, inter, exps],
                    &vec![0.05; hidden * inter * exps],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_up_exps.weight"),
                    vec![hidden, inter, exps],
                    &vec![0.05; hidden * inter * exps],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_down_exps.weight"),
                    vec![inter, hidden, exps],
                    &vec![0.05; inter * hidden * exps],
                )
                .unwrap();
            }
            SupportedModelFamily::Qwen2
            | SupportedModelFamily::Qwen35
            | SupportedModelFamily::Llama3
            | SupportedModelFamily::Gemma4
            | SupportedModelFamily::Gemma3
            | SupportedModelFamily::HunYuanDense
            | SupportedModelFamily::Mistral
            | SupportedModelFamily::SenseNovaLoop
            | SupportedModelFamily::Unknown => {
                w.add_f32_tensor(
                    format!("{p}.attn_q.weight"),
                    vec![hidden, q_out],
                    &vec![0.05; hidden * q_out],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.attn_k.weight"),
                    vec![hidden, kv_out],
                    &vec![0.05; hidden * kv_out],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.attn_v.weight"),
                    vec![hidden, kv_out],
                    &vec![0.05; hidden * kv_out],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.attn_output.weight"),
                    vec![q_out, hidden],
                    &vec![0.05; q_out * hidden],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_gate.weight"),
                    vec![hidden, inter],
                    &vec![0.05; hidden * inter],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_up.weight"),
                    vec![hidden, inter],
                    &vec![0.05; hidden * inter],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ffn_down.weight"),
                    vec![inter, hidden],
                    &vec![0.05; inter * hidden],
                )
                .unwrap();
            }
        }
    }

    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, w.serialize().unwrap()).unwrap();
}

fn write_hf_dir(dir: &Path, config_json: &str, tensors: &[(String, Vec<usize>)]) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), config_json).unwrap();
    let vocab: Vec<String> = (0..16).map(|i| format!("\"t{i}\":{i}")).collect();
    fs::write(
        dir.join("tokenizer.json"),
        format!(
            "{{\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[]}}}}",
            vocab.join(",")
        ),
    )
    .unwrap();
    if tensors.is_empty() {
        return;
    }
    let (mut hdr, mut payload) = (String::from("{"), Vec::new());
    for (idx, (name, shape)) in tensors.iter().enumerate() {
        if idx > 0 {
            hdr.push(',');
        }
        let start = payload.len();
        payload.resize(start + shape.iter().product::<usize>() * 4, 0);
        let dims = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        hdr.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{dims}],\"data_offsets\":[{start},{}]}}",
            payload.len()
        ));
    }
    hdr.push('}');
    let hb = hdr.as_bytes();
    let mut st = (hb.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(hb);
    st.extend_from_slice(&payload);
    fs::write(dir.join("model.safetensors"), st).unwrap();
}

#[allow(clippy::too_many_arguments)]
fn build_complete_hf_tensors(
    family: SupportedModelFamily,
    layers: usize,
    hidden: usize,
    qh: usize,
    kvh: usize,
    exps: usize,
    tied_lm_head: bool,
    first_k_dense_replace: usize,
    hybrid_pat: Option<&str>,
) -> Vec<(String, Vec<usize>)> {
    let vocab = 16_usize;
    let hd = hidden / qh;
    let q_out = qh * hd;
    let kv_out = kvh * hd;
    let inter = 16_usize;
    let latent = 16_usize;
    let mut t: Vec<(String, Vec<usize>)> = Vec::new();

    if family == SupportedModelFamily::NemotronH {
        t.push(("backbone.embeddings.weight".into(), vec![vocab, hidden]));
        t.push(("backbone.norm_f.weight".into(), vec![hidden]));
    } else {
        t.push(("model.embed_tokens.weight".into(), vec![vocab, hidden]));
        t.push(("model.norm.weight".into(), vec![hidden]));
    }
    if !tied_lm_head {
        t.push(("lm_head.weight".into(), vec![vocab, hidden]));
    }

    for l in 0..layers {
        if family == SupportedModelFamily::NemotronH {
            t.push((format!("backbone.layers.{l}.norm.weight"), vec![hidden]));
            let ch = hybrid_pat.and_then(|p| p.chars().nth(l)).unwrap_or('M');
            match ch {
                'M' => {
                    t.push((
                        format!("backbone.layers.{l}.mixer.in_proj.weight"),
                        vec![2 * hidden, hidden],
                    ));
                    t.push((
                        format!("backbone.layers.{l}.mixer.out_proj.weight"),
                        vec![hidden, hidden],
                    ));
                    t.push((format!("backbone.layers.{l}.mixer.A_log"), vec![4]));
                }
                '*' | 'A' => {
                    t.push((
                        format!("backbone.layers.{l}.mixer.q_proj.weight"),
                        vec![q_out, hidden],
                    ));
                    t.push((
                        format!("backbone.layers.{l}.mixer.k_proj.weight"),
                        vec![kv_out, hidden],
                    ));
                    t.push((
                        format!("backbone.layers.{l}.mixer.v_proj.weight"),
                        vec![kv_out, hidden],
                    ));
                    t.push((
                        format!("backbone.layers.{l}.mixer.o_proj.weight"),
                        vec![hidden, q_out],
                    ));
                }
                'E' => {
                    t.push((
                        format!("backbone.layers.{l}.mixer.gate.weight"),
                        vec![exps, hidden],
                    ));
                    t.push((
                        format!("backbone.layers.{l}.mixer.fc1_latent_proj.weight"),
                        vec![latent, hidden],
                    ));
                    t.push((
                        format!("backbone.layers.{l}.mixer.fc2_latent_proj.weight"),
                        vec![hidden, latent],
                    ));
                    for e in 0..exps {
                        t.push((
                            format!("backbone.layers.{l}.mixer.experts.{e}.up_proj.weight"),
                            vec![inter, latent],
                        ));
                        t.push((
                            format!("backbone.layers.{l}.mixer.experts.{e}.down_proj.weight"),
                            vec![latent, inter],
                        ));
                    }
                }
                '-' => {
                    t.push((
                        format!("backbone.layers.{l}.mixer.up_proj.weight"),
                        vec![inter, hidden],
                    ));
                    t.push((
                        format!("backbone.layers.{l}.mixer.down_proj.weight"),
                        vec![hidden, inter],
                    ));
                }
                _ => {}
            }
            continue;
        }

        t.push((
            format!("model.layers.{l}.input_layernorm.weight"),
            vec![hidden],
        ));
        t.push((
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            vec![hidden],
        ));

        match family {
            SupportedModelFamily::Qwen4Exp => {
                // Legitimate hybrid: even layer DeltaNet, odd layer FullAttn GQA.
                if l % 2 == 0 {
                    t.push((
                        format!("model.layers.{l}.linear_attn.in_proj_qkvz.weight"),
                        vec![2 * q_out + 2 * kv_out, hidden],
                    ));
                    t.push((
                        format!("model.layers.{l}.linear_attn.out_proj.weight"),
                        vec![hidden, q_out],
                    ));
                } else {
                    t.push((
                        format!("model.layers.{l}.self_attn.q_proj.weight"),
                        vec![q_out, hidden],
                    ));
                    t.push((
                        format!("model.layers.{l}.self_attn.k_proj.weight"),
                        vec![kv_out, hidden],
                    ));
                    t.push((
                        format!("model.layers.{l}.self_attn.v_proj.weight"),
                        vec![kv_out, hidden],
                    ));
                    t.push((
                        format!("model.layers.{l}.self_attn.o_proj.weight"),
                        vec![hidden, q_out],
                    ));
                }
                t.push((
                    format!("model.layers.{l}.mlp.gate.weight"),
                    vec![exps, hidden],
                ));
                for e in 0..exps {
                    t.push((
                        format!("model.layers.{l}.mlp.experts.{e}.gate_proj.weight"),
                        vec![inter, hidden],
                    ));
                    t.push((
                        format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight"),
                        vec![inter, hidden],
                    ));
                    t.push((
                        format!("model.layers.{l}.mlp.experts.{e}.down_proj.weight"),
                        vec![hidden, inter],
                    ));
                }
            }
            SupportedModelFamily::DeepSeekV3 => {
                t.push((
                    format!("model.layers.{l}.self_attn.q_a_proj.weight"),
                    vec![16, hidden],
                ));
                t.push((
                    format!("model.layers.{l}.self_attn.q_b_proj.weight"),
                    vec![q_out, 16],
                ));
                t.push((
                    format!("model.layers.{l}.self_attn.kv_a_proj_with_mqa.weight"),
                    vec![16, hidden],
                ));
                t.push((
                    format!("model.layers.{l}.self_attn.kv_b_proj.weight"),
                    vec![2 * kv_out, 16],
                ));
                t.push((
                    format!("model.layers.{l}.self_attn.o_proj.weight"),
                    vec![hidden, q_out],
                ));
                if l < first_k_dense_replace {
                    t.push((
                        format!("model.layers.{l}.mlp.gate_proj.weight"),
                        vec![inter, hidden],
                    ));
                    t.push((
                        format!("model.layers.{l}.mlp.up_proj.weight"),
                        vec![inter, hidden],
                    ));
                    t.push((
                        format!("model.layers.{l}.mlp.down_proj.weight"),
                        vec![hidden, inter],
                    ));
                } else {
                    t.push((
                        format!("model.layers.{l}.mlp.gate.weight"),
                        vec![exps, hidden],
                    ));
                    for e in 0..exps {
                        t.push((
                            format!("model.layers.{l}.mlp.experts.{e}.gate_proj.weight"),
                            vec![inter, hidden],
                        ));
                        t.push((
                            format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight"),
                            vec![inter, hidden],
                        ));
                        t.push((
                            format!("model.layers.{l}.mlp.experts.{e}.down_proj.weight"),
                            vec![hidden, inter],
                        ));
                    }
                }
            }
            SupportedModelFamily::Mixtral => {
                t.push((
                    format!("model.layers.{l}.self_attn.q_proj.weight"),
                    vec![q_out, hidden],
                ));
                t.push((
                    format!("model.layers.{l}.self_attn.k_proj.weight"),
                    vec![kv_out, hidden],
                ));
                t.push((
                    format!("model.layers.{l}.self_attn.v_proj.weight"),
                    vec![kv_out, hidden],
                ));
                t.push((
                    format!("model.layers.{l}.self_attn.o_proj.weight"),
                    vec![hidden, q_out],
                ));
                t.push((
                    format!("model.layers.{l}.block_sparse_moe.gate.weight"),
                    vec![exps, hidden],
                ));
                for e in 0..exps {
                    t.push((
                        format!("model.layers.{l}.block_sparse_moe.experts.{e}.w1.weight"),
                        vec![inter, hidden],
                    ));
                    t.push((
                        format!("model.layers.{l}.block_sparse_moe.experts.{e}.w3.weight"),
                        vec![inter, hidden],
                    ));
                    t.push((
                        format!("model.layers.{l}.block_sparse_moe.experts.{e}.w2.weight"),
                        vec![hidden, inter],
                    ));
                }
            }
            SupportedModelFamily::Qwen3MoE
            | SupportedModelFamily::DeepSeekV41Flash
            | SupportedModelFamily::Inkling2 => {
                t.push((
                    format!("model.layers.{l}.self_attn.q_proj.weight"),
                    vec![q_out, hidden],
                ));
                t.push((
                    format!("model.layers.{l}.self_attn.k_proj.weight"),
                    vec![kv_out, hidden],
                ));
                t.push((
                    format!("model.layers.{l}.self_attn.v_proj.weight"),
                    vec![kv_out, hidden],
                ));
                t.push((
                    format!("model.layers.{l}.self_attn.o_proj.weight"),
                    vec![hidden, q_out],
                ));
                t.push((
                    format!("model.layers.{l}.mlp.gate.weight"),
                    vec![exps, hidden],
                ));
                for e in 0..exps {
                    t.push((
                        format!("model.layers.{l}.mlp.experts.{e}.gate_proj.weight"),
                        vec![inter, hidden],
                    ));
                    t.push((
                        format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight"),
                        vec![inter, hidden],
                    ));
                    t.push((
                        format!("model.layers.{l}.mlp.experts.{e}.down_proj.weight"),
                        vec![hidden, inter],
                    ));
                }
            }
            SupportedModelFamily::Qwen2
            | SupportedModelFamily::Qwen35
            | SupportedModelFamily::Llama3
            | SupportedModelFamily::Gemma4
            | SupportedModelFamily::Gemma3
            | SupportedModelFamily::HunYuanDense
            | SupportedModelFamily::Mistral
            | SupportedModelFamily::SenseNovaLoop
            | SupportedModelFamily::NemotronH
            | SupportedModelFamily::Unknown => {
                t.push((
                    format!("model.layers.{l}.self_attn.q_proj.weight"),
                    vec![q_out, hidden],
                ));
                t.push((
                    format!("model.layers.{l}.self_attn.k_proj.weight"),
                    vec![kv_out, hidden],
                ));
                t.push((
                    format!("model.layers.{l}.self_attn.v_proj.weight"),
                    vec![kv_out, hidden],
                ));
                t.push((
                    format!("model.layers.{l}.self_attn.o_proj.weight"),
                    vec![hidden, q_out],
                ));
                t.push((
                    format!("model.layers.{l}.mlp.gate_proj.weight"),
                    vec![inter, hidden],
                ));
                t.push((
                    format!("model.layers.{l}.mlp.up_proj.weight"),
                    vec![inter, hidden],
                ));
                t.push((
                    format!("model.layers.{l}.mlp.down_proj.weight"),
                    vec![hidden, inter],
                ));
            }
        }
    }
    t
}

#[test]
fn list_supported_families_covers_all_15_families_with_1m_baseline() {
    let catalog = list_supported_families();
    assert_eq!(catalog.len(), 15);
    for e in &catalog {
        assert_eq!(e.baseline_context_tokens, 1_048_576);
        assert!(e.supports_inspect && e.supports_1m_rope_yarn);
    }
    let doc = parse_json_doc(&supported_families_to_canonical_json()).unwrap();
    assert_eq!(
        doc.get("family_count").and_then(DocValue::as_usize),
        Some(15)
    );
}

#[test]
fn auto_adapt_complete_fixtures_pass_all_10_families_gguf_and_safetensors() {
    let base = temp_test_dir("complete_10");
    // 1. Complete GGUF fixtures for all 10 families.
    for (arch, expected, layers, exps, k, ctx) in [
        ("qwen4exp", SupportedModelFamily::Qwen4Exp, 2, 4, 2, 262_144),
        ("qwen3moe", SupportedModelFamily::Qwen3MoE, 2, 4, 2, 40_960),
        ("qwen2", SupportedModelFamily::Qwen2, 2, 0, 0, 131_072),
        ("llama", SupportedModelFamily::Llama3, 2, 0, 0, 131_072),
        (
            "deepseek2",
            SupportedModelFamily::DeepSeekV3,
            2,
            4,
            2,
            163_840,
        ),
        ("mixtral", SupportedModelFamily::Mixtral, 2, 4, 2, 32_768),
        ("gemma3", SupportedModelFamily::Gemma3, 2, 0, 0, 131_072),
        ("mistral", SupportedModelFamily::Mistral, 2, 0, 0, 32_768),
        (
            "inkling2_loop",
            SupportedModelFamily::Inkling2,
            2,
            4,
            2,
            131_072,
        ),
        (
            "nemotron_h",
            SupportedModelFamily::NemotronH,
            4,
            4,
            2,
            1_048_576,
        ),
    ] {
        let p = base.join(format!("{arch}.gguf"));
        write_complete_gguf(&p, arch, expected, layers, 32, 4, 2, exps, k, ctx);
        let rep = auto_adapt_model_path(&p).unwrap();
        assert_eq!(rep.family, expected);
        assert!(
            rep.preflight_ok,
            "complete GGUF preflight failed for {arch}: {:?}",
            rep.missing_tensors
        );
        assert!(rep.directory_recognized);
        assert!(rep.tensors_bound);
        assert!(!rep.numerically_verified);
        assert!(rep.operation_readiness.inspect);
        assert!(rep.operation_readiness.surgery);
        assert_eq!(rep.operation_readiness.profile, expected.is_moe());
        assert_eq!(
            (
                rep.baseline_context_tokens,
                rep.native_context_length,
                rep.num_experts,
                rep.experts_per_tok
            ),
            (1_048_576, ctx, exps, k)
        );
        assert!(
            rep.kv_bytes_at_1m_q4_0 < rep.kv_bytes_at_1m_q8_0
                && rep.kv_bytes_at_1m_q8_0 < rep.kv_bytes_at_1m_fp16
        );
        assert!(parse_json_doc(&rep.to_canonical_json()).is_ok());
    }

    // 2. Complete SafeTensors HF fixtures for all 10 families (including hybrid Qwen4 & Nemotron-H).
    type HfCompleteSpec<'a> = (
        &'a str,
        &'a str,
        SupportedModelFamily,
        usize,
        usize,
        usize,
        Option<&'a str>,
    );
    let hf_specs: &[HfCompleteSpec<'_>] = &[
        (
            "hf_qwen4",
            r#"{"model_type":"qwen4_moe","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"num_experts":4,"num_experts_per_tok":2,"max_position_embeddings":262144}"#,
            SupportedModelFamily::Qwen4Exp,
            2,
            4,
            0,
            None,
        ),
        (
            "hf_qwen3moe",
            r#"{"model_type":"qwen3_moe","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"num_experts":4,"num_experts_per_tok":2,"max_position_embeddings":40960}"#,
            SupportedModelFamily::Qwen3MoE,
            2,
            4,
            0,
            None,
        ),
        (
            "hf_qwen2",
            r#"{"model_type":"qwen2","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"max_position_embeddings":131072}"#,
            SupportedModelFamily::Qwen2,
            2,
            0,
            0,
            None,
        ),
        (
            "hf_llama3",
            r#"{"model_type":"llama","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"max_position_embeddings":131072}"#,
            SupportedModelFamily::Llama3,
            2,
            0,
            0,
            None,
        ),
        (
            "hf_deepseek_v3",
            r#"{"model_type":"deepseek_v3","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":4,"kv_lora_rank":512,"qk_rope_head_dim":64,"n_routed_experts":4,"num_experts_per_tok":2,"first_k_dense_replace":1,"max_position_embeddings":163840}"#,
            SupportedModelFamily::DeepSeekV3,
            2,
            4,
            1,
            None,
        ),
        (
            "hf_mixtral",
            r#"{"model_type":"mixtral","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"num_local_experts":4,"num_experts_per_tok":2,"max_position_embeddings":32768}"#,
            SupportedModelFamily::Mixtral,
            2,
            4,
            0,
            None,
        ),
        (
            "hf_gemma3",
            r#"{"model_type":"gemma3_text","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"tie_word_embeddings":true,"max_position_embeddings":131072}"#,
            SupportedModelFamily::Gemma3,
            2,
            0,
            0,
            None,
        ),
        (
            "hf_mistral",
            r#"{"model_type":"mistral","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"max_position_embeddings":32768}"#,
            SupportedModelFamily::Mistral,
            2,
            0,
            0,
            None,
        ),
        (
            "hf_inkling2",
            r#"{"model_type":"inkling2_loop","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"num_experts":4,"num_experts_per_tok":2,"max_position_embeddings":131072}"#,
            SupportedModelFamily::Inkling2,
            2,
            4,
            0,
            None,
        ),
        (
            "hf_nemotron_h",
            r#"{"model_type":"nemotron_h","llm_config":{"model_type":"nemotron_h","hidden_size":32,"num_hidden_layers":4,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"moe_latent_size":16,"n_routed_experts":4,"num_experts_per_tok":2,"hybrid_override_pattern":"M*EM","max_position_embeddings":1048576}}"#,
            SupportedModelFamily::NemotronH,
            4,
            4,
            0,
            Some("M*EM"),
        ),
    ];

    for &(sub, cfg, expected, layers, exps, first_k_dense, hybrid_pat) in hf_specs {
        let d = base.join(sub);
        let tied = expected == SupportedModelFamily::Gemma3;
        let kvh = if expected == SupportedModelFamily::DeepSeekV3 {
            4
        } else {
            2
        };
        let tensors = build_complete_hf_tensors(
            expected,
            layers,
            32,
            4,
            kvh,
            exps,
            tied,
            first_k_dense,
            hybrid_pat,
        );
        write_hf_dir(&d, cfg, &tensors);
        let rep = auto_adapt_model_path(&d).unwrap();
        assert_eq!(rep.family, expected);
        assert!(
            rep.preflight_ok,
            "complete HF preflight failed for {sub}: {:?}",
            rep.missing_tensors
        );
        assert!(rep.tensors_bound);
        assert!(rep.directory_recognized);
        assert!(!rep.numerically_verified);
        assert_ne!(rep.readiness, ArtifactReadiness::MetadataOnly);
        if expected == SupportedModelFamily::DeepSeekV3 {
            assert_eq!(rep.kv_bytes_at_1m_fp16, 2 * 576 * 1_048_576 * 2);
        }
        if expected == SupportedModelFamily::NemotronH {
            assert_eq!(rep.kv_layers_effective, 1);
            assert!((rep.yarn_scale_factor_for_1m - 1.0).abs() < 1e-9);
        }
        if expected == SupportedModelFamily::Mixtral {
            assert!((rep.yarn_scale_factor_for_1m - 32.0).abs() < 1e-6);
        }
    }

    let (fp16, q8, q4, _) = project_1m_kv(
        SupportedModelFamily::Llama3,
        80,
        8,
        128,
        None,
        None,
        131_072,
    );
    let (_, tiers) = tier_recommendations(40 * 1024 * 1024 * 1024, fp16, q8, q4);
    assert_eq!(
        tiers[0].recommended_memory_mode,
        RecommendedMemoryMode::SsdKvStreaming
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv19_all_10_incomplete_2layer_fixtures_fail_preflight_and_never_report_executable_or_bound() {
    let base = temp_test_dir("tv19_incomplete_10");

    // Exact TV-19 counterexample: 10 2-layer SafeTensors fixtures missing ALL attention weights
    // and ALL of layer 1 (dense: only embd+norm; MoE: + layer 0 router + 1 slice of 1 expert).
    type IncompleteCase<'a> = (
        &'a str,
        &'a str,
        SupportedModelFamily,
        Vec<(&'a str, &'a [usize])>,
    );
    let incomplete_cases: &[IncompleteCase<'_>] = &[
        (
            "inc_qwen4",
            r#"{"model_type":"qwen4_moe","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"num_experts":8,"num_experts_per_tok":2}"#,
            SupportedModelFamily::Qwen4Exp,
            vec![
                ("model.embed_tokens.weight", &[16, 32]),
                ("model.norm.weight", &[32]),
                ("model.layers.0.mlp.gate.weight", &[8, 32]),
                ("model.layers.0.mlp.experts.0.gate_proj.weight", &[16, 32]),
            ],
        ),
        (
            "inc_qwen3moe",
            r#"{"model_type":"qwen3_moe","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"num_experts":8,"num_experts_per_tok":2}"#,
            SupportedModelFamily::Qwen3MoE,
            vec![
                ("model.embed_tokens.weight", &[16, 32]),
                ("model.norm.weight", &[32]),
                ("model.layers.0.mlp.gate.weight", &[8, 32]),
                ("model.layers.0.mlp.experts.0.gate_proj.weight", &[16, 32]),
            ],
        ),
        (
            "inc_qwen2",
            r#"{"model_type":"qwen2","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2}"#,
            SupportedModelFamily::Qwen2,
            vec![
                ("model.embed_tokens.weight", &[16, 32]),
                ("model.norm.weight", &[32]),
            ],
        ),
        (
            "inc_llama3",
            r#"{"model_type":"llama","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2}"#,
            SupportedModelFamily::Llama3,
            vec![
                ("model.embed_tokens.weight", &[16, 32]),
                ("model.norm.weight", &[32]),
            ],
        ),
        (
            "inc_deepseek_v3",
            r#"{"model_type":"deepseek_v3","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":4,"n_routed_experts":8,"num_experts_per_tok":2}"#,
            SupportedModelFamily::DeepSeekV3,
            vec![
                ("model.embed_tokens.weight", &[16, 32]),
                ("model.norm.weight", &[32]),
                ("model.layers.0.mlp.gate.weight", &[8, 32]),
                ("model.layers.0.mlp.experts.0.gate_proj.weight", &[16, 32]),
            ],
        ),
        (
            "inc_mixtral",
            r#"{"model_type":"mixtral","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"num_local_experts":8,"num_experts_per_tok":2}"#,
            SupportedModelFamily::Mixtral,
            vec![
                ("model.embed_tokens.weight", &[16, 32]),
                ("model.norm.weight", &[32]),
                ("model.layers.0.block_sparse_moe.gate.weight", &[8, 32]),
                (
                    "model.layers.0.block_sparse_moe.experts.0.w1.weight",
                    &[16, 32],
                ),
            ],
        ),
        (
            "inc_gemma3",
            r#"{"model_type":"gemma3_text","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2}"#,
            SupportedModelFamily::Gemma3,
            vec![
                ("model.embed_tokens.weight", &[16, 32]),
                ("model.norm.weight", &[32]),
            ],
        ),
        (
            "inc_mistral",
            r#"{"model_type":"mistral","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2}"#,
            SupportedModelFamily::Mistral,
            vec![
                ("model.embed_tokens.weight", &[16, 32]),
                ("model.norm.weight", &[32]),
            ],
        ),
        (
            "inc_inkling2",
            r#"{"model_type":"inkling2_loop","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"num_experts":8,"num_experts_per_tok":2}"#,
            SupportedModelFamily::Inkling2,
            vec![
                ("model.embed_tokens.weight", &[16, 32]),
                ("model.norm.weight", &[32]),
                ("model.layers.0.mlp.gate.weight", &[8, 32]),
                ("model.layers.0.mlp.experts.0.gate_proj.weight", &[16, 32]),
            ],
        ),
        (
            "inc_nemotron_h",
            r#"{"model_type":"nemotron_h","llm_config":{"model_type":"nemotron_h","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"n_routed_experts":8,"num_experts_per_tok":2,"hybrid_override_pattern":"E*"}}"#,
            SupportedModelFamily::NemotronH,
            vec![
                ("backbone.embeddings.weight", &[16, 32]),
                ("backbone.norm_f.weight", &[32]),
                ("backbone.layers.0.mixer.gate.weight", &[8, 32]),
                (
                    "backbone.layers.0.mixer.experts.0.up_proj.weight",
                    &[16, 32],
                ),
            ],
        ),
    ];

    assert_eq!(incomplete_cases.len(), 10);
    for (sub, cfg, expected, tensors) in incomplete_cases {
        let d = base.join(sub);
        let owned: Vec<(String, Vec<usize>)> = tensors
            .iter()
            .map(|(n, s)| ((*n).to_string(), s.to_vec()))
            .collect();
        write_hf_dir(&d, cfg, &owned);
        let rep = auto_adapt_model_path(&d).unwrap();
        assert_eq!(rep.family, *expected);
        assert!(
            rep.directory_recognized,
            "{sub} directory/family should still be recognized"
        );
        assert!(
            !rep.preflight_ok,
            "incomplete 2-layer fixture {sub} MUST fail preflight!"
        );
        assert!(
            !rep.tensors_bound,
            "incomplete fixture {sub} MUST NOT claim tensors_bound=true"
        );
        assert_eq!(
            rep.readiness,
            ArtifactReadiness::MetadataOnly,
            "incomplete fixture {sub} MUST NOT be Executable or TensorsBound, got {:?}",
            rep.readiness
        );
        assert!(rep.operation_readiness.inspect);
        assert!(!rep.operation_readiness.infer);
        assert!(!rep.operation_readiness.profile);
        assert!(!rep.operation_readiness.surgery);
        assert!(!rep.numerically_verified);
        assert!(
            rep.missing_tensors.iter().any(|m| m.contains("layer.1")),
            "{sub} missing_tensors must explicitly localize missing layer.1: {:?}",
            rep.missing_tensors
        );
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv19_single_deleted_tensor_and_corrupted_shape_fail_with_exact_localization() {
    let base = temp_test_dir("tv19_mutation");
    let cfg = r#"{"model_type":"mixtral","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"num_local_experts":4,"num_experts_per_tok":2}"#;
    let complete = build_complete_hf_tensors(
        SupportedModelFamily::Mixtral,
        2,
        32,
        4,
        2,
        4,
        false,
        0,
        None,
    );

    // 1. Deleting one expert projection (`experts.3.w2.weight` on layer 1) fails with exact localization.
    let mut drop_exp = complete.clone();
    drop_exp.retain(|(n, _)| n != "model.layers.1.block_sparse_moe.experts.3.w2.weight");
    let d1 = base.join("drop_exp3_w2");
    write_hf_dir(&d1, cfg, &drop_exp);
    let r1 = auto_adapt_model_path(&d1).unwrap();
    assert!(!r1.preflight_ok && r1.readiness == ArtifactReadiness::MetadataOnly);
    assert!(
        r1.missing_tensors
            .iter()
            .any(|m| m.contains("layer.1") && m.contains("experts.3.w2.weight")),
        "expected exact localization for deleted expert 3 w2, got {:?}",
        r1.missing_tensors
    );

    // 2. Corrupting `k_proj.weight` shape on layer 0 fails with exact localization.
    let mut bad_shape = complete.clone();
    for (n, s) in &mut bad_shape {
        if n == "model.layers.0.self_attn.k_proj.weight" {
            *s = vec![16, 16]; // wrong in_dim (expected 32)
        }
    }
    let d2 = base.join("bad_k_shape");
    write_hf_dir(&d2, cfg, &bad_shape);
    let r2 = auto_adapt_model_path(&d2).unwrap();
    assert!(!r2.preflight_ok && r2.readiness == ArtifactReadiness::MetadataOnly);
    assert!(
        r2.missing_tensors
            .iter()
            .any(|m| m.contains("layer.0") && m.contains("k_proj.weight")),
        "expected exact localization for corrupt k_proj shape, got {:?}",
        r2.missing_tensors
    );

    // 3. Dropping `lm_head.weight` when `tie_word_embeddings` is NOT true fails;
    //    enabling `tie_word_embeddings: true` passes cleanly!
    let mut no_lm = complete;
    no_lm.retain(|(n, _)| n != "lm_head.weight");
    let d3 = base.join("missing_lm_untied");
    write_hf_dir(&d3, cfg, &no_lm);
    let r3 = auto_adapt_model_path(&d3).unwrap();
    assert!(!r3.preflight_ok && r3.missing_tensors.iter().any(|m| m.contains("lm_head")));

    let cfg_tied = r#"{"model_type":"mixtral","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"num_local_experts":4,"num_experts_per_tok":2,"tie_word_embeddings":true}"#;
    let d4 = base.join("legit_tied_lm");
    write_hf_dir(&d4, cfg_tied, &no_lm);
    let r4 = auto_adapt_model_path(&d4).unwrap();
    assert!(
        r4.preflight_ok,
        "legitimate tie_word_embeddings=true must not be falsely rejected: {:?}",
        r4.missing_tensors
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv13_family_auto_adapter_matches_qwen4_strict_preflight_and_open_on_hc_and_gdn_removals() {
    use crate::qwen4_gguf::{Qwen4ExpGgufEngine, Qwen4MemoryMode};
    use crate::qwen4_surgery::preflight_qwen4_gguf_strict;

    let base = temp_test_dir("tv13_hc_gdn_parity");
    let full_dir = crate::qwen4_resident_wire::tests::write_full_hc_ple_qwen4exp("fam_tv13_hc_gdn");
    let full_gguf = full_dir.join("qwen4-full-hc-ple.gguf");

    let clone_without = |drop_name: &str, out_file: &Path| {
        let reader = ShardedGgufReader::open(&full_gguf).unwrap();
        let mut writer = GgufV3Writer::new();
        for (k, v) in reader.metadata() {
            if !k.starts_with("split.") {
                writer.add_metadata(k.clone(), v.clone());
            }
        }
        let names: Vec<String> = reader.tensor_names().map(ToOwned::to_owned).collect();
        for name in names {
            if name == drop_name {
                continue;
            }
            let loc = reader.tensor_info(&name).unwrap();
            let raw = reader.read_tensor_subrange(&name, 0, loc.byte_len).unwrap();
            writer
                .add_raw_tensor(name, loc.dims.clone(), loc.ggml_type, raw)
                .unwrap();
        }
        fs::write(out_file, writer.serialize().unwrap()).unwrap();
    };

    // Baseline passes all three entrypoints.
    let base_rep = auto_adapt_model_path(&full_gguf).unwrap();
    assert!(base_rep.preflight_ok, "{:?}", base_rep.missing_tensors);
    assert_eq!(base_rep.readiness, ArtifactReadiness::Executable);
    assert!(preflight_qwen4_gguf_strict(&full_gguf).is_ok());
    assert!(
        Qwen4ExpGgufEngine::open_with_mode_strict_cpu(&full_gguf, Qwen4MemoryMode::FullResident)
            .is_ok()
    );

    // Every HC and GDN contradiction reported in TV-13 audit must be rejected consistently across
    // family_auto_adapter, preflight_qwen4_gguf_strict, and Qwen4ExpGgufEngine::open_with_mode_strict*.
    for drop_name in [
        "output_hc_down.weight",
        "output_hc_up.weight",
        "output_hc_norm.weight",
        "blk.0.hc_attn_norm.weight",
        "blk.0.hc_ffn_norm.weight",
        "blk.1.hc_ffn_norm.weight",
        "blk.0.ssm_ba.weight",
        "blk.0.ssm_norm.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_a",
        "blk.0.ssm_dt.bias",
    ] {
        let mut_path = base.join(format!("drop_{}.gguf", drop_name.replace('.', "_")));
        clone_without(drop_name, &mut_path);
        let adapt = auto_adapt_model_path(&mut_path).unwrap();
        let pre = preflight_qwen4_gguf_strict(&mut_path);
        let open =
            Qwen4ExpGgufEngine::open_with_mode_strict_cpu(&mut_path, Qwen4MemoryMode::FullResident);
        assert!(
            !adapt.preflight_ok && adapt.readiness == ArtifactReadiness::MetadataOnly,
            "adapter must reject missing `{drop_name}`, got preflight_ok={} readiness={:?}",
            adapt.preflight_ok,
            adapt.readiness
        );
        assert!(
            adapt.missing_tensors.iter().any(|m| m.contains(drop_name)),
            "adapter missing_tensors must name `{drop_name}`, got {:?}",
            adapt.missing_tensors
        );
        assert!(
            pre.is_err() && pre.as_ref().unwrap_err().to_string().contains(drop_name),
            "preflight_qwen4_gguf_strict must reject missing `{drop_name}`, got {:?}",
            pre
        );
        assert!(
            open.is_err() && open.as_ref().unwrap_err().to_string().contains(drop_name),
            "open_with_mode_strict_cpu must reject missing `{drop_name}`, got {:?}",
            open
        );
    }

    let _ = fs::remove_dir_all(&full_dir);
    let _ = fs::remove_dir_all(&base);
}

#![allow(clippy::unwrap_used)]
use crate::metal_gpu_exec::f32_to_f16_bits;
use crate::metal_qwen4_resident::{
    MetalResidentQwen4Session, Qwen4AttnUpload, Qwen4DeltaNetUpload, Qwen4ExpertTensorSpec,
    Qwen4FullAttnUpload, Qwen4HcUpload, Qwen4LayerUpload, Qwen4MoEUpload, Qwen4ModelUpload,
    Qwen4PleUpload, Qwen4QuantKind, Qwen4QuantMatrixSpec, Qwen4ResidentConfig, repack_q8_0_to_q4_0,
};

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let unit = ((v >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            unit * scale
        })
        .collect()
}

fn pack_quant_matrix(
    rows: usize,
    cols: usize,
    seed: u64,
    scale: f32,
    use_q4_0: bool,
) -> Qwen4QuantMatrixSpec {
    assert_eq!(cols % 32, 0);
    let vals = det_vec(rows * cols, seed, scale);
    let mut raw_bytes = Vec::with_capacity(rows * (cols / 32) * 34);
    for blk in vals.chunks_exact(32) {
        let max_abs = blk.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        let d = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        raw_bytes.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        for &v in blk {
            raw_bytes.push((v * inv_d).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    if use_q4_0 {
        let q4 = repack_q8_0_to_q4_0(&raw_bytes, rows, cols).unwrap();
        Qwen4QuantMatrixSpec {
            rows,
            cols,
            kind: Qwen4QuantKind::Q4_0,
            raw_bytes: q4,
        }
    } else {
        Qwen4QuantMatrixSpec {
            rows,
            cols,
            kind: Qwen4QuantKind::Q8_0,
            raw_bytes,
        }
    }
}

fn pack_f32_experts(
    n: usize,
    rows: usize,
    cols: usize,
    seed: u64,
    scale: f32,
) -> Qwen4ExpertTensorSpec {
    let vals = det_vec(n * rows * cols, seed, scale);
    let mut raw_bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        raw_bytes.extend_from_slice(&v.to_le_bytes());
    }
    Qwen4ExpertTensorSpec {
        num_experts: n,
        rows,
        cols,
        kind: Qwen4QuantKind::F32,
        raw_bytes,
    }
}

fn build_tiny_qwen4(use_q4_0: bool, max_seq_len: usize) -> Qwen4ModelUpload {
    let cfg = Qwen4ResidentConfig {
        num_layers: 2,
        hidden_size: 64,
        hc_count: 4,
        hc_low_rank: 32,
        vocab_size: 128,
        max_seq_len,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
        partial_rotary_dim: 8,
        full_attn_heads: 4,
        full_attn_kv_heads: 2,
        full_attn_head_dim: 16,
        deltanet_num_k_heads: 2,
        deltanet_num_v_heads: 4,
        deltanet_k_dim: 16,
        deltanet_v_dim: 16,
        deltanet_conv_kernel: 4,
        num_experts: 16,
        expert_top_k: 4,
        expert_ffn_dim: 32,
        shared_ffn_dim: 32,
        ple_layer_idx: Some(1),
        ple_conv_kernel: 4,
        ple_conv_dilation: 3,
    };
    let hc_dim = cfg.hc_count * cfg.hidden_size;

    let make_hc = |seed: u64, inject_rows: usize| Qwen4HcUpload {
        norm: vec![1.0_f32; hc_dim],
        down_inject: pack_quant_matrix(cfg.hc_low_rank + inject_rows, hc_dim, seed, 0.1, use_q4_0),
        up: pack_quant_matrix(hc_dim, cfg.hc_low_rank, seed + 1, 0.1, use_q4_0),
    };

    let make_moe = |seed: u64| Qwen4MoEUpload {
        router_w: det_vec(cfg.num_experts * cfg.hidden_size, seed, 0.1),
        shexp_gate_inp: det_vec(cfg.hidden_size, seed + 1, 0.1),
        gate_exps: pack_f32_experts(
            cfg.num_experts,
            cfg.expert_ffn_dim,
            cfg.hidden_size,
            seed + 2,
            0.08,
        ),
        up_exps: pack_f32_experts(
            cfg.num_experts,
            cfg.expert_ffn_dim,
            cfg.hidden_size,
            seed + 3,
            0.08,
        ),
        down_exps: pack_f32_experts(
            cfg.num_experts,
            cfg.hidden_size,
            cfg.expert_ffn_dim,
            seed + 4,
            0.08,
        ),
        shexp_gate: pack_quant_matrix(
            cfg.shared_ffn_dim,
            cfg.hidden_size,
            seed + 5,
            0.08,
            use_q4_0,
        ),
        shexp_up: pack_quant_matrix(
            cfg.shared_ffn_dim,
            cfg.hidden_size,
            seed + 6,
            0.08,
            use_q4_0,
        ),
        shexp_down: pack_quant_matrix(
            cfg.hidden_size,
            cfg.shared_ffn_dim,
            seed + 7,
            0.08,
            use_q4_0,
        ),
    };

    let k_total = cfg.deltanet_num_k_heads * cfg.deltanet_k_dim;
    let v_total = cfg.deltanet_num_v_heads * cfg.deltanet_v_dim;
    let conv_ch = 2 * k_total + v_total;
    let layer0 = Qwen4LayerUpload {
        hc_attn: make_hc(10, cfg.hc_count),
        ple: None,
        attn: Qwen4AttnUpload::DeltaNet(Qwen4DeltaNetUpload {
            qkv_gate: pack_quant_matrix(conv_ch + v_total, cfg.hidden_size, 20, 0.08, use_q4_0),
            beta_alpha: pack_quant_matrix(
                2 * cfg.deltanet_num_v_heads,
                cfg.hidden_size,
                21,
                0.08,
                use_q4_0,
            ),
            conv1d: det_vec(conv_ch * cfg.deltanet_conv_kernel, 22, 0.1),
            ssm_a: vec![-0.5_f32; cfg.deltanet_num_v_heads],
            dt_bias: vec![0.1_f32; cfg.deltanet_num_v_heads],
            ssm_norm: vec![1.0_f32; cfg.deltanet_v_dim],
            ssm_out: pack_quant_matrix(cfg.hidden_size, v_total, 23, 0.08, use_q4_0),
        }),
        hc_ffn: make_hc(30, cfg.hc_count),
        moe: make_moe(40),
    };

    let q_total = cfg.full_attn_heads * cfg.full_attn_head_dim;
    let kv_total = cfg.full_attn_kv_heads * cfg.full_attn_head_dim;
    let ple_in_dim = 64_usize;
    let layer1 = Qwen4LayerUpload {
        hc_attn: make_hc(50, cfg.hc_count),
        ple: Some(Qwen4PleUpload {
            key: det_vec(hc_dim * ple_in_dim, 60, 0.08),
            value: det_vec(cfg.hidden_size * ple_in_dim, 61, 0.08),
            norm_key: vec![1.0_f32; hc_dim],
            norm_query: vec![1.0_f32; hc_dim],
            norm_conv: vec![1.0_f32; hc_dim],
            conv1d: det_vec(hc_dim * cfg.ple_conv_kernel, 62, 0.1),
        }),
        attn: Qwen4AttnUpload::FullAttn(Qwen4FullAttnUpload {
            wq: pack_quant_matrix(2 * q_total, cfg.hidden_size, 70, 0.08, use_q4_0),
            wk: pack_quant_matrix(kv_total, cfg.hidden_size, 71, 0.08, use_q4_0),
            wv: pack_quant_matrix(kv_total, cfg.hidden_size, 72, 0.08, use_q4_0),
            wo: pack_quant_matrix(cfg.hidden_size, q_total, 73, 0.08, use_q4_0),
            q_norm: vec![1.0_f32; cfg.full_attn_head_dim],
            k_norm: vec![1.0_f32; cfg.full_attn_head_dim],
        }),
        hc_ffn: make_hc(80, cfg.hc_count),
        moe: make_moe(90),
    };

    Qwen4ModelUpload {
        config: cfg.clone(),
        layers: vec![layer0, layer1],
        output_hc: make_hc(100, 0),
        output_weight: pack_quant_matrix(cfg.vocab_size, cfg.hidden_size, 110, 0.15, use_q4_0),
    }
}

fn argmax(xs: &[f32]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i)
}

fn assert_prefill16_parity(use_q4_0: bool, n_prompt: usize) {
    let max_seq = (n_prompt + 16).max(32);
    let mut sess_seq = MetalResidentQwen4Session::new(build_tiny_qwen4(use_q4_0, max_seq)).unwrap();
    let mut sess_b64 = MetalResidentQwen4Session::new(build_tiny_qwen4(use_q4_0, max_seq)).unwrap();

    let hidden = 64_usize;
    let ple_dim = 64_usize;
    let toks: Vec<Vec<f32>> = (0..=n_prompt)
        .map(|t| det_vec(hidden, 500 + t as u64, 0.3))
        .collect();
    let ples: Vec<Vec<f32>> = (0..=n_prompt)
        .map(|t| det_vec(ple_dim, 900 + t as u64, 0.25))
        .collect();

    for t in 0..n_prompt {
        sess_seq
            .step_token_prefill_only(&toks[t], Some(&ples[t]), t)
            .unwrap();
    }
    let logits_seq = sess_seq
        .step_token_logits(&toks[n_prompt], Some(&ples[n_prompt]), n_prompt)
        .unwrap();

    let tok_refs: Vec<&[f32]> = toks[..n_prompt].iter().map(Vec::as_slice).collect();
    let ple_refs: Vec<Option<&[f32]>> = ples[..n_prompt]
        .iter()
        .map(|v| Some(v.as_slice()))
        .collect();
    sess_b64
        .prefill_tokens_batch(&tok_refs, &ple_refs, 0)
        .unwrap();
    let logits_b64 = sess_b64
        .step_token_logits(&toks[n_prompt], Some(&ples[n_prompt]), n_prompt)
        .unwrap();

    let id_seq = argmax(&logits_seq);
    let id_b64 = argmax(&logits_b64);
    let max_diff = logits_seq
        .iter()
        .zip(logits_b64.iter())
        .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert_eq!(
        id_seq, id_b64,
        "greedy token mismatch (q4_0={use_q4_0}, n_prompt={n_prompt}): seq={id_seq}, b64={id_b64}, max_diff={max_diff}"
    );
    assert!(
        max_diff <= 1e-3,
        "max logit abs diff exceeded 1e-3 (q4_0={use_q4_0}, n_prompt={n_prompt}): {max_diff}"
    );
}

#[test]
fn gpu_prefill16_parity_q8_0_and_q4_0() {
    for n_prompt in [16_usize, 64, 80, 256] {
        assert_prefill16_parity(false, n_prompt);
        assert_prefill16_parity(true, n_prompt);
    }
}

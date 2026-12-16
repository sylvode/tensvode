//! Unit tests for `Qwen35DenseRuntime` (batched Metal 4 prefill, in-register DeltaNet,
//! prefix snapshot capture/restore, and concurrent 2-slot shared-weight parity).

#![allow(clippy::unwrap_used)]

use crate::metal_qwen4_resident::*;
use crate::metal_qwen4_resident_types::validate_qwen35_dense_upload;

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

fn pack_f32_mat(rows: usize, cols: usize, seed: u64, scale: f32) -> Qwen4QuantMatrixSpec {
    let vals = det_vec(rows * cols, seed, scale);
    let mut raw_bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        raw_bytes.extend_from_slice(&v.to_le_bytes());
    }
    Qwen4QuantMatrixSpec {
        rows,
        cols,
        kind: Qwen4QuantKind::F32,
        raw_bytes,
    }
}

fn build_tiny_qwen35_dense_upload() -> Qwen35DenseModelUpload {
    let cfg = Qwen35DenseConfig {
        num_layers: 2,
        hidden_size: 64,
        ffn_dim: 96,
        vocab_size: 128,
        max_seq_len: 32,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
        partial_rotary_dim: 8,
        rope_neox: true,
        full_attn_heads: 4,
        full_attn_kv_heads: 2,
        full_attn_head_dim: 16,
        deltanet_num_k_heads: 2,
        deltanet_num_v_heads: 4,
        deltanet_k_dim: 16,
        deltanet_v_dim: 16,
        deltanet_conv_kernel: 4,
        deltanet_silu_gate: true,
        deltanet_grouped_k_heads: true,
    };
    let k_total = cfg.deltanet_num_k_heads * cfg.deltanet_k_dim;
    let v_total = cfg.deltanet_num_v_heads * cfg.deltanet_v_dim;
    let conv_ch = 2 * k_total + v_total;
    let q_total = cfg.full_attn_heads * cfg.full_attn_head_dim;
    let kv_total = cfg.full_attn_kv_heads * cfg.full_attn_head_dim;

    let make_ffn = |seed: u64| Qwen35DenseFfnUpload {
        gate: pack_f32_mat(cfg.ffn_dim, cfg.hidden_size, seed, 0.08),
        up: pack_f32_mat(cfg.ffn_dim, cfg.hidden_size, seed + 1, 0.08),
        down: pack_f32_mat(cfg.hidden_size, cfg.ffn_dim, seed + 2, 0.08),
    };

    let layer0 = Qwen35DenseLayerUpload {
        attn_norm: vec![1.0_f32; cfg.hidden_size],
        attn: Qwen35AttnUpload::DeltaNet(Qwen35DeltaNetUpload {
            qkv: pack_f32_mat(conv_ch, cfg.hidden_size, 10, 0.08),
            gate: Some(pack_f32_mat(v_total, cfg.hidden_size, 11, 0.08)),
            beta_alpha: pack_f32_mat(2 * cfg.deltanet_num_v_heads, cfg.hidden_size, 12, 0.08),
            conv1d: det_vec(conv_ch * cfg.deltanet_conv_kernel, 13, 0.1),
            ssm_a: vec![-0.05_f32; cfg.deltanet_num_v_heads],
            dt_bias: vec![0.1_f32; cfg.deltanet_num_v_heads],
            ssm_norm: vec![0.9_f32; cfg.deltanet_v_dim],
            ssm_out: pack_f32_mat(cfg.hidden_size, v_total, 14, 0.08),
        }),
        ffn_norm: vec![1.0_f32; cfg.hidden_size],
        ffn: make_ffn(20),
    };
    let layer1 = Qwen35DenseLayerUpload {
        attn_norm: vec![1.0_f32; cfg.hidden_size],
        attn: Qwen35AttnUpload::FullAttn(Qwen4FullAttnUpload {
            wq: pack_f32_mat(2 * q_total, cfg.hidden_size, 30, 0.08),
            wk: pack_f32_mat(kv_total, cfg.hidden_size, 31, 0.08),
            wv: pack_f32_mat(kv_total, cfg.hidden_size, 32, 0.08),
            wo: pack_f32_mat(cfg.hidden_size, q_total, 33, 0.08),
            q_norm: vec![1.1_f32; cfg.full_attn_head_dim],
            k_norm: vec![1.1_f32; cfg.full_attn_head_dim],
        }),
        ffn_norm: vec![1.0_f32; cfg.hidden_size],
        ffn: make_ffn(40),
    };
    Qwen35DenseModelUpload {
        config: cfg,
        layers: vec![layer0, layer1],
        output_norm: vec![1.2_f32; 64],
        output_weight: pack_f32_mat(128, 64, 50, 0.12),
    }
}

#[test]
fn tiny_qwen35_dense_upload_validates() {
    let upload = build_tiny_qwen35_dense_upload();
    validate_qwen35_dense_upload(&upload).unwrap();
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[test]
fn tiny_2layer_qwen35_dense_metal_logits_argmax_and_batch_prefill_parity() {
    let upload = build_tiny_qwen35_dense_upload();
    let mut session = MetalResidentQwen4Session::new_qwen35_dense(upload).unwrap();
    assert!(session.is_qwen35_dense());
    assert!(session.total_kv_cache_bytes() > 0);

    let embs: Vec<Vec<f32>> = (0..6).map(|t| det_vec(64, 500 + t as u64, 0.5)).collect();
    let mut expected_ids = Vec::with_capacity(6);
    let mut expected_logits = Vec::with_capacity(6);
    for (pos, emb) in embs.iter().enumerate() {
        let logits = session.step_token_logits(emb, None, pos).unwrap();
        assert_eq!(logits.len(), 128);
        assert!(logits.iter().all(|v| v.is_finite()));
        let (best, _) =
            logits
                .iter()
                .enumerate()
                .fold((0_usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                });
        expected_ids.push(best as u32);
        expected_logits.push(logits);
    }

    session.reset_state();
    for (pos, emb) in embs.iter().enumerate() {
        let gpu_id = session.step_token_argmax(emb, None, pos).unwrap();
        assert_eq!(gpu_id, expected_ids[pos], "argmax mismatch at pos {pos}");
    }

    // Batched 5-token prefill + 6th token logits parity (exercises multi-token conv/DN/GQA).
    session.reset_state();
    let refs: Vec<&[f32]> = embs[..5].iter().map(Vec::as_slice).collect();
    session.prefill_tokens_qwen35_dense(&refs, 0).unwrap();
    let batch_logits = session.step_token_logits(&embs[5], None, 5).unwrap();
    let max_diff = batch_logits
        .iter()
        .zip(&expected_logits[5])
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-4, "batch prefill logits max_diff={max_diff}");

    // Prefix snapshot capture + restore parity.
    session.reset_state();
    let prefix_refs: Vec<&[f32]> = embs[..2].iter().map(Vec::as_slice).collect();
    session
        .prefill_tokens_qwen35_dense(&prefix_refs, 0)
        .unwrap();
    let snap = session.capture_prefix_snapshot(2, 7).unwrap();
    assert!(snap.approx_bytes() > 0);
    session.reset_state();
    let _ = session.step_token_argmax(&embs[3], None, 0).unwrap();
    session.restore_prefix_snapshot(&snap, 7).unwrap();
    let tail_refs: Vec<&[f32]> = embs[2..5].iter().map(Vec::as_slice).collect();
    session.prefill_tokens_qwen35_dense(&tail_refs, 2).unwrap();
    let restored_id = session.step_token_argmax(&embs[5], None, 5).unwrap();
    assert_eq!(
        restored_id, expected_ids[5],
        "qwen35 dense prefix snapshot restore parity mismatch"
    );

    // Concurrent 2-slot shared-weight execution via Qwen35SlotFactory (zero cross-slot bleed).
    let factory = session.slot_factory_qwen35().unwrap();
    let mut slot_b = factory.create_slot().unwrap();
    let embs_b: Vec<Vec<f32>> = embs.iter().rev().cloned().collect();
    slot_b.reset_state();
    let refs_b: Vec<&[f32]> = embs_b[..5].iter().map(Vec::as_slice).collect();
    slot_b.prefill_tokens_qwen35_dense(&refs_b, 0).unwrap();
    let ref_b = slot_b.step_token_logits(&embs_b[5], None, 5).unwrap();

    let (out_a, out_b) = std::thread::scope(|sc| {
        let ha = sc.spawn(|| {
            session.reset_state();
            let r: Vec<&[f32]> = embs[..5].iter().map(Vec::as_slice).collect();
            session.prefill_tokens_qwen35_dense(&r, 0).unwrap();
            session.step_token_logits(&embs[5], None, 5).unwrap()
        });
        let hb = sc.spawn(|| {
            slot_b.reset_state();
            let r: Vec<&[f32]> = embs_b[..5].iter().map(Vec::as_slice).collect();
            slot_b.prefill_tokens_qwen35_dense(&r, 0).unwrap();
            slot_b.step_token_logits(&embs_b[5], None, 5).unwrap()
        });
        (ha.join().unwrap(), hb.join().unwrap())
    });
    let err_a = out_a
        .iter()
        .zip(&expected_logits[5])
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let err_b = out_b
        .iter()
        .zip(&ref_b)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(err_a < 1e-4, "concurrent Qwen35 slot A err={err_a}");
    assert!(err_b < 1e-4, "concurrent Qwen35 slot B err={err_b}");

    // True 4-Way Shared-Weight Batched Prefill + Lock-Step Batched Decode parity vs serial M=1!
    let mut slot_c = factory.create_slot().unwrap();
    let mut slot_d = factory.create_slot().unwrap();
    let seqs: [Vec<Vec<f32>>; 4] = [
        embs[..5].to_vec(),
        embs_b[..4].to_vec(),
        embs[1..6].to_vec(),
        embs_b[1..4].to_vec(),
    ];
    let step0_embs: [Vec<f32>; 4] = [
        embs[5].clone(),
        embs_b[4].clone(),
        embs[0].clone(),
        embs_b[5].clone(),
    ];
    let step1_embs: [Vec<f32>; 4] = [
        embs[1].clone(),
        embs_b[2].clone(),
        embs[3].clone(),
        embs_b[0].clone(),
    ];
    let mut ref_l0 = Vec::new();
    let mut ref_a1 = Vec::new();
    for i in 0..4 {
        session.reset_state();
        let pf_refs: Vec<&[f32]> = seqs[i].iter().map(Vec::as_slice).collect();
        session.prefill_tokens_qwen35_dense(&pf_refs, 0).unwrap();
        let l0 = session
            .step_token_logits(&step0_embs[i], None, seqs[i].len())
            .unwrap();
        let a1 = session
            .step_token_argmax(&step1_embs[i], None, seqs[i].len() + 1)
            .unwrap();
        ref_l0.push(l0);
        ref_a1.push(a1);
    }

    session.reset_state();
    slot_b.reset_state();
    slot_c.reset_state();
    slot_d.reset_state();
    let pf_vecs: Vec<Vec<&[f32]>> = seqs
        .iter()
        .map(|sq| sq.iter().map(Vec::as_slice).collect())
        .collect();
    let pf_slices: [&[&[f32]]; 4] = [&pf_vecs[0], &pf_vecs[1], &pf_vecs[2], &pf_vecs[3]];
    let starts = [0_usize; 4];
    {
        let mut srefs = [&mut session, &mut slot_b, &mut slot_c, &mut slot_d];
        MetalResidentQwen4Session::prefill_batch_qwen35_dense(&mut srefs, &pf_slices, &starts)
            .unwrap();
    }
    let e0_refs: [&[f32]; 4] = [
        &step0_embs[0],
        &step0_embs[1],
        &step0_embs[2],
        &step0_embs[3],
    ];
    let pos0: [usize; 4] = [seqs[0].len(), seqs[1].len(), seqs[2].len(), seqs[3].len()];
    let out0 = {
        let mut srefs = [&mut session, &mut slot_b, &mut slot_c, &mut slot_d];
        MetalResidentQwen4Session::step_batch_decode_qwen35(&mut srefs, &e0_refs, &pos0, &[true; 4])
            .unwrap()
    };
    for (i, o) in out0.iter().enumerate() {
        let crate::metal_qwen4_resident_types::Qwen35BatchDecodeOutput::Logits(got) = o else {
            panic!("expected Logits for Qwen35 slot {i}");
        };
        let diff = got
            .iter()
            .zip(&ref_l0[i])
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff < 1e-4,
            "4-way Qwen35 batch decode slot {i} diff={diff}"
        );
    }
    let e1_refs: [&[f32]; 4] = [
        &step1_embs[0],
        &step1_embs[1],
        &step1_embs[2],
        &step1_embs[3],
    ];
    let pos1: [usize; 4] = [pos0[0] + 1, pos0[1] + 1, pos0[2] + 1, pos0[3] + 1];
    let out1 = {
        let mut srefs = [&mut session, &mut slot_b, &mut slot_c, &mut slot_d];
        MetalResidentQwen4Session::step_batch_decode_qwen35(
            &mut srefs,
            &e1_refs,
            &pos1,
            &[false; 4],
        )
        .unwrap()
    };
    for (i, o) in out1.iter().enumerate() {
        let crate::metal_qwen4_resident_types::Qwen35BatchDecodeOutput::Argmax(got_id) = o else {
            panic!("expected Argmax for Qwen35 slot {i}");
        };
        assert_eq!(
            *got_id, ref_a1[i],
            "4-way Qwen35 batch decode argmax mismatch on slot {i}"
        );
    }
}

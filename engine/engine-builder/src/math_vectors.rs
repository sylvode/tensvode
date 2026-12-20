//! Compiled Rust engine-plane kernel vector emitter for independent Python oracle
//! cross-verification (`V04`, canonical directions `D05`, `D09`, `D12`, `D24`, plus JEV extensions).
//!
//! Every emitted vector directly invokes the canonical production Rust kernel listed in
//! `spec/math/D05-binding.json`, `D09-binding.json`, `D12-binding.json`, and `D24-binding.json`.

use serde_json::{Value, json};
use tensvode_core_error::CoreResult;
use tensvode_model_head::{
    ComputeValueHead, ForecastSupervisionTargets, JevMoRDecisionHead, WritebackPassTracker,
    WritebackSiteId, ZeroInitGatedWritebackModule, encode_mor_t_observable_writeback_16d,
};
use tensvode_quant_calibration::{GptqConfig, gptq_fit_block};
use tensvode_quant_ops::CancelToken;

use crate::ds41_attend::online_softmax_sparse_attn_head;
use crate::ds41_real_forward::{
    ExpertSlotStatus, MoeExpertAvailabilityPolicy, select_routed_experts_checked,
};
use crate::inkling2_fused_math::dot_f32_unrolled;
use crate::inkling2_fused_tvqpack::Utf8StreamByteBuffer;
use crate::inkling2_group_quant::{Inkling2ExpertQuantFormat, Inkling2PackedExpertSlab};
use crate::inkling2_varloop::{Inkling2VarLoopConfig, Inkling2VarLoopRuntime};
use crate::multimodal_av::{AudioMelConfig, DecodedAudioPcm, compute_log_mel};
use crate::multimodal_av_stream::StreamingAudioMelFrontend;
use crate::qwen4_math::{apply_partial_rope, select_top_k_softmax_first};
use crate::vision_image::DecodedRgbImage;

/// Emits real compiled Rust production kernel vectors for canonical directions
/// `D05`, `D09`, `D12`, `D24` (plus 1M partial-RoPE & JEV runtime checks).
pub fn emit_engine_math_vectors_json() -> CoreResult<Value> {
    // ------------------------------------------------------------------
    // D05: quant.gptq_fit_block (damped Hessian GPTQ) + Group32Q4/Q2 slab
    // ------------------------------------------------------------------
    let rows_n = 4_usize;
    let cols_k = 8_usize;
    let gptq_w: Vec<f32> = (0..(rows_n * cols_k))
        .map(|i| ((i as f32) * 0.37 - 1.2).sin() * 0.65)
        .collect();
    let num_samples = 12_usize;
    let gptq_x: Vec<f32> = (0..(num_samples * cols_k))
        .map(|i| ((i as f32) * 0.23 + 0.4).cos() * 0.9)
        .collect();
    let gptq_cfg = GptqConfig {
        bits: 4,
        group_size: 4,
        block_size: 4,
        damp_ratio: 0.01,
    };
    let gptq_res = gptq_fit_block(
        &gptq_w,
        rows_n,
        cols_k,
        &gptq_x,
        num_samples,
        &gptq_cfg,
        &CancelToken::new(),
    )?;

    // Also emit Group32Q4 vs Group32Q2 packed slab bytes/scales & dot outputs
    let slab_rows = 4_usize;
    let slab_cols = 64_usize;
    let expert_weights: Vec<f32> = (0..(slab_rows * slab_cols))
        .map(|i| {
            let phase = (i as f32) * 0.173_1 - 0.5;
            phase.sin() * 0.35 + ((i % 7) as f32 - 3.0) * 0.015
        })
        .collect();
    let x_vec: Vec<f32> = (0..slab_cols)
        .map(|j| ((j as f32) * 0.29).cos() * 0.8 + 0.1)
        .collect();
    let slab_q4 = Inkling2PackedExpertSlab::pack_from_f32_experts(
        std::slice::from_ref(&expert_weights),
        slab_rows,
        slab_cols,
        Inkling2ExpertQuantFormat::Group32Q4,
        1,
    )?;
    let slab_q2 = Inkling2PackedExpertSlab::pack_from_f32_experts(
        std::slice::from_ref(&expert_weights),
        slab_rows,
        slab_cols,
        Inkling2ExpertQuantFormat::Group32Q2,
        1,
    )?;
    let mut q4_dots = Vec::with_capacity(slab_rows);
    let mut q2_dots = Vec::with_capacity(slab_rows);
    let mut f32_dots = Vec::with_capacity(slab_rows);
    for r in 0..slab_rows {
        q4_dots.push(slab_q4.dot_row(0, r, &x_vec));
        q2_dots.push(slab_q2.dot_row(0, r, &x_vec));
        f32_dots.push(dot_f32_unrolled(
            &expert_weights[r * slab_cols..(r + 1) * slab_cols],
            &x_vec,
        ));
    }

    // ------------------------------------------------------------------
    // D09: attn.online_softmax_sparse_merge (DS4.1 single-sink online softmax)
    // ------------------------------------------------------------------
    let q_head = vec![0.5_f32, -0.25, 0.75, 0.125];
    let k0 = vec![0.4_f32, 0.2, -0.3, 0.8];
    let v0 = vec![1.0_f32, -0.5, 0.25, 2.0];
    let k1 = vec![-0.6_f32, 0.5, 0.9, -0.2];
    let v1 = vec![-1.5_f32, 0.75, 1.25, -0.5];
    let k2 = vec![0.2_f32, -0.8, 0.4, 0.6];
    let v2 = vec![0.5_f32, 1.5, -0.75, 0.25];
    let sink_logit = 0.75_f32;
    let d09_out = online_softmax_sparse_attn_head(
        &q_head,
        &[(&k0, &v0), (&k1, &v1), (&k2, &v2)],
        sink_logit,
    )?;
    let d09_empty_out = online_softmax_sparse_attn_head(&q_head, &[], sink_logit)?;
    let d09_nan_sink_rejected =
        online_softmax_sparse_attn_head(&q_head, &[(&k0, &v0)], f32::NAN).is_err();

    // ------------------------------------------------------------------
    // D12: moe.route_and_dispatch (strict vs shrink + missing tensor rejection)
    // ------------------------------------------------------------------
    let moe_logits = vec![0.8_f32, -0.2, 1.5, 0.1, 1.5, -1.0];
    let moe_bias = vec![0.0_f32; 6];
    let all_present = vec![ExpertSlotStatus::Available; 6];
    let with_pruned = vec![
        ExpertSlotStatus::Available,
        ExpertSlotStatus::PlannedPruned,
        ExpertSlotStatus::Available,
        ExpertSlotStatus::PlannedPruned,
        ExpertSlotStatus::PlannedPruned,
        ExpertSlotStatus::PlannedPruned,
    ];
    let with_missing = vec![
        ExpertSlotStatus::Available,
        ExpertSlotStatus::UnexpectedMissingTensor,
        ExpertSlotStatus::Available,
        ExpertSlotStatus::Available,
        ExpertSlotStatus::Available,
        ExpertSlotStatus::Available,
    ];
    let d12_strict = select_routed_experts_checked(
        &moe_logits,
        &moe_bias,
        &all_present,
        "softmax",
        1.0,
        3,
        true,
        1.0,
        MoeExpertAvailabilityPolicy::StrictFixedWidth,
        "d12_strict",
    )?;
    let d12_strict_pruned_rejected = select_routed_experts_checked(
        &moe_logits,
        &moe_bias,
        &with_pruned,
        "softmax",
        1.0,
        3,
        true,
        1.0,
        MoeExpertAvailabilityPolicy::StrictFixedWidth,
        "d12_strict_pruned",
    )
    .is_err();
    let d12_shrink = select_routed_experts_checked(
        &moe_logits,
        &moe_bias,
        &with_pruned,
        "softmax",
        1.0,
        3,
        true,
        1.0,
        MoeExpertAvailabilityPolicy::AllowPlannedShrink,
        "d12_shrink",
    )?;
    let d12_missing_rejected = select_routed_experts_checked(
        &moe_logits,
        &moe_bias,
        &with_missing,
        "softmax",
        1.0,
        3,
        true,
        1.0,
        MoeExpertAvailabilityPolicy::AllowPlannedShrink,
        "d12_missing",
    )
    .is_err();
    let (d12_qwen_ids, d12_qwen_weights) = select_top_k_softmax_first(&moe_logits, 3);

    // ------------------------------------------------------------------
    // D24: multimodal.vision_resize_and_log_mel_fft (bilinear half-pixel + Log-Mel FFT)
    // ------------------------------------------------------------------
    let src_img = DecodedRgbImage {
        width: 2,
        height: 2,
        rgb: vec![
            10, 20, 30, 50, 60, 70, // row 0
            90, 100, 110, 130, 140, 150, // row 1
        ],
    };
    let resized_img = src_img.resize_bilinear_checked(4, 4)?;
    let mel_cfg = AudioMelConfig::whisper_80();
    let mut mel_fe = StreamingAudioMelFrontend::new(mel_cfg.clone(), 160)?;
    let pcm_3200: Vec<f32> = (0..3200)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16_000.0).sin() * 0.5)
        .collect();
    let _ = mel_fe.push_pcm_samples(&pcm_3200);
    let mel_spec = mel_fe.finalize_utterance();
    let offline_spec = compute_log_mel(
        &DecodedAudioPcm {
            sample_rate: mel_cfg.sample_rate,
            original_channels: 1,
            samples_mono: pcm_3200,
        },
        &mel_cfg,
    )?;
    let mel_stream_offline_diff = mel_spec
        .data
        .iter()
        .zip(offline_spec.data.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let multi_str = "გამარჯობა 世界 🚀🔥";
    let mut ubuf = Utf8StreamByteBuffer::default();
    let mut utf8_rebuilt = String::new();
    for &b in multi_str.as_bytes() {
        utf8_rebuilt.push_str(&ubuf.push_and_drain(&[b]));
    }
    utf8_rebuilt.push_str(&ubuf.flush_remaining());

    // ------------------------------------------------------------------
    // 1M-context Partial-RoPE parity + JEV-v2 writeback/VarLoop extensions
    // (explicitly namespaced outside D01..D24 to prevent direction mislabeling)
    // ------------------------------------------------------------------
    let rope_1m_in: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).sin()).collect();
    let rope_1m_out = apply_partial_rope(&rope_1m_in, 1_048_575, 1, 64, 64, 10_000.0)?;

    let jev_head = JevMoRDecisionHead::try_new_seeded(16, 3, 1.0, 0.65, 0x1337)?;
    let hidden_16: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.12).collect();
    let wb_sig_a = encode_mor_t_observable_writeback_16d(&jev_head, &hidden_16)?;
    let wb_sig_b = encode_mor_t_observable_writeback_16d(&jev_head, &hidden_16)?;
    let site = WritebackSiteId {
        layer: 17,
        pass: 2,
        site_name: "post_loop1_writeback".to_string(),
    };
    let mut wb_mod = ZeroInitGatedWritebackModule::try_new_zero_init(16, 16, site.clone())?;
    let mut h_zero = hidden_16.clone();
    let mut trk0 = WritebackPassTracker::new();
    let _ = wb_mod.apply_in_loop(&mut h_zero, &wb_sig_a, &site, &mut trk0)?;
    wb_mod.gate_alpha = 0.25;
    for (idx, w) in wb_mod.proj_weight.iter_mut().enumerate() {
        *w = (((idx * 7 + 3) % 13) as f32 - 6.0) * 0.04;
    }
    let mut h_active = hidden_16.clone();
    let mut trk1 = WritebackPassTracker::new();
    let applied_active = wb_mod.apply_in_loop(&mut h_active, &wb_sig_a, &site, &mut trk1)?;

    let mut cv_head = ComputeValueHead::try_new(16, 0x5151)?;
    let cv_loss = cv_head.train_step_separated(
        &hidden_16,
        &ForecastSupervisionTargets {
            task_value: Some(0.8),
            completion: None,
            successor_latent: None,
            compute_gain: None,
            write_site_target_h2: None,
        },
        None,
        1e-2,
    )?;

    let mut vl_rt = Inkling2VarLoopRuntime::new(Inkling2VarLoopConfig::compact_fixture(32, 64, 8))?;
    let mut vl_cold =
        Inkling2VarLoopRuntime::new(Inkling2VarLoopConfig::compact_fixture(32, 64, 8))?;
    let early_step = vl_rt.forward_fixed_passes(7, 1)?;
    vl_rt.switch_depth_cold_replay(3)?;
    let deep_step = vl_rt.forward_fixed_passes(11, 3)?;
    let _ = vl_cold.forward_fixed_passes(7, 3)?;
    let cold_step = vl_cold.forward_fixed_passes(11, 3)?;
    let vl_max_diff = deep_step
        .logits
        .iter()
        .zip(cold_step.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    Ok(json!({
        "D05": {
            "op": "quant.gptq_fit_block",
            "symbol": "quant/quant-calibration/src/gptq.rs::gptq_fit_block",
            "rows_n": rows_n,
            "cols_k": cols_k,
            "num_samples": num_samples,
            "weights_f32": gptq_w,
            "activations_f32": gptq_x,
            "quantized_w": gptq_res.quantized_w,
            "quadratic_loss_tr": gptq_res.quadratic_loss_tr,
            "explicit_loss_tr": gptq_res.explicit_loss_tr,
            "damping_lambda": gptq_res.damping_lambda,
            "slab": {
                "rows": slab_rows,
                "cols": slab_cols,
                "q4_packed_bytes": slab_q4.packed.len(),
                "q4_scale_count": slab_q4.scales_f16.len(),
                "q2_packed_bytes": slab_q2.packed.len(),
                "q2_scale_count": slab_q2.scales_f16.len(),
                "q4_packed": slab_q4.packed,
                "q4_scales_f16": slab_q4.scales_f16,
                "q2_packed": slab_q2.packed,
                "q2_scales_f16": slab_q2.scales_f16,
                "x_vec": x_vec,
                "f32_dots": f32_dots,
                "q4_dots": q4_dots,
                "q2_dots": q2_dots,
            },
        },
        "D09": {
            "op": "attn.online_softmax_sparse_merge",
            "symbol": "engine/engine-builder/src/ds41_attend.rs::online_softmax_sparse_attn_head",
            "q_head": q_head,
            "keys": [k0, k1, k2],
            "values": [v0, v1, v2],
            "attn_sink_h": sink_logit,
            "out": d09_out,
            "empty_out": d09_empty_out,
            "nan_sink_rejected": d09_nan_sink_rejected,
        },
        "D12": {
            "op": "moe.route_and_dispatch",
            "symbol": "engine/engine-builder/src/ds41_real_forward/moe_dispatch.rs::select_routed_experts_checked",
            "logits": moe_logits,
            "strict_expert_ids": d12_strict.expert_ids,
            "strict_weights": d12_strict.scaled_weights,
            "strict_pruned_rejected": d12_strict_pruned_rejected,
            "shrink_expert_ids": d12_shrink.expert_ids,
            "shrink_weights": d12_shrink.scaled_weights,
            "missing_tensor_rejected": d12_missing_rejected,
            "qwen_top3_ids": d12_qwen_ids,
            "qwen_top3_weights": d12_qwen_weights,
        },
        "D24": {
            "op": "multimodal.vision_resize_and_log_mel_fft",
            "symbol": "engine/engine-builder/src/vision_image.rs::DecodedRgbImage::resize_bilinear_checked",
            "src_w": src_img.width,
            "src_h": src_img.height,
            "src_rgb": src_img.rgb,
            "dst_w": resized_img.width,
            "dst_h": resized_img.height,
            "dst_rgb": resized_img.rgb,
            "mel_frames": mel_spec.n_frames,
            "mel_bins": mel_spec.n_mels,
            "mel_all_finite": mel_spec.data.iter().all(|v| v.is_finite()),
            "mel_stream_offline_max_diff": mel_stream_offline_diff,
            "utf8_expected": multi_str,
            "utf8_rebuilt": utf8_rebuilt,
        },
        "jev_extensions": {
            "qwen4_rope_1m_in": rope_1m_in,
            "qwen4_rope_1m_out": rope_1m_out,
            "writeback_sig_deterministic": wb_sig_a == wb_sig_b && wb_sig_a.len() == 16,
            "writeback_zero_alpha_identity": h_zero == hidden_16,
            "writeback_active_applied": applied_active && h_active != hidden_16,
            "compute_value_missing_masked_zero": cv_loss.completion_loss == 0.0
                && cv_loss.successor_loss == 0.0
                && cv_loss.compute_gain_loss == 0.0
                && cv_loss.task_value_loss > 0.0,
            "varloop_early_stop_and_cold_replay_exact": early_step.executed_passes == 1
                && deep_step.executed_passes == 3
                && vl_max_diff == 0.0
                && vl_rt.state_fingerprint() == vl_cold.state_fingerprint(),
        },
    }))
}

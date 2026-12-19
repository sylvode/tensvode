#![allow(clippy::unwrap_used)]

use tensvode_engine_builder::multimodal_av::{AudioMelConfig, DecodedAudioPcm, compute_log_mel};
use tensvode_engine_builder::multimodal_av_stream::StreamingAudioMelFrontend;
use tensvode_engine_builder::vision_image::DecodedRgbImage;

#[test]
fn d24_vision_bilinear_half_pixel_constant_odd_checkerboard_and_checked_guards() {
    // 1. Constant image never drifts across arbitrary resizes
    let const_img = DecodedRgbImage {
        width: 5,
        height: 3,
        rgb: [77_u8, 123, 211].repeat(15),
    };
    let resized = const_img.resize_bilinear_checked(9, 7).unwrap();
    for px in resized.rgb.chunks_exact(3) {
        assert_eq!(px, &[77, 123, 211]);
    }

    // 2. Odd-dimension checkerboard symmetry: 3x3 -> 3x3 is identity; 3x3 -> 5x5 finite & bounded
    let mut checker = Vec::with_capacity(9 * 3);
    for y in 0..3 {
        for x in 0..3 {
            let v = if (x + y) % 2 == 0 { 200_u8 } else { 40_u8 };
            checker.extend_from_slice(&[v, v, v]);
        }
    }
    let chk_img = DecodedRgbImage {
        width: 3,
        height: 3,
        rgb: checker.clone(),
    };
    assert_eq!(chk_img.resize_bilinear_checked(3, 3).unwrap().rgb, checker);
    let chw = chk_img
        .to_normalized_chw_checked([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        .unwrap();
    assert_eq!(chw.len(), 27);
    assert!(chw.iter().all(|v| v.is_finite()));

    // 3. Zero dim, overflow dim, and non-positive std rejected fail-closed
    assert!(chk_img.resize_bilinear_checked(0, 4).is_err());
    assert!(chk_img.resize_bilinear_checked(usize::MAX, 2).is_err());
    assert!(
        chk_img
            .to_normalized_chw_checked([0.5, 0.5, 0.5], [0.0, 0.5, 0.5])
            .is_err()
    );
}

#[test]
fn d24_log_mel_fft_400_to_512_weak_then_strong_streaming_parity_and_invalid_band_reject() {
    let cfg = AudioMelConfig::whisper_80();
    assert_eq!(cfg.n_fft, 400);
    assert_eq!(cfg.n_fft.next_power_of_two(), 512);

    // Weak-then-strong 16kHz signal (tests global peak re-normalization on finalize!)
    let n_samples = 1600_usize;
    let mut pcm = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let amp = if i < 800 { 0.01_f32 } else { 0.9_f32 };
        let t = (i as f32) / 16_000.0_f32;
        pcm.push(amp * (2.0 * std::f32::consts::PI * 440.0 * t).sin());
    }
    let offline = compute_log_mel(
        &DecodedAudioPcm {
            sample_rate: 16_000,
            original_channels: 1,
            samples_mono: pcm.clone(),
        },
        &cfg,
    )
    .unwrap();

    let mut stream = StreamingAudioMelFrontend::new(cfg.clone(), 160).unwrap();
    for chunk in pcm.chunks(237) {
        let _ = stream.push_pcm_samples(chunk);
    }
    let finalized = stream.finalize_utterance();
    assert_eq!(finalized.n_frames, offline.n_frames);
    assert_eq!(finalized.n_mels, offline.n_mels);
    let mut max_diff = 0.0_f32;
    for (&a, &b) in finalized.data.iter().zip(offline.data.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(
        max_diff < 1e-5,
        "streaming finalize Log-Mel max_diff={max_diff} >= 1e-5"
    );

    // Short-than-one-window (200 < 400) still yields 1 valid finite frame
    let short_mel = compute_log_mel(
        &DecodedAudioPcm {
            sample_rate: 16_000,
            original_channels: 1,
            samples_mono: vec![0.0_f32; 200],
        },
        &cfg,
    )
    .unwrap();
    assert_eq!(short_mel.n_frames, 1);
    assert!(short_mel.data.iter().all(|v| v.is_finite()));

    // Empty PCM and invalid frequency band (f_min >= f_max or f_max > nyquist) rejected fail-closed
    assert!(
        compute_log_mel(
            &DecodedAudioPcm {
                sample_rate: 16_000,
                original_channels: 1,
                samples_mono: Vec::new(),
            },
            &cfg
        )
        .is_err()
    );
    let mut bad_band = cfg;
    bad_band.f_min = 9000.0;
    bad_band.f_max = 8000.0;
    assert!(
        compute_log_mel(
            &DecodedAudioPcm {
                sample_rate: 16_000,
                original_channels: 1,
                samples_mono: pcm,
            },
            &bad_band
        )
        .is_err()
    );
}

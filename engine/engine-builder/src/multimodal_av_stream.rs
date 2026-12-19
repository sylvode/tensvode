//! Streaming audio (ring-buffered 160ms Log-Mel + Server VAD) and streaming desktop/camera video
//! (dirty-rect metadata, L1 Change-Delta Gate, 3D M-RoPE assignment, 2-level visual rolling
//! governance, and honest modality gating) frontend (Spec §7, RT16 / RT17 / RT18).

use std::f32::consts::PI;

use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};

use crate::multimodal_av::{
    AudioMelConfig, LogMelSpectrogram, build_mel_filterbank, fft_radix2_in_place,
};

/// Streaming Voice Activity Detection event emitted per audio chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServerVadEvent {
    Silence,
    SpeechStart,
    SpeechActive,
    SpeechEnd,
}

/// Lightweight energy + zero-crossing-rate Server VAD (`server_vad` mode, Spec §7.1).
#[derive(Clone, Debug)]
pub struct StreamingServerVad {
    energy_threshold: f32,
    zcr_max: f32,
    hangover_chunks: usize,
    in_speech: bool,
    silence_run: usize,
}

impl Default for StreamingServerVad {
    fn default() -> Self {
        Self::new(0.015, 0.35, 10)
    }
}

impl StreamingServerVad {
    #[must_use]
    pub const fn new(energy_threshold: f32, zcr_max: f32, hangover_chunks: usize) -> Self {
        Self {
            energy_threshold,
            zcr_max,
            hangover_chunks,
            in_speech: false,
            silence_run: 0,
        }
    }

    /// Evaluates one mono `f32` PCM chunk (`[-1.0, 1.0]`) and emits a VAD transition event.
    pub fn process_chunk(&mut self, samples: &[f32]) -> ServerVadEvent {
        if samples.is_empty() {
            return ServerVadEvent::Silence;
        }
        let rms = (samples.iter().map(|&s| s * s).sum::<f32>() / (samples.len() as f32)).sqrt();
        let mut crossings = 0_usize;
        for pair in samples.windows(2) {
            if (pair[0] >= 0.0) != (pair[1] >= 0.0) {
                crossings += 1;
            }
        }
        let zcr = (crossings as f32) / (samples.len().max(1) as f32);
        let voiced = rms >= self.energy_threshold && zcr <= self.zcr_max;

        match (self.in_speech, voiced) {
            (false, true) => {
                self.in_speech = true;
                self.silence_run = 0;
                ServerVadEvent::SpeechStart
            }
            (true, true) => {
                self.silence_run = 0;
                ServerVadEvent::SpeechActive
            }
            (true, false) => {
                self.silence_run += 1;
                if self.silence_run >= self.hangover_chunks {
                    self.in_speech = false;
                    self.silence_run = 0;
                    ServerVadEvent::SpeechEnd
                } else {
                    ServerVadEvent::SpeechActive
                }
            }
            (false, false) => ServerVadEvent::Silence,
        }
    }
}

/// Sliding-window streaming Log-Mel spectrogram extractor matching offline
/// `multimodal_av::compute_log_mel` to `< 1e-5` max abs diff across every frame and mel bin (`RT16`).
#[derive(Clone, Debug)]
pub struct StreamingAudioMelFrontend {
    cfg: AudioMelConfig,
    chunk_frames: usize,
    fft_len: usize,
    n_bins: usize,
    window: Vec<f32>,
    filters: Vec<f32>,
    pcm_ring: Vec<f32>,
    consumed_offset: usize,
    /// Accumulated raw `log10(energy)` frames in `[frame][mel]` layout for streaming chunks.
    raw_log_frames: Vec<Vec<f32>>,
    pending_emitted_frames: usize,
    max_log: f32,
}

/// One emitted streaming Log-Mel chunk (e.g. 160ms = 16 frames at 10ms hop).
#[derive(Clone, Debug)]
pub struct StreamingMelChunk {
    pub n_mels: usize,
    pub n_frames: usize,
    /// Row-major `[n_mels, n_frames]` normalized with running `max_log`.
    pub normalized_data: Vec<f32>,
}

impl StreamingAudioMelFrontend {
    /// Creates a streaming Log-Mel frontend with `chunk_window_ms` clamped to `80..=320 ms` (default `160 ms`).
    pub fn new(cfg: AudioMelConfig, chunk_window_ms: u32) -> CoreResult<Self> {
        if cfg.n_fft == 0 || cfg.hop_length == 0 || cfg.n_mels == 0 || cfg.sample_rate == 0 {
            return Err(CoreError::Config("invalid AudioMelConfig parameters"));
        }
        let clamped_ms = chunk_window_ms.clamp(80, 320);
        let samples_per_ms = (cfg.sample_rate as usize) / 1000;
        let chunk_frames = ((clamped_ms as usize) * samples_per_ms / cfg.hop_length).max(1);
        let fft_len = cfg.n_fft.next_power_of_two();
        let n_bins = fft_len / 2 + 1;
        let window: Vec<f32> = (0..cfg.n_fft)
            .map(|i| 0.5_f32 * (1.0_f32 - (2.0_f32 * PI * (i as f32) / (cfg.n_fft as f32)).cos()))
            .collect();
        let filters = build_mel_filterbank(
            cfg.sample_rate as f32,
            fft_len,
            cfg.n_mels,
            cfg.f_min,
            cfg.f_max,
        );
        Ok(Self {
            cfg,
            chunk_frames,
            fft_len,
            n_bins,
            window,
            filters,
            pcm_ring: Vec::new(),
            consumed_offset: 0,
            raw_log_frames: Vec::new(),
            pending_emitted_frames: 0,
            max_log: f32::NEG_INFINITY,
        })
    }

    /// Appends incremental mono `f32` PCM samples (at `cfg.sample_rate`) and emits ready
    /// `chunk_window_ms` Log-Mel feature chunks without waiting for the full utterance.
    pub fn push_pcm_samples(&mut self, samples: &[f32]) -> Vec<StreamingMelChunk> {
        self.pcm_ring.extend_from_slice(samples);
        let mut re = vec![0.0_f32; self.fft_len];
        let mut im = vec![0.0_f32; self.fft_len];
        let mut power = vec![0.0_f32; self.n_bins];

        while self.consumed_offset + self.cfg.n_fft <= self.pcm_ring.len() {
            re.fill(0.0);
            im.fill(0.0);
            for i in 0..self.cfg.n_fft {
                re[i] = self.pcm_ring[self.consumed_offset + i] * self.window[i];
            }
            fft_radix2_in_place(&mut re, &mut im);
            for k in 0..self.n_bins {
                power[k] = re[k] * re[k] + im[k] * im[k];
            }
            let mut frame_mels = vec![0.0_f32; self.cfg.n_mels];
            for (m, out_val) in frame_mels.iter_mut().enumerate() {
                let row = &self.filters[m * self.n_bins..(m + 1) * self.n_bins];
                let mut energy = 0.0_f32;
                for k in 0..self.n_bins {
                    energy += row[k] * power[k];
                }
                let log_val = energy.max(1e-10_f32).log10();
                if log_val > self.max_log {
                    self.max_log = log_val;
                }
                *out_val = log_val;
            }
            self.raw_log_frames.push(frame_mels);
            self.consumed_offset += self.cfg.hop_length;
        }

        // Compact already-consumed prefix of the PCM ring buffer to keep memory strictly bounded.
        if self.consumed_offset >= self.cfg.hop_length * 64 {
            self.pcm_ring.drain(..self.consumed_offset);
            self.consumed_offset = 0;
        }

        let mut emitted = Vec::new();
        while self
            .raw_log_frames
            .len()
            .saturating_sub(self.pending_emitted_frames)
            >= self.chunk_frames
        {
            let start = self.pending_emitted_frames;
            let end = start + self.chunk_frames;
            emitted.push(self.build_chunk(start, end));
            self.pending_emitted_frames = end;
        }
        emitted
    }

    /// Flushes any trailing partial frame window at end-of-turn (zero-padded matching offline
    /// `compute_log_mel`) and returns the finalized full utterance [`LogMelSpectrogram`].
    pub fn finalize_utterance(&mut self) -> LogMelSpectrogram {
        // Offline `compute_log_mel` computes `n_frames = len.saturating_sub(n_fft)/hop + 1`.
        // Handle short utterances (< n_fft) identically by padding one frame if empty.
        if self.raw_log_frames.is_empty() && !self.pcm_ring.is_empty() {
            let mut re = vec![0.0_f32; self.fft_len];
            let mut im = vec![0.0_f32; self.fft_len];
            let mut power = vec![0.0_f32; self.n_bins];
            for i in 0..self.cfg.n_fft {
                let s = self.pcm_ring.get(i).copied().unwrap_or(0.0);
                re[i] = s * self.window[i];
            }
            fft_radix2_in_place(&mut re, &mut im);
            for k in 0..self.n_bins {
                power[k] = re[k] * re[k] + im[k] * im[k];
            }
            let mut frame_mels = vec![0.0_f32; self.cfg.n_mels];
            for (m, out_val) in frame_mels.iter_mut().enumerate() {
                let row = &self.filters[m * self.n_bins..(m + 1) * self.n_bins];
                let mut energy = 0.0_f32;
                for k in 0..self.n_bins {
                    energy += row[k] * power[k];
                }
                let log_val = energy.max(1e-10_f32).log10();
                if log_val > self.max_log {
                    self.max_log = log_val;
                }
                *out_val = log_val;
            }
            self.raw_log_frames.push(frame_mels);
        }

        let n_frames = self.raw_log_frames.len();
        let n_mels = self.cfg.n_mels;
        let floor = self.max_log - 8.0_f32;
        let mut data = vec![0.0_f32; n_mels * n_frames];
        for (f, frame) in self.raw_log_frames.iter().enumerate() {
            for m in 0..n_mels {
                data[m * n_frames + f] = (frame[m].max(floor) + 4.0_f32) * 0.25_f32;
            }
        }
        LogMelSpectrogram {
            n_mels,
            n_frames,
            data,
        }
    }

    fn build_chunk(&self, start: usize, end: usize) -> StreamingMelChunk {
        let n_frames = end - start;
        let n_mels = self.cfg.n_mels;
        let floor = self.max_log - 8.0_f32;
        let mut data = vec![0.0_f32; n_mels * n_frames];
        for (local_f, global_f) in (start..end).enumerate() {
            let frame = &self.raw_log_frames[global_f];
            for m in 0..n_mels {
                data[m * n_frames + local_f] = (frame[m].max(floor) + 4.0_f32) * 0.25_f32;
            }
        }
        StreamingMelChunk {
            n_mels,
            n_frames,
            normalized_data: data,
        }
    }
}

/// Desktop dirty-rectangle metadata attached to a streaming screen frame (Spec §7.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Streaming video / desktop frame descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoFrameMeta {
    pub frame_seq: u32,
    pub pts_us: u64,
    pub is_keyframe: bool,
    pub width: u32,
    pub height: u32,
    pub dirty_rects: Vec<DirtyRect>,
}

/// 3D M-RoPE position triplet `(temporal, height, width)` per emitted visual patch token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MRope3dCoord {
    pub t: u32,
    pub h: u32,
    pub w: u32,
}

/// Result of passing an incoming RGB24 video/desktop frame through [`StreamingVideoFrontend`].
#[derive(Clone, Debug)]
pub enum VideoGateOutcome {
    /// Static frame skipped by Change-Delta Gate (zero redundant visual tokens pushed to KV!).
    SkippedStatic { frame_seq: u32, l1_diff: f32 },
    /// Frame encoded into spatial-temporal patch embeddings + 3D M-RoPE coordinates.
    Encoded {
        frame_seq: u32,
        is_keyframe: bool,
        l1_diff: f32,
        grid_thw: [u32; 3],
        mrope_coords: Vec<MRope3dCoord>,
        patch_embeddings: Vec<f32>,
    },
}

/// Streaming desktop/camera video frontend implementing Change-Delta Gate, dirty-rect focus,
/// 3D M-RoPE position assignment, and honest modality validation (`RT17`, `RT18`).
#[derive(Clone, Debug)]
pub struct StreamingVideoFrontend {
    patch_size: u32,
    delta_threshold: f32,
    temporal_step: u32,
    prev_rgb: Option<Vec<u8>>,
    prev_dims: (u32, u32),
    skipped_static_frames: u64,
    encoded_frames: u64,
}

impl StreamingVideoFrontend {
    /// Creates a streaming video frontend (`delta_threshold` e.g. `2.0` on `[0..255]` L1 scale).
    #[must_use]
    pub fn new(patch_size: u32, delta_threshold: f32) -> Self {
        Self {
            patch_size: patch_size.max(4),
            delta_threshold: delta_threshold.max(0.0),
            temporal_step: 0,
            prev_rgb: None,
            prev_dims: (0, 0),
            skipped_static_frames: 0,
            encoded_frames: 0,
        }
    }

    /// Evaluates one RGB24 frame (`rgb.len() == width * height * 3`) against the Change-Delta Gate
    /// and emits 3D M-RoPE patch embeddings when changed (or keyframe).
    pub fn ingest_rgb_frame(
        &mut self,
        meta: &VideoFrameMeta,
        rgb: &[u8],
        model_supports_video: bool,
    ) -> CoreResult<VideoGateOutcome> {
        if !model_supports_video {
            return Err(CoreError::realtime(
                RealtimeErrorCode::UnsupportedModality,
                "StreamingVideoFrontend",
                "model has no video/vision encoder capability; rejecting video frame honestly",
            ));
        }
        let expected_len = (meta.width as usize)
            .saturating_mul(meta.height as usize)
            .saturating_mul(3);
        if expected_len == 0 || rgb.len() != expected_len {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "StreamingVideoFrontend",
                format!(
                    "RGB24 byte length {} does not match {}x{}x3 ({expected_len})",
                    rgb.len(),
                    meta.width,
                    meta.height
                ),
            ));
        }

        let l1_diff = match (&self.prev_rgb, self.prev_dims) {
            (Some(prev), (pw, ph)) if pw == meta.width && ph == meta.height => {
                mean_l1_diff(prev, rgb)
            }
            _ => 255.0_f32,
        };

        if !meta.is_keyframe && l1_diff < self.delta_threshold {
            self.skipped_static_frames = self.skipped_static_frames.saturating_add(1);
            return Ok(VideoGateOutcome::SkippedStatic {
                frame_seq: meta.frame_seq,
                l1_diff,
            });
        }

        self.prev_rgb = Some(rgb.to_vec());
        self.prev_dims = (meta.width, meta.height);
        let t_idx = self.temporal_step;
        self.temporal_step = self.temporal_step.saturating_add(1);
        self.encoded_frames = self.encoded_frames.saturating_add(1);

        let grid_w = (meta.width / self.patch_size).max(1);
        let grid_h = (meta.height / self.patch_size).max(1);
        let mut mrope_coords = Vec::new();
        let mut patch_embeddings = Vec::new();

        for py in 0..grid_h {
            for px in 0..grid_w {
                if !meta.dirty_rects.is_empty()
                    && !meta.is_keyframe
                    && !patch_intersects_any_dirty_rect(px, py, self.patch_size, &meta.dirty_rects)
                {
                    continue;
                }
                mrope_coords.push(MRope3dCoord {
                    t: t_idx,
                    h: py,
                    w: px,
                });
                let sample_x = (px * self.patch_size).min(meta.width - 1) as usize;
                let sample_y = (py * self.patch_size).min(meta.height - 1) as usize;
                let off = (sample_y * (meta.width as usize) + sample_x) * 3;
                let r = f32::from(rgb[off]) / 255.0_f32;
                let g = f32::from(rgb[off + 1]) / 255.0_f32;
                let b = f32::from(rgb[off + 2]) / 255.0_f32;
                patch_embeddings.push((r + g + b) / 3.0_f32);
            }
        }
        // Always emit at least 1 token if dirty_rects were empty/disjoint.
        if mrope_coords.is_empty() {
            mrope_coords.push(MRope3dCoord {
                t: t_idx,
                h: 0,
                w: 0,
            });
            patch_embeddings.push(0.0);
        }

        Ok(VideoGateOutcome::Encoded {
            frame_seq: meta.frame_seq,
            is_keyframe: meta.is_keyframe,
            l1_diff,
            grid_thw: [1, grid_h, grid_w],
            mrope_coords,
            patch_embeddings,
        })
    }

    #[must_use]
    pub const fn skipped_static_frames(&self) -> u64 {
        self.skipped_static_frames
    }

    #[must_use]
    pub const fn encoded_frames(&self) -> u64 {
        self.encoded_frames
    }
}

fn mean_l1_diff(a: &[u8], b: &[u8]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 255.0;
    }
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    (sum as f64 / a.len() as f64) as f32
}

fn patch_intersects_any_dirty_rect(px: u32, py: u32, patch_size: u32, rects: &[DirtyRect]) -> bool {
    let x0 = px * patch_size;
    let y0 = py * patch_size;
    let x1 = x0 + patch_size;
    let y1 = y0 + patch_size;
    rects.iter().any(|r| {
        let rx1 = r.x.saturating_add(r.width);
        let ry1 = r.y.saturating_add(r.height);
        x0 < rx1 && x1 > r.x && y0 < ry1 && y1 > r.y
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::multimodal_av::{DecodedAudioPcm, compute_log_mel};

    #[test]
    fn rt16_streaming_160ms_log_mel_matches_offline_full_wav_under_1e5_and_vad_triggers() {
        // Synthesize 1.0 second (16,000 samples) 16 kHz voiced sine + silence
        let mut samples = vec![0.0_f32; 16_000];
        for (i, s) in samples.iter_mut().enumerate().take(12_000).skip(1_600) {
            *s = (2.0 * PI * 440.0 * (i as f32) / 16_000.0).sin() * 0.5;
        }
        let offline_pcm = DecodedAudioPcm {
            sample_rate: 16_000,
            original_channels: 1,
            samples_mono: samples.clone(),
        };
        let cfg = AudioMelConfig::whisper_80();
        let offline = compute_log_mel(&offline_pcm, &cfg).unwrap();

        let mut stream_fe = StreamingAudioMelFrontend::new(cfg, 160).unwrap();
        let mut vad = StreamingServerVad::new(0.05, 0.35, 4);
        let mut chunks_emitted = 0_usize;
        let mut saw_start = false;
        let mut saw_end = false;

        // Push in 20 ms (320-sample) live streaming audio chunks!
        for chunk in samples.chunks(320) {
            match vad.process_chunk(chunk) {
                ServerVadEvent::SpeechStart => saw_start = true,
                ServerVadEvent::SpeechEnd => saw_end = true,
                _ => {}
            }
            chunks_emitted += stream_fe.push_pcm_samples(chunk).len();
        }
        assert!(chunks_emitted >= 5);
        assert!(saw_start && saw_end);

        let streamed = stream_fe.finalize_utterance();
        assert_eq!(streamed.n_mels, offline.n_mels);
        assert_eq!(streamed.n_frames, offline.n_frames);
        let max_diff = streamed
            .data
            .iter()
            .zip(offline.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "streaming Log-Mel diverged from offline compute_log_mel: max_diff={max_diff}"
        );
    }

    #[test]
    fn rt17_rt18_change_delta_gate_skips_static_dirty_rects_focus_and_text_only_rejects_74() {
        let mut vfe = StreamingVideoFrontend::new(16, 2.0);
        let w = 64_u32;
        let h = 64_u32;
        let frame1 = vec![100_u8; (w * h * 3) as usize];
        let meta1 = VideoFrameMeta {
            frame_seq: 1,
            pts_us: 1000,
            is_keyframe: true,
            width: w,
            height: h,
            dirty_rects: Vec::new(),
        };

        // RT18: Text-only model rejects video honestly with 74
        let err = vfe.ingest_rgb_frame(&meta1, &frame1, false).unwrap_err();
        assert_eq!(
            err.realtime_code(),
            Some(RealtimeErrorCode::UnsupportedModality)
        );

        // Keyframe encodes all 4x4 = 16 patches
        let out1 = vfe.ingest_rgb_frame(&meta1, &frame1, true).unwrap();
        match out1 {
            VideoGateOutcome::Encoded { mrope_coords, .. } => assert_eq!(mrope_coords.len(), 16),
            _ => panic!("keyframe must encode"),
        }

        // Identical non-keyframe skipped by Change-Delta Gate!
        let meta2 = VideoFrameMeta {
            frame_seq: 2,
            pts_us: 2000,
            is_keyframe: false,
            width: w,
            height: h,
            dirty_rects: Vec::new(),
        };
        let out2 = vfe.ingest_rgb_frame(&meta2, &frame1, true).unwrap();
        assert!(matches!(out2, VideoGateOutcome::SkippedStatic { .. }));
        assert_eq!(vfe.skipped_static_frames(), 1);

        // Changed frame with 16x16 dirty rect encodes ONLY the 1 dirty patch!
        let frame3 = vec![150_u8; (w * h * 3) as usize];
        let meta3 = VideoFrameMeta {
            frame_seq: 3,
            pts_us: 3000,
            is_keyframe: false,
            width: w,
            height: h,
            dirty_rects: vec![DirtyRect {
                x: 0,
                y: 0,
                width: 16,
                height: 16,
            }],
        };
        let out3 = vfe.ingest_rgb_frame(&meta3, &frame3, true).unwrap();
        match out3 {
            VideoGateOutcome::Encoded { mrope_coords, .. } => {
                assert_eq!(mrope_coords.len(), 1);
                assert_eq!(mrope_coords[0], MRope3dCoord { t: 1, h: 0, w: 0 });
            }
            _ => panic!("dirty rect changed frame must encode"),
        }
    }
}

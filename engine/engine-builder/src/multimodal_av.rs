//! Pure-Rust zero-dependency audio (WAV/PCM + Log-Mel spectrogram) and video
//! (frame sampling, temporal patch packing, and 3D M-RoPE position coordinates) frontend.
//!
//! Designed as the shared preprocessing foundation for Whisper/Qwen-Audio (`80`/`128`-mel)
//! and Qwen-VL / `Cloudflare/clef-2` spatiotemporal video-language pipelines.

use std::f32::consts::PI;

use tensvode_core_error::{CoreError, CoreResult};

use crate::vision_image::DecodedRgbImage;

// ============================================================================
// Pure-Rust Audio Frontend (RIFF/WAV PCM + Radix-2 STFT + Log-Mel Filterbank)
// ============================================================================

/// Decoded mono 32-bit float PCM audio buffer normalized to `[-1.0, 1.0]`.
#[derive(Clone, Debug)]
pub struct DecodedAudioPcm {
    pub sample_rate: u32,
    pub original_channels: u16,
    pub samples_mono: Vec<f32>,
}

impl DecodedAudioPcm {
    /// Parses a standard RIFF/WAVE PCM file (8/16/24/32-bit integer or 32-bit IEEE float),
    /// downmixing multi-channel streams to mono `f32` in `[-1.0, 1.0]`.
    pub fn from_wav_bytes(bytes: &[u8]) -> CoreResult<Self> {
        if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return Err(CoreError::ArtifactCorrupted(
                "invalid RIFF/WAVE audio header",
            ));
        }
        let mut pos = 12_usize;
        let mut audio_format = 0_u16;
        let mut channels = 0_u16;
        let mut sample_rate = 0_u32;
        let mut bits_per_sample = 0_u16;
        let mut data_slice: Option<&[u8]> = None;

        while pos + 8 <= bytes.len() {
            let chunk_id = &bytes[pos..pos + 4];
            let chunk_size = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            let body_start = pos + 8;
            let body_end = body_start.saturating_add(chunk_size).min(bytes.len());
            let body = &bytes[body_start..body_end];
            if chunk_id == b"fmt " && body.len() >= 16 {
                audio_format = u16::from_le_bytes([body[0], body[1]]);
                channels = u16::from_le_bytes([body[2], body[3]]);
                sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                bits_per_sample = u16::from_le_bytes([body[14], body[15]]);
            } else if chunk_id == b"data" {
                data_slice = Some(body);
            }
            // RIFF chunks are 2-byte aligned.
            pos = body_start.saturating_add(chunk_size + (chunk_size & 1));
        }

        let raw = data_slice.ok_or(CoreError::ArtifactCorrupted("WAV missing data chunk"))?;
        if channels == 0 || sample_rate == 0 {
            return Err(CoreError::ArtifactCorrupted("WAV missing valid fmt chunk"));
        }
        let ch = usize::from(channels);
        let bytes_per_sample = usize::from(bits_per_sample / 8);
        if bytes_per_sample == 0 {
            return Err(CoreError::Unsupported("unsupported WAV bit depth"));
        }
        let frame_bytes = ch * bytes_per_sample;
        let n_frames = raw.len() / frame_bytes;
        let mut samples_mono = Vec::with_capacity(n_frames);
        let inv_ch = 1.0_f32 / (ch as f32);

        for f in 0..n_frames {
            let mut sum = 0.0_f32;
            for c in 0..ch {
                let off = f * frame_bytes + c * bytes_per_sample;
                let s = match (audio_format, bits_per_sample) {
                    (1, 8) => (f32::from(raw[off]) - 128.0_f32) / 128.0_f32,
                    (1, 16) => {
                        let v = i16::from_le_bytes([raw[off], raw[off + 1]]);
                        f32::from(v) / 32768.0_f32
                    }
                    (1, 24) => {
                        let sign = if (raw[off + 2] & 0x80) != 0 {
                            0xFF
                        } else {
                            0x00
                        };
                        let v = i32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], sign]);
                        (v as f32) / 8_388_608.0_f32
                    }
                    (1, 32) => {
                        let v = i32::from_le_bytes([
                            raw[off],
                            raw[off + 1],
                            raw[off + 2],
                            raw[off + 3],
                        ]);
                        (v as f32) / 2_147_483_648.0_f32
                    }
                    (3, 32) => {
                        f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
                    }
                    _ => {
                        return Err(CoreError::Unsupported(
                            "WAV decoder supports PCM 8/16/24/32-bit int and 32-bit IEEE float",
                        ));
                    }
                };
                sum += s;
            }
            samples_mono.push((sum * inv_ch).clamp(-1.0, 1.0));
        }

        Ok(Self {
            sample_rate,
            original_channels: channels,
            samples_mono,
        })
    }

    /// Resamples the mono waveform to `target_rate` using linear interpolation.
    #[must_use]
    pub fn resample_linear(&self, target_rate: u32) -> Self {
        if target_rate == 0 || target_rate == self.sample_rate || self.samples_mono.is_empty() {
            return self.clone();
        }
        let ratio = (self.sample_rate as f64) / (target_rate as f64);
        let out_len = ((self.samples_mono.len() as f64) / ratio).round().max(1.0) as usize;
        let mut out = Vec::with_capacity(out_len);
        let last = self.samples_mono.len() - 1;
        for i in 0..out_len {
            let src = (i as f64) * ratio;
            let idx = (src.floor() as usize).min(last);
            let next = (idx + 1).min(last);
            let frac = (src - (idx as f64)) as f32;
            out.push(self.samples_mono[idx] * (1.0 - frac) + self.samples_mono[next] * frac);
        }
        Self {
            sample_rate: target_rate,
            original_channels: self.original_channels,
            samples_mono: out,
        }
    }
}

/// Configuration for Log-Mel spectrogram feature extraction.
#[derive(Clone, Debug)]
pub struct AudioMelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub f_min: f32,
    pub f_max: f32,
}

impl AudioMelConfig {
    /// Standard Whisper 80-bin 16 kHz Log-Mel configuration (25 ms window, 10 ms hop).
    #[must_use]
    pub fn whisper_80() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 400,
            hop_length: 160,
            n_mels: 80,
            f_min: 0.0,
            f_max: 8_000.0,
        }
    }

    /// Standard Whisper-v3 / Qwen-Audio 128-bin 16 kHz Log-Mel configuration.
    #[must_use]
    pub fn qwen_audio_128() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 400,
            hop_length: 160,
            n_mels: 128,
            f_min: 0.0,
            f_max: 8_000.0,
        }
    }
}

/// Log-Mel spectrogram tensor (`[n_mels, n_frames]` row-major).
#[derive(Clone, Debug)]
pub struct LogMelSpectrogram {
    pub n_mels: usize,
    pub n_frames: usize,
    pub data: Vec<f32>,
}

/// Computes a Whisper/Qwen-Audio compatible Log-Mel spectrogram from mono PCM audio.
pub fn compute_log_mel(
    audio: &DecodedAudioPcm,
    cfg: &AudioMelConfig,
) -> CoreResult<LogMelSpectrogram> {
    if cfg.n_fft == 0 || cfg.hop_length == 0 || cfg.n_mels == 0 || cfg.sample_rate == 0 {
        return Err(CoreError::Config("invalid AudioMelConfig parameters"));
    }
    let nyquist = (cfg.sample_rate as f32) * 0.5;
    if !cfg.f_min.is_finite()
        || !cfg.f_max.is_finite()
        || cfg.f_min < 0.0
        || cfg.f_max <= cfg.f_min
        || cfg.f_max > nyquist
    {
        return Err(CoreError::Config(
            "invalid AudioMelConfig frequency band: require 0 <= f_min < f_max <= sample_rate/2",
        ));
    }
    let resampled = audio.resample_linear(cfg.sample_rate);
    let samples = &resampled.samples_mono;
    if samples.is_empty() {
        return Err(CoreError::InvalidLayout("empty audio buffer"));
    }

    let fft_len = cfg.n_fft.next_power_of_two();
    let n_bins = fft_len / 2 + 1;
    let n_frames = samples.len().saturating_sub(cfg.n_fft) / cfg.hop_length + 1;

    // Periodic Hann window.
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

    let mut mel_spec = vec![0.0_f32; cfg.n_mels * n_frames];
    let mut re = vec![0.0_f32; fft_len];
    let mut im = vec![0.0_f32; fft_len];
    let mut power = vec![0.0_f32; n_bins];
    let mut max_log = f32::NEG_INFINITY;

    for frame in 0..n_frames {
        let start = frame * cfg.hop_length;
        re.fill(0.0);
        im.fill(0.0);
        for i in 0..cfg.n_fft {
            let s = samples.get(start + i).copied().unwrap_or(0.0);
            re[i] = s * window[i];
        }
        fft_radix2_in_place(&mut re, &mut im);
        for k in 0..n_bins {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }
        for m in 0..cfg.n_mels {
            let row = &filters[m * n_bins..(m + 1) * n_bins];
            let mut energy = 0.0_f32;
            for k in 0..n_bins {
                energy += row[k] * power[k];
            }
            let log_val = energy.max(1e-10_f32).log10();
            if log_val > max_log {
                max_log = log_val;
            }
            mel_spec[m * n_frames + frame] = log_val;
        }
    }

    let floor = max_log - 8.0_f32;
    for v in &mut mel_spec {
        *v = (v.max(floor) + 4.0_f32) * 0.25_f32;
    }

    Ok(LogMelSpectrogram {
        n_mels: cfg.n_mels,
        n_frames,
        data: mel_spec,
    })
}

fn hz_to_mel_htk(hz: f32) -> f32 {
    2595.0_f32 * (1.0_f32 + hz / 700.0_f32).log10()
}

fn mel_to_hz_htk(mel: f32) -> f32 {
    700.0_f32 * (10.0_f32.powf(mel / 2595.0_f32) - 1.0_f32)
}

pub(crate) fn build_mel_filterbank(
    sample_rate: f32,
    fft_len: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
) -> Vec<f32> {
    let n_bins = fft_len / 2 + 1;
    let mel_min = hz_to_mel_htk(f_min.max(0.0));
    let mel_max = hz_to_mel_htk(f_max.min(sample_rate * 0.5));
    let mut hz_points = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let frac = (i as f32) / ((n_mels + 1) as f32);
        hz_points.push(mel_to_hz_htk(mel_min + frac * (mel_max - mel_min)));
    }
    let bin_hz = sample_rate / (fft_len as f32);
    let mut bank = vec![0.0_f32; n_mels * n_bins];
    for m in 0..n_mels {
        let f_left = hz_points[m];
        let f_center = hz_points[m + 1];
        let f_right = hz_points[m + 2];
        let norm = 2.0_f32 / (f_right - f_left).max(1e-6_f32);
        for k in 0..n_bins {
            let freq = (k as f32) * bin_hz;
            let w = if freq >= f_left && freq <= f_center && f_center > f_left {
                (freq - f_left) / (f_center - f_left)
            } else if freq > f_center && freq <= f_right && f_right > f_center {
                (f_right - freq) / (f_right - f_center)
            } else {
                0.0_f32
            };
            bank[m * n_bins + k] = w * norm;
        }
    }
    bank
}

pub(crate) fn fft_radix2_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2_usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0_f32 * PI / (len as f32);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut start = 0_usize;
        while start < n {
            let mut w_re = 1.0_f32;
            let mut w_im = 0.0_f32;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * w_re - im[start + k + half] * w_im;
                let v_im = re[start + k + half] * w_im + im[start + k + half] * w_re;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            start += len;
        }
        len <<= 1;
    }
}

// ============================================================================
// Pure-Rust Video Frontend (Frame Sampling, Temporal Patches, 3D M-RoPE)
// ============================================================================

/// Selected video frame index and timestamp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoFrameSample {
    pub frame_index: usize,
    pub timestamp_sec: f64,
}

/// Frame sampling policy aligned to `temporal_patch_size` (e.g., 2 for Qwen-VL / Clef-2).
#[derive(Clone, Copy, Debug)]
pub struct VideoSamplePolicy {
    pub target_fps: f64,
    pub max_frames: usize,
    pub temporal_patch_size: usize,
}

impl Default for VideoSamplePolicy {
    fn default() -> Self {
        Self {
            target_fps: 2.0,
            max_frames: 32,
            temporal_patch_size: 2,
        }
    }
}

/// Uniformly samples frame indices from a video clip, enforcing `max_frames` and aligning
/// the sampled frame count to a multiple of `temporal_patch_size`.
#[must_use]
pub fn sample_video_frames(
    total_frames: usize,
    source_fps: f64,
    policy: &VideoSamplePolicy,
) -> Vec<VideoFrameSample> {
    if total_frames == 0 || source_fps <= 0.0 || policy.max_frames == 0 {
        return Vec::new();
    }
    let tp = policy.temporal_patch_size.max(1);
    let duration = (total_frames as f64) / source_fps;
    let desired = (duration * policy.target_fps.max(0.1)).round().max(1.0) as usize;
    let capped = desired.min(policy.max_frames).min(total_frames);
    let aligned = if capped >= tp { (capped / tp) * tp } else { tp };
    let mut out = Vec::with_capacity(aligned);
    for i in 0..aligned {
        let idx = if aligned == 1 {
            0
        } else {
            ((i as f64) * ((total_frames - 1) as f64) / ((aligned - 1) as f64)).round() as usize
        };
        let idx = idx.min(total_frames - 1);
        out.push(VideoFrameSample {
            frame_index: idx,
            timestamp_sec: (idx as f64) / source_fps,
        });
    }
    out
}

/// 3D Multimodal RoPE coordinate `(temporal, height, width)` per sequence token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MRoPePosition3D {
    pub t: usize,
    pub h: usize,
    pub w: usize,
}

/// Input sequence segment for 3D M-RoPE coordinate assignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MRoPeSegment {
    Text {
        len: usize,
    },
    Image {
        grid_h: usize,
        grid_w: usize,
    },
    Video {
        grid_t: usize,
        grid_h: usize,
        grid_w: usize,
    },
}

/// Builds monotonic 3D M-RoPE `(t, h, w)` coordinates across interleaved text, image, and
/// video token spans (compatible with Qwen-VL / Qwen4-VL / Clef-2 rotary encoding).
#[must_use]
pub fn build_multimodal_3d_mrope_positions(segments: &[MRoPeSegment]) -> Vec<MRoPePosition3D> {
    let mut out = Vec::new();
    let mut cursor = 0_usize;
    for &seg in segments {
        match seg {
            MRoPeSegment::Text { len } => {
                for i in 0..len {
                    let p = cursor + i;
                    out.push(MRoPePosition3D { t: p, h: p, w: p });
                }
                cursor += len;
            }
            MRoPeSegment::Image { grid_h, grid_w } => {
                for y in 0..grid_h {
                    for x in 0..grid_w {
                        out.push(MRoPePosition3D {
                            t: cursor,
                            h: cursor + y,
                            w: cursor + x,
                        });
                    }
                }
                cursor += grid_h.max(grid_w).max(1);
            }
            MRoPeSegment::Video {
                grid_t,
                grid_h,
                grid_w,
            } => {
                for t in 0..grid_t {
                    for y in 0..grid_h {
                        for x in 0..grid_w {
                            out.push(MRoPePosition3D {
                                t: cursor + t,
                                h: cursor + y,
                                w: cursor + x,
                            });
                        }
                    }
                }
                cursor += grid_t.max(grid_h).max(grid_w).max(1);
            }
        }
    }
    out
}

/// Packed spatiotemporal patches `[grid_t * grid_h * grid_w, 3 * t_patch * patch * patch]`.
#[derive(Clone, Debug)]
pub struct TemporalPatchTensor {
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub patch_dim: usize,
    pub data: Vec<f32>,
}

/// Packs a sequence of RGB video frames into normalized spatiotemporal patches ready for
/// 3D patch-embedding convolution.
pub fn pack_temporal_video_patches(
    frames: &[DecodedRgbImage],
    temporal_patch_size: usize,
    patch_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> CoreResult<TemporalPatchTensor> {
    if frames.is_empty() || temporal_patch_size == 0 || patch_size == 0 {
        return Err(CoreError::InvalidLayout(
            "video patch packing requires non-empty frames and positive patch sizes",
        ));
    }
    let w = frames[0].width;
    let h = frames[0].height;
    if w == 0 || h == 0 || w % patch_size != 0 || h % patch_size != 0 {
        return Err(CoreError::InvalidLayout(
            "video frame dimensions must be multiples of patch_size",
        ));
    }
    for f in frames {
        if f.width != w || f.height != h {
            return Err(CoreError::InvalidLayout(
                "all video frames must share identical width and height",
            ));
        }
    }
    let padded_t = frames.len().div_ceil(temporal_patch_size) * temporal_patch_size;
    let grid_t = padded_t / temporal_patch_size;
    let grid_h = h / patch_size;
    let grid_w = w / patch_size;
    let patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
    let hw = w * h;

    let chws: Vec<Vec<f32>> = frames
        .iter()
        .map(|f| f.to_normalized_chw(mean, std))
        .collect();
    let mut data = vec![0.0_f32; grid_t * grid_h * grid_w * patch_dim];
    for gt in 0..grid_t {
        for py in 0..grid_h {
            for px in 0..grid_w {
                let tok = (gt * grid_h + py) * grid_w + px;
                let dst = &mut data[tok * patch_dim..(tok + 1) * patch_dim];
                let mut cursor = 0_usize;
                for c in 0..3 {
                    let c_off = c * hw;
                    for dt in 0..temporal_patch_size {
                        let f_idx = (gt * temporal_patch_size + dt).min(frames.len() - 1);
                        let chw = &chws[f_idx];
                        for ky in 0..patch_size {
                            let row = c_off + (py * patch_size + ky) * w + px * patch_size;
                            dst[cursor..cursor + patch_size]
                                .copy_from_slice(&chw[row..row + patch_size]);
                            cursor += patch_size;
                        }
                    }
                }
            }
        }
    }

    Ok(TemporalPatchTensor {
        grid_t,
        grid_h,
        grid_w,
        patch_dim,
        data,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn build_pcm16_wav(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16_u32.to_le_bytes());
        out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1_u16.to_le_bytes()); // mono
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        out.extend_from_slice(&2_u16.to_le_bytes());
        out.extend_from_slice(&16_u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn wav_pcm_and_log_mel_detect_440hz_tone_peak() {
        let sr = 16_000_u32;
        let n = 4_000_usize; // 250 ms
        let samples: Vec<i16> = (0..n)
            .map(|i| {
                let t = (i as f32) / (sr as f32);
                ((2.0 * PI * 440.0 * t).sin() * 24000.0) as i16
            })
            .collect();
        let wav = build_pcm16_wav(sr, &samples);
        let decoded = DecodedAudioPcm::from_wav_bytes(&wav).unwrap();
        assert_eq!(decoded.sample_rate, sr);
        assert_eq!(decoded.samples_mono.len(), n);

        let cfg = AudioMelConfig::whisper_80();
        let mel = compute_log_mel(&decoded, &cfg).unwrap();
        assert_eq!(mel.n_mels, 80);
        assert!(mel.n_frames >= 20);
        assert!(mel.data.iter().all(|v| v.is_finite()));

        // Find the mel bin with maximum average energy across frames; 440 Hz falls near bin 14-18.
        let mut best_bin = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for m in 0..mel.n_mels {
            let mean: f32 = (0..mel.n_frames)
                .map(|f| mel.data[m * mel.n_frames + f])
                .sum::<f32>()
                / (mel.n_frames as f32);
            if mean > best_val {
                best_val = mean;
                best_bin = m;
            }
        }
        assert!(
            (10..=22).contains(&best_bin),
            "440 Hz tone peaked at unexpected mel bin {best_bin}"
        );
    }

    #[test]
    fn video_sampling_temporal_patching_and_3d_mrope_align() {
        let policy = VideoSamplePolicy {
            target_fps: 2.0,
            max_frames: 16,
            temporal_patch_size: 2,
        };
        let samples = sample_video_frames(300, 30.0, &policy);
        assert_eq!(samples.len(), 16);
        assert_eq!(samples[0].frame_index, 0);
        assert_eq!(samples[15].frame_index, 299);
        assert!(
            samples
                .windows(2)
                .all(|w| w[1].timestamp_sec > w[0].timestamp_sec)
        );

        let frame = DecodedRgbImage {
            width: 8,
            height: 8,
            rgb: vec![128_u8; 8 * 8 * 3],
        };
        let tensor =
            pack_temporal_video_patches(&[frame.clone(), frame], 2, 4, [0.5; 3], [0.5; 3]).unwrap();
        assert_eq!(tensor.grid_t, 1);
        assert_eq!(tensor.grid_h, 2);
        assert_eq!(tensor.grid_w, 2);
        assert_eq!(tensor.patch_dim, 3 * 2 * 4 * 4);
        assert_eq!(tensor.data.len(), 4 * tensor.patch_dim);

        let pos = build_multimodal_3d_mrope_positions(&[
            MRoPeSegment::Text { len: 3 },
            MRoPeSegment::Image {
                grid_h: 2,
                grid_w: 2,
            },
            MRoPeSegment::Video {
                grid_t: 2,
                grid_h: 2,
                grid_w: 2,
            },
            MRoPeSegment::Text { len: 2 },
        ]);
        assert_eq!(pos.len(), 3 + 4 + 8 + 2);
        assert_eq!(pos[2], MRoPePosition3D { t: 2, h: 2, w: 2 });
        assert_eq!(pos[3], MRoPePosition3D { t: 3, h: 3, w: 3 });
        assert_eq!(pos[6], MRoPePosition3D { t: 3, h: 4, w: 4 });
        assert_eq!(pos[7], MRoPePosition3D { t: 5, h: 5, w: 5 });
        assert_eq!(pos[15], MRoPePosition3D { t: 7, h: 7, w: 7 });
    }
}

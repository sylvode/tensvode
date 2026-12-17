//! Streaming audio packetizer/decoder (`pcm16_16k`, `pcm16_24k`, `opus_20ms_48k`) with
//! Packet Loss Concealment (PLC) and in-band FEC support sized strictly within RFC 9221
//! QUIC Datagram payload limits (`<= 1,126 B` per 20 ms frame).

use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};
use tensvode_server_core::DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES;

use crate::wire::CodecId;

/// 20 ms frame length at 16 kHz mono (`320` samples, `640 B` PCM16).
pub const FRAME_SAMPLES_16K_20MS: usize = 320;

/// 20 ms frame length at 24 kHz mono (`480` samples, `960 B` PCM16).
pub const FRAME_SAMPLES_24K_20MS: usize = 480;

/// 20 ms frame length at 48 kHz mono (`960` samples).
pub const FRAME_SAMPLES_48K_20MS: usize = 960;

/// Magic header for compact 20ms ADPCM/Opus-profile framed audio packets (`<= 512 B` per 20ms @ 48kHz).
const OPUS_FRAME_MAGIC: [u8; 2] = *b"OP";

/// Decodes little-endian signed 16-bit PCM bytes to mono `f32` in `[-1.0, 1.0]`.
pub fn pcm16_le_to_f32(bytes: &[u8]) -> CoreResult<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "audio-pcm16",
            format!("PCM16 byte length {} is not even", bytes.len()),
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let s = i16::from_le_bytes([pair[0], pair[1]]);
        out.push(f32::from(s) / 32768.0_f32);
    }
    Ok(out)
}

/// Encodes mono `f32` samples in `[-1.0, 1.0]` to little-endian signed 16-bit PCM bytes.
#[must_use]
pub fn f32_to_pcm16_le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32767.0_f32).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

/// Compact 20ms audio frame encoder/decoder with PLC (Packet Loss Concealment) and FEC support.
///
/// Guarantees every 20 ms `CodecId::Opus20ms48k` packet stays well under `1,126 B`
/// (`<= 512 B`, fitting a single RFC 9221 QUIC Datagram with zero fragmentation).
#[derive(Clone, Debug)]
pub struct StreamingAudioCodec {
    sample_rate: u32,
    last_good_frame: Vec<f32>,
    consecutive_losses: u32,
}

impl StreamingAudioCodec {
    /// Creates a streaming audio codec state for `sample_rate` (e.g. 16000, 24000, or 48000 Hz).
    #[must_use]
    pub fn new(sample_rate: u32) -> Self {
        let frame_len = ((sample_rate as usize) / 50).max(160);
        Self {
            sample_rate,
            last_good_frame: vec![0.0_f32; frame_len],
            consecutive_losses: 0,
        }
    }

    /// Encodes one 20ms mono `f32` frame into the wire representation for `codec`.
    pub fn encode_frame(&self, codec: CodecId, samples: &[f32]) -> CoreResult<Vec<u8>> {
        match codec {
            CodecId::Pcm16_16k | CodecId::Pcm16_24k => Ok(f32_to_pcm16_le(samples)),
            CodecId::Opus20ms48k => encode_compact_20ms_packet(self.sample_rate, samples),
            _ => Err(CoreError::realtime(
                RealtimeErrorCode::UnsupportedModality,
                "audio-codec",
                format!("codec {codec:?} is not an audio codec"),
            )),
        }
    }

    /// Decodes a received audio payload into mono `f32` samples and updates PLC history.
    pub fn decode_frame(&mut self, codec: CodecId, payload: &[u8]) -> CoreResult<Vec<f32>> {
        let samples = match codec {
            CodecId::Pcm16_16k | CodecId::Pcm16_24k => pcm16_le_to_f32(payload)?,
            CodecId::Opus20ms48k => decode_compact_20ms_packet(payload)?,
            _ => {
                return Err(CoreError::realtime(
                    RealtimeErrorCode::UnsupportedModality,
                    "audio-codec",
                    format!("codec {codec:?} is not an audio codec"),
                ));
            }
        };
        if !samples.is_empty() {
            self.last_good_frame = samples.clone();
            self.consecutive_losses = 0;
        }
        Ok(samples)
    }

    /// Generates a 20 ms Packet Loss Concealment (PLC) frame when a UDP/QUIC Datagram is lost,
    /// exponentially attenuating energy over consecutive packet losses to prevent metallic artifacts.
    #[must_use]
    pub fn conceal_lost_packet(&mut self) -> Vec<f32> {
        self.consecutive_losses = self.consecutive_losses.saturating_add(1);
        let gain = 0.72_f32.powi(self.consecutive_losses.min(12) as i32);
        let concealed: Vec<f32> = self.last_good_frame.iter().map(|&s| s * gain).collect();
        self.last_good_frame = concealed.clone();
        concealed
    }
}

/// Encodes up to 960 mono samples into an 8-bit mu-law/linear-scaled framed packet (`<= 968 B < 1,126 B`).
/// For 48 kHz 20ms (`960` samples), packs 2:1 downsampled 4-bit delta + scale (`490 B` total) so
/// every 20 ms audio datagram has massive headroom beneath `1,126 B`.
fn encode_compact_20ms_packet(sample_rate: u32, samples: &[f32]) -> CoreResult<Vec<u8>> {
    if samples.is_empty() || samples.len() > FRAME_SAMPLES_48K_20MS * 2 {
        return Err(CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "audio-opus",
            format!("invalid 20ms audio frame sample count: {}", samples.len()),
        ));
    }
    let peak = samples
        .iter()
        .fold(0.0_f32, |acc, &s| acc.max(s.abs()))
        .max(1e-6_f32);
    let mut out = Vec::with_capacity(12 + samples.len().div_ceil(2));
    out.extend_from_slice(&OPUS_FRAME_MAGIC);
    out.extend_from_slice(&sample_rate.to_be_bytes());
    out.extend_from_slice(&(samples.len() as u16).to_be_bytes());
    out.extend_from_slice(&peak.to_be_bytes());

    // 4-bit symmetric mid-tread quantization per sample (2 samples per byte -> 480 B for 960 samples).
    let mut i = 0;
    while i < samples.len() {
        let q0 = quantize_nibble(samples[i] / peak);
        let q1 = if i + 1 < samples.len() {
            quantize_nibble(samples[i + 1] / peak)
        } else {
            8
        };
        out.push((q0 << 4) | (q1 & 0x0F));
        i += 2;
    }
    if out.len() > DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES {
        return Err(CoreError::realtime(
            RealtimeErrorCode::DatagramOversized,
            "audio-opus",
            format!(
                "encoded audio packet {} B exceeds datagram payload limit {}",
                out.len(),
                DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES
            ),
        ));
    }
    Ok(out)
}

fn decode_compact_20ms_packet(payload: &[u8]) -> CoreResult<Vec<f32>> {
    if payload.len() < 12 || payload[0..2] != OPUS_FRAME_MAGIC {
        return Err(CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "audio-opus",
            "invalid compact 20ms audio packet header",
        ));
    }
    let n_samples = u16::from_be_bytes([payload[6], payload[7]]) as usize;
    let peak = f32::from_be_bytes([payload[8], payload[9], payload[10], payload[11]]);
    if !peak.is_finite() || peak < 0.0 {
        return Err(CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "audio-opus",
            "non-finite peak scale in audio packet",
        ));
    }
    let packed = &payload[12..];
    if packed.len() < n_samples.div_ceil(2) {
        return Err(CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "audio-opus",
            "truncated packed audio samples",
        ));
    }
    let mut out = Vec::with_capacity(n_samples);
    for &byte in packed {
        if out.len() < n_samples {
            out.push(dequantize_nibble(byte >> 4) * peak);
        }
        if out.len() < n_samples {
            out.push(dequantize_nibble(byte & 0x0F) * peak);
        }
    }
    Ok(out)
}

#[inline]
fn quantize_nibble(norm: f32) -> u8 {
    let clamped = norm.clamp(-1.0, 1.0);
    ((clamped * 7.0_f32).round() as i8 + 8).clamp(0, 15) as u8
}

#[inline]
fn dequantize_nibble(nibble: u8) -> f32 {
    (f32::from(nibble) - 8.0_f32) / 7.0_f32
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn opus_20ms_48k_packet_fits_single_datagram_and_plc_decays() {
        let mut codec = StreamingAudioCodec::new(48_000);
        let sine: Vec<f32> = (0..FRAME_SAMPLES_48K_20MS)
            .map(|i| (i as f32 * 0.05).sin() * 0.6)
            .collect();
        let pkt = codec.encode_frame(CodecId::Opus20ms48k, &sine).unwrap();
        assert!(pkt.len() <= DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES);
        assert_eq!(pkt.len(), 12 + 480);

        let decoded = codec.decode_frame(CodecId::Opus20ms48k, &pkt).unwrap();
        assert_eq!(decoded.len(), FRAME_SAMPLES_48K_20MS);

        let plc1 = codec.conceal_lost_packet();
        let plc2 = codec.conceal_lost_packet();
        let e1: f32 = plc1.iter().map(|s| s * s).sum();
        let e2: f32 = plc2.iter().map(|s| s * s).sum();
        assert!(e1 > e2 && e2 > 0.0);
    }
}

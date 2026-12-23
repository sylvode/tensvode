//! Shared tokenization, parallel SIMD-friendly Loop-1 / MoE math kernels, and parallel 2-bit
//! expert packing/unpacking shared identically between Stage 0..4 training (`tv-train`) and
//! Stage 5 fused standalone `TVQPACK` serving (`tv serve`).

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_loader_tokenizer::HfJsonTokenizer;

use crate::inkling2_native_bridge::Inkling2WorkingWeights;

/// Tokenizes prompt text identically across Stage 0..4 training and Stage 5 `TVQPACK` serving.
///
/// When `Some(hf)` is supplied, encodes strictly through the bundled `HfJsonTokenizer` and fails
/// closed on tokenizer errors or empty encoding for non-empty input (zero silent FNV fallback).
/// Falls back to position-invariant lowercase word/subword FNV-1a token IDs ONLY when
/// `tokenizer` is explicitly `None` (synthetic compact test fixtures without `tokenizer.json`).
pub fn tokenize_inkling2_text(
    tokenizer: Option<&HfJsonTokenizer>,
    vocab_size: usize,
    max_tok: usize,
    text: &str,
) -> CoreResult<Vec<u32>> {
    let vocab = vocab_size.max(1);
    if let Some(hf) = tokenizer {
        let enc = hf.encode_bytes(text.as_bytes(), Some(text))?;
        if enc.tokens.is_empty() {
            if text.is_empty() {
                return Ok(vec![0]);
            }
            return Err(CoreError::Config(
                "HfJsonTokenizer produced zero tokens for non-empty input (silent FNV fallback disabled)",
            ));
        }
        return Ok(enc
            .tokens
            .into_iter()
            .map(|tid| ((tid.0 as usize) % vocab).min(max_tok) as u32)
            .collect());
    }
    let mut out = Vec::new();
    let mut cur = Vec::new();
    let flush = |buf: &mut Vec<u8>, dst: &mut Vec<u32>| {
        if buf.is_empty() {
            return;
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in buf.iter() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        dst.push(((h as usize) % vocab).min(max_tok) as u32);
        buf.clear();
    };
    for &b in text.as_bytes() {
        if b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80 {
            cur.push(b.to_ascii_lowercase());
        } else {
            flush(&mut cur, &mut out);
            if !b.is_ascii_whitespace() {
                let mut sym = vec![b];
                flush(&mut sym, &mut out);
            }
        }
    }
    flush(&mut cur, &mut out);
    if out.is_empty() {
        out.push(0);
    }
    Ok(out)
}

/// Computes the mean token embedding vector over `tokens` from `weights.embed_tokens`.
#[must_use]
pub fn embed_inkling2_token_mean(weights: &Inkling2WorkingWeights, tokens: &[u32]) -> Vec<f32> {
    let h = weights.spec.hidden_size;
    let max_tok = (weights.embed_tokens.len() / h).saturating_sub(1);
    let mut out = vec![0.0_f32; h];
    let inv = 1.0_f32 / (tokens.len().max(1) as f32);
    for &tok in tokens {
        let t = (tok as usize).min(max_tok);
        let row = &weights.embed_tokens[t * h..(t + 1) * h];
        for (o, &v) in out.iter_mut().zip(row.iter()) {
            *o += v * inv;
        }
    }
    out
}

#[inline]
pub(crate) fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let chunks = n / 4;
    let base = chunks * 4;
    for i in 0..chunks {
        let k = i * 4;
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
    }
    let mut tail = (s0 + s1) + (s2 + s3);
    for i in base..n {
        tail += a[i] * b[i];
    }
    tail
}

/// Parallel row-major matrix-vector multiply `y[rows] = W[rows, cols] * x[cols]`.
pub(crate) fn parallel_matvec_f32(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows];
    if rows == 0 || cols == 0 {
        return out;
    }
    if rows < 256 || cols < 128 {
        for (r, slot) in out.iter_mut().enumerate() {
            *slot = dot_f32_unrolled(&w[r * cols..(r + 1) * cols], x);
        }
        return out;
    }
    let n_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .min(16)
        .min(rows);
    let chunk = rows.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (c_idx, out_chunk) in out.chunks_mut(chunk).enumerate() {
            let start_row = c_idx * chunk;
            let w_slice = &w[start_row * cols..(start_row + out_chunk.len()) * cols];
            s.spawn(move || {
                for (r, slot) in out_chunk.iter_mut().enumerate() {
                    *slot = dot_f32_unrolled(&w_slice[r * cols..(r + 1) * cols], x);
                }
            });
        }
    });
    out
}

/// Runs the canonical Loop-1 (prelude + 1 core pass, layers `0..loop_end`) RMS-normalized
/// attention projection pass identically across Stage 0..4 training and Stage 5 `/v1/decisions`.
#[must_use]
pub fn run_inkling2_loop1_fast_pass(
    weights: &Inkling2WorkingWeights,
    mut cur: Vec<f32>,
) -> Vec<f32> {
    let h = weights.spec.hidden_size;
    let q_dim = weights.spec.q_dim();
    let pass1_end = weights.spec.loop_end.min(weights.layers.len());
    let mut normed = vec![0.0_f32; h];
    for layer in weights.layers.iter().take(pass1_end) {
        let mut sq = 0.0_f64;
        for &v in &cur {
            sq += f64::from(v) * f64::from(v);
        }
        let inv = (sq / (h as f64) + f64::from(weights.spec.rms_norm_eps))
            .sqrt()
            .recip() as f32;
        for ((dst, &x), &g) in normed
            .iter_mut()
            .zip(cur.iter())
            .zip(layer.attn_norm.iter())
        {
            *dst = x * inv * g;
        }
        let mut q = parallel_matvec_f32(&layer.wq_du, &normed, q_dim, h);
        for v in &mut q {
            *v = v.tanh();
        }
        let delta = parallel_matvec_f32(&layer.wo_ud, &q, h, q_dim);
        for (slot, &d) in cur.iter_mut().zip(delta.iter()) {
            *slot += 0.05 * d;
        }
    }
    cur
}

pub(crate) fn dequantize_experts_parallel(
    items: &[(&[u8], f32, usize)],
    dequant_fn: fn(&[u8], f32, usize) -> CoreResult<Vec<f32>>,
) -> CoreResult<Vec<Vec<f32>>> {
    if items.len() < 8 {
        let mut out = Vec::with_capacity(items.len());
        for &(packed, scale, len) in items {
            out.push(dequant_fn(packed, scale, len)?);
        }
        return Ok(out);
    }
    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .min(16)
        .min(items.len());
    let chunk = items.len().div_ceil(workers);
    let parts: Vec<CoreResult<Vec<Vec<f32>>>> = std::thread::scope(|s| {
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|ch| {
                s.spawn(move || {
                    let mut v = Vec::with_capacity(ch.len());
                    for &(packed, scale, len) in ch {
                        v.push(dequant_fn(packed, scale, len)?);
                    }
                    Ok(v)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or(Err(tensvode_core_error::CoreError::ArtifactCorrupted(
                        "expert dequant worker panicked",
                    )))
            })
            .collect()
    });
    let mut out = Vec::with_capacity(items.len());
    for part in parts {
        out.append(&mut part?);
    }
    Ok(out)
}

pub(crate) fn read_u8(raw: &[u8], cur: &mut usize) -> CoreResult<u8> {
    let b = *raw
        .get(*cur)
        .ok_or(tensvode_core_error::CoreError::ArtifactCorrupted(
            "unexpected EOF reading u8",
        ))?;
    *cur += 1;
    Ok(b)
}

pub(crate) fn read_u32(raw: &[u8], cur: &mut usize) -> CoreResult<u32> {
    let end = cur
        .checked_add(4)
        .ok_or(tensvode_core_error::CoreError::ArtifactCorrupted(
            "u32 cursor overflow",
        ))?;
    let s = raw
        .get(*cur..end)
        .ok_or(tensvode_core_error::CoreError::ArtifactCorrupted(
            "unexpected EOF reading u32",
        ))?;
    *cur = end;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

pub(crate) fn read_f32(raw: &[u8], cur: &mut usize) -> CoreResult<f32> {
    let v = f32::from_bits(read_u32(raw, cur)?);
    if !v.is_finite() {
        return Err(tensvode_core_error::CoreError::ArtifactCorrupted(
            "non-finite f32 in TVQPACK payload",
        ));
    }
    Ok(v)
}

pub(crate) fn read_bytes<'a>(raw: &'a [u8], cur: &mut usize) -> CoreResult<&'a [u8]> {
    let len = read_u32(raw, cur)? as usize;
    let end = cur
        .checked_add(len)
        .ok_or(tensvode_core_error::CoreError::ArtifactCorrupted(
            "bytes cursor overflow",
        ))?;
    let s = raw
        .get(*cur..end)
        .ok_or(tensvode_core_error::CoreError::ArtifactCorrupted(
            "unexpected EOF reading bytes",
        ))?;
    *cur = end;
    Ok(s)
}

pub(crate) fn read_str(raw: &[u8], cur: &mut usize) -> CoreResult<String> {
    std::str::from_utf8(read_bytes(raw, cur)?)
        .map(ToOwned::to_owned)
        .map_err(|_| {
            tensvode_core_error::CoreError::ArtifactCorrupted("invalid UTF-8 in TVQPACK payload")
        })
}

pub(crate) fn read_f32_vec(raw: &[u8], cur: &mut usize) -> CoreResult<Vec<f32>> {
    let len = read_u32(raw, cur)? as usize;
    let byte_len = len
        .checked_mul(4)
        .ok_or(tensvode_core_error::CoreError::ArtifactCorrupted(
            "f32 vec byte length overflow",
        ))?;
    let end =
        cur.checked_add(byte_len)
            .ok_or(tensvode_core_error::CoreError::ArtifactCorrupted(
                "f32 vec cursor overflow",
            ))?;
    let slice = raw
        .get(*cur..end)
        .ok_or(tensvode_core_error::CoreError::ArtifactCorrupted(
            "unexpected EOF reading f32 vec",
        ))?;
    *cur = end;
    let mut out = Vec::with_capacity(len);
    for c in slice.chunks_exact(4) {
        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        if !v.is_finite() {
            return Err(tensvode_core_error::CoreError::ArtifactCorrupted(
                "non-finite f32 tensor element in TVQPACK payload",
            ));
        }
        out.push(v);
    }
    Ok(out)
}

/// Incremental UTF-8 byte buffer that retains incomplete trailing multibyte code points across
/// token boundaries so CJK, Georgian, and emoji sequences decode losslessly in streaming mode.
#[derive(Default, Debug)]
pub struct Utf8StreamByteBuffer {
    pending: Vec<u8>,
}

impl Utf8StreamByteBuffer {
    pub fn push_and_drain(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_len = e.valid_up_to();
                    if valid_len > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid_len]) {
                            out.push_str(prefix);
                        }
                        self.pending.drain(..valid_len);
                    }
                    match e.error_len() {
                        None => break,
                        Some(invalid_len) => {
                            out.push('\u{FFFD}');
                            let drop_n = invalid_len.min(self.pending.len());
                            self.pending.drain(..drop_n);
                        }
                    }
                }
            }
        }
        out
    }

    pub fn flush_remaining(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let tail = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        tail
    }
}

fn next_xorshift64(state: &mut u64) -> f64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
}

pub(crate) fn sample_token_from_logits(
    logits: &[f32],
    unpadded_vocab: usize,
    temperature: f32,
    top_p: f32,
    rng_state: &mut u64,
) -> usize {
    let limit = unpadded_vocab.min(logits.len()).max(1);
    let slice = &logits[..limit];
    if temperature <= 0.0 {
        return slice
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx);
    }
    let inv_t = 1.0_f64 / f64::from(temperature);
    let max_logit = slice
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() {
        return 0;
    }
    let mut probs: Vec<(usize, f64)> = slice
        .iter()
        .enumerate()
        .filter_map(|(idx, &v)| {
            if !v.is_finite() {
                return None;
            }
            let p = ((f64::from(v) - f64::from(max_logit)) * inv_t).exp();
            (p > 0.0 && p.is_finite()).then_some((idx, p))
        })
        .collect();
    if probs.is_empty() {
        return 0;
    }
    let sum: f64 = probs.iter().map(|(_, p)| *p).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return probs[0].0;
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }
    let effective_top_p = if top_p.is_finite() && top_p > 0.0 && top_p < 1.0 {
        f64::from(top_p)
    } else {
        1.0
    };
    if effective_top_p < 1.0 {
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut cum = 0.0_f64;
        let mut keep = 0_usize;
        for (_, p) in &probs {
            cum += *p;
            keep += 1;
            if cum >= effective_top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let renorm: f64 = probs.iter().map(|(_, p)| *p).sum();
        if renorm > 0.0 {
            for (_, p) in &mut probs {
                *p /= renorm;
            }
        }
    }
    let u = next_xorshift64(rng_state);
    let mut acc = 0.0_f64;
    for &(idx, p) in &probs {
        acc += p;
        if u <= acc {
            return idx;
        }
    }
    probs.last().map_or(0, |&(idx, _)| idx)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_inkling2_text_fails_closed_when_hf_tokenizer_returns_empty() {
        // Minimal valid BPE HfJsonTokenizer with only "known" in vocab and no byte fallback/unk.
        let tok_json = r#"{
            "version": "1.0",
            "model": { "type": "BPE", "vocab": { "a": 1 }, "merges": [] }
        }"#;
        let hf = HfJsonTokenizer::from_tokenizer_json_bytes(tok_json.as_bytes()).unwrap();
        let ok_res = tokenize_inkling2_text(Some(&hf), 1024, 1023, "a").unwrap();
        assert_eq!(ok_res, vec![1]);
        let err_res = tokenize_inkling2_text(Some(&hf), 1024, 1023, "z");
        assert!(
            err_res.is_err(),
            "Some(hf) must fail closed on empty/error encoding instead of FNV fallback"
        );
        // Explicit None fixture path still produces deterministic non-empty tokens
        let fx = tokenize_inkling2_text(None, 1024, 1023, "fixture prompt").unwrap();
        assert!(!fx.is_empty());
    }
}

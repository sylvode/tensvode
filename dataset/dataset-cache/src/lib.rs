//! `tensvode-dataset-cache` — Immutable pre-tokenized shard cache with `(dataset_id, tokenizer_digest, format_ver)`
//! fingerprint verification, FNV-1a binary shard checksums, and resumable cursor slicing.

use std::collections::HashMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_dataset_core::TokenizedTrainingSample;

pub const TOKEN_SHARD_MAGIC: &[u8; 8] = b"TVTKSHD1";

#[derive(Debug, Default)]
pub struct TokenizedDatasetCache {
    shards: HashMap<(String, u64), Vec<TokenizedTrainingSample>>,
}

impl TokenizedDatasetCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(
        &mut self,
        dataset_id: String,
        tok_digest: u64,
        data: Vec<TokenizedTrainingSample>,
    ) {
        self.shards.insert((dataset_id, tok_digest), data);
    }

    #[must_use]
    pub fn get(&self, dataset_id: &str, tok_digest: u64) -> Option<&[TokenizedTrainingSample]> {
        self.shards
            .get(&(dataset_id.to_string(), tok_digest))
            .map(Vec::as_slice)
    }

    /// Resumable cursor view returning `&shard[cursor..]` without copying.
    pub fn get_resumed_slice(
        &self,
        dataset_id: &str,
        tok_digest: u64,
        cursor: usize,
    ) -> CoreResult<&[TokenizedTrainingSample]> {
        let slice = self
            .get(dataset_id, tok_digest)
            .ok_or(CoreError::Config("cached tokenized shard missing"))?;
        if cursor > slice.len() {
            return Err(CoreError::InvalidLayout(
                "resume cursor exceeds cached shard sample count",
            ));
        }
        Ok(&slice[cursor..])
    }
}

/// Serializes an immutable pre-tokenized shard bound to `(dataset_digest, tokenizer_digest)` + 64-bit checksum.
#[must_use]
pub fn encode_immutable_token_shard(
    dataset_digest: u64,
    tokenizer_digest: u64,
    samples: &[TokenizedTrainingSample],
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(TOKEN_SHARD_MAGIC);
    buf.extend_from_slice(&dataset_digest.to_le_bytes());
    buf.extend_from_slice(&tokenizer_digest.to_le_bytes());
    buf.extend_from_slice(&(samples.len() as u32).to_le_bytes());

    for s in samples {
        buf.extend_from_slice(&s.sample_id.to_le_bytes());
        buf.extend_from_slice(&(s.class_label as u32).to_le_bytes());
        buf.extend_from_slice(&(s.input_tokens.len() as u32).to_le_bytes());
        for &tok in &s.input_tokens {
            buf.extend_from_slice(&tok.0.to_le_bytes());
        }
        for &tgt in &s.loss_targets {
            let encoded: u32 = match tgt {
                Some(v) => (v as u32).saturating_add(1),
                None => 0,
            };
            buf.extend_from_slice(&encoded.to_le_bytes());
        }
    }
    let crc = fnv1a64(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf
}

/// Verifies `(expected_dataset_digest, expected_tokenizer_digest)` and payload checksum before returning samples
/// starting at `resume_cursor`!
pub fn decode_immutable_token_shard(
    raw: &[u8],
    expected_dataset_digest: u64,
    expected_tokenizer_digest: u64,
    resume_cursor: usize,
) -> CoreResult<Vec<TokenizedTrainingSample>> {
    if raw.len() < 36 || &raw[..8] != TOKEN_SHARD_MAGIC {
        return Err(CoreError::ArtifactCorrupted("invalid TVTKSHD1 magic"));
    }
    let payload_end = raw.len() - 8;
    let stored_crc = read_u64(raw, payload_end);
    if fnv1a64(&raw[..payload_end]) != stored_crc {
        return Err(CoreError::ArtifactCorrupted(
            "TVTKSHD1 shard checksum mismatch",
        ));
    }
    let ds_dig = read_u64(raw, 8);
    let tk_dig = read_u64(raw, 16);
    if ds_dig != expected_dataset_digest || tk_dig != expected_tokenizer_digest {
        return Err(CoreError::Config(
            "cached token shard fingerprint mismatch (dataset or tokenizer changed)",
        ));
    }
    let count = read_u32(raw, 24) as usize;
    if resume_cursor > count {
        return Err(CoreError::InvalidLayout(
            "resume_cursor exceeds shard sample count",
        ));
    }

    let mut pos = 28_usize;
    let mut out = Vec::with_capacity(count - resume_cursor);
    for idx in 0..count {
        if pos + 16 > payload_end {
            return Err(CoreError::ArtifactCorrupted(
                "truncated TVTKSHD1 record header",
            ));
        }
        let sample_id = read_u64(raw, pos);
        let class_label = read_u32(raw, pos + 8) as usize;
        let len = read_u32(raw, pos + 12) as usize;
        pos += 16;
        let needed = len
            .checked_mul(8)
            .ok_or(CoreError::ArtifactCorrupted("shard token byte overflow"))?;
        if pos + needed > payload_end {
            return Err(CoreError::ArtifactCorrupted(
                "truncated TVTKSHD1 token array",
            ));
        }
        if idx >= resume_cursor {
            let mut input_tokens = Vec::with_capacity(len);
            for i in 0..len {
                input_tokens.push(TokenId(read_u32(raw, pos + i * 4)));
            }
            let t_base = pos + len * 4;
            let mut loss_targets = Vec::with_capacity(len);
            for i in 0..len {
                let code = read_u32(raw, t_base + i * 4);
                loss_targets.push(if code == 0 {
                    None
                } else {
                    Some((code - 1) as usize)
                });
            }
            out.push(TokenizedTrainingSample {
                sample_id,
                input_tokens,
                loss_targets,
                class_label,
            });
        }
        pos += needed;
    }
    if pos != payload_end {
        return Err(CoreError::ArtifactCorrupted(
            "trailing unparsed bytes in TVTKSHD1",
        ));
    }
    Ok(out)
}

fn read_u64(raw: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        raw[off],
        raw[off + 1],
        raw[off + 2],
        raw[off + 3],
        raw[off + 4],
        raw[off + 5],
        raw[off + 6],
        raw[off + 7],
    ])
}

fn read_u32(raw: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn immutable_token_shard_rejects_stale_tokenizer_fingerprint_and_supports_cursor_resume() {
        let samples = vec![
            TokenizedTrainingSample {
                sample_id: 10,
                input_tokens: vec![TokenId(3), TokenId(4)],
                loss_targets: vec![None, Some(4)],
                class_label: 0,
            },
            TokenizedTrainingSample {
                sample_id: 11,
                input_tokens: vec![TokenId(5), TokenId(6)],
                loss_targets: vec![Some(5), Some(6)],
                class_label: 1,
            },
        ];
        let raw = encode_immutable_token_shard(0xAA11, 0xBB22, &samples);
        // Wrong tokenizer digest MUST reject!
        assert!(decode_immutable_token_shard(&raw, 0xAA11, 0xBB99, 0).is_err());

        // Resume from cursor = 1 returns only sample 11!
        let tail = decode_immutable_token_shard(&raw, 0xAA11, 0xBB22, 1).unwrap();
        assert_eq!(tail, vec![samples[1].clone()]);
    }
}

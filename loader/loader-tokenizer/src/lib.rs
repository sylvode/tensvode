//! `tensvode-loader-tokenizer` — Deterministic byte-level + HuggingFace `tokenizer.json`
//! (ByteLevel BPE & WordPiece) security tokenizers with exact reverse `ByteSpan` mapping and
//! WHATWG `String::from_utf8_lossy` incremental UTF-8 alignment.

pub mod hf_json;

pub use hf_json::{HfJsonTokenizer, HfTokenizerAlgorithm, Utf8TokenStreamDecoder};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::{EncodedInput, IncrementalDetokenizer, Tokenizer};
use tensvode_core_types::{ByteSpan, TokenId};

pub const BOS_TOKEN_ID: TokenId = TokenId(256);
pub const EOS_TOKEN_ID: TokenId = TokenId(257);
pub const PAD_TOKEN_ID: TokenId = TokenId(258);

/// Canonical 1,024-token byte-level security tokenizer for `Tier-0` (`tv-micro-sec-hybrid`).
#[derive(Clone, Debug)]
pub struct ByteSecurityTokenizer {
    vocab: Vec<Vec<u8>>,
    merges: Vec<(Vec<u8>, TokenId)>,
    digest_64: u64,
}

impl ByteSecurityTokenizer {
    #[must_use]
    pub fn tier0_micro_1024() -> Self {
        let mut vocab = Vec::with_capacity(1024);
        for b in 0..=255_u8 {
            vocab.push(vec![b]);
        }
        vocab.push(b"<bos>".to_vec());
        vocab.push(b"<eos>".to_vec());
        vocab.push(b"<pad>".to_vec());

        let security_lexicon: &[&[u8]] = &[
            b"SELECT ",
            b"DROP TABLE",
            b"UNION ALL",
            b"SECRET=",
            b"AKIA",
            b"Bearer ",
            b"password",
            b"../",
            b"/etc/passwd",
            b"<script>",
            b"</stop>",
            b"{\"risk\":",
            b"\"high\"}",
            b"\"low\"}",
            b"KEY_MATERIAL",
            b"ALERT",
            b"SECURITY",
            b"NORMAL",
            b"INJECTION",
        ];
        let mut merges = Vec::new();
        for &entry in security_lexicon {
            let tid = TokenId(vocab.len() as u32);
            vocab.push(entry.to_vec());
            merges.push((entry.to_vec(), tid));
        }
        while vocab.len() < 1024 {
            let idx = vocab.len();
            vocab.push(format!("<tok_{idx}>").into_bytes());
        }
        merges.sort_by_key(|m| std::cmp::Reverse(m.0.len()));

        Self {
            vocab,
            merges,
            digest_64: 0x5456_1024_2026_0016,
        }
    }
}

impl Tokenizer for ByteSecurityTokenizer {
    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    fn eos_token(&self) -> TokenId {
        EOS_TOKEN_ID
    }

    fn bos_token(&self) -> Option<TokenId> {
        Some(BOS_TOKEN_ID)
    }

    fn encode_bytes(&self, raw: &[u8], as_utf8_text: Option<&str>) -> CoreResult<EncodedInput> {
        let mut tokens = Vec::with_capacity(raw.len());
        let mut spans = Vec::with_capacity(raw.len());
        let mut pos = 0_usize;
        while pos < raw.len() {
            let mut matched: Option<(usize, TokenId)> = None;
            for (pat, tid) in &self.merges {
                if raw[pos..].starts_with(pat) {
                    matched = Some((pat.len(), *tid));
                    break;
                }
            }
            let (step, tok) = matched.unwrap_or((1, TokenId(u32::from(raw[pos]))));
            let span = ByteSpan::checked_for_bytes(pos, pos + step, raw, as_utf8_text).ok_or(
                CoreError::InvalidLayout("tokenizer produced out-of-bounds byte span"),
            )?;
            tokens.push(tok);
            spans.push(span);
            pos += step;
        }
        Ok(EncodedInput {
            tokens,
            byte_spans: spans,
        })
    }

    fn token_bytes(&self, token: TokenId) -> CoreResult<&[u8]> {
        let idx = token.0 as usize;
        if token == BOS_TOKEN_ID || token == EOS_TOKEN_ID || token == PAD_TOKEN_ID {
            return Ok(&[]);
        }
        self.vocab
            .get(idx)
            .map(Vec::as_slice)
            .ok_or(CoreError::InvalidLayout("TokenId exceeds vocabulary size"))
    }

    fn decode_batch_lossy(&self, tokens: &[TokenId]) -> CoreResult<String> {
        let mut raw = Vec::new();
        for &t in tokens {
            raw.extend_from_slice(self.token_bytes(t)?);
        }
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }

    fn semantic_digest_64(&self) -> u64 {
        self.digest_64
    }
}

/// Stateful UTF-8 streaming decoder aligned 100% with `String::from_utf8_lossy` on incomplete tails!
#[derive(Debug, Default)]
pub struct LossyUtf8StreamDecoder {
    pending: Vec<u8>,
}

impl LossyUtf8StreamDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl IncrementalDetokenizer for LossyUtf8StreamDecoder {
    fn push_token_bytes(&mut self, raw_bytes: &[u8]) -> String {
        self.pending.extend_from_slice(raw_bytes);
        let mut emitted = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    emitted.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid_up_to]) {
                            emitted.push_str(prefix);
                        }
                        self.pending.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        Some(invalid_len) => {
                            emitted.push('\u{FFFD}');
                            self.pending.drain(..invalid_len);
                        }
                        None => {
                            break;
                        }
                    }
                }
            }
        }
        emitted
    }

    fn finish_lossy(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let flushed = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        flushed
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn streaming_and_batch_utf8_match_on_split_multibyte_and_truncated_tail() {
        let tok = ByteSecurityTokenizer::tier0_micro_1024();
        let tokens = [
            TokenId(0xE2),
            TokenId(0x82),
            TokenId(0xAC),
            TokenId(0xE2),
            TokenId(0x82),
        ];
        let batch_str = tok.decode_batch_lossy(&tokens).unwrap();

        let mut stream = LossyUtf8StreamDecoder::new();
        let mut streamed = String::new();
        for &t in &tokens {
            streamed.push_str(&stream.push_token_bytes(tok.token_bytes(t).unwrap()));
        }
        streamed.push_str(&stream.finish_lossy());
        assert_eq!(streamed, "\u{20AC}\u{FFFD}");
        assert_eq!(streamed, batch_str);
    }

    #[test]
    fn huggingface_tokenizer_json_bpe_and_wordpiece_preserve_exact_byte_spans() {
        // 1. Qwen2.5/Llama-3 style ByteLevel BPE `tokenizer.json` (`Ġ` = \u{0120} = 0x20 space)
        let bpe_json = r#"{
            "version": "1.0",
            "added_tokens": [
                {"id": 10, "content": "<|im_start|>", "special": true},
                {"id": 11, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "S": 0, "E": 1, "C": 2, "\u0120": 3, "k": 4, "e": 5, "y": 6,
                    "SE": 7, "SEC": 8, "\u0120k": 9, "\u0120ke": 12, "\u0120key": 13
                },
                "merges": [
                    "S E",
                    "SE C",
                    "\u0120 k",
                    "\u0120k e",
                    "\u0120ke y"
                ]
            }
        }"#;
        let bpe = HfJsonTokenizer::from_tokenizer_json_bytes(bpe_json.as_bytes()).unwrap();
        assert_eq!(bpe.eos_token(), TokenId(11));
        let text = "<|im_start|>SEC key<|im_end|>";
        let enc = bpe.encode_bytes(text.as_bytes(), Some(text)).unwrap();
        assert_eq!(
            enc.tokens,
            vec![TokenId(10), TokenId(8), TokenId(13), TokenId(11)]
        );
        assert_eq!(&text[enc.byte_spans[1].start..enc.byte_spans[1].end], "SEC");
        assert_eq!(
            &text[enc.byte_spans[2].start..enc.byte_spans[2].end],
            " key"
        );
        assert_eq!(bpe.decode_batch_lossy(&enc.tokens).unwrap(), "SEC key");

        // 2. ModernBERT style WordPiece `tokenizer.json`
        let wp_json = r###"{
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "[CLS]", "special": true},
                {"id": 1, "content": "[SEP]", "special": true}
            ],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "vocab": {
                    "[CLS]": 0, "[SEP]": 1, "[UNK]": 2,
                    "sql": 3, "##inject": 4, "alert": 5
                }
            }
        }"###;
        let wp = HfJsonTokenizer::from_tokenizer_json_bytes(wp_json.as_bytes()).unwrap();
        let sample = "sqlinject alert";
        let wp_enc = wp.encode_bytes(sample.as_bytes(), Some(sample)).unwrap();
        assert_eq!(wp_enc.tokens, vec![TokenId(3), TokenId(4), TokenId(5)]);
        assert_eq!(
            &sample[wp_enc.byte_spans[0].start..wp_enc.byte_spans[0].end],
            "sql"
        );
        assert_eq!(
            &sample[wp_enc.byte_spans[1].start..wp_enc.byte_spans[1].end],
            "inject"
        );
        assert_eq!(
            &sample[wp_enc.byte_spans[2].start..wp_enc.byte_spans[2].end],
            "alert"
        );
    }
}

//! `tensvode-core-traits` — Narrow cross-subsystem contracts: Tokenizer with byte-span reverse
//! mapping, streaming UTF-8 detokenizer, vocabulary bitmask, monotonic clock, and CSPRNG entropy.

use tensvode_core_error::CoreResult;
use tensvode_core_types::{ByteSpan, TokenId};

/// Tokenized sequence paired with exact reverse byte-offset spans into raw input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedInput {
    pub tokens: Vec<TokenId>,
    pub byte_spans: Vec<ByteSpan>,
}

/// Cross-subsystem tokenizer contract injected by `Engine` into `Runtime` and `Decode`.
pub trait Tokenizer: Send + Sync {
    fn vocab_size(&self) -> usize;
    fn eos_token(&self) -> TokenId;
    fn bos_token(&self) -> Option<TokenId>;
    fn encode_bytes(&self, raw: &[u8], as_utf8_text: Option<&str>) -> CoreResult<EncodedInput>;
    fn token_bytes(&self, token: TokenId) -> CoreResult<&[u8]>;
    fn decode_batch_lossy(&self, tokens: &[TokenId]) -> CoreResult<String>;
    fn semantic_digest_64(&self) -> u64;
}

/// Incremental byte-to-UTF-8 detokenizer contract matching `String::from_utf8_lossy` at `Finished`.
pub trait IncrementalDetokenizer: Send {
    fn push_token_bytes(&mut self, raw_bytes: &[u8]) -> String;
    fn finish_lossy(&mut self) -> String;
}

/// Compact vocabulary legality bitmask consumed by `decode-grammar` before any Top-K/P truncation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocabularyMask {
    words: Vec<u64>,
    vocab_size: usize,
}

impl VocabularyMask {
    #[must_use]
    pub fn allow_all(vocab_size: usize) -> Self {
        let num_words = vocab_size.div_ceil(64);
        let mut words = vec![u64::MAX; num_words];
        let rem = vocab_size % 64;
        if rem != 0 && !words.is_empty() {
            let last_idx = words.len() - 1;
            words[last_idx] = (1_u64 << rem) - 1;
        }
        Self { words, vocab_size }
    }

    #[must_use]
    pub fn deny_all(vocab_size: usize) -> Self {
        Self {
            words: vec![0_u64; vocab_size.div_ceil(64)],
            vocab_size,
        }
    }

    pub fn set_allowed(&mut self, token: TokenId, allowed: bool) {
        let idx = token.0 as usize;
        if idx >= self.vocab_size {
            return;
        }
        let word = idx / 64;
        let bit = idx % 64;
        if allowed {
            self.words[word] |= 1_u64 << bit;
        } else {
            self.words[word] &= !(1_u64 << bit);
        }
    }

    #[must_use]
    pub fn is_allowed(&self, token: TokenId) -> bool {
        let idx = token.0 as usize;
        if idx >= self.vocab_size {
            return false;
        }
        ((self.words[idx / 64] >> (idx % 64)) & 1) == 1
    }

    #[must_use]
    pub fn any_allowed(&self) -> bool {
        self.words.iter().any(|&w| w != 0)
    }
}

pub trait MonotonicClock: Send + Sync {
    fn now_nanos(&self) -> u64;
}

pub trait EntropySource: Send + Sync {
    fn fill_random_bytes(&self, dest: &mut [u8]) -> CoreResult<()>;
}

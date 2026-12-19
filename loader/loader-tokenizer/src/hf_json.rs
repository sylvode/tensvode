//! HuggingFace `tokenizer.json` loader supporting ByteLevel BPE (Qwen2.5 / Llama-3 / GPT-2)
//! and WordPiece (ModernBERT / BERT) vocabularies with exact pre-normalization `ByteSpan` tracking.

use serde::Deserialize;
use std::collections::HashMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::{EncodedInput, Tokenizer};
use tensvode_core_types::{ByteSpan, TokenId};
use tensvode_loader_manifest::sha2::sha256;

#[derive(Deserialize)]
struct RawHfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    model: RawModelSection,
}

#[derive(Deserialize)]
struct RawAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawMergeEntry {
    SpacePair(String),
    TuplePair([String; 2]),
}

#[derive(Deserialize)]
struct RawModelSection {
    #[serde(rename = "type", default)]
    model_type: String,
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<RawMergeEntry>,
    #[serde(default)]
    unk_token: Option<String>,
    #[serde(default)]
    continuing_subword_prefix: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HfTokenizerAlgorithm {
    ByteLevelBpe,
    WordPiece,
}

/// Builds GPT-2 / Qwen2 / Llama-3 canonical 256-byte `<->` Unicode char table (`Ġ` = `0x20`, `Ċ` = `0x0A`).
fn build_gpt2_byte_unicode_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1_u8..=0xAC {
        bs.push(b);
    }
    for b in 0xAE_u8..=0xFF {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0_u32;
    for b in 0..=255_u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap_or('\u{FFFD}');
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

/// Production HuggingFace `tokenizer.json` runtime implementing `tensvode_core_traits::Tokenizer`.
#[derive(Clone, Debug)]
pub struct HfJsonTokenizer {
    algorithm: HfTokenizerAlgorithm,
    id_to_bytes: Vec<Vec<u8>>,
    id_to_raw_token: Vec<String>,
    is_special: Vec<bool>,
    vocab_str_to_id: HashMap<String, TokenId>,
    /// Added-token matchers (both `special=true` and `special=false`) bucketed by first UTF-8 byte
    /// and sorted longest-first for O(1)-average atomic span matching during `encode_bytes`.
    added_by_first_byte: Box<[Vec<(String, TokenId)>; 256]>,
    bpe_ranks: HashMap<(String, String), usize>,
    byte_to_unicode: [char; 256],
    continuing_prefix: String,
    unk_id: Option<TokenId>,
    bos_id: Option<TokenId>,
    eos_id: TokenId,
    digest_64: u64,
}

impl HfJsonTokenizer {
    /// Parses a standard HuggingFace `tokenizer.json` payload (max 64 MiB).
    pub fn from_tokenizer_json_bytes(json_bytes: &[u8]) -> CoreResult<Self> {
        if json_bytes.is_empty() || json_bytes.len() > 64 * 1024 * 1024 {
            return Err(CoreError::ArtifactVerify(
                "tokenizer.json empty or exceeds 64 MiB safety ceiling",
            ));
        }
        let digest = sha256(json_bytes);
        let digest_64 = u64::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ]);

        let raw: RawHfTokenizerJson = serde_json::from_slice(json_bytes)
            .map_err(|_| CoreError::ArtifactCorrupted("invalid HuggingFace tokenizer.json"))?;

        let algorithm = match raw.model.model_type.as_str() {
            "WordPiece" => HfTokenizerAlgorithm::WordPiece,
            "BPE" | "" => HfTokenizerAlgorithm::ByteLevelBpe,
            _ => {
                return Err(CoreError::Unsupported(
                    "unsupported tokenizer.json model.type (expected BPE or WordPiece)",
                ));
            }
        };

        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_unicode_maps();

        let mut max_id = 0_u32;
        for &id in raw.model.vocab.values() {
            max_id = max_id.max(id);
        }
        for at in &raw.added_tokens {
            max_id = max_id.max(at.id);
        }
        let vocab_len = (max_id as usize)
            .checked_add(1)
            .ok_or(CoreError::ArtifactCorrupted("tokenizer vocab ID overflow"))?;
        if vocab_len == 0 || vocab_len > 512_000 {
            return Err(CoreError::ArtifactCorrupted(
                "tokenizer vocabulary size out of valid [1, 512000] bounds",
            ));
        }

        let mut id_to_bytes = vec![Vec::new(); vocab_len];
        let mut id_to_raw_token = vec![String::new(); vocab_len];
        let mut is_special = vec![false; vocab_len];
        let mut vocab_str_to_id = HashMap::with_capacity(vocab_len);
        let continuing_prefix = raw
            .model
            .continuing_subword_prefix
            .unwrap_or_else(|| "##".to_string());

        for (tok_str, id) in raw.model.vocab {
            let tid = TokenId(id);
            let raw_b = match algorithm {
                HfTokenizerAlgorithm::ByteLevelBpe => {
                    let mut decoded = Vec::with_capacity(tok_str.len());
                    let mut all_mapped = true;
                    for ch in tok_str.chars() {
                        if let Some(&b) = unicode_to_byte.get(&ch) {
                            decoded.push(b);
                        } else {
                            all_mapped = false;
                            break;
                        }
                    }
                    if all_mapped {
                        decoded
                    } else {
                        tok_str.as_bytes().to_vec()
                    }
                }
                HfTokenizerAlgorithm::WordPiece => {
                    if let Some(stripped) = tok_str.strip_prefix(&continuing_prefix) {
                        stripped.as_bytes().to_vec()
                    } else {
                        tok_str.as_bytes().to_vec()
                    }
                }
            };
            id_to_bytes[id as usize] = raw_b;
            id_to_raw_token[id as usize] = tok_str.clone();
            vocab_str_to_id.insert(tok_str, tid);
        }

        let mut added_by_first_byte: Box<[Vec<(String, TokenId)>; 256]> = vec![Vec::new(); 256]
            .into_boxed_slice()
            .try_into()
            .map_err(|_| {
                CoreError::InvalidLayout("failed initializing added-token dispatch table")
            })?;
        let mut bos_id = None;
        let mut eos_id = None;

        for at in raw.added_tokens {
            let tid = TokenId(at.id);
            id_to_bytes[at.id as usize] = at.content.as_bytes().to_vec();
            id_to_raw_token[at.id as usize] = at.content.clone();
            is_special[at.id as usize] = at.special;
            vocab_str_to_id.insert(at.content.clone(), tid);
            if at.special {
                if matches!(
                    at.content.as_str(),
                    "<s>" | "<|begin_of_text|>" | "<bos>" | "[CLS]" | "<｜begin▁of▁sentence｜>"
                ) && bos_id.is_none()
                {
                    bos_id = Some(tid);
                }
                if matches!(
                    at.content.as_str(),
                    "</s>"
                        | "<|endoftext|>"
                        | "<|im_end|>"
                        | "<|eot_id|>"
                        | "<eos>"
                        | "[SEP]"
                        | "<｜end▁of▁sentence｜>"
                ) && eos_id.is_none()
                {
                    eos_id = Some(tid);
                }
            }
            if let Some(&first_b) = at.content.as_bytes().first() {
                added_by_first_byte[usize::from(first_b)].push((at.content, tid));
            }
        }
        // Longest added token first within each first-byte bucket so `<|endoftext|>` matches completely.
        for bucket in added_by_first_byte.iter_mut() {
            bucket.sort_by_key(|p| std::cmp::Reverse(p.0.len()));
        }

        let mut bpe_ranks = HashMap::with_capacity(raw.model.merges.len());
        for (rank, entry) in raw.model.merges.into_iter().enumerate() {
            let pair = match entry {
                RawMergeEntry::SpacePair(s) => {
                    let Some((l, r)) = s.split_once(' ') else {
                        return Err(CoreError::ArtifactCorrupted(
                            "malformed BPE merge pair in tokenizer.json",
                        ));
                    };
                    (l.to_string(), r.to_string())
                }
                RawMergeEntry::TuplePair([l, r]) => (l, r),
            };
            bpe_ranks.insert(pair, rank);
        }

        let unk_id = raw
            .model
            .unk_token
            .as_deref()
            .and_then(|u| vocab_str_to_id.get(u).copied());
        let resolved_eos = eos_id
            .or_else(|| vocab_str_to_id.get("<|endoftext|>").copied())
            .or_else(|| vocab_str_to_id.get("</s>").copied())
            .or_else(|| vocab_str_to_id.get("[SEP]").copied())
            .unwrap_or(TokenId((vocab_len - 1) as u32));

        Ok(Self {
            algorithm,
            id_to_bytes,
            id_to_raw_token,
            is_special,
            vocab_str_to_id,
            added_by_first_byte,
            bpe_ranks,
            byte_to_unicode,
            continuing_prefix,
            unk_id,
            bos_id,
            eos_id: resolved_eos,
            digest_64,
        })
    }

    #[must_use]
    pub const fn algorithm(&self) -> HfTokenizerAlgorithm {
        self.algorithm
    }

    /// Returns raw decoded token bytes INCLUDING special tokens (matching HuggingFace
    /// `backend_tokenizer.decode([token_id], skip_special_tokens=False)`).
    pub fn raw_token_bytes(&self, token: TokenId) -> CoreResult<&[u8]> {
        self.id_to_bytes
            .get(token.0 as usize)
            .map(Vec::as_slice)
            .ok_or(CoreError::InvalidLayout(
                "TokenId exceeds HF vocabulary size",
            ))
    }

    /// Returns the raw vocabulary string (`backend_tokenizer.id_to_token(token_id)`).
    #[must_use]
    pub fn id_to_token(&self, token: TokenId) -> Option<&str> {
        self.id_to_raw_token
            .get(token.0 as usize)
            .map(String::as_str)
    }

    /// Looks up the exact token ID for a vocabulary or added-token string.
    #[must_use]
    pub fn token_id_for_str(&self, token: &str) -> Option<TokenId> {
        self.vocab_str_to_id.get(token).copied()
    }

    fn encode_bpe_segment(
        &self,
        raw_full: &[u8],
        seg_start: usize,
        seg_end: usize,
        as_utf8_text: Option<&str>,
        tokens: &mut Vec<TokenId>,
        spans: &mut Vec<ByteSpan>,
    ) -> CoreResult<()> {
        if seg_start >= seg_end {
            return Ok(());
        }
        // Split following DeepSeek / GPT-4 / Llama-3 ByteLevel BPE pre-tokenization:
        // 1) ASCII digit runs in chunks of 1..=3 (`\p{N}{1,3}`)
        // 2) `[punct][A-Za-z]+` (e.g. `_search`, `.len`, `<usize`, `(nums`)
        // 3) ` ?[A-Za-z]+` (optional leading single space + ASCII letters)
        // 4) ` ?[punct]+[\r\n]*` (optional leading single space + contiguous punctuation/operators e.g. ` ->`, ` &[`, ` ==`)
        // 5) contiguous non-ASCII UTF-8 bytes (CJK / Cyrillic / accented UTF-8)
        // 6) whitespace runs keeping trailing single space attached to the next word/punct when possible
        let is_ascii_punct = |b: u8| b.is_ascii_punctuation();
        let mut cursor = seg_start;
        while cursor < seg_end {
            let chunk_start = cursor;
            let b0 = raw_full[cursor];
            if b0.is_ascii_digit() {
                let mut n = 0_usize;
                while cursor < seg_end && raw_full[cursor].is_ascii_digit() && n < 3 {
                    cursor += 1;
                    n += 1;
                }
            } else if (is_ascii_punct(b0) || b0 == b' ')
                && cursor + 1 < seg_end
                && raw_full[cursor + 1].is_ascii_alphabetic()
            {
                cursor += 2;
                while cursor < seg_end && raw_full[cursor].is_ascii_alphabetic() {
                    cursor += 1;
                }
            } else if b0.is_ascii_alphabetic() {
                cursor += 1;
                while cursor < seg_end && raw_full[cursor].is_ascii_alphabetic() {
                    cursor += 1;
                }
            } else if b0 == b' ' && cursor + 1 < seg_end && is_ascii_punct(raw_full[cursor + 1]) {
                cursor += 2;
                while cursor < seg_end && is_ascii_punct(raw_full[cursor]) {
                    cursor += 1;
                }
                while cursor < seg_end && matches!(raw_full[cursor], b'\r' | b'\n') {
                    cursor += 1;
                }
            } else if is_ascii_punct(b0) {
                cursor += 1;
                while cursor < seg_end && is_ascii_punct(raw_full[cursor]) {
                    cursor += 1;
                }
                while cursor < seg_end && matches!(raw_full[cursor], b'\r' | b'\n') {
                    cursor += 1;
                }
            } else if b0 >= 0x80 {
                // Keep contiguous non-ASCII UTF-8 bytes together for multi-byte CJK/UTF-8 BPE merges
                while cursor < seg_end && raw_full[cursor] >= 0x80 {
                    cursor += 1;
                }
            } else if matches!(b0, b'\r' | b'\n') {
                cursor += 1;
                while cursor < seg_end && matches!(raw_full[cursor], b'\r' | b'\n') {
                    cursor += 1;
                }
            } else if b0 == b' ' || b0 == b'\t' {
                cursor += 1;
                while cursor < seg_end && matches!(raw_full[cursor], b' ' | b'\t') {
                    cursor += 1;
                }
                // Preserve a single trailing space for the next word/punct chunk (`\s+(?!\S)`).
                if cursor - chunk_start > 1
                    && cursor < seg_end
                    && raw_full[cursor - 1] == b' '
                    && (raw_full[cursor].is_ascii_alphabetic() || is_ascii_punct(raw_full[cursor]))
                {
                    cursor -= 1;
                }
            } else {
                cursor += 1;
            }
            self.apply_bpe_merges_with_spans(
                raw_full,
                chunk_start,
                cursor,
                as_utf8_text,
                tokens,
                spans,
            )?;
        }
        Ok(())
    }

    fn apply_bpe_merges_with_spans(
        &self,
        raw_full: &[u8],
        start: usize,
        end: usize,
        as_utf8_text: Option<&str>,
        tokens: &mut Vec<TokenId>,
        spans: &mut Vec<ByteSpan>,
    ) -> CoreResult<()> {
        // Initialize 1 symbol per raw byte with its exact [b_idx, b_idx + 1) byte range
        let mut symbols: Vec<(String, usize, usize)> = (start..end)
            .map(|idx| {
                let mut s = String::with_capacity(4);
                s.push(self.byte_to_unicode[raw_full[idx] as usize]);
                (s, idx, idx + 1)
            })
            .collect();

        while symbols.len() >= 2 {
            let mut best: Option<(usize, usize)> = None; // (rank, left_idx)
            for i in 0..symbols.len() - 1 {
                let key = (symbols[i].0.clone(), symbols[i + 1].0.clone());
                if let Some(&rank) = self.bpe_ranks.get(&key) {
                    if best.is_none_or(|(b_rank, _)| rank < b_rank) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, idx)) = best else {
                break;
            };
            let right = symbols.remove(idx + 1);
            symbols[idx].0.push_str(&right.0);
            symbols[idx].2 = right.2;
        }

        for (sym, b_lo, b_hi) in symbols {
            if let Some(&tid) = self.vocab_str_to_id.get(&sym) {
                let span = ByteSpan::checked_for_bytes(b_lo, b_hi, raw_full, as_utf8_text).ok_or(
                    CoreError::InvalidLayout("BPE produced out-of-bounds byte span"),
                )?;
                tokens.push(tid);
                spans.push(span);
            } else if let Some(unk) = self.unk_id {
                let span = ByteSpan::checked_for_bytes(b_lo, b_hi, raw_full, as_utf8_text).ok_or(
                    CoreError::InvalidLayout("BPE UNK produced out-of-bounds byte span"),
                )?;
                tokens.push(unk);
                spans.push(span);
            } else {
                return Err(CoreError::ArtifactCorrupted(
                    "ByteLevel BPE symbol missing from vocab without unk_token",
                ));
            }
        }
        Ok(())
    }

    fn encode_wordpiece_segment(
        &self,
        raw_full: &[u8],
        seg_start: usize,
        seg_end: usize,
        as_utf8_text: Option<&str>,
        tokens: &mut Vec<TokenId>,
        spans: &mut Vec<ByteSpan>,
    ) -> CoreResult<()> {
        let text = std::str::from_utf8(&raw_full[seg_start..seg_end])
            .map_err(|_| CoreError::InvalidLayout("WordPiece requires valid UTF-8 input"))?;
        let mut rel = 0_usize;
        let bytes = text.as_bytes();
        while rel < bytes.len() {
            if bytes[rel].is_ascii_whitespace() {
                rel += 1;
                continue;
            }
            let word_start = rel;
            if bytes[rel].is_ascii_punctuation() {
                rel += 1;
            } else {
                while rel < bytes.len()
                    && !bytes[rel].is_ascii_whitespace()
                    && !bytes[rel].is_ascii_punctuation()
                {
                    rel += 1;
                }
            }
            let word = &text[word_start..rel];
            let mut sub_off = 0_usize;
            let mut sub_toks = Vec::new();
            let mut hit_unk = false;
            while sub_off < word.len() {
                let mut end_try = word.len();
                let mut found = None;
                while end_try > sub_off {
                    if word.is_char_boundary(end_try) {
                        let piece = &word[sub_off..end_try];
                        let cand = if sub_off == 0 {
                            piece.to_string()
                        } else {
                            format!("{}{}", self.continuing_prefix, piece)
                        };
                        if let Some(&tid) = self.vocab_str_to_id.get(&cand) {
                            found = Some((tid, end_try));
                            break;
                        }
                    }
                    end_try -= 1;
                }
                if let Some((tid, next_off)) = found {
                    sub_toks.push((
                        tid,
                        seg_start + word_start + sub_off,
                        seg_start + word_start + next_off,
                    ));
                    sub_off = next_off;
                } else {
                    hit_unk = true;
                    break;
                }
            }
            if hit_unk {
                let unk = self.unk_id.ok_or(CoreError::ArtifactCorrupted(
                    "WordPiece OOV token encountered without unk_token",
                ))?;
                let span = ByteSpan::checked_for_bytes(
                    seg_start + word_start,
                    seg_start + rel,
                    raw_full,
                    as_utf8_text,
                )
                .ok_or(CoreError::InvalidLayout("WordPiece UNK span invalid"))?;
                tokens.push(unk);
                spans.push(span);
            } else {
                for (tid, lo, hi) in sub_toks {
                    let span = ByteSpan::checked_for_bytes(lo, hi, raw_full, as_utf8_text)
                        .ok_or(CoreError::InvalidLayout("WordPiece span invalid"))?;
                    tokens.push(tid);
                    spans.push(span);
                }
            }
        }
        Ok(())
    }
}

impl Tokenizer for HfJsonTokenizer {
    fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    fn eos_token(&self) -> TokenId {
        self.eos_id
    }

    fn bos_token(&self) -> Option<TokenId> {
        self.bos_id
    }

    fn encode_bytes(&self, raw: &[u8], as_utf8_text: Option<&str>) -> CoreResult<EncodedInput> {
        let mut tokens = Vec::new();
        let mut spans = Vec::new();
        let mut pos = 0_usize;
        let mut seg_start = 0_usize;

        while pos < raw.len() {
            let mut matched_special: Option<(usize, TokenId)> = None;
            let bucket = &self.added_by_first_byte[usize::from(raw[pos])];
            for (pat, tid) in bucket {
                if raw[pos..].starts_with(pat.as_bytes()) {
                    matched_special = Some((pat.len(), *tid));
                    break;
                }
            }
            if let Some((slen, stid)) = matched_special {
                if seg_start < pos {
                    match self.algorithm {
                        HfTokenizerAlgorithm::ByteLevelBpe => self.encode_bpe_segment(
                            raw,
                            seg_start,
                            pos,
                            as_utf8_text,
                            &mut tokens,
                            &mut spans,
                        )?,
                        HfTokenizerAlgorithm::WordPiece => self.encode_wordpiece_segment(
                            raw,
                            seg_start,
                            pos,
                            as_utf8_text,
                            &mut tokens,
                            &mut spans,
                        )?,
                    }
                }
                let sp = ByteSpan::checked_for_bytes(pos, pos + slen, raw, as_utf8_text)
                    .ok_or(CoreError::InvalidLayout("special token span invalid"))?;
                tokens.push(stid);
                spans.push(sp);
                pos += slen;
                seg_start = pos;
            } else {
                pos += 1;
            }
        }
        if seg_start < raw.len() {
            match self.algorithm {
                HfTokenizerAlgorithm::ByteLevelBpe => self.encode_bpe_segment(
                    raw,
                    seg_start,
                    raw.len(),
                    as_utf8_text,
                    &mut tokens,
                    &mut spans,
                )?,
                HfTokenizerAlgorithm::WordPiece => self.encode_wordpiece_segment(
                    raw,
                    seg_start,
                    raw.len(),
                    as_utf8_text,
                    &mut tokens,
                    &mut spans,
                )?,
            }
        }
        Ok(EncodedInput {
            tokens,
            byte_spans: spans,
        })
    }

    fn token_bytes(&self, token: TokenId) -> CoreResult<&[u8]> {
        let idx = token.0 as usize;
        if idx >= self.id_to_bytes.len() {
            return Err(CoreError::InvalidLayout(
                "TokenId exceeds HF vocabulary size",
            ));
        }
        if self.is_special[idx] {
            return Ok(&[]);
        }
        Ok(self.id_to_bytes[idx].as_slice())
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

/// Incremental UTF-8 byte-stream decoder across BPE token boundaries (`R06`).
///
/// Holds incomplete trailing UTF-8 byte sequences (e.g., Georgian `ჭ` `0xE1 0x83 0xAD` split across
/// two BPE tokens `[0xE1, 0x83]` and `[0xAD]`) until subsequent tokens complete the codepoint,
/// guaranteeing streaming output matches batch `String::from_utf8_lossy` identically.
#[derive(Clone, Debug, Default)]
pub struct Utf8TokenStreamDecoder {
    pending: Vec<u8>,
}

impl Utf8TokenStreamDecoder {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Feeds raw bytes for the next token and returns all newly completed UTF-8 text.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() && self.pending.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(valid_str) => {
                    out.push_str(valid_str);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid]) {
                            out.push_str(prefix);
                        }
                        self.pending.drain(..valid);
                        continue;
                    }
                    if let Some(invalid_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..invalid_len);
                    } else {
                        // Incomplete multi-byte UTF-8 sequence at end of buffer; wait for next token.
                        break;
                    }
                }
            }
        }
        out
    }

    /// Flushes any trailing incomplete UTF-8 bytes at EOS / end-of-turn using WHATWG replacement.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let tail = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        tail
    }

    /// Clears buffered bytes (e.g., on barge-in interruption / reset).
    pub fn clear(&mut self) {
        self.pending.clear();
    }
}

#[cfg(test)]
mod utf8_stream_tests {
    use super::Utf8TokenStreamDecoder;

    #[test]
    fn audit19_r06_utf8_stream_decoder_preserves_multitoken_georgian_and_cjk_emoji() {
        // Georgian `ჭ` (U+10ED) = [0xE1, 0x83, 0xAD], split across two BPE tokens [0xE1, 0x83] + [0xAD]
        // Emoji `🚀` (U+1F680) = [0xF0, 0x9F, 0x9A, 0x80], split across 3 tokens
        // CJK `中` (U+4E2D) = [0xE4, 0xB8, 0xAD], split 1 + 2 bytes
        let chunks: &[&[u8]] = &[
            b"hi ",
            &[0xE1, 0x83],
            &[0xAD],
            b" ",
            &[0xE4],
            &[0xB8, 0xAD],
            &[0xF0, 0x9F],
            &[0x9A],
            &[0x80],
            b"!",
        ];
        let mut raw = Vec::new();
        for c in chunks {
            raw.extend_from_slice(c);
        }
        let batch = String::from_utf8_lossy(&raw).into_owned();
        assert_eq!(batch, "hi ჭ 中🚀!");

        let mut dec = Utf8TokenStreamDecoder::new();
        let mut streamed = String::new();
        for c in chunks {
            streamed.push_str(&dec.push_bytes(c));
        }
        streamed.push_str(&dec.flush());
        assert_eq!(
            streamed, batch,
            "R06: streaming UTF-8 decode must match batch decode identically (no replacement chars)"
        );
        assert!(!streamed.contains('\u{FFFD}'));

        // Truncated trailing byte at EOF flushes identically to batch lossy decode:
        let mut dec2 = Utf8TokenStreamDecoder::new();
        let mut s2 = dec2.push_bytes(&[0xE1, 0x83]);
        assert!(
            s2.is_empty(),
            "incomplete sequence must buffer, not emit U+FFFD early"
        );
        s2.push_str(&dec2.flush());
        assert_eq!(s2, String::from_utf8_lossy(&[0xE1, 0x83]));
    }
}

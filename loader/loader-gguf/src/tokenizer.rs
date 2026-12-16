//! Native GGUF embedded ByteLevel BPE tokenizer (`GgufEmbeddedTokenizer`) implementing
//! `tensvode_core_traits::Tokenizer` directly from GGUF header metadata (`tokenizer.ggml.*`)
//! without requiring an external `tokenizer.json`.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::{EncodedInput, Tokenizer};
use tensvode_core_types::{ByteSpan, TokenId};

use crate::{GgufValue, MAX_GGUF_TOKENIZER_ARRAY_LEN, gguf_value_as_u32};

/// GGML token type ID designating control / special tokens (`LLAMA_TOKEN_TYPE_CONTROL`).
pub const GGML_TOKEN_TYPE_CONTROL: i32 = 3;
/// GGML token type ID designating user-defined special tokens (`LLAMA_TOKEN_TYPE_USER_DEFINED`).
pub const GGML_TOKEN_TYPE_USER_DEFINED: i32 = 4;

/// Builds the canonical GPT-2 / Qwen2 / Qwen4 256-byte `<->` Unicode character mapping
/// (`0x20` -> `U+0120`, `0x0A` -> `U+010A`, etc.).
#[must_use]
pub fn build_gpt2_byte_unicode_maps() -> ([char; 256], HashMap<char, u8>) {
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

fn is_angle_pipe_special_token(tok: &str) -> bool {
    tok.len() >= 5 && tok.starts_with("<|") && tok.ends_with("|>")
}

fn is_gemma4_or_spm_model(model: Option<&str>) -> bool {
    matches!(
        model,
        Some("gemma4" | "llama" | "gemma" | "gemma2" | "gemma3")
    )
}

fn is_gemma4_special_tag(tok: &str) -> bool {
    matches!(
        tok,
        "<|turn>"
            | "<turn|>"
            | "<|think|>"
            | "<|channel>"
            | "<channel|>"
            | "<|tool>"
            | "<tool|>"
            | "<|tool_call>"
            | "<tool_call|>"
            | "<|tool_response>"
            | "<tool_response|>"
            | "<|\"|>"
    )
}

fn is_preserved_structural_tag(tok: &str) -> bool {
    matches!(
        tok,
        "<tool_call>"
            | "</tool_call>"
            | "<tool_response>"
            | "</tool_response>"
            | "<think>"
            | "</think>"
            | "<|channel>"
            | "<channel|>"
            | "<|tool_call>"
            | "<tool_call|>"
            | "<|tool_response>"
            | "<tool_response|>"
            | "<|\"|>"
    )
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_hex_byte_token(tok: &str) -> Option<u8> {
    let b = tok.as_bytes();
    if b.len() == 6 && b[0] == b'<' && b[1] == b'0' && b[2] == b'x' && b[5] == b'>' {
        let hi = hex_nibble(b[3])?;
        let lo = hex_nibble(b[4])?;
        Some((hi << 4) | lo)
    } else {
        None
    }
}

fn gguf_value_as_i32(val: &GgufValue) -> Option<i32> {
    match val {
        GgufValue::U8(x) => Some(i32::from(*x)),
        GgufValue::I8(x) => Some(i32::from(*x)),
        GgufValue::U16(x) => Some(i32::from(*x)),
        GgufValue::I16(x) => Some(i32::from(*x)),
        GgufValue::U32(x) => i32::try_from(*x).ok(),
        GgufValue::I32(x) => Some(*x),
        GgufValue::U64(x) => i32::try_from(*x).ok(),
        GgufValue::I64(x) => i32::try_from(*x).ok(),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreTokenizerKind {
    Qwen2,
    Inkling2,
}

#[inline]
fn is_qwen_punct(ch: char) -> bool {
    !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric()
}

/// Scans a single pre-token chunk starting at UTF-8 byte offset `start` for the
/// `inkling2` ByteLevel BPE pre-tokenizer (`tokenizer.ggml.pre == "inkling2"`):
/// ` ?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn next_inkling2_pretoken_end(text: &str, start: usize) -> usize {
    if start >= text.len() {
        return text.len();
    }
    let rest = &text[start..];
    let mut chars = rest.char_indices();
    let Some((_, first_ch)) = chars.next() else {
        return text.len();
    };

    // Branch 1: Optional single ASCII space + 1+ Unicode letters.
    if first_ch.is_alphabetic() {
        for (idx, ch) in chars {
            if !ch.is_alphabetic() {
                return start + idx;
            }
        }
        return text.len();
    }
    if first_ch == ' ' {
        let mut after_space = chars.clone();
        if let Some((_, next_ch)) = after_space.next() {
            if next_ch.is_alphabetic() {
                for (idx, ch) in after_space {
                    if !ch.is_alphabetic() {
                        return start + idx;
                    }
                }
                return text.len();
            }
        }
    }

    // Branch 2: 1 to 3 consecutive Unicode numeric digits (\p{N}{1,3}).
    if first_ch.is_numeric() {
        let mut end = first_ch.len_utf8();
        for (digits, (idx, ch)) in (1_usize..).zip(chars) {
            if digits >= 3 || !ch.is_numeric() {
                return start + idx;
            }
            end = idx + ch.len_utf8();
        }
        return start + end;
    }

    // Branch 3: Optional single ASCII space + 1+ punctuation chars + 0+ trailing CR/LF.
    let punct_tail_iter = if first_ch == ' ' {
        let mut after_space = chars.clone();
        match after_space.next() {
            Some((_, next_ch)) if is_qwen_punct(next_ch) => Some(after_space),
            _ => None,
        }
    } else if is_qwen_punct(first_ch) {
        Some(chars.clone())
    } else {
        None
    };
    if let Some(iter) = punct_tail_iter {
        let mut in_newlines = false;
        for (idx, ch) in iter {
            if !in_newlines {
                if is_qwen_punct(ch) {
                    continue;
                }
                if ch == '\r' || ch == '\n' {
                    in_newlines = true;
                    continue;
                }
                return start + idx;
            } else if ch != '\r' && ch != '\n' {
                return start + idx;
            }
        }
        return text.len();
    }

    // Branches 4, 5, 6: Whitespace runs.
    if first_ch.is_whitespace() {
        let mut ws_end = first_ch.len_utf8();
        let mut ws_count = 1_usize;
        let mut last_ws_start = 0_usize;
        let mut last_newline_end = if first_ch == '\r' || first_ch == '\n' {
            Some(first_ch.len_utf8())
        } else {
            None
        };

        for (idx, ch) in chars {
            if !ch.is_whitespace() {
                break;
            }
            let ch_end = idx + ch.len_utf8();
            ws_end = ch_end;
            ws_count += 1;
            last_ws_start = idx;
            if ch == '\r' || ch == '\n' {
                last_newline_end = Some(ch_end);
            }
        }

        if let Some(nl_end) = last_newline_end {
            return start + nl_end;
        }
        if ws_end == rest.len() {
            return text.len();
        }
        if ws_count >= 2 {
            return start + last_ws_start;
        }
        return start + ws_end;
    }

    start + first_ch.len_utf8()
}

/// Scans a single pre-token chunk starting at UTF-8 byte offset `start` according to the
/// official Qwen2 / Qwen3 / Qwen4 (`cl100k` / `qwen2`) ByteLevel BPE pre-tokenizer regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn next_qwen_pretoken_end(text: &str, start: usize) -> usize {
    if start >= text.len() {
        return text.len();
    }
    let rest = &text[start..];
    let bytes = rest.as_bytes();

    // Branch 1: Case-insensitive ASCII contractions ('s|'t|'re|'ve|'m|'ll|'d).
    if bytes[0] == b'\'' && bytes.len() >= 2 {
        let b1 = bytes[1].to_ascii_lowercase();
        if matches!(b1, b's' | b't' | b'm' | b'd') {
            return start + 2;
        }
        if bytes.len() >= 3 {
            let b2 = bytes[2].to_ascii_lowercase();
            if matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                return start + 3;
            }
        }
    }

    let mut chars = rest.char_indices();
    let Some((_, first_ch)) = chars.next() else {
        return text.len();
    };

    // Branch 2: Optional single non-CR/LF/letter/number prefix + 1+ Unicode letters.
    if first_ch.is_alphabetic() {
        for (idx, ch) in chars {
            if !ch.is_alphabetic() {
                return start + idx;
            }
        }
        return text.len();
    }
    if first_ch != '\r' && first_ch != '\n' && !first_ch.is_numeric() {
        let mut after_first = chars.clone();
        if let Some((_, next_ch)) = after_first.next() {
            if next_ch.is_alphabetic() {
                for (idx, ch) in after_first {
                    if !ch.is_alphabetic() {
                        return start + idx;
                    }
                }
                return text.len();
            }
        }
    }

    // Branch 3: Single Unicode numeric digit.
    if first_ch.is_numeric() {
        return start + first_ch.len_utf8();
    }

    // Branch 4: Optional single ASCII space + 1+ punctuation chars + 0+ trailing CR/LF.
    let punct_tail_iter = if first_ch == ' ' {
        let mut after_space = chars.clone();
        match after_space.next() {
            Some((_, next_ch)) if is_qwen_punct(next_ch) => Some(after_space),
            _ => None,
        }
    } else if is_qwen_punct(first_ch) {
        Some(chars.clone())
    } else {
        None
    };
    if let Some(iter) = punct_tail_iter {
        let mut in_newlines = false;
        for (idx, ch) in iter {
            if !in_newlines {
                if is_qwen_punct(ch) {
                    continue;
                }
                if ch == '\r' || ch == '\n' {
                    in_newlines = true;
                    continue;
                }
                return start + idx;
            } else if ch != '\r' && ch != '\n' {
                return start + idx;
            }
        }
        return text.len();
    }

    // Branches 5, 6, 7: Whitespace runs.
    if first_ch.is_whitespace() {
        let mut ws_end = first_ch.len_utf8();
        let mut ws_count = 1_usize;
        let mut last_ws_start = 0_usize;
        let mut last_newline_end = if first_ch == '\r' || first_ch == '\n' {
            Some(first_ch.len_utf8())
        } else {
            None
        };

        for (idx, ch) in chars {
            if !ch.is_whitespace() {
                break;
            }
            let ch_end = idx + ch.len_utf8();
            ws_end = ch_end;
            ws_count += 1;
            last_ws_start = idx;
            if ch == '\r' || ch == '\n' {
                last_newline_end = Some(ch_end);
            }
        }

        // Branch 5: \s*[\r\n]+ (consume through the last CR/LF in the contiguous whitespace run).
        if let Some(nl_end) = last_newline_end {
            return start + nl_end;
        }
        // Branch 6: \s+(?!\S) (entire run at EOF, or all but the final whitespace char before \S).
        if ws_end == rest.len() {
            return text.len();
        }
        if ws_count >= 2 {
            return start + last_ws_start;
        }
        // Branch 7: Single remaining whitespace (\s+).
        return start + ws_end;
    }

    start + first_ch.len_utf8()
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Native ByteLevel BPE tokenizer constructed directly from embedded GGUF metadata arrays.
#[derive(Clone, Debug)]
pub struct GgufEmbeddedTokenizer {
    id_to_bytes: Vec<Vec<u8>>,
    is_special: Vec<bool>,
    preserve_in_decode: Vec<bool>,
    vocab_str_to_id: HashMap<String, TokenId>,
    special_patterns: Vec<(String, TokenId)>,
    special_first_bytes: [bool; 256],
    bpe_ranks: HashMap<String, usize>,
    byte_to_unicode: [char; 256],
    pre_tokenizer: PreTokenizerKind,
    pre_tokenizer_name: Option<String>,
    is_spm_bpe: bool,
    add_bos_token: bool,
    add_space_prefix: bool,
    unk_id: Option<TokenId>,
    bos_id: Option<TokenId>,
    eos_id: TokenId,
    digest_64: u64,
}

impl GgufEmbeddedTokenizer {
    /// Extracts and validates an embedded ByteLevel BPE tokenizer from GGUF header metadata.
    pub fn from_gguf_metadata(metadata: &BTreeMap<String, GgufValue>) -> CoreResult<Self> {
        let raw_tokens = match metadata.get("tokenizer.ggml.tokens") {
            Some(GgufValue::Array(arr)) if !arr.is_empty() => arr,
            Some(GgufValue::Array(_)) => {
                return Err(CoreError::Config(
                    "tokenizer.ggml.tokens array is empty in GGUF metadata",
                ));
            }
            Some(_) => {
                return Err(CoreError::ArtifactCorrupted(
                    "tokenizer.ggml.tokens must be a string array",
                ));
            }
            None => {
                return Err(CoreError::Config(
                    "missing tokenizer.ggml.tokens in GGUF metadata",
                ));
            }
        };

        let vocab_len = raw_tokens.len();
        if vocab_len > MAX_GGUF_TOKENIZER_ARRAY_LEN {
            return Err(CoreError::ArtifactCorrupted(
                "tokenizer.ggml.tokens exceeds MAX_GGUF_TOKENIZER_ARRAY_LEN",
            ));
        }

        let raw_token_types = match metadata.get("tokenizer.ggml.token_type") {
            Some(GgufValue::Array(arr)) => {
                if arr.len() != vocab_len {
                    return Err(CoreError::ArtifactCorrupted(
                        "tokenizer.ggml.token_type length mismatch with tokenizer.ggml.tokens",
                    ));
                }
                Some(arr)
            }
            Some(_) => {
                return Err(CoreError::ArtifactCorrupted(
                    "tokenizer.ggml.token_type must be an integer array",
                ));
            }
            None => None,
        };

        let raw_merges = match metadata.get("tokenizer.ggml.merges") {
            Some(GgufValue::Array(arr)) => {
                if arr.len() > MAX_GGUF_TOKENIZER_ARRAY_LEN {
                    return Err(CoreError::ArtifactCorrupted(
                        "tokenizer.ggml.merges exceeds MAX_GGUF_TOKENIZER_ARRAY_LEN",
                    ));
                }
                Some(arr)
            }
            Some(_) => {
                return Err(CoreError::ArtifactCorrupted(
                    "tokenizer.ggml.merges must be a string array",
                ));
            }
            None => None,
        };

        let tokenizer_model = match metadata.get("tokenizer.ggml.model") {
            Some(GgufValue::Str(s)) => Some(s.as_str()),
            _ => None,
        };
        let is_spm_bpe = is_gemma4_or_spm_model(tokenizer_model);
        let add_bos_token = matches!(
            metadata.get("tokenizer.ggml.add_bos_token"),
            Some(GgufValue::Bool(true))
        );
        let add_space_prefix = matches!(
            metadata.get("tokenizer.ggml.add_space_prefix"),
            Some(GgufValue::Bool(true))
        );

        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_unicode_maps();

        let mut id_to_bytes = Vec::with_capacity(vocab_len);
        let mut is_special = vec![false; vocab_len];
        let mut preserve_in_decode = vec![false; vocab_len];
        let mut vocab_str_to_id = HashMap::with_capacity(vocab_len);
        let mut special_patterns: Vec<(String, TokenId)> = Vec::new();
        let mut special_first_bytes = [false; 256];

        let mut hash = 0xCBF2_9CE4_8422_2325_u64;
        hash = fnv1a_update(hash, b"tensvode-gguf-bpe-v1");
        hash = fnv1a_update(hash, &(vocab_len as u64).to_le_bytes());

        for (idx, item) in raw_tokens.iter().enumerate() {
            let GgufValue::Str(tok_str) = item else {
                return Err(CoreError::ArtifactCorrupted(
                    "tokenizer.ggml.tokens contains non-string entry",
                ));
            };
            let tid_u32 = u32::try_from(idx)
                .map_err(|_| CoreError::ArtifactCorrupted("tokenizer vocab ID exceeds u32"))?;
            let tid = TokenId(tid_u32);

            let (is_ctrl_type, is_user_defined_type) = match raw_token_types {
                Some(types) => {
                    let t = gguf_value_as_i32(&types[idx]).ok_or(CoreError::ArtifactCorrupted(
                        "tokenizer.ggml.token_type contains non-integer entry",
                    ))?;
                    (
                        t == GGML_TOKEN_TYPE_CONTROL,
                        t == GGML_TOKEN_TYPE_USER_DEFINED,
                    )
                }
                None => (false, false),
            };
            let special = if is_spm_bpe {
                is_ctrl_type
                    || is_user_defined_type
                    || is_angle_pipe_special_token(tok_str)
                    || is_gemma4_special_tag(tok_str)
            } else {
                is_ctrl_type || is_angle_pipe_special_token(tok_str)
            };
            is_special[idx] = special;
            preserve_in_decode[idx] = is_preserved_structural_tag(tok_str);

            let raw_bytes = if special {
                if !tok_str.is_empty() {
                    special_first_bytes[tok_str.as_bytes()[0] as usize] = true;
                    special_patterns.push((tok_str.clone(), tid));
                }
                tok_str.as_bytes().to_vec()
            } else if is_spm_bpe {
                if let Some(byte) = parse_hex_byte_token(tok_str) {
                    vec![byte]
                } else {
                    tok_str.replace('\u{2581}', " ").into_bytes()
                }
            } else {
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
            };

            hash = fnv1a_update(hash, &(tok_str.len() as u64).to_le_bytes());
            hash = fnv1a_update(hash, tok_str.as_bytes());
            hash = fnv1a_update(hash, &[u8::from(special)]);

            id_to_bytes.push(raw_bytes);
            vocab_str_to_id.entry(tok_str.clone()).or_insert(tid);
        }

        // Longest special token first so `<|endoftext|>` / `<|im_start|>` match completely.
        special_patterns.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let mut bpe_ranks = HashMap::with_capacity(raw_merges.map_or(0, Vec::len));
        if let Some(merges) = raw_merges {
            hash = fnv1a_update(hash, &(merges.len() as u64).to_le_bytes());
            for (rank, entry) in merges.iter().enumerate() {
                let GgufValue::Str(merge_str) = entry else {
                    return Err(CoreError::ArtifactCorrupted(
                        "tokenizer.ggml.merges contains non-string entry",
                    ));
                };
                let Some((l, r)) = merge_str.split_once(' ') else {
                    return Err(CoreError::ArtifactCorrupted(
                        "malformed BPE merge pair in tokenizer.ggml.merges",
                    ));
                };
                if l.is_empty() || r.is_empty() {
                    return Err(CoreError::ArtifactCorrupted(
                        "empty side in BPE merge pair in tokenizer.ggml.merges",
                    ));
                }
                hash = fnv1a_update(hash, &(merge_str.len() as u64).to_le_bytes());
                hash = fnv1a_update(hash, merge_str.as_bytes());
                bpe_ranks.entry(merge_str.clone()).or_insert(rank);
            }
        }

        let valid_tid = |raw_id: u32| -> Option<TokenId> {
            if (raw_id as usize) < vocab_len {
                Some(TokenId(raw_id))
            } else {
                None
            }
        };

        let bos_id = metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(gguf_value_as_u32)
            .and_then(valid_tid);

        let unk_id = metadata
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(gguf_value_as_u32)
            .and_then(valid_tid);

        let eos_id = metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(gguf_value_as_u32)
            .and_then(valid_tid)
            .or_else(|| vocab_str_to_id.get("<|im_end|>").copied())
            .or_else(|| vocab_str_to_id.get("<|endoftext|>").copied())
            .or_else(|| vocab_str_to_id.get("</s>").copied())
            .or_else(|| vocab_str_to_id.get("<eos>").copied())
            .unwrap_or(TokenId((vocab_len - 1) as u32));

        let pre_tokenizer_name = match metadata.get("tokenizer.ggml.pre") {
            Some(GgufValue::Str(s)) if !s.is_empty() => Some(s.clone()),
            _ => None,
        };
        let pre_tokenizer = match pre_tokenizer_name.as_deref() {
            Some("inkling2") => PreTokenizerKind::Inkling2,
            _ => PreTokenizerKind::Qwen2,
        };
        if pre_tokenizer == PreTokenizerKind::Inkling2 {
            hash = fnv1a_update(hash, b"pre:inkling2");
        }
        if is_spm_bpe {
            hash = fnv1a_update(hash, b"mode:spm_bpe");
            hash = fnv1a_update(hash, &[u8::from(add_bos_token), u8::from(add_space_prefix)]);
        }

        hash = fnv1a_update(hash, &eos_id.0.to_le_bytes());
        if let Some(bos) = bos_id {
            hash = fnv1a_update(hash, &bos.0.to_le_bytes());
        }

        Ok(Self {
            id_to_bytes,
            is_special,
            preserve_in_decode,
            vocab_str_to_id,
            special_patterns,
            special_first_bytes,
            bpe_ranks,
            byte_to_unicode,
            pre_tokenizer,
            pre_tokenizer_name,
            is_spm_bpe,
            add_bos_token,
            add_space_prefix,
            unk_id,
            bos_id,
            eos_id,
            digest_64: hash,
        })
    }

    /// Returns the `tokenizer.ggml.pre` metadata identifier when present.
    #[must_use]
    pub fn pre_tokenizer_name(&self) -> Option<&str> {
        self.pre_tokenizer_name.as_deref()
    }

    /// Returns `true` if GGUF metadata requests prepending BOS (`tokenizer.ggml.add_bos_token`).
    #[must_use]
    pub fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    /// Returns `true` if this tokenizer uses SentencePiece-style BPE (`gemma4` / `llama`).
    #[must_use]
    pub fn is_spm_bpe(&self) -> bool {
        self.is_spm_bpe
    }

    /// Looks up a token ID by its exact vocabulary string (e.g. `"<turn|>"`, `"<|channel>"`).
    #[must_use]
    pub fn token_id_by_str(&self, s: &str) -> Option<TokenId> {
        self.vocab_str_to_id.get(s).copied()
    }

    /// Returns `true` if `token` is a control / special token.
    #[must_use]
    pub fn is_special_token(&self, token: TokenId) -> bool {
        self.is_special
            .get(token.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    /// Returns the number of loaded BPE merge rules.
    #[must_use]
    pub fn merge_count(&self) -> usize {
        self.bpe_ranks.len()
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
        if self.is_spm_bpe {
            return self.encode_spm_bpe_segment(
                raw_full,
                seg_start,
                seg_end,
                as_utf8_text,
                tokens,
                spans,
            );
        }
        let seg_str = as_utf8_text
            .and_then(|s| s.get(seg_start..seg_end))
            .or_else(|| std::str::from_utf8(&raw_full[seg_start..seg_end]).ok());

        if let Some(text) = seg_str {
            let mut rel = 0_usize;
            while rel < text.len() {
                let next_rel = match self.pre_tokenizer {
                    PreTokenizerKind::Qwen2 => next_qwen_pretoken_end(text, rel),
                    PreTokenizerKind::Inkling2 => next_inkling2_pretoken_end(text, rel),
                };
                self.apply_bpe_merges_with_spans(
                    raw_full,
                    seg_start + rel,
                    seg_start + next_rel,
                    as_utf8_text,
                    tokens,
                    spans,
                )?;
                rel = next_rel;
            }
            return Ok(());
        }

        // Raw byte fallback for non-UTF-8 binary segments.
        let mut cursor = seg_start;
        while cursor < seg_end {
            let chunk_start = cursor;
            if raw_full[cursor] == b' '
                && cursor + 1 < seg_end
                && raw_full[cursor + 1].is_ascii_alphanumeric()
            {
                cursor += 1;
                while cursor < seg_end && raw_full[cursor].is_ascii_alphanumeric() {
                    cursor += 1;
                }
            } else if raw_full[cursor].is_ascii_alphanumeric() {
                while cursor < seg_end && raw_full[cursor].is_ascii_alphanumeric() {
                    cursor += 1;
                }
            } else if raw_full[cursor] >= 0x80 {
                while cursor < seg_end && raw_full[cursor] >= 0x80 {
                    cursor += 1;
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

    fn encode_spm_bpe_segment(
        &self,
        raw_full: &[u8],
        seg_start: usize,
        seg_end: usize,
        as_utf8_text: Option<&str>,
        tokens: &mut Vec<TokenId>,
        spans: &mut Vec<ByteSpan>,
    ) -> CoreResult<()> {
        let seg_str = as_utf8_text
            .and_then(|s| s.get(seg_start..seg_end))
            .or_else(|| std::str::from_utf8(&raw_full[seg_start..seg_end]).ok());

        let mut syms: Vec<String> = Vec::with_capacity(seg_end - seg_start);
        let mut b_lo: Vec<usize> = Vec::with_capacity(seg_end - seg_start);
        let mut b_hi: Vec<usize> = Vec::with_capacity(seg_end - seg_start);
        let has_spm_space = self.vocab_str_to_id.contains_key("\u{2581}");

        if let Some(text) = seg_str {
            if self.add_space_prefix
                && seg_start == 0
                && !text.starts_with(' ')
                && !text.is_empty()
                && has_spm_space
            {
                syms.push("\u{2581}".to_string());
                b_lo.push(0);
                b_hi.push(0);
            }
            let mut ch_buf = [0_u8; 4];
            for (rel_idx, ch) in text.char_indices() {
                let abs_lo = seg_start + rel_idx;
                let abs_hi = abs_lo + ch.len_utf8();
                if ch == ' ' && has_spm_space {
                    syms.push("\u{2581}".to_string());
                    b_lo.push(abs_lo);
                    b_hi.push(abs_hi);
                } else {
                    let ch_s = ch.encode_utf8(&mut ch_buf);
                    if self.vocab_str_to_id.contains_key(ch_s) {
                        syms.push(ch_s.to_string());
                        b_lo.push(abs_lo);
                        b_hi.push(abs_hi);
                    } else {
                        for (j, &byte) in ch_s.as_bytes().iter().enumerate() {
                            syms.push(format!("<0x{byte:02X}>"));
                            b_lo.push(abs_lo + j);
                            b_hi.push(abs_lo + j + 1);
                        }
                    }
                }
            }
        } else {
            for (off, &byte) in raw_full[seg_start..seg_end].iter().enumerate() {
                let idx = seg_start + off;
                syms.push(format!("<0x{byte:02X}>"));
                b_lo.push(idx);
                b_hi.push(idx + 1);
            }
        }

        let n = syms.len();
        if n == 0 {
            return Ok(());
        }

        const NONE: usize = usize::MAX;
        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
        let mut next: Vec<usize> = (0..n)
            .map(|i| if i + 1 < n { i + 1 } else { NONE })
            .collect();
        let mut alive = vec![true; n];

        if n >= 2 && !self.bpe_ranks.is_empty() {
            let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::with_capacity(n);
            let mut pair_buf = String::with_capacity(64);
            for i in 0..(n - 1) {
                pair_buf.clear();
                pair_buf.push_str(&syms[i]);
                pair_buf.push(' ');
                pair_buf.push_str(&syms[i + 1]);
                if let Some(&rank) = self.bpe_ranks.get(pair_buf.as_str()) {
                    heap.push(Reverse((rank, i)));
                }
            }
            while let Some(Reverse((rank, left))) = heap.pop() {
                if !alive[left] {
                    continue;
                }
                let right = next[left];
                if right == NONE || !alive[right] {
                    continue;
                }
                pair_buf.clear();
                pair_buf.push_str(&syms[left]);
                pair_buf.push(' ');
                pair_buf.push_str(&syms[right]);
                if self.bpe_ranks.get(pair_buf.as_str()).copied() != Some(rank) {
                    continue;
                }
                let right_sym = std::mem::take(&mut syms[right]);
                syms[left].push_str(&right_sym);
                b_hi[left] = b_hi[right];
                alive[right] = false;
                let after_right = next[right];
                next[left] = after_right;
                if after_right != NONE {
                    prev[after_right] = left;
                }
                let before_left = prev[left];
                if before_left != NONE && alive[before_left] {
                    pair_buf.clear();
                    pair_buf.push_str(&syms[before_left]);
                    pair_buf.push(' ');
                    pair_buf.push_str(&syms[left]);
                    if let Some(&r) = self.bpe_ranks.get(pair_buf.as_str()) {
                        heap.push(Reverse((r, before_left)));
                    }
                }
                if after_right != NONE && alive[after_right] {
                    pair_buf.clear();
                    pair_buf.push_str(&syms[left]);
                    pair_buf.push(' ');
                    pair_buf.push_str(&syms[after_right]);
                    if let Some(&r) = self.bpe_ranks.get(pair_buf.as_str()) {
                        heap.push(Reverse((r, left)));
                    }
                }
            }
        }

        let mut cur = 0_usize;
        while cur != NONE {
            if alive[cur] {
                let sym = &syms[cur];
                let tid = if let Some(&t) = self.vocab_str_to_id.get(sym) {
                    t
                } else if let Some(unk) = self.unk_id {
                    unk
                } else {
                    return Err(CoreError::ArtifactCorrupted(
                        "GGUF SPM BPE symbol missing from vocabulary without unknown_token_id",
                    ));
                };
                let span =
                    ByteSpan::checked_for_bytes(b_lo[cur], b_hi[cur], raw_full, as_utf8_text)
                        .ok_or(CoreError::InvalidLayout(
                            "GGUF SPM BPE produced out-of-bounds byte span",
                        ))?;
                tokens.push(tid);
                spans.push(span);
            }
            cur = next[cur];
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
        let mut symbols: Vec<(String, usize, usize)> = (start..end)
            .map(|idx| {
                let mut s = String::with_capacity(4);
                s.push(self.byte_to_unicode[raw_full[idx] as usize]);
                (s, idx, idx + 1)
            })
            .collect();

        let mut pair_buf = String::with_capacity(64);
        while symbols.len() >= 2 {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..symbols.len() - 1 {
                pair_buf.clear();
                pair_buf.push_str(&symbols[i].0);
                pair_buf.push(' ');
                pair_buf.push_str(&symbols[i + 1].0);
                if let Some(&rank) = self.bpe_ranks.get(pair_buf.as_str()) {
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
                    CoreError::InvalidLayout("GGUF BPE produced out-of-bounds byte span"),
                )?;
                tokens.push(tid);
                spans.push(span);
            } else if let Some(unk) = self.unk_id {
                let span = ByteSpan::checked_for_bytes(b_lo, b_hi, raw_full, as_utf8_text).ok_or(
                    CoreError::InvalidLayout("GGUF BPE UNK produced out-of-bounds byte span"),
                )?;
                tokens.push(unk);
                spans.push(span);
            } else {
                return Err(CoreError::ArtifactCorrupted(
                    "GGUF ByteLevel BPE symbol missing from vocabulary without unknown_token_id",
                ));
            }
        }
        Ok(())
    }
}

impl Tokenizer for GgufEmbeddedTokenizer {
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
            if self.special_first_bytes[raw[pos] as usize] {
                for (pat, tid) in &self.special_patterns {
                    if raw[pos..].starts_with(pat.as_bytes()) {
                        matched_special = Some((pat.len(), *tid));
                        break;
                    }
                }
            }
            if let Some((slen, stid)) = matched_special {
                if seg_start < pos {
                    self.encode_bpe_segment(
                        raw,
                        seg_start,
                        pos,
                        as_utf8_text,
                        &mut tokens,
                        &mut spans,
                    )?;
                }
                let sp = ByteSpan::checked_for_bytes(pos, pos + slen, raw, as_utf8_text).ok_or(
                    CoreError::InvalidLayout("GGUF special token byte span invalid"),
                )?;
                tokens.push(stid);
                spans.push(sp);
                pos += slen;
                seg_start = pos;
            } else {
                pos += 1;
            }
        }
        if seg_start < raw.len() {
            self.encode_bpe_segment(
                raw,
                seg_start,
                raw.len(),
                as_utf8_text,
                &mut tokens,
                &mut spans,
            )?;
        }
        if self.add_bos_token {
            if let Some(bos) = self.bos_id {
                if tokens.first().copied() != Some(bos) {
                    let bos_span = ByteSpan::checked_for_bytes(0, 0, raw, as_utf8_text)
                        .ok_or(CoreError::InvalidLayout("GGUF BOS byte span invalid"))?;
                    tokens.insert(0, bos);
                    spans.insert(0, bos_span);
                }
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
                "TokenId exceeds GGUF embedded vocabulary size",
            ));
        }
        if self.is_special[idx] && !self.preserve_in_decode[idx] {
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

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::{GgufV3Writer, ParsedGgufFile, ShardedGgufReader};
    use std::path::Path;

    fn build_synthetic_chat_gguf() -> Vec<u8> {
        let (b2u, _) = build_gpt2_byte_unicode_maps();
        let mut tokens: Vec<String> = (0..=255_u8).map(|b| b2u[b as usize].to_string()).collect();
        let mut token_types: Vec<i32> = vec![1; 256];

        // Add merged BPE tokens.
        let merged_tokens = [
            "us",
            "er",
            "user",
            "He",
            "ll",
            "llo",
            "Hello",
            "\u{0120}w",
            "\u{0120}wo",
            "\u{0120}wor",
            "\u{0120}worl",
            "\u{0120}world",
        ];
        for tok in merged_tokens {
            tokens.push(tok.to_string());
            token_types.push(1);
        }

        // Add special control tokens (token_type == 3).
        let im_start_id = tokens.len() as u32;
        tokens.push("<|im_start|>".to_string());
        token_types.push(GGML_TOKEN_TYPE_CONTROL);

        let im_end_id = tokens.len() as u32;
        tokens.push("<|im_end|>".to_string());
        token_types.push(GGML_TOKEN_TYPE_CONTROL);

        let eot_id = tokens.len() as u32;
        tokens.push("<|endoftext|>".to_string());
        token_types.push(GGML_TOKEN_TYPE_CONTROL);

        let merges = [
            "u s",
            "e r",
            "us er",
            "H e",
            "l l",
            "ll o",
            "He llo",
            "\u{0120} w",
            "\u{0120}w o",
            "\u{0120}wo r",
            "\u{0120}wor l",
            "\u{0120}worl d",
        ];

        let mut writer = GgufV3Writer::new();
        writer.add_metadata(
            "general.architecture",
            GgufValue::Str("qwen4exp".to_string()),
        );
        writer.add_metadata("tokenizer.ggml.model", GgufValue::Str("gpt2".to_string()));
        writer.add_metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(tokens.into_iter().map(GgufValue::Str).collect()),
        );
        writer.add_metadata(
            "tokenizer.ggml.token_type",
            GgufValue::Array(token_types.into_iter().map(GgufValue::I32).collect()),
        );
        writer.add_metadata(
            "tokenizer.ggml.merges",
            GgufValue::Array(
                merges
                    .into_iter()
                    .map(|m| GgufValue::Str(m.to_string()))
                    .collect(),
            ),
        );
        writer.add_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(im_start_id));
        writer.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(im_end_id));
        let _ = eot_id;

        writer.serialize().unwrap()
    }

    #[test]
    fn synthetic_gguf_embedded_tokenizer_encodes_with_exact_spans_and_roundtrips() {
        let bytes = build_synthetic_chat_gguf();
        let parsed = ParsedGgufFile::parse_and_validate(&bytes).unwrap();
        let tok = parsed.extract_embedded_tokenizer().unwrap();

        assert_eq!(tok.vocab_size(), 256 + 12 + 3);
        assert_eq!(tok.merge_count(), 12);
        assert_eq!(tok.bos_token(), Some(TokenId(268)));
        assert_eq!(tok.eos_token(), TokenId(269));
        assert!(tok.is_special_token(TokenId(268)));
        assert!(tok.is_special_token(TokenId(269)));
        assert!(tok.is_special_token(TokenId(270)));
        assert_ne!(tok.semantic_digest_64(), 0);

        let prompt = "<|im_start|>user\nHello world<|im_end|>";
        let encoded = tok.encode_bytes(prompt.as_bytes(), Some(prompt)).unwrap();

        // Expected tokens: [<|im_start|>, "user", "\n", "Hello", " world", <|im_end|>]
        assert_eq!(encoded.tokens.len(), 6);
        assert_eq!(encoded.tokens[0], TokenId(268));
        assert_eq!(encoded.tokens[5], TokenId(269));
        assert_eq!(encoded.byte_spans.len(), encoded.tokens.len());

        // Verify contiguous, exact UTF-8-aligned ByteSpans covering the entire prompt.
        let mut expected_start = 0_usize;
        let expected_slices = [
            "<|im_start|>",
            "user",
            "\n",
            "Hello",
            " world",
            "<|im_end|>",
        ];
        for (span, expected_slice) in encoded.byte_spans.iter().zip(expected_slices.iter()) {
            assert!(span.utf8_boundary_aligned);
            assert_eq!(span.start, expected_start);
            assert_eq!(&prompt[span.start..span.end], *expected_slice);
            expected_start = span.end;
        }
        assert_eq!(expected_start, prompt.len());

        // Special tokens decode to empty bytes; content tokens roundtrip identically.
        assert_eq!(tok.token_bytes(TokenId(268)).unwrap(), b"");
        assert_eq!(tok.token_bytes(TokenId(269)).unwrap(), b"");
        assert_eq!(
            tok.decode_batch_lossy(&encoded.tokens).unwrap(),
            "user\nHello world"
        );
    }

    #[test]
    fn sharded_reader_extracts_embedded_tokenizer_from_file() {
        let dir =
            std::env::temp_dir().join(format!("tensvode_gguf_tok_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("chat.gguf");
        std::fs::write(&path, build_synthetic_chat_gguf()).unwrap();

        let reader = ShardedGgufReader::open(&path).unwrap();
        let tok = reader.extract_embedded_tokenizer().unwrap();
        let prompt = "<|im_start|>user\nHello world<|im_end|>";
        let encoded = tok.encode_bytes(prompt.as_bytes(), Some(prompt)).unwrap();
        assert_eq!(encoded.tokens.len(), 6);
        assert_eq!(
            tok.decode_batch_lossy(&encoded.tokens).unwrap(),
            "user\nHello world"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn optional_real_qwen4_header_extracts_248320_token_bpe_tokenizer() {
        let hdr_path = Path::new("/tmp/qwen4_hdr/shard1.hdr");
        if !hdr_path.is_file() {
            return;
        }

        let reader = ShardedGgufReader::open_header_only(hdr_path).unwrap();
        let tok = reader.extract_embedded_tokenizer().unwrap();

        assert_eq!(tok.vocab_size(), 248_320);
        assert_eq!(tok.eos_token(), TokenId(248_046));
        assert!(tok.merge_count() > 240_000);
        assert!(tok.is_special_token(TokenId(248_044))); // <|endoftext|>
        assert!(tok.is_special_token(TokenId(248_045))); // <|im_start|>
        assert!(tok.is_special_token(TokenId(248_046))); // <|im_end|>

        let prompt = "<|im_start|>user\nHello world<|im_end|>";
        let encoded = tok.encode_bytes(prompt.as_bytes(), Some(prompt)).unwrap();
        assert_eq!(encoded.tokens.first().copied(), Some(TokenId(248_045)));
        assert_eq!(encoded.tokens.last().copied(), Some(TokenId(248_046)));
        assert_eq!(encoded.tokens.len(), encoded.byte_spans.len());

        let mut pos = 0_usize;
        for span in &encoded.byte_spans {
            assert_eq!(span.start, pos);
            assert!(span.utf8_boundary_aligned);
            pos = span.end;
        }
        assert_eq!(pos, prompt.len());
        assert_eq!(
            tok.decode_batch_lossy(&encoded.tokens).unwrap(),
            "user\nHello world"
        );
    }

    fn collect_qwen_pretokens(text: &str) -> Vec<&str> {
        let mut chunks = Vec::new();
        let mut pos = 0_usize;
        while pos < text.len() {
            let end = next_qwen_pretoken_end(text, pos);
            assert!(end > pos, "pre-tokenizer must strictly advance");
            chunks.push(&text[pos..end]);
            pos = end;
        }
        chunks
    }

    fn build_coding_and_tool_gguf() -> (GgufEmbeddedTokenizer, HashMap<String, TokenId>) {
        let (b2u, _) = build_gpt2_byte_unicode_maps();
        let mut tokens: Vec<String> = (0..=255_u8).map(|b| b2u[b as usize].to_string()).collect();
        let mut token_types: Vec<i32> = vec![1; 256];
        let mut merges: Vec<String> = Vec::new();

        let encode_b2u =
            |s: &str| -> String { s.as_bytes().iter().map(|&b| b2u[b as usize]).collect() };

        let mut add_chain_merges = |raw_piece: &str| {
            let chars: Vec<char> = encode_b2u(raw_piece).chars().collect();
            if chars.len() < 2 {
                return;
            }
            let mut acc = chars[0].to_string();
            for &ch in &chars[1..] {
                let right = ch.to_string();
                let merge_rule = format!("{acc} {right}");
                let merged = format!("{acc}{right}");
                if !merges.contains(&merge_rule) {
                    merges.push(merge_rule);
                }
                if !tokens.contains(&merged) {
                    tokens.push(merged.clone());
                    token_types.push(1);
                }
                acc = merged;
            }
        };

        for piece in [
            "#[",
            "_code",
            "derive",
            "(Clone",
            " Debug",
            ")]",
            "   ",
            " pub",
            " fn",
            " main",
            "<()>",
            "()",
            " ->",
            " Result",
            " {\n",
            " {\"",
            "{\"",
            "name",
            "\":",
            " \"",
            "search",
            "\",",
            "arguments",
            "query",
            "foo",
            "\"}}",
        ] {
            add_chain_merges(piece);
        }

        let tool_call_open_id = tokens.len() as u32;
        tokens.push("<tool_call>".to_string());
        token_types.push(GGML_TOKEN_TYPE_CONTROL);

        let tool_call_close_id = tokens.len() as u32;
        tokens.push("</tool_call>".to_string());
        token_types.push(GGML_TOKEN_TYPE_CONTROL);

        let im_end_id = tokens.len() as u32;
        tokens.push("<|im_end|>".to_string());
        token_types.push(GGML_TOKEN_TYPE_CONTROL);

        let mut by_name = HashMap::new();
        for (idx, tok) in tokens.iter().enumerate() {
            by_name.insert(tok.clone(), TokenId(idx as u32));
        }
        let _ = (tool_call_open_id, tool_call_close_id);

        let mut writer = GgufV3Writer::new();
        writer.add_metadata(
            "general.architecture",
            GgufValue::Str("qwen4exp".to_string()),
        );
        writer.add_metadata("tokenizer.ggml.model", GgufValue::Str("gpt2".to_string()));
        writer.add_metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(tokens.into_iter().map(GgufValue::Str).collect()),
        );
        writer.add_metadata(
            "tokenizer.ggml.token_type",
            GgufValue::Array(token_types.into_iter().map(GgufValue::I32).collect()),
        );
        writer.add_metadata(
            "tokenizer.ggml.merges",
            GgufValue::Array(merges.into_iter().map(GgufValue::Str).collect()),
        );
        writer.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(im_end_id));

        let bytes = writer.serialize().unwrap();
        let parsed = ParsedGgufFile::parse_and_validate(&bytes).unwrap();
        let tok = parsed.extract_embedded_tokenizer().unwrap();
        (tok, by_name)
    }

    #[test]
    fn qwen_pretokenizer_splits_rust_attribute_and_merges_hash_bracket() {
        let src = "#[derive(Clone, Debug)]";
        assert_eq!(
            collect_qwen_pretokens(src),
            vec!["#[", "derive", "(Clone", ",", " Debug", ")]"]
        );

        let (tok, by_name) = build_coding_and_tool_gguf();
        let encoded = tok.encode_bytes(src.as_bytes(), Some(src)).unwrap();
        assert_eq!(encoded.tokens.len(), 6);
        assert_eq!(encoded.tokens[0], by_name["#["]);
        assert_eq!(encoded.tokens[1], by_name["derive"]);
        assert_eq!(encoded.tokens[2], by_name["(Clone"]);
        assert_eq!(encoded.tokens[3], by_name[","]);
        assert_eq!(encoded.tokens[4], by_name["\u{0120}Debug"]);
        assert_eq!(encoded.tokens[5], by_name[")]"]);

        let mut pos = 0_usize;
        for span in &encoded.byte_spans {
            assert_eq!(span.start, pos);
            assert!(span.utf8_boundary_aligned);
            pos = span.end;
        }
        assert_eq!(pos, src.len());
        assert_eq!(tok.decode_batch_lossy(&encoded.tokens).unwrap(), src);
    }

    #[test]
    fn qwen_pretokenizer_splits_indented_rust_fn_signature_and_numbers_and_contractions() {
        let src = "\n    pub fn main() -> Result<()> {\n";
        let expected_chunks = vec![
            "\n", "   ", " pub", " fn", " main", "()", " ->", " Result", "<()>", " {\n",
        ];
        assert_eq!(collect_qwen_pretokens(src), expected_chunks);

        // Verify individual-digit splitting and case-insensitive contractions.
        assert_eq!(
            collect_qwen_pretokens("I'm DON'T 2025"),
            vec!["I", "'m", " DON", "'T", " ", "2", "0", "2", "5"]
        );

        let (tok, _) = build_coding_and_tool_gguf();
        let encoded = tok.encode_bytes(src.as_bytes(), Some(src)).unwrap();
        assert_eq!(encoded.tokens.len(), expected_chunks.len());
        for (span, expected) in encoded.byte_spans.iter().zip(expected_chunks.iter()) {
            assert!(span.utf8_boundary_aligned);
            assert_eq!(&src[span.start..span.end], *expected);
        }
        assert_eq!(tok.decode_batch_lossy(&encoded.tokens).unwrap(), src);
    }

    #[test]
    fn qwen_pretokenizer_merges_json_tool_payload_and_roundtrips_byte_exact() {
        let json = r#"{"name": "search_code", "arguments": {"query": "foo"}}"#;
        let expected_chunks = vec![
            "{\"",
            "name",
            "\":",
            " \"",
            "search",
            "_code",
            "\",",
            " \"",
            "arguments",
            "\":",
            " {\"",
            "query",
            "\":",
            " \"",
            "foo",
            "\"}}",
        ];
        assert_eq!(collect_qwen_pretokens(json), expected_chunks);

        let (tok, _) = build_coding_and_tool_gguf();
        let encoded = tok.encode_bytes(json.as_bytes(), Some(json)).unwrap();
        assert_eq!(encoded.tokens.len(), expected_chunks.len());

        let mut pos = 0_usize;
        for (span, expected) in encoded.byte_spans.iter().zip(expected_chunks.iter()) {
            assert_eq!(span.start, pos);
            assert!(span.utf8_boundary_aligned);
            assert_eq!(&json[span.start..span.end], *expected);
            pos = span.end;
        }
        assert_eq!(pos, json.len());
        assert_eq!(tok.decode_batch_lossy(&encoded.tokens).unwrap(), json);
    }

    #[test]
    fn qwen_tool_call_control_tokens_match_directly_with_json_body() {
        let (tok, by_name) = build_coding_and_tool_gguf();
        let open_id = by_name["<tool_call>"];
        let close_id = by_name["</tool_call>"];
        assert!(tok.is_special_token(open_id));
        assert!(tok.is_special_token(close_id));

        let body = "{\"name\": \"search_code\", \"arguments\": {\"query\": \"foo\"}}";
        let prompt = format!("<tool_call>\n{body}\n</tool_call>");
        let encoded = tok.encode_bytes(prompt.as_bytes(), Some(&prompt)).unwrap();

        assert_eq!(encoded.tokens.first().copied(), Some(open_id));
        assert_eq!(encoded.tokens.last().copied(), Some(close_id));

        let mut pos = 0_usize;
        for span in &encoded.byte_spans {
            assert_eq!(span.start, pos);
            assert!(span.utf8_boundary_aligned);
            pos = span.end;
        }
        assert_eq!(pos, prompt.len());
        assert_eq!(tok.decode_batch_lossy(&encoded.tokens).unwrap(), prompt);
    }

    #[test]
    fn decode_preserves_structural_tags_and_strips_framing_control_tokens() {
        let (tok, by_name) = build_coding_and_tool_gguf();
        let open_id = by_name["<tool_call>"];
        let close_id = by_name["</tool_call>"];
        let im_end_id = by_name["<|im_end|>"];

        assert!(tok.is_special_token(open_id));
        assert!(tok.is_special_token(close_id));
        assert!(tok.is_special_token(im_end_id));

        let prompt = "<tool_call>\n{\"name\":\"read_file\"}\n</tool_call><|im_end|>";
        let encoded = tok.encode_bytes(prompt.as_bytes(), Some(prompt)).unwrap();

        assert_eq!(encoded.tokens.first().copied(), Some(open_id));
        assert!(encoded.tokens.len() >= 3);
        assert_eq!(encoded.tokens[encoded.tokens.len() - 2], close_id);
        assert_eq!(encoded.tokens.last().copied(), Some(im_end_id));

        assert_eq!(tok.token_bytes(open_id).unwrap(), b"<tool_call>");
        assert_eq!(tok.token_bytes(close_id).unwrap(), b"</tool_call>");
        assert_eq!(tok.token_bytes(im_end_id).unwrap(), b"");
        assert_eq!(
            tok.decode_batch_lossy(&encoded.tokens).unwrap(),
            "<tool_call>\n{\"name\":\"read_file\"}\n</tool_call>"
        );

        assert!(is_preserved_structural_tag("<tool_call>"));
        assert!(is_preserved_structural_tag("</tool_call>"));
        assert!(is_preserved_structural_tag("<tool_response>"));
        assert!(is_preserved_structural_tag("</tool_response>"));
        assert!(is_preserved_structural_tag("<think>"));
        assert!(is_preserved_structural_tag("</think>"));
        assert!(!is_preserved_structural_tag("<|im_start|>"));
        assert!(!is_preserved_structural_tag("<|im_end|>"));
        assert!(!is_preserved_structural_tag("<|endoftext|>"));
        assert!(!is_preserved_structural_tag("[PAD]"));
    }

    #[test]
    fn inkling2_pretokenizer_groups_digits_by_three_and_roundtrips() {
        let mut chunks = Vec::new();
        let text = "Hello, world! 2025 I'm 1234567";
        let mut pos = 0;
        while pos < text.len() {
            let end = next_inkling2_pretoken_end(text, pos);
            assert!(end > pos);
            chunks.push(&text[pos..end]);
            pos = end;
        }
        assert_eq!(
            chunks,
            vec![
                "Hello", ",", " world", "!", " ", "202", "5", " I", "'", "m", " ", "123", "456",
                "7",
            ]
        );

        // Verify metadata `tokenizer.ggml.pre == "inkling2"` selects Inkling2 pre-tokenizer.
        let (byte_to_unicode, _) = build_gpt2_byte_unicode_maps();
        let mut tokens: Vec<GgufValue> = (0..=255_u8)
            .map(|b| GgufValue::Str(byte_to_unicode[b as usize].to_string()))
            .collect();
        tokens.push(GgufValue::Str("202".to_string()));
        tokens.push(GgufValue::Str("<|content_model_end_sampling|>".to_string()));
        let merges = vec![
            GgufValue::Str("2 0".to_string()),
            GgufValue::Str("20 2".to_string()),
        ];
        tokens.insert(256, GgufValue::Str("20".to_string()));
        let mut meta = BTreeMap::new();
        meta.insert(
            "tokenizer.ggml.pre".to_string(),
            GgufValue::Str("inkling2".to_string()),
        );
        meta.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(tokens),
        );
        meta.insert(
            "tokenizer.ggml.merges".to_string(),
            GgufValue::Array(merges),
        );
        meta.insert(
            "tokenizer.ggml.eos_token_id".to_string(),
            GgufValue::U32(258),
        );

        let tok = GgufEmbeddedTokenizer::from_gguf_metadata(&meta).unwrap();
        assert_eq!(tok.pre_tokenizer_name(), Some("inkling2"));
        let enc = tok.encode_bytes(b"2025", Some("2025")).unwrap();
        assert_eq!(enc.tokens.len(), 2);
        assert_eq!(enc.tokens[0], TokenId(257)); // "202" merged
        assert_eq!(tok.decode_batch_lossy(&enc.tokens).unwrap(), "2025");
    }

    #[test]
    fn gemma4_spm_bpe_tokenizer_roundtrips_english_utf8_bytes_and_control_tags() {
        let mut tokens: Vec<String> = Vec::new();
        let mut token_types: Vec<i32> = Vec::new();
        let mut add = |s: &str, ty: i32| -> TokenId {
            let id = TokenId(tokens.len() as u32);
            tokens.push(s.to_string());
            token_types.push(ty);
            id
        };
        let _pad = add("<pad>", GGML_TOKEN_TYPE_CONTROL);
        let eos = add("<eos>", GGML_TOKEN_TYPE_CONTROL);
        let bos = add("<bos>", GGML_TOKEN_TYPE_CONTROL);
        let _unk = add("<unk>", GGML_TOKEN_TYPE_CONTROL);
        let think = add("<|think|>", GGML_TOKEN_TYPE_CONTROL);
        let ch_open = add("<|channel>", GGML_TOKEN_TYPE_USER_DEFINED);
        let ch_close = add("<channel|>", GGML_TOKEN_TYPE_USER_DEFINED);
        let turn_open = add("<|turn>", GGML_TOKEN_TYPE_CONTROL);
        let turn_close = add("<turn|>", GGML_TOKEN_TYPE_CONTROL);
        for b in 0..=255_u8 {
            add(&format!("<0x{b:02X}>"), 6);
        }
        let spm_space = add("\u{2581}", 1);
        for ch in [
            "H", "e", "l", "o", "w", "r", "d", "u", "s", "m", "t", "h", "g", "!", "\u{4F60}",
            "\u{597D}",
        ] {
            add(ch, 1);
        }
        let _he = add("He", 1);
        let _ll = add("ll", 1);
        let _llo = add("llo", 1);
        let hello = add("Hello", 1);
        let _sw = add("\u{2581}w", 1);
        let _swo = add("\u{2581}wo", 1);
        let _swor = add("\u{2581}wor", 1);
        let _sworl = add("\u{2581}worl", 1);
        let sworld = add("\u{2581}world", 1);
        let _us = add("us", 1);
        let _er = add("er", 1);
        let user = add("user", 1);
        let nihao = add("\u{4F60}\u{597D}", 1);

        let merges = [
            "H e",
            "l l",
            "ll o",
            "He llo",
            "\u{2581} w",
            "\u{2581}w o",
            "\u{2581}wo r",
            "\u{2581}wor l",
            "\u{2581}worl d",
            "u s",
            "e r",
            "us er",
            "\u{4F60} \u{597D}",
        ];
        let mut meta = BTreeMap::new();
        meta.insert(
            "tokenizer.ggml.model".to_string(),
            GgufValue::Str("gemma4".to_string()),
        );
        meta.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(tokens.into_iter().map(GgufValue::Str).collect()),
        );
        meta.insert(
            "tokenizer.ggml.token_type".to_string(),
            GgufValue::Array(token_types.into_iter().map(GgufValue::I32).collect()),
        );
        meta.insert(
            "tokenizer.ggml.merges".to_string(),
            GgufValue::Array(
                merges
                    .into_iter()
                    .map(|m| GgufValue::Str(m.to_string()))
                    .collect(),
            ),
        );
        meta.insert(
            "tokenizer.ggml.bos_token_id".to_string(),
            GgufValue::U32(bos.0),
        );
        meta.insert(
            "tokenizer.ggml.eos_token_id".to_string(),
            GgufValue::U32(eos.0),
        );
        meta.insert(
            "tokenizer.ggml.add_bos_token".to_string(),
            GgufValue::Bool(true),
        );
        meta.insert(
            "tokenizer.ggml.add_space_prefix".to_string(),
            GgufValue::Bool(false),
        );

        let tok = GgufEmbeddedTokenizer::from_gguf_metadata(&meta).unwrap();
        assert!(tok.is_spm_bpe());
        assert!(tok.add_bos_token());
        assert_eq!(tok.bos_token(), Some(bos));
        assert_eq!(tok.eos_token(), eos);
        assert_eq!(tok.token_id_by_str("<turn|>"), Some(turn_close));
        assert_eq!(tok.token_id_by_str("<|channel>"), Some(ch_open));
        assert!(tok.is_special_token(turn_open));
        assert!(tok.is_special_token(turn_close));
        assert!(tok.is_special_token(think));
        assert!(tok.is_special_token(ch_open));
        assert!(tok.is_special_token(ch_close));

        // 1) English + Chinese + newline (<0x0A> byte fallback) + turn/channel tags.
        let prompt =
            "<|turn>user\nHello world \u{4F60}\u{597D}!\u{4E16}<turn|><|channel><channel|>";
        let enc = tok.encode_bytes(prompt.as_bytes(), Some(prompt)).unwrap();
        assert_eq!(enc.tokens[0], bos);
        assert_eq!(enc.tokens[1], turn_open);
        assert_eq!(enc.tokens[2], user);
        assert_eq!(enc.tokens[3], tok.token_id_by_str("<0x0A>").unwrap());
        assert_eq!(enc.tokens[4], hello);
        assert_eq!(enc.tokens[5], sworld);
        assert_eq!(enc.tokens[6], spm_space);
        assert_eq!(enc.tokens[7], nihao);
        // Unseen Chinese char U+4E16 falls back to 3 UTF-8 hex byte tokens (<0xE4><0xB8><0x96>).
        assert_eq!(enc.tokens[enc.tokens.len() - 3], turn_close);
        assert_eq!(enc.tokens[enc.tokens.len() - 2], ch_open);
        assert_eq!(enc.tokens[enc.tokens.len() - 1], ch_close);
        assert_eq!(enc.tokens.len(), enc.byte_spans.len());

        // Framing tags (<bos>, <|turn>, <turn|>) strip on decode; channel tags & UTF-8 roundtrip!
        assert_eq!(
            tok.decode_batch_lossy(&enc.tokens).unwrap(),
            "user\nHello world \u{4F60}\u{597D}!\u{4E16}<|channel><channel|>"
        );

        // 2) Explicit leading <bos> does not duplicate BOS.
        let with_bos = "<bos>Hello";
        let enc2 = tok
            .encode_bytes(with_bos.as_bytes(), Some(with_bos))
            .unwrap();
        assert_eq!(enc2.tokens, vec![bos, hello]);
    }

    #[test]
    fn optional_real_gemma4_gguf_tokenizer_matches_llama_tokenize() {
        let Ok(raw_path) = std::env::var("TV_LIVE_GEMMA4_MODEL") else {
            return;
        };
        let model_path = Path::new(&raw_path);
        if !model_path.is_file() {
            return;
        }
        let reader = ShardedGgufReader::open(model_path).unwrap();
        let tok = reader.extract_embedded_tokenizer().unwrap();
        assert_eq!(tok.vocab_size(), 262_144);
        assert!(tok.is_spm_bpe());
        assert!(tok.add_bos_token());
        assert_eq!(tok.bos_token(), Some(TokenId(2)));
        assert_eq!(tok.eos_token(), TokenId(1));
        assert_eq!(tok.token_id_by_str("<turn|>"), Some(TokenId(106)));

        let prompt = "<|turn>user\nHello world! \u{4F60}\u{597D}\u{4E16}\u{754C}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
        let enc = tok.encode_bytes(prompt.as_bytes(), Some(prompt)).unwrap();
        let ids: Vec<u32> = enc.tokens.iter().map(|t| t.0).collect();
        assert_eq!(
            ids,
            vec![
                2, 105, 2364, 107, 9259, 1902, 236888, 43758, 237389, 12811, 106, 107, 105, 4368,
                107, 100, 45518, 107, 101
            ]
        );
        assert_eq!(
            tok.decode_batch_lossy(&enc.tokens).unwrap(),
            "user\nHello world! \u{4F60}\u{597D}\u{4E16}\u{754C}\nmodel\n<|channel>thought\n<channel|>"
        );

        let edge = "Hello,   world!\n\tTab & 123456 \u{1F60A} \u{4F60}\u{597D}\u{FF0C}\u{4E16}\u{754C}\u{FF01}";
        let enc_edge = tok.encode_bytes(edge.as_bytes(), Some(edge)).unwrap();
        let edge_ids: Vec<u32> = enc_edge.tokens.iter().map(|t| t.0).collect();
        assert_eq!(
            edge_ids,
            vec![
                2, 9259, 236764, 139, 12392, 236888, 107, 255968, 7874, 833, 236743, 236770,
                236778, 236800, 236812, 236810, 236825, 103453, 43758, 237389, 236900, 12811,
                237354
            ]
        );
        assert_eq!(tok.decode_batch_lossy(&enc_edge.tokens).unwrap(), edge);
    }
}

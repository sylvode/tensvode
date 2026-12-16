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
            | "<start_of_turn>"
            | "<end_of_turn>"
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

fn gguf_value_as_f32(val: &GgufValue) -> Option<f32> {
    match val {
        GgufValue::F32(x) => Some(*x),
        GgufValue::F64(x) => Some(*x as f32),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
struct SpmScoreMerge {
    score: f32,
    left: usize,
    right: usize,
    merged_len: usize,
}

impl PartialEq for SpmScoreMerge {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.left == other.left
    }
}

impl Eq for SpmScoreMerge {}

impl PartialOrd for SpmScoreMerge {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SpmScoreMerge {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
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
    token_scores: Vec<f32>,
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

        let raw_scores = match metadata.get("tokenizer.ggml.scores") {
            Some(GgufValue::Array(arr)) if arr.len() == vocab_len => Some(arr),
            _ => None,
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
                is_ctrl_type || is_user_defined_type || is_angle_pipe_special_token(tok_str)
            };
            is_special[idx] = special;
            preserve_in_decode[idx] =
                is_preserved_structural_tag(tok_str) || (is_user_defined_type && !is_ctrl_type);

            let raw_bytes = if special {
                if !tok_str.is_empty() {
                    special_first_bytes[tok_str.as_bytes()[0] as usize] = true;
                    special_patterns.push((tok_str.clone(), tid));
                }
                if is_spm_bpe && is_user_defined_type && !is_ctrl_type {
                    tok_str.replace('\u{2581}', " ").into_bytes()
                } else {
                    tok_str.as_bytes().to_vec()
                }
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

        let token_scores = if is_spm_bpe && bpe_ranks.is_empty() {
            if let Some(scores) = raw_scores {
                let mut out = Vec::with_capacity(vocab_len);
                for item in scores {
                    out.push(gguf_value_as_f32(item).unwrap_or(f32::NEG_INFINITY));
                }
                hash = fnv1a_update(hash, b"mode:spm_scores");
                hash = fnv1a_update(hash, &(out.len() as u64).to_le_bytes());
                out
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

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
            token_scores,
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
        } else if n >= 2 && !self.token_scores.is_empty() {
            let mut heap: BinaryHeap<SpmScoreMerge> = BinaryHeap::with_capacity(n);
            let mut pair_buf = String::with_capacity(64);
            let lookup_score = |buf: &str| -> Option<f32> {
                let &tid = self.vocab_str_to_id.get(buf)?;
                let idx = tid.0 as usize;
                if self.is_special.get(idx).copied().unwrap_or(false) {
                    return None;
                }
                let sc = *self.token_scores.get(idx)?;
                sc.is_finite().then_some(sc)
            };
            for i in 0..(n - 1) {
                pair_buf.clear();
                pair_buf.push_str(&syms[i]);
                pair_buf.push_str(&syms[i + 1]);
                if let Some(score) = lookup_score(pair_buf.as_str()) {
                    heap.push(SpmScoreMerge {
                        score,
                        left: i,
                        right: i + 1,
                        merged_len: pair_buf.len(),
                    });
                }
            }
            while let Some(cand) = heap.pop() {
                if !alive[cand.left]
                    || next[cand.left] != cand.right
                    || !alive[cand.right]
                    || syms[cand.left].len() + syms[cand.right].len() != cand.merged_len
                {
                    continue;
                }
                let right_sym = std::mem::take(&mut syms[cand.right]);
                syms[cand.left].push_str(&right_sym);
                b_hi[cand.left] = b_hi[cand.right];
                alive[cand.right] = false;
                let after_right = next[cand.right];
                next[cand.left] = after_right;
                if after_right != NONE {
                    prev[after_right] = cand.left;
                }
                let before_left = prev[cand.left];
                if before_left != NONE && alive[before_left] {
                    pair_buf.clear();
                    pair_buf.push_str(&syms[before_left]);
                    pair_buf.push_str(&syms[cand.left]);
                    if let Some(score) = lookup_score(pair_buf.as_str()) {
                        heap.push(SpmScoreMerge {
                            score,
                            left: before_left,
                            right: cand.left,
                            merged_len: pair_buf.len(),
                        });
                    }
                }
                if after_right != NONE && alive[after_right] {
                    pair_buf.clear();
                    pair_buf.push_str(&syms[cand.left]);
                    pair_buf.push_str(&syms[after_right]);
                    if let Some(score) = lookup_score(pair_buf.as_str()) {
                        heap.push(SpmScoreMerge {
                            score,
                            left: cand.left,
                            right: after_right,
                            merged_len: pair_buf.len(),
                        });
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
#[path = "tokenizer_tests.rs"]
mod tests;

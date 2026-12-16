#![allow(clippy::unwrap_used)]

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
    let dir = std::env::temp_dir().join(format!("tensvode_gguf_tok_test_{}", std::process::id()));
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
            "Hello", ",", " world", "!", " ", "202", "5", " I", "'", "m", " ", "123", "456", "7",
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
    let prompt = "<|turn>user\nHello world \u{4F60}\u{597D}!\u{4E16}<turn|><|channel><channel|>";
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
            2, 105, 2364, 107, 9259, 1902, 236888, 43758, 237389, 12811, 106, 107, 105, 4368, 107,
            100, 45518, 107, 101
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
            2, 9259, 236764, 139, 12392, 236888, 107, 255968, 7874, 833, 236743, 236770, 236778,
            236800, 236812, 236810, 236825, 103453, 43758, 237389, 236900, 12811, 237354
        ]
    );
    assert_eq!(tok.decode_batch_lossy(&enc_edge.tokens).unwrap(), edge);
}

#[test]
fn spm_score_based_bpe_merges_and_preserves_user_defined_whitespace() {
    let mut w = GgufV3Writer::new();
    let tokens = [
        "<eos>",
        "<bos>",
        "<unk>",
        "<start_of_turn>",
        "<end_of_turn>",
        "\n",
        "  ",
        "\u{2581}",
        "h",
        "i",
        "hi",
        "\u{2581}h",
        "\u{2581}hi",
    ];
    let types = [
        GGML_TOKEN_TYPE_CONTROL,
        GGML_TOKEN_TYPE_CONTROL,
        GGML_TOKEN_TYPE_CONTROL,
        GGML_TOKEN_TYPE_CONTROL,
        GGML_TOKEN_TYPE_CONTROL,
        GGML_TOKEN_TYPE_USER_DEFINED,
        GGML_TOKEN_TYPE_USER_DEFINED,
        1,
        1,
        1,
        1,
        1,
        1,
    ];
    let scores = [
        -1000.0_f32,
        -1000.0,
        -1000.0,
        -1000.0,
        -1000.0,
        -1000.0,
        -1000.0,
        -50.0,
        -40.0,
        -40.0,
        -10.0,
        -5.0,
        -1.0,
    ];
    w.add_metadata("tokenizer.ggml.model", GgufValue::Str("llama".to_string()));
    w.add_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(1));
    w.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(0));
    w.add_metadata("tokenizer.ggml.unknown_token_id", GgufValue::U32(2));
    w.add_metadata("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));
    w.add_metadata("tokenizer.ggml.add_space_prefix", GgufValue::Bool(false));
    w.add_metadata(
        "tokenizer.ggml.tokens",
        GgufValue::Array(
            tokens
                .iter()
                .map(|s| GgufValue::Str((*s).to_string()))
                .collect(),
        ),
    );
    w.add_metadata(
        "tokenizer.ggml.token_type",
        GgufValue::Array(types.iter().map(|&t| GgufValue::I32(t)).collect()),
    );
    w.add_metadata(
        "tokenizer.ggml.scores",
        GgufValue::Array(scores.iter().map(|&s| GgufValue::F32(s)).collect()),
    );
    let parsed = ParsedGgufFile::parse_and_validate(&w.serialize().unwrap()).unwrap();
    let tok = GgufEmbeddedTokenizer::from_gguf_metadata(&parsed.metadata).unwrap();
    let prompt = "<start_of_turn>hi hi\n  hi<end_of_turn>";
    let enc = tok.encode_bytes(prompt.as_bytes(), Some(prompt)).unwrap();
    assert_eq!(
        enc.tokens.iter().map(|t| t.0).collect::<Vec<_>>(),
        vec![1, 3, 10, 12, 5, 6, 10, 4]
    );
    assert_eq!(tok.decode_batch_lossy(&enc.tokens).unwrap(), "hi hi\n  hi");
}

#[test]
fn optional_real_translategemma_and_hymt_tokenizers_match_llama_tokenize() {
    if let Ok(path_s) = std::env::var("TV_LIVE_GEMMA3_MODEL") {
        let p = Path::new(&path_s);
        if p.is_file() {
            let reader = ShardedGgufReader::open(p).unwrap();
            let tok = reader.extract_embedded_tokenizer().unwrap();
            let prompt = "<start_of_turn>user\nTranslate Simplified Chinese into English:\n\u{660E}\u{5929}\u{4E0A}\u{5348}\u{4E5D}\u{70B9}\u{534A}\u{6211}\u{4EEC}\u{5728}\u{4E09}\u{697C}\u{4F1A}\u{8BAE}\u{5BA4}\u{5F00}\u{4F1A}\u{3002}<end_of_turn>\n<start_of_turn>model\n";
            let enc = tok.encode_bytes(prompt.as_bytes(), Some(prompt)).unwrap();
            let ids: Vec<u32> = enc.tokens.iter().map(|t| t.0).collect();
            assert_eq!(
                ids,
                vec![
                    2, 105, 2364, 107, 40414, 164557, 8555, 1131, 5422, 236787, 107, 124778,
                    101275, 238973, 237510, 238464, 99556, 237589, 239582, 61394, 238593, 237575,
                    237279, 236924, 106, 107, 105, 4368, 107
                ]
            );
            let edge = "\u{660E}\u{5929}\u{4E0A}\u{5348}9:30\u{6211}\u{4EEC}\u{5728}3\u{697C}\u{4F1A}\u{8BAE}\u{5BA4}\u{5F00}\u{4F1A}\u{FF0C}\u{91D1}\u{989D}2500\u{7F8E}\u{5143}\u{3002}  foo\n\nbar";
            let enc2 = tok.encode_bytes(edge.as_bytes(), Some(edge)).unwrap();
            let ids2: Vec<u32> = enc2.tokens.iter().map(|t| t.0).collect();
            assert_eq!(
                ids2,
                vec![
                    2, 124778, 101275, 236819, 236787, 236800, 236771, 99556, 236800, 239582,
                    61394, 238593, 237575, 237279, 236900, 107521, 236778, 236810, 236771, 236771,
                    45795, 236924, 138, 26537, 108, 2230
                ]
            );
            assert_eq!(tok.decode_batch_lossy(&enc2.tokens).unwrap(), edge);
        }
    }
    if let Ok(path_s) = std::env::var("TV_LIVE_HYMT_MODEL") {
        let p = Path::new(&path_s);
        if p.is_file() {
            let reader = ShardedGgufReader::open(p).unwrap();
            let tok = reader.extract_embedded_tokenizer().unwrap();
            let prompt = "<\u{FF5C}hy_begin\u{2581}of\u{2581}sentence\u{FF5C}>Translate Simplified Chinese into English.<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}3\u{FF5C}><\u{FF5C}hy_User\u{FF5C}>\u{660E}\u{5929}\u{4E0A}\u{5348}\u{4E5D}\u{70B9}\u{534A}\u{6211}\u{4EEC}\u{5728}\u{4E09}\u{697C}\u{4F1A}\u{8BAE}\u{5BA4}\u{5F00}\u{4F1A}\u{3002}<\u{FF5C}hy_Assistant\u{FF5C}>";
            let enc = tok.encode_bytes(prompt.as_bytes(), Some(prompt)).unwrap();
            let ids: Vec<u32> = enc.tokens.iter().map(|t| t.0).collect();
            assert_eq!(
                ids,
                vec![
                    120000, 26403, 353, 63524, 8251, 1079, 4717, 13, 120021, 120006, 25760, 17423,
                    4332, 97325, 15921, 929, 5300, 65037, 61430, 292, 120007
                ]
            );
        }
    }
}

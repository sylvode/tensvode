//! Constrained JSON Schema FSM decoding adapter for native GGUF engines
//! (`Gemma4GgufEngine`, `Inkling2GgufEngine`, etc.).
//!
//! Bridges [`tensvode_decode_grammar::JsonSchemaFsm`] with [`Tokenizer`] vocabularies so
//! `Qwen4GenerateOptions::json_schema` and `Qwen4GenerateOptions::json_grammar` are enforced
//! strictly on every decode step rather than silently ignored.

use std::sync::{Arc, OnceLock};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::TokenId;
use tensvode_decode_grammar::JsonSchemaFsm;

use crate::qwen4_agent_cache::Qwen4GenerateOptions;

const DEFAULT_JSON_OBJECT_SCHEMA: &str = r#"{"type":"object"}"#;

/// Builds a reusable decoded token-piece table aligned 1:1 with tokenizer IDs `0..vocab_size`.
///
/// Special tokens (empty byte slice) and standalone invalid UTF-8 byte fragments map to empty
/// strings so [`JsonSchemaFsm::mask_logits_for_vocab`] excludes them from legal JSON prefixes.
pub(crate) fn build_vocab_pieces(tokenizer: &dyn Tokenizer) -> Arc<Vec<String>> {
    let vocab_size = tokenizer.vocab_size();
    let mut pieces = Vec::with_capacity(vocab_size);
    for id in 0..vocab_size {
        let piece = match tokenizer.token_bytes(TokenId(id as u32)) {
            Ok(bytes) if !bytes.is_empty() => std::str::from_utf8(bytes)
                .map(str::to_owned)
                .unwrap_or_default(),
            _ => String::new(),
        };
        pieces.push(piece);
    }
    Arc::new(pieces)
}

/// Stateful per-request JSON Schema FSM logit masker and completion tracker.
#[derive(Debug)]
pub(crate) struct JsonSchemaDecoder {
    fsm: JsonSchemaFsm,
    vocab_pieces: Arc<Vec<String>>,
    stop_tokens: Vec<TokenId>,
    prefix: String,
    pending_utf8: Vec<u8>,
}

impl JsonSchemaDecoder {
    /// Compiles a constrained JSON Schema decoder when requested by `opts`.
    ///
    /// Returns `Ok(None)` when neither `opts.json_schema` nor `opts.effective_json_grammar()`
    /// is enabled. Returns `Err(CoreError::Config(_))` (fail-closed) when `opts.json_schema`
    /// is malformed or unsupported.
    pub(crate) fn from_options(
        opts: &Qwen4GenerateOptions,
        vocab_cache: &OnceLock<Arc<Vec<String>>>,
        tokenizer: &dyn Tokenizer,
        stop_tokens: &[TokenId],
    ) -> CoreResult<Option<Self>> {
        let fsm = if let Some(raw_schema) = opts.json_schema.as_deref() {
            JsonSchemaFsm::from_schema_json(raw_schema).map_err(|_| {
                CoreError::Config("invalid json_schema for constrained FSM decoding")
            })?
        } else if opts.effective_json_grammar() {
            JsonSchemaFsm::from_schema_json(DEFAULT_JSON_OBJECT_SCHEMA).map_err(|_| {
                CoreError::Config("failed to compile default json_object FSM schema")
            })?
        } else {
            return Ok(None);
        };

        let vocab_pieces = Arc::clone(vocab_cache.get_or_init(|| build_vocab_pieces(tokenizer)));
        let mut stops = stop_tokens.to_vec();
        let eos = tokenizer.eos_token();
        if !stops.contains(&eos) {
            stops.push(eos);
        }
        Ok(Some(Self {
            fsm,
            vocab_pieces,
            stop_tokens: stops,
            prefix: String::new(),
            pending_utf8: Vec::new(),
        }))
    }

    /// Masks `logits` in place so only tokens that legally extend the current JSON prefix remain
    /// finite. Stop/EOS tokens are masked out while the JSON document is incomplete and re-enabled
    /// once the document satisfies the schema.
    ///
    /// Returns `Err(CoreError::GrammarDeadlock(_))` if no finite legal token remains.
    pub(crate) fn mask_logits(&self, logits: &mut [f32]) -> CoreResult<()> {
        let mut saved_stops: Vec<(usize, f32)> = Vec::with_capacity(self.stop_tokens.len());
        for &tok in &self.stop_tokens {
            let idx = tok.0 as usize;
            if let Some(&val) = logits.get(idx) {
                saved_stops.push((idx, val));
            }
        }

        self.fsm
            .mask_logits_for_vocab(&self.prefix, &self.vocab_pieces, logits);

        if self.fsm.is_complete_valid(&self.prefix) {
            for &(idx, orig) in &saved_stops {
                if orig.is_finite() {
                    logits[idx] = orig;
                }
            }
            if !logits.iter().any(|v| v.is_finite()) {
                if let Some(&(idx, _)) = saved_stops.first() {
                    logits[idx] = 0.0_f32;
                }
            }
        } else {
            for &(idx, _) in &saved_stops {
                logits[idx] = f32::NEG_INFINITY;
            }
        }

        if !logits.iter().any(|v| v.is_finite()) {
            return Err(CoreError::GrammarDeadlock(
                "json_schema FSM left zero legal vocabulary tokens",
            ));
        }
        Ok(())
    }

    /// Advances the tracked generated prefix by one committed token's raw bytes.
    pub(crate) fn observe_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if self.pending_utf8.is_empty() {
            if let Ok(s) = std::str::from_utf8(bytes) {
                self.prefix.push_str(s);
                return;
            }
        }
        self.pending_utf8.extend_from_slice(bytes);
        loop {
            match std::str::from_utf8(&self.pending_utf8) {
                Ok(valid) => {
                    self.prefix.push_str(valid);
                    self.pending_utf8.clear();
                    break;
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        if let Ok(valid) = std::str::from_utf8(&self.pending_utf8[..valid_len]) {
                            self.prefix.push_str(valid);
                        }
                        self.pending_utf8.drain(..valid_len);
                    }
                    if let Some(invalid_len) = err.error_len() {
                        self.prefix.push('\u{FFFD}');
                        self.pending_utf8.drain(..invalid_len);
                    } else {
                        // Incomplete multi-byte UTF-8 sequence waiting for next token.
                        break;
                    }
                }
            }
        }
    }

    /// Returns `true` when the generated prefix is a complete, schema-valid JSON value whose
    /// syntactic delimiter is already closed (object, array, string, boolean, or null) so no
    /// further non-whitespace JSON content can legally follow.
    #[must_use]
    pub(crate) fn should_stop_after_commit(&self) -> bool {
        if !self.pending_utf8.is_empty() || !self.fsm.is_complete_valid(&self.prefix) {
            return false;
        }
        matches!(
            self.prefix.trim_end().as_bytes().last(),
            Some(b'}' | b']' | b'"' | b'e' | b'l')
        )
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn prefix(&self) -> &str {
        &self.prefix
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_complete(&self) -> bool {
        self.pending_utf8.is_empty() && self.fsm.is_complete_valid(&self.prefix)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_traits::EncodedInput;
    use tensvode_core_types::ByteSpan;

    struct MiniTok {
        pieces: Vec<Vec<u8>>,
        eos: TokenId,
    }

    impl Tokenizer for MiniTok {
        fn vocab_size(&self) -> usize {
            self.pieces.len()
        }
        fn eos_token(&self) -> TokenId {
            self.eos
        }
        fn bos_token(&self) -> Option<TokenId> {
            None
        }
        fn encode_bytes(&self, raw: &[u8], _as_utf8: Option<&str>) -> CoreResult<EncodedInput> {
            Ok(EncodedInput {
                tokens: vec![TokenId(0)],
                byte_spans: vec![ByteSpan {
                    start: 0,
                    end: raw.len(),
                    utf8_boundary_aligned: true,
                }],
            })
        }
        fn token_bytes(&self, token: TokenId) -> CoreResult<&[u8]> {
            self.pieces
                .get(token.0 as usize)
                .map(Vec::as_slice)
                .ok_or(CoreError::InvalidLayout("oob"))
        }
        fn decode_batch_lossy(&self, tokens: &[TokenId]) -> CoreResult<String> {
            let mut out = Vec::new();
            for &t in tokens {
                out.extend_from_slice(self.token_bytes(t)?);
            }
            Ok(String::from_utf8_lossy(&out).into_owned())
        }
        fn semantic_digest_64(&self) -> u64 {
            0x5EED_CAFE
        }
    }

    #[test]
    fn json_schema_decoder_masks_invalid_and_eos_until_complete() {
        let tok = MiniTok {
            pieces: vec![
                Vec::new(),          // 0: <eos>
                b"hello".to_vec(),   // 1: invalid start
                b"{".to_vec(),       // 2
                b"\"ok\":".to_vec(), // 3
                b"true".to_vec(),    // 4
                b"}".to_vec(),       // 5
                b" ".to_vec(),       // 6
            ],
            eos: TokenId(0),
        };
        let mut opts = Qwen4GenerateOptions::new(16, 0.0);
        opts.json_schema = Some(
            r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}"#
                .to_string(),
        );
        let cache = OnceLock::new();
        let mut dec = JsonSchemaDecoder::from_options(&opts, &cache, &tok, &[TokenId(0)])
            .unwrap()
            .unwrap();

        // Step 0: only '{' (2) and whitespace (6) are legal; '<eos>' (0) and 'hello' (1) masked.
        let mut logits = vec![99.0_f32, 50.0, 1.0, 40.0, 30.0, 20.0, -5.0];
        dec.mask_logits(&mut logits).unwrap();
        assert!(
            !logits[0].is_finite(),
            "EOS must be masked before completion"
        );
        assert!(!logits[1].is_finite(), "non-JSON text must be masked");
        assert!(logits[2].is_finite(), "'{{' must remain legal");
        assert!(!logits[3].is_finite());
        assert!(!logits[5].is_finite());
        dec.observe_bytes(b"{");
        assert!(!dec.is_complete());

        // Step 1: only '"ok":' (3) and whitespace (6) can extend '{'.
        let mut logits = vec![99.0_f32, 50.0, 10.0, 2.0, 30.0, 40.0, -5.0];
        dec.mask_logits(&mut logits).unwrap();
        assert!(!logits[0].is_finite());
        assert!(!logits[5].is_finite(), "cannot close before required 'ok'");
        assert!(logits[3].is_finite());
        dec.observe_bytes(b"\"ok\":");

        // Step 2: only 'true' (4) and whitespace (6).
        let mut logits = vec![99.0_f32, 50.0, 10.0, 10.0, 3.0, 40.0, -5.0];
        dec.mask_logits(&mut logits).unwrap();
        assert!(logits[4].is_finite());
        assert!(!logits[5].is_finite());
        dec.observe_bytes(b"true");

        // Step 3: '}' (5) closes the object and marks completion.
        let mut logits = vec![99.0_f32, 50.0, 10.0, 10.0, 10.0, 4.0, -5.0];
        dec.mask_logits(&mut logits).unwrap();
        assert!(!logits[0].is_finite());
        assert!(logits[5].is_finite());
        dec.observe_bytes(b"}");
        assert!(dec.is_complete());
        assert!(dec.should_stop_after_commit());
        assert_eq!(dec.prefix(), r#"{"ok":true}"#);

        // Once complete, EOS is restored as a legal termination token.
        let mut logits = vec![7.5_f32, 50.0, 10.0, 10.0, 10.0, 10.0, -5.0];
        dec.mask_logits(&mut logits).unwrap();
        assert_eq!(logits[0], 7.5_f32);
    }

    #[test]
    fn json_schema_decoder_rejects_malformed_schema_fail_closed() {
        let tok = MiniTok {
            pieces: vec![Vec::new(), b"{".to_vec()],
            eos: TokenId(0),
        };
        let cache = OnceLock::new();
        for bad in [
            "{not-valid-json",
            r#"{"type":"bogus_type"}"#,
            r#"{"type":"object"} trailing"#,
        ] {
            let mut opts = Qwen4GenerateOptions::new(8, 0.0);
            opts.json_schema = Some(bad.to_string());
            let err =
                JsonSchemaDecoder::from_options(&opts, &cache, &tok, &[TokenId(0)]).unwrap_err();
            assert!(
                matches!(err, CoreError::Config(_)),
                "malformed schema `{bad}` must fail-closed with Config, got {err:?}"
            );
        }
    }

    #[test]
    fn json_schema_decoder_returns_grammar_deadlock_when_vocab_cannot_satisfy_schema() {
        let tok = MiniTok {
            pieces: vec![Vec::new(), b"alpha".to_vec(), b"beta".to_vec()],
            eos: TokenId(0),
        };
        let mut opts = Qwen4GenerateOptions::new(8, 0.0);
        opts.json_schema = Some(r#"{"type":"object"}"#.to_string());
        let cache = OnceLock::new();
        let dec = JsonSchemaDecoder::from_options(&opts, &cache, &tok, &[TokenId(0)])
            .unwrap()
            .unwrap();
        let mut logits = vec![1.0_f32, 5.0, 3.0];
        let err = dec.mask_logits(&mut logits).unwrap_err();
        assert!(
            matches!(err, CoreError::GrammarDeadlock(_)),
            "unsatisfiable vocab must return GrammarDeadlock, got {err:?}"
        );
    }
}

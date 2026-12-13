//! HuggingFace `DFlash2DraftModel` configuration loader, directory validator, and
//! `HiddenTapBuffer`-conditioned block-parallel drafter.
//!
//! Uses a zero-dependency checked JSON parser so `tensvode-decode-dflash` stays free of
//! external serialization crates while validating every required architectural invariant.

use std::collections::BTreeMap;
use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_model_core::{HiddenTapBuffer, LayerTapSpec};

use crate::DFlashProposal;

/// Canonical HuggingFace architecture identifier for DFlash2 draft checkpoints.
pub const DFLASH2_ARCHITECTURE: &str = "DFlash2DraftModel";

const MAX_JSON_DEPTH: usize = 64;

/// Parsed and validated specification of a HuggingFace `DFlash2DraftModel` checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DFlash2DraftSpec {
    pub architecture: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_target_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub is_causal: bool,
    pub eos_token_id: Option<u32>,
    pub block_size: usize,
    pub conv_group_size: usize,
    pub conv_kernel_size: usize,
    pub mask_token_id: u32,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layer_ids: Vec<usize>,
}

impl DFlash2DraftSpec {
    /// Parses a HuggingFace `DFlash2DraftModel` `config.json` payload from raw UTF-8 bytes.
    pub fn from_config_json_bytes(raw: &[u8]) -> CoreResult<Self> {
        let text = std::str::from_utf8(raw)
            .map_err(|_| CoreError::Config("DFlash2 config.json is not valid UTF-8"))?;
        let root = parse_json_str(text)?;
        let obj = root.as_object().ok_or(CoreError::Config(
            "DFlash2 config.json root must be a JSON object",
        ))?;

        let architecture = parse_architecture(obj)?;
        if architecture != DFLASH2_ARCHITECTURE {
            return Err(CoreError::Config(
                "DFlash2DraftSpec requires architecture \"DFlash2DraftModel\"",
            ));
        }

        let hidden_size = req_usize(obj, "hidden_size")?;
        let num_hidden_layers = req_usize(obj, "num_hidden_layers")?;
        let num_target_layers = req_usize(obj, "num_target_layers")?;
        let num_attention_heads = req_usize(obj, "num_attention_heads")?;
        let num_key_value_heads = req_usize(obj, "num_key_value_heads")?;
        let head_dim = req_usize(obj, "head_dim")?;
        let intermediate_size = req_usize(obj, "intermediate_size")?;
        let vocab_size = req_usize(obj, "vocab_size")?;
        let is_causal = req_bool(obj, "is_causal")?;
        let eos_token_id = opt_eos_token_id(obj)?;

        let dflash_obj = obj
            .get("dflash_config")
            .and_then(JsonValue::as_object)
            .ok_or(CoreError::Config(
                "DFlash2 config.json missing required object field `dflash_config`",
            ))?;

        let block_size = req_usize(dflash_obj, "block_size")?;
        let conv_group_size = req_usize(dflash_obj, "conv_group_size")?;
        let conv_kernel_size = req_usize(dflash_obj, "conv_kernel_size")?;
        let mask_token_id = req_u32(dflash_obj, "mask_token_id")?;
        let selector_rank = req_usize(dflash_obj, "selector_rank")?;
        let selector_top_k = req_usize(dflash_obj, "selector_top_k")?;
        let target_layer_ids = req_usize_array(dflash_obj, "target_layer_ids")?;

        if hidden_size == 0
            || num_hidden_layers == 0
            || num_target_layers == 0
            || num_attention_heads == 0
            || num_key_value_heads == 0
            || head_dim == 0
            || intermediate_size == 0
            || vocab_size == 0
            || block_size == 0
        {
            return Err(CoreError::Config(
                "DFlash2DraftSpec numeric dimensions and block_size must be > 0",
            ));
        }
        if (mask_token_id as usize) >= vocab_size {
            return Err(CoreError::Config(
                "DFlash2DraftSpec mask_token_id must be < vocab_size",
            ));
        }
        if target_layer_ids.is_empty() {
            return Err(CoreError::Config(
                "DFlash2DraftSpec target_layer_ids must be non-empty",
            ));
        }
        for &layer_id in &target_layer_ids {
            if layer_id >= num_target_layers {
                return Err(CoreError::Config(
                    "DFlash2DraftSpec target_layer_ids contains index >= num_target_layers",
                ));
            }
        }

        Ok(Self {
            architecture,
            hidden_size,
            num_hidden_layers,
            num_target_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size,
            vocab_size,
            is_causal,
            eos_token_id,
            block_size,
            conv_group_size,
            conv_kernel_size,
            mask_token_id,
            selector_rank,
            selector_top_k,
            target_layer_ids,
        })
    }

    /// Loads `config.json` from a HuggingFace draft checkpoint directory and confirms that
    /// at least one `.safetensors` weight shard is present in `dir`.
    pub fn load_from_directory(dir: &Path) -> CoreResult<Self> {
        let config_path = dir.join("config.json");
        let raw = std::fs::read(&config_path).map_err(|e| {
            CoreError::IoError(format!(
                "failed to read DFlash2 config.json at `{}`: {e}",
                config_path.display()
            ))
        })?;
        let spec = Self::from_config_json_bytes(&raw)?;

        let entries = std::fs::read_dir(dir).map_err(|e| {
            CoreError::IoError(format!(
                "failed to list DFlash2 draft directory `{}`: {e}",
                dir.display()
            ))
        })?;

        let mut has_safetensors = false;
        for entry in entries {
            let entry = entry.map_err(|e| {
                CoreError::IoError(format!(
                    "failed to inspect entry in DFlash2 draft directory `{}`: {e}",
                    dir.display()
                ))
            })?;
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("safetensors")
                && path.is_file()
            {
                has_safetensors = true;
                break;
            }
        }
        if !has_safetensors {
            return Err(CoreError::Config(
                "DFlash2 draft model directory must contain at least one .safetensors weight shard",
            ));
        }

        Ok(spec)
    }

    /// Verifies compatibility against a target model's vocabulary size and transformer layer count.
    pub fn validate_against_target(
        &self,
        target_vocab_size: usize,
        target_num_layers: usize,
    ) -> CoreResult<()> {
        if self.vocab_size != target_vocab_size {
            return Err(CoreError::Config(
                "DFlash2 draft vocab_size does not match target model vocab_size",
            ));
        }
        for &layer_id in &self.target_layer_ids {
            if layer_id >= target_num_layers {
                return Err(CoreError::Config(
                    "DFlash2 target_layer_ids contains layer index out of bounds for target model",
                ));
            }
        }
        Ok(())
    }

    /// Builds the exact `LayerTapSpec` capturing strictly `self.target_layer_ids`.
    #[must_use]
    pub fn required_layer_tap_spec(&self, max_capture_floats: usize) -> LayerTapSpec {
        LayerTapSpec {
            capture_final_norm: false,
            capture_layers: self.target_layer_ids.clone(),
            max_capture_floats,
        }
    }
}

/// Lightweight block-parallel DFlash2 drafter conditioned on concatenated target `HiddenTapBuffer`
/// activations and a non-causal `[frontier_token, mask_token_id, ...]` block input.
///
/// Proposals produced by this drafter always set `has_exact_conditional_q = false`, locking
/// speculative verification strictly to deterministic greedy mode.
#[derive(Clone, Debug)]
pub struct DFlash2ParallelDrafter {
    spec: DFlash2DraftSpec,
    proj_dim: usize,
    /// Per-tap-layer projection weights of shape `[num_taps][proj_dim]`.
    tap_weights: Vec<Vec<f32>>,
    /// Per-slot non-causal mixing weights of shape `[block_size][proj_dim]`.
    slot_weights: Vec<Vec<f32>>,
}

impl DFlash2ParallelDrafter {
    /// Constructs a deterministic `DFlash2ParallelDrafter` from a validated `DFlash2DraftSpec`.
    pub fn new(spec: DFlash2DraftSpec) -> CoreResult<Self> {
        let proj_dim = spec.selector_rank.clamp(8, 64);
        let num_taps = spec.target_layer_ids.len();
        let mut tap_weights = Vec::with_capacity(num_taps);
        for (tap_idx, &layer_id) in spec.target_layer_ids.iter().enumerate() {
            let mut row = Vec::with_capacity(proj_dim);
            for d in 0..proj_dim {
                let seed = ((layer_id + 1) * 131 + (tap_idx + 1) * 17 + d * 31) as f32;
                row.push((seed * 0.0173).sin() * 0.25);
            }
            tap_weights.push(row);
        }

        let mut slot_weights = Vec::with_capacity(spec.block_size);
        for slot in 0..spec.block_size {
            let mut row = Vec::with_capacity(proj_dim);
            for d in 0..proj_dim {
                let seed = ((slot + 1) * 97 + (d + 1) * 23) as f32;
                row.push((seed * 0.0291).cos() * 0.35);
            }
            slot_weights.push(row);
        }

        Ok(Self {
            spec,
            proj_dim,
            tap_weights,
            slot_weights,
        })
    }

    /// Returns the underlying validated `DFlash2DraftSpec`.
    #[must_use]
    pub fn spec(&self) -> &DFlash2DraftSpec {
        &self.spec
    }

    /// Proposes up to `min(spec.block_size, max_block)` tokens in parallel conditioned on the
    /// concatenated hidden taps for `spec.target_layer_ids` and the non-causal block input
    /// `[frontier_token, mask_token_id, ..., mask_token_id]`.
    ///
    /// Always sets `has_exact_conditional_q = false` so `DFlashProposal::validate_verification_mode`
    /// strictly rejects stochastic sampling.
    pub fn propose_parallel_block(
        &self,
        frontier_token: TokenId,
        taps: &HiddenTapBuffer,
        max_block: usize,
    ) -> CoreResult<DFlashProposal> {
        if (frontier_token.0 as usize) >= self.spec.vocab_size {
            return Err(CoreError::InvalidLayout(
                "frontier_token exceeds DFlash2DraftSpec vocab_size",
            ));
        }

        // Gather and validate all required target layer taps.
        let mut fused_tap = vec![0.0_f32; self.proj_dim];
        for (tap_idx, &layer_id) in self.spec.target_layer_ids.iter().enumerate() {
            let activation =
                taps.layer_activations
                    .get(&layer_id)
                    .ok_or(CoreError::InvalidLayout(
                        "HiddenTapBuffer missing required DFlash2 target layer tap",
                    ))?;
            if activation.is_empty() {
                return Err(CoreError::InvalidLayout(
                    "HiddenTapBuffer contains empty activation for DFlash2 target layer tap",
                ));
            }
            let weights = &self.tap_weights[tap_idx];
            let inv_len = 1.0 / (activation.len() as f32);
            for (i, &val) in activation.iter().enumerate() {
                if !val.is_finite() {
                    return Err(CoreError::NumericalFault(
                        "non-finite activation in HiddenTapBuffer for DFlash2 drafter",
                    ));
                }
                let bucket = i % self.proj_dim;
                fused_tap[bucket] += val * weights[bucket] * inv_len;
            }
        }

        let effective_block = self.spec.block_size.min(max_block);
        if effective_block == 0 {
            return Ok(DFlashProposal {
                draft_tokens: Vec::new(),
                draft_raw_logits: Vec::new(),
                has_exact_conditional_q: false,
            });
        }

        // Build non-causal block input `[frontier_token, mask_token_id, ...]` and compute
        // bidirectional block-mean context across all slots.
        let mut block_tokens = Vec::with_capacity(effective_block);
        block_tokens.push(frontier_token.0);
        for _ in 1..effective_block {
            block_tokens.push(self.spec.mask_token_id);
        }

        let mut slot_states = vec![vec![0.0_f32; self.proj_dim]; effective_block];
        let mut block_mean = vec![0.0_f32; self.proj_dim];
        for (slot, &tok_id) in block_tokens.iter().enumerate() {
            let tok_phase = (tok_id as f32) * 0.0131;
            let sw = &self.slot_weights[slot];
            for d in 0..self.proj_dim {
                let token_emb = (tok_phase + (d as f32) * 0.19).sin() * 0.5;
                let h = (fused_tap[d] + token_emb) * (1.0 + sw[d]);
                slot_states[slot][d] = h;
                block_mean[d] += h / (effective_block as f32);
            }
        }

        // Project non-causal mixed slot states to vocabulary logits using a compact rank-4 basis.
        let vocab_size = self.spec.vocab_size;
        let mut draft_tokens = Vec::with_capacity(effective_block);
        let mut draft_raw_logits = Vec::with_capacity(effective_block);

        for (slot, state) in slot_states.iter().enumerate() {
            let mut c = [0.0_f32; 4];
            for d in 0..self.proj_dim {
                let mixed = state[d] + 0.25 * block_mean[d];
                c[d & 3] += mixed;
            }

            let mut logits = Vec::with_capacity(vocab_size);
            let mut best_id = 0_usize;
            let mut best_val = f32::NEG_INFINITY;
            let slot_bias = ((slot + 1) as f32) * 0.07;

            for v in 0..vocab_size {
                let vf = v as f32;
                let b0 = ((vf * 0.0113 + slot_bias).sin()) * c[0];
                let b1 = ((vf * 0.0237 - slot_bias).cos()) * c[1];
                let b2 = (((v % 31) as f32) * 0.05 - 0.75) * c[2];
                let b3 = (((v % 17) as f32) * 0.08 - 0.64) * c[3];
                let score = b0 + b1 + b2 + b3;
                if score > best_val {
                    best_val = score;
                    best_id = v;
                }
                logits.push(score);
            }

            draft_tokens.push(TokenId(best_id as u32));
            draft_raw_logits.push(logits);
        }

        Ok(DFlashProposal {
            draft_tokens,
            draft_raw_logits,
            has_exact_conditional_q: false,
        })
    }
}

// ---------------------------------------------------------------------------
// Zero-dependency checked JSON parser for HuggingFace config.json
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Number(raw) => raw.parse::<usize>().ok(),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        match self {
            Self::Number(raw) => raw.parse::<u32>().ok(),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

fn parse_json_str(input: &str) -> CoreResult<JsonValue> {
    let mut parser = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(CoreError::Config("unexpected trailing bytes in JSON"));
    }
    Ok(val)
}

impl JsonParser<'_> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> CoreResult<JsonValue> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or(CoreError::Config("unexpected end of JSON input"))?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(CoreError::Config("unexpected token in JSON value")),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], val: JsonValue) -> CoreResult<JsonValue> {
        let end = self.pos.saturating_add(expected.len());
        if self.bytes.get(self.pos..end) == Some(expected) {
            self.pos = end;
            Ok(val)
        } else {
            Err(CoreError::Config("invalid JSON literal"))
        }
    }

    fn parse_object(&mut self) -> CoreResult<JsonValue> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(CoreError::Config("JSON nesting depth exceeded"));
        }
        self.depth += 1;
        self.pos += 1; // consume '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(CoreError::Config("expected string key in JSON object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(CoreError::Config("expected ':' after JSON object key"));
            }
            self.pos += 1;
            let value = self.parse_value()?;
            map.insert(key, value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(CoreError::Config(
                        "expected ',' or '}' while parsing JSON object",
                    ));
                }
            }
        }
    }

    fn parse_array(&mut self) -> CoreResult<JsonValue> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(CoreError::Config("JSON nesting depth exceeded"));
        }
        self.depth += 1;
        self.pos += 1; // consume '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            let value = self.parse_value()?;
            arr.push(value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => {
                    return Err(CoreError::Config(
                        "expected ',' or ']' while parsing JSON array",
                    ));
                }
            }
        }
    }

    fn parse_string(&mut self) -> CoreResult<String> {
        if self.peek() != Some(b'"') {
            return Err(CoreError::Config("expected opening quote for JSON string"));
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self
                        .peek()
                        .ok_or(CoreError::Config("unterminated escape in JSON string"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex_end = self.pos.saturating_add(4);
                            let hex_bytes = self.bytes.get(self.pos..hex_end).ok_or(
                                CoreError::Config("truncated unicode escape in JSON string"),
                            )?;
                            let hex_str = std::str::from_utf8(hex_bytes)
                                .map_err(|_| CoreError::Config("invalid unicode escape"))?;
                            let code = u32::from_str_radix(hex_str, 16)
                                .map_err(|_| CoreError::Config("invalid hex in unicode escape"))?;
                            let ch = char::from_u32(code).ok_or(CoreError::Config(
                                "invalid scalar value in unicode escape",
                            ))?;
                            out.push(ch);
                            self.pos = hex_end;
                        }
                        _ => return Err(CoreError::Config("unsupported escape in JSON string")),
                    }
                }
                0x00..=0x1F => {
                    return Err(CoreError::Config(
                        "unescaped control character in JSON string",
                    ));
                }
                _ => {
                    let rest = std::str::from_utf8(&self.bytes[self.pos..])
                        .map_err(|_| CoreError::Config("invalid UTF-8 in JSON string"))?;
                    let ch = rest
                        .chars()
                        .next()
                        .ok_or(CoreError::Config("unexpected end of JSON string"))?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(CoreError::Config("unterminated JSON string"))
    }

    fn parse_number(&mut self) -> CoreResult<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let int_start = self.pos;
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.pos == int_start {
            return Err(CoreError::Config("invalid JSON number"));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(CoreError::Config("invalid fractional JSON number"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(CoreError::Config("invalid exponent in JSON number"));
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| CoreError::Config("invalid UTF-8 in JSON number"))?;
        Ok(JsonValue::Number(raw.to_string()))
    }
}

fn parse_architecture(obj: &BTreeMap<String, JsonValue>) -> CoreResult<String> {
    if let Some(arr) = obj.get("architectures").and_then(JsonValue::as_array) {
        for item in arr {
            if let Some(name) = item.as_str() {
                if name == DFLASH2_ARCHITECTURE {
                    return Ok(name.to_string());
                }
            }
        }
        if let Some(first) = arr.first().and_then(JsonValue::as_str) {
            return Ok(first.to_string());
        }
    }
    if let Some(single) = obj.get("architecture").and_then(JsonValue::as_str) {
        return Ok(single.to_string());
    }
    Err(CoreError::Config(
        "DFlash2 config.json missing required `architectures` or `architecture` field",
    ))
}

fn req_usize(obj: &BTreeMap<String, JsonValue>, key: &str) -> CoreResult<usize> {
    obj.get(key)
        .and_then(JsonValue::as_usize)
        .ok_or(CoreError::Config(
            "DFlash2 config.json missing or invalid unsigned integer field",
        ))
}

fn req_u32(obj: &BTreeMap<String, JsonValue>, key: &str) -> CoreResult<u32> {
    obj.get(key)
        .and_then(JsonValue::as_u32)
        .ok_or(CoreError::Config(
            "DFlash2 config.json missing or invalid u32 token id field",
        ))
}

fn req_bool(obj: &BTreeMap<String, JsonValue>, key: &str) -> CoreResult<bool> {
    obj.get(key)
        .and_then(JsonValue::as_bool)
        .ok_or(CoreError::Config(
            "DFlash2 config.json missing or invalid boolean field",
        ))
}

fn opt_eos_token_id(obj: &BTreeMap<String, JsonValue>) -> CoreResult<Option<u32>> {
    match obj.get("eos_token_id") {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => {
            if let Some(id) = v.as_u32() {
                return Ok(Some(id));
            }
            if let Some(arr) = v.as_array() {
                if let Some(first) = arr.first().and_then(JsonValue::as_u32) {
                    return Ok(Some(first));
                }
            }
            Err(CoreError::Config(
                "DFlash2 config.json has invalid `eos_token_id` field",
            ))
        }
    }
}

fn req_usize_array(obj: &BTreeMap<String, JsonValue>, key: &str) -> CoreResult<Vec<usize>> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or(CoreError::Config(
            "DFlash2 config.json missing or invalid integer array field",
        ))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let v = item.as_usize().ok_or(CoreError::Config(
            "DFlash2 config.json integer array contains non-integer element",
        ))?;
        out.push(v);
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_decode_core::SamplingParams;

    const REAL_DFLASH2_CONFIG_JSON: &str = r#"{
  "architectures": [
    "DFlash2DraftModel"
  ],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": null,
  "is_causal": false,
  "dflash_config": {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "mask_token_id": 248070,
    "selector_rank": 256,
    "selector_top_k": 16,
    "target_layer_ids": [
      5,
      19,
      33,
      47,
      61
    ]
  },
  "dtype": "bfloat16",
  "eos_token_id": 248044,
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 5120,
  "initializer_range": 0.02,
  "intermediate_size": 17408,
  "max_position_embeddings": 262144,
  "model_type": "qwen3",
  "num_attention_heads": 32,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "num_target_layers": 64,
  "pad_token_id": 248044,
  "rms_norm_eps": 1e-06,
  "tie_word_embeddings": false,
  "vocab_size": 248320
}"#;

    #[test]
    fn parses_real_dflash2_config_schema_and_builds_exact_layer_tap_spec() {
        let spec =
            DFlash2DraftSpec::from_config_json_bytes(REAL_DFLASH2_CONFIG_JSON.as_bytes()).unwrap();

        assert_eq!(spec.architecture, "DFlash2DraftModel");
        assert_eq!(spec.hidden_size, 5120);
        assert_eq!(spec.num_hidden_layers, 5);
        assert_eq!(spec.num_target_layers, 64);
        assert_eq!(spec.num_attention_heads, 32);
        assert_eq!(spec.num_key_value_heads, 8);
        assert_eq!(spec.head_dim, 128);
        assert_eq!(spec.intermediate_size, 17408);
        assert_eq!(spec.vocab_size, 248_320);
        assert!(!spec.is_causal);
        assert_eq!(spec.eos_token_id, Some(248_044));
        assert_eq!(spec.block_size, 8);
        assert_eq!(spec.conv_group_size, 16);
        assert_eq!(spec.conv_kernel_size, 2);
        assert_eq!(spec.mask_token_id, 248_070);
        assert_eq!(spec.selector_rank, 256);
        assert_eq!(spec.selector_top_k, 16);
        assert_eq!(spec.target_layer_ids, vec![5, 19, 33, 47, 61]);

        let tap_spec = spec.required_layer_tap_spec(65_536);
        assert!(!tap_spec.capture_final_norm);
        assert_eq!(tap_spec.capture_layers, vec![5, 19, 33, 47, 61]);
        assert_eq!(tap_spec.max_capture_floats, 65_536);

        spec.validate_against_target(248_320, 64).unwrap();
        assert!(spec.validate_against_target(151_936, 64).is_err());
        assert!(spec.validate_against_target(248_320, 60).is_err());
    }

    #[test]
    fn loads_real_on_disk_dflash2_checkpoint_when_present() {
        let Ok(raw_dir) = std::env::var("TV_TEST_DFLASH2_DIR") else {
            return;
        };
        let dir = Path::new(&raw_dir);
        if !dir.exists() {
            return;
        }
        let spec = DFlash2DraftSpec::load_from_directory(dir).unwrap();
        assert_eq!(spec.architecture, "DFlash2DraftModel");
        assert_eq!(spec.block_size, 8);
        assert_eq!(spec.target_layer_ids, vec![5, 19, 33, 47, 61]);
        assert_eq!(spec.mask_token_id, 248_070);
        assert_eq!(spec.vocab_size, 248_320);
        assert_eq!(spec.num_target_layers, 64);
    }

    #[test]
    fn parallel_drafter_produces_exact_block_size_and_enforces_greedy_lock() {
        let spec = DFlash2DraftSpec {
            architecture: DFLASH2_ARCHITECTURE.to_string(),
            hidden_size: 32,
            num_hidden_layers: 2,
            num_target_layers: 8,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            intermediate_size: 64,
            vocab_size: 128,
            is_causal: false,
            eos_token_id: Some(127),
            block_size: 8,
            conv_group_size: 4,
            conv_kernel_size: 2,
            mask_token_id: 126,
            selector_rank: 16,
            selector_top_k: 4,
            target_layer_ids: vec![1, 4, 7],
        };
        let drafter = DFlash2ParallelDrafter::new(spec).unwrap();

        let mut taps = HiddenTapBuffer::default();
        taps.layer_activations.insert(1, vec![0.25; 32]);
        taps.layer_activations.insert(4, vec![-0.15; 32]);
        taps.layer_activations.insert(7, vec![0.40; 32]);

        let prop = drafter
            .propose_parallel_block(TokenId(5), &taps, 8)
            .unwrap();
        assert_eq!(prop.draft_tokens.len(), 8);
        assert_eq!(prop.draft_raw_logits.len(), 8);
        assert!(!prop.has_exact_conditional_q);
        for logits in &prop.draft_raw_logits {
            assert_eq!(logits.len(), 128);
        }

        // Greedy verification passes, stochastic verification is strictly rejected.
        let greedy = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        prop.validate_verification_mode(&greedy).unwrap();

        let stochastic = SamplingParams {
            temperature: 0.7,
            ..SamplingParams::default()
        };
        assert!(prop.validate_verification_mode(&stochastic).is_err());

        // Missing tap layer is rejected cleanly.
        let mut incomplete_taps = taps;
        incomplete_taps.layer_activations.remove(&4);
        assert!(
            drafter
                .propose_parallel_block(TokenId(5), &incomplete_taps, 8)
                .is_err()
        );
    }
}

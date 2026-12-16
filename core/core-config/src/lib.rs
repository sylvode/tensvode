//! `tensvode-core-config` — Hierarchical TOML/JSON/env configuration parsing and static range validation.

pub mod document;
pub use document::{DocValue, parse_json_doc, parse_manifest_doc, parse_toml_doc, write_json_str};

use std::collections::BTreeMap;
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ByteSize;

/// Strongly typed scalar configuration value stored in `LayeredConfig`.
#[derive(Clone, Debug, PartialEq)]
pub enum ConfigValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

impl ConfigValue {
    pub fn as_bool(&self) -> CoreResult<bool> {
        match self {
            Self::Bool(b) => Ok(*b),
            Self::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" => Ok(true),
                "false" | "0" | "no" => Ok(false),
                _ => Err(CoreError::Config("expected boolean configuration value")),
            },
            _ => Err(CoreError::Config("expected boolean configuration value")),
        }
    }

    pub fn as_i64(&self) -> CoreResult<i64> {
        match self {
            Self::Int(v) => Ok(*v),
            Self::Str(s) => s
                .trim()
                .parse::<i64>()
                .map_err(|_| CoreError::Config("invalid integer string in configuration")),
            _ => Err(CoreError::Config("expected integer configuration value")),
        }
    }

    pub fn as_f64(&self) -> CoreResult<f64> {
        match self {
            Self::Float(v) => Ok(*v),
            Self::Int(v) => Ok(*v as f64),
            Self::Str(s) => s
                .trim()
                .parse::<f64>()
                .map_err(|_| CoreError::Config("invalid float string in configuration")),
            _ => Err(CoreError::Config("expected float configuration value")),
        }
    }

    pub fn as_str(&self) -> CoreResult<&str> {
        match self {
            Self::Str(s) => Ok(s.as_str()),
            _ => Err(CoreError::Config("expected string configuration value")),
        }
    }
}

/// Precedence-ordered configuration store (`Defaults < TOML/JSON < Environment`).
#[derive(Clone, Debug, Default)]
pub struct LayeredConfig {
    entries: BTreeMap<String, ConfigValue>,
}

impl LayeredConfig {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key: impl Into<String>, value: ConfigValue) {
        self.entries.insert(key.into(), value);
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&ConfigValue> {
        self.entries.get(key)
    }

    /// Parses a minimal strict subset of TOML (`[section]` headers, `#` comments, strings, ints, floats, booleans).
    pub fn merge_toml_str(&mut self, text: &str) -> CoreResult<()> {
        let mut current_section = String::new();
        for raw_line in text.lines() {
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                let sec = line[1..line.len() - 1].trim();
                if sec.is_empty() || sec.contains('[') || sec.contains(']') {
                    return Err(CoreError::Config("malformed TOML section header"));
                }
                current_section = sec.to_string();
                continue;
            }
            let Some((raw_k, raw_v)) = line.split_once('=') else {
                return Err(CoreError::Config("malformed TOML key = value assignment"));
            };
            let key_part = raw_k.trim();
            if key_part.is_empty() {
                return Err(CoreError::Config("empty TOML key"));
            }
            let full_key = if current_section.is_empty() {
                key_part.to_string()
            } else {
                format!("{current_section}.{key_part}")
            };
            let parsed = parse_scalar_literal(raw_v.trim())?;
            self.entries.insert(full_key, parsed);
        }
        Ok(())
    }

    /// Parses a flat JSON object (`{"key": literal,...}`) into dotted keys.
    pub fn merge_flat_json_str(&mut self, text: &str) -> CoreResult<()> {
        let trimmed = text.trim();
        if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
            return Err(CoreError::Config("expected JSON object delimited by `{}`"));
        }
        let body = trimmed[1..trimmed.len() - 1].trim();
        if body.is_empty() {
            return Ok(());
        }
        for pair in split_top_level_commas(body)? {
            let pair = pair.trim();
            if pair.is_empty() {
                continue;
            }
            let Some((raw_k, raw_v)) = pair.split_once(':') else {
                return Err(CoreError::Config("expected `:` in JSON object entry"));
            };
            let k = raw_k.trim();
            if !k.starts_with('"') || !k.ends_with('"') || k.len() < 3 {
                return Err(CoreError::Config(
                    "JSON key must be a non-empty quoted string",
                ));
            }
            let key = &k[1..k.len() - 1];
            let val = parse_scalar_literal(raw_v.trim())?;
            self.entries.insert(key.to_string(), val);
        }
        Ok(())
    }

    /// Overlays environment variables matching `prefix` (e.g. `TV_ENGINE__MAX_HOST_BYTES` -> `engine.max_host_bytes`).
    pub fn merge_env_iter<'a, I>(&mut self, prefix: &str, vars: I) -> CoreResult<()>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        for (k, v) in vars {
            if let Some(rest) = k.strip_prefix(prefix) {
                let normalized = rest.to_ascii_lowercase().replace("__", ".");
                if normalized.is_empty() {
                    continue;
                }
                let parsed = parse_env_literal(v);
                self.entries.insert(normalized, parsed);
            }
        }
        Ok(())
    }

    /// Reads an integer key with checked inclusive `[min, max]` bounds.
    pub fn get_usize_in_range(
        &self,
        key: &str,
        default: usize,
        min: usize,
        max: usize,
    ) -> CoreResult<usize> {
        let val = match self.entries.get(key) {
            Some(cv) => {
                let raw = cv.as_i64()?;
                usize::try_from(raw)
                    .map_err(|_| CoreError::Config("negative value for unsigned config field"))?
            }
            None => default,
        };
        if val < min || val > max {
            return Err(CoreError::Config(
                "configuration integer outside permitted static range",
            ));
        }
        Ok(val)
    }

    /// Reads a floating-point key with finite inclusive `[min, max]` bounds.
    pub fn get_f64_in_range(&self, key: &str, default: f64, min: f64, max: f64) -> CoreResult<f64> {
        let val = match self.entries.get(key) {
            Some(cv) => cv.as_f64()?,
            None => default,
        };
        if !val.is_finite() || val < min || val > max {
            return Err(CoreError::Config(
                "configuration float non-finite or outside permitted range",
            ));
        }
        Ok(val)
    }

    pub fn get_bool(&self, key: &str, default: bool) -> CoreResult<bool> {
        match self.entries.get(key) {
            Some(cv) => cv.as_bool(),
            None => Ok(default),
        }
    }

    pub fn get_dtype(&self, key: &str, default: DType) -> CoreResult<DType> {
        match self.entries.get(key) {
            Some(cv) => {
                let s = cv.as_str()?.trim().to_ascii_uppercase();
                match s.as_str() {
                    "FP32" | "F32" => Ok(DType::FP32),
                    "FP16" | "F16" => Ok(DType::FP16),
                    "BF16" => Ok(DType::BF16),
                    "FP8E4M3" | "F8_E4M3" => Ok(DType::FP8E4M3),
                    "FP8E5M2" | "F8_E5M2" => Ok(DType::FP8E5M2),
                    "FP8E8M0" | "F8_E8M0" | "UE8M0" => Ok(DType::FP8E8M0),
                    "INT8" | "I8" => Ok(DType::INT8),
                    "INT32" | "I32" => Ok(DType::INT32),
                    _ => Err(CoreError::Config("unknown compute_dtype string")),
                }
            }
            None => Ok(default),
        }
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_quotes = !in_quotes;
        } else if bytes[i] == b'#' && !in_quotes {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn split_top_level_commas(body: &str) -> CoreResult<Vec<&str>> {
    let mut out = Vec::new();
    let mut in_quotes = false;
    let mut start = 0;
    let bytes = body.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_quotes = !in_quotes;
        } else if bytes[i] == b',' && !in_quotes {
            out.push(&body[start..i]);
            start = i + 1;
        }
        i += 1;
    }
    if in_quotes {
        return Err(CoreError::Config(
            "unterminated string literal in JSON config",
        ));
    }
    out.push(&body[start..]);
    Ok(out)
}

fn parse_scalar_literal(lit: &str) -> CoreResult<ConfigValue> {
    if lit == "true" {
        return Ok(ConfigValue::Bool(true));
    }
    if lit == "false" {
        return Ok(ConfigValue::Bool(false));
    }
    if lit.starts_with('"') && lit.ends_with('"') && lit.len() >= 2 {
        return Ok(ConfigValue::Str(
            lit[1..lit.len() - 1].replace("\\\"", "\""),
        ));
    }
    let clean_num = lit.replace('_', "");
    if let Ok(iv) = clean_num.parse::<i64>() {
        return Ok(ConfigValue::Int(iv));
    }
    if let Ok(fv) = clean_num.parse::<f64>() {
        if fv.is_finite() {
            return Ok(ConfigValue::Float(fv));
        }
    }
    Err(CoreError::Config(
        "unsupported or malformed configuration scalar literal",
    ))
}

fn parse_env_literal(val: &str) -> ConfigValue {
    let trimmed = val.trim();
    if trimmed.eq_ignore_ascii_case("true") {
        return ConfigValue::Bool(true);
    }
    if trimmed.eq_ignore_ascii_case("false") {
        return ConfigValue::Bool(false);
    }
    if let Ok(iv) = trimmed.parse::<i64>() {
        return ConfigValue::Int(iv);
    }
    if let Ok(fv) = trimmed.parse::<f64>() {
        if fv.is_finite() {
            return ConfigValue::Float(fv);
        }
    }
    ConfigValue::Str(trimmed.to_string())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineResourceBudget {
    pub max_host_bytes: ByteSize,
    pub max_device_bytes: ByteSize,
    pub kv_page_tokens: usize,
    pub max_concurrent_sequences: usize,
    pub compute_dtype: DType,
    pub require_signed_artifacts: bool,
}

impl EngineResourceBudget {
    pub fn validate(&self) -> CoreResult<()> {
        if self.max_host_bytes.0 == 0 || self.max_device_bytes.0 == 0 {
            return Err(CoreError::Config(
                "memory budgets must be strictly positive",
            ));
        }
        if self.kv_page_tokens == 0 || !self.kv_page_tokens.is_power_of_two() {
            return Err(CoreError::Config(
                "kv_page_tokens must be a positive power of two",
            ));
        }
        if self.max_concurrent_sequences == 0 {
            return Err(CoreError::Config("max_concurrent_sequences must be >= 1"));
        }
        Ok(())
    }

    pub fn from_layered(cfg: &LayeredConfig) -> CoreResult<Self> {
        let host_mb = cfg.get_usize_in_range("budget.max_host_mb", 512, 1, 1_048_576)?;
        let dev_mb = cfg.get_usize_in_range("budget.max_device_mb", 512, 1, 1_048_576)?;
        let kv_page_tokens = cfg.get_usize_in_range("budget.kv_page_tokens", 16, 1, 4096)?;
        let max_concurrent_sequences =
            cfg.get_usize_in_range("budget.max_concurrent_sequences", 64, 1, 65_536)?;
        let compute_dtype = cfg.get_dtype("budget.compute_dtype", DType::FP32)?;
        let require_signed_artifacts = cfg.get_bool("budget.require_signed_artifacts", true)?;

        let max_host_bytes = ByteSize(
            host_mb
                .checked_mul(1024 * 1024)
                .ok_or(CoreError::Config("max_host_mb byte overflow"))?,
        );
        let max_device_bytes = ByteSize(
            dev_mb
                .checked_mul(1024 * 1024)
                .ok_or(CoreError::Config("max_device_mb byte overflow"))?,
        );
        let budget = Self {
            max_host_bytes,
            max_device_bytes,
            kv_page_tokens,
            max_concurrent_sequences,
            compute_dtype,
            require_signed_artifacts,
        };
        budget.validate()?;
        Ok(budget)
    }
}

impl Default for EngineResourceBudget {
    fn default() -> Self {
        Self {
            max_host_bytes: ByteSize(512 * 1024 * 1024),
            max_device_bytes: ByteSize(512 * 1024 * 1024),
            kv_page_tokens: 16,
            max_concurrent_sequences: 64,
            compute_dtype: DType::FP32,
            require_signed_artifacts: true,
        }
    }
}

/// Complete engine runtime configuration combining resource budgets, execution threads, and speculative limits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineRuntimeConfig {
    pub budget: EngineResourceBudget,
    pub max_context_tokens: usize,
    pub prefill_chunk_tokens: usize,
    pub max_speculative_k: usize,
    pub compute_threads: usize,
    pub strict_deterministic: bool,
}

impl EngineRuntimeConfig {
    pub fn from_layered(cfg: &LayeredConfig) -> CoreResult<Self> {
        let budget = EngineResourceBudget::from_layered(cfg)?;
        let max_context_tokens =
            cfg.get_usize_in_range("runtime.max_context_tokens", 8192, 8, 1_048_576)?;
        let prefill_chunk_tokens =
            cfg.get_usize_in_range("runtime.prefill_chunk_tokens", 512, 1, max_context_tokens)?;
        let max_speculative_k = cfg.get_usize_in_range("runtime.max_speculative_k", 4, 0, 32)?;
        let compute_threads = cfg.get_usize_in_range("runtime.compute_threads", 2, 1, 1024)?;
        let strict_deterministic = cfg.get_bool("runtime.strict_deterministic", false)?;
        Ok(Self {
            budget,
            max_context_tokens,
            prefill_chunk_tokens,
            max_speculative_k,
            compute_threads,
            strict_deterministic,
        })
    }
}

impl Default for EngineRuntimeConfig {
    fn default() -> Self {
        Self {
            budget: EngineResourceBudget::default(),
            max_context_tokens: 8192,
            prefill_chunk_tokens: 512,
            max_speculative_k: 4,
            compute_threads: 2,
            strict_deterministic: false,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn layered_toml_json_and_env_override_order_and_range_validation() {
        let mut cfg = LayeredConfig::new();
        cfg.merge_toml_str(
            r#"
            # Base engine budget
            [budget]
            max_host_mb = 1024
            kv_page_tokens = 16
            compute_dtype = "FP16"
            [runtime]
            max_context_tokens = 4096
            max_speculative_k = 3
            "#,
        )
        .unwrap();
        cfg.merge_flat_json_str(r#"{"budget.kv_page_tokens": 32, "runtime.compute_threads": 4}"#)
            .unwrap();
        cfg.merge_env_iter(
            "TV_",
            [
                ("TV_BUDGET__COMPUTE_DTYPE", "BF16"),
                ("TV_RUNTIME__STRICT_DETERMINISTIC", "true"),
            ],
        )
        .unwrap();

        let rt = EngineRuntimeConfig::from_layered(&cfg).unwrap();
        assert_eq!(rt.budget.max_host_bytes, ByteSize(1024 * 1024 * 1024));
        assert_eq!(rt.budget.kv_page_tokens, 32);
        assert_eq!(rt.budget.compute_dtype, DType::BF16);
        assert_eq!(rt.compute_threads, 4);
        assert!(rt.strict_deterministic);

        let mut bad = cfg.clone();
        bad.insert("budget.kv_page_tokens", ConfigValue::Int(15)); // non-power-of-two
        assert!(matches!(
            EngineRuntimeConfig::from_layered(&bad),
            Err(CoreError::Config(_))
        ));
    }
}

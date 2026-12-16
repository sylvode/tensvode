//! Canonical JSON serialization codecs for 64-bit integers exceeding IEEE-754 binary64
//! exact integer precision (`±(2^53 - 1)`), preventing silent truncation of `sign_seed`
//! and Engram 64-bit odd multipliers (§4, §7.1).

use serde::de::{Deserializer, Visitor};
use serde::ser::Serializer;
use std::fmt;
use tensvode_quant_core::{CoreError, CoreResult, QuantErrorCode};

/// Largest unsigned integer representable without precision loss in IEEE-754 binary64 (`2^53 - 1`).
pub const MAX_SAFE_JSON_U64: u64 = (1_u64 << 53) - 1;
/// Largest positive signed integer representable without precision loss in IEEE-754 binary64 (`2^53 - 1`).
pub const MAX_SAFE_JSON_I64: i64 = (1_i64 << 53) - 1;
/// Smallest negative signed integer representable without precision loss in IEEE-754 binary64 (`-(2^53 - 1)`).
pub const MIN_SAFE_JSON_I64: i64 = -MAX_SAFE_JSON_I64;

/// Parses a strict canonical unsigned base-10 integer string (no sign, whitespace, or leading zeros).
pub fn parse_canonical_u64_dec(s: &str) -> CoreResult<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) || (s.len() > 1 && s.starts_with('0'))
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "parse_canonical_u64_dec",
            format!("invalid canonical unsigned decimal string `{s}`"),
        ));
    }
    s.parse::<u64>().map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "parse_canonical_u64_dec",
            format!("u64 decimal parse failed for `{s}`: {err}"),
        )
    })
}

/// Parses a strict canonical signed base-10 integer string (no `+`, no `-0`, no leading zeros).
pub fn parse_canonical_i64_dec(s: &str) -> CoreResult<i64> {
    if s.is_empty() || s == "-0" {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "parse_canonical_i64_dec",
            format!("invalid canonical signed decimal string `{s}`"),
        ));
    }
    let digits = s.strip_prefix('-').unwrap_or(s);
    if digits.is_empty()
        || !digits.bytes().all(|b| b.is_ascii_digit())
        || (digits.len() > 1 && digits.starts_with('0'))
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "parse_canonical_i64_dec",
            format!("invalid canonical signed decimal string `{s}`"),
        ));
    }
    s.parse::<i64>().map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "parse_canonical_i64_dec",
            format!("i64 decimal parse failed for `{s}`: {err}"),
        )
    })
}

/// Encodes a `u64` into JSON safely: values `<= 2^53 - 1` as JSON numbers, values `> 2^53 - 1`
/// as canonical decimal strings to prevent IEEE-754 double truncation (§4).
#[must_use]
pub fn encode_u64_json_safe(value: u64) -> serde_json::Value {
    if value <= MAX_SAFE_JSON_U64 {
        serde_json::Value::Number(serde_json::Number::from(value))
    } else {
        serde_json::Value::String(value.to_string())
    }
}

/// Decodes a `u64` from JSON safely, rejecting raw JSON numbers `> 2^53 - 1`, negatives, and floats.
pub fn decode_u64_json_safe(value: &serde_json::Value) -> CoreResult<u64> {
    match value {
        serde_json::Value::String(s) => parse_canonical_u64_dec(s),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                if u <= MAX_SAFE_JSON_U64 {
                    Ok(u)
                } else {
                    Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "decode_u64_json_safe",
                        format!(
                            "raw JSON integer {u} exceeds 2^53-1 and must be encoded as decimal string"
                        ),
                    ))
                }
            } else {
                Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "decode_u64_json_safe",
                    format!("expected unsigned safe integer or decimal string, got `{n}`"),
                ))
            }
        }
        other => Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_u64_json_safe",
            format!("expected unsigned integer or decimal string, got `{other}`"),
        )),
    }
}

/// Encodes an `i64` into JSON safely: values within `±(2^53 - 1)` as JSON numbers,
/// values outside that exact IEEE-754 range as canonical decimal strings (§4).
#[must_use]
pub fn encode_i64_json_safe(value: i64) -> serde_json::Value {
    if (MIN_SAFE_JSON_I64..=MAX_SAFE_JSON_I64).contains(&value) {
        serde_json::Value::Number(serde_json::Number::from(value))
    } else {
        serde_json::Value::String(value.to_string())
    }
}

/// Decodes an `i64` from JSON safely, rejecting raw JSON numbers outside `±(2^53 - 1)` and floats.
pub fn decode_i64_json_safe(value: &serde_json::Value) -> CoreResult<i64> {
    match value {
        serde_json::Value::String(s) => parse_canonical_i64_dec(s),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                if (MIN_SAFE_JSON_I64..=MAX_SAFE_JSON_I64).contains(&i) {
                    Ok(i)
                } else {
                    Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "decode_i64_json_safe",
                        format!(
                            "raw JSON integer {i} exceeds safe IEEE-754 range ±(2^53-1) and must be encoded as decimal string"
                        ),
                    ))
                }
            } else {
                Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "decode_i64_json_safe",
                    format!("expected signed safe integer or decimal string, got `{n}`"),
                ))
            }
        }
        other => Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_i64_json_safe",
            format!("expected signed integer or decimal string, got `{other}`"),
        )),
    }
}

/// Serde helper serializing `u64` as a canonical decimal string in JSON and rejecting
/// unsafe raw JSON integers `> 2^53 - 1` during deserialization (§4).
pub mod u64_as_dec_string {
    use super::*;

    pub fn serialize<S: Serializer>(value: &u64, serializer: S) -> Result<S::Ok, S::Error> {
        if serializer.is_human_readable() {
            serializer.serialize_str(&value.to_string())
        } else {
            serializer.serialize_u64(*value)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
        if !deserializer.is_human_readable() {
            return serde::Deserialize::deserialize(deserializer);
        }
        struct U64DecVisitor;

        impl<'de> Visitor<'de> for U64DecVisitor {
            type Value = u64;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a canonical unsigned decimal string or safe JSON integer <= 2^53-1")
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                parse_canonical_u64_dec(v).map_err(E::custom)
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                if v <= MAX_SAFE_JSON_U64 {
                    Ok(v)
                } else {
                    Err(E::custom(format!(
                        "raw JSON u64 {v} > 2^53-1 must be serialized as a decimal string"
                    )))
                }
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                if v < 0 {
                    return Err(E::custom(format!("negative integer {v} invalid for u64")));
                }
                self.visit_u64(v as u64)
            }
        }

        deserializer.deserialize_any(U64DecVisitor)
    }
}

/// Serde helper serializing `i64` as a canonical decimal string in JSON and rejecting
/// unsafe raw JSON integers outside `±(2^53 - 1)` during deserialization (§4).
pub mod i64_as_dec_string {
    use super::*;

    pub fn serialize<S: Serializer>(value: &i64, serializer: S) -> Result<S::Ok, S::Error> {
        if serializer.is_human_readable() {
            serializer.serialize_str(&value.to_string())
        } else {
            serializer.serialize_i64(*value)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<i64, D::Error> {
        if !deserializer.is_human_readable() {
            return serde::Deserialize::deserialize(deserializer);
        }
        struct I64DecVisitor;

        impl<'de> Visitor<'de> for I64DecVisitor {
            type Value = i64;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a canonical signed decimal string or safe JSON integer in ±(2^53-1)")
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                parse_canonical_i64_dec(v).map_err(E::custom)
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                if (MIN_SAFE_JSON_I64..=MAX_SAFE_JSON_I64).contains(&v) {
                    Ok(v)
                } else {
                    Err(E::custom(format!(
                        "raw JSON i64 {v} outside ±(2^53-1) must be serialized as a decimal string"
                    )))
                }
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                if v <= MAX_SAFE_JSON_U64 {
                    Ok(v as i64)
                } else {
                    Err(E::custom(format!(
                        "raw JSON u64 {v} > 2^53-1 must be serialized as a decimal string"
                    )))
                }
            }
        }

        deserializer.deserialize_any(I64DecVisitor)
    }
}

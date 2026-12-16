//! Strict duplicate-key-rejecting JSON pre-parser and fixed-width hex codecs for
//! `TVQPACK` v1.0 root manifests (§7.1).

use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ir::MAX_SAFE_JSON_U64;

use crate::manifest::{TVQPACK_MAGIC, TVQPACK_MAJOR_VERSION};

/// Strict JSON AST node forbidding duplicate object keys, floats, negatives, and `> 2^53 - 1` ints.
#[derive(Debug)]
pub(crate) enum StrictJson {
    Null,
    Bool,
    U64(u64),
    Str(String),
    Array(Vec<StrictJson>),
    Object(BTreeMap<String, StrictJson>),
}

struct StrictJsonSeed;

impl<'de> DeserializeSeed<'de> for StrictJsonSeed {
    type Value = StrictJson;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(StrictJsonVisitor)
    }
}

struct StrictJsonVisitor;

impl<'de> Visitor<'de> for StrictJsonVisitor {
    type Value = StrictJson;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(
            "a strict JSON value without duplicate keys, floats, negatives, or >2^53-1 ints",
        )
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(StrictJson::Null)
    }

    fn visit_bool<E: serde::de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(StrictJson::Bool)
    }

    fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
        if v > MAX_SAFE_JSON_U64 {
            return Err(E::custom(format!(
                "JSON integer {v} exceeds IEEE-754 safe precision 2^53-1"
            )));
        }
        Ok(StrictJson::U64(v))
    }

    fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
        if v < 0 {
            return Err(E::custom(format!(
                "negative integer {v} is forbidden in TVQPACK manifest"
            )));
        }
        self.visit_u64(v as u64)
    }

    fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
        Err(E::custom(format!(
            "floating-point number {v} is forbidden in TVQPACK manifest"
        )))
    }

    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(StrictJson::Str(v.to_owned()))
    }

    fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(StrictJson::Str(v))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut items = Vec::new();
        while let Some(elem) = seq.next_element_seed(StrictJsonSeed)? {
            items.push(elem);
        }
        Ok(StrictJson::Array(items))
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        let mut obj = BTreeMap::new();
        while let Some(key) = map.next_key::<String>()? {
            let val = map.next_value_seed(StrictJsonSeed)?;
            if obj.insert(key.clone(), val).is_some() {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON key `{key}` in TVQPACK manifest"
                )));
            }
        }
        Ok(StrictJson::Object(obj))
    }
}

/// Parses raw manifest JSON bytes while rejecting duplicate keys, floats, negatives,
/// integers `> 2^53 - 1`, and trailing bytes.
pub(crate) fn parse_strict_manifest_json(
    raw_json: &[u8],
) -> CoreResult<BTreeMap<String, StrictJson>> {
    let mut de = serde_json::Deserializer::from_slice(raw_json);
    let val = StrictJsonSeed.deserialize(&mut de).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_manifest",
            format!("strict JSON validation failed: {err}"),
        )
    })?;
    de.end().map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_manifest",
            format!("trailing data after JSON root object: {err}"),
        )
    })?;
    match val {
        StrictJson::Object(map) => Ok(map),
        _ => Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_manifest",
            "root manifest JSON must be an object",
        )),
    }
}

/// Checks `magic`, `major`, and `required_capabilities` before strict struct deserialization so
/// future major versions or unknown capabilities always report `UnknownFormat` (exit 50).
pub(crate) fn check_manifest_header_gates(
    root: &BTreeMap<String, StrictJson>,
    supported_caps: &BTreeSet<String>,
) -> CoreResult<()> {
    match root.get("magic") {
        Some(StrictJson::Str(m)) if m == TVQPACK_MAGIC => {}
        _ => {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "validate_manifest",
                "missing or invalid TVQPACK magic",
            ));
        }
    }
    match root.get("major") {
        Some(StrictJson::U64(v)) if *v == u64::from(TVQPACK_MAJOR_VERSION) => {}
        Some(StrictJson::U64(v)) => {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "validate_manifest",
                format!("unsupported TVQPACK major version {v}"),
            ));
        }
        _ => {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "validate_manifest",
                "missing or invalid TVQPACK major version",
            ));
        }
    }
    if let Some(StrictJson::Array(caps)) = root.get("required_capabilities") {
        for item in caps {
            if let StrictJson::Str(cap) = item
                && !supported_caps.contains(cap.as_str())
            {
                return Err(CoreError::quant(
                    QuantErrorCode::UnknownFormat,
                    "validate_manifest",
                    format!("unsupported required capability `{cap}`"),
                ));
            }
        }
    }
    Ok(())
}

/// Encodes arbitrary bytes into canonical lowercase hex.
pub(crate) fn bytes_to_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0f)] as char);
    }
    out
}

/// Decodes a fixed-width hex string into `[u8; N]`.
pub(crate) fn hex_to_fixed_bytes<const N: usize>(s: &str) -> Result<[u8; N], ()> {
    let raw = s.as_bytes();
    if raw.len() != N * 2 {
        return Err(());
    }
    let mut out = [0_u8; N];
    for (idx, dst) in out.iter_mut().enumerate() {
        let hi = decode_nibble(raw[idx * 2])?;
        let lo = decode_nibble(raw[idx * 2 + 1])?;
        *dst = (hi << 4) | lo;
    }
    Ok(out)
}

fn decode_nibble(b: u8) -> Result<u8, ()> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(()),
    }
}

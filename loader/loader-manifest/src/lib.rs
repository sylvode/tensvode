//! `tensvode-loader-manifest` — Bounded `tv-manifest.json` parser, detached Ed25519 signature
//! representation, and cryptographic digest utilities.

pub mod ed25519;
pub mod sha2;

use tensvode_core_error::{CoreError, CoreResult};

pub const MAX_MANIFEST_BYTES: usize = 1024 * 1024; // 1 MiB strict ceiling

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardDigestEntry {
    pub filename: String,
    pub byte_len: usize,
    pub sha256_hex: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArtifactManifest {
    pub schema_version: u32,
    pub model_family: String,
    pub key_id: String,
    pub embedding_space_id: String,
    pub classify_temperature: f32,
    pub anomaly_threshold: f32,
    pub tokenizer_sha256_hex: String,
    pub shards: Vec<ShardDigestEntry>,
}

#[must_use]
pub fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

pub fn hex_decode_exact<const N: usize>(hex: &str) -> CoreResult<[u8; N]> {
    let trimmed = hex.trim();
    if trimmed.len() != N * 2 {
        return Err(CoreError::ArtifactVerify(
            "unexpected hex digest/signature length",
        ));
    }
    let mut out = [0_u8; N];
    let bytes = trimmed.as_bytes();
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = decode_nibble(bytes[2 * i])?;
        let lo = decode_nibble(bytes[2 * i + 1])?;
        *slot = (hi << 4) | lo;
    }
    Ok(out)
}

fn decode_nibble(b: u8) -> CoreResult<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(CoreError::ArtifactVerify("invalid hex character")),
    }
}

impl ArtifactManifest {
    /// Deterministic canonical serialization signed by detached `tv-manifest.json.sig`.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut shards_json = String::new();
        for (idx, sh) in self.shards.iter().enumerate() {
            if idx > 0 {
                shards_json.push(',');
            }
            shards_json.push_str(&format!(
                r#"{{"filename":"{}","byte_len":{},"sha256":"{}"}}"#,
                sh.filename, sh.byte_len, sh.sha256_hex
            ));
        }
        format!(
            r#"{{"schema_version":{},"model_family":"{}","key_id":"{}","embedding_space_id":"{}","classify_temperature":{:.6},"anomaly_threshold":{:.6},"tokenizer_sha256":"{}","shards":[{}]}}"#,
            self.schema_version,
            self.model_family,
            self.key_id,
            self.embedding_space_id,
            self.classify_temperature,
            self.anomaly_threshold,
            self.tokenizer_sha256_hex,
            shards_json
        )
    }

    pub fn parse_bounded(raw_bytes: &[u8]) -> CoreResult<Self> {
        if raw_bytes.is_empty() || raw_bytes.len() > MAX_MANIFEST_BYTES {
            return Err(CoreError::ArtifactVerify(
                "manifest empty or exceeds 1 MiB ceiling",
            ));
        }
        let text = std::str::from_utf8(raw_bytes)
            .map_err(|_| CoreError::ArtifactCorrupted("manifest is not valid UTF-8"))?;
        let schema_version = extract_u32(text, "schema_version")?;
        if schema_version != 1 {
            return Err(CoreError::ArtifactVerify(
                "unsupported manifest schema_version",
            ));
        }
        let model_family = extract_str(text, "model_family")?;
        let key_id = extract_str(text, "key_id")?;
        let embedding_space_id = extract_str(text, "embedding_space_id")?;
        let classify_temperature = extract_f32(text, "classify_temperature")?;
        let anomaly_threshold = extract_f32(text, "anomaly_threshold")?;
        let tokenizer_sha256_hex = extract_str(text, "tokenizer_sha256")?;
        let _ = hex_decode_exact::<32>(&tokenizer_sha256_hex)?;

        let shards_pos = text
            .find("\"shards\":[")
            .ok_or(CoreError::ArtifactCorrupted("missing shards array"))?;
        let after = &text[shards_pos + 10..];
        let end_arr = after
            .find(']')
            .ok_or(CoreError::ArtifactCorrupted("unterminated shards array"))?;
        let arr_body = after[..end_arr].trim();
        let mut shards = Vec::new();
        if !arr_body.is_empty() {
            for item in arr_body.split("},{") {
                let clean = item.trim_matches(|c| c == '{' || c == '}');
                let filename = extract_str(clean, "filename")?;
                let byte_len = extract_usize(clean, "byte_len")?;
                let sha256_hex = extract_str(clean, "sha256")?;
                let _ = hex_decode_exact::<32>(&sha256_hex)?;
                shards.push(ShardDigestEntry {
                    filename,
                    byte_len,
                    sha256_hex,
                });
            }
        }
        if shards.is_empty() {
            return Err(CoreError::ArtifactCorrupted(
                "manifest contains zero shards",
            ));
        }
        Ok(Self {
            schema_version,
            model_family,
            key_id,
            embedding_space_id,
            classify_temperature,
            anomaly_threshold,
            tokenizer_sha256_hex,
            shards,
        })
    }
}

fn extract_str(src: &str, key: &str) -> CoreResult<String> {
    let needle = format!("\"{key}\":\"");
    let start = src.find(&needle).ok_or(CoreError::ArtifactCorrupted(
        "missing string field in manifest",
    ))? + needle.len();
    let rest = &src[start..];
    let end = rest.find('"').ok_or(CoreError::ArtifactCorrupted(
        "unterminated string field in manifest",
    ))?;
    Ok(rest[..end].to_string())
}

fn extract_usize(src: &str, key: &str) -> CoreResult<usize> {
    let needle = format!("\"{key}\":");
    let start = src.find(&needle).ok_or(CoreError::ArtifactCorrupted(
        "missing integer field in manifest",
    ))? + needle.len();
    let rest = src[start..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end]
        .parse::<usize>()
        .map_err(|_| CoreError::ArtifactCorrupted("invalid usize in manifest"))
}

fn extract_u32(src: &str, key: &str) -> CoreResult<u32> {
    u32::try_from(extract_usize(src, key)?)
        .map_err(|_| CoreError::ArtifactCorrupted("u32 overflow in manifest"))
}

fn extract_f32(src: &str, key: &str) -> CoreResult<f32> {
    let needle = format!("\"{key}\":");
    let start = src.find(&needle).ok_or(CoreError::ArtifactCorrupted(
        "missing float field in manifest",
    ))? + needle.len();
    let rest = src[start..].trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+'))
        .unwrap_or(rest.len());
    let val = rest[..end]
        .parse::<f32>()
        .map_err(|_| CoreError::ArtifactCorrupted("invalid float in manifest"))?;
    if !val.is_finite() {
        return Err(CoreError::ArtifactCorrupted("non-finite float in manifest"));
    }
    Ok(val)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::ed25519::{ed25519_public_key, ed25519_sign, ed25519_verify};
    use super::sha2::sha256;
    use super::*;

    #[test]
    fn rfc8032_test_vector_1_and_tamper_rejection() {
        // Official RFC 8032 §7.1 TEST 1 (empty message)
        let sk = hex_decode_exact::<32>(
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        )
        .unwrap();
        let expected_pk = hex_decode_exact::<32>(
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        )
        .unwrap();
        let expected_sig = hex_decode_exact::<64>(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        )
        .unwrap();
        let pk = ed25519_public_key(&sk);
        assert_eq!(pk, expected_pk);
        let sig = ed25519_sign(&sk, b"");
        assert_eq!(sig, expected_sig);
        assert!(ed25519_verify(&pk, b"", &sig));
        assert!(!ed25519_verify(&pk, b"tampered", &sig));

        // NIST FIPS 180-4 SHA-256 "abc"
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}

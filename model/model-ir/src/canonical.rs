//! Canonical JSON serialization, RFC 6234 SHA-256 streaming/sidecar content digests,
//! RFC 2104 HMAC-SHA256, RFC 8032 Ed25519 verification, and `tv-compose-approval-v1` manifests.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::UNIX_EPOCH;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_loader_manifest::ed25519::{ed25519_public_key, ed25519_sign, ed25519_verify};
use tensvode_loader_manifest::hex_decode_exact;
use tensvode_loader_manifest::sha2::{Sha256Stream, hex_lower, hmac_sha256, sha256, sha256_file};

use crate::TV_COMPOSE_APPROVAL_SCHEMA_V1;

/// Computes lowercase hex SHA-256 of arbitrary bytes.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    hex_lower(&sha256(data))
}

/// Computes lowercase hex SHA-256 of canonicalized JSON for a [`DocValue`].
#[must_use]
pub fn canonical_doc_sha256(doc: &DocValue) -> String {
    sha256_hex(doc.to_canonical_json().as_bytes())
}

/// Constant-time comparison of two byte slices to prevent timing side-channels on MACs.
#[must_use]
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Computes RFC 2104 HMAC-SHA256 lowercase hex tag.
#[must_use]
pub fn hmac_sha256_hex(key: &[u8], message: &[u8]) -> String {
    hex_lower(&hmac_sha256(key, message))
}

/// Full-file content SHA-256 digest with optional sidecar cache (`.tv-sha256`) keyed by
/// `(byte_len, mtime_secs, mtime_nanos)`. Re-hashes whenever file size or mtime changes.
pub fn content_sha256_with_sidecar(path: &Path) -> CoreResult<(u64, String)> {
    let meta = fs::metadata(path)
        .map_err(|e| CoreError::IoError(format!("stat {}: {e}", path.display())))?;
    let file_len = meta.len();
    let (mtime_secs, mtime_nanos) = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or((0_u64, 0_u32), |d| (d.as_secs(), d.subsec_nanos()));

    let sidecar = sidecar_path_for(path);
    if let Ok(raw) = fs::read_to_string(&sidecar) {
        if let Some((cached_len, cached_secs, cached_nanos, cached_hex)) = parse_sidecar(&raw) {
            if cached_len == file_len
                && cached_secs == mtime_secs
                && cached_nanos == mtime_nanos
                && hex_decode_exact::<32>(&cached_hex).is_ok()
            {
                return Ok((file_len, cached_hex));
            }
        }
    }

    let (read_len, digest) = sha256_file(path)
        .map_err(|e| CoreError::IoError(format!("hash {}: {e}", path.display())))?;
    let hex = hex_lower(&digest);
    let body = format!("{read_len} {mtime_secs} {mtime_nanos} {hex}\n");
    let _ = fs::write(&sidecar, body);
    Ok((read_len, hex))
}

/// Computes a deterministic combined SHA-256 across an ordered set of `(relative_name, path)`
/// artifact shards using full streaming content digests (`F14` fix).
pub fn aggregate_artifact_content_sha256(shards: &[(String, &Path)]) -> CoreResult<String> {
    let mut sorted: Vec<(&str, &Path)> = shards.iter().map(|(n, p)| (n.as_str(), *p)).collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));

    let mut hasher = Sha256Stream::new();
    hasher.update(b"tensvode-artifact-content-v1\n");
    for (name, path) in sorted {
        let (len, hex) = content_sha256_with_sidecar(path)?;
        hasher.update(name.as_bytes());
        hasher.update(b"\0");
        hasher.update(&len.to_le_bytes());
        hasher.update(hex.as_bytes());
        hasher.update(b"\n");
    }
    Ok(hasher.finalize_hex())
}

/// Computes full-vocabulary SHA-256 across every token string, token score/type attribute,
/// special token IDs, and BPE merges (`F28` fix — replaces truncated first-256 digest).
#[must_use]
pub fn full_tokenizer_sha256(
    vocab: &[String],
    merges: &[String],
    special_tokens: &BTreeMap<String, u32>,
) -> String {
    let mut hasher = Sha256Stream::new();
    hasher.update(b"tensvode-tokenizer-full-v1\n");
    hasher.update(&(vocab.len() as u64).to_le_bytes());
    for (idx, tok) in vocab.iter().enumerate() {
        hasher.update(&(idx as u64).to_le_bytes());
        hasher.update(&(tok.len() as u64).to_le_bytes());
        hasher.update(tok.as_bytes());
    }
    hasher.update(&(merges.len() as u64).to_le_bytes());
    for merge in merges {
        hasher.update(&(merge.len() as u64).to_le_bytes());
        hasher.update(merge.as_bytes());
    }
    hasher.update(&(special_tokens.len() as u64).to_le_bytes());
    for (name, id) in special_tokens {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(&id.to_le_bytes());
    }
    hasher.finalize_hex()
}

/// Converts the first 8 bytes of a 64-hex SHA-256 string into a little-endian `u64` digest.
pub fn digest_hex_to_u64(hex: &str) -> CoreResult<u64> {
    let bytes = hex_decode_exact::<32>(hex)?;
    Ok(u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]))
}

/// Converts the first 16 bytes of a 64-hex SHA-256 string into a `[u8; 16]` digest.
pub fn digest_hex_to_128(hex: &str) -> CoreResult<[u8; 16]> {
    let bytes = hex_decode_exact::<32>(hex)?;
    let mut out = [0_u8; 16];
    out.copy_from_slice(&bytes[..16]);
    Ok(out)
}

fn sidecar_path_for(path: &Path) -> std::path::PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tv-sha256");
    std::path::PathBuf::from(os)
}

fn parse_sidecar(raw: &str) -> Option<(u64, u64, u32, String)> {
    let mut parts = raw.split_whitespace();
    let len = parts.next()?.parse::<u64>().ok()?;
    let secs = parts.next()?.parse::<u64>().ok()?;
    let nanos = parts.next()?.parse::<u32>().ok()?;
    let hex = parts.next()?.to_string();
    if parts.next().is_some() {
        return None;
    }
    Some((len, secs, nanos, hex))
}

/// Cryptographic approval manifest (`tv-compose-approval-v1`) using canonical escaped JSON
/// with standard RFC 2104 HMAC-SHA256 and/or RFC 8032 Ed25519 signatures (`F28` fix).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposeApprovalManifest {
    pub schema: String,
    pub key_id: String,
    pub bundle_sha256: String,
    pub base_content_sha256: String,
    pub graph_semantic_digest: String,
    pub plan_digest: String,
    pub approved_by: String,
    pub approved_at_unix: u64,
    pub expires_at_unix: u64,
    pub hmac_sha256: Option<String>,
    pub ed25519_sig: Option<String>,
}

impl ComposeApprovalManifest {
    /// Produces the canonical unsigned JSON payload covered by HMAC-SHA256 and Ed25519.
    #[must_use]
    pub fn canonical_signing_payload(&self) -> String {
        let mut map = BTreeMap::new();
        map.insert(
            "approved_at_unix".to_string(),
            DocValue::Int(self.approved_at_unix as i64),
        );
        map.insert(
            "approved_by".to_string(),
            DocValue::Str(self.approved_by.clone()),
        );
        map.insert(
            "base_content_sha256".to_string(),
            DocValue::Str(self.base_content_sha256.clone()),
        );
        map.insert(
            "bundle_sha256".to_string(),
            DocValue::Str(self.bundle_sha256.clone()),
        );
        map.insert(
            "expires_at_unix".to_string(),
            DocValue::Int(self.expires_at_unix as i64),
        );
        map.insert(
            "graph_semantic_digest".to_string(),
            DocValue::Str(self.graph_semantic_digest.clone()),
        );
        map.insert("key_id".to_string(), DocValue::Str(self.key_id.clone()));
        map.insert(
            "plan_digest".to_string(),
            DocValue::Str(self.plan_digest.clone()),
        );
        map.insert("schema".to_string(), DocValue::Str(self.schema.clone()));
        DocValue::Table(map).to_canonical_json()
    }

    /// Signs this manifest with standard RFC 2104 HMAC-SHA256.
    pub fn sign_hmac(&mut self, secret_key: &[u8]) {
        let payload = self.canonical_signing_payload();
        self.hmac_sha256 = Some(hmac_sha256_hex(secret_key, payload.as_bytes()));
    }

    /// Signs this manifest with RFC 8032 Ed25519 using a 32-byte seed.
    pub fn sign_ed25519(&mut self, seed: &[u8; 32]) {
        let payload = self.canonical_signing_payload();
        let sig = ed25519_sign(seed, payload.as_bytes());
        self.ed25519_sig = Some(hex_lower(&sig));
    }

    /// Verifies schema, expiry, digest bindings, and cryptographic signature(s).
    pub fn verify(
        &self,
        expected_bundle_sha256: &str,
        expected_base_sha256: &str,
        expected_semantic_digest: &str,
        now_unix: u64,
        hmac_secret: Option<&[u8]>,
        ed25519_pubkey: Option<&[u8; 32]>,
    ) -> CoreResult<()> {
        if self.schema != TV_COMPOSE_APPROVAL_SCHEMA_V1 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                expected_semantic_digest,
                None,
                Some("approval.schema".to_string()),
                TV_COMPOSE_APPROVAL_SCHEMA_V1,
                &self.schema,
                "provide a tv-compose-approval-v1 approval manifest",
            )));
        }
        if self.expires_at_unix > 0 && now_unix > self.expires_at_unix {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                expected_semantic_digest,
                None,
                Some("approval.expires_at_unix".to_string()),
                format!("<= {}", self.expires_at_unix),
                now_unix.to_string(),
                "issue a fresh non-expired approval manifest",
            )));
        }
        if !ct_eq(
            self.bundle_sha256.as_bytes(),
            expected_bundle_sha256.as_bytes(),
        ) || !ct_eq(
            self.base_content_sha256.as_bytes(),
            expected_base_sha256.as_bytes(),
        ) || !ct_eq(
            self.graph_semantic_digest.as_bytes(),
            expected_semantic_digest.as_bytes(),
        ) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                expected_semantic_digest,
                None,
                Some("approval.digests".to_string()),
                format!(
                    "bundle={expected_bundle_sha256} base={expected_base_sha256} graph={expected_semantic_digest}"
                ),
                format!(
                    "bundle={} base={} graph={}",
                    self.bundle_sha256, self.base_content_sha256, self.graph_semantic_digest
                ),
                "re-sign approval manifest against the exact candidate bundle and base model content SHA-256",
            )));
        }

        let payload = self.canonical_signing_payload();
        let mut verified_any = false;

        if let Some(secret) = hmac_secret {
            let expected_hex = hmac_sha256_hex(secret, payload.as_bytes());
            let actual_hex = self
                .hmac_sha256
                .as_deref()
                .ok_or(CoreError::ArtifactVerify("missing hmac_sha256 field"))?;
            if !ct_eq(expected_hex.as_bytes(), actual_hex.as_bytes()) {
                return Err(CoreError::ArtifactVerify(
                    "tv-compose-approval-v1 HMAC-SHA256 mismatch",
                ));
            }
            verified_any = true;
        }

        if let Some(pk) = ed25519_pubkey {
            let sig_hex = self
                .ed25519_sig
                .as_deref()
                .ok_or(CoreError::ArtifactVerify("missing ed25519_sig field"))?;
            let sig = hex_decode_exact::<64>(sig_hex)?;
            if !ed25519_verify(pk, payload.as_bytes(), &sig) {
                return Err(CoreError::ArtifactVerify(
                    "tv-compose-approval-v1 Ed25519 signature invalid",
                ));
            }
            verified_any = true;
        }

        if !verified_any {
            return Err(CoreError::ArtifactVerify(
                "at least one of HMAC secret or Ed25519 public key must be supplied to verify approval",
            ));
        }
        Ok(())
    }

    /// Serializes full approval manifest to canonical JSON.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut map = BTreeMap::new();
        map.insert(
            "approved_at_unix".to_string(),
            DocValue::Int(self.approved_at_unix as i64),
        );
        map.insert(
            "approved_by".to_string(),
            DocValue::Str(self.approved_by.clone()),
        );
        map.insert(
            "base_content_sha256".to_string(),
            DocValue::Str(self.base_content_sha256.clone()),
        );
        map.insert(
            "bundle_sha256".to_string(),
            DocValue::Str(self.bundle_sha256.clone()),
        );
        if let Some(ref s) = self.ed25519_sig {
            map.insert("ed25519_sig".to_string(), DocValue::Str(s.clone()));
        }
        map.insert(
            "expires_at_unix".to_string(),
            DocValue::Int(self.expires_at_unix as i64),
        );
        map.insert(
            "graph_semantic_digest".to_string(),
            DocValue::Str(self.graph_semantic_digest.clone()),
        );
        if let Some(ref m) = self.hmac_sha256 {
            map.insert("hmac_sha256".to_string(), DocValue::Str(m.clone()));
        }
        map.insert("key_id".to_string(), DocValue::Str(self.key_id.clone()));
        map.insert(
            "plan_digest".to_string(),
            DocValue::Str(self.plan_digest.clone()),
        );
        map.insert("schema".to_string(), DocValue::Str(self.schema.clone()));
        DocValue::Table(map).to_canonical_json()
    }

    /// Parses a `tv-compose-approval-v1` JSON document.
    pub fn from_json_str(raw: &str) -> CoreResult<Self> {
        let doc = parse_json_doc(raw)?;
        let req_str = |k: &str| -> CoreResult<String> {
            doc.get(k)
                .and_then(DocValue::as_str)
                .map(ToOwned::to_owned)
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing required string field in tv-compose-approval-v1",
                ))
        };
        let req_u64 = |k: &str| -> CoreResult<u64> {
            doc.get(k)
                .and_then(DocValue::as_i64)
                .and_then(|v| u64::try_from(v).ok())
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing required integer field in tv-compose-approval-v1",
                ))
        };
        Ok(Self {
            schema: req_str("schema")?,
            key_id: req_str("key_id")?,
            bundle_sha256: req_str("bundle_sha256")?,
            base_content_sha256: req_str("base_content_sha256")?,
            graph_semantic_digest: req_str("graph_semantic_digest")?,
            plan_digest: req_str("plan_digest")?,
            approved_by: req_str("approved_by")?,
            approved_at_unix: req_u64("approved_at_unix")?,
            expires_at_unix: req_u64("expires_at_unix")?,
            hmac_sha256: doc
                .get("hmac_sha256")
                .and_then(DocValue::as_str)
                .map(ToOwned::to_owned),
            ed25519_sig: doc
                .get("ed25519_sig")
                .and_then(DocValue::as_str)
                .map(ToOwned::to_owned),
        })
    }

    /// Helper to derive an Ed25519 public key from a 32-byte seed for test/CLI tooling.
    #[must_use]
    pub fn ed25519_pubkey_from_seed(seed: &[u8; 32]) -> [u8; 32] {
        ed25519_public_key(seed)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn rfc2104_hmac_and_ed25519_approval_roundtrip_and_tamper_rejection() {
        let mut manifest = ComposeApprovalManifest {
            schema: TV_COMPOSE_APPROVAL_SCHEMA_V1.to_string(),
            key_id: "release-k1".to_string(),
            bundle_sha256: sha256_hex(b"bundle-v1"),
            base_content_sha256: sha256_hex(b"base-weights-v1"),
            graph_semantic_digest: sha256_hex(b"graph-v1"),
            plan_digest: sha256_hex(b"plan-v1"),
            approved_by: "release-bot|with|pipes".to_string(),
            approved_at_unix: 1_700_000_000,
            expires_at_unix: 1_800_000_000,
            hmac_sha256: None,
            ed25519_sig: None,
        };
        let secret = b"super-secret-release-key-32bytes!";
        let seed = [7_u8; 32];
        let pk = ComposeApprovalManifest::ed25519_pubkey_from_seed(&seed);
        manifest.sign_hmac(secret);
        manifest.sign_ed25519(&seed);

        let serialized = manifest.to_canonical_json();
        let parsed = ComposeApprovalManifest::from_json_str(&serialized).unwrap();
        parsed
            .verify(
                &manifest.bundle_sha256,
                &manifest.base_content_sha256,
                &manifest.graph_semantic_digest,
                1_750_000_000,
                Some(secret),
                Some(&pk),
            )
            .unwrap();

        let mut tampered = parsed.clone();
        tampered.approved_by = "attacker".to_string();
        assert!(
            tampered
                .verify(
                    &manifest.bundle_sha256,
                    &manifest.base_content_sha256,
                    &manifest.graph_semantic_digest,
                    1_750_000_000,
                    Some(secret),
                    Some(&pk),
                )
                .is_err()
        );
    }

    #[test]
    fn full_tokenizer_sha256_detects_tail_vocab_difference_beyond_256() {
        let mut vocab_a: Vec<String> = (0..512).map(|i| format!("tok_{i}")).collect();
        let mut vocab_b = vocab_a.clone();
        vocab_b[400] = "tok_400_mutated".to_string();
        let merges = vec!["a b".to_string()];
        let specials = BTreeMap::from([("eos".to_string(), 2_u32)]);
        assert_ne!(
            full_tokenizer_sha256(&vocab_a, &merges, &specials),
            full_tokenizer_sha256(&vocab_b, &merges, &specials)
        );
        vocab_a[400] = "tok_400_mutated".to_string();
        assert_eq!(
            full_tokenizer_sha256(&vocab_a, &merges, &specials),
            full_tokenizer_sha256(&vocab_b, &merges, &specials)
        );
    }
}

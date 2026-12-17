//! Domain-isolated Ed25519 ticket verification (`QuantEd25519Verifier`), strict host-path
//! rejection, and sensitive log/response scrubbing for `/v1/quant/*` (`Q43`, `Q78`, §11).
//!
//! Security invariants:
//! - Explicit algorithm `"ed25519"` ONLY; strictly rejects HMAC secrets
//!   (`TV_RELEASE_APPROVAL_SECRET` / `"hmac-sha256"`) masquerading as Ed25519 keys or tickets
//!   (`QuantErrorCode::MerkleVerifyFailed`, exit 62 / HTTP 403).
//! - Domain-isolated trusted public key sets per action domain (`stage`, `activate`, `rollback`);
//!   cross-domain ticket reuse (e.g., `stage` ticket presented to `activate`) is strictly rejected.
//! - Single-use nonce replay protection & strict expiration checks.
//! - NEVER stores Ed25519 signing private keys inside inference server state.

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_SPENT_NONCES: usize = 65_536;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest as Sha2Digest, Sha256};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ir::{CanonicalEncoder, validate_no_host_path, validate_non_empty_id};

use crate::openai_serve::JsonValue;

/// Canonical Ed25519 ticket domain for `POST /v1/quant/stages`.
pub const QUANT_TICKET_DOMAIN_STAGE: &str = "tv-quant-ticket/stage/v1";
/// Canonical Ed25519 ticket domain for `POST /v1/quant/activate`.
pub const QUANT_TICKET_DOMAIN_ACTIVATE: &str = "tv-quant-ticket/activate/v1";
/// Canonical Ed25519 ticket domain for `POST /v1/quant/rollback`.
pub const QUANT_TICKET_DOMAIN_ROLLBACK: &str = "tv-quant-ticket/rollback/v1";

/// Required algorithm identifier for `/v1/quant/*` authorization tickets.
pub const QUANT_TICKET_ALGORITHM_ED25519: &str = "ed25519";

const TVQ1_PREFIX: &[u8] = b"TVQ1:";

const FORBIDDEN_PATH_KEYS: &[&str] = &[
    "path",
    "file_path",
    "filepath",
    "model_path",
    "bundle_dir",
    "package_path",
    "artifact_path",
    "source_path",
    "weights_path",
    "host_path",
    "dir",
    "directory",
    "uri",
    "url",
];

/// Domain-separated authorization scope for `/v1/quant/*` control-plane mutations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum QuantTicketDomain {
    Stage,
    Activate,
    Rollback,
}

impl QuantTicketDomain {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stage => QUANT_TICKET_DOMAIN_STAGE,
            Self::Activate => QUANT_TICKET_DOMAIN_ACTIVATE,
            Self::Rollback => QUANT_TICKET_DOMAIN_ROLLBACK,
        }
    }

    pub fn parse(raw: &str) -> CoreResult<Self> {
        match raw.trim() {
            QUANT_TICKET_DOMAIN_STAGE => Ok(Self::Stage),
            QUANT_TICKET_DOMAIN_ACTIVATE => Ok(Self::Activate),
            QUANT_TICKET_DOMAIN_ROLLBACK => Ok(Self::Rollback),
            other => Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantTicketDomain::parse",
                format!("unknown or cross-domain ticket scope `{other}`"),
            )),
        }
    }
}

/// Signed Ed25519 authorization ticket submitted to `/v1/quant/{stages,activate,rollback}`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantControlTicket {
    pub algorithm: String,
    pub domain: String,
    pub key_id: String,
    pub role: String,
    pub isolation_domain: String,
    pub subject_digest: String,
    pub nonce: String,
    pub issued_at_unix: u64,
    pub expires_at_unix: u64,
    pub signature_hex: String,
}

impl QuantControlTicket {
    /// Parses a ticket JSON object from an HTTP request body.
    pub fn from_json_value(v: &JsonValue) -> CoreResult<Self> {
        let req_str = |field: &str| -> CoreResult<String> {
            v.get(field)
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::MerkleVerifyFailed,
                        "QuantControlTicket::from_json_value",
                        format!("missing required ticket field `{field}`"),
                    )
                })
        };
        let req_u64 = |field: &str| -> CoreResult<u64> {
            v.get(field)
                .and_then(JsonValue::as_usize)
                .map(|n| n as u64)
                .ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::MerkleVerifyFailed,
                        "QuantControlTicket::from_json_value",
                        format!("missing required integer ticket field `{field}`"),
                    )
                })
        };
        Ok(Self {
            algorithm: req_str("algorithm")?,
            domain: req_str("domain")?,
            key_id: req_str("key_id")?,
            role: req_str("role")?,
            isolation_domain: req_str("isolation_domain")?,
            subject_digest: req_str("subject_digest")?,
            nonce: req_str("nonce")?,
            issued_at_unix: req_u64("issued_at_unix")?,
            expires_at_unix: req_u64("expires_at_unix")?,
            signature_hex: req_str("signature_hex")?,
        })
    }

    /// Computes the canonical domain-separated byte payload verified under Ed25519.
    #[must_use]
    pub fn canonical_signing_payload(&self) -> Vec<u8> {
        let mut enc = CanonicalEncoder::new();
        enc.write_str(&self.algorithm);
        enc.write_str(&self.domain);
        enc.write_str(&self.key_id);
        enc.write_str(&self.role);
        enc.write_str(&self.isolation_domain);
        enc.write_str(&self.subject_digest);
        enc.write_str(&self.nonce);
        enc.write_u64(self.issued_at_unix);
        enc.write_u64(self.expires_at_unix);
        let body = enc.as_bytes();
        let mut out = Vec::with_capacity(TVQ1_PREFIX.len() + self.domain.len() + 1 + body.len());
        out.extend_from_slice(TVQ1_PREFIX);
        out.extend_from_slice(self.domain.as_bytes());
        out.push(0_u8);
        out.extend_from_slice(body);
        out
    }

    /// Serializes this ticket as compact JSON for HTTP request payloads.
    pub fn to_json_string(&self) -> CoreResult<String> {
        serde_json::to_string(self).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantControlTicket::to_json_string",
                format!("ticket JSON serialization failed: {err}"),
            )
        })
    }
}

/// Offline Ed25519 ticket signer helper. Signing keys are NEVER stored inside inference server state.
#[allow(clippy::too_many_arguments)]
pub fn sign_quant_control_ticket(
    signing_key: &SigningKey,
    domain: QuantTicketDomain,
    key_id: impl Into<String>,
    role: impl Into<String>,
    isolation_domain: impl Into<String>,
    subject_digest: impl Into<String>,
    nonce: impl Into<String>,
    issued_at_unix: u64,
    expires_at_unix: u64,
) -> QuantControlTicket {
    let mut ticket = QuantControlTicket {
        algorithm: QUANT_TICKET_ALGORITHM_ED25519.to_string(),
        domain: domain.as_str().to_string(),
        key_id: key_id.into(),
        role: role.into(),
        isolation_domain: isolation_domain.into(),
        subject_digest: subject_digest.into(),
        nonce: nonce.into(),
        issued_at_unix,
        expires_at_unix,
        signature_hex: String::new(),
    };
    let payload = ticket.canonical_signing_payload();
    let sig = signing_key.sign(&payload);
    ticket.signature_hex = bytes_to_lower_hex(&sig.to_bytes());
    ticket
}

/// Domain-isolated Ed25519 public-key ticket verifier (`Q43`, `Q78`).
///
/// Holds ONLY verified public keys (`[u8; 32]`) segregated by [`QuantTicketDomain`] and a
/// spent-nonce replay set. Signing private keys are NEVER stored in this struct.
pub struct QuantEd25519Verifier {
    pubkeys_by_domain: RwLock<BTreeMap<QuantTicketDomain, BTreeMap<String, [u8; 32]>>>,
    spent_nonces: RwLock<BTreeMap<(QuantTicketDomain, String, String), u64>>,
    clock_override_unix: RwLock<Option<u64>>,
}

impl Default for QuantEd25519Verifier {
    fn default() -> Self {
        Self::new()
    }
}

impl QuantEd25519Verifier {
    #[must_use]
    pub fn new() -> Self {
        let mut by_domain = BTreeMap::new();
        by_domain.insert(QuantTicketDomain::Stage, BTreeMap::new());
        by_domain.insert(QuantTicketDomain::Activate, BTreeMap::new());
        by_domain.insert(QuantTicketDomain::Rollback, BTreeMap::new());
        Self {
            pubkeys_by_domain: RwLock::new(by_domain),
            spent_nonces: RwLock::new(BTreeMap::new()),
            clock_override_unix: RwLock::new(None),
        }
    }

    /// Parses comma-separated `domain:key_id:64hex` public-key specs (e.g. from
    /// `TV_QUANT_TRUSTED_PUBKEYS`) and registers each verified Ed25519 public key into its
    /// isolated domain. Never accepts private keys or HMAC secrets.
    pub fn register_pubkeys_from_spec(&self, spec: &str) -> CoreResult<usize> {
        let mut count = 0_usize;
        for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let mut parts = item.splitn(3, ':');
            let dom_raw = parts.next().unwrap_or("").trim();
            let key_id = parts.next().unwrap_or("").trim();
            let hex_pk = parts.next().unwrap_or("").trim();
            let dom = match dom_raw.to_ascii_lowercase().as_str() {
                "stage" | QUANT_TICKET_DOMAIN_STAGE => QuantTicketDomain::Stage,
                "activate" | QUANT_TICKET_DOMAIN_ACTIVATE => QuantTicketDomain::Activate,
                "rollback" | QUANT_TICKET_DOMAIN_ROLLBACK => QuantTicketDomain::Rollback,
                other => {
                    return Err(CoreError::quant(
                        QuantErrorCode::MerkleVerifyFailed,
                        "QuantEd25519Verifier::register_pubkeys_from_spec",
                        format!("unknown pubkey domain `{other}`"),
                    ));
                }
            };
            let pk_bytes = decode_hex_32(hex_pk)?;
            self.register_trusted_pubkey(dom, key_id, QUANT_TICKET_ALGORITHM_ED25519, pk_bytes)?;
            count += 1;
        }
        Ok(count)
    }

    /// Registers a trusted Ed25519 public key strictly scoped to `domain`.
    ///
    /// Rejects non-`"ed25519"` algorithm hints (including `"hmac-sha256"`), HMAC secret keys
    /// matching `TV_RELEASE_APPROVAL_SECRET`, and invalid/weak Ed25519 curve points
    /// (`QuantErrorCode::MerkleVerifyFailed`, exit 62).
    pub fn register_trusted_pubkey(
        &self,
        domain: QuantTicketDomain,
        key_id: impl Into<String>,
        algorithm_hint: &str,
        pubkey_bytes: [u8; 32],
    ) -> CoreResult<()> {
        let key_id = key_id.into();
        validate_non_empty_id("QuantEd25519Verifier.key_id", &key_id)?;
        validate_no_host_path("QuantEd25519Verifier.key_id", &key_id)?;
        if !algorithm_hint
            .trim()
            .eq_ignore_ascii_case(QUANT_TICKET_ALGORITHM_ED25519)
        {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::register_trusted_pubkey",
                format!(
                    "rejected non-Ed25519 algorithm `{algorithm_hint}`; HMAC secrets cannot be registered as Ed25519 ticket keys"
                ),
            ));
        }
        if key_id.eq_ignore_ascii_case("TV_RELEASE_APPROVAL_SECRET")
            || key_id.to_ascii_lowercase().contains("hmac")
        {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::register_trusted_pubkey",
                "rejected HMAC/TV_RELEASE_APPROVAL_SECRET key identifier in Ed25519 verifier",
            ));
        }
        reject_hmac_secret_masquerade(&pubkey_bytes)?;

        let vk = VerifyingKey::from_bytes(&pubkey_bytes).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::register_trusted_pubkey",
                format!("invalid Ed25519 public key bytes for `{key_id}`"),
            )
        })?;
        if vk.is_weak() {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::register_trusted_pubkey",
                format!("weak/small-order Ed25519 public key rejected for `{key_id}`"),
            ));
        }

        let mut guard = self.pubkeys_by_domain.write().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantEd25519Verifier::register_trusted_pubkey",
                "pubkeys_by_domain lock poisoned",
            )
        })?;
        guard
            .entry(domain)
            .or_default()
            .insert(key_id, pubkey_bytes);
        Ok(())
    }

    /// Sets an optional deterministic Unix timestamp override (used in unit tests).
    pub fn set_clock_override_unix(&self, ts: Option<u64>) {
        if let Ok(mut guard) = self.clock_override_unix.write() {
            *guard = ts;
        }
    }

    #[must_use]
    pub fn now_unix(&self) -> u64 {
        if let Ok(guard) = self.clock_override_unix.read()
            && let Some(ts) = *guard
        {
            return ts;
        }
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    }

    /// Validates ticket algorithm, ops role, domain isolation, tenant match, Ed25519 signature,
    /// and expiration WITHOUT consuming the replay nonce (allowing idempotency cache lookup before
    /// consuming the nonce on fresh mutations).
    pub fn validate_ticket_signature_and_claims(
        &self,
        ticket: &QuantControlTicket,
        expected_domain: QuantTicketDomain,
        expected_isolation_domain: &str,
        expected_subject_digest: Option<&str>,
    ) -> CoreResult<()> {
        let alg_norm = ticket.algorithm.trim().to_ascii_lowercase();
        if alg_norm != QUANT_TICKET_ALGORITHM_ED25519 {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::verify",
                format!(
                    "rejected ticket algorithm `{}` (only `{QUANT_TICKET_ALGORITHM_ED25519}` permitted; HMAC rejected)",
                    ticket.algorithm
                ),
            ));
        }
        if ticket
            .key_id
            .eq_ignore_ascii_case("TV_RELEASE_APPROVAL_SECRET")
            || ticket.key_id.to_ascii_lowercase().contains("hmac")
        {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::verify",
                "HMAC / TV_RELEASE_APPROVAL_SECRET ticket rejected",
            ));
        }
        if ticket.domain != expected_domain.as_str() {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::verify",
                format!(
                    "cross-domain ticket reuse rejected: expected `{}`, got `{}`",
                    expected_domain.as_str(),
                    ticket.domain
                ),
            ));
        }
        if !is_ops_role(&ticket.role) {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::verify",
                format!("ticket role `{}` lacks required ops privilege", ticket.role),
            ));
        }
        if ticket.isolation_domain != expected_isolation_domain {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::verify",
                "ticket isolation_domain mismatch",
            ));
        }
        if let Some(expected_subj) = expected_subject_digest
            && ticket.subject_digest != expected_subj
        {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::verify",
                "ticket subject_digest does not match requested target",
            ));
        }
        validate_non_empty_id("ticket.nonce", &ticket.nonce)?;
        validate_no_host_path("ticket.nonce", &ticket.nonce)?;
        validate_no_host_path("ticket.key_id", &ticket.key_id)?;
        validate_no_host_path("ticket.isolation_domain", &ticket.isolation_domain)?;
        validate_no_host_path("ticket.subject_digest", &ticket.subject_digest)?;

        let now = self.now_unix();
        if ticket.issued_at_unix > ticket.expires_at_unix || now > ticket.expires_at_unix {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::verify",
                format!(
                    "ticket expired (now={now}, issued={}, expires={})",
                    ticket.issued_at_unix, ticket.expires_at_unix
                ),
            ));
        }

        let pubkey_bytes = {
            let guard = self.pubkeys_by_domain.read().map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantEd25519Verifier::verify",
                    "pubkeys_by_domain lock poisoned",
                )
            })?;
            guard
                .get(&expected_domain)
                .and_then(|m| m.get(ticket.key_id.as_str()))
                .copied()
                .ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::MerkleVerifyFailed,
                        "QuantEd25519Verifier::verify",
                        format!(
                            "untrusted Ed25519 key_id `{}` for domain `{}`",
                            ticket.key_id,
                            expected_domain.as_str()
                        ),
                    )
                })?
        };
        reject_hmac_secret_masquerade(&pubkey_bytes)?;

        let vk = VerifyingKey::from_bytes(&pubkey_bytes).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::verify",
                "invalid stored Ed25519 verifying key",
            )
        })?;
        let sig_bytes = decode_hex_64(&ticket.signature_hex)?;
        let sig = Signature::from_bytes(&sig_bytes);
        let payload = ticket.canonical_signing_payload();
        vk.verify_strict(&payload, &sig).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::verify",
                "Ed25519 ticket signature verification failed",
            )
        })
    }

    /// Atomically checks and consumes `(domain, isolation_domain, nonce)` with TTL pruning and
    /// bounded capacity (`MAX_SPENT_NONCES`), rejecting replays with
    /// `QuantErrorCode::MerkleVerifyFailed` (exit 62 / HTTP 403).
    pub fn consume_nonce(
        &self,
        domain: QuantTicketDomain,
        isolation_domain: &str,
        nonce: &str,
    ) -> CoreResult<()> {
        self.consume_nonce_with_expiry(
            domain,
            isolation_domain,
            nonce,
            self.now_unix().saturating_add(3600),
        )
    }

    fn consume_nonce_with_expiry(
        &self,
        domain: QuantTicketDomain,
        isolation_domain: &str,
        nonce: &str,
        expires_at_unix: u64,
    ) -> CoreResult<()> {
        let now = self.now_unix();
        let mut guard = self.spent_nonces.write().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantEd25519Verifier::consume_nonce",
                "spent_nonces lock poisoned",
            )
        })?;
        let key = (domain, isolation_domain.to_string(), nonce.to_string());
        if guard.contains_key(&key) {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier::consume_nonce",
                format!(
                    "replayed ticket nonce `{nonce}` rejected for domain `{}`",
                    domain.as_str()
                ),
            ));
        }
        if guard.len() >= MAX_SPENT_NONCES {
            guard.retain(|_, exp| *exp > now);
            if guard.len() >= MAX_SPENT_NONCES {
                return Err(CoreError::quant(
                    QuantErrorCode::BudgetInfeasible,
                    "QuantEd25519Verifier::consume_nonce",
                    "spent-nonce replay cache at capacity; refusing unbounded growth",
                ));
            }
        }
        guard.insert(key, expires_at_unix);
        Ok(())
    }

    /// Performs full signature, claim, expiration, and single-use nonce replay verification.
    pub fn verify_and_consume_ticket(
        &self,
        ticket: &QuantControlTicket,
        expected_domain: QuantTicketDomain,
        expected_isolation_domain: &str,
        expected_subject_digest: Option<&str>,
    ) -> CoreResult<()> {
        self.validate_ticket_signature_and_claims(
            ticket,
            expected_domain,
            expected_isolation_domain,
            expected_subject_digest,
        )?;
        self.consume_nonce_with_expiry(
            expected_domain,
            expected_isolation_domain,
            &ticket.nonce,
            ticket.expires_at_unix,
        )
    }
}

/// Returns `true` when `role` grants operator privileges on `/v1/quant/{stages,activate,rollback}`.
#[must_use]
pub fn is_ops_role(role: &str) -> bool {
    matches!(
        role.trim().to_ascii_lowercase().as_str(),
        "ops" | "quant_ops" | "operator"
    )
}

fn reject_hmac_secret_masquerade(candidate_key: &[u8; 32]) -> CoreResult<()> {
    if let Ok(secret) = std::env::var("TV_RELEASE_APPROVAL_SECRET")
        && !secret.is_empty()
    {
        let raw_bytes = secret.as_bytes();
        if raw_bytes.len() == 32 && constant_time_eq_32(candidate_key, raw_bytes) {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier",
                "TV_RELEASE_APPROVAL_SECRET HMAC key cannot masquerade as an Ed25519 public key",
            ));
        }
        let hashed = Sha256::digest(raw_bytes);
        if constant_time_eq_32(candidate_key, hashed.as_slice()) {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier",
                "SHA-256(TV_RELEASE_APPROVAL_SECRET) cannot masquerade as an Ed25519 public key",
            ));
        }
        if let Ok(decoded_hex) = decode_hex_32(secret.trim())
            && constant_time_eq_32(candidate_key, &decoded_hex)
        {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantEd25519Verifier",
                "hex TV_RELEASE_APPROVAL_SECRET cannot masquerade as an Ed25519 public key",
            ));
        }
    }
    Ok(())
}

fn constant_time_eq_32(a: &[u8; 32], b: &[u8]) -> bool {
    if b.len() != 32 {
        return false;
    }
    let mut diff = 0_u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    std::hint::black_box(diff) == 0
}

/// Strictly rejects any client-supplied host path fields or path-like string values inside
/// `/v1/quant/*` JSON requests (`QuantErrorCode::ClosureIncomplete`, exit 58 / HTTP 422).
///
/// When `allow_ticket_domain_slashes` is `false` (used by `POST /v1/quant/plans`), ANY `/`
/// character in ANY string value is rejected. When `true` (used by ticketed routes), `/` is
/// permitted ONLY for canonical `"tv-quant-ticket/{stage,activate,rollback}/v1"` in `ticket.domain`.
pub(crate) fn reject_host_paths_in_json(
    node: &JsonValue,
    allow_ticket_domain_slashes: bool,
    parent_key: Option<&str>,
) -> CoreResult<()> {
    match node {
        JsonValue::Object(entries) => {
            for (k, v) in entries {
                let kl = k.trim().to_ascii_lowercase();
                if FORBIDDEN_PATH_KEYS.contains(&kl.as_str()) {
                    return Err(CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "quant_control_http::path_guard",
                        format!("forbidden client host-path field `{k}` rejected"),
                    ));
                }
                reject_host_paths_in_json(v, allow_ticket_domain_slashes, Some(kl.as_str()))?;
            }
            Ok(())
        }
        JsonValue::Array(items) => {
            for item in items {
                reject_host_paths_in_json(item, allow_ticket_domain_slashes, parent_key)?;
            }
            Ok(())
        }
        JsonValue::String(s) => {
            if allow_ticket_domain_slashes
                && parent_key == Some("domain")
                && matches!(
                    s.as_str(),
                    QUANT_TICKET_DOMAIN_STAGE
                        | QUANT_TICKET_DOMAIN_ACTIVATE
                        | QUANT_TICKET_DOMAIN_ROLLBACK
                )
            {
                return Ok(());
            }
            validate_no_host_path("quant_request_field", s)?;
            if s.contains('/') {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "quant_control_http::path_guard",
                    "client-supplied path separator `/` rejected in /v1/quant/* payload",
                ));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Scrubs host filesystem paths, raw token lists, and raw weight payloads from control-plane
/// HTTP responses and audit messages (`Q43`, §11), even when embedded inside JSON/punctuation.
#[must_use]
pub fn scrub_sensitive_text(input: &str) -> String {
    let mut scrubbed = String::with_capacity(input.len());
    for (idx, word) in input.split_whitespace().enumerate() {
        if idx > 0 {
            scrubbed.push(' ');
        }
        let trimmed = word.trim_matches(|c: char| {
            matches!(
                c,
                '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | ':'
            )
        });
        let lower = trimmed.to_ascii_lowercase();
        let looks_like_host_path = lower.contains("file://")
            || lower.contains("/users/")
            || lower.contains("/home/")
            || lower.contains("/tmp/")
            || lower.contains("/etc/")
            || lower.contains("/var/")
            || lower.contains("/opt/")
            || lower.contains("/proc/")
            || lower.contains("/private/var/")
            || lower.contains("/root/")
            || lower.contains("/volumes/")
            || lower.contains("c:\\")
            || lower.contains("d:\\")
            || lower.contains("c:/")
            || lower.contains("d:/")
            || trimmed.starts_with('/')
            || trimmed.starts_with("~/")
            || trimmed.contains("..\\")
            || trimmed.contains("../");
        let looks_like_secret_or_raw_payload = lower.contains("token_ids=")
            || lower.contains("raw_tokens=")
            || lower.contains("weights=")
            || lower.contains("raw_weights=")
            || lower.contains("prompt=");
        if looks_like_host_path {
            scrubbed.push_str("[REDACTED_PATH]");
        } else if looks_like_secret_or_raw_payload {
            scrubbed.push_str("[REDACTED_DATA]");
        } else {
            scrubbed.push_str(word);
        }
    }
    scrubbed
}

fn bytes_to_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0f)] as char);
    }
    out
}

fn hex_nibble(b: u8) -> CoreResult<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_control_verifier::hex_nibble",
            format!("invalid hex byte 0x{b:02x}"),
        )),
    }
}

fn decode_hex_32(hex: &str) -> CoreResult<[u8; 32]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_control_verifier::decode_hex_32",
            "expected 64 hex chars",
        ));
    }
    let mut out = [0_u8; 32];
    for i in 0..32 {
        out[i] = (hex_nibble(bytes[i * 2])? << 4) | hex_nibble(bytes[i * 2 + 1])?;
    }
    Ok(out)
}

fn decode_hex_64(hex: &str) -> CoreResult<[u8; 64]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 128 {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_control_verifier::decode_hex_64",
            format!(
                "expected 128 hex chars for Ed25519 signature, got {}",
                bytes.len()
            ),
        ));
    }
    let mut out = [0_u8; 64];
    for i in 0..64 {
        out[i] = (hex_nibble(bytes[i * 2])? << 4) | hex_nibble(bytes[i * 2 + 1])?;
    }
    Ok(out)
}

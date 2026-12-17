//! HMAC-SHA256 `ResumeToken` signer and constant-time verifier for seamless `QUIC <-> WebSocket`
//! session migration and zero-cross-tenant leakage (Spec §5.4).

use std::hint::black_box;
use std::time::{SystemTime, UNIX_EPOCH};

use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};
use tensvode_core_types::IsolationDomainId;

use crate::openai_realtime::{base64_decode, base64_encode};

type HmacSha256 = Hmac<Sha256>;

/// Default resume token validity window (`300` seconds).
pub const DEFAULT_RESUME_TOKEN_TTL_SECS: u64 = 300;

/// Authenticated claims bound inside an HMAC-SHA256 `ResumeToken`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResumeTokenClaims {
    pub rt_session_id: String,
    pub isolation_domain: u64,
    pub binding_id: String,
    pub generation: u64,
    pub expires_at_unix_s: u64,
}

/// Process-local HMAC-SHA256 `ResumeToken` issuer/verifier.
#[derive(Clone)]
pub struct ResumeTokenSigner {
    secret: [u8; 32],
}

impl ResumeTokenSigner {
    /// Creates a signer from an explicit 32-byte key (deterministic in tests).
    #[must_use]
    pub const fn from_secret(secret: [u8; 32]) -> Self {
        Self { secret }
    }

    /// Creates a signer with OS CSPRNG entropy (`/dev/urandom` on Unix).
    pub fn generate_random() -> CoreResult<Self> {
        let mut secret = [0_u8; 32];
        fill_random(&mut secret)?;
        Ok(Self { secret })
    }

    /// Issues an opaque `<base64(claims_json)>.<hex(hmac_sha256)>` token.
    pub fn issue(&self, claims: &ResumeTokenClaims) -> CoreResult<String> {
        let payload_json = serde_json::to_vec(claims).map_err(|e| {
            CoreError::realtime(
                RealtimeErrorCode::HandshakeFailed,
                "resume-token",
                format!("failed to serialize claims: {e}"),
            )
        })?;
        let payload_b64 = base64_encode(&payload_json);
        let mac_bytes = self.compute_mac(payload_b64.as_bytes())?;
        Ok(format!("{payload_b64}.{}", hex_encode(&mac_bytes)))
    }

    /// Verifies signature, expiry, tenant `IsolationDomainId`, and optional active generation epoch.
    pub fn verify(
        &self,
        token: &str,
        expected_domain: IsolationDomainId,
        expected_generation: Option<u64>,
        now_unix_s: u64,
    ) -> CoreResult<ResumeTokenClaims> {
        let Some((payload_b64, sig_hex)) = token.split_once('.') else {
            return Err(CoreError::realtime(
                RealtimeErrorCode::UnauthorizedSession,
                "resume-token",
                "malformed resume token structure",
            ));
        };
        let provided_sig = hex_decode(sig_hex).ok_or_else(|| {
            CoreError::realtime(
                RealtimeErrorCode::UnauthorizedSession,
                "resume-token",
                "malformed resume token HMAC hex",
            )
        })?;
        let expected_sig = self.compute_mac(payload_b64.as_bytes())?;
        if !constant_time_eq(&provided_sig, &expected_sig) {
            return Err(CoreError::realtime(
                RealtimeErrorCode::UnauthorizedSession,
                "resume-token",
                "resume token HMAC signature mismatch",
            ));
        }
        let payload_bytes = base64_decode(payload_b64).map_err(|_| {
            CoreError::realtime(
                RealtimeErrorCode::UnauthorizedSession,
                "resume-token",
                "resume token payload base64 invalid",
            )
        })?;
        let claims: ResumeTokenClaims = serde_json::from_slice(&payload_bytes).map_err(|_| {
            CoreError::realtime(
                RealtimeErrorCode::UnauthorizedSession,
                "resume-token",
                "resume token claims JSON invalid",
            )
        })?;
        if now_unix_s > claims.expires_at_unix_s {
            return Err(CoreError::realtime(
                RealtimeErrorCode::UnauthorizedSession,
                "resume-token",
                "resume token expired",
            ));
        }
        if claims.isolation_domain != expected_domain.raw() {
            return Err(CoreError::realtime(
                RealtimeErrorCode::UnauthorizedSession,
                "resume-token",
                "cross-tenant resume token rejected",
            ));
        }
        if let Some(active_gen) = expected_generation
            && claims.generation != active_gen
        {
            return Err(CoreError::realtime(
                RealtimeErrorCode::GenerationEpochMismatch,
                "resume-token",
                format!(
                    "resume token generation {} does not match active generation {active_gen}",
                    claims.generation
                ),
            ));
        }
        Ok(claims)
    }

    fn compute_mac(&self, data: &[u8]) -> CoreResult<[u8; 32]> {
        let mut mac = HmacSha256::new_from_slice(&self.secret).map_err(|_| {
            CoreError::realtime(
                RealtimeErrorCode::HandshakeFailed,
                "resume-token",
                "HMAC-SHA256 initialization failed",
            )
        })?;
        mac.update(data);
        let bytes = mac.finalize().into_bytes();
        let mut out = [0_u8; 32];
        out.copy_from_slice(&bytes);
        Ok(out)
    }
}

/// Current wall-clock UNIX timestamp in seconds.
#[must_use]
pub fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(ba ^ bb);
    }
    black_box(diff) == 0
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn fill_random(dest: &mut [u8]) -> CoreResult<()> {
    #[cfg(unix)]
    {
        use std::fs::File;
        use std::io::Read;
        let mut f = File::open("/dev/urandom")
            .map_err(|e| CoreError::IoError(format!("failed to open /dev/urandom: {e}")))?;
        f.read_exact(dest)
            .map_err(|e| CoreError::IoError(format!("failed to read random bytes: {e}")))?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        let mut off = 0;
        while off < dest.len() {
            let mut h = RandomState::new().build_hasher();
            h.write_usize(off);
            let word = h.finish().to_le_bytes();
            let take = (dest.len() - off).min(word.len());
            dest[off..off + take].copy_from_slice(&word[..take]);
            off += take;
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn resume_token_enforces_hmac_tenant_expiry_and_generation() {
        let signer = ResumeTokenSigner::from_secret([0x42; 32]);
        let dom_a = IsolationDomainId::try_private(100).unwrap();
        let dom_b = IsolationDomainId::try_private(200).unwrap();
        let claims = ResumeTokenClaims {
            rt_session_id: "rt_1".to_string(),
            isolation_domain: dom_a.raw(),
            binding_id: "bind_v1".to_string(),
            generation: 3,
            expires_at_unix_s: 2_000,
        };
        let tok = signer.issue(&claims).unwrap();

        // Valid verification succeeds
        assert_eq!(signer.verify(&tok, dom_a, Some(3), 1_500).unwrap(), claims);

        // Cross-tenant rejected with 71
        assert_eq!(
            signer
                .verify(&tok, dom_b, Some(3), 1_500)
                .unwrap_err()
                .realtime_code(),
            Some(RealtimeErrorCode::UnauthorizedSession)
        );

        // Expired rejected with 71
        assert_eq!(
            signer
                .verify(&tok, dom_a, Some(3), 2_001)
                .unwrap_err()
                .realtime_code(),
            Some(RealtimeErrorCode::UnauthorizedSession)
        );

        // Generation mismatch rejected with 80
        assert_eq!(
            signer
                .verify(&tok, dom_a, Some(4), 1_500)
                .unwrap_err()
                .realtime_code(),
            Some(RealtimeErrorCode::GenerationEpochMismatch)
        );

        // Tampered token rejected with 71
        let mut tampered = tok.clone();
        tampered.push('0');
        assert_eq!(
            signer
                .verify(&tampered, dom_a, Some(3), 1_500)
                .unwrap_err()
                .realtime_code(),
            Some(RealtimeErrorCode::UnauthorizedSession)
        );
    }
}

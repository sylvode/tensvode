//! Constant-time RFC 8032 Ed25519 key derivation, deterministic signing, and strict non-malleable
//! verification (`verify_strict`) backed by `ed25519-dalek`.

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};

/// Derives the 32-byte compressed Ed25519 verifying key from a 32-byte secret seed.
#[must_use]
pub fn ed25519_public_key(seed: &[u8; 32]) -> [u8; 32] {
    let signing_key = SigningKey::from_bytes(seed);
    signing_key.verifying_key().to_bytes()
}

/// Deterministically signs `msg` with 32-byte Ed25519 `seed` per RFC 8032.
#[must_use]
pub fn ed25519_sign(seed: &[u8; 32], msg: &[u8]) -> [u8; 64] {
    let signing_key = SigningKey::from_bytes(seed);
    signing_key.sign(msg).to_bytes()
}

/// Strictly verifies an Ed25519 signature (`verify_strict` rejects small-order keys & malleable `R`/`S`).
#[must_use]
pub fn ed25519_verify(public_key: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool {
    let Ok(vk) = VerifyingKey::from_bytes(public_key) else {
        return false;
    };
    let signature = Signature::from_bytes(sig);
    vk.verify_strict(msg, &signature).is_ok()
}

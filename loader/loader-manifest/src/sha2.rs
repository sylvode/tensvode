//! Hardware-accelerated RFC 6234 SHA-256 / SHA-512, RFC 2104 HMAC-SHA256, and RFC 5869 HKDF-SHA256
//! backed by the audited RustCrypto crates (`sha2`, `hmac`, `hkdf`).

use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256, Sha512};

type HmacSha256 = Hmac<Sha256>;

/// Computes RFC 6234 SHA-256 digest via RustCrypto `sha2::Sha256`.
#[must_use]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest = hasher.finalize();
    let mut out = [0_u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Computes RFC 6234 SHA-512 digest via RustCrypto `sha2::Sha512`.
#[must_use]
pub fn sha512(data: &[u8]) -> [u8; 64] {
    let mut hasher = Sha512::new();
    hasher.update(data);
    let digest = hasher.finalize();
    let mut out = [0_u8; 64];
    out.copy_from_slice(&digest);
    out
}

/// Computes RFC 2104 HMAC-SHA256 via RustCrypto `hmac::Hmac<Sha256>`.
#[must_use]
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut out = [0_u8; 32];
    if let Ok(mut mac) = HmacSha256::new_from_slice(key) {
        mac.update(msg);
        let bytes = mac.finalize().into_bytes();
        out.copy_from_slice(&bytes);
    }
    out
}

/// Computes RFC 5869 HKDF-SHA256 32-byte key derivation via RustCrypto `hkdf::Hkdf<Sha256>`.
#[must_use]
pub fn hkdf_sha256_32(ikm: &[u8], salt: &[u8], info: &[u8]) -> [u8; 32] {
    let hk = Hkdf::<Sha256>::new(Some(salt), ikm);
    let mut okm = [0_u8; 32];
    // 32 bytes <= 255 * HashLen (8160 bytes), so `expand` is mathematically infallible for 32B OKM.
    let _ = hk.expand(info, &mut okm);
    okm
}

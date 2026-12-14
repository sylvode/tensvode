//! Hardware-accelerated RFC 6234 SHA-256 / SHA-512, RFC 2104 HMAC-SHA256, and RFC 5869 HKDF-SHA256
//! backed by the audited RustCrypto crates (`sha2`, `hmac`, `hkdf`).

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256, Sha512};

type HmacSha256 = Hmac<Sha256>;

/// Streaming RFC 6234 SHA-256 hasher backed by RustCrypto `sha2::Sha256`.
#[derive(Clone, Default)]
pub struct Sha256Stream {
    inner: Sha256,
}

impl Sha256Stream {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Sha256::new(),
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.inner.update(data);
    }

    #[must_use]
    pub fn finalize(self) -> [u8; 32] {
        let digest = self.inner.finalize();
        let mut out = [0_u8; 32];
        out.copy_from_slice(&digest);
        out
    }

    #[must_use]
    pub fn finalize_hex(self) -> String {
        hex_lower(&self.finalize())
    }
}

/// Formats bytes as lowercase hexadecimal.
#[must_use]
pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Streams a file in 1 MiB chunks through `Sha256Stream` and returns `(byte_len, digest)`.
pub fn sha256_file(path: &Path) -> io::Result<(u64, [u8; 32])> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256Stream::new();
    let mut buf = vec![0_u8; 1024 * 1024];
    let mut total = 0_u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }
    Ok((total, hasher.finalize()))
}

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

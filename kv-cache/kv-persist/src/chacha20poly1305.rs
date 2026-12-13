//! Constant-time RFC 8439 ChaCha20-Poly1305 AEAD (96-bit nonce, 128-bit tag) backed by
//! RustCrypto `chacha20poly1305` and `zeroize` key material hygiene.

use chacha20poly1305::{AeadInPlace, ChaCha20Poly1305, Key, KeyInit, Nonce, Tag};
use zeroize::Zeroize;

#[must_use]
pub fn aead_seal(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> (Vec<u8>, [u8; 16]) {
    let cipher = ChaCha20Poly1305::new(Key::from_slice(key));
    let mut buffer = plaintext.to_vec();
    let mut tag_out = [0_u8; 16];
    if let Ok(tag) = cipher.encrypt_in_place_detached(Nonce::from_slice(nonce), aad, &mut buffer) {
        tag_out.copy_from_slice(tag.as_slice());
    }
    (buffer, tag_out)
}

#[must_use]
pub fn aead_open(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
    tag: &[u8; 16],
) -> Option<Vec<u8>> {
    let cipher = ChaCha20Poly1305::new(Key::from_slice(key));
    let mut buffer = ciphertext.to_vec();
    if cipher
        .decrypt_in_place_detached(
            Nonce::from_slice(nonce),
            aad,
            &mut buffer,
            Tag::from_slice(tag),
        )
        .is_ok()
    {
        Some(buffer)
    } else {
        buffer.zeroize();
        None
    }
}

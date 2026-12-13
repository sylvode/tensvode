//! `tensvode-export-manifest` — Canonical `tv-manifest.json` builder, multi-shard SHA-256 digest
//! aggregator, detached Ed25519 `tv-manifest.json.sig` signer, and immediate self-verification.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_manifest::ed25519::{ed25519_public_key, ed25519_sign, ed25519_verify};
use tensvode_loader_manifest::sha2::sha256;
use tensvode_loader_manifest::{ArtifactManifest, ShardDigestEntry, hex_encode};

#[derive(Clone, Debug)]
pub struct SignedManifestBundle {
    pub manifest: ArtifactManifest,
    pub canonical_json: String,
    pub detached_sig_hex: String,
    pub signer_pubkey: [u8; 32],
}

impl SignedManifestBundle {
    /// Verifies this bundle's detached Ed25519 signature against `self.signer_pubkey` before disk commit!
    pub fn self_verify_signature(&self) -> CoreResult<()> {
        let sig_arr = decode_sig_hex_64(&self.detached_sig_hex)?;
        if !ed25519_verify(
            &self.signer_pubkey,
            self.canonical_json.as_bytes(),
            &sig_arr,
        ) {
            return Err(CoreError::ArtifactVerify(
                "SignedManifestBundle failed detached Ed25519 self-verification",
            ));
        }
        Ok(())
    }
}

fn decode_sig_hex_64(hex: &str) -> CoreResult<[u8; 64]> {
    let trimmed = hex.trim();
    if trimmed.len() != 128 {
        return Err(CoreError::ArtifactVerify(
            "detached Ed25519 hex signature must be 128 hex chars",
        ));
    }
    let mut out = [0_u8; 64];
    for (idx, dst) in out.iter_mut().enumerate() {
        let byte = u8::from_str_radix(&trimmed[idx * 2..idx * 2 + 2], 16)
            .map_err(|_| CoreError::ArtifactVerify("invalid hex in detached signature"))?;
        *dst = byte;
    }
    Ok(out)
}

#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_and_sign_manifest(
    model_family: &str,
    key_id: &str,
    embedding_space_id: &str,
    classify_temperature: f32,
    anomaly_threshold: f32,
    shard_filename: &str,
    shard_bytes: &[u8],
    signing_seed: &[u8; 32],
) -> SignedManifestBundle {
    build_and_sign_multishard_manifest(
        model_family,
        key_id,
        embedding_space_id,
        classify_temperature,
        anomaly_threshold,
        b"tv-micro-sec-tokenizer-v1",
        &[(shard_filename, shard_bytes)],
        signing_seed,
    )
}

#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_and_sign_multishard_manifest(
    model_family: &str,
    key_id: &str,
    embedding_space_id: &str,
    classify_temperature: f32,
    anomaly_threshold: f32,
    tokenizer_bytes: &[u8],
    shards: &[(&str, &[u8])],
    signing_seed: &[u8; 32],
) -> SignedManifestBundle {
    let tok_sha = hex_encode(&sha256(tokenizer_bytes));
    let shard_entries: Vec<ShardDigestEntry> = shards
        .iter()
        .map(|(fname, bytes)| ShardDigestEntry {
            filename: (*fname).to_string(),
            byte_len: bytes.len(),
            sha256_hex: hex_encode(&sha256(bytes)),
        })
        .collect();

    let manifest = ArtifactManifest {
        schema_version: 1,
        model_family: model_family.to_string(),
        key_id: key_id.to_string(),
        embedding_space_id: embedding_space_id.to_string(),
        classify_temperature,
        anomaly_threshold,
        tokenizer_sha256_hex: tok_sha,
        shards: shard_entries,
    };
    let canonical_json = manifest.to_canonical_json();
    let sig = ed25519_sign(signing_seed, canonical_json.as_bytes());
    let pubkey = ed25519_public_key(signing_seed);
    SignedManifestBundle {
        manifest,
        canonical_json,
        detached_sig_hex: hex_encode(&sig),
        signer_pubkey: pubkey,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn multishard_signed_manifest_passes_ed25519_self_verify_and_detects_1byte_tamper() {
        let seed = [0x42_u8; 32];
        let mut bundle = build_and_sign_multishard_manifest(
            "tv-micro-sec-hybrid",
            "sylvode-prod-k1",
            "sylvode-sec-emb-v1",
            1.0,
            0.75,
            b"tok-v1",
            &[
                ("model-00001.safetensors", b"weights-a"),
                ("model-00002.safetensors", b"weights-b"),
            ],
            &seed,
        );
        bundle.self_verify_signature().unwrap();
        assert_eq!(bundle.manifest.shards.len(), 2);

        bundle.canonical_json.push(' ');
        assert!(bundle.self_verify_signature().is_err());
    }
}

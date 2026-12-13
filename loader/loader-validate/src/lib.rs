//! `tensvode-loader-validate` — Trust-root Ed25519 signature check, key revocation check,
//! and TOCTOU-free shard SHA-256 validation.

use std::collections::HashMap;
use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_manifest::ed25519::ed25519_verify;
use tensvode_loader_manifest::{ArtifactManifest, hex_decode_exact};
use tensvode_loader_mmap::{VerifiedArtifactBacking, load_external_path_managed};

#[derive(Clone, Debug, Default)]
pub struct TrustRootPolicy {
    trusted_keys: HashMap<String, [u8; 32]>,
    revoked_keys: Vec<String>,
    allow_unsigned_local_dev: bool,
}

impl TrustRootPolicy {
    #[must_use]
    pub fn production() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn local_unsigned_dev() -> Self {
        Self {
            trusted_keys: HashMap::new(),
            revoked_keys: Vec::new(),
            allow_unsigned_local_dev: true,
        }
    }

    pub fn add_trusted_key(&mut self, key_id: impl Into<String>, pubkey: [u8; 32]) {
        self.trusted_keys.insert(key_id.into(), pubkey);
    }

    pub fn revoke_key(&mut self, key_id: impl Into<String>) {
        self.revoked_keys.push(key_id.into());
    }

    pub fn verify_manifest_and_sig(
        &self,
        manifest_bytes: &[u8],
        detached_sig_hex: Option<&str>,
    ) -> CoreResult<ArtifactManifest> {
        let manifest = ArtifactManifest::parse_bounded(manifest_bytes)?;
        if self.revoked_keys.contains(&manifest.key_id) {
            return Err(CoreError::ArtifactVerify("signing key_id has been revoked"));
        }
        match detached_sig_hex {
            Some(sig_str) => {
                let pubkey =
                    self.trusted_keys
                        .get(&manifest.key_id)
                        .ok_or(CoreError::ArtifactVerify(
                            "manifest key_id not in configured trust root",
                        ))?;
                let sig = hex_decode_exact::<64>(sig_str)?;
                if !ed25519_verify(pubkey, manifest_bytes, &sig) {
                    return Err(CoreError::ArtifactVerify(
                        "Ed25519 detached signature verification failed",
                    ));
                }
            }
            None => {
                if !self.allow_unsigned_local_dev {
                    return Err(CoreError::ArtifactVerify(
                        "missing detached .sig in production mode",
                    ));
                }
            }
        }
        Ok(manifest)
    }
}

pub fn validate_and_load_shards_managed(
    dir: &Path,
    manifest: &ArtifactManifest,
) -> CoreResult<HashMap<String, VerifiedArtifactBacking>> {
    let mut loaded = HashMap::with_capacity(manifest.shards.len());
    for shard in &manifest.shards {
        let expected_sha = hex_decode_exact::<32>(&shard.sha256_hex)?;
        let shard_path = dir.join(&shard.filename);
        let backing = load_external_path_managed(&shard_path, shard.byte_len, &expected_sha)?;
        loaded.insert(shard.filename.clone(), backing);
    }
    Ok(loaded)
}

//! `tensvode-loader-core` — End-to-end verified artifact loading pipeline with atomic failure cleanup.

use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_manifest::ArtifactManifest;
use tensvode_loader_safetensors::ParsedSafeTensors;
use tensvode_loader_tokenizer::ByteSecurityTokenizer;
use tensvode_loader_validate::{TrustRootPolicy, validate_and_load_shards_managed};
use tensvode_loader_weights::LoadedWeightMap;

#[derive(Clone, Debug)]
pub struct LoadedArtifactBundle {
    pub manifest: ArtifactManifest,
    pub weights: LoadedWeightMap,
    pub tokenizer: ByteSecurityTokenizer,
}

pub fn load_verified_directory(
    dir: &Path,
    trust_policy: &TrustRootPolicy,
) -> CoreResult<LoadedArtifactBundle> {
    let manifest_bytes = std::fs::read(dir.join("tv-manifest.json"))
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    let sig_path = dir.join("tv-manifest.json.sig");
    let sig_opt = if sig_path.exists() {
        Some(std::fs::read_to_string(&sig_path).map_err(|e| CoreError::IoError(e.to_string()))?)
    } else {
        None
    };
    let manifest = trust_policy.verify_manifest_and_sig(&manifest_bytes, sig_opt.as_deref())?;
    let shards = validate_and_load_shards_managed(dir, &manifest)?;
    let mut merged = LoadedWeightMap::default();
    for shard in &manifest.shards {
        let backing = shards
            .get(&shard.filename)
            .ok_or(CoreError::ArtifactCorrupted(
                "missing validated shard backing",
            ))?;
        let parsed = ParsedSafeTensors::parse_and_validate(backing.as_bytes())?;
        let part = LoadedWeightMap::from_safetensors(&parsed, backing.as_bytes())?;
        for (k, v) in part.tensors {
            if merged.tensors.insert(k, v).is_some() {
                return Err(CoreError::ArtifactCorrupted(
                    "duplicate tensor across shards",
                ));
            }
        }
    }
    Ok(LoadedArtifactBundle {
        manifest,
        weights: merged,
        tokenizer: ByteSecurityTokenizer::tier0_micro_1024(),
    })
}

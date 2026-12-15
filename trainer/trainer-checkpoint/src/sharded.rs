//! Full sharded training checkpointing (`A4.05`) with per-shard SHA-256 integrity,
//! manifest-last atomic publish, strict binding verification on restore, and bit-exact resume.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_optimizer_state::ParamMomentState;

use crate::unique_sibling_tmp;

pub const SHARDED_MANIFEST_MAGIC: &[u8; 8] = b"TVSHMF02";
pub const SHARD_WEIGHTS_MAGIC: &[u8; 8] = b"TVSHWT02";
pub const SHARD_MOMENTS_MAGIC: &[u8; 8] = b"TVSHMM02";
pub const SHARD_META_MAGIC: &[u8; 8] = b"TVSHMT02";
pub const CURRENT_MANIFEST_POINTER_FILE: &str = "current_manifest.json";
pub const CURRENT_MANIFEST_POINTER_SCHEMA: &str = "tv-sharded-checkpoint-pointer/v1";

static GEN_NONCE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Fault injection point for crash-consistency testing of sharded checkpoint saves (`TV-02`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShardedSaveFaultPoint {
    /// Fail with a partial temp write while writing a shard whose basename matches (e.g. `"moments_0003.shard"`).
    WriteShard(String),
    /// Fail while fsyncing a shard whose basename matches.
    SyncShard(String),
    /// Fail while renaming a shard temp file into place.
    RenameShard(String),
    /// Fail with a partial temp write while writing the generation-local manifest.
    WriteGenManifest,
    /// Fail while fsyncing the generation-local manifest temp file.
    SyncGenManifest,
    /// Fail while renaming the generation-local manifest into place.
    RenameGenManifest,
    /// Fail while fsyncing the immutable generation directory.
    SyncGenDir,
    /// Fail with a partial temp write while writing `current_manifest.json`.
    WriteManifestPointer,
    /// Fail while fsyncing the `current_manifest.json` temp file.
    SyncManifestPointer,
    /// Fail immediately before atomically renaming `current_manifest.json`.
    RenameManifestPointer,
    /// Fail immediately AFTER `current_manifest.json` is atomically renamed (during parent dir fsync).
    AfterCommitSyncParentDir,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CurrentManifestPointer {
    generation: u64,
    generation_dir: String,
    manifest_rel_path: String,
    manifest_sha256_hex: String,
    global_step: u64,
}

/// Default required checkpoint slots verified prior to returning restored state.
pub const DEFAULT_REQUIRED_SLOTS: &[&str] = &[
    "master_weights",
    "alias_table",
    "adamw_moments",
    "per_param_active_steps",
    "amp_scaler",
    "sampler_cursor",
    "router_subnet_masks",
    "predictor_bridge_weights",
    "rng_streams",
];

/// Parallel topology recorded in the sharded checkpoint manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointTopology {
    pub dp_size: usize,
    pub tp_size: usize,
    pub cp_size: usize,
    pub rank: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CheckpointShardKind {
    MasterWeights = 1,
    AdamWMoments = 2,
    MetadataState = 3,
}

impl CheckpointShardKind {
    fn from_u8(v: u8) -> CoreResult<Self> {
        match v {
            1 => Ok(Self::MasterWeights),
            2 => Ok(Self::AdamWMoments),
            3 => Ok(Self::MetadataState),
            _ => Err(CoreError::ArtifactCorrupted(
                "unknown checkpoint shard kind",
            )),
        }
    }
}

/// One integrity-verified shard file entry inside [`ShardedCheckpointManifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointShardEntry {
    pub file_name: String,
    pub kind: CheckpointShardKind,
    pub byte_len: u64,
    pub sha256_hex: String,
}

/// Expected identity bindings required when restoring a sharded checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointRestoreBinding {
    pub expected_graph_digest: String,
    pub expected_plan_digest: String,
    pub expected_dataset_digest: String,
    pub expected_topology: CheckpointTopology,
    pub required_slots: Vec<String>,
}

impl CheckpointRestoreBinding {
    #[must_use]
    pub fn with_default_slots(
        graph_digest: impl Into<String>,
        plan_digest: impl Into<String>,
        dataset_digest: impl Into<String>,
        topology: CheckpointTopology,
    ) -> Self {
        Self {
            expected_graph_digest: graph_digest.into(),
            expected_plan_digest: plan_digest.into(),
            expected_dataset_digest: dataset_digest.into(),
            expected_topology: topology,
            required_slots: DEFAULT_REQUIRED_SLOTS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }
}

/// Complete serializable training state persisted atomically across integrity-checked shards.
#[derive(Clone, Debug, PartialEq)]
pub struct ShardedCheckpointState {
    pub global_step: u64,
    pub graph_digest: String,
    pub plan_digest: String,
    pub dataset_digest: String,
    pub topology: CheckpointTopology,
    pub master_weights: BTreeMap<ParamId, Vec<f32>>,
    /// Logical ParamId -> `(canonical_storage_id, ownership_or_alias_label)`.
    pub alias_table: BTreeMap<ParamId, (ParamId, String)>,
    pub optimizer_global_step: u64,
    pub adamw_moments: BTreeMap<ParamId, ParamMomentState>,
    pub per_param_active_steps: BTreeMap<ParamId, u64>,
    pub amp_scale: f64,
    pub amp_consecutive_finite: u64,
    pub amp_growth_interval: u64,
    pub sampler_epoch: u64,
    pub sampler_cursor: usize,
    pub sampler_permutation: Vec<usize>,
    pub router_subnet_masks: BTreeMap<String, Vec<bool>>,
    pub predictor_bridge_weights: BTreeMap<String, Vec<f32>>,
    pub rng_streams: BTreeMap<String, u64>,
}

/// Atomic manifest written LAST after every shard file is fsynced and SHA-256 verified (`A4.05`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardedCheckpointManifest {
    pub schema_version: u32,
    pub global_step: u64,
    pub graph_digest: String,
    pub plan_digest: String,
    pub dataset_digest: String,
    pub topology: CheckpointTopology,
    pub present_slots: Vec<String>,
    pub shards: Vec<CheckpointShardEntry>,
    pub manifest_sha256_hex: String,
}

impl ShardedCheckpointManifest {
    /// Atomically publishes a full sharded checkpoint into `dir`:
    /// 1. Allocates a brand-new IMMUTABLE generation-scoped directory `gen_{gen:08}_{nonce}/`
    ///    so a new save NEVER writes to, truncates, or overwrites any file of a previous generation.
    /// 2. Writes each shard via temp file + `File::sync_all()` + rename inside the generation dir,
    ///    then verifies every shard's on-disk byte length and SHA-256 checksum.
    /// 3. Writes & fsyncs `gen_.../manifest.tvckpt`, verifies it, and fsyncs the generation dir.
    /// 4. Atomically updates `current_manifest.json` via temp file + `File::sync_all()` +
    ///    `fs::rename` + parent dir fsync.
    /// 5. Only AFTER the new pointer is safely committed, reclaims stale unreferenced generations
    ///    older than the immediately preceding committed generation.
    pub fn save_sharded_atomic(
        state: &ShardedCheckpointState,
        dir: &Path,
        max_shard_bytes: usize,
    ) -> CoreResult<Self> {
        Self::save_sharded_atomic_with_fault(state, dir, max_shard_bytes, None)
    }

    /// Fault-injectable implementation of [`Self::save_sharded_atomic`] for crash-consistency tests.
    pub fn save_sharded_atomic_with_fault(
        state: &ShardedCheckpointState,
        dir: &Path,
        max_shard_bytes: usize,
        fault: Option<&ShardedSaveFaultPoint>,
    ) -> CoreResult<Self> {
        validate_state_for_save(state)?;
        let shard_limit = max_shard_bytes.max(128);
        fs::create_dir_all(dir).map_err(|e| {
            CoreError::IoError(format!("mkdir sharded ckpt {}: {e}", dir.display()))
        })?;

        let prev_pointer = read_current_pointer_if_present(dir)?;
        let next_generation = prev_pointer
            .as_ref()
            .map_or(1_u64, |p| p.generation.saturating_add(1));
        let (gen_dir_name, gen_dir_path) = create_immutable_generation_dir(dir, next_generation)?;

        let mut shards: Vec<CheckpointShardEntry> = Vec::new();
        let mut shard_seq = 0_usize;

        // 1. Master weights shards (isolated inside immutable generation directory)
        let weight_groups = partition_weights(&state.master_weights, shard_limit);
        for grp in weight_groups {
            let shard_base = format!("weights_{shard_seq:04}.shard");
            shard_seq += 1;
            let bytes = encode_weights_shard(&grp);
            let sha = write_verify_and_hash_shard(&gen_dir_path, &shard_base, &bytes, fault)?;
            shards.push(CheckpointShardEntry {
                file_name: format!("{gen_dir_name}/{shard_base}"),
                kind: CheckpointShardKind::MasterWeights,
                byte_len: bytes.len() as u64,
                sha256_hex: sha,
            });
        }

        // 2. AdamW moments shards
        let moment_groups = partition_moments(&state.adamw_moments, shard_limit);
        for grp in moment_groups {
            let shard_base = format!("moments_{shard_seq:04}.shard");
            shard_seq += 1;
            let bytes = encode_moments_shard(&grp);
            let sha = write_verify_and_hash_shard(&gen_dir_path, &shard_base, &bytes, fault)?;
            shards.push(CheckpointShardEntry {
                file_name: format!("{gen_dir_name}/{shard_base}"),
                kind: CheckpointShardKind::AdamWMoments,
                byte_len: bytes.len() as u64,
                sha256_hex: sha,
            });
        }

        // 3. Metadata shard (alias table, active steps, AMP, sampler cursor+perm, masks, predictor/bridge, ALL RNGs)
        let meta_base = format!("meta_{shard_seq:04}.shard");
        let meta_bytes = encode_meta_shard(state)?;
        let meta_sha = write_verify_and_hash_shard(&gen_dir_path, &meta_base, &meta_bytes, fault)?;
        shards.push(CheckpointShardEntry {
            file_name: format!("{gen_dir_name}/{meta_base}"),
            kind: CheckpointShardKind::MetadataState,
            byte_len: meta_bytes.len() as u64,
            sha256_hex: meta_sha,
        });

        // Re-verify EVERY shard file on disk (length + SHA-256) prior to publishing manifest!
        verify_all_shards_on_disk(dir, &shards)?;

        let present_slots: Vec<String> = DEFAULT_REQUIRED_SLOTS
            .iter()
            .map(|s| (*s).to_string())
            .collect();

        let mut manifest = Self {
            schema_version: 2,
            global_step: state.global_step,
            graph_digest: state.graph_digest.clone(),
            plan_digest: state.plan_digest.clone(),
            dataset_digest: state.dataset_digest.clone(),
            topology: state.topology,
            present_slots,
            shards,
            manifest_sha256_hex: String::new(),
        };
        let (manifest_bytes, manifest_sha) = encode_manifest(&manifest)?;
        manifest.manifest_sha256_hex = manifest_sha.clone();

        // 4. Write & fsync manifest into temp file inside the immutable generation directory,
        //    rename into gen_.../manifest.tvckpt, verify on disk, and fsync generation dir!
        let gen_manifest_dst = gen_dir_path.join("manifest.tvckpt");
        let gen_manifest_tmp = unique_sibling_tmp(&gen_manifest_dst, "manifest.tmp");
        write_sync_rename_file(
            &gen_manifest_tmp,
            &gen_manifest_dst,
            &manifest_bytes,
            matches!(fault, Some(ShardedSaveFaultPoint::WriteGenManifest)),
            matches!(fault, Some(ShardedSaveFaultPoint::SyncGenManifest)),
            matches!(fault, Some(ShardedSaveFaultPoint::RenameGenManifest)),
            "generation manifest",
        )?;
        let readback_manifest = fs::read(&gen_manifest_dst)
            .map_err(|e| CoreError::IoError(format!("verify generation manifest readback: {e}")))?;
        let verified_manifest = decode_manifest(&readback_manifest)?;
        if verified_manifest.manifest_sha256_hex != manifest_sha {
            return Err(CoreError::ArtifactVerify(
                "generation manifest readback SHA-256 mismatch",
            ));
        }
        if matches!(fault, Some(ShardedSaveFaultPoint::SyncGenDir)) {
            return Err(CoreError::IoError(
                "injected fault while fsyncing checkpoint generation dir".to_string(),
            ));
        }
        sync_dir(&gen_dir_path)?;

        // 5. Atomically update current_manifest.json pointer via temp + sync_all + rename + parent dir fsync!
        let pointer = CurrentManifestPointer {
            generation: next_generation,
            generation_dir: gen_dir_name.clone(),
            manifest_rel_path: format!("{gen_dir_name}/manifest.tvckpt"),
            manifest_sha256_hex: manifest_sha,
            global_step: state.global_step,
        };
        let pointer_bytes = encode_pointer_json(&pointer);
        let pointer_dst = dir.join(CURRENT_MANIFEST_POINTER_FILE);
        let pointer_tmp = unique_sibling_tmp(&pointer_dst, "pointer.tmp");
        write_sync_rename_file(
            &pointer_tmp,
            &pointer_dst,
            &pointer_bytes,
            matches!(fault, Some(ShardedSaveFaultPoint::WriteManifestPointer)),
            matches!(fault, Some(ShardedSaveFaultPoint::SyncManifestPointer)),
            matches!(fault, Some(ShardedSaveFaultPoint::RenameManifestPointer)),
            "current_manifest.json",
        )?;
        if matches!(fault, Some(ShardedSaveFaultPoint::AfterCommitSyncParentDir)) {
            return Err(CoreError::IoError(
                "injected fault after current_manifest.json atomic rename".to_string(),
            ));
        }
        sync_dir(dir)?;

        // 6. Only AFTER the new pointer is committed and parent dir fsynced, GC unreferenced
        //    generations older than the immediately preceding committed generation.
        let keep_prev = prev_pointer.as_ref().map(|p| p.generation_dir.as_str());
        gc_stale_generations(dir, &gen_dir_name, keep_prev);

        Ok(manifest)
    }

    /// Loads the committed sharded checkpoint via `current_manifest.json` (or legacy `manifest.tvckpt`),
    /// verifies manifest SHA-256, graph/plan/dataset/topology bindings, required slots, and EVERY
    /// shard's exact byte length & SHA-256 before returning restored state!
    pub fn load_sharded_verified(
        dir: &Path,
        binding: &CheckpointRestoreBinding,
    ) -> CoreResult<(Self, ShardedCheckpointState)> {
        let (manifest_path, expected_pointer_sha, expected_pointer_step) =
            if let Some(ptr) = read_current_pointer_if_present(dir)? {
                validate_safe_rel_path(&ptr.manifest_rel_path)?;
                (
                    dir.join(&ptr.manifest_rel_path),
                    Some(ptr.manifest_sha256_hex),
                    Some(ptr.global_step),
                )
            } else {
                (dir.join("manifest.tvckpt"), None, None)
            };

        let raw_manifest = fs::read(&manifest_path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", manifest_path.display())))?;
        let manifest = decode_manifest(&raw_manifest)?;
        if let Some(exp_sha) = expected_pointer_sha {
            if manifest.manifest_sha256_hex != exp_sha {
                return Err(CoreError::ArtifactVerify(
                    "current_manifest.json SHA-256 does not match target manifest.tvckpt",
                ));
            }
        }
        if let Some(exp_step) = expected_pointer_step {
            if manifest.global_step != exp_step {
                return Err(CoreError::ArtifactVerify(
                    "current_manifest.json global_step does not match target manifest.tvckpt",
                ));
            }
        }

        // Verify graph, plan, dataset digests and topology BEFORE trusting any shard payload!
        if manifest.graph_digest != binding.expected_graph_digest {
            return Err(digest_mismatch_err(
                "graph_digest",
                &binding.expected_graph_digest,
                &manifest.graph_digest,
            ));
        }
        if manifest.plan_digest != binding.expected_plan_digest {
            return Err(digest_mismatch_err(
                "plan_digest",
                &binding.expected_plan_digest,
                &manifest.plan_digest,
            ));
        }
        if manifest.dataset_digest != binding.expected_dataset_digest {
            return Err(digest_mismatch_err(
                "dataset_digest",
                &binding.expected_dataset_digest,
                &manifest.dataset_digest,
            ));
        }
        if manifest.topology != binding.expected_topology {
            return Err(CoreError::ArtifactVerify(
                "checkpoint parallel topology mismatch (explicit resharding required)",
            ));
        }

        let present_set: BTreeSet<&str> =
            manifest.present_slots.iter().map(String::as_str).collect();
        for req in &binding.required_slots {
            if !present_set.contains(req.as_str()) {
                return Err(CoreError::ArtifactCorrupted(
                    "sharded checkpoint missing required state slot",
                ));
            }
        }

        let mut master_weights = BTreeMap::new();
        let mut adamw_moments = BTreeMap::new();
        let mut meta_decoded: Option<MetaDecoded> = None;

        for entry in &manifest.shards {
            validate_safe_rel_path(&entry.file_name)?;
            let shard_path = dir.join(&entry.file_name);
            let raw_shard = fs::read(&shard_path).map_err(|_| {
                CoreError::ArtifactCorrupted("missing shard referenced by checkpoint manifest")
            })?;
            if raw_shard.len() as u64 != entry.byte_len {
                return Err(CoreError::ArtifactCorrupted(
                    "truncated or size-mismatched checkpoint shard",
                ));
            }
            let actual_sha = hex_lower(&sha256_bytes(&raw_shard));
            if actual_sha != entry.sha256_hex {
                return Err(CoreError::ArtifactVerify(
                    "checkpoint shard SHA-256 mismatch (corrupt shard)",
                ));
            }
            match entry.kind {
                CheckpointShardKind::MasterWeights => {
                    decode_weights_shard(&raw_shard, &mut master_weights)?;
                }
                CheckpointShardKind::AdamWMoments => {
                    decode_moments_shard(&raw_shard, &mut adamw_moments)?;
                }
                CheckpointShardKind::MetadataState => {
                    if meta_decoded.is_some() {
                        return Err(CoreError::ArtifactCorrupted(
                            "duplicate metadata shard in checkpoint manifest",
                        ));
                    }
                    meta_decoded = Some(decode_meta_shard(&raw_shard)?);
                }
            }
        }

        let meta = meta_decoded.ok_or(CoreError::ArtifactCorrupted(
            "checkpoint manifest missing metadata shard",
        ))?;

        let state = ShardedCheckpointState {
            global_step: manifest.global_step,
            graph_digest: manifest.graph_digest.clone(),
            plan_digest: manifest.plan_digest.clone(),
            dataset_digest: manifest.dataset_digest.clone(),
            topology: manifest.topology,
            master_weights,
            alias_table: meta.alias_table,
            optimizer_global_step: meta.optimizer_global_step,
            adamw_moments,
            per_param_active_steps: meta.per_param_active_steps,
            amp_scale: meta.amp_scale,
            amp_consecutive_finite: meta.amp_consecutive_finite,
            amp_growth_interval: meta.amp_growth_interval,
            sampler_epoch: meta.sampler_epoch,
            sampler_cursor: meta.sampler_cursor,
            sampler_permutation: meta.sampler_permutation,
            router_subnet_masks: meta.router_subnet_masks,
            predictor_bridge_weights: meta.predictor_bridge_weights,
            rng_streams: meta.rng_streams,
        };
        Ok((manifest, state))
    }
}

struct MetaDecoded {
    alias_table: BTreeMap<ParamId, (ParamId, String)>,
    optimizer_global_step: u64,
    per_param_active_steps: BTreeMap<ParamId, u64>,
    amp_scale: f64,
    amp_consecutive_finite: u64,
    amp_growth_interval: u64,
    sampler_epoch: u64,
    sampler_cursor: usize,
    sampler_permutation: Vec<usize>,
    router_subnet_masks: BTreeMap<String, Vec<bool>>,
    predictor_bridge_weights: BTreeMap<String, Vec<f32>>,
    rng_streams: BTreeMap<String, u64>,
}

fn validate_state_for_save(state: &ShardedCheckpointState) -> CoreResult<()> {
    if state.graph_digest.trim().is_empty()
        || state.plan_digest.trim().is_empty()
        || state.dataset_digest.trim().is_empty()
    {
        return Err(CoreError::Config(
            "sharded checkpoint requires non-empty graph, plan, and dataset digests",
        ));
    }
    if !state.amp_scale.is_finite() || state.amp_scale <= 0.0 {
        return Err(CoreError::NumericalFault("invalid AMP scale in checkpoint"));
    }
    for w in state.master_weights.values() {
        if w.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite master weight in sharded checkpoint",
            ));
        }
    }
    for m in state.adamw_moments.values() {
        if m.exp_avg.len() != m.exp_avg_sq.len()
            || m.exp_avg.iter().any(|v| !v.is_finite())
            || m.exp_avg_sq.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(CoreError::NumericalFault(
                "invalid AdamW moments in sharded checkpoint",
            ));
        }
    }
    for w in state.predictor_bridge_weights.values() {
        if w.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite predictor/bridge weight in sharded checkpoint",
            ));
        }
    }
    Ok(())
}

fn write_verify_and_hash_shard(
    gen_dir: &Path,
    shard_base: &str,
    bytes: &[u8],
    fault: Option<&ShardedSaveFaultPoint>,
) -> CoreResult<String> {
    let dst = gen_dir.join(shard_base);
    let tmp = unique_sibling_tmp(&dst, "shard.tmp");
    let fail_write = matches!(
        fault,
        Some(ShardedSaveFaultPoint::WriteShard(target)) if target == shard_base
    );
    let fail_sync = matches!(
        fault,
        Some(ShardedSaveFaultPoint::SyncShard(target)) if target == shard_base
    );
    let fail_rename = matches!(
        fault,
        Some(ShardedSaveFaultPoint::RenameShard(target)) if target == shard_base
    );
    write_sync_rename_file(
        &tmp,
        &dst,
        bytes,
        fail_write,
        fail_sync,
        fail_rename,
        shard_base,
    )?;
    let expected_sha = hex_lower(&sha256_bytes(bytes));
    let on_disk = fs::read(&dst)
        .map_err(|e| CoreError::IoError(format!("verify shard {shard_base} readback: {e}")))?;
    if on_disk.len() != bytes.len() || hex_lower(&sha256_bytes(&on_disk)) != expected_sha {
        return Err(CoreError::ArtifactVerify(
            "checkpoint shard readback verification failed after write",
        ));
    }
    Ok(expected_sha)
}

fn write_sync_rename_file(
    tmp_path: &Path,
    dst_path: &Path,
    bytes: &[u8],
    fail_write: bool,
    fail_sync: bool,
    fail_rename: bool,
    label: &str,
) -> CoreResult<()> {
    {
        let mut file = fs::File::create(tmp_path)
            .map_err(|e| CoreError::IoError(format!("create temp for {label}: {e}")))?;
        if fail_write {
            let partial = bytes.len() / 2;
            let _ = file.write_all(&bytes[..partial]);
            return Err(CoreError::IoError(format!(
                "injected write failure for {label}"
            )));
        }
        file.write_all(bytes)
            .map_err(|e| CoreError::IoError(format!("write temp for {label}: {e}")))?;
        if fail_sync {
            return Err(CoreError::IoError(format!(
                "injected sync_all failure for {label}"
            )));
        }
        file.sync_all()
            .map_err(|e| CoreError::IoError(format!("sync_all temp for {label}: {e}")))?;
    }
    if fail_rename {
        return Err(CoreError::IoError(format!(
            "injected rename failure for {label}"
        )));
    }
    fs::rename(tmp_path, dst_path)
        .map_err(|e| CoreError::IoError(format!("rename temp into {label}: {e}")))?;
    Ok(())
}

fn verify_all_shards_on_disk(dir: &Path, shards: &[CheckpointShardEntry]) -> CoreResult<()> {
    for entry in shards {
        validate_safe_rel_path(&entry.file_name)?;
        let path = dir.join(&entry.file_name);
        let raw = fs::read(&path).map_err(|e| {
            CoreError::IoError(format!("verify shard {} on disk: {e}", entry.file_name))
        })?;
        if raw.len() as u64 != entry.byte_len {
            return Err(CoreError::ArtifactCorrupted(
                "checkpoint shard byte length mismatch prior to pointer commit",
            ));
        }
        if hex_lower(&sha256_bytes(&raw)) != entry.sha256_hex {
            return Err(CoreError::ArtifactVerify(
                "checkpoint shard SHA-256 mismatch prior to pointer commit",
            ));
        }
    }
    Ok(())
}

fn create_immutable_generation_dir(root: &Path, generation: u64) -> CoreResult<(String, PathBuf)> {
    let pid = u64::from(std::process::id());
    for _ in 0..1024 {
        let seq = GEN_NONCE_SEQ.fetch_add(1, Ordering::Relaxed);
        let nonce = (pid << 32) ^ seq;
        let gen_name = format!("gen_{generation:08}_{nonce:016x}");
        let gen_path = root.join(&gen_name);
        match fs::create_dir(&gen_path) {
            Ok(()) => return Ok((gen_name, gen_path)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(CoreError::IoError(format!(
                    "create checkpoint generation dir {}: {e}",
                    gen_path.display()
                )));
            }
        }
    }
    Err(CoreError::IoError(
        "exhausted attempts to allocate unique checkpoint generation dir".to_string(),
    ))
}

#[cfg(unix)]
fn sync_dir(dir: &Path) -> CoreResult<()> {
    let handle = fs::File::open(dir)
        .map_err(|e| CoreError::IoError(format!("open dir {} for fsync: {e}", dir.display())))?;
    handle
        .sync_all()
        .map_err(|e| CoreError::IoError(format!("fsync dir {}: {e}", dir.display())))?;
    Ok(())
}

#[cfg(not(unix))]
fn sync_dir(_dir: &Path) -> CoreResult<()> {
    Ok(())
}

fn validate_safe_rel_path(rel: &str) -> CoreResult<()> {
    if rel.is_empty() || rel.contains('\\') || rel.starts_with('/') {
        return Err(CoreError::ArtifactCorrupted(
            "invalid relative path in sharded checkpoint",
        ));
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(CoreError::ArtifactCorrupted(
            "absolute path forbidden in sharded checkpoint",
        ));
    }
    for comp in p.components() {
        if !matches!(comp, Component::Normal(_)) {
            return Err(CoreError::ArtifactCorrupted(
                "non-normal path component forbidden in sharded checkpoint",
            ));
        }
    }
    Ok(())
}

fn encode_pointer_json(ptr: &CurrentManifestPointer) -> Vec<u8> {
    format!(
        "{{\n  \"schema\": \"{CURRENT_MANIFEST_POINTER_SCHEMA}\",\n  \"generation\": {},\n  \"generation_dir\": \"{}\",\n  \"manifest_rel_path\": \"{}\",\n  \"manifest_sha256_hex\": \"{}\",\n  \"global_step\": {}\n}}\n",
        ptr.generation,
        ptr.generation_dir,
        ptr.manifest_rel_path,
        ptr.manifest_sha256_hex,
        ptr.global_step,
    )
    .into_bytes()
}

fn decode_pointer_json(raw: &[u8]) -> CoreResult<CurrentManifestPointer> {
    let text = std::str::from_utf8(raw)
        .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 in current_manifest.json"))?;
    let trimmed = text.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err(CoreError::ArtifactCorrupted(
            "malformed JSON object in current_manifest.json",
        ));
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut schema: Option<String> = None;
    let mut generation: Option<u64> = None;
    let mut generation_dir: Option<String> = None;
    let mut manifest_rel_path: Option<String> = None;
    let mut manifest_sha256_hex: Option<String> = None;
    let mut global_step: Option<u64> = None;

    for raw_entry in inner.split(',') {
        let entry = raw_entry.trim();
        if entry.is_empty() {
            continue;
        }
        let (k_raw, v_raw) = entry.split_once(':').ok_or(CoreError::ArtifactCorrupted(
            "missing colon in current_manifest.json",
        ))?;
        let key = parse_json_plain_str(k_raw.trim())?;
        let val = v_raw.trim();
        match key.as_str() {
            "schema" => schema = Some(parse_json_plain_str(val)?),
            "generation" => {
                generation = Some(val.parse::<u64>().map_err(|_| {
                    CoreError::ArtifactCorrupted("invalid generation in current_manifest.json")
                })?);
            }
            "generation_dir" => generation_dir = Some(parse_json_plain_str(val)?),
            "manifest_rel_path" => manifest_rel_path = Some(parse_json_plain_str(val)?),
            "manifest_sha256_hex" => manifest_sha256_hex = Some(parse_json_plain_str(val)?),
            "global_step" => {
                global_step = Some(val.parse::<u64>().map_err(|_| {
                    CoreError::ArtifactCorrupted("invalid global_step in current_manifest.json")
                })?);
            }
            _ => {}
        }
    }

    let schema_val = schema.ok_or(CoreError::ArtifactCorrupted(
        "missing schema in current_manifest.json",
    ))?;
    if schema_val != CURRENT_MANIFEST_POINTER_SCHEMA {
        return Err(CoreError::ArtifactCorrupted(
            "unsupported schema in current_manifest.json",
        ));
    }
    let gen_num = generation.ok_or(CoreError::ArtifactCorrupted(
        "missing generation in current_manifest.json",
    ))?;
    if gen_num == 0 {
        return Err(CoreError::ArtifactCorrupted(
            "zero generation in current_manifest.json",
        ));
    }
    let gen_dir = generation_dir.ok_or(CoreError::ArtifactCorrupted(
        "missing generation_dir in current_manifest.json",
    ))?;
    validate_safe_rel_path(&gen_dir)?;
    let rel_path = manifest_rel_path.ok_or(CoreError::ArtifactCorrupted(
        "missing manifest_rel_path in current_manifest.json",
    ))?;
    validate_safe_rel_path(&rel_path)?;
    let sha_hex = manifest_sha256_hex.ok_or(CoreError::ArtifactCorrupted(
        "missing manifest_sha256_hex in current_manifest.json",
    ))?;
    if sha_hex.len() != 64 || !sha_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(CoreError::ArtifactCorrupted(
            "invalid manifest_sha256_hex in current_manifest.json",
        ));
    }
    let step = global_step.ok_or(CoreError::ArtifactCorrupted(
        "missing global_step in current_manifest.json",
    ))?;

    Ok(CurrentManifestPointer {
        generation: gen_num,
        generation_dir: gen_dir,
        manifest_rel_path: rel_path,
        manifest_sha256_hex: sha_hex,
        global_step: step,
    })
}

fn parse_json_plain_str(token: &str) -> CoreResult<String> {
    if token.len() < 2 || !token.starts_with('"') || !token.ends_with('"') {
        return Err(CoreError::ArtifactCorrupted(
            "expected quoted string in current_manifest.json",
        ));
    }
    let inner = &token[1..token.len() - 1];
    if inner.contains('"') || inner.contains('\\') {
        return Err(CoreError::ArtifactCorrupted(
            "unexpected escape character in current_manifest.json",
        ));
    }
    Ok(inner.to_string())
}

fn read_current_pointer_if_present(dir: &Path) -> CoreResult<Option<CurrentManifestPointer>> {
    let ptr_path = dir.join(CURRENT_MANIFEST_POINTER_FILE);
    match fs::read(&ptr_path) {
        Ok(raw) => Ok(Some(decode_pointer_json(&raw)?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(CoreError::IoError(format!(
            "read {}: {e}",
            ptr_path.display()
        ))),
    }
}

fn gc_stale_generations(dir: &Path, current_gen_dir: &str, prev_gen_dir: Option<&str>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with("gen_") {
            continue;
        }
        if name_str == current_gen_dir {
            continue;
        }
        if let Some(prev) = prev_gen_dir {
            if name_str == prev {
                continue;
            }
        }
        let _ = fs::remove_dir_all(&path);
    }
}

fn partition_weights(
    weights: &BTreeMap<ParamId, Vec<f32>>,
    max_bytes: usize,
) -> Vec<Vec<(ParamId, Vec<f32>)>> {
    let mut groups: Vec<Vec<(ParamId, Vec<f32>)>> = Vec::new();
    let mut cur = Vec::new();
    let mut cur_bytes = 12_usize;
    for (&pid, vals) in weights {
        let item_bytes = 8 + vals.len() * 4;
        if !cur.is_empty() && cur_bytes + item_bytes > max_bytes {
            groups.push(cur);
            cur = Vec::new();
            cur_bytes = 12;
        }
        cur.push((pid, vals.clone()));
        cur_bytes += item_bytes;
    }
    if !cur.is_empty() || groups.is_empty() {
        groups.push(cur);
    }
    groups
}

fn partition_moments(
    moments: &BTreeMap<ParamId, ParamMomentState>,
    max_bytes: usize,
) -> Vec<Vec<(ParamId, ParamMomentState)>> {
    let mut groups: Vec<Vec<(ParamId, ParamMomentState)>> = Vec::new();
    let mut cur = Vec::new();
    let mut cur_bytes = 12_usize;
    for (&pid, mom) in moments {
        let item_bytes = 8 + mom.exp_avg.len() * 8;
        if !cur.is_empty() && cur_bytes + item_bytes > max_bytes {
            groups.push(cur);
            cur = Vec::new();
            cur_bytes = 12;
        }
        cur.push((pid, mom.clone()));
        cur_bytes += item_bytes;
    }
    if !cur.is_empty() || groups.is_empty() {
        groups.push(cur);
    }
    groups
}

fn encode_weights_shard(items: &[(ParamId, Vec<f32>)]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(SHARD_WEIGHTS_MAGIC);
    buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for (pid, vals) in items {
        buf.extend_from_slice(&pid.0.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u32).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    buf
}

fn decode_weights_shard(raw: &[u8], out: &mut BTreeMap<ParamId, Vec<f32>>) -> CoreResult<()> {
    if raw.len() < 12 || &raw[..8] != SHARD_WEIGHTS_MAGIC {
        return Err(CoreError::ArtifactCorrupted("invalid weights shard magic"));
    }
    let mut off = 8_usize;
    let count = read_u32(raw, &mut off)? as usize;
    for _ in 0..count {
        let pid = ParamId(read_u32(raw, &mut off)?);
        let len = read_u32(raw, &mut off)? as usize;
        if raw.len() - off < len.saturating_mul(4) {
            return Err(CoreError::ArtifactCorrupted(
                "truncated weight tensor in shard",
            ));
        }
        let mut vals = Vec::with_capacity(len);
        for _ in 0..len {
            let v = f32::from_bits(read_u32(raw, &mut off)?);
            if !v.is_finite() {
                return Err(CoreError::ArtifactCorrupted("non-finite weight in shard"));
            }
            vals.push(v);
        }
        if out.insert(pid, vals).is_some() {
            return Err(CoreError::ArtifactCorrupted(
                "duplicate ParamId across weight shards",
            ));
        }
    }
    if off != raw.len() {
        return Err(CoreError::ArtifactCorrupted(
            "trailing bytes in weights shard",
        ));
    }
    Ok(())
}

fn encode_moments_shard(items: &[(ParamId, ParamMomentState)]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(SHARD_MOMENTS_MAGIC);
    buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for (pid, mom) in items {
        buf.extend_from_slice(&pid.0.to_le_bytes());
        buf.extend_from_slice(&(mom.exp_avg.len() as u32).to_le_bytes());
        for &v in &mom.exp_avg {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &mom.exp_avg_sq {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    buf
}

fn decode_moments_shard(
    raw: &[u8],
    out: &mut BTreeMap<ParamId, ParamMomentState>,
) -> CoreResult<()> {
    if raw.len() < 12 || &raw[..8] != SHARD_MOMENTS_MAGIC {
        return Err(CoreError::ArtifactCorrupted("invalid moments shard magic"));
    }
    let mut off = 8_usize;
    let count = read_u32(raw, &mut off)? as usize;
    for _ in 0..count {
        let pid = ParamId(read_u32(raw, &mut off)?);
        let len = read_u32(raw, &mut off)? as usize;
        if raw.len() - off < len.saturating_mul(8) {
            return Err(CoreError::ArtifactCorrupted(
                "truncated moment tensor in shard",
            ));
        }
        let mut exp_avg = Vec::with_capacity(len);
        let mut exp_avg_sq = Vec::with_capacity(len);
        for _ in 0..len {
            let v = f32::from_bits(read_u32(raw, &mut off)?);
            if !v.is_finite() {
                return Err(CoreError::ArtifactCorrupted("non-finite exp_avg in shard"));
            }
            exp_avg.push(v);
        }
        for _ in 0..len {
            let v = f32::from_bits(read_u32(raw, &mut off)?);
            if !v.is_finite() || v < 0.0 {
                return Err(CoreError::ArtifactCorrupted("invalid exp_avg_sq in shard"));
            }
            exp_avg_sq.push(v);
        }
        if out
            .insert(
                pid,
                ParamMomentState {
                    exp_avg,
                    exp_avg_sq,
                },
            )
            .is_some()
        {
            return Err(CoreError::ArtifactCorrupted(
                "duplicate ParamId across moment shards",
            ));
        }
    }
    if off != raw.len() {
        return Err(CoreError::ArtifactCorrupted(
            "trailing bytes in moments shard",
        ));
    }
    Ok(())
}

fn encode_meta_shard(state: &ShardedCheckpointState) -> CoreResult<Vec<u8>> {
    let mut buf = Vec::new();
    buf.extend_from_slice(SHARD_META_MAGIC);
    buf.extend_from_slice(&state.optimizer_global_step.to_le_bytes());
    buf.extend_from_slice(&state.amp_scale.to_bits().to_le_bytes());
    buf.extend_from_slice(&state.amp_consecutive_finite.to_le_bytes());
    buf.extend_from_slice(&state.amp_growth_interval.to_le_bytes());
    buf.extend_from_slice(&state.sampler_epoch.to_le_bytes());
    buf.extend_from_slice(&(state.sampler_cursor as u64).to_le_bytes());

    buf.extend_from_slice(&(state.sampler_permutation.len() as u32).to_le_bytes());
    for &idx in &state.sampler_permutation {
        buf.extend_from_slice(&(idx as u64).to_le_bytes());
    }

    buf.extend_from_slice(&(state.alias_table.len() as u32).to_le_bytes());
    for (&pid, (canon, label)) in &state.alias_table {
        buf.extend_from_slice(&pid.0.to_le_bytes());
        buf.extend_from_slice(&canon.0.to_le_bytes());
        write_str(&mut buf, label)?;
    }

    buf.extend_from_slice(&(state.per_param_active_steps.len() as u32).to_le_bytes());
    for (&pid, &step) in &state.per_param_active_steps {
        buf.extend_from_slice(&pid.0.to_le_bytes());
        buf.extend_from_slice(&step.to_le_bytes());
    }

    buf.extend_from_slice(&(state.router_subnet_masks.len() as u32).to_le_bytes());
    for (name, mask) in &state.router_subnet_masks {
        write_str(&mut buf, name)?;
        buf.extend_from_slice(&(mask.len() as u32).to_le_bytes());
        for &b in mask {
            buf.push(u8::from(b));
        }
    }

    buf.extend_from_slice(&(state.predictor_bridge_weights.len() as u32).to_le_bytes());
    for (name, vals) in &state.predictor_bridge_weights {
        write_str(&mut buf, name)?;
        buf.extend_from_slice(&(vals.len() as u32).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }

    buf.extend_from_slice(&(state.rng_streams.len() as u32).to_le_bytes());
    for (name, &rng) in &state.rng_streams {
        write_str(&mut buf, name)?;
        buf.extend_from_slice(&rng.to_le_bytes());
    }

    Ok(buf)
}

fn decode_meta_shard(raw: &[u8]) -> CoreResult<MetaDecoded> {
    if raw.len() < 8 || &raw[..8] != SHARD_META_MAGIC {
        return Err(CoreError::ArtifactCorrupted("invalid meta shard magic"));
    }
    let mut off = 8_usize;
    let optimizer_global_step = read_u64(raw, &mut off)?;
    let amp_scale = f64::from_bits(read_u64(raw, &mut off)?);
    if !amp_scale.is_finite() || amp_scale <= 0.0 {
        return Err(CoreError::ArtifactCorrupted(
            "invalid amp_scale in meta shard",
        ));
    }
    let amp_consecutive_finite = read_u64(raw, &mut off)?;
    let amp_growth_interval = read_u64(raw, &mut off)?;
    let sampler_epoch = read_u64(raw, &mut off)?;
    let sampler_cursor = read_u64(raw, &mut off)? as usize;

    let perm_len = read_u32(raw, &mut off)? as usize;
    let mut sampler_permutation = Vec::with_capacity(perm_len);
    for _ in 0..perm_len {
        sampler_permutation.push(read_u64(raw, &mut off)? as usize);
    }

    let n_alias = read_u32(raw, &mut off)? as usize;
    let mut alias_table = BTreeMap::new();
    for _ in 0..n_alias {
        let pid = ParamId(read_u32(raw, &mut off)?);
        let canon = ParamId(read_u32(raw, &mut off)?);
        let label = read_str(raw, &mut off)?;
        alias_table.insert(pid, (canon, label));
    }

    let n_active = read_u32(raw, &mut off)? as usize;
    let mut per_param_active_steps = BTreeMap::new();
    for _ in 0..n_active {
        let pid = ParamId(read_u32(raw, &mut off)?);
        let step = read_u64(raw, &mut off)?;
        per_param_active_steps.insert(pid, step);
    }

    let n_masks = read_u32(raw, &mut off)? as usize;
    let mut router_subnet_masks = BTreeMap::new();
    for _ in 0..n_masks {
        let name = read_str(raw, &mut off)?;
        let len = read_u32(raw, &mut off)? as usize;
        let mut mask = Vec::with_capacity(len);
        for _ in 0..len {
            let b = read_u8(raw, &mut off)?;
            if b > 1 {
                return Err(CoreError::ArtifactCorrupted("invalid bool byte in mask"));
            }
            mask.push(b == 1);
        }
        router_subnet_masks.insert(name, mask);
    }

    let n_pb = read_u32(raw, &mut off)? as usize;
    let mut predictor_bridge_weights = BTreeMap::new();
    for _ in 0..n_pb {
        let name = read_str(raw, &mut off)?;
        let len = read_u32(raw, &mut off)? as usize;
        let mut vals = Vec::with_capacity(len);
        for _ in 0..len {
            let v = f32::from_bits(read_u32(raw, &mut off)?);
            if !v.is_finite() {
                return Err(CoreError::ArtifactCorrupted("non-finite bridge weight"));
            }
            vals.push(v);
        }
        predictor_bridge_weights.insert(name, vals);
    }

    let n_rng = read_u32(raw, &mut off)? as usize;
    let mut rng_streams = BTreeMap::new();
    for _ in 0..n_rng {
        let name = read_str(raw, &mut off)?;
        let st = read_u64(raw, &mut off)?;
        rng_streams.insert(name, st);
    }

    if off != raw.len() {
        return Err(CoreError::ArtifactCorrupted("trailing bytes in meta shard"));
    }
    Ok(MetaDecoded {
        alias_table,
        optimizer_global_step,
        per_param_active_steps,
        amp_scale,
        amp_consecutive_finite,
        amp_growth_interval,
        sampler_epoch,
        sampler_cursor,
        sampler_permutation,
        router_subnet_masks,
        predictor_bridge_weights,
        rng_streams,
    })
}

fn encode_manifest(manifest: &ShardedCheckpointManifest) -> CoreResult<(Vec<u8>, String)> {
    let mut buf = Vec::new();
    buf.extend_from_slice(SHARDED_MANIFEST_MAGIC);
    buf.extend_from_slice(&manifest.schema_version.to_le_bytes());
    buf.extend_from_slice(&manifest.global_step.to_le_bytes());
    write_str(&mut buf, &manifest.graph_digest)?;
    write_str(&mut buf, &manifest.plan_digest)?;
    write_str(&mut buf, &manifest.dataset_digest)?;
    buf.extend_from_slice(&(manifest.topology.dp_size as u32).to_le_bytes());
    buf.extend_from_slice(&(manifest.topology.tp_size as u32).to_le_bytes());
    buf.extend_from_slice(&(manifest.topology.cp_size as u32).to_le_bytes());
    buf.extend_from_slice(&(manifest.topology.rank as u32).to_le_bytes());

    buf.extend_from_slice(&(manifest.present_slots.len() as u32).to_le_bytes());
    for slot in &manifest.present_slots {
        write_str(&mut buf, slot)?;
    }

    buf.extend_from_slice(&(manifest.shards.len() as u32).to_le_bytes());
    for s in &manifest.shards {
        write_str(&mut buf, &s.file_name)?;
        buf.push(s.kind as u8);
        buf.extend_from_slice(&s.byte_len.to_le_bytes());
        write_str(&mut buf, &s.sha256_hex)?;
    }

    let digest = sha256_bytes(&buf);
    let hex = hex_lower(&digest);
    buf.extend_from_slice(&digest);
    Ok((buf, hex))
}

fn decode_manifest(raw: &[u8]) -> CoreResult<ShardedCheckpointManifest> {
    if raw.len() < 8 + 32 || &raw[..8] != SHARDED_MANIFEST_MAGIC {
        return Err(CoreError::ArtifactCorrupted(
            "invalid TVSHMF02 manifest magic",
        ));
    }
    let payload_end = raw.len() - 32;
    let actual_digest = sha256_bytes(&raw[..payload_end]);
    if &raw[payload_end..] != actual_digest.as_slice() {
        return Err(CoreError::ArtifactVerify(
            "manifest.tvckpt SHA-256 mismatch",
        ));
    }
    let payload = &raw[..payload_end];
    let mut off = 8_usize;
    let schema_version = read_u32(payload, &mut off)?;
    let global_step = read_u64(payload, &mut off)?;
    let graph_digest = read_str(payload, &mut off)?;
    let plan_digest = read_str(payload, &mut off)?;
    let dataset_digest = read_str(payload, &mut off)?;
    let topology = CheckpointTopology {
        dp_size: read_u32(payload, &mut off)? as usize,
        tp_size: read_u32(payload, &mut off)? as usize,
        cp_size: read_u32(payload, &mut off)? as usize,
        rank: read_u32(payload, &mut off)? as usize,
    };
    let n_slots = read_u32(payload, &mut off)? as usize;
    let mut present_slots = Vec::with_capacity(n_slots);
    for _ in 0..n_slots {
        present_slots.push(read_str(payload, &mut off)?);
    }
    let n_shards = read_u32(payload, &mut off)? as usize;
    let mut shards = Vec::with_capacity(n_shards);
    for _ in 0..n_shards {
        let file_name = read_str(payload, &mut off)?;
        let kind = CheckpointShardKind::from_u8(read_u8(payload, &mut off)?)?;
        let byte_len = read_u64(payload, &mut off)?;
        let sha256_hex = read_str(payload, &mut off)?;
        shards.push(CheckpointShardEntry {
            file_name,
            kind,
            byte_len,
            sha256_hex,
        });
    }
    if off != payload_end {
        return Err(CoreError::ArtifactCorrupted(
            "trailing bytes in manifest.tvckpt",
        ));
    }
    Ok(ShardedCheckpointManifest {
        schema_version,
        global_step,
        graph_digest,
        plan_digest,
        dataset_digest,
        topology,
        present_slots,
        shards,
        manifest_sha256_hex: hex_lower(&actual_digest),
    })
}

fn digest_mismatch_err(field: &str, expected: &str, actual: &str) -> CoreError {
    CoreError::compose(ComposeDiagnostic::new(
        ComposeErrorCode::WeightDigest,
        expected,
        None,
        Some(field.to_string()),
        expected,
        actual,
        "resume only from a sharded checkpoint bound to the exact same graph, plan, and dataset",
    ))
}

fn write_str(buf: &mut Vec<u8>, s: &str) -> CoreResult<()> {
    let len = u32::try_from(s.len())
        .map_err(|_| CoreError::InvalidLayout("checkpoint string too long"))?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

fn read_u8(raw: &[u8], off: &mut usize) -> CoreResult<u8> {
    if raw.len() - *off < 1 {
        return Err(CoreError::ArtifactCorrupted(
            "truncated u8 in sharded checkpoint",
        ));
    }
    let v = raw[*off];
    *off += 1;
    Ok(v)
}

fn read_u32(raw: &[u8], off: &mut usize) -> CoreResult<u32> {
    if raw.len() - *off < 4 {
        return Err(CoreError::ArtifactCorrupted(
            "truncated u32 in sharded checkpoint",
        ));
    }
    let v = u32::from_le_bytes([raw[*off], raw[*off + 1], raw[*off + 2], raw[*off + 3]]);
    *off += 4;
    Ok(v)
}

fn read_u64(raw: &[u8], off: &mut usize) -> CoreResult<u64> {
    if raw.len() - *off < 8 {
        return Err(CoreError::ArtifactCorrupted(
            "truncated u64 in sharded checkpoint",
        ));
    }
    let v = u64::from_le_bytes([
        raw[*off],
        raw[*off + 1],
        raw[*off + 2],
        raw[*off + 3],
        raw[*off + 4],
        raw[*off + 5],
        raw[*off + 6],
        raw[*off + 7],
    ]);
    *off += 8;
    Ok(v)
}

fn read_str(raw: &[u8], off: &mut usize) -> CoreResult<String> {
    let len = read_u32(raw, off)? as usize;
    if raw.len() - *off < len {
        return Err(CoreError::ArtifactCorrupted(
            "truncated string in sharded checkpoint",
        ));
    }
    let s = std::str::from_utf8(&raw[*off..*off + len])
        .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 in sharded checkpoint"))?
        .to_string();
    *off += len;
    Ok(s)
}

/// Pure-Rust FIPS 180-4 SHA-256 digest.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.chunks_exact(64) {
        let mut w = [0_u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0_u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[must_use]
pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn next_rng(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn init_state() -> ShardedCheckpointState {
        let mut master_weights = BTreeMap::new();
        let mut adamw_moments = BTreeMap::new();
        let mut per_param_active_steps = BTreeMap::new();
        for id in 0..4_u32 {
            master_weights.insert(ParamId(id), vec![0.25_f32 * (id as f32 + 1.0); 32]);
            adamw_moments.insert(
                ParamId(id),
                ParamMomentState {
                    exp_avg: vec![0.0_f32; 32],
                    exp_avg_sq: vec![0.0_f32; 32],
                },
            );
            per_param_active_steps.insert(ParamId(id), 0);
        }
        ShardedCheckpointState {
            global_step: 0,
            graph_digest: "sha256:graph-a405".to_string(),
            plan_digest: "sha256:plan-a405".to_string(),
            dataset_digest: "sha256:data-a405".to_string(),
            topology: CheckpointTopology {
                dp_size: 2,
                tp_size: 1,
                cp_size: 1,
                rank: 0,
            },
            master_weights,
            alias_table: BTreeMap::from([
                (ParamId(0), (ParamId(0), "shared_stem".to_string())),
                (ParamId(1), (ParamId(1), "expert_0".to_string())),
                (ParamId(2), (ParamId(2), "expert_1".to_string())),
                (ParamId(3), (ParamId(3), "head".to_string())),
            ]),
            optimizer_global_step: 0,
            adamw_moments,
            per_param_active_steps,
            amp_scale: 65_536.0,
            amp_consecutive_finite: 0,
            amp_growth_interval: 8,
            sampler_epoch: 0,
            sampler_cursor: 0,
            sampler_permutation: vec![3, 1, 7, 0, 5, 2, 6, 4],
            router_subnet_masks: BTreeMap::from([(
                "layer0".to_string(),
                vec![true, true, false, true],
            )]),
            predictor_bridge_weights: BTreeMap::from([(
                "bridge.u".to_string(),
                vec![0.1, -0.2, 0.3, -0.4],
            )]),
            rng_streams: BTreeMap::from([
                ("sampler".to_string(), 101),
                ("dropout".to_string(), 202),
                ("augment".to_string(), 303),
                ("init".to_string(), 404),
                ("subnet".to_string(), 505),
            ]),
        }
    }

    /// Deterministic training step returning `(batch_sample, active_route_id, grad_l2_bits)`.
    fn advance_step(st: &mut ShardedCheckpointState) -> (usize, u32, u64) {
        let batch_sample = st.sampler_permutation[st.sampler_cursor % st.sampler_permutation.len()];
        st.sampler_cursor += 1;
        if st.sampler_cursor >= st.sampler_permutation.len() {
            st.sampler_cursor = 0;
            st.sampler_epoch += 1;
        }
        let route_pick = (next_rng(st.rng_streams.get_mut("subnet").unwrap()) % 2) as u32 + 1; // expert 1 or 2
        let noise = ((next_rng(st.rng_streams.get_mut("dropout").unwrap()) >> 40) as f32)
            / ((1_u32 << 24) as f32);

        let mut grad_sq = 0.0_f64;
        for pid in [ParamId(0), ParamId(route_pick), ParamId(3)] {
            let w = st.master_weights.get_mut(&pid).unwrap();
            let mom = st.adamw_moments.get_mut(&pid).unwrap();
            let active_t = st.per_param_active_steps.entry(pid).or_insert(0);
            *active_t += 1;
            for i in 0..w.len() {
                let g = 0.01 * ((batch_sample + i) as f32 * 0.1 + noise) - 0.02 * w[i];
                grad_sq += f64::from(g) * f64::from(g);
                mom.exp_avg[i] = 0.9 * mom.exp_avg[i] + 0.1 * g;
                mom.exp_avg_sq[i] = 0.99 * mom.exp_avg_sq[i] + 0.01 * g * g;
                w[i] -= 0.05 * mom.exp_avg[i] / (mom.exp_avg_sq[i].sqrt() + 1e-6);
            }
        }
        if let Some(bw) = st.predictor_bridge_weights.get_mut("bridge.u") {
            bw[0] += 0.001 * noise;
        }
        st.amp_consecutive_finite += 1;
        if st.amp_consecutive_finite >= st.amp_growth_interval {
            st.amp_scale *= 2.0;
            st.amp_consecutive_finite = 0;
        }
        st.optimizer_global_step += 1;
        st.global_step += 1;
        (batch_sample, route_pick, grad_sq.sqrt().to_bits())
    }

    #[test]
    fn t_a4_05_pos() {
        let dir = std::env::temp_dir().join(format!("tv_a4_05_pos_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        // Run A: 10 continuous steps, saving multi-shard checkpoint at step 5!
        let mut run_a = init_state();
        let mut trace_a = Vec::new();
        for s in 0..10 {
            trace_a.push(advance_step(&mut run_a));
            if s == 4 {
                // Small max_shard_bytes forces multiple weight & moment shards!
                let manifest =
                    ShardedCheckpointManifest::save_sharded_atomic(&run_a, &dir, 200).unwrap();
                assert!(manifest.shards.len() >= 4);
            }
        }

        // Run B: restore at step 5 and execute steps 5..10 -> BIT-EXACT parity!
        let binding = CheckpointRestoreBinding::with_default_slots(
            "sha256:graph-a405",
            "sha256:plan-a405",
            "sha256:data-a405",
            run_a.topology,
        );
        let (_manifest, mut run_b) =
            ShardedCheckpointManifest::load_sharded_verified(&dir, &binding).unwrap();
        assert_eq!(run_b.global_step, 5);

        let mut trace_b = Vec::new();
        for _ in 5..10 {
            trace_b.push(advance_step(&mut run_b));
        }

        assert_eq!(&trace_a[5..10], &trace_b[..]);
        assert_eq!(run_a, run_b);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn t_a4_05_neg() {
        let dir = std::env::temp_dir().join(format!("tv_a4_05_neg_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let st = init_state();
        let manifest = ShardedCheckpointManifest::save_sharded_atomic(&st, &dir, 200).unwrap();
        let ok_binding = CheckpointRestoreBinding::with_default_slots(
            &st.graph_digest,
            &st.plan_digest,
            &st.dataset_digest,
            st.topology,
        );

        // 1. Mismatched graph digest rejected
        let mut bad_graph = ok_binding.clone();
        bad_graph.expected_graph_digest = "sha256:wrong-graph".to_string();
        assert_eq!(
            ShardedCheckpointManifest::load_sharded_verified(&dir, &bad_graph)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::WeightDigest)
        );

        // 2. Mismatched plan digest rejected
        let mut bad_plan = ok_binding.clone();
        bad_plan.expected_plan_digest = "sha256:wrong-plan".to_string();
        assert!(ShardedCheckpointManifest::load_sharded_verified(&dir, &bad_plan).is_err());

        // 3. Changed dataset digest rejected
        let mut bad_data = ok_binding.clone();
        bad_data.expected_dataset_digest = "sha256:changed-dataset".to_string();
        assert!(ShardedCheckpointManifest::load_sharded_verified(&dir, &bad_data).is_err());

        // 4. Missing required slot rejected
        let mut bad_slot = ok_binding.clone();
        bad_slot.required_slots.push("nonexistent_slot".to_string());
        assert!(ShardedCheckpointManifest::load_sharded_verified(&dir, &bad_slot).is_err());

        // 5. Corrupt 1-bit flip in first shard rejected
        let first_shard = dir.join(&manifest.shards[0].file_name);
        let orig_bytes = fs::read(&first_shard).unwrap();
        let mut corrupted = orig_bytes.clone();
        corrupted[10] ^= 0x01;
        fs::write(&first_shard, &corrupted).unwrap();
        assert!(ShardedCheckpointManifest::load_sharded_verified(&dir, &ok_binding).is_err());

        // 6. Truncated shard write rejected
        fs::write(&first_shard, &orig_bytes[..orig_bytes.len() - 4]).unwrap();
        assert!(ShardedCheckpointManifest::load_sharded_verified(&dir, &ok_binding).is_err());

        // 7. Missing shard rejected
        fs::remove_file(&first_shard).unwrap();
        assert!(ShardedCheckpointManifest::load_sharded_verified(&dir, &ok_binding).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tv02_save_failure_never_corrupts_previous_generation() {
        let dir = std::env::temp_dir().join(format!("tv02_ckpt_atomic_gen_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        // Reference uninterrupted 15-step training run, capturing exact state at step 5 (gen 1)
        // and step 10 (gen 2).
        let mut ref_run = init_state();
        let mut ref_trace = Vec::new();
        let mut gen1_state = None;
        let mut gen2_state = None;
        for step in 0..15 {
            ref_trace.push(advance_step(&mut ref_run));
            if step == 4 {
                gen1_state = Some(ref_run.clone());
            }
            if step == 9 {
                gen2_state = Some(ref_run.clone());
            }
        }
        let gen1_state = gen1_state.unwrap();
        let gen2_state = gen2_state.unwrap();
        let binding = CheckpointRestoreBinding::with_default_slots(
            &gen1_state.graph_digest,
            &gen1_state.plan_digest,
            &gen1_state.dataset_digest,
            gen1_state.topology,
        );

        // Save generation 1 with max_shard_bytes = 300 so moments_0003.shard exists!
        let m1 = ShardedCheckpointManifest::save_sharded_atomic(&gen1_state, &dir, 300).unwrap();
        assert!(
            m1.shards
                .iter()
                .any(|s| s.file_name.ends_with("/moments_0003.shard")),
            "expected gen 1 to include moments_0003.shard, got: {:?}",
            m1.shards.iter().map(|s| &s.file_name).collect::<Vec<_>>()
        );
        let gen1_shard_snapshots: Vec<(PathBuf, Vec<u8>)> = m1
            .shards
            .iter()
            .map(|s| {
                let p = dir.join(&s.file_name);
                let b = fs::read(&p).unwrap();
                (p, b)
            })
            .collect();

        // Simulate crashes at EVERY pre-commit failure point during generation 2 save!
        let pre_commit_faults = [
            ShardedSaveFaultPoint::WriteShard("moments_0003.shard".to_string()),
            ShardedSaveFaultPoint::SyncShard("moments_0003.shard".to_string()),
            ShardedSaveFaultPoint::RenameShard("moments_0003.shard".to_string()),
            ShardedSaveFaultPoint::WriteGenManifest,
            ShardedSaveFaultPoint::SyncGenManifest,
            ShardedSaveFaultPoint::RenameGenManifest,
            ShardedSaveFaultPoint::SyncGenDir,
            ShardedSaveFaultPoint::WriteManifestPointer,
            ShardedSaveFaultPoint::SyncManifestPointer,
            ShardedSaveFaultPoint::RenameManifestPointer,
        ];

        for fault in &pre_commit_faults {
            let err = ShardedCheckpointManifest::save_sharded_atomic_with_fault(
                &gen2_state,
                &dir,
                300,
                Some(fault),
            );
            assert!(
                err.is_err(),
                "expected injected fault {fault:?} to fail save"
            );

            // Restoring MUST return 100% intact generation 1 and match full training continuation!
            let (restored_manifest, mut restored_state) =
                ShardedCheckpointManifest::load_sharded_verified(&dir, &binding).unwrap();
            assert_eq!(restored_manifest, m1, "manifest drifted after {fault:?}");
            assert_eq!(restored_state, gen1_state, "state drifted after {fault:?}");

            // Every generation 1 shard file on disk MUST remain byte-identical!
            for (path, orig_bytes) in &gen1_shard_snapshots {
                assert_eq!(
                    &fs::read(path).unwrap(),
                    orig_bytes,
                    "gen 1 shard {} was mutated by failed gen 2 save ({fault:?})",
                    path.display()
                );
            }

            let mut resumed_trace = Vec::new();
            for _ in 5..15 {
                resumed_trace.push(advance_step(&mut restored_state));
            }
            assert_eq!(&resumed_trace[..], &ref_trace[5..15]);
            assert_eq!(restored_state, ref_run);
        }

        // Crash AFTER atomic pointer rename: restoring MUST return 100% intact generation 2!
        let post_commit_err = ShardedCheckpointManifest::save_sharded_atomic_with_fault(
            &gen2_state,
            &dir,
            300,
            Some(&ShardedSaveFaultPoint::AfterCommitSyncParentDir),
        );
        assert!(post_commit_err.is_err());

        let (m2_loaded, mut gen2_restored) =
            ShardedCheckpointManifest::load_sharded_verified(&dir, &binding).unwrap();
        assert_eq!(gen2_restored, gen2_state);
        assert_ne!(m2_loaded.shards[0].file_name, m1.shards[0].file_name);
        let mut gen2_trace = Vec::new();
        for _ in 10..15 {
            gen2_trace.push(advance_step(&mut gen2_restored));
        }
        assert_eq!(&gen2_trace[..], &ref_trace[10..15]);
        assert_eq!(gen2_restored, ref_run);

        // Subsequent clean generation 3 save succeeds, preserves gen 2 as previous, and GC cleans failed dirs!
        let m3 = ShardedCheckpointManifest::save_sharded_atomic(&ref_run, &dir, 300).unwrap();
        let (m3_loaded, restored_final) =
            ShardedCheckpointManifest::load_sharded_verified(&dir, &binding).unwrap();
        assert_eq!(m3_loaded, m3);
        assert_eq!(restored_final, ref_run);
        let remaining_gen_dirs: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_dir())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|name| name.starts_with("gen_"))
            .collect();
        assert_eq!(
            remaining_gen_dirs.len(),
            2,
            "expected current + previous generation dirs retained after GC, got: {remaining_gen_dirs:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}

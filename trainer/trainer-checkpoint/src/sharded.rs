//! Full sharded training checkpointing (`A4.05`) with per-shard SHA-256 integrity,
//! manifest-last atomic publish, strict binding verification on restore, and bit-exact resume.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_error::{CoreError, CoreResult};

use crate::unique_sibling_tmp;

#[path = "sharded_quant_state.rs"]
pub(crate) mod sharded_quant_state;
#[path = "tvckpt17_codec.rs"]
mod tvckpt17_codec;

pub use sharded_quant_state::{
    CheckpointRestoreBinding, CheckpointShardEntry, CheckpointShardKind, CheckpointTopology,
    DEFAULT_REQUIRED_SLOTS, QuantCheckpointState, QuantOptimizer8BitMoments,
    ShardedCheckpointState, TVCKPT17_MAGIC, TVCKPT17_MANIFEST_FILE, Tvckpt17Manifest,
    Tvckpt17ShardEntry, hex_lower, load_tvckpt17_verified, save_tvckpt17_atomic, sha256_bytes,
};
use sharded_quant_state::{
    MetaDecoded, decode_manifest, decode_meta_shard, decode_moments_shard, decode_weights_shard,
    digest_mismatch_err, encode_manifest, encode_meta_shard, encode_moments_shard,
    encode_weights_shard, partition_moments, partition_weights, validate_state_for_save,
};

pub const SHARDED_MANIFEST_MAGIC: &[u8; 8] = b"TVSHMF02";
pub const SHARD_WEIGHTS_MAGIC: &[u8; 8] = b"TVSHWT02";
pub const SHARD_MOMENTS_MAGIC: &[u8; 8] = b"TVSHMM02";
pub const SHARD_META_MAGIC: &[u8; 8] = b"TVSHMT02";
pub const SHARD_META_MAGIC_V3: &[u8; 8] = b"TVSHMT03";
pub const ROUTER_HIT_COUNTS_U64_SLOT: &str = "router_hit_counts_u64";
pub const POINTER_SWITCHED_DURABILITY_UNCONFIRMED_TAG: &str =
    "pointer_switched_durability_unconfirmed";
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

impl ShardedSaveFaultPoint {
    /// Explicit alias for [`Self::AfterCommitSyncParentDir`] highlighting that the atomic
    /// `current_manifest.json` rename already succeeded before parent-dir `sync_all()` failed.
    pub const AFTER_POINTER_RENAME_PARENT_DIR_FSYNC: Self = Self::AfterCommitSyncParentDir;
}

/// Commit/durability classification for a sharded checkpoint save (`TV-02`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardedSaveCommitState {
    /// Shards, generation manifest, pointer rename, and parent-dir fsync all succeeded.
    CommittedDurable,
    /// `current_manifest.json` was atomically renamed to the new generation, but parent-dir fsync
    /// failed so directory-entry crash durability is unconfirmed.
    PointerSwitchedDurabilityUnconfirmed,
    /// Failure occurred before `current_manifest.json` was renamed; previous generation stays active.
    PreCommitPreviousActive,
}

impl ShardedSaveCommitState {
    #[must_use]
    pub const fn status_str(self) -> &'static str {
        match self {
            Self::CommittedDurable => "committed_durable",
            Self::PointerSwitchedDurabilityUnconfirmed => {
                POINTER_SWITCHED_DURABILITY_UNCONFIRMED_TAG
            }
            Self::PreCommitPreviousActive => "pre_commit_previous_active",
        }
    }
}

/// Structured outcome of [`ShardedCheckpointManifest::save_sharded_atomic_detailed`] distinguishing
/// a fully durable commit from a pointer-switched-but-parent-fsync-unconfirmed commit (`TV-02`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShardedSaveOutcome {
    CommittedDurable(ShardedCheckpointManifest),
    PointerSwitchedDurabilityUnconfirmed {
        manifest: ShardedCheckpointManifest,
        generation: u64,
        generation_dir: String,
        io_error: String,
    },
}

impl ShardedSaveOutcome {
    #[must_use]
    pub const fn commit_state(&self) -> ShardedSaveCommitState {
        match self {
            Self::CommittedDurable(_) => ShardedSaveCommitState::CommittedDurable,
            Self::PointerSwitchedDurabilityUnconfirmed { .. } => {
                ShardedSaveCommitState::PointerSwitchedDurabilityUnconfirmed
            }
        }
    }

    #[must_use]
    pub const fn manifest(&self) -> &ShardedCheckpointManifest {
        match self {
            Self::CommittedDurable(m)
            | Self::PointerSwitchedDurabilityUnconfirmed { manifest: m, .. } => m,
        }
    }

    #[must_use]
    pub const fn is_durably_committed(&self) -> bool {
        matches!(self, Self::CommittedDurable(_))
    }
}

/// Classifies an error returned by [`ShardedCheckpointManifest::save_sharded_atomic`] or
/// [`ShardedCheckpointManifest::save_sharded_atomic_with_fault`] into post-rename unconfirmed vs
/// pre-commit failure (`TV-02`).
#[must_use]
pub fn classify_sharded_save_error(err: &CoreError) -> ShardedSaveCommitState {
    match err {
        CoreError::IoError(msg) if msg.contains(POINTER_SWITCHED_DURABILITY_UNCONFIRMED_TAG) => {
            ShardedSaveCommitState::PointerSwitchedDurabilityUnconfirmed
        }
        _ => ShardedSaveCommitState::PreCommitPreviousActive,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CurrentManifestPointer {
    generation: u64,
    generation_dir: String,
    manifest_rel_path: String,
    manifest_sha256_hex: String,
    global_step: u64,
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
    ///
    /// Returns an `Err(CoreError::IoError)` tagged with [`POINTER_SWITCHED_DURABILITY_UNCONFIRMED_TAG`]
    /// if `current_manifest.json` was already atomically renamed but parent directory fsync failed,
    /// distinguishing post-rename durability uncertainty from pre-commit failures via
    /// [`classify_sharded_save_error`].
    pub fn save_sharded_atomic_with_fault(
        state: &ShardedCheckpointState,
        dir: &Path,
        max_shard_bytes: usize,
        fault: Option<&ShardedSaveFaultPoint>,
    ) -> CoreResult<Self> {
        match Self::save_sharded_atomic_detailed_with_fault(state, dir, max_shard_bytes, fault)? {
            ShardedSaveOutcome::CommittedDurable(manifest) => Ok(manifest),
            ShardedSaveOutcome::PointerSwitchedDurabilityUnconfirmed {
                manifest,
                generation,
                generation_dir,
                io_error,
            } => Err(CoreError::IoError(format!(
                "{POINTER_SWITCHED_DURABILITY_UNCONFIRMED_TAG}: current_manifest.json switched to generation={generation} step={} manifest_sha256={} generation_dir={generation_dir}, parent dir fsync unconfirmed: {io_error}",
                manifest.global_step, manifest.manifest_sha256_hex
            ))),
        }
    }

    /// Atomically publishes a full sharded checkpoint and returns a structured [`ShardedSaveOutcome`].
    pub fn save_sharded_atomic_detailed(
        state: &ShardedCheckpointState,
        dir: &Path,
        max_shard_bytes: usize,
    ) -> CoreResult<ShardedSaveOutcome> {
        Self::save_sharded_atomic_detailed_with_fault(state, dir, max_shard_bytes, None)
    }

    /// Fault-injectable structured publish returning [`ShardedSaveOutcome::PointerSwitchedDurabilityUnconfirmed`]
    /// when `current_manifest.json` was atomically switched to the new generation before parent-dir
    /// `sync_all()` failed (`TV-02`).
    pub fn save_sharded_atomic_detailed_with_fault(
        state: &ShardedCheckpointState,
        dir: &Path,
        max_shard_bytes: usize,
        fault: Option<&ShardedSaveFaultPoint>,
    ) -> CoreResult<ShardedSaveOutcome> {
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
        let mut push_shard =
            |base: String, kind: CheckpointShardKind, bytes: Vec<u8>| -> CoreResult<()> {
                let sha = write_verify_and_hash_shard(&gen_dir_path, &base, &bytes, fault)?;
                shards.push(CheckpointShardEntry {
                    file_name: format!("{gen_dir_name}/{base}"),
                    kind,
                    byte_len: bytes.len() as u64,
                    sha256_hex: sha,
                });
                Ok(())
            };

        // 1. Master weights shards (isolated inside immutable generation directory)
        for grp in partition_weights(&state.master_weights, shard_limit) {
            let base = format!("weights_{shard_seq:04}.shard");
            shard_seq += 1;
            push_shard(
                base,
                CheckpointShardKind::MasterWeights,
                encode_weights_shard(&grp),
            )?;
        }
        // 2. AdamW moments shards
        for grp in partition_moments(&state.adamw_moments, shard_limit) {
            let base = format!("moments_{shard_seq:04}.shard");
            shard_seq += 1;
            push_shard(
                base,
                CheckpointShardKind::AdamWMoments,
                encode_moments_shard(&grp),
            )?;
        }
        // 3. Metadata shard (alias table, active steps, AMP, sampler, masks, bridge, RNGs, u64 router hits)
        push_shard(
            format!("meta_{shard_seq:04}.shard"),
            CheckpointShardKind::MetadataState,
            encode_meta_shard(state)?,
        )?;

        // Re-verify EVERY shard file on disk (length + SHA-256) prior to publishing manifest!
        verify_all_shards_on_disk(dir, &shards)?;

        let mut present_slots: Vec<String> = DEFAULT_REQUIRED_SLOTS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        present_slots.push(ROUTER_HIT_COUNTS_U64_SLOT.to_string());

        let mut manifest = Self {
            schema_version: 3,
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
        let parent_sync_err =
            if matches!(fault, Some(ShardedSaveFaultPoint::AfterCommitSyncParentDir)) {
                Some("injected fault after current_manifest.json atomic rename".to_string())
            } else {
                sync_dir(dir).err().map(|e| e.to_string())
            };
        if let Some(io_error) = parent_sync_err {
            return Ok(ShardedSaveOutcome::PointerSwitchedDurabilityUnconfirmed {
                manifest,
                generation: next_generation,
                generation_dir: gen_dir_name,
                io_error,
            });
        }

        // 6. Only AFTER the new pointer is committed and parent dir fsynced, GC unreferenced
        //    generations older than the immediately preceding committed generation.
        let keep_prev = prev_pointer.as_ref().map(|p| p.generation_dir.as_str());
        gc_stale_generations(dir, &gen_dir_name, keep_prev);

        Ok(ShardedSaveOutcome::CommittedDurable(manifest))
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
        if let Some(exp_sha) = expected_pointer_sha
            && manifest.manifest_sha256_hex != exp_sha
        {
            return Err(CoreError::ArtifactVerify(
                "current_manifest.json SHA-256 does not match target manifest.tvckpt",
            ));
        }
        if let Some(exp_step) = expected_pointer_step
            && manifest.global_step != exp_step
        {
            return Err(CoreError::ArtifactVerify(
                "current_manifest.json global_step does not match target manifest.tvckpt",
            ));
        }

        // Verify graph, plan, dataset digests and topology BEFORE trusting any shard payload!
        for (field, exp, act) in [
            (
                "graph_digest",
                &binding.expected_graph_digest,
                &manifest.graph_digest,
            ),
            (
                "plan_digest",
                &binding.expected_plan_digest,
                &manifest.plan_digest,
            ),
            (
                "dataset_digest",
                &binding.expected_dataset_digest,
                &manifest.dataset_digest,
            ),
        ] {
            if act != exp {
                return Err(digest_mismatch_err(field, exp, act));
            }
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
        if present_set.contains(ROUTER_HIT_COUNTS_U64_SLOT) && !meta.has_u64_router_hit_counts {
            return Err(CoreError::ArtifactCorrupted(
                "checkpoint manifest declares router_hit_counts_u64 slot without TVSHMT03 metadata",
            ));
        }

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
            router_hit_counts: meta.router_hit_counts,
        };
        Ok((manifest, state))
    }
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
    let err = CoreError::ArtifactCorrupted;
    let text =
        std::str::from_utf8(raw).map_err(|_| err("invalid UTF-8 in current_manifest.json"))?;
    let trimmed = text.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err(err("malformed JSON object in current_manifest.json"));
    }
    let (
        mut schema,
        mut generation,
        mut generation_dir,
        mut manifest_rel_path,
        mut manifest_sha256_hex,
        mut global_step,
    ) = (None, None, None, None, None, None);
    for entry in trimmed[1..trimmed.len() - 1]
        .split(',')
        .map(str::trim)
        .filter(|e| !e.is_empty())
    {
        let (k_raw, v_raw) = entry
            .split_once(':')
            .ok_or(err("missing colon in current_manifest.json"))?;
        let (key, val) = (parse_json_plain_str(k_raw.trim())?, v_raw.trim());
        match key.as_str() {
            "schema" => schema = Some(parse_json_plain_str(val)?),
            "generation" => {
                generation = Some(
                    val.parse::<u64>()
                        .map_err(|_| err("invalid generation in current_manifest.json"))?,
                )
            }
            "generation_dir" => generation_dir = Some(parse_json_plain_str(val)?),
            "manifest_rel_path" => manifest_rel_path = Some(parse_json_plain_str(val)?),
            "manifest_sha256_hex" => manifest_sha256_hex = Some(parse_json_plain_str(val)?),
            "global_step" => {
                global_step = Some(
                    val.parse::<u64>()
                        .map_err(|_| err("invalid global_step in current_manifest.json"))?,
                )
            }
            _ => {}
        }
    }
    if schema.ok_or(err("missing schema in current_manifest.json"))?
        != CURRENT_MANIFEST_POINTER_SCHEMA
    {
        return Err(err("unsupported schema in current_manifest.json"));
    }
    let gen_num = generation.ok_or(err("missing generation in current_manifest.json"))?;
    if gen_num == 0 {
        return Err(err("zero generation in current_manifest.json"));
    }
    let gen_dir = generation_dir.ok_or(err("missing generation_dir in current_manifest.json"))?;
    validate_safe_rel_path(&gen_dir)?;
    let rel_path =
        manifest_rel_path.ok_or(err("missing manifest_rel_path in current_manifest.json"))?;
    validate_safe_rel_path(&rel_path)?;
    let sha_hex =
        manifest_sha256_hex.ok_or(err("missing manifest_sha256_hex in current_manifest.json"))?;
    if sha_hex.len() != 64 || !sha_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(err("invalid manifest_sha256_hex in current_manifest.json"));
    }
    let step = global_step.ok_or(err("missing global_step in current_manifest.json"))?;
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
        if let Some(prev) = prev_gen_dir
            && name_str == prev
        {
            continue;
        }
        let _ = fs::remove_dir_all(&path);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_error::ComposeErrorCode;
    use tensvode_core_types::ParamId;
    use tensvode_optimizer_state::ParamMomentState;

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
            router_hit_counts: BTreeMap::from([(0, 16_777_215), (1, 16_777_216), (2, 16_777_217)]),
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

    fn binding_for(st: &ShardedCheckpointState) -> CheckpointRestoreBinding {
        CheckpointRestoreBinding::with_default_slots(
            &st.graph_digest,
            &st.plan_digest,
            &st.dataset_digest,
            st.topology,
        )
    }

    fn run_steps(st: &mut ShardedCheckpointState, n: usize) -> Vec<(usize, u32, u64)> {
        (0..n).map(|_| advance_step(st)).collect()
    }

    #[test]
    fn t_a4_05_pos() {
        let dir = std::env::temp_dir().join(format!("tv_a4_05_pos_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut run_a = init_state();
        let mut trace_a = run_steps(&mut run_a, 5);
        let manifest = ShardedCheckpointManifest::save_sharded_atomic(&run_a, &dir, 200).unwrap();
        assert!(manifest.shards.len() >= 4);
        trace_a.extend(run_steps(&mut run_a, 5));

        let binding = binding_for(&run_a);
        let (_, mut run_b) =
            ShardedCheckpointManifest::load_sharded_verified(&dir, &binding).unwrap();
        assert_eq!(run_b.global_step, 5);
        assert_eq!(&trace_a[5..10], &run_steps(&mut run_b, 5)[..]);
        assert_eq!(run_a, run_b);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn t_a4_05_neg() {
        let dir = std::env::temp_dir().join(format!("tv_a4_05_neg_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let st = init_state();
        let manifest = ShardedCheckpointManifest::save_sharded_atomic(&st, &dir, 200).unwrap();
        let ok = binding_for(&st);

        let mut bad = ok.clone();
        bad.expected_graph_digest = "sha256:wrong-graph".to_string();
        assert_eq!(
            ShardedCheckpointManifest::load_sharded_verified(&dir, &bad)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::WeightDigest)
        );
        for idx in 0..3 {
            let mut b = ok.clone();
            match idx {
                0 => b.expected_plan_digest = "sha256:wrong-plan".into(),
                1 => b.expected_dataset_digest = "sha256:changed-dataset".into(),
                _ => b.required_slots.push("nonexistent_slot".into()),
            }
            assert!(ShardedCheckpointManifest::load_sharded_verified(&dir, &b).is_err());
        }

        let first_shard = dir.join(&manifest.shards[0].file_name);
        let orig = fs::read(&first_shard).unwrap();
        let mut flipped = orig.clone();
        flipped[10] ^= 0x01;
        fs::write(&first_shard, &flipped).unwrap();
        assert!(ShardedCheckpointManifest::load_sharded_verified(&dir, &ok).is_err());
        fs::write(&first_shard, &orig[..orig.len() - 4]).unwrap();
        assert!(ShardedCheckpointManifest::load_sharded_verified(&dir, &ok).is_err());
        fs::remove_file(&first_shard).unwrap();
        assert!(ShardedCheckpointManifest::load_sharded_verified(&dir, &ok).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tv02_save_failure_never_corrupts_previous_generation() {
        let dir = std::env::temp_dir().join(format!("tv02_ckpt_atomic_gen_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut ref_run = init_state();
        let mut ref_trace = run_steps(&mut ref_run, 5);
        let gen1_state = ref_run.clone();
        ref_trace.extend(run_steps(&mut ref_run, 5));
        let gen2_state = ref_run.clone();
        ref_trace.extend(run_steps(&mut ref_run, 5));
        let binding = binding_for(&gen1_state);

        let m1 = ShardedCheckpointManifest::save_sharded_atomic(&gen1_state, &dir, 300).unwrap();
        assert!(
            m1.shards
                .iter()
                .any(|s| s.file_name.ends_with("/moments_0003.shard"))
        );
        let gen1_snaps: Vec<(PathBuf, Vec<u8>)> = m1
            .shards
            .iter()
            .map(|s| {
                let p = dir.join(&s.file_name);
                (p.clone(), fs::read(&p).unwrap())
            })
            .collect();

        let pre_commit_faults = [
            ShardedSaveFaultPoint::WriteShard("moments_0003.shard".into()),
            ShardedSaveFaultPoint::SyncShard("moments_0003.shard".into()),
            ShardedSaveFaultPoint::RenameShard("moments_0003.shard".into()),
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
            )
            .unwrap_err();
            assert_eq!(
                classify_sharded_save_error(&err),
                ShardedSaveCommitState::PreCommitPreviousActive,
                "pre-commit fault {fault:?} misclassified: {err}"
            );
            let (rm, mut rs) =
                ShardedCheckpointManifest::load_sharded_verified(&dir, &binding).unwrap();
            assert_eq!((rm, &rs), (m1.clone(), &gen1_state));
            for (path, orig_bytes) in &gen1_snaps {
                assert_eq!(&fs::read(path).unwrap(), orig_bytes);
            }
            assert_eq!(&run_steps(&mut rs, 10)[..], &ref_trace[5..15]);
            assert_eq!(rs, ref_run);
        }

        // Crash AFTER atomic pointer rename: explicit pointer_switched_durability_unconfirmed state!
        let post_err = ShardedCheckpointManifest::save_sharded_atomic_with_fault(
            &gen2_state,
            &dir,
            300,
            Some(&ShardedSaveFaultPoint::AFTER_POINTER_RENAME_PARENT_DIR_FSYNC),
        )
        .unwrap_err();
        assert_eq!(
            classify_sharded_save_error(&post_err),
            ShardedSaveCommitState::PointerSwitchedDurabilityUnconfirmed
        );
        assert!(
            post_err
                .to_string()
                .contains(POINTER_SWITCHED_DURABILITY_UNCONFIRMED_TAG)
        );
        let outcome = ShardedCheckpointManifest::save_sharded_atomic_detailed_with_fault(
            &gen2_state,
            &dir,
            300,
            Some(&ShardedSaveFaultPoint::AfterCommitSyncParentDir),
        )
        .unwrap();
        assert_eq!(
            outcome.commit_state(),
            ShardedSaveCommitState::PointerSwitchedDurabilityUnconfirmed
        );
        assert_eq!(
            outcome.commit_state().status_str(),
            "pointer_switched_durability_unconfirmed"
        );
        assert!(!outcome.is_durably_committed());
        assert_eq!(outcome.manifest().global_step, gen2_state.global_step);

        let (m2_loaded, mut gen2_restored) =
            ShardedCheckpointManifest::load_sharded_verified(&dir, &binding).unwrap();
        assert_eq!(gen2_restored, gen2_state);
        assert_ne!(m2_loaded.shards[0].file_name, m1.shards[0].file_name);
        assert_eq!(&run_steps(&mut gen2_restored, 5)[..], &ref_trace[10..15]);
        assert_eq!(gen2_restored, ref_run);

        let m3 = ShardedCheckpointManifest::save_sharded_atomic(&ref_run, &dir, 300).unwrap();
        let (m3_loaded, restored_final) =
            ShardedCheckpointManifest::load_sharded_verified(&dir, &binding).unwrap();
        assert_eq!((m3_loaded, restored_final), (m3, ref_run));
        let gen_dirs = fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| {
                e.path().is_dir()
                    && e.file_name()
                        .to_str()
                        .is_some_and(|n| n.starts_with("gen_"))
            })
            .count();
        assert_eq!(gen_dirs, 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tv02_u64_router_hit_counts_roundtrip_lossless_and_legacy_v2_compat() {
        let dir = std::env::temp_dir().join(format!("tv02_u64_hits_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut st = init_state();
        st.router_hit_counts = BTreeMap::from([
            (0, 16_777_215_u64),
            (1, 16_777_216_u64),
            (2, 16_777_217_u64),
            (3, 1_000_000_000_001_u64),
        ]);
        let outcome =
            ShardedCheckpointManifest::save_sharded_atomic_detailed(&st, &dir, 512).unwrap();
        assert_eq!(
            outcome.commit_state(),
            ShardedSaveCommitState::CommittedDurable
        );
        assert_eq!(outcome.manifest().schema_version, 3);
        assert!(
            outcome
                .manifest()
                .present_slots
                .iter()
                .any(|s| s == ROUTER_HIT_COUNTS_U64_SLOT)
        );
        let binding = CheckpointRestoreBinding::with_default_slots(
            &st.graph_digest,
            &st.plan_digest,
            &st.dataset_digest,
            st.topology,
        );
        let (_, loaded) = ShardedCheckpointManifest::load_sharded_verified(&dir, &binding).unwrap();
        assert_eq!(loaded.router_hit_counts, st.router_hit_counts);

        // Legacy TVSHMT02 checkpoint (f32 bridge slot only, schema_version=2, no u64 slot) still loads
        // and cleanly upgrades to lossless v3 on re-save!
        let legacy_dir =
            std::env::temp_dir().join(format!("tv02_legacy_v2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&legacy_dir);
        fs::create_dir_all(&legacy_dir).unwrap();
        let mut leg = init_state();
        leg.router_hit_counts.clear();
        leg.predictor_bridge_weights.insert(
            "router_hit_counts".to_string(),
            vec![16_777_215.0, 16_777_216.0, 0.0, 42.0],
        );
        let w_bytes = encode_weights_shard(
            &leg.master_weights
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect::<Vec<_>>(),
        );
        let m_bytes = encode_moments_shard(
            &leg.adamw_moments
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect::<Vec<_>>(),
        );
        let mut meta_v2 = encode_meta_shard(&leg).unwrap();
        meta_v2[..8].copy_from_slice(SHARD_META_MAGIC);
        meta_v2.truncate(meta_v2.len() - 4);
        let mk_entry = |fname: &str, kind: CheckpointShardKind, data: &[u8]| {
            fs::write(legacy_dir.join(fname), data).unwrap();
            CheckpointShardEntry {
                file_name: fname.to_string(),
                kind,
                byte_len: data.len() as u64,
                sha256_hex: hex_lower(&sha256_bytes(data)),
            }
        };
        let leg_manifest = ShardedCheckpointManifest {
            schema_version: 2,
            global_step: leg.global_step,
            graph_digest: leg.graph_digest.clone(),
            plan_digest: leg.plan_digest.clone(),
            dataset_digest: leg.dataset_digest.clone(),
            topology: leg.topology,
            present_slots: DEFAULT_REQUIRED_SLOTS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            shards: vec![
                mk_entry("w.shard", CheckpointShardKind::MasterWeights, &w_bytes),
                mk_entry("m.shard", CheckpointShardKind::AdamWMoments, &m_bytes),
                mk_entry("meta.shard", CheckpointShardKind::MetadataState, &meta_v2),
            ],
            manifest_sha256_hex: String::new(),
        };
        let (leg_mf_bytes, _) = encode_manifest(&leg_manifest).unwrap();
        fs::write(legacy_dir.join("manifest.tvckpt"), leg_mf_bytes).unwrap();
        let (lm, mut ls) =
            ShardedCheckpointManifest::load_sharded_verified(&legacy_dir, &binding).unwrap();
        assert_eq!(lm.schema_version, 2);
        assert_eq!(
            ls.router_hit_counts,
            BTreeMap::from([(0, 16_777_215), (1, 16_777_216), (3, 42)])
        );
        ls.router_hit_counts.insert(2, 16_777_217);
        ShardedCheckpointManifest::save_sharded_atomic(&ls, &legacy_dir, 512).unwrap();
        let (up_m, up_s) =
            ShardedCheckpointManifest::load_sharded_verified(&legacy_dir, &binding).unwrap();
        assert_eq!(up_m.schema_version, 3);
        assert_eq!(up_s.router_hit_counts.get(&2), Some(&16_777_217));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&legacy_dir);
    }
}

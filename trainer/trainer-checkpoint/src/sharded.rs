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
    /// Lossless `u64` per-expert routing hit counts (`TV-02`, persisted in `TVSHMT03` metadata shard).
    pub router_hit_counts: BTreeMap<usize, u64>,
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
    router_hit_counts: BTreeMap<usize, u64>,
    has_u64_router_hit_counts: bool,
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
        if let Some(prev) = prev_gen_dir {
            if name_str == prev {
                continue;
            }
        }
        let _ = fs::remove_dir_all(&path);
    }
}

fn partition_param_map<T: Clone>(
    map: &BTreeMap<ParamId, T>,
    max_bytes: usize,
    item_bytes_fn: impl Fn(&T) -> usize,
) -> Vec<Vec<(ParamId, T)>> {
    let (mut groups, mut cur, mut cur_bytes) = (Vec::new(), Vec::new(), 12_usize);
    for (&pid, val) in map {
        let item_bytes = item_bytes_fn(val);
        if !cur.is_empty() && cur_bytes + item_bytes > max_bytes {
            groups.push(cur);
            cur = Vec::new();
            cur_bytes = 12;
        }
        cur.push((pid, val.clone()));
        cur_bytes += item_bytes;
    }
    if !cur.is_empty() || groups.is_empty() {
        groups.push(cur);
    }
    groups
}

fn partition_weights(
    weights: &BTreeMap<ParamId, Vec<f32>>,
    max_bytes: usize,
) -> Vec<Vec<(ParamId, Vec<f32>)>> {
    partition_param_map(weights, max_bytes, |v| 8 + v.len() * 4)
}

fn partition_moments(
    moments: &BTreeMap<ParamId, ParamMomentState>,
    max_bytes: usize,
) -> Vec<Vec<(ParamId, ParamMomentState)>> {
    partition_param_map(moments, max_bytes, |m| 8 + m.exp_avg.len() * 8)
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

fn read_finite_f32_vec(
    raw: &[u8],
    off: &mut usize,
    len: usize,
    require_non_neg: bool,
    err_msg: &'static str,
) -> CoreResult<Vec<f32>> {
    let mut vals = Vec::with_capacity(len);
    for _ in 0..len {
        let v = f32::from_bits(read_u32(raw, off)?);
        if !v.is_finite() || (require_non_neg && v < 0.0) {
            return Err(CoreError::ArtifactCorrupted(err_msg));
        }
        vals.push(v);
    }
    Ok(vals)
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
        let vals = read_finite_f32_vec(raw, &mut off, len, false, "non-finite weight in shard")?;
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
        for &v in mom.exp_avg.iter().chain(mom.exp_avg_sq.iter()) {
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
        let exp_avg =
            read_finite_f32_vec(raw, &mut off, len, false, "non-finite exp_avg in shard")?;
        let exp_avg_sq =
            read_finite_f32_vec(raw, &mut off, len, true, "invalid exp_avg_sq in shard")?;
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
    buf.extend_from_slice(SHARD_META_MAGIC_V3);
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

    buf.extend_from_slice(&(state.router_hit_counts.len() as u32).to_le_bytes());
    for (&expert_id, &hits) in &state.router_hit_counts {
        buf.extend_from_slice(&(expert_id as u64).to_le_bytes());
        buf.extend_from_slice(&hits.to_le_bytes());
    }

    Ok(buf)
}

fn decode_meta_shard(raw: &[u8]) -> CoreResult<MetaDecoded> {
    if raw.len() < 8 {
        return Err(CoreError::ArtifactCorrupted("invalid meta shard magic"));
    }
    let has_u64_router_hit_counts = if &raw[..8] == SHARD_META_MAGIC_V3 {
        true
    } else if &raw[..8] == SHARD_META_MAGIC {
        false
    } else {
        return Err(CoreError::ArtifactCorrupted("invalid meta shard magic"));
    };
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
        let vals = read_finite_f32_vec(raw, &mut off, len, false, "non-finite bridge weight")?;
        predictor_bridge_weights.insert(name, vals);
    }

    let n_rng = read_u32(raw, &mut off)? as usize;
    let mut rng_streams = BTreeMap::new();
    for _ in 0..n_rng {
        let name = read_str(raw, &mut off)?;
        let st = read_u64(raw, &mut off)?;
        rng_streams.insert(name, st);
    }

    let mut router_hit_counts = BTreeMap::new();
    if has_u64_router_hit_counts {
        let n_hits = read_u32(raw, &mut off)? as usize;
        for _ in 0..n_hits {
            let expert_id = usize::try_from(read_u64(raw, &mut off)?).map_err(|_| {
                CoreError::ArtifactCorrupted("router_hit_counts expert_id overflow")
            })?;
            let hits = read_u64(raw, &mut off)?;
            if router_hit_counts.insert(expert_id, hits).is_some() {
                return Err(CoreError::ArtifactCorrupted(
                    "duplicate expert_id in router_hit_counts",
                ));
            }
        }
    } else if let Some(legacy_hits) = predictor_bridge_weights.get("router_hit_counts") {
        // Legacy TVSHMT02 backward-compatibility fallback from f32 bridge slot.
        for (e, &cnt) in legacy_hits.iter().enumerate() {
            if cnt > 0.0 {
                router_hit_counts.insert(e, f64::from(cnt).round() as u64);
            }
        }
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
        router_hit_counts,
        has_u64_router_hit_counts,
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
    let b = *raw.get(*off).ok_or(CoreError::ArtifactCorrupted(
        "truncated u8 in sharded checkpoint",
    ))?;
    *off += 1;
    Ok(b)
}

fn read_u32(raw: &[u8], off: &mut usize) -> CoreResult<u32> {
    let bytes: [u8; 4] = raw
        .get(*off..*off + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or(CoreError::ArtifactCorrupted(
            "truncated u32 in sharded checkpoint",
        ))?;
    *off += 4;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(raw: &[u8], off: &mut usize) -> CoreResult<u64> {
    let bytes: [u8; 8] = raw
        .get(*off..*off + 8)
        .and_then(|s| s.try_into().ok())
        .ok_or(CoreError::ArtifactCorrupted(
            "truncated u64 in sharded checkpoint",
        ))?;
    *off += 8;
    Ok(u64::from_le_bytes(bytes))
}

fn read_str(raw: &[u8], off: &mut usize) -> CoreResult<String> {
    let len = read_u32(raw, off)? as usize;
    let slice = raw
        .get(*off..*off + len)
        .ok_or(CoreError::ArtifactCorrupted(
            "truncated string in sharded checkpoint",
        ))?;
    let s = std::str::from_utf8(slice)
        .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 in sharded checkpoint"))?
        .to_string();
    *off += len;
    Ok(s)
}

/// Pure-Rust FIPS 180-4 SHA-256 digest.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    #[rustfmt::skip]
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
        0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
        0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
        0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
        0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
        0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
        0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
    ];
    #[rustfmt::skip]
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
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
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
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

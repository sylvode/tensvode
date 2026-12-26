//! Native streaming training checkpoint root (`tv-native-stream-ckpt/v1`), `V10` crash-consistent
//! durability guard (`PointerSwitchedDurabilityUnconfirmed`), `Exact / WarmStart / Reshard`
//! stage & topology migration, and tied-parameter fold-once FP32 LoRA merger (`D20`, `§8.2`, `§9.1`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_model_ir::train_stream::{CostNormalizationSpec, NativeTrainPlan, TrainingStageId};
use tensvode_model_ir::{is_valid_lower_sha256, reject_duplicate_json_keys, sha256_hex};

use crate::sharded::{
    CURRENT_MANIFEST_POINTER_FILE, CheckpointRestoreBinding, CheckpointShardKind,
    CheckpointTopology, SHARDED_MANIFEST_MAGIC, ShardedCheckpointManifest, ShardedCheckpointState,
    ShardedSaveCommitState, ShardedSaveFaultPoint, ShardedSaveOutcome, hex_lower, sha256_bytes,
};
use crate::unique_sibling_tmp;

pub const TV_NATIVE_STREAM_CKPT_SCHEMA_V1: &str = "tv-native-stream-ckpt/v1";
pub const TV_NATIVE_RESHARD_RECEIPT_SCHEMA_V1: &str = "tv-native-reshard-receipt/v1";
pub const TV_DURABILITY_UNCONFIRMED_SCHEMA_V1: &str = "tv-native-durability-unconfirmed/v1";
pub const NATIVE_STREAM_ROOT_FILE: &str = "native_stream_root.json";
pub const DURABILITY_UNCONFIRMED_MARKER_FILE: &str = "durability_unconfirmed.json";

mod param_id_map_serde {
    use super::{BTreeMap, ParamId};
    use serde::de::Error as _;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<V: Serialize, S: Serializer>(
        map: &BTreeMap<ParamId, V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let encoded: BTreeMap<String, &V> = map.iter().map(|(k, v)| (k.0.to_string(), v)).collect();
        encoded.serialize(serializer)
    }

    pub fn deserialize<'de, V: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<ParamId, V>, D::Error> {
        let raw = BTreeMap::<String, V>::deserialize(deserializer)?;
        let mut out = BTreeMap::new();
        for (k, v) in raw {
            let id = k
                .parse::<u32>()
                .map_err(|_| D::Error::custom("invalid ParamId key in JSON map"))?;
            out.insert(ParamId(id), v);
        }
        Ok(out)
    }
}

mod param_id_f32_bits_map_serde {
    use super::{BTreeMap, ParamId};
    use serde::de::Error as _;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<ParamId, Vec<f32>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let encoded: BTreeMap<String, Vec<u32>> = map
            .iter()
            .map(|(k, vals)| (k.0.to_string(), vals.iter().map(|v| v.to_bits()).collect()))
            .collect();
        encoded.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<ParamId, Vec<f32>>, D::Error> {
        let raw = BTreeMap::<String, Vec<u32>>::deserialize(deserializer)?;
        let mut out = BTreeMap::new();
        for (k, bits_vec) in raw {
            let id = k
                .parse::<u32>()
                .map_err(|_| D::Error::custom("invalid ParamId key in ema_target_weights"))?;
            let mut floats = Vec::with_capacity(bits_vec.len());
            for bits in bits_vec {
                let v = f32::from_bits(bits);
                if !v.is_finite() {
                    return Err(D::Error::custom("non-finite f32 in ema_target_weights"));
                }
                floats.push(v);
            }
            out.insert(ParamId(id), floats);
        }
        Ok(out)
    }
}

/// Stage transition provenance recorded by [`NativeResumeMode::WarmStart`] (`§6.4`, `§8.2`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeWarmStartProvenance {
    pub init_from_stage: TrainingStageId,
    pub target_stage: TrainingStageId,
    pub init_from_digest: String,
    pub imported_param_ids: Vec<u32>,
    pub reset_newly_opened_param_ids: Vec<u32>,
}

/// Root metadata binding a native multi-task streaming checkpoint generation (`D20`, `§8.2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NativeStreamCheckpointRoot {
    pub schema: String,
    pub run_id: String,
    pub stage: TrainingStageId,
    pub global_step: u64,
    pub param_version: u64,
    pub window_cursor: u64,
    pub window_complete: bool,
    pub math_plan_digest: String,
    pub model_content_digest: String,
    pub split_lock_digest: String,
    pub per_task_denominators: BTreeMap<String, f64>,
    pub grpo_sampling_digest: Option<String>,
    pub route_policy_version: u64,
    pub rng_states: [u64; 4],
    #[serde(with = "param_id_f32_bits_map_serde")]
    pub ema_target_weights: BTreeMap<ParamId, Vec<f32>>,
    pub ema_decay: f32,
    pub amp_scale: f64,
    pub cost_spec: CostNormalizationSpec,
    pub preprocess_sha256: String,
    #[serde(with = "param_id_map_serde")]
    pub trainable_param_manifest: BTreeMap<ParamId, String>,
    #[serde(with = "param_id_map_serde")]
    pub frozen_param_digests: BTreeMap<ParamId, String>,
    #[serde(with = "param_id_map_serde")]
    pub active_steps: BTreeMap<ParamId, u64>,
    #[serde(default)]
    pub warm_start_provenance: Option<NativeWarmStartProvenance>,
    #[serde(default)]
    pub bound_manifest_sha256: Option<String>,
}

impl NativeStreamCheckpointRoot {
    #[allow(clippy::too_many_arguments)]
    pub fn from_train_plan(
        run_id: impl Into<String>,
        plan: &NativeTrainPlan,
        global_step: u64,
        param_version: u64,
        window_cursor: u64,
        window_complete: bool,
        model_content_digest: impl Into<String>,
        split_lock_digest: impl Into<String>,
        preprocess_sha256: impl Into<String>,
        rng_states: [u64; 4],
        amp_scale: f64,
        trainable_param_manifest: BTreeMap<ParamId, String>,
        frozen_param_digests: BTreeMap<ParamId, String>,
        active_steps: BTreeMap<ParamId, u64>,
    ) -> CoreResult<Self> {
        if !is_valid_lower_sha256(&plan.math_plan_digest) {
            return Err(CoreError::Config(
                "NativeTrainPlan requires a sealed 64-hex math_plan_digest before checkpointing",
            ));
        }
        let root = Self {
            schema: TV_NATIVE_STREAM_CKPT_SCHEMA_V1.to_string(),
            run_id: run_id.into(),
            stage: plan.stage,
            global_step,
            param_version,
            window_cursor,
            window_complete,
            math_plan_digest: plan.math_plan_digest.clone(),
            model_content_digest: model_content_digest.into(),
            split_lock_digest: split_lock_digest.into(),
            per_task_denominators: BTreeMap::new(),
            grpo_sampling_digest: None,
            route_policy_version: 1,
            rng_states,
            ema_target_weights: BTreeMap::new(),
            ema_decay: 0.0,
            amp_scale,
            cost_spec: plan.cost_spec,
            preprocess_sha256: preprocess_sha256.into(),
            trainable_param_manifest,
            frozen_param_digests,
            active_steps,
            warm_start_provenance: None,
            bound_manifest_sha256: None,
        };
        root.validate()?;
        Ok(root)
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.schema != TV_NATIVE_STREAM_CKPT_SCHEMA_V1 {
            return Err(CoreError::ArtifactVerify(
                "NativeStreamCheckpointRoot schema must equal `tv-native-stream-ckpt/v1`",
            ));
        }
        if self.run_id.trim().is_empty() {
            return Err(CoreError::Config("NativeStreamCheckpointRoot empty run_id"));
        }
        for d in [
            &self.math_plan_digest,
            &self.model_content_digest,
            &self.split_lock_digest,
            &self.preprocess_sha256,
        ] {
            if !is_valid_lower_sha256(d) {
                return Err(CoreError::ArtifactVerify(
                    "NativeStreamCheckpointRoot requires 64-hex lowercase SHA-256 digests",
                ));
            }
        }
        if let Some(ref gd) = self.grpo_sampling_digest
            && !is_valid_lower_sha256(gd)
        {
            return Err(CoreError::ArtifactVerify("invalid grpo_sampling_digest"));
        }
        if !self.ema_decay.is_finite() || !(0.0..1.0).contains(&self.ema_decay) {
            return Err(CoreError::Config("ema_decay must be finite in [0.0, 1.0)"));
        }
        if !self.amp_scale.is_finite() || self.amp_scale <= 0.0 {
            return Err(CoreError::NumericalFault("amp_scale must be finite > 0"));
        }
        self.cost_spec.validate()?;
        if self
            .per_task_denominators
            .values()
            .any(|&d| !d.is_finite() || d < 0.0)
        {
            return Err(CoreError::NumericalFault("invalid per_task_denominators"));
        }
        if self
            .ema_target_weights
            .values()
            .any(|vec| vec.iter().any(|v| !v.is_finite()))
        {
            return Err(CoreError::NumericalFault("non-finite ema_target_weights"));
        }
        if self.trainable_param_manifest.is_empty()
            || self
                .trainable_param_manifest
                .values()
                .any(|n| n.trim().is_empty() || n.contains('*'))
        {
            return Err(CoreError::Config(
                "trainable_param_manifest must be non-empty and forbids wildcards",
            ));
        }
        if self
            .frozen_param_digests
            .values()
            .any(|s| !is_valid_lower_sha256(s))
        {
            return Err(CoreError::ArtifactVerify("invalid frozen_param_digests"));
        }
        if self
            .trainable_param_manifest
            .keys()
            .any(|pid| self.frozen_param_digests.contains_key(pid))
        {
            return Err(CoreError::Config(
                "ParamId cannot appear in both trainable_param_manifest and frozen_param_digests",
            ));
        }
        Ok(())
    }
}

/// Durable marker persisted to `durability_unconfirmed.json` (`V10`, `§8.2`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DurabilityUnconfirmedMarker {
    pub schema: String,
    pub commit_state: String,
    pub run_id: String,
    pub generation: u64,
    pub generation_dir: String,
    pub global_step: u64,
    pub param_version: u64,
    pub manifest_sha256_hex: String,
    pub io_error: String,
}

/// Structured outcome of [`save_native_stream_checkpoint_with_fault`] (`V10`).
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq)]
pub enum NativeCheckpointSaveOutcome {
    CommittedDurable {
        manifest: ShardedCheckpointManifest,
        root: NativeStreamCheckpointRoot,
    },
    PointerSwitchedDurabilityUnconfirmed {
        manifest: ShardedCheckpointManifest,
        root: NativeStreamCheckpointRoot,
        marker: DurabilityUnconfirmedMarker,
    },
}

impl NativeCheckpointSaveOutcome {
    #[must_use]
    pub const fn commit_state(&self) -> ShardedSaveCommitState {
        match self {
            Self::CommittedDurable { .. } => ShardedSaveCommitState::CommittedDurable,
            Self::PointerSwitchedDurabilityUnconfirmed { .. } => {
                ShardedSaveCommitState::PointerSwitchedDurabilityUnconfirmed
            }
        }
    }

    #[must_use]
    pub const fn is_durably_committed(&self) -> bool {
        matches!(self, Self::CommittedDurable { .. })
    }
}

/// Verified checkpoint state returned by [`inspect_or_recover_native_checkpoint`].
#[derive(Clone, Debug, PartialEq)]
pub struct RecoveredNativeCheckpoint {
    pub manifest: ShardedCheckpointManifest,
    pub root: NativeStreamCheckpointRoot,
    pub state: ShardedCheckpointState,
    pub purged_temp_files: usize,
    pub purged_uncommitted_generations: usize,
}

fn write_json_atomic(dst_path: &Path, bytes: &[u8], sync_parent: bool) -> CoreResult<()> {
    let tmp_path = unique_sibling_tmp(dst_path, "json.tmp");
    {
        let mut f = fs::File::create(&tmp_path)
            .map_err(|e| CoreError::IoError(format!("create {}: {e}", tmp_path.display())))?;
        f.write_all(bytes)
            .map_err(|e| CoreError::IoError(format!("write {}: {e}", tmp_path.display())))?;
        if sync_parent {
            f.sync_all()
                .map_err(|e| CoreError::IoError(format!("sync {}: {e}", tmp_path.display())))?;
        } else {
            let _ = f.sync_all();
        }
    }
    fs::rename(&tmp_path, dst_path)
        .map_err(|e| CoreError::IoError(format!("rename {}: {e}", dst_path.display())))?;
    if sync_parent {
        sync_parent_dir_if_unix(dst_path)?;
    }
    Ok(())
}

#[cfg(unix)]
fn sync_parent_dir_if_unix(path: &Path) -> CoreResult<()> {
    if let Some(parent) = path.parent() {
        let dir_path = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let dir = fs::File::open(dir_path)
            .map_err(|e| CoreError::IoError(format!("open parent dir: {e}")))?;
        dir.sync_all()
            .map_err(|e| CoreError::IoError(format!("fsync parent dir: {e}")))?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn sync_parent_dir_if_unix(_path: &Path) -> CoreResult<()> {
    Ok(())
}

fn extract_generation_dir_from_manifest(
    manifest: &ShardedCheckpointManifest,
) -> CoreResult<String> {
    let first = manifest.shards.first().ok_or(CoreError::ArtifactCorrupted(
        "sharded manifest contains zero shards",
    ))?;
    let (gen_dir, _) = first
        .file_name
        .split_once('/')
        .ok_or(CoreError::ArtifactCorrupted(
            "shard entry missing generation directory prefix",
        ))?;
    if gen_dir.is_empty() || gen_dir.contains("..") || gen_dir.contains('\\') {
        return Err(CoreError::ArtifactCorrupted(
            "invalid generation directory name in manifest",
        ));
    }
    Ok(gen_dir.to_string())
}

/// Reads `durability_unconfirmed.json` if present (`V10`).
pub fn read_durability_unconfirmed_marker(
    root_dir: &Path,
) -> CoreResult<Option<DurabilityUnconfirmedMarker>> {
    let marker_path = root_dir.join(DURABILITY_UNCONFIRMED_MARKER_FILE);
    if !marker_path.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&marker_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", marker_path.display())))?;
    reject_duplicate_json_keys(&raw)?;
    let marker: DurabilityUnconfirmedMarker = serde_json::from_str(&raw)
        .map_err(|_| CoreError::ArtifactCorrupted("corrupt durability_unconfirmed.json marker"))?;
    if marker.schema != TV_DURABILITY_UNCONFIRMED_SCHEMA_V1 {
        return Err(CoreError::ArtifactCorrupted(
            "unexpected schema in durability_unconfirmed.json",
        ));
    }
    Ok(Some(marker))
}

fn enforce_no_unresolved_durability_marker(root_dir: &Path) -> CoreResult<()> {
    if read_durability_unconfirmed_marker(root_dir)?.is_some() {
        return Err(CoreError::ArtifactVerify(
            "V10 pointer_switched_durability_unconfirmed: automatic retry, cleanup, and +1 step advancement are forbidden until explicit operator reconciliation",
        ));
    }
    Ok(())
}

/// Atomically saves a native streaming checkpoint on a complete window boundary (`D20`, `V10`).
pub fn save_native_stream_checkpoint(
    root_dir: &Path,
    root_meta: &NativeStreamCheckpointRoot,
    sharded_state: &ShardedCheckpointState,
    max_per_shard: usize,
) -> CoreResult<NativeCheckpointSaveOutcome> {
    save_native_stream_checkpoint_with_fault(
        root_dir,
        root_meta,
        sharded_state,
        max_per_shard,
        None,
    )
}

/// Fault-injectable atomic checkpoint save enforcing complete-window boundaries and `V10`
/// `PointerSwitchedDurabilityUnconfirmed` crash-consistency (`D20`, `V10`, `§8.2`).
pub fn save_native_stream_checkpoint_with_fault(
    root_dir: &Path,
    root_meta: &NativeStreamCheckpointRoot,
    sharded_state: &ShardedCheckpointState,
    max_per_shard: usize,
    fault: Option<ShardedSaveFaultPoint>,
) -> CoreResult<NativeCheckpointSaveOutcome> {
    enforce_no_unresolved_durability_marker(root_dir)?;
    if !root_meta.window_complete {
        return Err(CoreError::Config(
            "native stream checkpoint save refused: requires complete window boundary (window_complete == true)",
        ));
    }
    root_meta.validate()?;
    if root_meta.global_step != sharded_state.global_step
        || root_meta.amp_scale.to_bits() != sharded_state.amp_scale.to_bits()
        || root_meta.active_steps != sharded_state.per_param_active_steps
    {
        return Err(CoreError::Config(
            "NativeStreamCheckpointRoot step, amp_scale, or active_steps mismatch with ShardedCheckpointState",
        ));
    }
    if root_meta
        .trainable_param_manifest
        .keys()
        .any(|pid| !sharded_state.master_weights.contains_key(pid))
    {
        return Err(CoreError::Config(
            "trainable_param_manifest references ParamId absent from master_weights",
        ));
    }

    let mut aligned_state = sharded_state.clone();
    aligned_state.plan_digest = root_meta.math_plan_digest.clone();
    aligned_state.graph_digest = root_meta.model_content_digest.clone();
    aligned_state.dataset_digest = root_meta.split_lock_digest.clone();

    let outcome = ShardedCheckpointManifest::save_sharded_atomic_detailed_with_fault(
        &aligned_state,
        root_dir,
        max_per_shard,
        fault.as_ref(),
    )?;

    match outcome {
        ShardedSaveOutcome::CommittedDurable(manifest) => {
            let gen_dir_name = extract_generation_dir_from_manifest(&manifest)?;
            let mut sealed_root = root_meta.clone();
            sealed_root.bound_manifest_sha256 = Some(manifest.manifest_sha256_hex.clone());
            let root_bytes = serde_json::to_vec_pretty(&sealed_root)
                .map_err(|_| CoreError::Config("failed to serialize NativeStreamCheckpointRoot"))?;
            write_json_atomic(
                &root_dir.join(&gen_dir_name).join(NATIVE_STREAM_ROOT_FILE),
                &root_bytes,
                true,
            )?;
            write_json_atomic(&root_dir.join(NATIVE_STREAM_ROOT_FILE), &root_bytes, true)?;
            Ok(NativeCheckpointSaveOutcome::CommittedDurable {
                manifest,
                root: sealed_root,
            })
        }
        ShardedSaveOutcome::PointerSwitchedDurabilityUnconfirmed {
            manifest,
            generation,
            generation_dir,
            io_error,
        } => {
            let mut sealed_root = root_meta.clone();
            sealed_root.bound_manifest_sha256 = Some(manifest.manifest_sha256_hex.clone());
            let root_bytes = serde_json::to_vec_pretty(&sealed_root)
                .map_err(|_| CoreError::Config("failed to serialize NativeStreamCheckpointRoot"))?;
            write_json_atomic(
                &root_dir.join(&generation_dir).join(NATIVE_STREAM_ROOT_FILE),
                &root_bytes,
                false,
            )?;
            let marker = DurabilityUnconfirmedMarker {
                schema: TV_DURABILITY_UNCONFIRMED_SCHEMA_V1.to_string(),
                commit_state: ShardedSaveCommitState::PointerSwitchedDurabilityUnconfirmed
                    .status_str()
                    .to_string(),
                run_id: sealed_root.run_id.clone(),
                generation,
                generation_dir,
                global_step: sealed_root.global_step,
                param_version: sealed_root.param_version,
                manifest_sha256_hex: manifest.manifest_sha256_hex.clone(),
                io_error,
            };
            let marker_bytes = serde_json::to_vec_pretty(&marker).map_err(|_| {
                CoreError::Config("failed to serialize DurabilityUnconfirmedMarker")
            })?;
            write_json_atomic(
                &root_dir.join(DURABILITY_UNCONFIRMED_MARKER_FILE),
                &marker_bytes,
                false,
            )?;
            Ok(
                NativeCheckpointSaveOutcome::PointerSwitchedDurabilityUnconfirmed {
                    manifest,
                    root: sealed_root,
                    marker,
                },
            )
        }
    }
}

#[derive(Deserialize)]
struct CurrentPointerInspect {
    generation_dir: String,
    manifest_rel_path: String,
    manifest_sha256_hex: String,
    global_step: u64,
}

fn read_pointer_for_recovery(root_dir: &Path) -> CoreResult<CurrentPointerInspect> {
    let ptr_path = root_dir.join(CURRENT_MANIFEST_POINTER_FILE);
    let raw = fs::read_to_string(&ptr_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", ptr_path.display())))?;
    reject_duplicate_json_keys(&raw)?;
    serde_json::from_str(&raw)
        .map_err(|_| CoreError::ArtifactCorrupted("malformed current_manifest.json"))
}

fn cleanup_uncommitted_artifacts(
    root_dir: &Path,
    active_gen_dir: &str,
) -> CoreResult<(usize, usize)> {
    let (mut purged_tmp, mut purged_gens) = (0_usize, 0_usize);
    let entries = fs::read_dir(root_dir)
        .map_err(|e| CoreError::IoError(format!("read_dir {}: {e}", root_dir.display())))?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(ns) = name.to_str() else { continue };
        let path = entry.path();
        if ns.starts_with('.') && ns.contains(".tmp") {
            let _ = fs::remove_file(&path);
            purged_tmp += 1;
        } else if ns.starts_with("gen_") && path.is_dir() {
            if ns != active_gen_dir
                && (!path.join("manifest.tvckpt").exists()
                    || !path.join(NATIVE_STREAM_ROOT_FILE).exists())
            {
                let _ = fs::remove_dir_all(&path);
                purged_gens += 1;
            } else if ns == active_gen_dir
                && let Ok(subs) = fs::read_dir(&path)
            {
                for sub in subs.flatten() {
                    if let Some(sn) = sub.file_name().to_str()
                        && sn.starts_with('.')
                        && sn.contains(".tmp")
                    {
                        let _ = fs::remove_file(sub.path());
                        purged_tmp += 1;
                    }
                }
            }
        }
    }
    Ok((purged_tmp, purged_gens))
}

fn extract_topology_from_raw_manifest(raw: &[u8]) -> CoreResult<CheckpointTopology> {
    if raw.len() < 36 || &raw[..8] != SHARDED_MANIFEST_MAGIC {
        return Err(CoreError::ArtifactCorrupted(
            "invalid TVSHMF02 header in manifest.tvckpt",
        ));
    }
    let mut pos: usize = 20; // magic(8) + schema_version(4) + global_step(8)
    for _ in 0..3 {
        let end_len = pos
            .checked_add(4)
            .ok_or(CoreError::ArtifactCorrupted("manifest offset overflow"))?;
        if end_len > raw.len() {
            return Err(CoreError::ArtifactCorrupted("truncated manifest string"));
        }
        let slen =
            u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        pos = end_len
            .checked_add(slen)
            .ok_or(CoreError::ArtifactCorrupted("manifest string overflow"))?;
        if pos > raw.len() {
            return Err(CoreError::ArtifactCorrupted("truncated manifest string"));
        }
    }
    if pos.checked_add(16).is_none_or(|e| e > raw.len()) {
        return Err(CoreError::ArtifactCorrupted("truncated manifest topology"));
    }
    let rd = |o: usize| -> usize {
        u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) as usize
    };
    Ok(CheckpointTopology {
        dp_size: rd(pos),
        tp_size: rd(pos + 4),
        cp_size: rd(pos + 8),
        rank: rd(pos + 12),
    })
}

fn load_verified_generation_internal(
    root_dir: &Path,
    purged_temp_files: usize,
    purged_uncommitted_generations: usize,
) -> CoreResult<RecoveredNativeCheckpoint> {
    let ptr = read_pointer_for_recovery(root_dir)?;
    let gen_root = root_dir
        .join(&ptr.generation_dir)
        .join(NATIVE_STREAM_ROOT_FILE);
    let root_path = if gen_root.exists() {
        gen_root
    } else {
        root_dir.join(NATIVE_STREAM_ROOT_FILE)
    };
    let raw_root = fs::read_to_string(&root_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", root_path.display())))?;
    reject_duplicate_json_keys(&raw_root)?;
    let root: NativeStreamCheckpointRoot = serde_json::from_str(&raw_root)
        .map_err(|_| CoreError::ArtifactCorrupted("malformed native_stream_root.json"))?;
    root.validate()?;
    if let Some(ref bound_sha) = root.bound_manifest_sha256
        && bound_sha != &ptr.manifest_sha256_hex
    {
        return Err(CoreError::ArtifactVerify(
            "native_stream_root.json bound_manifest_sha256 mismatch against current_manifest.json",
        ));
    }
    if root.global_step != ptr.global_step {
        return Err(CoreError::ArtifactVerify(
            "native_stream_root.json global_step mismatch against current_manifest.json",
        ));
    }
    let manifest_raw = fs::read(root_dir.join(&ptr.manifest_rel_path))
        .map_err(|e| CoreError::IoError(format!("read active manifest.tvckpt: {e}")))?;
    let topology = extract_topology_from_raw_manifest(&manifest_raw)?;
    let binding = CheckpointRestoreBinding::with_default_slots(
        root.model_content_digest.clone(),
        root.math_plan_digest.clone(),
        root.split_lock_digest.clone(),
        topology,
    );
    let (manifest, state) = ShardedCheckpointManifest::load_sharded_verified(root_dir, &binding)?;
    if manifest.manifest_sha256_hex != ptr.manifest_sha256_hex {
        return Err(CoreError::ArtifactVerify(
            "verified manifest SHA-256 disagrees with current_manifest.json",
        ));
    }
    Ok(RecoveredNativeCheckpoint {
        manifest,
        root,
        state,
        purged_temp_files,
        purged_uncommitted_generations,
    })
}

/// Inspects `root_dir`, refusing automatic retry or `+1` step advancement whenever
/// `durability_unconfirmed.json` is unresolved (`V10`), and cleaning pre-pointer temp/aborted files!
pub fn inspect_or_recover_native_checkpoint(
    root_dir: &Path,
) -> CoreResult<RecoveredNativeCheckpoint> {
    enforce_no_unresolved_durability_marker(root_dir)?;
    let ptr = read_pointer_for_recovery(root_dir)?;
    let (purged_tmp, purged_gens) = cleanup_uncommitted_artifacts(root_dir, &ptr.generation_dir)?;
    load_verified_generation_internal(root_dir, purged_tmp, purged_gens)
}

/// Explicit operator-only reconciliation after verifying `PointerSwitchedDurabilityUnconfirmed` (`V10`).
pub fn reconcile_durability_unconfirmed_explicit(
    root_dir: &Path,
) -> CoreResult<RecoveredNativeCheckpoint> {
    let marker = read_durability_unconfirmed_marker(root_dir)?.ok_or(CoreError::Config(
        "reconcile_durability_unconfirmed_explicit requires durability_unconfirmed.json",
    ))?;
    let recovered = load_verified_generation_internal(root_dir, 0, 0)?;
    if recovered.manifest.manifest_sha256_hex != marker.manifest_sha256_hex
        || recovered.root.global_step != marker.global_step
    {
        return Err(CoreError::ArtifactVerify(
            "durability_unconfirmed.json does not match on-disk switched generation",
        ));
    }
    let root_bytes = serde_json::to_vec_pretty(&recovered.root)
        .map_err(|_| CoreError::Config("failed to serialize reconciled root"))?;
    write_json_atomic(&root_dir.join(NATIVE_STREAM_ROOT_FILE), &root_bytes, true)?;
    fs::remove_file(root_dir.join(DURABILITY_UNCONFIRMED_MARKER_FILE))
        .map_err(|e| CoreError::IoError(format!("remove durability_unconfirmed.json: {e}")))?;
    sync_parent_dir_if_unix(&root_dir.join(CURRENT_MANIFEST_POINTER_FILE))?;
    Ok(recovered)
}

/// Resume/migration mode for native streaming checkpoints (`D20`, `§6.4`, `§8.2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeResumeMode {
    Exact,
    WarmStart { allowed_params: BTreeSet<ParamId> },
    Reshard { new_shard_count: usize },
}

/// Bit-exact invariants verified fail-closed under [`NativeResumeMode::Exact`] (`V08`, `A-N4-01`).
#[derive(Clone, Debug, PartialEq)]
pub struct NativeExactResumeExpectation {
    pub math_plan_digest: String,
    pub model_content_digest: String,
    pub split_lock_digest: String,
    pub stage: TrainingStageId,
    pub cost_spec: CostNormalizationSpec,
    pub preprocess_sha256: String,
    pub frozen_param_digests: BTreeMap<ParamId, String>,
    pub trainable_param_manifest: BTreeMap<ParamId, String>,
    pub expected_topology: CheckpointTopology,
}

/// Target stage parameter initialization consumed by [`NativeResumeMode::WarmStart`].
#[derive(Clone, Debug)]
pub struct NativeWarmStartTargetSpec {
    pub target_stage: TrainingStageId,
    pub target_math_plan_digest: String,
    pub target_model_content_digest: String,
    pub target_split_lock_digest: String,
    pub target_preprocess_sha256: String,
    pub target_cost_spec: CostNormalizationSpec,
    pub target_trainable_manifest: BTreeMap<ParamId, String>,
    pub target_init_weights: BTreeMap<ParamId, Vec<f32>>,
    pub target_frozen_digests: BTreeMap<ParamId, String>,
}

/// Verifiable receipt emitted by [`NativeResumeMode::Reshard`] (`§8.2`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeReshardMigrationReceipt {
    pub schema: String,
    pub source_manifest_sha256: String,
    pub target_manifest_sha256: String,
    pub requested_new_shard_count: usize,
    pub old_weight_shard_count: usize,
    pub new_weight_shard_count: usize,
    pub old_moment_shard_count: usize,
    pub new_moment_shard_count: usize,
    pub param_count: usize,
    pub moment_param_count: usize,
    pub logical_shard_assignments: Vec<Vec<u32>>,
    pub weights_aggregate_sha256: String,
    pub moments_aggregate_sha256: String,
    pub active_steps_sha256: String,
}

/// Structured output of [`resume_native_stream_checkpoint`].
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq)]
pub enum NativeResumeOutcome {
    Exact {
        manifest: ShardedCheckpointManifest,
        root: NativeStreamCheckpointRoot,
        state: ShardedCheckpointState,
    },
    WarmStart {
        root: NativeStreamCheckpointRoot,
        state: ShardedCheckpointState,
        provenance: NativeWarmStartProvenance,
    },
    Reshard {
        manifest: ShardedCheckpointManifest,
        root: NativeStreamCheckpointRoot,
        state: ShardedCheckpointState,
        receipt: NativeReshardMigrationReceipt,
    },
}

fn cost_spec_bits_eq(a: &CostNormalizationSpec, b: &CostNormalizationSpec) -> bool {
    a.reference_ms.to_bits() == b.reference_ms.to_bits()
        && a.cap.to_bits() == b.cap.to_bits()
        && a.lambda_action.to_bits() == b.lambda_action.to_bits()
        && a.allow_cost_free_policy == b.allow_cost_free_policy
}

fn aggregate_weights_sha256(weights: &BTreeMap<ParamId, Vec<f32>>) -> String {
    let mut buf = Vec::new();
    for (&pid, vec) in weights {
        buf.extend_from_slice(&pid.0.to_le_bytes());
        buf.extend_from_slice(&(vec.len() as u64).to_le_bytes());
        for &v in vec {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    hex_lower(&sha256_bytes(&buf))
}

fn aggregate_moments_sha256(
    moments: &BTreeMap<ParamId, tensvode_optimizer_state::ParamMomentState>,
) -> String {
    let mut buf = Vec::new();
    for (&pid, mom) in moments {
        buf.extend_from_slice(&pid.0.to_le_bytes());
        buf.extend_from_slice(&(mom.exp_avg.len() as u64).to_le_bytes());
        for &m in mom.exp_avg.iter().chain(&mom.exp_avg_sq) {
            buf.extend_from_slice(&m.to_bits().to_le_bytes());
        }
    }
    hex_lower(&sha256_bytes(&buf))
}

fn aggregate_active_steps_sha256(steps: &BTreeMap<ParamId, u64>) -> String {
    let mut buf = Vec::new();
    for (&pid, &s) in steps {
        buf.extend_from_slice(&pid.0.to_le_bytes());
        buf.extend_from_slice(&s.to_le_bytes());
    }
    hex_lower(&sha256_bytes(&buf))
}

/// Executes fail-closed `Exact`, `WarmStart`, or `Reshard` checkpoint restoration (`D20`, `§8.2`).
pub fn resume_native_stream_checkpoint(
    source_root_dir: &Path,
    mode: &NativeResumeMode,
    exact_exp: Option<&NativeExactResumeExpectation>,
    warm_target: Option<&NativeWarmStartTargetSpec>,
    reshard_dst_dir: Option<&Path>,
) -> CoreResult<NativeResumeOutcome> {
    let recovered = inspect_or_recover_native_checkpoint(source_root_dir)?;
    match mode {
        NativeResumeMode::Exact => {
            let exp = exact_exp.ok_or(CoreError::Config(
                "NativeResumeMode::Exact requires NativeExactResumeExpectation",
            ))?;
            if recovered.root.math_plan_digest != exp.math_plan_digest
                || recovered.root.model_content_digest != exp.model_content_digest
                || recovered.root.split_lock_digest != exp.split_lock_digest
                || recovered.root.stage != exp.stage
                || !cost_spec_bits_eq(&recovered.root.cost_spec, &exp.cost_spec)
                || recovered.root.preprocess_sha256 != exp.preprocess_sha256
                || recovered.root.frozen_param_digests != exp.frozen_param_digests
                || recovered.root.trainable_param_manifest != exp.trainable_param_manifest
                || recovered.manifest.topology != exp.expected_topology
            {
                return Err(CoreError::ArtifactVerify(
                    "exact checkpoint resume rejected: plan, model, split, stage, cost, preprocess, frozen, trainable, or topology drifted",
                ));
            }
            Ok(NativeResumeOutcome::Exact {
                manifest: recovered.manifest,
                root: recovered.root,
                state: recovered.state,
            })
        }
        NativeResumeMode::WarmStart { allowed_params } => {
            let target = warm_target.ok_or(CoreError::Config(
                "NativeResumeMode::WarmStart requires NativeWarmStartTargetSpec",
            ))?;
            if allowed_params.is_empty() || target.target_trainable_manifest.is_empty() {
                return Err(CoreError::Config(
                    "WarmStart requires non-empty allowed_params and target_trainable_manifest",
                ));
            }
            for &pid in allowed_params {
                let sw =
                    recovered
                        .state
                        .master_weights
                        .get(&pid)
                        .ok_or(CoreError::ArtifactVerify(
                            "WarmStart allowed_params missing from source",
                        ))?;
                let dw = target
                    .target_init_weights
                    .get(&pid)
                    .ok_or(CoreError::Config(
                        "WarmStart allowed_params missing from target_init_weights",
                    ))?;
                if sw.len() != dw.len() {
                    return Err(CoreError::InvalidLayout(
                        "WarmStart allowed_params tensor length mismatch",
                    ));
                }
            }

            let mut new_master_weights = BTreeMap::new();
            let mut new_active_steps = BTreeMap::new();
            let (mut imported_ids, mut newly_opened_ids) = (Vec::new(), Vec::new());
            for &pid in target.target_trainable_manifest.keys() {
                let init_w = target
                    .target_init_weights
                    .get(&pid)
                    .ok_or(CoreError::Config(
                        "target_trainable_manifest entry missing from target_init_weights",
                    ))?;
                if init_w.iter().any(|v| !v.is_finite()) {
                    return Err(CoreError::NumericalFault("non-finite target_init_weights"));
                }
                if allowed_params.contains(&pid) {
                    let sw = recovered
                        .state
                        .master_weights
                        .get(&pid)
                        .ok_or(CoreError::ArtifactVerify("missing source weight"))?;
                    new_master_weights.insert(pid, sw.clone());
                    imported_ids.push(pid.0);
                } else {
                    new_master_weights.insert(pid, init_w.clone());
                    newly_opened_ids.push(pid.0);
                }
                new_active_steps.insert(pid, 0_u64);
            }

            let provenance = NativeWarmStartProvenance {
                init_from_stage: recovered.root.stage,
                target_stage: target.target_stage,
                init_from_digest: recovered.manifest.manifest_sha256_hex.clone(),
                imported_param_ids: imported_ids,
                reset_newly_opened_param_ids: newly_opened_ids,
            };
            let mut new_state = recovered.state;
            new_state.global_step = 0;
            new_state.optimizer_global_step = 0;
            new_state.sampler_epoch = 0;
            new_state.sampler_cursor = 0;
            new_state.graph_digest = target.target_model_content_digest.clone();
            new_state.plan_digest = target.target_math_plan_digest.clone();
            new_state.dataset_digest = target.target_split_lock_digest.clone();
            new_state.master_weights = new_master_weights;
            new_state.adamw_moments.clear();
            new_state.per_param_active_steps = new_active_steps.clone();

            let new_root = NativeStreamCheckpointRoot {
                schema: TV_NATIVE_STREAM_CKPT_SCHEMA_V1.to_string(),
                run_id: recovered.root.run_id,
                stage: target.target_stage,
                global_step: 0,
                param_version: 1,
                window_cursor: 0,
                window_complete: true,
                math_plan_digest: target.target_math_plan_digest.clone(),
                model_content_digest: target.target_model_content_digest.clone(),
                split_lock_digest: target.target_split_lock_digest.clone(),
                per_task_denominators: BTreeMap::new(),
                grpo_sampling_digest: None,
                route_policy_version: recovered.root.route_policy_version,
                rng_states: recovered.root.rng_states,
                ema_target_weights: BTreeMap::new(),
                ema_decay: recovered.root.ema_decay,
                amp_scale: new_state.amp_scale,
                cost_spec: target.target_cost_spec,
                preprocess_sha256: target.target_preprocess_sha256.clone(),
                trainable_param_manifest: target.target_trainable_manifest.clone(),
                frozen_param_digests: target.target_frozen_digests.clone(),
                active_steps: new_active_steps,
                warm_start_provenance: Some(provenance.clone()),
                bound_manifest_sha256: None,
            };
            new_root.validate()?;
            Ok(NativeResumeOutcome::WarmStart {
                root: new_root,
                state: new_state,
                provenance,
            })
        }
        NativeResumeMode::Reshard { new_shard_count } => {
            if *new_shard_count == 0 {
                return Err(CoreError::Config("Reshard requires new_shard_count >= 1"));
            }
            let dst_dir: PathBuf = match reshard_dst_dir {
                Some(d) => d.to_path_buf(),
                None => source_root_dir.join(format!("reshard_{new_shard_count}")),
            };
            let src_w_sha = aggregate_weights_sha256(&recovered.state.master_weights);
            let src_m_sha = aggregate_moments_sha256(&recovered.state.adamw_moments);
            let src_s_sha = aggregate_active_steps_sha256(&recovered.state.per_param_active_steps);

            let mut logical_buckets: Vec<Vec<u32>> = vec![Vec::new(); *new_shard_count];
            for (idx, pid) in recovered.state.master_weights.keys().enumerate() {
                logical_buckets[idx % *new_shard_count].push(pid.0);
            }
            let total_w_bytes: usize = recovered
                .state
                .master_weights
                .values()
                .map(|w| 8 + w.len() * 4)
                .sum();
            let target_max_per_shard = if *new_shard_count <= 1 {
                total_w_bytes.saturating_add(4096).max(4096)
            } else {
                (total_w_bytes.div_ceil(*new_shard_count) + 12).max(128)
            };

            let mut migrated_state = recovered.state.clone();
            migrated_state.topology.tp_size = *new_shard_count;
            let saved = save_native_stream_checkpoint_with_fault(
                &dst_dir,
                &recovered.root,
                &migrated_state,
                target_max_per_shard,
                None,
            )?;
            let NativeCheckpointSaveOutcome::CommittedDurable {
                manifest: new_manifest,
                ..
            } = saved
            else {
                return Err(CoreError::IoError(
                    "reshard destination save not CommittedDurable".to_string(),
                ));
            };

            let reloaded = inspect_or_recover_native_checkpoint(&dst_dir)?;
            let dst_w_sha = aggregate_weights_sha256(&reloaded.state.master_weights);
            let dst_m_sha = aggregate_moments_sha256(&reloaded.state.adamw_moments);
            let dst_s_sha = aggregate_active_steps_sha256(&reloaded.state.per_param_active_steps);
            if src_w_sha != dst_w_sha || src_m_sha != dst_m_sha || src_s_sha != dst_s_sha {
                return Err(CoreError::ArtifactVerify(
                    "Reshard migration SHA-256 verification failed",
                ));
            }
            let cnt = |m: &ShardedCheckpointManifest, k: CheckpointShardKind| -> usize {
                m.shards.iter().filter(|s| s.kind == k).count()
            };
            let old_w_cnt = cnt(&recovered.manifest, CheckpointShardKind::MasterWeights);
            let new_w_cnt = cnt(&new_manifest, CheckpointShardKind::MasterWeights);
            let old_m_cnt = cnt(&recovered.manifest, CheckpointShardKind::AdamWMoments);
            let new_m_cnt = cnt(&new_manifest, CheckpointShardKind::AdamWMoments);
            let receipt = NativeReshardMigrationReceipt {
                schema: TV_NATIVE_RESHARD_RECEIPT_SCHEMA_V1.to_string(),
                source_manifest_sha256: recovered.manifest.manifest_sha256_hex,
                target_manifest_sha256: new_manifest.manifest_sha256_hex,
                requested_new_shard_count: *new_shard_count,
                old_weight_shard_count: old_w_cnt,
                new_weight_shard_count: new_w_cnt,
                old_moment_shard_count: old_m_cnt,
                new_moment_shard_count: new_m_cnt,
                param_count: reloaded.state.master_weights.len(),
                moment_param_count: reloaded.state.adamw_moments.len(),
                logical_shard_assignments: logical_buckets,
                weights_aggregate_sha256: dst_w_sha,
                moments_aggregate_sha256: dst_m_sha,
                active_steps_sha256: dst_s_sha,
            };
            Ok(NativeResumeOutcome::Reshard {
                manifest: reloaded.manifest,
                root: reloaded.root,
                state: reloaded.state,
                receipt,
            })
        }
    }
}

/// Alias coordinate view mapping logical LoRA `[out_dim, in_dim]` onto canonical `[rows, cols]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraAliasViewTransform {
    Identity,
    Transpose2D,
}

/// Architectural role of a parameter candidate during export folding (`§9.1` item 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraFoldComponentRole {
    TrunkLinear,
    NonlinearJamPredictor,
    DynamicRoutePolicy,
    GatedBridgeOrGate,
}

/// Full-precision canonical physical master tensor eligible for at-most-once LoRA folding.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalMasterTensor {
    pub canonical_id: ParamId,
    pub canonical_name: String,
    pub rows: usize,
    pub cols: usize,
    pub master_dtype: DType,
    pub weights_fp32: Vec<f32>,
}

/// Logical LoRA adapter delta `Delta = (alpha / rank) * B * A` targeting `canonical_param_id`.
#[derive(Clone, Debug, PartialEq)]
pub struct LogicalLoraDeltaCandidate {
    pub logical_param_id: ParamId,
    pub logical_name: String,
    pub canonical_param_id: ParamId,
    pub view_transform: LoraAliasViewTransform,
    pub role: LoraFoldComponentRole,
    pub explicitly_untied: bool,
    pub rank: usize,
    pub alpha: f32,
    pub in_dim: usize,
    pub out_dim: usize,
    pub lora_a: Vec<f32>,
    pub lora_b: Vec<f32>,
}

/// Verifiable receipt produced by [`fold_lora_deltas_into_fp32_master_once`] (`§9.1` item 4).
#[derive(Clone, Debug, PartialEq)]
pub struct FoldOnceExportReceipt {
    pub folded_masters: BTreeMap<ParamId, Vec<f32>>,
    pub fold_count_per_canonical: BTreeMap<ParamId, usize>,
    pub deduplicated_alias_visits: usize,
    pub folded_content_sha256: String,
}

fn is_forbidden_nonlinear_fold_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "jam.",
        ".jam.",
        "router.",
        "route_policy",
        "bridge.",
        "bridge_gate",
        "gated_bridge",
        "loop_gate",
    ]
    .iter()
    .any(|pat| lower.contains(pat))
}

/// Merges `W_eff = W_0 + (alpha / r) * B * A` into full-precision FP32 canonical master tensors
/// **at most once per canonical physical `ParamId`** (`§9.1` item 4).
pub fn fold_lora_deltas_into_fp32_master_once(
    masters: &[CanonicalMasterTensor],
    deltas: &[LogicalLoraDeltaCandidate],
) -> CoreResult<FoldOnceExportReceipt> {
    if masters.is_empty() {
        return Err(CoreError::Config("empty CanonicalMasterTensor list"));
    }
    let mut master_map: BTreeMap<ParamId, &CanonicalMasterTensor> = BTreeMap::new();
    for m in masters {
        if m.master_dtype != DType::FP32 {
            return Err(CoreError::Unsupported(
                "LoRA folding requires exact full-precision FP32 master source (quantized views rejected)",
            ));
        }
        if is_forbidden_nonlinear_fold_name(&m.canonical_name) {
            return Err(CoreError::Config(
                "nonlinear JAM, router, or bridge gate tensor cannot be folded into trunk master",
            ));
        }
        if m.rows == 0
            || m.cols == 0
            || m.rows.checked_mul(m.cols) != Some(m.weights_fp32.len())
            || m.weights_fp32.iter().any(|v| !v.is_finite())
            || master_map.insert(m.canonical_id, m).is_some()
        {
            return Err(CoreError::InvalidLayout(
                "invalid, non-finite, or duplicate CanonicalMasterTensor",
            ));
        }
    }

    let mut staged_canonical_deltas: BTreeMap<ParamId, Vec<f64>> = BTreeMap::new();
    let mut deduplicated_alias_visits = 0_usize;

    for cand in deltas {
        if cand.role != LoraFoldComponentRole::TrunkLinear
            || is_forbidden_nonlinear_fold_name(&cand.logical_name)
        {
            return Err(CoreError::Config(
                "folding nonlinear JAM predictor, dynamic router, or bridge/loop gate into trunk matrices is forbidden",
            ));
        }
        let master = master_map
            .get(&cand.canonical_param_id)
            .ok_or(CoreError::InvalidLayout("unknown canonical_param_id"))?;
        if cand.rank == 0
            || !cand.alpha.is_finite()
            || cand.alpha <= 0.0
            || cand.in_dim == 0
            || cand.out_dim == 0
            || cand.rank.checked_mul(cand.in_dim) != Some(cand.lora_a.len())
            || cand.out_dim.checked_mul(cand.rank) != Some(cand.lora_b.len())
            || cand
                .lora_a
                .iter()
                .chain(&cand.lora_b)
                .any(|v| !v.is_finite())
        {
            return Err(CoreError::InvalidLayout(
                "invalid LogicalLoraDeltaCandidate",
            ));
        }
        let dims_ok = match cand.view_transform {
            LoraAliasViewTransform::Identity => {
                cand.out_dim == master.rows && cand.in_dim == master.cols
            }
            LoraAliasViewTransform::Transpose2D => {
                cand.out_dim == master.cols && cand.in_dim == master.rows
            }
        };
        if !dims_ok {
            return Err(CoreError::InvalidLayout(
                "LoRA view [out_dim, in_dim] does not match canonical master dimensions",
            ));
        }

        let scale = f64::from(cand.alpha) / (cand.rank as f64);
        let mut delta_canon = vec![0.0_f64; master.rows * master.cols];
        for o in 0..cand.out_dim {
            let b_row = &cand.lora_b[o * cand.rank..(o + 1) * cand.rank];
            for i in 0..cand.in_dim {
                let mut acc = 0.0_f64;
                for k in 0..cand.rank {
                    acc += f64::from(b_row[k]) * f64::from(cand.lora_a[k * cand.in_dim + i]);
                }
                let dst_idx = match cand.view_transform {
                    LoraAliasViewTransform::Identity => o * master.cols + i,
                    LoraAliasViewTransform::Transpose2D => i * master.cols + o,
                };
                delta_canon[dst_idx] = scale * acc;
            }
        }

        if let Some(existing) = staged_canonical_deltas.get(&cand.canonical_param_id) {
            let max_diff = existing
                .iter()
                .zip(delta_canon.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if max_diff > 1e-7 || cand.explicitly_untied {
                return Err(CoreError::ArtifactVerify(
                    "distinct LoRA deltas target a still-tied canonical ParamId without explicit untie",
                ));
            }
            deduplicated_alias_visits += 1;
        } else {
            staged_canonical_deltas.insert(cand.canonical_param_id, delta_canon);
        }
    }

    let mut folded_masters = BTreeMap::new();
    let mut fold_count_per_canonical = BTreeMap::new();
    let mut digest_buf = Vec::new();
    for (&cid, master) in &master_map {
        let (out_vec, fold_cnt) = if let Some(delta) = staged_canonical_deltas.get(&cid) {
            let mut merged = Vec::with_capacity(master.weights_fp32.len());
            for (&w0, &dw) in master.weights_fp32.iter().zip(delta.iter()) {
                let w_eff = (f64::from(w0) + dw) as f32;
                if !w_eff.is_finite() {
                    return Err(CoreError::NumericalFault("non-finite folded FP32 weight"));
                }
                merged.push(w_eff);
            }
            (merged, 1_usize)
        } else {
            (master.weights_fp32.clone(), 0_usize)
        };
        digest_buf.extend_from_slice(&cid.0.to_le_bytes());
        digest_buf.extend_from_slice(&(out_vec.len() as u64).to_le_bytes());
        for &v in &out_vec {
            digest_buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        folded_masters.insert(cid, out_vec);
        fold_count_per_canonical.insert(cid, fold_cnt);
    }

    Ok(FoldOnceExportReceipt {
        folded_masters,
        fold_count_per_canonical,
        deduplicated_alias_visits,
        folded_content_sha256: sha256_hex(&digest_buf),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_optimizer_state::ParamMomentState;

    fn sample_native_pair(
        step: u64,
        stage: TrainingStageId,
    ) -> (NativeStreamCheckpointRoot, ShardedCheckpointState) {
        let (math_d, model_d, split_d, prep_d) = (
            "1".repeat(64),
            "2".repeat(64),
            "3".repeat(64),
            "4".repeat(64),
        );
        let pids = [ParamId(10), ParamId(20), ParamId(30)];
        let master_weights: BTreeMap<ParamId, Vec<f32>> = pids
            .into_iter()
            .map(|p| {
                let v = (0..64)
                    .map(|i| (p.0 as f32) * 0.01 + (i as f32) * 0.025 + (step as f32))
                    .collect();
                (p, v)
            })
            .collect();
        let moments: BTreeMap<ParamId, ParamMomentState> = pids
            .into_iter()
            .map(|p| {
                (
                    p,
                    ParamMomentState {
                        exp_avg: vec![0.01 * (step as f32); 64],
                        exp_avg_sq: vec![0.001 * (step.max(1) as f32); 64],
                    },
                )
            })
            .collect();
        let active_steps = BTreeMap::from([
            (ParamId(10), step),
            (ParamId(20), step),
            (ParamId(30), step.saturating_sub(1)),
        ]);
        let trainable_manifest = BTreeMap::from([
            (ParamId(10), "heads.direct.c1.weight".to_string()),
            (ParamId(20), "forecast.state_proj.weight".to_string()),
            (ParamId(30), "loop.shared.wq.lora_a".to_string()),
        ]);
        let root = NativeStreamCheckpointRoot {
            schema: TV_NATIVE_STREAM_CKPT_SCHEMA_V1.to_string(),
            run_id: "tv26_d20_unit".to_string(),
            stage,
            global_step: step,
            param_version: step + 1,
            window_cursor: step * 32,
            window_complete: true,
            math_plan_digest: math_d.clone(),
            model_content_digest: model_d.clone(),
            split_lock_digest: split_d.clone(),
            per_task_denominators: BTreeMap::from([
                ("lm".to_string(), 128.0),
                ("choice".to_string(), 16.0),
            ]),
            grpo_sampling_digest: Some("6".repeat(64)),
            route_policy_version: 2,
            rng_states: [101 + step, 202 + step, 303 + step, 404 + step],
            ema_target_weights: BTreeMap::from([(ParamId(20), vec![-0.25_f32; 64])]),
            ema_decay: 0.995,
            amp_scale: 2048.0,
            cost_spec: CostNormalizationSpec::default(),
            preprocess_sha256: prep_d,
            trainable_param_manifest: trainable_manifest,
            frozen_param_digests: BTreeMap::from([(ParamId(100), "5".repeat(64))]),
            active_steps: active_steps.clone(),
            warm_start_provenance: None,
            bound_manifest_sha256: None,
        };
        let state = ShardedCheckpointState {
            global_step: step,
            graph_digest: model_d,
            plan_digest: math_d,
            dataset_digest: split_d,
            topology: CheckpointTopology {
                dp_size: 1,
                tp_size: 1,
                cp_size: 1,
                rank: 0,
            },
            master_weights,
            alias_table: pids
                .into_iter()
                .map(|p| (p, (p, "owned".to_string())))
                .collect(),
            optimizer_global_step: step,
            adamw_moments: moments,
            per_param_active_steps: active_steps,
            amp_scale: 2048.0,
            amp_consecutive_finite: step,
            amp_growth_interval: 2000,
            sampler_epoch: 0,
            sampler_cursor: (step * 32) as usize,
            sampler_permutation: vec![0, 1, 2, 3],
            router_subnet_masks: BTreeMap::new(),
            predictor_bridge_weights: BTreeMap::new(),
            rng_streams: BTreeMap::from([("sampler".to_string(), root.rng_states[0])]),
            router_hit_counts: BTreeMap::from([(0_usize, step * 4)]),
        };
        (root, state)
    }

    #[test]
    fn v10_window_boundary_fault_injection_and_durability_unconfirmed_guard() {
        let dir =
            std::env::temp_dir().join(format!("tv26_native_ckpt_v10_{}_1", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let (mut root7, state7) = sample_native_pair(7, TrainingStageId::S3);
        root7.window_complete = false;
        assert!(save_native_stream_checkpoint(&dir, &root7, &state7, 300).is_err());
        assert!(!dir.join(CURRENT_MANIFEST_POINTER_FILE).exists());

        root7.window_complete = true;
        assert!(
            save_native_stream_checkpoint(&dir, &root7, &state7, 300)
                .unwrap()
                .is_durably_committed()
        );

        let (root8, state8) = sample_native_pair(8, TrainingStageId::S3);
        for fault in [
            ShardedSaveFaultPoint::WriteShard("weights_0000.shard".to_string()),
            ShardedSaveFaultPoint::WriteGenManifest,
            ShardedSaveFaultPoint::RenameManifestPointer,
        ] {
            assert!(
                save_native_stream_checkpoint_with_fault(&dir, &root8, &state8, 300, Some(fault))
                    .is_err()
            );
            let rec = inspect_or_recover_native_checkpoint(&dir).unwrap();
            assert_eq!(rec.root.global_step, 7);
            assert_eq!(rec.state.master_weights, state7.master_weights);
            assert_eq!(rec.state.adamw_moments, state7.adamw_moments);
        }

        let out8_unconfirmed = save_native_stream_checkpoint_with_fault(
            &dir,
            &root8,
            &state8,
            300,
            Some(ShardedSaveFaultPoint::AfterCommitSyncParentDir),
        )
        .unwrap();
        assert_eq!(
            out8_unconfirmed.commit_state(),
            ShardedSaveCommitState::PointerSwitchedDurabilityUnconfirmed
        );
        assert!(read_durability_unconfirmed_marker(&dir).unwrap().is_some());

        assert!(inspect_or_recover_native_checkpoint(&dir).is_err());
        let (root9, state9) = sample_native_pair(9, TrainingStageId::S3);
        assert!(save_native_stream_checkpoint(&dir, &root9, &state9, 300).is_err());

        let reconciled = reconcile_durability_unconfirmed_explicit(&dir).unwrap();
        assert_eq!(reconciled.root.global_step, 8);
        assert_eq!(reconciled.state.master_weights, state8.master_weights);
        assert!(read_durability_unconfirmed_marker(&dir).unwrap().is_none());

        assert!(
            save_native_stream_checkpoint(&dir, &root9, &state9, 300)
                .unwrap()
                .is_durably_committed()
        );
        assert_eq!(
            inspect_or_recover_native_checkpoint(&dir)
                .unwrap()
                .root
                .global_step,
            9
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn exact_warm_start_and_reshard_migration_enforce_fail_closed_contracts() {
        let dir =
            std::env::temp_dir().join(format!("tv26_native_ckpt_modes_{}_2", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let (root_s2, state_s2) = sample_native_pair(12, TrainingStageId::S2);
        save_native_stream_checkpoint(&dir, &root_s2, &state_s2, 320).unwrap();

        let exp = NativeExactResumeExpectation {
            math_plan_digest: root_s2.math_plan_digest.clone(),
            model_content_digest: root_s2.model_content_digest.clone(),
            split_lock_digest: root_s2.split_lock_digest.clone(),
            stage: TrainingStageId::S2,
            cost_spec: root_s2.cost_spec,
            preprocess_sha256: root_s2.preprocess_sha256.clone(),
            frozen_param_digests: root_s2.frozen_param_digests.clone(),
            trainable_param_manifest: root_s2.trainable_param_manifest.clone(),
            expected_topology: state_s2.topology,
        };
        let exact_ok =
            resume_native_stream_checkpoint(&dir, &NativeResumeMode::Exact, Some(&exp), None, None)
                .unwrap();
        match exact_ok {
            NativeResumeOutcome::Exact { root, state, .. } => {
                assert_eq!(root.global_step, 12);
                assert_eq!(root.ema_target_weights, root_s2.ema_target_weights);
                assert_eq!(state.master_weights, state_s2.master_weights);
            }
            _ => panic!("expected Exact"),
        }

        let mut bad_stage = exp.clone();
        bad_stage.stage = TrainingStageId::S3;
        assert!(
            resume_native_stream_checkpoint(
                &dir,
                &NativeResumeMode::Exact,
                Some(&bad_stage),
                None,
                None
            )
            .is_err()
        );
        let mut bad_cost = exp.clone();
        bad_cost.cost_spec.lambda_action = 0.01;
        assert!(
            resume_native_stream_checkpoint(
                &dir,
                &NativeResumeMode::Exact,
                Some(&bad_cost),
                None,
                None
            )
            .is_err()
        );
        let mut bad_frozen = exp;
        bad_frozen
            .frozen_param_digests
            .insert(ParamId(100), "f".repeat(64));
        assert!(
            resume_native_stream_checkpoint(
                &dir,
                &NativeResumeMode::Exact,
                Some(&bad_frozen),
                None,
                None
            )
            .is_err()
        );

        let warm_spec = NativeWarmStartTargetSpec {
            target_stage: TrainingStageId::S3,
            target_math_plan_digest: "a".repeat(64),
            target_model_content_digest: root_s2.model_content_digest.clone(),
            target_split_lock_digest: root_s2.split_lock_digest.clone(),
            target_preprocess_sha256: root_s2.preprocess_sha256.clone(),
            target_cost_spec: root_s2.cost_spec,
            target_trainable_manifest: BTreeMap::from([
                (ParamId(10), "heads.direct.c1.weight".to_string()),
                (ParamId(20), "forecast.state_proj.weight".to_string()),
                (ParamId(40), "trunk.loop.wo.lora_b".to_string()),
            ]),
            target_init_weights: BTreeMap::from([
                (ParamId(10), vec![99.0_f32; 64]),
                (ParamId(20), vec![99.0_f32; 64]),
                (ParamId(40), vec![0.0_f32; 32]),
            ]),
            target_frozen_digests: root_s2.frozen_param_digests.clone(),
        };
        let warm_out = resume_native_stream_checkpoint(
            &dir,
            &NativeResumeMode::WarmStart {
                allowed_params: BTreeSet::from([ParamId(10), ParamId(20)]),
            },
            None,
            Some(&warm_spec),
            None,
        )
        .unwrap();
        match warm_out {
            NativeResumeOutcome::WarmStart {
                root,
                state,
                provenance,
            } => {
                assert_eq!(provenance.init_from_stage, TrainingStageId::S2);
                assert_eq!(provenance.target_stage, TrainingStageId::S3);
                assert_eq!(provenance.reset_newly_opened_param_ids, vec![40]);
                assert_eq!(
                    state.master_weights[&ParamId(10)],
                    state_s2.master_weights[&ParamId(10)]
                );
                assert_eq!(state.master_weights[&ParamId(40)], vec![0.0_f32; 32]);
                assert!(!state.master_weights.contains_key(&ParamId(30)));
                assert!(state.adamw_moments.is_empty());
                assert_eq!(root.active_steps[&ParamId(40)], 0);
            }
            _ => panic!("expected WarmStart"),
        }

        let dst_1 = dir.join("resharded_to_1");
        let reshard_out = resume_native_stream_checkpoint(
            &dir,
            &NativeResumeMode::Reshard { new_shard_count: 1 },
            None,
            None,
            Some(&dst_1),
        )
        .unwrap();
        match reshard_out {
            NativeResumeOutcome::Reshard { state, receipt, .. } => {
                assert_eq!(receipt.new_weight_shard_count, 1);
                assert!(receipt.old_weight_shard_count >= 2);
                assert_eq!(state.master_weights, state_s2.master_weights);
                assert_eq!(state.adamw_moments, state_s2.adamw_moments);
                assert_eq!(
                    state.per_param_active_steps,
                    state_s2.per_param_active_steps
                );
            }
            _ => panic!("expected Reshard"),
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tied_param_fold_once_merges_shared_loop_and_tied_head_once_and_rejects_conflicts() {
        let masters = vec![
            CanonicalMasterTensor {
                canonical_id: ParamId(1),
                canonical_name: "backbone.embed_tokens.weight".to_string(),
                rows: 4,
                cols: 3,
                master_dtype: DType::FP32,
                weights_fp32: vec![1.0_f32; 12],
            },
            CanonicalMasterTensor {
                canonical_id: ParamId(2),
                canonical_name: "backbone.loop_core.wq.weight".to_string(),
                rows: 3,
                cols: 3,
                master_dtype: DType::FP32,
                weights_fp32: vec![2.0_f32; 9],
            },
        ];
        let wq_a = vec![0.5_f32, 0.5, 0.5, 0.0, 0.0, 0.0];
        let wq_b = vec![1.0_f32, 0.0, 1.0, 0.0, 1.0, 0.0];
        let mk_wq = |lid: u32, pass: usize| LogicalLoraDeltaCandidate {
            logical_param_id: ParamId(lid),
            logical_name: format!("backbone.loop_pass{pass}.wq.lora"),
            canonical_param_id: ParamId(2),
            view_transform: LoraAliasViewTransform::Identity,
            role: LoraFoldComponentRole::TrunkLinear,
            explicitly_untied: false,
            rank: 2,
            alpha: 4.0,
            in_dim: 3,
            out_dim: 3,
            lora_a: wq_a.clone(),
            lora_b: wq_b.clone(),
        };
        let deltas = vec![
            LogicalLoraDeltaCandidate {
                logical_param_id: ParamId(101),
                logical_name: "backbone.embed_tokens.lora".to_string(),
                canonical_param_id: ParamId(1),
                view_transform: LoraAliasViewTransform::Identity,
                role: LoraFoldComponentRole::TrunkLinear,
                explicitly_untied: false,
                rank: 1,
                alpha: 1.0,
                in_dim: 3,
                out_dim: 4,
                lora_a: vec![0.5; 3],
                lora_b: vec![0.5; 4],
            },
            LogicalLoraDeltaCandidate {
                logical_param_id: ParamId(102),
                logical_name: "backbone.lm_head.lora".to_string(),
                canonical_param_id: ParamId(1),
                view_transform: LoraAliasViewTransform::Transpose2D,
                role: LoraFoldComponentRole::TrunkLinear,
                explicitly_untied: false,
                rank: 1,
                alpha: 1.0,
                in_dim: 4,
                out_dim: 3,
                lora_a: vec![0.5; 4],
                lora_b: vec![0.5; 3],
            },
            mk_wq(201, 1),
            mk_wq(202, 2),
            mk_wq(203, 3),
        ];

        let receipt = fold_lora_deltas_into_fp32_master_once(&masters, &deltas).unwrap();
        assert_eq!(receipt.fold_count_per_canonical[&ParamId(1)], 1);
        assert_eq!(receipt.fold_count_per_canonical[&ParamId(2)], 1);
        assert_eq!(receipt.deduplicated_alias_visits, 3);
        assert_eq!(receipt.folded_masters[&ParamId(1)], vec![1.25_f32; 12]);
        assert_eq!(receipt.folded_masters[&ParamId(2)], vec![3.0_f32; 9]);

        let mut conflicting = deltas.clone();
        conflicting[1].lora_b = vec![0.9_f32; 3];
        assert!(fold_lora_deltas_into_fp32_master_once(&masters, &conflicting).is_err());

        for bad_role in [
            LoraFoldComponentRole::NonlinearJamPredictor,
            LoraFoldComponentRole::DynamicRoutePolicy,
            LoraFoldComponentRole::GatedBridgeOrGate,
        ] {
            let mut bad = vec![deltas[0].clone()];
            bad[0].role = bad_role;
            assert!(fold_lora_deltas_into_fp32_master_once(&masters, &bad).is_err());
        }

        let mut quant_masters = masters;
        quant_masters[0].master_dtype = DType::INT8;
        assert!(fold_lora_deltas_into_fp32_master_once(&quant_masters, &deltas[..1]).is_err());
    }
}

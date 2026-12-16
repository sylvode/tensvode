//! Sharded checkpoint state schemas, validation, shard partitioning, binary codecs
//! (weights, AdamW moments, v2/v3 metadata, and manifest), and FIPS 180-4 SHA-256 helpers.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write as _;
use std::path::{Component, Path};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{
    ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult, QuantErrorCode,
};
use tensvode_core_types::ParamId;
use tensvode_optimizer_state::ParamMomentState;

use super::tvckpt17_codec::{
    decode_tvq17_moments_shard, decode_tvq17_scales_shard, decode_tvq17_weights_meta_shard,
    encode_tvq17_moments_shard, encode_tvq17_scales_shard, encode_tvq17_weights_meta_shard,
    validate_f16_scale_bits,
};

use super::{
    SHARD_META_MAGIC, SHARD_META_MAGIC_V3, SHARD_MOMENTS_MAGIC, SHARD_WEIGHTS_MAGIC,
    SHARDED_MANIFEST_MAGIC, ShardedCheckpointManifest,
};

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

pub(super) struct MetaDecoded {
    pub(super) alias_table: BTreeMap<ParamId, (ParamId, String)>,
    pub(super) optimizer_global_step: u64,
    pub(super) per_param_active_steps: BTreeMap<ParamId, u64>,
    pub(super) amp_scale: f64,
    pub(super) amp_consecutive_finite: u64,
    pub(super) amp_growth_interval: u64,
    pub(super) sampler_epoch: u64,
    pub(super) sampler_cursor: usize,
    pub(super) sampler_permutation: Vec<usize>,
    pub(super) router_subnet_masks: BTreeMap<String, Vec<bool>>,
    pub(super) predictor_bridge_weights: BTreeMap<String, Vec<f32>>,
    pub(super) rng_streams: BTreeMap<String, u64>,
    pub(super) router_hit_counts: BTreeMap<usize, u64>,
    pub(super) has_u64_router_hit_counts: bool,
}

pub(super) fn validate_state_for_save(state: &ShardedCheckpointState) -> CoreResult<()> {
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

pub(super) fn partition_weights(
    weights: &BTreeMap<ParamId, Vec<f32>>,
    max_bytes: usize,
) -> Vec<Vec<(ParamId, Vec<f32>)>> {
    partition_param_map(weights, max_bytes, |v| 8 + v.len() * 4)
}

pub(super) fn partition_moments(
    moments: &BTreeMap<ParamId, ParamMomentState>,
    max_bytes: usize,
) -> Vec<Vec<(ParamId, ParamMomentState)>> {
    partition_param_map(moments, max_bytes, |m| 8 + m.exp_avg.len() * 8)
}

pub(super) fn encode_weights_shard(items: &[(ParamId, Vec<f32>)]) -> Vec<u8> {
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

pub(super) fn decode_weights_shard(
    raw: &[u8],
    out: &mut BTreeMap<ParamId, Vec<f32>>,
) -> CoreResult<()> {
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

pub(super) fn encode_moments_shard(items: &[(ParamId, ParamMomentState)]) -> Vec<u8> {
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

pub(super) fn decode_moments_shard(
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

pub(super) fn encode_meta_shard(state: &ShardedCheckpointState) -> CoreResult<Vec<u8>> {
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

pub(super) fn decode_meta_shard(raw: &[u8]) -> CoreResult<MetaDecoded> {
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

pub(super) fn encode_manifest(
    manifest: &ShardedCheckpointManifest,
) -> CoreResult<(Vec<u8>, String)> {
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

pub(super) fn decode_manifest(raw: &[u8]) -> CoreResult<ShardedCheckpointManifest> {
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

pub(super) fn digest_mismatch_err(field: &str, expected: &str, actual: &str) -> CoreError {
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

pub(crate) fn write_str(buf: &mut Vec<u8>, s: &str) -> CoreResult<()> {
    let len = u32::try_from(s.len())
        .map_err(|_| CoreError::InvalidLayout("checkpoint string too long"))?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

pub(crate) fn read_u8(raw: &[u8], off: &mut usize) -> CoreResult<u8> {
    let b = *raw.get(*off).ok_or(CoreError::ArtifactCorrupted(
        "truncated u8 in sharded checkpoint",
    ))?;
    *off += 1;
    Ok(b)
}

pub(crate) fn read_u32(raw: &[u8], off: &mut usize) -> CoreResult<u32> {
    let bytes: [u8; 4] = raw
        .get(*off..*off + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or(CoreError::ArtifactCorrupted(
            "truncated u32 in sharded checkpoint",
        ))?;
    *off += 4;
    Ok(u32::from_le_bytes(bytes))
}

pub(crate) fn read_u64(raw: &[u8], off: &mut usize) -> CoreResult<u64> {
    let bytes: [u8; 8] = raw
        .get(*off..*off + 8)
        .and_then(|s| s.try_into().ok())
        .ok_or(CoreError::ArtifactCorrupted(
            "truncated u64 in sharded checkpoint",
        ))?;
    *off += 8;
    Ok(u64::from_le_bytes(bytes))
}

pub(crate) fn read_str(raw: &[u8], off: &mut usize) -> CoreResult<String> {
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
    for block in padded.as_chunks::<64>().0 {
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

// =============================================================================
// Q38: TVCKPT17 Atomic Sharded Quantization Checkpoint State
// =============================================================================

/// Magic identifier for atomic sharded quantization checkpoints (`Q38`).
pub const TVCKPT17_MAGIC: &str = "TVCKPT17";
/// Atomic manifest filename published LAST after all shards are fsynced and SHA-256 verified.
pub const TVCKPT17_MANIFEST_FILE: &str = "tvckpt17_manifest.json";
/// Current schema version for `TVCKPT17` quantization checkpoint manifests.
const TVCKPT17_SCHEMA_VERSION: u32 = 1;

static TVCKPT17_GEN_SEQ: AtomicU64 = AtomicU64::new(1);

/// 8-bit quantized first (`m`) and second (`v`) optimizer moment state for one parameter (`Q38`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantOptimizer8BitMoments {
    pub m_q8: Vec<i8>,
    pub m_scale: f32,
    pub v_q8: Vec<i8>,
    pub v_scale: f32,
}

impl QuantOptimizer8BitMoments {
    /// Quantizes FP32 `(m, v)` moment vectors to 8-bit storage, strictly enforcing
    /// `m.len() == v.len()` (`BlockGeometry` 52) and `v >= 0.0` + finite values (`ScaleUnderflowOrNan` 53).
    pub fn from_f32_moments(m: &[f32], v: &[f32]) -> CoreResult<Self> {
        if m.len() != v.len() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantOptimizer8BitMoments::from_f32_moments",
                format!(
                    "optimizer moment length mismatch: m={} != v={}",
                    m.len(),
                    v.len()
                ),
            ));
        }
        let mut max_m = 0.0_f32;
        let mut max_v = 0.0_f32;
        for (idx, (&mv, &vv)) in m.iter().zip(v.iter()).enumerate() {
            if !mv.is_finite() || !vv.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "QuantOptimizer8BitMoments::from_f32_moments",
                    format!("non-finite optimizer moment at index {idx}"),
                ));
            }
            if vv < 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "QuantOptimizer8BitMoments::from_f32_moments",
                    format!("negative second moment v[{idx}]={vv:e} rejected"),
                ));
            }
            max_m = max_m.max(mv.abs());
            max_v = max_v.max(vv);
        }
        let m_scale = if max_m > 0.0 { max_m / 127.0 } else { 0.0 };
        let v_scale = if max_v > 0.0 { max_v / 127.0 } else { 0.0 };
        let m_q8: Vec<i8> = if m_scale > 0.0 {
            m.iter()
                .map(|&mv| (mv / m_scale).round_ties_even().clamp(-127.0, 127.0) as i8)
                .collect()
        } else {
            vec![0_i8; m.len()]
        };
        let v_q8: Vec<i8> = if v_scale > 0.0 {
            v.iter()
                .map(|&vv| (vv / v_scale).round_ties_even().clamp(0.0, 127.0) as i8)
                .collect()
        } else {
            vec![0_i8; v.len()]
        };
        let out = Self {
            m_q8,
            m_scale,
            v_q8,
            v_scale,
        };
        out.validate("from_f32_moments")?;
        Ok(out)
    }

    /// Validates `m.len() == v.len()` (`BlockGeometry` 52), `v >= 0`, and finite non-negative scales
    /// (`ScaleUnderflowOrNan` 53).
    pub fn validate(&self, param_name: &str) -> CoreResult<()> {
        if param_name.trim().is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantOptimizer8BitMoments::validate",
                "parameter name must be non-empty",
            ));
        }
        if self.m_q8.len() != self.v_q8.len() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantOptimizer8BitMoments::validate",
                format!(
                    "param `{param_name}` moment length mismatch: m={} != v={}",
                    self.m_q8.len(),
                    self.v_q8.len()
                ),
            ));
        }
        for (label, s) in [("m_scale", self.m_scale), ("v_scale", self.v_scale)] {
            if !s.is_finite() || s < 0.0 || s.to_bits() == 0x8000_0000 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "QuantOptimizer8BitMoments::validate",
                    format!("param `{param_name}` invalid {label}={s:e}"),
                ));
            }
        }
        if self.m_q8.contains(&i8::MIN) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantOptimizer8BitMoments::validate",
                format!("param `{param_name}` contains reserved symmetric min code -128 in m_q8"),
            ));
        }
        if let Some((idx, &vq)) = self.v_q8.iter().enumerate().find(|&(_, &q)| q < 0) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "QuantOptimizer8BitMoments::validate",
                format!("param `{param_name}` has negative 8-bit second moment v_q8[{idx}]={vq}"),
            ));
        }
        if self.m_scale == 0.0 && self.m_q8.iter().any(|&q| q != 0) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "QuantOptimizer8BitMoments::validate",
                format!("param `{param_name}` has zero m_scale with non-zero m_q8"),
            ));
        }
        if self.v_scale == 0.0 && self.v_q8.iter().any(|&q| q != 0) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "QuantOptimizer8BitMoments::validate",
                format!("param `{param_name}` has zero v_scale with non-zero v_q8"),
            ));
        }
        Ok(())
    }

    /// Reconstructs dequantized `(m, v)` FP32 moment vectors after validating invariants.
    pub fn dequantize_moments(&self) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        self.validate("dequantize_moments")?;
        let m: Vec<f32> = self
            .m_q8
            .iter()
            .map(|&q| f32::from(q) * self.m_scale)
            .collect();
        let v: Vec<f32> = self
            .v_q8
            .iter()
            .map(|&q| f32::from(q) * self.v_scale)
            .collect();
        Ok((m, v))
    }
}

/// Complete sharded quantization checkpoint state persisted atomically under `TVCKPT17` (`Q38`).
#[derive(Clone, Debug, PartialEq)]
pub struct QuantCheckpointState {
    pub global_step: u64,
    pub global_data_cursor: u64,
    pub rng_state: u64,
    /// Per-parameter IEEE-754 binary16 group scales stored as raw `u16` bits.
    pub fp16_group_scales: BTreeMap<String, Vec<u16>>,
    /// Immutable frozen base weight segment SHA-256 hex digests.
    pub frozen_base_sha256: BTreeMap<String, String>,
    /// 8-bit quantized AdamW `(m, v)` moment vectors + scales.
    pub optimizer_8bit_moments: BTreeMap<String, QuantOptimizer8BitMoments>,
    /// Trainable FP32 master/adapter weights paired with quantized recovery training.
    pub trainable_weights: BTreeMap<String, Vec<f32>>,
}

impl QuantCheckpointState {
    /// Strictly validates FP16 group scales, frozen base SHA-256 hex map, 8-bit optimizer moments,
    /// and trainable FP32 weights prior to save or after load.
    pub fn validate(&self) -> CoreResult<()> {
        for (name, scales) in &self.fp16_group_scales {
            if name.trim().is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QuantCheckpointState::validate",
                    "fp16_group_scales key must be non-empty",
                ));
            }
            for (g, &bits) in scales.iter().enumerate() {
                validate_f16_scale_bits(bits, name, g)?;
            }
        }
        for (seg, hex) in &self.frozen_base_sha256 {
            if seg.trim().is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "QuantCheckpointState::validate",
                    "frozen_base_sha256 segment name must be non-empty",
                ));
            }
            if hex.len() != 64
                || !hex.bytes().all(|b| b.is_ascii_hexdigit())
                || hex.bytes().all(|b| b == b'0')
            {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "QuantCheckpointState::validate",
                    format!("frozen base segment `{seg}` has invalid SHA-256 hex"),
                ));
            }
        }
        for (name, mom) in &self.optimizer_8bit_moments {
            mom.validate(name)?;
        }
        for (name, w) in &self.trainable_weights {
            if name.trim().is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QuantCheckpointState::validate",
                    "trainable_weights key must be non-empty",
                ));
            }
            if w.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "QuantCheckpointState::validate",
                    format!("trainable_weights `{name}` contains non-finite value"),
                ));
            }
        }
        Ok(())
    }
}

/// One SHA-256 verified shard referenced by `tvckpt17_manifest.json` (`Q38`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tvckpt17ShardEntry {
    pub file_name: String,
    pub kind: String,
    pub byte_len: u64,
    pub sha256_hex: String,
}

/// Atomic manifest published LAST in `tvckpt17_manifest.json` (`Q38`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tvckpt17Manifest {
    pub magic: String,
    pub schema_version: u32,
    pub generation: u64,
    pub global_step: u64,
    pub global_data_cursor: u64,
    pub rng_state: u64,
    pub frozen_base_sha256: BTreeMap<String, String>,
    pub shards: Vec<Tvckpt17ShardEntry>,
    pub manifest_sha256_hex: String,
}

impl Tvckpt17Manifest {
    fn compute_digest_hex(&self) -> CoreResult<String> {
        let mut copy = self.clone();
        copy.manifest_sha256_hex.clear();
        let bytes = serde_json::to_vec(&copy).map_err(|e| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Tvckpt17Manifest::compute_digest_hex",
                format!("manifest canonical JSON encode failed: {e}"),
            )
        })?;
        Ok(hex_lower(&sha256_bytes(&bytes)))
    }
}

fn validate_tvckpt17_rel_path(rel: &str) -> CoreResult<()> {
    if rel.is_empty() || rel.contains('\\') || rel.starts_with('/') {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "validate_tvckpt17_rel_path",
            format!("unsafe shard relative path `{rel}`"),
        ));
    }
    for comp in Path::new(rel).components() {
        if !matches!(comp, Component::Normal(_)) {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "validate_tvckpt17_rel_path",
                format!("non-normal component in shard path `{rel}`"),
            ));
        }
    }
    Ok(())
}

#[cfg(unix)]
fn sync_tvckpt17_dir(dir: &Path) -> CoreResult<()> {
    let f = fs::File::open(dir)
        .map_err(|e| CoreError::IoError(format!("open TVCKPT17 dir {}: {e}", dir.display())))?;
    f.sync_all()
        .map_err(|e| CoreError::IoError(format!("fsync TVCKPT17 dir {}: {e}", dir.display())))?;
    Ok(())
}

#[cfg(not(unix))]
fn sync_tvckpt17_dir(_dir: &Path) -> CoreResult<()> {
    Ok(())
}

fn write_fsync_rename(tmp_path: &Path, dst_path: &Path, bytes: &[u8]) -> CoreResult<()> {
    {
        let mut file = fs::File::create(tmp_path)
            .map_err(|e| CoreError::IoError(format!("create {}: {e}", tmp_path.display())))?;
        file.write_all(bytes)
            .map_err(|e| CoreError::IoError(format!("write {}: {e}", tmp_path.display())))?;
        file.sync_all()
            .map_err(|e| CoreError::IoError(format!("fsync {}: {e}", tmp_path.display())))?;
    }
    fs::rename(tmp_path, dst_path)
        .map_err(|e| CoreError::IoError(format!("rename {}: {e}", dst_path.display())))?;
    Ok(())
}

/// Atomically writes all `TVCKPT17` shards inside a brand-new immutable generation directory,
/// calls `fsync`, re-verifies every shard's byte length and SHA-256 on disk, and ONLY THEN
/// atomically publishes `tvckpt17_manifest.json` advancing `global_data_cursor` (`Q38`).
///
/// If `inject_shard_fail_idx` triggers on any shard, no manifest update occurs and any prior
/// committed `tvckpt17_manifest.json` and its `global_data_cursor` remain 100% intact.
pub fn save_tvckpt17_atomic(
    dir: &Path,
    state: &QuantCheckpointState,
    inject_shard_fail_idx: Option<usize>,
) -> CoreResult<Tvckpt17Manifest> {
    state.validate()?;
    fs::create_dir_all(dir)
        .map_err(|e| CoreError::IoError(format!("mkdir TVCKPT17 dir {}: {e}", dir.display())))?;

    let prev_gen = match fs::read(dir.join(TVCKPT17_MANIFEST_FILE)) {
        Ok(raw) => serde_json::from_slice::<Tvckpt17Manifest>(&raw)
            .map(|m| m.generation)
            .unwrap_or(0),
        Err(_) => 0,
    };
    let next_gen = prev_gen.saturating_add(1);
    let seq = TVCKPT17_GEN_SEQ.fetch_add(1, Ordering::Relaxed);
    let gen_name = format!(
        "tvckpt17_gen_{next_gen:08}_{:08x}_{seq:08x}",
        std::process::id()
    );
    let gen_dir = dir.join(&gen_name);
    fs::create_dir(&gen_dir)
        .map_err(|e| CoreError::IoError(format!("create {}: {e}", gen_dir.display())))?;

    let shard_payloads = [
        (
            "fp16_scales.tvq17",
            "fp16_group_scales",
            encode_tvq17_scales_shard(&state.fp16_group_scales)?,
        ),
        (
            "moments_8bit.tvq17",
            "optimizer_8bit_moments",
            encode_tvq17_moments_shard(&state.optimizer_8bit_moments)?,
        ),
        (
            "weights_meta.tvq17",
            "weights_meta",
            encode_tvq17_weights_meta_shard(state)?,
        ),
    ];

    let mut shard_entries = Vec::with_capacity(shard_payloads.len());
    for (idx, (base_name, kind, bytes)) in shard_payloads.iter().enumerate() {
        let dst = gen_dir.join(base_name);
        let tmp = gen_dir.join(format!(".{base_name}.{seq}.tmp"));
        if inject_shard_fail_idx == Some(idx) {
            if let Ok(mut partial) = fs::File::create(&tmp) {
                let _ = partial.write_all(&bytes[..bytes.len() / 2]);
            }
            let _ = fs::remove_dir_all(&gen_dir);
            return Err(CoreError::IoError(format!(
                "injected TVCKPT17 shard write failure at shard {idx} ({base_name}); global_data_cursor not advanced"
            )));
        }
        write_fsync_rename(&tmp, &dst, bytes)?;
        let expected_sha = hex_lower(&sha256_bytes(bytes));
        shard_entries.push(Tvckpt17ShardEntry {
            file_name: format!("{gen_name}/{base_name}"),
            kind: (*kind).to_owned(),
            byte_len: bytes.len() as u64,
            sha256_hex: expected_sha,
        });
    }

    // Re-verify EVERY shard on disk (exact length + SHA-256) BEFORE publishing tvckpt17_manifest.json!
    for entry in &shard_entries {
        let on_disk = fs::read(dir.join(&entry.file_name)).map_err(|e| {
            CoreError::IoError(format!("re-read TVCKPT17 shard {}: {e}", entry.file_name))
        })?;
        if on_disk.len() as u64 != entry.byte_len
            || hex_lower(&sha256_bytes(&on_disk)) != entry.sha256_hex
        {
            let _ = fs::remove_dir_all(&gen_dir);
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "save_tvckpt17_atomic",
                format!(
                    "shard `{}` failed SHA-256 readback prior to manifest publish",
                    entry.file_name
                ),
            ));
        }
    }
    sync_tvckpt17_dir(&gen_dir)?;

    let mut manifest = Tvckpt17Manifest {
        magic: TVCKPT17_MAGIC.to_owned(),
        schema_version: TVCKPT17_SCHEMA_VERSION,
        generation: next_gen,
        global_step: state.global_step,
        global_data_cursor: state.global_data_cursor,
        rng_state: state.rng_state,
        frozen_base_sha256: state.frozen_base_sha256.clone(),
        shards: shard_entries,
        manifest_sha256_hex: String::new(),
    };
    manifest.manifest_sha256_hex = manifest.compute_digest_hex()?;
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "save_tvckpt17_atomic",
            format!("serialize tvckpt17_manifest.json failed: {e}"),
        )
    })?;

    let manifest_dst = dir.join(TVCKPT17_MANIFEST_FILE);
    let manifest_tmp = dir.join(format!(".{TVCKPT17_MANIFEST_FILE}.{seq}.tmp"));
    write_fsync_rename(&manifest_tmp, &manifest_dst, &manifest_bytes)?;
    sync_tvckpt17_dir(dir)?;
    Ok(manifest)
}

/// Loads and cryptographically verifies a `TVCKPT17` checkpoint from `dir` (`Q38`).
pub fn load_tvckpt17_verified(dir: &Path) -> CoreResult<(Tvckpt17Manifest, QuantCheckpointState)> {
    let manifest_path = dir.join(TVCKPT17_MANIFEST_FILE);
    let raw_manifest = fs::read(&manifest_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", manifest_path.display())))?;
    let manifest: Tvckpt17Manifest = serde_json::from_slice(&raw_manifest).map_err(|e| {
        CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "load_tvckpt17_verified",
            format!("malformed tvckpt17_manifest.json: {e}"),
        )
    })?;
    if manifest.magic != TVCKPT17_MAGIC || manifest.schema_version != TVCKPT17_SCHEMA_VERSION {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "load_tvckpt17_verified",
            format!(
                "unsupported TVCKPT17 magic/schema ({}, v{})",
                manifest.magic, manifest.schema_version
            ),
        ));
    }
    if manifest.compute_digest_hex()? != manifest.manifest_sha256_hex {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "load_tvckpt17_verified",
            "tvckpt17_manifest.json SHA-256 verification failed",
        ));
    }

    let mut fp16_group_scales = None;
    let mut optimizer_8bit_moments = None;
    let mut weights_meta = None;
    for entry in &manifest.shards {
        validate_tvckpt17_rel_path(&entry.file_name)?;
        let shard_path = dir.join(&entry.file_name);
        let raw = fs::read(&shard_path).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "load_tvckpt17_verified",
                format!("missing TVCKPT17 shard `{}`", entry.file_name),
            )
        })?;
        if raw.len() as u64 != entry.byte_len {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "load_tvckpt17_verified",
                format!("TVCKPT17 shard `{}` byte length mismatch", entry.file_name),
            ));
        }
        if hex_lower(&sha256_bytes(&raw)) != entry.sha256_hex {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "load_tvckpt17_verified",
                format!(
                    "TVCKPT17 shard `{}` SHA-256 verification failed",
                    entry.file_name
                ),
            ));
        }
        match entry.kind.as_str() {
            "fp16_group_scales" => fp16_group_scales = Some(decode_tvq17_scales_shard(&raw)?),
            "optimizer_8bit_moments" => {
                optimizer_8bit_moments = Some(decode_tvq17_moments_shard(&raw)?)
            }
            "weights_meta" => weights_meta = Some(decode_tvq17_weights_meta_shard(&raw)?),
            other => {
                return Err(CoreError::quant(
                    QuantErrorCode::UnknownFormat,
                    "load_tvckpt17_verified",
                    format!("unknown TVCKPT17 shard kind `{other}`"),
                ));
            }
        }
    }

    let (step, cursor, rng_state, frozen_base_sha256, trainable_weights) = weights_meta
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "load_tvckpt17_verified",
                "TVCKPT17 missing weights_meta shard",
            )
        })?;
    if step != manifest.global_step
        || cursor != manifest.global_data_cursor
        || rng_state != manifest.rng_state
        || frozen_base_sha256 != manifest.frozen_base_sha256
    {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "load_tvckpt17_verified",
            "TVCKPT17 shard metadata disagrees with manifest",
        ));
    }
    let state = QuantCheckpointState {
        global_step: step,
        global_data_cursor: cursor,
        rng_state,
        fp16_group_scales: fp16_group_scales.ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "load_tvckpt17_verified",
                "TVCKPT17 missing fp16_group_scales shard",
            )
        })?,
        frozen_base_sha256,
        optimizer_8bit_moments: optimizer_8bit_moments.ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "load_tvckpt17_verified",
                "TVCKPT17 missing optimizer_8bit_moments shard",
            )
        })?,
        trainable_weights,
    };
    state.validate()?;
    Ok((manifest, state))
}

//! Post-training independent subnet extraction (`B1.08`):
//! extracts domain-specific and heldout unseen legal subnet combinations from a
//! trained MoE supernet pool into standalone GGUF v3 bundles with fresh layout,
//! composed original-ID inverse maps, and SHA-256 content digests; verifies
//! parent-dropped isolated reload and cross-combination re-insertion while
//! rejecting implicit supernet references, missing unseen coverage, or hidden
//! teacher access.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{
    GGML_TYPE_F32, GgufV3Writer, GgufValue, ShardedGgufReader, sha256_file_hex, sha256_hex,
};

/// Token forward output `(hidden_vector, selected_(source_id, weight)_pairs)`.
pub type SubnetForwardPair = (Vec<f32>, Vec<(usize, f32)>);

/// One trained expert entry inside a supernet parameter pool.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainedSupernetExpert {
    /// Stable original parent expert ID (e.g., `0, 2, 4, 7`).
    pub source_id: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    /// `[intermediate_dim, hidden_dim]` row-major.
    pub gate_proj: Vec<f32>,
    /// `[intermediate_dim, hidden_dim]` row-major.
    pub up_proj: Vec<f32>,
    /// `[hidden_dim, intermediate_dim]` row-major.
    pub down_proj: Vec<f32>,
    /// `[hidden_dim]` router gate row for this expert.
    pub router_row: Vec<f32>,
}

/// Independent gated shared expert belonging to the supernet layer.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainedSharedExpert {
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
    pub shared_expert_gate: Vec<f32>,
}

/// Trained supernet MoE pool submitted for post-training standalone subnet extraction.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainedSupernetPool {
    pub supernet_id: String,
    pub snapshot_digest: String,
    pub layer_index: usize,
    /// Original parent expert count (e.g., `8` for a pool `[0, 2, 4, 7]`).
    pub e_original_parent: usize,
    pub top_k: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub experts: Vec<TrainedSupernetExpert>,
    pub shared_expert: Option<TrainedSharedExpert>,
    /// Combinations observed during supernet training (e.g., `[0,2,4,7]`, `[0,2]`, `[2,4,7]`).
    pub trained_subnets: Vec<Vec<usize>>,
    /// Heldout legal combinations excluded from training (e.g., `[2,7]`).
    pub heldout_unseen_subnets: Vec<Vec<usize>>,
    /// Guard flag: must be `false`; `true` (implicit supernet reference) is rejected.
    pub allow_implicit_supernet_ref: bool,
    /// Guard flag: must be `false` during extraction/eval; hidden teacher access is rejected.
    pub teacher_access_attached: bool,
}

impl TrainedSupernetPool {
    pub fn validate(&self) -> CoreResult<()> {
        if self.allow_implicit_supernet_ref {
            return Err(CoreError::Config(
                "implicit supernet reference forbidden during standalone subnet extraction",
            ));
        }
        if self.teacher_access_attached {
            return Err(CoreError::Config(
                "hidden teacher access forbidden during post-training subnet extraction/eval",
            ));
        }
        if self.supernet_id.trim().is_empty()
            || self.snapshot_digest.trim().is_empty()
            || self.hidden_dim == 0
            || self.intermediate_dim == 0
            || self.top_k == 0
            || self.experts.len() < self.top_k
            || self.e_original_parent < self.experts.len()
        {
            return Err(CoreError::Config(
                "invalid TrainedSupernetPool configuration",
            ));
        }
        let hf =
            self.hidden_dim
                .checked_mul(self.intermediate_dim)
                .ok_or(CoreError::InvalidLayout(
                    "TrainedSupernetPool shape overflow",
                ))?;
        let mut seen = BTreeSet::new();
        for exp in &self.experts {
            if exp.source_id >= self.e_original_parent || !seen.insert(exp.source_id) {
                return Err(CoreError::Config(
                    "TrainedSupernetPool invalid or duplicate expert source_id",
                ));
            }
            if exp.hidden_dim != self.hidden_dim
                || exp.intermediate_dim != self.intermediate_dim
                || exp.gate_proj.len() != hf
                || exp.up_proj.len() != hf
                || exp.down_proj.len() != hf
                || exp.router_row.len() != self.hidden_dim
            {
                return Err(CoreError::InvalidLayout(
                    "TrainedSupernetPool expert weight shape mismatch",
                ));
            }
            if exp.gate_proj.iter().any(|v| !v.is_finite())
                || exp.up_proj.iter().any(|v| !v.is_finite())
                || exp.down_proj.iter().any(|v| !v.is_finite())
                || exp.router_row.iter().any(|v| !v.is_finite())
            {
                return Err(CoreError::NumericalFault(
                    "TrainedSupernetPool contains non-finite expert weights",
                ));
            }
        }
        if let Some(sh) = &self.shared_expert {
            let sh_hf = sh
                .hidden_dim
                .checked_mul(sh.intermediate_dim)
                .ok_or(CoreError::InvalidLayout("shared expert shape overflow"))?;
            if sh.hidden_dim != self.hidden_dim
                || sh.gate_proj.len() != sh_hf
                || sh.up_proj.len() != sh_hf
                || sh.down_proj.len() != sh_hf
                || sh.shared_expert_gate.len() != self.hidden_dim
            {
                return Err(CoreError::InvalidLayout(
                    "TrainedSupernetPool shared expert shape mismatch",
                ));
            }
        }
        Ok(())
    }

    /// Evaluates one token `x` over the active subnet `active_source_ids` using pre-selection
    /// masked softmax-first routing with ascending original source-ID tie-breaking.
    pub fn forward_token_subnet(
        &self,
        x: &[f32],
        active_source_ids: &[usize],
    ) -> CoreResult<SubnetForwardPair> {
        self.validate()?;
        if x.len() != self.hidden_dim || x.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidLayout("invalid token input vector"));
        }
        if active_source_ids.len() < self.top_k {
            return Err(CoreError::Config("active_source_ids length < top_k"));
        }
        let mut active_exps: Vec<&TrainedSupernetExpert> =
            Vec::with_capacity(active_source_ids.len());
        let mut seen = BTreeSet::new();
        for &sid in active_source_ids {
            if !seen.insert(sid) {
                return Err(CoreError::Config("duplicate active source_id"));
            }
            let exp = self
                .experts
                .iter()
                .find(|e| e.source_id == sid)
                .ok_or(CoreError::Config("active source_id not in supernet pool"))?;
            active_exps.push(exp);
        }
        active_exps.sort_unstable_by_key(|e| e.source_id);
        eval_experts_token(
            &active_exps,
            self.shared_expert.as_ref(),
            self.top_k,
            self.hidden_dim,
            x,
        )
    }
}

/// Standalone extracted subnet bundle metadata & digests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedSubnetBundle {
    pub subnet_id: String,
    pub is_unseen_combination: bool,
    pub bundle_dir: PathBuf,
    pub gguf_filename: String,
    pub source_ids: Vec<usize>,
    pub old_to_new: Vec<Option<usize>>,
    pub layout_tag: String,
    pub content_digest: String,
    pub inverse_map_digest: String,
    pub supernet_snapshot_digest: String,
}

/// Independently reloaded runtime constructed strictly from an extracted standalone GGUF bundle.
#[derive(Clone, Debug)]
pub struct IsolatedSubnetRuntime {
    pub subnet_id: String,
    pub layer_index: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub top_k: usize,
    pub source_ids: Vec<usize>,
    pub experts: Vec<TrainedSupernetExpert>,
    pub shared_expert: Option<TrainedSharedExpert>,
    pub content_digest: String,
}

impl IsolatedSubnetRuntime {
    /// Evaluates one token `x` using only weights reloaded from the isolated GGUF file.
    pub fn forward_token(&self, x: &[f32]) -> CoreResult<SubnetForwardPair> {
        if x.len() != self.hidden_dim || x.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidLayout("invalid token input vector"));
        }
        let mut refs: Vec<&TrainedSupernetExpert> = self.experts.iter().collect();
        refs.sort_unstable_by_key(|e| e.source_id);
        eval_experts_token(
            &refs,
            self.shared_expert.as_ref(),
            self.top_k,
            self.hidden_dim,
            x,
        )
    }
}

/// Extracts `requested_source_ids` from a trained supernet into a standalone GGUF v3 bundle
/// inside `out_dir` with fresh layout, composed original-ID inverse map, and SHA-256 digests.
pub fn extract_subnet_bundle(
    pool: &TrainedSupernetPool,
    requested_source_ids: &[usize],
    out_dir: &Path,
    require_heldout_coverage: bool,
) -> CoreResult<ExtractedSubnetBundle> {
    pool.validate()?;

    // Canonicalize trained and heldout sets so reversed permutations cannot fake unseen status.
    let trained_canonical: BTreeSet<Vec<usize>> = pool
        .trained_subnets
        .iter()
        .map(|s| canonical_id_set(s))
        .collect::<CoreResult<_>>()?;
    let heldout_canonical: BTreeSet<Vec<usize>> = pool
        .heldout_unseen_subnets
        .iter()
        .map(|s| canonical_id_set(s))
        .collect::<CoreResult<_>>()?;

    if require_heldout_coverage {
        if heldout_canonical.is_empty() {
            return Err(CoreError::Config(
                "missing heldout/unseen legal subnet combination coverage",
            ));
        }
        for held in &heldout_canonical {
            if trained_canonical.contains(held) {
                return Err(CoreError::Config(
                    "heldout unseen combination overlaps trained_subnets under canonical source-ID set",
                ));
            }
            if held.len() < pool.top_k {
                return Err(CoreError::Config(
                    "heldout unseen combination has fewer experts than top_k",
                ));
            }
        }
    }

    if requested_source_ids.len() < pool.top_k {
        return Err(CoreError::Config(
            "requested subnet expert count smaller than top_k",
        ));
    }
    let req_canonical = canonical_id_set(requested_source_ids)?;
    let is_unseen_combination = !trained_canonical.contains(&req_canonical);

    // Gather requested experts and construct exact bijective inverse map against e_original_parent.
    let mut selected_experts = Vec::with_capacity(requested_source_ids.len());
    let mut old_to_new = vec![None; pool.e_original_parent];
    for (slot, &sid) in requested_source_ids.iter().enumerate() {
        let exp = pool
            .experts
            .iter()
            .find(|e| e.source_id == sid)
            .ok_or(CoreError::Config(
                "requested source_id missing from supernet pool",
            ))?;
        old_to_new[sid] = Some(slot);
        selected_experts.push(exp);
    }

    fs::create_dir_all(out_dir).map_err(|e| {
        CoreError::IoError(format!(
            "failed creating subnet bundle dir {}: {e}",
            out_dir.display()
        ))
    })?;

    let subnet_id = format!(
        "subnet_L{}_{}",
        pool.layer_index,
        requested_source_ids
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("_")
    );
    let layout_tag = "f32_row_v1".to_string();
    let e_sub = selected_experts.len();
    let h = pool.hidden_dim;
    let f = pool.intermediate_dim;

    // Pack tensors in standard GGUF expert-last layout [H, E], [H, F, E], [F, H, E].
    let mut router_flat = Vec::with_capacity(h * e_sub);
    let mut gate_flat = Vec::with_capacity(h * f * e_sub);
    let mut up_flat = Vec::with_capacity(h * f * e_sub);
    let mut down_flat = Vec::with_capacity(f * h * e_sub);
    for exp in &selected_experts {
        router_flat.extend_from_slice(&exp.router_row);
        gate_flat.extend_from_slice(&exp.gate_proj);
        up_flat.extend_from_slice(&exp.up_proj);
        down_flat.extend_from_slice(&exp.down_proj);
    }

    let mut writer = GgufV3Writer::new();
    writer.add_metadata(
        "general.architecture",
        GgufValue::Str("qwen4exp".to_string()),
    );
    writer.add_metadata("general.alignment", GgufValue::U32(32));
    writer.add_metadata("qwen4exp.block_count", GgufValue::U32(1));
    writer.add_metadata("qwen4exp.embedding_length", GgufValue::U32(h as u32));
    writer.add_metadata("qwen4exp.attention.head_count", GgufValue::U32(1));
    writer.add_metadata("qwen4exp.attention.head_count_kv", GgufValue::U32(1));
    writer.add_metadata(
        "qwen4exp.expert_feed_forward_length",
        GgufValue::U32(f as u32),
    );
    writer.add_metadata("qwen4exp.expert_count", GgufValue::U32(e_sub as u32));
    writer.add_metadata(
        "qwen4exp.expert_used_count",
        GgufValue::U32(pool.top_k as u32),
    );
    writer.add_metadata("qwen4exp.context_length", GgufValue::U32(1_048_576));
    writer.add_metadata("tensvode.subnet_id", GgufValue::Str(subnet_id.clone()));
    writer.add_metadata(
        "tensvode.layer_index",
        GgufValue::U32(pool.layer_index as u32),
    );
    writer.add_metadata("tensvode.layout_tag", GgufValue::Str(layout_tag.clone()));
    writer.add_metadata(
        "tensvode.unseen_combination",
        GgufValue::Bool(is_unseen_combination),
    );
    writer.add_metadata(
        "tensvode.source_expert_ids",
        GgufValue::Array(
            requested_source_ids
                .iter()
                .map(|&id| GgufValue::U32(id as u32))
                .collect(),
        ),
    );
    writer.add_metadata(
        "tensvode.e_original_parent",
        GgufValue::U32(pool.e_original_parent as u32),
    );

    let l = pool.layer_index;
    writer.add_f32_tensor(
        format!("blk.{l}.ffn_gate_inp.weight"),
        vec![h, e_sub],
        &router_flat,
    )?;
    writer.add_f32_tensor(
        format!("blk.{l}.ffn_gate_exps.weight"),
        vec![h, f, e_sub],
        &gate_flat,
    )?;
    writer.add_f32_tensor(
        format!("blk.{l}.ffn_up_exps.weight"),
        vec![h, f, e_sub],
        &up_flat,
    )?;
    writer.add_f32_tensor(
        format!("blk.{l}.ffn_down_exps.weight"),
        vec![f, h, e_sub],
        &down_flat,
    )?;

    if let Some(sh) = &pool.shared_expert {
        writer.add_f32_tensor(
            format!("blk.{l}.ffn_gate_shexp.weight"),
            vec![h, sh.intermediate_dim],
            &sh.gate_proj,
        )?;
        writer.add_f32_tensor(
            format!("blk.{l}.ffn_up_shexp.weight"),
            vec![h, sh.intermediate_dim],
            &sh.up_proj,
        )?;
        writer.add_f32_tensor(
            format!("blk.{l}.ffn_down_shexp.weight"),
            vec![sh.intermediate_dim, h],
            &sh.down_proj,
        )?;
        writer.add_f32_tensor(
            format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            vec![h],
            &sh.shared_expert_gate,
        )?;
    }

    let gguf_filename = "subnet.gguf".to_string();
    let gguf_path = out_dir.join(&gguf_filename);
    let gguf_bytes = writer.serialize()?;
    {
        let mut f_out = File::create(&gguf_path).map_err(|e| {
            CoreError::IoError(format!(
                "failed creating standalone subnet GGUF {}: {e}",
                gguf_path.display()
            ))
        })?;
        f_out
            .write_all(&gguf_bytes)
            .map_err(|e| CoreError::IoError(format!("failed writing subnet GGUF: {e}")))?;
        f_out
            .sync_all()
            .map_err(|e| CoreError::IoError(format!("failed fsyncing subnet GGUF: {e}")))?;
    }

    // Immediate fresh reload verification.
    let _check = ShardedGgufReader::open(&gguf_path)?;
    let gguf_digest = sha256_file_hex(&gguf_path)?;
    let inverse_map_digest = sha256_hex(
        format!(
            "layer={l}|orig={}|new_to_old={requested_source_ids:?}|old_to_new={old_to_new:?}",
            pool.e_original_parent
        )
        .as_bytes(),
    );
    let content_digest = sha256_hex(
        format!("gguf={gguf_digest}|inv={inverse_map_digest}|layout={layout_tag}").as_bytes(),
    );

    // Write canonical standalone subnet manifest (zero parent/supernet filesystem paths).
    let manifest_json = format!(
        "{{\"content_digest\":\"{content_digest}\",\"gguf_filename\":\"{gguf_filename}\",\"inverse_map_digest\":\"{inverse_map_digest}\",\"is_unseen_combination\":{is_unseen_combination},\"layout_tag\":\"{layout_tag}\",\"source_ids\":{requested_source_ids:?},\"subnet_id\":\"{subnet_id}\",\"supernet_snapshot_digest\":\"{}\"}}",
        pool.snapshot_digest
    );
    let mut mf = File::create(out_dir.join("subnet_manifest.json"))
        .map_err(|e| CoreError::IoError(format!("failed creating subnet_manifest.json: {e}")))?;
    mf.write_all(manifest_json.as_bytes())
        .map_err(|e| CoreError::IoError(format!("failed writing subnet_manifest.json: {e}")))?;
    mf.sync_all()
        .map_err(|e| CoreError::IoError(format!("failed fsyncing subnet_manifest.json: {e}")))?;

    Ok(ExtractedSubnetBundle {
        subnet_id,
        is_unseen_combination,
        bundle_dir: out_dir.to_path_buf(),
        gguf_filename,
        source_ids: requested_source_ids.to_vec(),
        old_to_new,
        layout_tag,
        content_digest,
        inverse_map_digest,
        supernet_snapshot_digest: pool.snapshot_digest.clone(),
    })
}

/// Reloads a standalone subnet bundle strictly from `bundle_dir` with zero supernet or teacher
/// references, verifying exact content digest and rejecting any forbidden supernet/teacher metadata.
pub fn reload_isolated_subnet(
    bundle_dir: &Path,
    expected_content_digest: &str,
) -> CoreResult<IsolatedSubnetRuntime> {
    let gguf_path = bundle_dir.join("subnet.gguf");
    let reader = ShardedGgufReader::open(&gguf_path)?;
    let meta = reader.metadata();

    // Reject any implicit supernet path or hidden teacher reference in metadata.
    for key in meta.keys() {
        let low = key.to_ascii_lowercase();
        if low.contains("supernet_path")
            || low.contains("parent_path")
            || low.contains("teacher_ref")
            || low.contains("teacher_path")
        {
            return Err(CoreError::ArtifactVerify(
                "isolated subnet GGUF contains forbidden implicit supernet or teacher reference",
            ));
        }
    }

    let subnet_id = match meta.get("tensvode.subnet_id") {
        Some(GgufValue::Str(s)) if !s.is_empty() => s.clone(),
        _ => return Err(CoreError::ArtifactCorrupted("missing tensvode.subnet_id")),
    };
    let layout_tag = match meta.get("tensvode.layout_tag") {
        Some(GgufValue::Str(s)) if !s.is_empty() => s.clone(),
        _ => return Err(CoreError::ArtifactCorrupted("missing tensvode.layout_tag")),
    };
    let layer_index = match meta.get("tensvode.layer_index") {
        Some(GgufValue::U32(v)) => *v as usize,
        _ => return Err(CoreError::ArtifactCorrupted("missing tensvode.layer_index")),
    };
    let e_orig_parent = match meta.get("tensvode.e_original_parent") {
        Some(GgufValue::U32(v)) => *v as usize,
        _ => {
            return Err(CoreError::ArtifactCorrupted(
                "missing tensvode.e_original_parent",
            ));
        }
    };
    let source_ids: Vec<usize> = match meta.get("tensvode.source_expert_ids") {
        Some(GgufValue::Array(arr)) => arr
            .iter()
            .map(|v| match v {
                GgufValue::U32(id) => Ok(*id as usize),
                _ => Err(CoreError::ArtifactCorrupted(
                    "invalid source_expert_ids entry",
                )),
            })
            .collect::<CoreResult<Vec<_>>>()?,
        _ => {
            return Err(CoreError::ArtifactCorrupted(
                "missing tensvode.source_expert_ids",
            ));
        }
    };

    let mut old_to_new = vec![None; e_orig_parent];
    for (slot, &sid) in source_ids.iter().enumerate() {
        if sid >= e_orig_parent || old_to_new[sid].is_some() {
            return Err(CoreError::ArtifactCorrupted(
                "invalid source_expert_ids in bundle",
            ));
        }
        old_to_new[sid] = Some(slot);
    }

    let gguf_digest = sha256_file_hex(&gguf_path)?;
    let inverse_map_digest = sha256_hex(
        format!(
            "layer={layer_index}|orig={e_orig_parent}|new_to_old={source_ids:?}|old_to_new={old_to_new:?}"
        )
        .as_bytes(),
    );
    let actual_digest = sha256_hex(
        format!("gguf={gguf_digest}|inv={inverse_map_digest}|layout={layout_tag}").as_bytes(),
    );
    if actual_digest != expected_content_digest {
        return Err(CoreError::ArtifactVerify(
            "isolated subnet content_digest verification failed",
        ));
    }

    let hp = reader.extract_model_hyperparams()?;
    let h = hp.embedding_length;
    let f = hp
        .expert_feed_forward_length
        .unwrap_or(hp.feed_forward_length);
    let top_k = hp.expert_used_count.ok_or(CoreError::ArtifactCorrupted(
        "missing expert_used_count in subnet GGUF",
    ))?;
    let e_sub = source_ids.len();

    let l = layer_index;
    let router_all = reader.read_tensor_f32(&format!("blk.{l}.ffn_gate_inp.weight"))?;
    let gate_all = reader.read_tensor_f32(&format!("blk.{l}.ffn_gate_exps.weight"))?;
    let up_all = reader.read_tensor_f32(&format!("blk.{l}.ffn_up_exps.weight"))?;
    let down_all = reader.read_tensor_f32(&format!("blk.{l}.ffn_down_exps.weight"))?;
    let hf = h * f;
    let mut experts = Vec::with_capacity(e_sub);
    for (slot, &sid) in source_ids.iter().enumerate() {
        experts.push(TrainedSupernetExpert {
            source_id: sid,
            hidden_dim: h,
            intermediate_dim: f,
            gate_proj: gate_all[slot * hf..(slot + 1) * hf].to_vec(),
            up_proj: up_all[slot * hf..(slot + 1) * hf].to_vec(),
            down_proj: down_all[slot * hf..(slot + 1) * hf].to_vec(),
            router_row: router_all[slot * h..(slot + 1) * h].to_vec(),
        });
    }

    let shared_name = format!("blk.{l}.ffn_gate_shexp.weight");
    let shared_expert = if let Some(loc) = reader.tensor_info(&shared_name) {
        let sh_f = loc.dims.get(1).copied().unwrap_or(f);
        Some(TrainedSharedExpert {
            hidden_dim: h,
            intermediate_dim: sh_f,
            gate_proj: reader.read_tensor_f32(&shared_name)?,
            up_proj: reader.read_tensor_f32(&format!("blk.{l}.ffn_up_shexp.weight"))?,
            down_proj: reader.read_tensor_f32(&format!("blk.{l}.ffn_down_shexp.weight"))?,
            shared_expert_gate: reader
                .read_tensor_f32(&format!("blk.{l}.ffn_gate_inp_shexp.weight"))?,
        })
    } else {
        None
    };

    Ok(IsolatedSubnetRuntime {
        subnet_id,
        layer_index,
        hidden_dim: h,
        intermediate_dim: f,
        top_k,
        source_ids,
        experts,
        shared_expert,
        content_digest: actual_digest,
    })
}

/// Cross-combination re-insertion: splices one or more experts from an independently reloaded
/// [`IsolatedSubnetRuntime`] into a target supernet/combination pool (replacing existing
/// experts with matching `source_id` or inserting new experts), returning a new pool with
/// updated snapshot digest.
pub fn reinsert_subnet_experts_into_target(
    target: &TrainedSupernetPool,
    extracted: &IsolatedSubnetRuntime,
    reinsert_source_ids: &[usize],
) -> CoreResult<TrainedSupernetPool> {
    target.validate()?;
    if reinsert_source_ids.is_empty() {
        return Err(CoreError::Config("reinsert_source_ids cannot be empty"));
    }
    if target.hidden_dim != extracted.hidden_dim
        || target.intermediate_dim != extracted.intermediate_dim
        || target.layer_index != extracted.layer_index
    {
        return Err(CoreError::InvalidLayout(
            "cross-combination re-insertion dimension or layer mismatch",
        ));
    }

    let mut by_id: BTreeMap<usize, TrainedSupernetExpert> = target
        .experts
        .iter()
        .cloned()
        .map(|e| (e.source_id, e))
        .collect();

    let mut seen = BTreeSet::new();
    for &sid in reinsert_source_ids {
        if !seen.insert(sid) {
            return Err(CoreError::Config(
                "duplicate source_id in reinsert_source_ids",
            ));
        }
        let donor = extracted
            .experts
            .iter()
            .find(|e| e.source_id == sid)
            .ok_or(CoreError::Config(
                "requested reinsert source_id missing from isolated subnet",
            ))?;
        by_id.insert(sid, donor.clone());
    }

    let mut updated = target.clone();
    updated.experts = by_id.into_values().collect();
    updated.snapshot_digest = sha256_hex(
        format!(
            "reinsert|target={}|donor={}|ids={reinsert_source_ids:?}",
            target.snapshot_digest, extracted.content_digest
        )
        .as_bytes(),
    );
    updated.validate()?;
    Ok(updated)
}

fn canonical_id_set(ids: &[usize]) -> CoreResult<Vec<usize>> {
    if ids.is_empty() {
        return Err(CoreError::Config("subnet combination cannot be empty"));
    }
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0] == w[1]) {
        return Err(CoreError::Config(
            "duplicate expert ID in subnet combination",
        ));
    }
    Ok(sorted)
}

fn eval_experts_token(
    active_sorted: &[&TrainedSupernetExpert],
    shared: Option<&TrainedSharedExpert>,
    top_k: usize,
    hidden_dim: usize,
    x: &[f32],
) -> CoreResult<SubnetForwardPair> {
    let mut logits: Vec<(usize, usize, f32)> = Vec::with_capacity(active_sorted.len());
    let mut max_l = f64::NEG_INFINITY;
    for (idx, exp) in active_sorted.iter().enumerate() {
        let l = dot(&exp.router_row, x);
        max_l = max_l.max(f64::from(l));
        logits.push((exp.source_id, idx, l));
    }
    let mut probs: Vec<(usize, usize, f32, f64)> = Vec::with_capacity(logits.len());
    let mut exp_sum = 0.0_f64;
    for &(sid, idx, l) in &logits {
        let e = (f64::from(l) - max_l).exp();
        exp_sum += e;
        probs.push((sid, idx, l, e));
    }
    for p in &mut probs {
        p.3 /= exp_sum;
    }
    probs.sort_by(|a, b| {
        b.3.total_cmp(&a.3)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    probs.truncate(top_k);
    let top_sum: f64 = probs.iter().map(|p| p.3).sum();

    let mut out = if let Some(sh) = shared {
        eval_swiglu_shared(sh, x)
    } else {
        vec![0.0_f32; hidden_dim]
    };

    let mut routes = Vec::with_capacity(top_k);
    for (sid, idx, _, prob) in probs {
        let w = (prob / top_sum) as f32;
        routes.push((sid, w));
        let exp = active_sorted[idx];
        let exp_out = eval_swiglu(
            &exp.gate_proj,
            &exp.up_proj,
            &exp.down_proj,
            exp.hidden_dim,
            exp.intermediate_dim,
            x,
        );
        for (dst, &ev) in out.iter_mut().zip(exp_out.iter()) {
            *dst = ev.mul_add(w, *dst);
        }
    }
    let _check = GGML_TYPE_F32;
    Ok((out, routes))
}

fn eval_swiglu(gate: &[f32], up: &[f32], down: &[f32], h: usize, f: usize, x: &[f32]) -> Vec<f32> {
    let mut act = vec![0.0_f32; f];
    for ch in 0..f {
        let g = dot(&gate[ch * h..(ch + 1) * h], x);
        let u = dot(&up[ch * h..(ch + 1) * h], x);
        let silu = g / (1.0_f32 + (-g).exp());
        act[ch] = silu * u;
    }
    let mut out = vec![0.0_f32; h];
    for row in 0..h {
        out[row] = dot(&down[row * f..(row + 1) * f], &act);
    }
    out
}

fn eval_swiglu_shared(sh: &TrainedSharedExpert, x: &[f32]) -> Vec<f32> {
    let mut out = eval_swiglu(
        &sh.gate_proj,
        &sh.up_proj,
        &sh.down_proj,
        sh.hidden_dim,
        sh.intermediate_dim,
        x,
    );
    let gate_s = 1.0_f32 / (1.0_f32 + (-dot(&sh.shared_expert_gate, x)).exp());
    for v in &mut out {
        *v *= gate_s;
    }
    out
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = x.mul_add(y, acc);
    }
    acc
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn unique_tmp(label: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tensvode_subnet_extract_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn build_trained_pool(scale_bias: f32) -> TrainedSupernetPool {
        let h = 4_usize;
        let f = 4_usize;
        let ids = [0_usize, 2, 4, 7];
        let experts: Vec<TrainedSupernetExpert> = ids
            .iter()
            .enumerate()
            .map(|(i, &sid)| {
                let mult = ((i as f32) + 1.0) * 0.25 + scale_bias;
                TrainedSupernetExpert {
                    source_id: sid,
                    hidden_dim: h,
                    intermediate_dim: f,
                    gate_proj: (0..h * f)
                        .map(|k| (((k + sid * 3) % 7) as f32 - 3.0) * 0.1 * mult)
                        .collect(),
                    up_proj: (0..h * f)
                        .map(|k| (((k * 3 + sid) % 7) as f32 - 3.0) * 0.1 * mult)
                        .collect(),
                    down_proj: (0..h * f)
                        .map(|k| (((k * 5 + sid * 2) % 7) as f32 - 3.0) * 0.12 * mult)
                        .collect(),
                    router_row: vec![
                        0.4 + (sid as f32) * 0.05,
                        -0.2 * (i as f32),
                        0.3,
                        -0.1 * (sid as f32),
                    ],
                }
            })
            .collect();
        let shared = Some(TrainedSharedExpert {
            hidden_dim: h,
            intermediate_dim: f,
            gate_proj: vec![0.15; h * f],
            up_proj: vec![0.2; h * f],
            down_proj: vec![0.25; h * f],
            shared_expert_gate: vec![0.3, -0.1, 0.2, 0.1],
        });
        TrainedSupernetPool {
            supernet_id: "supernet_qwen4_b1".to_string(),
            snapshot_digest: sha256_hex(format!("snap_{scale_bias}").as_bytes()),
            layer_index: 0,
            e_original_parent: 8,
            top_k: 2,
            hidden_dim: h,
            intermediate_dim: f,
            experts,
            shared_expert: shared,
            trained_subnets: vec![vec![0, 2, 4, 7], vec![0, 2], vec![2, 4, 7]],
            heldout_unseen_subnets: vec![vec![2, 7]],
            allow_implicit_supernet_ref: false,
            teacher_access_attached: false,
        }
    }

    #[test]
    fn t_b1_08_pos() {
        let root = unique_tmp("b1_08_pos");
        let domain_dir = root.join("domain_0_2");
        let unseen_dir = root.join("unseen_2_7");

        let pool = build_trained_pool(0.0);
        let x = [1.0_f32, -0.5, 0.75, 0.25];
        let expected_unseen = pool.forward_token_subnet(&x, &[2, 7]).unwrap();

        // Extract seen domain subnet [0, 2] and unseen heldout combination [2, 7].
        let domain_bundle = extract_subnet_bundle(&pool, &[0, 2], &domain_dir, true).unwrap();
        assert!(!domain_bundle.is_unseen_combination);
        assert_eq!(domain_bundle.source_ids, vec![0, 2]);

        let unseen_bundle = extract_subnet_bundle(&pool, &[2, 7], &unseen_dir, true).unwrap();
        assert!(unseen_bundle.is_unseen_combination);
        assert_eq!(unseen_bundle.source_ids, vec![2, 7]);
        assert_eq!(
            unseen_bundle.old_to_new,
            vec![None, None, Some(0), None, None, None, None, Some(1)]
        );
        assert_ne!(domain_bundle.content_digest, unseen_bundle.content_digest);

        // Drop parent supernet pool completely before isolated reload!
        drop(pool);

        let reloaded = reload_isolated_subnet(&unseen_dir, &unseen_bundle.content_digest).unwrap();
        assert_eq!(reloaded.source_ids, vec![2, 7]);
        let isolated_out = reloaded.forward_token(&x).unwrap();
        assert_eq!(isolated_out.1, expected_unseen.1);
        for (&a, &b) in isolated_out.0.iter().zip(expected_unseen.0.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "isolated subnet parity mismatch: {a} vs {b}"
            );
        }

        // Cross-combination re-insertion: splice reloaded expert 7 into another pool [0, 2, 4, 7]
        // trained with distinct scale_bias and confirm measurable output update!
        let other_pool = build_trained_pool(0.75);
        let before_reinsert = other_pool.forward_token_subnet(&x, &[0, 2, 7]).unwrap();
        let reinserted = reinsert_subnet_experts_into_target(&other_pool, &reloaded, &[7]).unwrap();
        assert_ne!(reinserted.snapshot_digest, other_pool.snapshot_digest);
        let after_reinsert = reinserted.forward_token_subnet(&x, &[0, 2, 7]).unwrap();
        assert_ne!(before_reinsert.0, after_reinsert.0);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn t_b1_08_neg() {
        let root = unique_tmp("b1_08_neg");

        // 1. Implicit supernet reference MUST be rejected.
        let mut implicit_ref = build_trained_pool(0.0);
        implicit_ref.allow_implicit_supernet_ref = true;
        assert!(extract_subnet_bundle(&implicit_ref, &[2, 7], &root.join("n1"), true).is_err());

        // 2. Hidden teacher access during extraction/eval MUST be rejected.
        let mut hidden_teacher = build_trained_pool(0.0);
        hidden_teacher.teacher_access_attached = true;
        assert!(extract_subnet_bundle(&hidden_teacher, &[2, 7], &root.join("n2"), true).is_err());
        assert!(
            hidden_teacher
                .forward_token_subnet(&[1.0, 0.0, 0.0, 0.0], &[2, 7])
                .is_err()
        );

        // 3. Missing heldout/unseen combination coverage MUST be rejected.
        let mut no_heldout = build_trained_pool(0.0);
        no_heldout.heldout_unseen_subnets.clear();
        assert!(extract_subnet_bundle(&no_heldout, &[0, 2], &root.join("n3"), true).is_err());

        // 4. Reversed permutation [2, 0] of trained [0, 2] CANNOT pass as heldout unseen!
        let mut fake_heldout = build_trained_pool(0.0);
        fake_heldout.heldout_unseen_subnets = vec![vec![2, 0]];
        assert!(extract_subnet_bundle(&fake_heldout, &[2, 0], &root.join("n4"), true).is_err());

        // 5. Tampered GGUF content digest rejected on isolated reload.
        let ok_pool = build_trained_pool(0.0);
        let ok_dir = root.join("ok_tamper");
        let bundle = extract_subnet_bundle(&ok_pool, &[2, 7], &ok_dir, true).unwrap();
        assert!(!bundle.content_digest.is_empty());
        assert!(reload_isolated_subnet(&ok_dir, "0000_wrong_digest").is_err());

        let _ = fs::remove_dir_all(&root);
    }
}

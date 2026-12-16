//! Self-contained parent GGUF reconstruction, deterministic hash helper, and Qwen4
//! test fixture builders extracted from `component_gguf_rewrite.rs`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{content_sha256_with_sidecar, sha256_hex};

use crate::component_cli::bundle_verify::{
    compute_gguf_tensor_payload_sha256, decode_lower_hex, verify_bundle_companions,
    verify_inverse_patch_completeness, verify_staged_reconstructed_parent,
};
use crate::component_safety::{OutputAliasGuard, StagedDirGuard};

use super::{
    ComponentInverseMode, ReconstructParentSummary, parse_moe_expert_tensor_layer,
    serialize_gguf_v3_header, update_gguf_kv_int,
};
#[cfg(test)]
use super::{GGML_TYPE_F16, GGML_TYPE_F32, RawGgufKv};

/// Reconstructs the original parent GGUF shard(s) from a `self_contained` child bundle by splicing
/// every removed expert slab from `inverse_removed_experts.bin` back into every rewritten MoE
/// tensor axis, restoring recorded trailing padding, and strictly reloading the staged parent
/// BEFORE atomic publish (`TV-01`, `TV-05`, `TV-15`).
///
/// Accepts either a target `.gguf` file path (for single-shard bundles) or a target directory path
/// (for single- or multi-shard bundles).
pub fn reconstruct_parent_from_self_contained_patch(
    child_dir: &Path,
    out_reconstructed_gguf: &Path,
) -> CoreResult<ReconstructParentSummary> {
    let manifest_path = child_dir.join("rewrite_manifest.json");
    let raw_manifest = fs::read_to_string(&manifest_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", manifest_path.display())))?;
    let manifest_doc = parse_json_doc(&raw_manifest)?;

    let mode_str = manifest_doc
        .get("inverse_mode")
        .and_then(DocValue::as_str)
        .unwrap_or("parent_dependent");
    if mode_str != "self_contained" {
        return Err(CoreError::ArtifactVerify(
            "INVERSE_NOT_SELF_CONTAINED: cannot reconstruct parent weights without self_contained inverse payload",
        ));
    }
    let expected_patch_sha = manifest_doc
        .get("inverse_patch_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "rewrite_manifest.json missing inverse_patch_sha256",
        ))?;

    // TV-05: Verify companion manifests & child GGUF shards before trusting inverse_patch.json.
    let companions = verify_bundle_companions(
        child_dir,
        &manifest_doc,
        ComponentInverseMode::SelfContained,
        false,
    )?;

    let inv_path = child_dir.join("inverse_patch.json");
    let inv_bytes = fs::read(&inv_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", inv_path.display())))?;
    let actual_patch_sha = sha256_hex(&inv_bytes);
    if actual_patch_sha != expected_patch_sha {
        return Err(CoreError::ArtifactCorrupted(
            "inverse_patch.json SHA-256 mismatch against rewrite_manifest.json",
        ));
    }
    let inv_str = std::str::from_utf8(&inv_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("inverse_patch.json is not valid UTF-8"))?;
    let inv_doc = parse_json_doc(inv_str)?;

    // TV-15: Independently derive expected routed tensors & deleted experts from child GGUF +
    // surgery_map.json and verify complete, duplicate-free coverage BEFORE writing any bytes!
    let _ = verify_inverse_patch_completeness(
        child_dir,
        ComponentInverseMode::SelfContained,
        &companions,
        &inv_doc,
        manifest_doc
            .get("removed_weights_sha256")
            .and_then(DocValue::as_str),
    )?;

    let architecture = companions.validated_selection.architecture.as_str();
    let orig_expert_count = companions.validated_selection.orig_expert_count;
    let parent_digest = companions.validated_selection.parent_digest.as_str();
    let removed_file_name = inv_doc
        .get("removed_weights_file")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "self_contained inverse_patch.json missing removed_weights_file",
        ))?;
    let removed_bin_path = child_dir.join(removed_file_name);

    // Index verified deleted slab descriptors by (shard_filename, tensor_name).
    struct TensorRestorePlan {
        orig_experts: usize,
        slab_bytes: usize,
        old_to_new: BTreeMap<usize, usize>,
        deleted: BTreeMap<usize, (u64, String)>,
    }
    let mut restore_map: BTreeMap<(String, String), TensorRestorePlan> = BTreeMap::new();
    let del_arr = inv_doc
        .get("deleted_slabs")
        .and_then(DocValue::as_array)
        .ok_or(CoreError::ArtifactCorrupted(
            "inverse_patch.json missing deleted_slabs",
        ))?;
    for rec in del_arr {
        let sname = rec
            .get("shard_filename")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted(
                "deleted_slabs entry missing shard_filename",
            ))?
            .to_string();
        let tname = rec
            .get("tensor")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted(
                "deleted_slabs entry missing tensor",
            ))?
            .to_string();
        let orig_e = rec.get("orig_experts").and_then(DocValue::as_usize).ok_or(
            CoreError::ArtifactCorrupted("deleted_slabs entry missing orig_experts"),
        )?;
        let slab_bytes = rec.get("slab_bytes").and_then(DocValue::as_usize).ok_or(
            CoreError::ArtifactCorrupted("deleted_slabs entry missing slab_bytes"),
        )?;
        let keep_arr = rec.get("new_to_old").and_then(DocValue::as_array).ok_or(
            CoreError::ArtifactCorrupted("deleted_slabs entry missing new_to_old"),
        )?;
        let mut old_to_new = BTreeMap::new();
        for (new_id, v) in keep_arr.iter().enumerate() {
            let old_id = v
                .as_usize()
                .ok_or(CoreError::ArtifactCorrupted("invalid old_id in new_to_old"))?;
            old_to_new.insert(old_id, new_id);
        }
        let del_list = rec
            .get("deleted_experts")
            .and_then(DocValue::as_array)
            .ok_or(CoreError::ArtifactCorrupted(
                "deleted_slabs entry missing deleted_experts",
            ))?;
        let mut deleted = BTreeMap::new();
        for de in del_list {
            let old_id = de.get("old_id").and_then(DocValue::as_usize).ok_or(
                CoreError::ArtifactCorrupted("deleted_experts missing old_id"),
            )?;
            let offset = de
                .get("payload_offset")
                .and_then(DocValue::as_usize)
                .ok_or(CoreError::ArtifactCorrupted(
                    "deleted_experts missing payload_offset",
                ))? as u64;
            let sha = de
                .get("sha256_hex")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted(
                    "deleted_experts missing sha256_hex",
                ))?
                .to_string();
            deleted.insert(old_id, (offset, sha));
        }
        restore_map.insert(
            (sname, tname),
            TensorRestorePlan {
                orig_experts: orig_e,
                slab_bytes,
                old_to_new,
                deleted,
            },
        );
    }

    // Index optional recorded parent shard padding & digest metadata (`TV-15`).
    struct RecordedParentShard {
        parent_file_bytes: Option<u64>,
        parent_trailing_pad_bytes: u64,
        parent_trailing_bytes_hex: Option<String>,
        parent_file_sha256: Option<String>,
        parent_tensor_payload_sha256: Option<String>,
    }
    let mut parent_meta: BTreeMap<String, RecordedParentShard> = BTreeMap::new();
    let parent_shards_arr = inv_doc
        .get("parent_shards")
        .or_else(|| manifest_doc.get("parent_shards"))
        .and_then(DocValue::as_array);
    if let Some(arr) = parent_shards_arr {
        for ps in arr {
            if let Some(fname) = ps.get("filename").and_then(DocValue::as_str) {
                parent_meta.insert(
                    fname.to_string(),
                    RecordedParentShard {
                        parent_file_bytes: ps
                            .get("parent_file_bytes")
                            .and_then(DocValue::as_usize)
                            .map(|v| v as u64),
                        parent_trailing_pad_bytes: ps
                            .get("parent_trailing_pad_bytes")
                            .and_then(DocValue::as_usize)
                            .unwrap_or(0) as u64,
                        parent_trailing_bytes_hex: ps
                            .get("parent_trailing_bytes_hex")
                            .and_then(DocValue::as_str)
                            .map(ToOwned::to_owned),
                        parent_file_sha256: ps
                            .get("parent_file_sha256")
                            .and_then(DocValue::as_str)
                            .map(ToOwned::to_owned),
                        parent_tensor_payload_sha256: ps
                            .get("parent_tensor_payload_sha256")
                            .and_then(DocValue::as_str)
                            .map(ToOwned::to_owned),
                    },
                );
            }
        }
    }

    let shards_arr = manifest_doc
        .get("shards")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::ArtifactCorrupted(
            "rewrite_manifest.json missing shards",
        ))?;
    let single_file_mode = out_reconstructed_gguf
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if single_file_mode && shards_arr.len() != 1 {
        return Err(CoreError::Config(
            "multi-shard parent reconstruction requires an output directory path",
        ));
    }

    // TV-01: Guard output file or output directory against child bundle aliases & non-empty dirs.
    let mut alias_guard = OutputAliasGuard::new();
    alias_guard.add_input_path(child_dir)?;
    let planned_shard_names: Vec<String> = companions
        .parsed_child_shards
        .iter()
        .map(|(n, _)| n.clone())
        .collect();
    if single_file_mode {
        alias_guard.guard_output_file(out_reconstructed_gguf)?;
    } else {
        alias_guard.guard_output_dir(out_reconstructed_gguf, &planned_shard_names)?;
    }
    let stage_guard = StagedDirGuard::create_sibling(out_reconstructed_gguf)?;

    let mut removed_file = File::open(&removed_bin_path)
        .map_err(|e| CoreError::IoError(format!("open {}: {e}", removed_bin_path.display())))?;
    let expert_count_key = format!("{architecture}.expert_count");
    let mut shard_sha256s = BTreeMap::new();
    let mut shard_payload_shas = Vec::new();
    let mut shard_file_match_all = true;

    for (fname, parsed) in &companions.parsed_child_shards {
        let child_shard_path = child_dir.join(fname);
        let mut new_kvs = parsed.kvs.clone();
        for kv in &mut new_kvs {
            if kv.key == expert_count_key {
                update_gguf_kv_int(kv, orig_expert_count)?;
            }
        }

        let align_u64 = parsed.alignment as u64;
        let mut cur_rel = 0_u64;
        let mut planned = Vec::with_capacity(parsed.tensors.len());
        for t in &parsed.tensors {
            let plan_opt = restore_map.get(&(fname.clone(), t.name.clone()));
            if parse_moe_expert_tensor_layer(&t.name).is_some() && plan_opt.is_none() {
                return Err(CoreError::ArtifactCorrupted(
                    "INVERSE_PATCH_INCOMPLETE_TENSORS: routed MoE tensor missing from inverse_patch.json",
                ));
            }
            let mut restored_dims = t.dims.clone();
            let new_byte_len = if let Some(rp) = plan_opt {
                if let Some(last) = restored_dims.last_mut() {
                    *last = rp.orig_experts as u64;
                }
                rp.slab_bytes
                    .checked_mul(rp.orig_experts)
                    .ok_or(CoreError::InvalidLayout(
                        "restored tensor byte_len overflow",
                    ))?
            } else {
                t.byte_len
            };
            cur_rel = cur_rel.div_ceil(align_u64) * align_u64;
            let rel_offset = cur_rel;
            cur_rel += new_byte_len as u64;
            planned.push((t, restored_dims, rel_offset, plan_opt));
        }

        let hdr_specs: Vec<(&str, &[u64], u32, u64)> = planned
            .iter()
            .map(|(t, dims, rel, _)| (t.name.as_str(), dims.as_slice(), t.ggml_type, *rel))
            .collect();
        let hdr = serialize_gguf_v3_header(&new_kvs, &hdr_specs, parsed.alignment);

        let dst_path = stage_guard.path().join(fname);
        let mut src_file = File::open(&child_shard_path)
            .map_err(|e| CoreError::IoError(format!("open {}: {e}", child_shard_path.display())))?;
        let dst_file = File::create(&dst_path)
            .map_err(|e| CoreError::IoError(format!("create {}: {e}", dst_path.display())))?;
        let mut writer = BufWriter::new(dst_file);
        writer
            .write_all(&hdr)
            .map_err(|e| CoreError::IoError(e.to_string()))?;

        let mut cur_data = 0_u64;
        for (t, _, rel_offset, plan_opt) in &planned {
            let pad = (*rel_offset - cur_data) as usize;
            if pad > 0 {
                writer
                    .write_all(&vec![0_u8; pad])
                    .map_err(|e| CoreError::IoError(e.to_string()))?;
                cur_data += pad as u64;
            }
            let src_abs = parsed.data_offset + t.rel_offset;
            if let Some(rp) = plan_opt {
                let mut slab_buf = vec![0_u8; rp.slab_bytes];
                for old_id in 0..rp.orig_experts {
                    if let Some(&new_id) = rp.old_to_new.get(&old_id) {
                        src_file
                            .seek(SeekFrom::Start(src_abs + (new_id * rp.slab_bytes) as u64))
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        src_file
                            .read_exact(&mut slab_buf)
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                    } else if let Some((payload_off, expected_sha)) = rp.deleted.get(&old_id) {
                        removed_file
                            .seek(SeekFrom::Start(*payload_off))
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        removed_file
                            .read_exact(&mut slab_buf)
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        if sha256_hex(&slab_buf) != *expected_sha {
                            return Err(CoreError::ArtifactCorrupted(
                                "deleted expert slab SHA-256 mismatch during parent reconstruction",
                            ));
                        }
                    } else {
                        return Err(CoreError::ArtifactCorrupted(
                            "incomplete inverse_patch.json: missing expert slab in both child and patch",
                        ));
                    }
                    writer
                        .write_all(&slab_buf)
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    cur_data += rp.slab_bytes as u64;
                }
            } else {
                src_file
                    .seek(SeekFrom::Start(src_abs))
                    .map_err(|e| CoreError::IoError(e.to_string()))?;
                let mut remaining = t.byte_len;
                let mut chunk = vec![0_u8; remaining.min(4 * 1024 * 1024)];
                while remaining > 0 {
                    let take = remaining.min(chunk.len());
                    src_file
                        .read_exact(&mut chunk[..take])
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    writer
                        .write_all(&chunk[..take])
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    remaining -= take;
                }
                cur_data += t.byte_len as u64;
            }
        }

        // TV-15: Restore recorded trailing padding bytes when present in parent shard record.
        if let Some(pmeta) = parent_meta.get(fname) {
            if let Some(ref tail_hex) = pmeta.parent_trailing_bytes_hex {
                let tail_bytes = decode_lower_hex(tail_hex)?;
                writer
                    .write_all(&tail_bytes)
                    .map_err(|e| CoreError::IoError(e.to_string()))?;
            } else if pmeta.parent_trailing_pad_bytes > 0 {
                let mut rem = pmeta.parent_trailing_pad_bytes;
                let zeros = [0_u8; 65_536];
                while rem > 0 {
                    let take = (rem as usize).min(zeros.len());
                    writer
                        .write_all(&zeros[..take])
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    rem -= take as u64;
                }
            }
        }

        writer
            .flush()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        let inner = writer
            .into_inner()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        inner
            .sync_all()
            .map_err(|e| CoreError::IoError(format!("fsync {}: {e}", dst_path.display())))?;
        let (recon_len, sha) = content_sha256_with_sidecar(&dst_path)?;
        let recon_payload_sha = compute_gguf_tensor_payload_sha256(&dst_path)?;
        if let Some(pmeta) = parent_meta.get(fname) {
            if let Some(ref exp_p) = pmeta.parent_tensor_payload_sha256 {
                if !recon_payload_sha.eq_ignore_ascii_case(exp_p) {
                    return Err(CoreError::ArtifactCorrupted(
                        "RECONSTRUCT_PAYLOAD_DIGEST_MISMATCH: reconstructed shard tensor payload disagrees with parent",
                    ));
                }
            }
            if let Some(exp_len) = pmeta.parent_file_bytes {
                if recon_len != exp_len {
                    shard_file_match_all = false;
                }
            }
            if let Some(ref exp_fsha) = pmeta.parent_file_sha256 {
                if !sha.eq_ignore_ascii_case(exp_fsha) {
                    shard_file_match_all = false;
                }
            }
        }
        shard_payload_shas.push((fname.clone(), recon_payload_sha));
        shard_sha256s.insert(fname.clone(), sha);
    }

    // TV-15: Strictly reload staged reconstructed parent BEFORE publishing to final output!
    let recorded_agg_payload_sha = inv_doc
        .get("parent_tensor_payload_sha256")
        .or_else(|| manifest_doc.get("parent_tensor_payload_sha256"))
        .and_then(DocValue::as_str);
    let reload_ver = verify_staged_reconstructed_parent(
        stage_guard.path(),
        orig_expert_count,
        parent_digest,
        recorded_agg_payload_sha,
        shard_file_match_all,
        &shard_payload_shas,
    )?;

    if single_file_mode {
        let only_fname = shard_sha256s
            .keys()
            .next()
            .ok_or(CoreError::ArtifactCorrupted("zero shards reconstructed"))?;
        let staged_file = stage_guard.path().join(only_fname);
        fs::rename(&staged_file, out_reconstructed_gguf).map_err(|e| {
            CoreError::IoError(format!(
                "publish reconstructed GGUF {} -> {}: {e}",
                staged_file.display(),
                out_reconstructed_gguf.display()
            ))
        })?;
        // stage_guard drops and removes sibling staging dir + any staged sidecar.
    } else {
        stage_guard.publish_atomic(out_reconstructed_gguf)?;
    }

    Ok(ReconstructParentSummary {
        shards_reconstructed: shard_sha256s.len(),
        shard_sha256s,
        orig_expert_count,
        output_path: out_reconstructed_gguf.to_path_buf(),
        strict_reload_verified: true,
        file_bytes_exact_match: reload_ver.file_bytes_exact_match,
        tensor_payload_exact_match: reload_ver.tensor_payload_exact_match,
        reconstructed_parent_digest: reload_ver.reconstructed_parent_digest,
        reconstructed_tensor_payload_sha256: reload_ver.reconstructed_tensor_payload_sha256,
    })
}

pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
pub(crate) fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - half_exp);
        let rounded = (mant + 0x0000_1000) >> 13;
        return sign | (rounded as u16);
    }
    let rounded_frac = (frac + 0x0000_1000) >> 13;
    if rounded_frac == 0x400 {
        return sign | (((half_exp + 1) as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | (rounded_frac as u16)
}

#[cfg(test)]
pub(crate) struct TestQwen4Spec {
    pub(crate) main_layers: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) ffn_dim: usize,
    pub(crate) expert_count: usize,
    pub(crate) top_k: usize,
    pub(crate) vocab_size: usize,
    pub(crate) weight_salt: f32,
    pub(crate) tensor_ggml_type: u32,
    pub(crate) q_proj_scale: f32,
    pub(crate) output_norm_scale: f32,
    pub(crate) license: Option<String>,
    pub(crate) token_embd_override: Option<Vec<f32>>,
    pub(crate) layer_router_overrides: BTreeMap<usize, Vec<f32>>,
    pub(crate) layer_expert_gate_overrides: BTreeMap<usize, Vec<f32>>,
    pub(crate) layer_expert_up_overrides: BTreeMap<usize, Vec<f32>>,
    pub(crate) layer_expert_down_overrides: BTreeMap<usize, Vec<f32>>,
}

#[cfg(test)]
impl Default for TestQwen4Spec {
    fn default() -> Self {
        Self {
            main_layers: 2,
            hidden_dim: 32,
            ffn_dim: 16,
            expert_count: 8,
            top_k: 2,
            vocab_size: 16,
            weight_salt: 0.0,
            tensor_ggml_type: GGML_TYPE_F32,
            q_proj_scale: 1.0,
            output_norm_scale: 1.0,
            license: None,
            token_embd_override: None,
            layer_router_overrides: BTreeMap::new(),
            layer_expert_gate_overrides: BTreeMap::new(),
            layer_expert_up_overrides: BTreeMap::new(),
            layer_expert_down_overrides: BTreeMap::new(),
        }
    }
}

/// Test-only helper producing a complete, real GGUF v3 Qwen4 model passing BOTH
/// `preflight_qwen4_gguf_strict` AND `TV-19` `auto_adapt_model_path` (including full GQA
/// attention weights + norms + shared & routed MoE experts).
#[cfg(test)]
#[allow(clippy::too_many_arguments, clippy::unwrap_used)]
pub(crate) fn build_test_qwen4_gguf(
    out_dir: &Path,
    main_layers: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    expert_count: usize,
    top_k: usize,
    vocab_size: usize,
    weight_salt: f32,
) -> PathBuf {
    let spec = TestQwen4Spec {
        main_layers,
        hidden_dim,
        ffn_dim,
        expert_count,
        top_k,
        vocab_size,
        weight_salt,
        ..TestQwen4Spec::default()
    };
    build_test_qwen4_gguf_custom(out_dir, &spec)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
pub(crate) fn build_test_qwen4_gguf_custom(out_dir: &Path, spec: &TestQwen4Spec) -> PathBuf {
    fs::create_dir_all(out_dir).unwrap();
    let main_layers = spec.main_layers;
    let hidden_dim = spec.hidden_dim;
    let ffn_dim = spec.ffn_dim;
    let expert_count = spec.expert_count;
    let top_k = spec.top_k;
    let vocab_size = spec.vocab_size;
    let weight_salt = spec.weight_salt;
    let num_q_heads = 4_usize;
    let num_kv_heads = 2_usize;
    let head_dim = (hidden_dim / num_q_heads).max(1);
    let q_out = num_q_heads * head_dim;
    let kv_out = num_kv_heads * head_dim;

    let mut kvs: Vec<RawGgufKv> = Vec::new();
    let push_str_kv = |list: &mut Vec<RawGgufKv>, k: &str, v: &str| {
        let mut b = Vec::new();
        b.extend_from_slice(&(v.len() as u64).to_le_bytes());
        b.extend_from_slice(v.as_bytes());
        list.push(RawGgufKv {
            key: k.to_string(),
            val_type: 8,
            raw_value: b,
        });
    };
    let push_u32_kv = |list: &mut Vec<RawGgufKv>, k: &str, v: u32| {
        list.push(RawGgufKv {
            key: k.to_string(),
            val_type: 4,
            raw_value: v.to_le_bytes().to_vec(),
        });
    };
    push_str_kv(&mut kvs, "general.architecture", "qwen4exp");
    if let Some(ref lic) = spec.license {
        push_str_kv(&mut kvs, "general.license", lic);
    }
    push_u32_kv(&mut kvs, "general.alignment", 32);
    push_u32_kv(&mut kvs, "qwen4exp.block_count", main_layers as u32);
    push_u32_kv(&mut kvs, "qwen4exp.embedding_length", hidden_dim as u32);
    push_u32_kv(
        &mut kvs,
        "qwen4exp.attention.head_count",
        num_q_heads as u32,
    );
    push_u32_kv(
        &mut kvs,
        "qwen4exp.attention.head_count_kv",
        num_kv_heads as u32,
    );
    push_u32_kv(&mut kvs, "qwen4exp.attention.key_length", head_dim as u32);
    push_u32_kv(
        &mut kvs,
        "qwen4exp.expert_feed_forward_length",
        ffn_dim as u32,
    );
    push_u32_kv(&mut kvs, "qwen4exp.expert_count", expert_count as u32);
    push_u32_kv(&mut kvs, "qwen4exp.expert_used_count", top_k as u32);
    push_u32_kv(&mut kvs, "qwen4exp.nextn_predict_layers", 0);
    push_u32_kv(&mut kvs, "qwen4exp.context_length", 1_048_576);
    let mut tok_arr = Vec::new();
    tok_arr.extend_from_slice(&8_u32.to_le_bytes());
    tok_arr.extend_from_slice(&(vocab_size as u64).to_le_bytes());
    for i in 0..vocab_size {
        let s = format!("tok_{i}");
        tok_arr.extend_from_slice(&(s.len() as u64).to_le_bytes());
        tok_arr.extend_from_slice(s.as_bytes());
    }
    kvs.push(RawGgufKv {
        key: "tokenizer.ggml.tokens".to_string(),
        val_type: 9,
        raw_value: tok_arr,
    });

    let encode_vals = |vals: &[f32], gtype: u32| -> Vec<u8> {
        if gtype == GGML_TYPE_F16 {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            out
        } else {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
    };
    let wt = spec.tensor_ggml_type;

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let emb: Vec<f32> = spec.token_embd_override.clone().unwrap_or_else(|| {
        (0..hidden_dim * vocab_size)
            .map(|i| (((i % 19) as f32 - 9.0) * 0.05) + weight_salt)
            .collect()
    });
    tensors.push((
        "token_embd.weight".to_string(),
        vec![hidden_dim as u64, vocab_size as u64],
        wt,
        encode_vals(&emb, wt),
    ));
    tensors.push((
        "output_norm.weight".to_string(),
        vec![hidden_dim as u64],
        GGML_TYPE_F32,
        encode_vals(&vec![spec.output_norm_scale; hidden_dim], GGML_TYPE_F32),
    ));

    // Helper for diagonal/identity-like 2D projections [in_dim, out_dim] in GGUF row-major `[out][in]`.
    let diag_proj = |in_d: usize, out_d: usize, scale: f32| -> Vec<f32> {
        let mut w = vec![0.0_f32; out_d * in_d];
        for r in 0..out_d {
            w[r * in_d + (r % in_d)] = scale;
        }
        w
    };

    for l in 0..main_layers {
        tensors.push((
            format!("blk.{l}.attn_norm.weight"),
            vec![hidden_dim as u64],
            GGML_TYPE_F32,
            encode_vals(&vec![1.0_f32; hidden_dim], GGML_TYPE_F32),
        ));
        tensors.push((
            format!("blk.{l}.ffn_norm.weight"),
            vec![hidden_dim as u64],
            GGML_TYPE_F32,
            encode_vals(&vec![1.0_f32; hidden_dim], GGML_TYPE_F32),
        ));
        // Real GQA projections so multi-token KV attention is genuinely exercised!
        let q_w = diag_proj(hidden_dim, q_out, spec.q_proj_scale);
        let k_w = diag_proj(hidden_dim, kv_out, 1.0);
        let v_w = diag_proj(hidden_dim, kv_out, 0.5);
        let o_w = diag_proj(q_out, hidden_dim, 0.5);
        tensors.push((
            format!("blk.{l}.attn_q.weight"),
            vec![hidden_dim as u64, q_out as u64],
            wt,
            encode_vals(&q_w, wt),
        ));
        tensors.push((
            format!("blk.{l}.attn_k.weight"),
            vec![hidden_dim as u64, kv_out as u64],
            wt,
            encode_vals(&k_w, wt),
        ));
        tensors.push((
            format!("blk.{l}.attn_v.weight"),
            vec![hidden_dim as u64, kv_out as u64],
            wt,
            encode_vals(&v_w, wt),
        ));
        tensors.push((
            format!("blk.{l}.attn_output.weight"),
            vec![q_out as u64, hidden_dim as u64],
            wt,
            encode_vals(&o_w, wt),
        ));

        let router = spec
            .layer_router_overrides
            .get(&l)
            .cloned()
            .unwrap_or_else(|| {
                let mut r = Vec::with_capacity(hidden_dim * expert_count);
                for e in 0..expert_count {
                    for h in 0..hidden_dim {
                        r.push(
                            (e as f32 + 1.0) * 0.13
                                + ((h % 7) as f32 - 3.0) * 0.02
                                + (l as f32) * 0.05,
                        );
                    }
                }
                r
            });
        tensors.push((
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![hidden_dim as u64, expert_count as u64],
            wt,
            encode_vals(&router, wt),
        ));
        for (suffix, d0, d1, salt) in [
            ("ffn_gate_exps.weight", hidden_dim, ffn_dim, 1.0_f32),
            ("ffn_up_exps.weight", hidden_dim, ffn_dim, 2.0_f32),
            ("ffn_down_exps.weight", ffn_dim, hidden_dim, 3.0_f32),
        ] {
            let override_opt = match suffix {
                "ffn_gate_exps.weight" => spec.layer_expert_gate_overrides.get(&l),
                "ffn_up_exps.weight" => spec.layer_expert_up_overrides.get(&l),
                "ffn_down_exps.weight" => spec.layer_expert_down_overrides.get(&l),
                _ => None,
            };
            let vals = override_opt.cloned().unwrap_or_else(|| {
                let mut v = Vec::with_capacity(d0 * d1 * expert_count);
                for e in 0..expert_count {
                    for j in 0..(d0 * d1) {
                        v.push(
                            (((j + e * 7 + l * 3) % 17) as f32 - 8.0) * 0.01 * salt + weight_salt,
                        );
                    }
                }
                v
            });
            tensors.push((
                format!("blk.{l}.{suffix}"),
                vec![d0 as u64, d1 as u64, expert_count as u64],
                wt,
                encode_vals(&vals, wt),
            ));
        }
        for (suffix, d0, d1) in [
            ("ffn_gate_shexp.weight", hidden_dim, ffn_dim),
            ("ffn_up_shexp.weight", hidden_dim, ffn_dim),
            ("ffn_down_shexp.weight", ffn_dim, hidden_dim),
        ] {
            let vals: Vec<f32> = (0..d0 * d1)
                .map(|i| (((i + l * 5) % 13) as f32 - 6.0) * 0.02)
                .collect();
            tensors.push((
                format!("blk.{l}.{suffix}"),
                vec![d0 as u64, d1 as u64],
                wt,
                encode_vals(&vals, wt),
            ));
        }
        tensors.push((
            format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            vec![hidden_dim as u64],
            GGML_TYPE_F32,
            encode_vals(&vec![0.05_f32; hidden_dim], GGML_TYPE_F32),
        ));
    }

    let mut cur_rel = 0_u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (_, _, _, raw) in &tensors {
        cur_rel = cur_rel.div_ceil(32) * 32;
        offsets.push(cur_rel);
        cur_rel += raw.len() as u64;
    }
    let hdr_specs: Vec<(&str, &[u64], u32, u64)> = tensors
        .iter()
        .zip(offsets.iter())
        .map(|((name, dims, gtype, _), &off)| (name.as_str(), dims.as_slice(), *gtype, off))
        .collect();
    let mut file_bytes = serialize_gguf_v3_header(&kvs, &hdr_specs, 32);
    let mut cur_data = 0_u64;
    for ((_, _, _, raw), &off) in tensors.iter().zip(offsets.iter()) {
        let pad = (off - cur_data) as usize;
        file_bytes.resize(file_bytes.len() + pad, 0);
        file_bytes.extend_from_slice(raw);
        cur_data = off + raw.len() as u64;
    }
    let path = out_dir.join("model.gguf");
    fs::write(&path, file_bytes).unwrap();
    path
}

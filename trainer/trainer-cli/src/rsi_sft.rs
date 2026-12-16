//! TV-04 (real SFT vs micro-regression isolation, exact assistant-only loss masks) and
//! TV-05 (versioned checkpoint save/restore with model/dataset digest guards + TVCKPT16 compat).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static V17_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::{ParamId, TokenId};
use tensvode_engine_sdk::{compute_model_identity_receipt, load_local_model_engine};
use tensvode_loader_manifest::sha2::{hex_lower, sha256};
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_state::MaterializedModelState;
use tensvode_optimizer_adamw::{AdamWConfig, AdamWOptimizer};
use tensvode_optimizer_core::ShardedParamGrad;
use tensvode_optimizer_state::{OptimizerStateSnapshot, ParamMomentState};
use tensvode_trainer_checkpoint::TrainingCheckpoint;
use tensvode_trainer_rng::TrainerRngSuite;

use crate::rsi_data::{PrxTrajectorySample, TrajectoryRole, ingest_prx_trajectory_jsonl};
use crate::shard_schedule::{RemainderPolicy, ShardScheduleState, WorldSizeResumePolicy};

pub const TV_CKPT_V2_MAGIC: &[u8; 8] = b"TVCKPT17";
pub const TV_CKPT_KIND_RESUME: &str = "training_resume_checkpoint";

/// Canonical semantic binding embedded in `TVCKPT17` schema v3 checkpoints so cross-config resume
/// (e.g. `q_proj` -> `o_proj`, layer change, rank/alpha change, algorithm swap, missing param or
/// missing optimizer moment state) ALWAYS fails closed BEFORE writing any output files (`P0-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointSemanticBinding {
    pub algorithm: String,
    pub rank: Option<usize>,
    pub alpha_bits: Option<u32>,
    pub registry_digest: String,
    /// Ordered `(param_id, canonical_name, expected_len)` tuples for every trainable tensor.
    pub params: Vec<(ParamId, String, usize)>,
}

impl CheckpointSemanticBinding {
    #[must_use]
    pub fn canonical_descriptor(&self) -> String {
        let mut out = format!(
            "alg={}|rank={}|alpha={}|reg={}|params=",
            self.algorithm,
            self.rank
                .map_or_else(|| "none".to_string(), |r| r.to_string()),
            self.alpha_bits
                .map_or_else(|| "none".to_string(), |b| format!("{b:08x}")),
            self.registry_digest,
        );
        for (idx, (pid, name, len)) in self.params.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!("{}:{name}:{len}", pid.0));
        }
        out
    }

    #[must_use]
    pub fn descriptor_sha256(&self) -> String {
        hex_lower(&sha256(self.canonical_descriptor().as_bytes()))
    }

    /// Returns a copy of this semantic binding augmented with canonical `TV-23` shard-schedule
    /// identity (`seed`, `dataset_sha256`, `dataset_len`, `world_size`, `shard_policy_version`,
    /// `remainder_policy`) so cross-seed, cross-dataset, cross-policy, or cross-topology resume
    /// ALWAYS fails closed (`TV-23`).
    #[must_use]
    pub fn with_shard_identity(
        mut self,
        seed: u64,
        dataset_sha256: &str,
        dataset_len: usize,
        world_size: usize,
        shard_policy_version: u32,
        remainder_policy: RemainderPolicy,
    ) -> Self {
        self.algorithm = format!(
            "{}:shard_v{shard_policy_version}:ws={world_size}:rem={}:seed={seed}:dlen={dataset_len}:ds={dataset_sha256}",
            self.algorithm,
            remainder_policy.as_str(),
        );
        self
    }

    /// Strictly verifies semantic compatibility between a saved binding and an expected live
    /// binding (`TV-23`), failing closed with `CoreError::Config` on any mismatch.
    pub fn validate_compatibility(&self, expected: &Self) -> CoreResult<()> {
        if self.canonical_descriptor() != expected.canonical_descriptor() {
            return Err(CoreError::Config(
                "checkpoint semantic/shard binding mismatch (algorithm/seed/dataset/policy/targets); refusing resume",
            ));
        }
        Ok(())
    }
}

/// Versioned training resume checkpoint wrapping [`TrainingCheckpoint`] with model/dataset bindings.
#[derive(Clone, Debug, PartialEq)]
pub struct VersionedResumeCheckpoint {
    pub schema_version: u32,
    pub artifact_kind: String,
    pub model_sha256: String,
    pub dataset_sha256: String,
    pub seed: u64,
    pub run_id: String,
    pub inner: TrainingCheckpoint,
}

impl VersionedResumeCheckpoint {
    /// Atomically writes a `TVCKPT17` resume checkpoint to `dst_path` using pure in-memory inner
    /// encoding and a unique same-directory temporary file with `fsync` + parent-dir sync.
    pub fn save_atomic(&self, dst_path: &Path) -> CoreResult<()> {
        self.save_atomic_impl(dst_path, None, None)
    }

    /// Atomically writes a `TVCKPT17` schema v3 resume checkpoint with full semantic config binding
    /// (`algorithm`, ordered `(param_id, canonical_name, shape)`, `rank`, `alpha`, registry digest).
    pub fn save_atomic_with_binding(
        &self,
        dst_path: &Path,
        binding: &CheckpointSemanticBinding,
    ) -> CoreResult<()> {
        self.save_atomic_impl(dst_path, Some(binding), None)
    }

    /// Atomically writes a `TVCKPT17` schema v4 resume checkpoint persisting BOTH the semantic
    /// config binding AND the full `TV-23` [`ShardScheduleState`] (`seed`, `dataset_sha256`,
    /// `dataset_len`, `world_size`, `shard_policy_version`, `remainder_policy`, `epoch`,
    /// `global_cursor`, `in_epoch_cursor`, `step`).
    pub fn save_atomic_with_binding_and_shard(
        &self,
        dst_path: &Path,
        binding: &CheckpointSemanticBinding,
        shard_state: &ShardScheduleState,
    ) -> CoreResult<()> {
        if shard_state.seed != self.seed {
            return Err(CoreError::Config(
                "ShardScheduleState seed disagrees with checkpoint seed",
            ));
        }
        if shard_state.dataset_sha256 != self.dataset_sha256 {
            return Err(CoreError::Config(
                "ShardScheduleState dataset_sha256 disagrees with checkpoint dataset_sha256",
            ));
        }
        if shard_state.epoch != self.inner.epoch
            || shard_state.global_cursor != self.inner.sampler_cursor
            || shard_state.step != self.inner.global_step
        {
            return Err(CoreError::Config(
                "ShardScheduleState epoch/cursor/step disagrees with TrainingCheckpoint header",
            ));
        }
        self.save_atomic_impl(dst_path, Some(binding), Some(shard_state))
    }

    fn save_atomic_impl(
        &self,
        dst_path: &Path,
        binding: Option<&CheckpointSemanticBinding>,
        shard_state: Option<&ShardScheduleState>,
    ) -> CoreResult<()> {
        let inner_bytes = self.inner.encode_bytes();
        let schema_ver = if shard_state.is_some() {
            4_u32
        } else if binding.is_some() {
            3_u32
        } else {
            self.schema_version
        };

        let mut buf = Vec::with_capacity(256 + inner_bytes.len());
        buf.extend_from_slice(TV_CKPT_V2_MAGIC);
        buf.extend_from_slice(&schema_ver.to_le_bytes());
        write_len_str(&mut buf, &self.artifact_kind);
        write_len_str(&mut buf, &self.model_sha256);
        write_len_str(&mut buf, &self.dataset_sha256);
        buf.extend_from_slice(&self.seed.to_le_bytes());
        write_len_str(&mut buf, &self.run_id);
        buf.extend_from_slice(&(inner_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(&inner_bytes);
        if let Some(b) = binding {
            write_len_str(&mut buf, &b.canonical_descriptor());
        }
        if let Some(st) = shard_state {
            write_len_str(&mut buf, &st.encode_tag());
        }
        let checksum = sha256(&buf);
        buf.extend_from_slice(&checksum);

        let seq = V17_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let base_name = dst_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("checkpoint");
        let tmp_name = format!(".{base_name}.{}.{seq}.v17.tmp", std::process::id());
        let tmp = match dst_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
            _ => PathBuf::from(tmp_name),
        };
        {
            let mut file = std::fs::File::create(&tmp).map_err(|e| {
                CoreError::IoError(format!("failed to create {}: {e}", tmp.display()))
            })?;
            file.write_all(&buf).map_err(|e| {
                CoreError::IoError(format!("failed to write {}: {e}", tmp.display()))
            })?;
            file.sync_all().map_err(|e| {
                CoreError::IoError(format!("failed to fsync {}: {e}", tmp.display()))
            })?;
        }
        std::fs::rename(&tmp, dst_path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            CoreError::IoError(format!(
                "failed to rename {} -> {}: {e}",
                tmp.display(),
                dst_path.display()
            ))
        })?;
        #[cfg(unix)]
        if let Some(parent) = dst_path.parent() {
            let dir_path = if parent.as_os_str().is_empty() {
                Path::new(".")
            } else {
                parent
            };
            if let Ok(dir) = std::fs::File::open(dir_path) {
                let _ = dir.sync_all();
            }
        }
        Ok(())
    }

    /// Loads a `TVCKPT17` versioned checkpoint (verifying checksum + optional expected
    /// `model_sha256`/`dataset_sha256`) strictly in memory. Legacy `TVCKPT16` checkpoints carry
    /// no identity binding and are REJECTED whenever any expected identity digest is provided.
    pub fn load_verified(
        path: &Path,
        expected_model_sha: Option<&str>,
        expected_dataset_sha: Option<&str>,
    ) -> CoreResult<Self> {
        let (ckpt, _) = Self::load_verified_impl(
            path,
            expected_model_sha,
            expected_dataset_sha,
            None,
            None,
            false,
        )?;
        Ok(ckpt)
    }

    /// Strictly loads a `TVCKPT17` schema v3+ checkpoint and verifies semantic config binding
    /// (algorithm, ordered parameter names/layers/shapes, rank, alpha, registry digest) plus
    /// complete parameter & optimizer moment state (`P0-2`).
    pub fn load_verified_with_binding(
        path: &Path,
        expected_model_sha: Option<&str>,
        expected_dataset_sha: Option<&str>,
        expected_binding: &CheckpointSemanticBinding,
    ) -> CoreResult<Self> {
        let (ckpt, _) = Self::load_verified_impl(
            path,
            expected_model_sha,
            expected_dataset_sha,
            None,
            Some(expected_binding),
            false,
        )?;
        Ok(ckpt)
    }

    /// Strictly loads a `TVCKPT17` schema v3+ checkpoint and validates exact seed equality
    /// (`CoreError::Config` on seed mismatch) alongside model/dataset digests and semantic
    /// config binding (`TV-23`).
    pub fn load_verified_with_binding_and_seed(
        path: &Path,
        expected_model_sha: Option<&str>,
        expected_dataset_sha: Option<&str>,
        expected_seed: u64,
        expected_binding: &CheckpointSemanticBinding,
    ) -> CoreResult<Self> {
        let (ckpt, _) = Self::load_verified_impl(
            path,
            expected_model_sha,
            expected_dataset_sha,
            Some(expected_seed),
            Some(expected_binding),
            true,
        )?;
        Ok(ckpt)
    }

    /// Strictly loads a `TVCKPT17` schema v4 checkpoint, verifying model/dataset digests, seed,
    /// semantic config binding, AND full `TV-23` [`ShardScheduleState`] compatibility
    /// (`seed`, `dataset_sha256`, `dataset_len`, `world_size`, `shard_policy_version`,
    /// `remainder_policy`, `epoch`, `global_cursor`, `in_epoch_cursor`, `step`).
    /// Fails closed with `CoreError::Config` on ANY resume-compatibility mismatch!
    #[allow(clippy::too_many_arguments)]
    pub fn load_verified_with_binding_and_shard(
        path: &Path,
        expected_model_sha: Option<&str>,
        expected_dataset_sha: Option<&str>,
        expected_seed: u64,
        expected_binding: &CheckpointSemanticBinding,
        dataset_len: usize,
        live_world_size: usize,
        expected_remainder_policy: Option<RemainderPolicy>,
        world_size_policy: WorldSizeResumePolicy,
    ) -> CoreResult<(Self, ShardScheduleState)> {
        let (ckpt, shard_tag_opt) = Self::load_verified_impl(
            path,
            expected_model_sha,
            expected_dataset_sha,
            Some(expected_seed),
            None,
            true,
        )?;
        let Some(shard_tag) = shard_tag_opt else {
            return Err(CoreError::Config(
                "checkpoint lacks persisted TV-23 shard schedule state (schema v4 required); refusing resume",
            ));
        };
        let saved_shard = ShardScheduleState::decode_tag(&shard_tag)?;
        if saved_shard.seed != ckpt.seed
            || saved_shard.dataset_sha256 != ckpt.dataset_sha256
            || saved_shard.epoch != ckpt.inner.epoch
            || saved_shard.global_cursor != ckpt.inner.sampler_cursor
            || saved_shard.step != ckpt.inner.global_step
        {
            return Err(CoreError::Config(
                "checkpoint ShardScheduleState header disagrees with TrainingCheckpoint metadata; refusing resume",
            ));
        }
        let exp_ds = expected_dataset_sha
            .filter(|s| !s.is_empty())
            .unwrap_or(&ckpt.dataset_sha256);
        saved_shard.validate_compatibility(
            dataset_len,
            live_world_size,
            expected_seed,
            exp_ds,
            expected_remainder_policy,
            world_size_policy,
        )?;
        let (verified_ckpt, _) = Self::load_verified_impl(
            path,
            expected_model_sha,
            expected_dataset_sha,
            Some(expected_seed),
            Some(expected_binding),
            true,
        )?;
        Ok((verified_ckpt, saved_shard))
    }

    fn load_verified_impl(
        path: &Path,
        expected_model_sha: Option<&str>,
        expected_dataset_sha: Option<&str>,
        expected_seed: Option<u64>,
        expected_binding: Option<&CheckpointSemanticBinding>,
        strict_config_err: bool,
    ) -> CoreResult<(Self, Option<String>)> {
        let raw = std::fs::read(path).map_err(|e| {
            CoreError::IoError(format!("failed to read checkpoint {}: {e}", path.display()))
        })?;
        if raw.len() >= 8 && &raw[..8] == b"TVCKPT16" {
            if expected_model_sha.is_some()
                || expected_dataset_sha.is_some()
                || expected_seed.is_some()
                || expected_binding.is_some()
            {
                return Err(CoreError::ArtifactVerify(
                    "legacy TVCKPT16 checkpoint lacks model/dataset/config identity binding; refusing strict resume",
                ));
            }
            let inner = TrainingCheckpoint::decode_bytes(&raw)?;
            return Ok((
                Self {
                    schema_version: 1,
                    artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
                    model_sha256: String::new(),
                    dataset_sha256: String::new(),
                    seed: 0,
                    run_id: String::new(),
                    inner,
                },
                None,
            ));
        }
        if raw.len() < 48 || &raw[..8] != TV_CKPT_V2_MAGIC {
            return Err(CoreError::ArtifactCorrupted(
                "invalid or truncated TVCKPT17 checkpoint header",
            ));
        }
        let body_end = raw.len() - 32;
        let expected_sum = sha256(&raw[..body_end]);
        if raw[body_end..] != expected_sum {
            return Err(CoreError::ArtifactCorrupted(
                "TVCKPT17 checkpoint SHA-256 integrity check failed",
            ));
        }
        let body = &raw[..body_end];
        let mut pos = 8_usize;
        let schema_version = read_u32(body, &mut pos)?;
        let artifact_kind = read_len_str(body, &mut pos)?;
        if artifact_kind != TV_CKPT_KIND_RESUME {
            return Err(CoreError::ArtifactVerify(
                "file is not a training_resume_checkpoint",
            ));
        }
        let model_sha256 = read_len_str(body, &mut pos)?;
        let dataset_sha256 = read_len_str(body, &mut pos)?;
        let seed = read_u64(body, &mut pos)?;
        let run_id = read_len_str(body, &mut pos)?;
        let inner_len = read_u64(body, &mut pos)? as usize;
        let inner_end = pos
            .checked_add(inner_len)
            .ok_or(CoreError::ArtifactCorrupted(
                "truncated TVCKPT17 inner payload",
            ))?;
        if inner_end > body.len() {
            return Err(CoreError::ArtifactCorrupted(
                "truncated TVCKPT17 inner payload",
            ));
        }
        let inner_slice = &body[pos..inner_end];
        pos = inner_end;

        let (stored_descriptor, stored_shard_tag) = if schema_version >= 4 {
            let desc = read_len_str(body, &mut pos)?;
            let shard_tag = read_len_str(body, &mut pos)?;
            if pos != body.len() {
                return Err(CoreError::ArtifactCorrupted(
                    "trailing bytes after TVCKPT17 v4 shard schedule tag",
                ));
            }
            (Some(desc), Some(shard_tag))
        } else if schema_version == 3 {
            let desc = read_len_str(body, &mut pos)?;
            if pos != body.len() {
                return Err(CoreError::ArtifactCorrupted(
                    "trailing bytes after TVCKPT17 v3 semantic descriptor",
                ));
            }
            (Some(desc), None)
        } else {
            if pos != body.len() {
                return Err(CoreError::ArtifactCorrupted(
                    "truncated TVCKPT17 inner payload",
                ));
            }
            (None, None)
        };

        if let Some(exp_m) = expected_model_sha {
            if !exp_m.is_empty() && model_sha256 != exp_m {
                return Err(CoreError::ArtifactVerify(
                    "checkpoint model_sha256 mismatch; refusing resume",
                ));
            }
        }
        if let Some(exp_d) = expected_dataset_sha {
            if !exp_d.is_empty() && dataset_sha256 != exp_d {
                return Err(if strict_config_err {
                    CoreError::Config("checkpoint dataset_sha256 mismatch; refusing resume")
                } else {
                    CoreError::ArtifactVerify("checkpoint dataset_sha256 mismatch; refusing resume")
                });
            }
        }
        if let Some(exp_seed) = expected_seed {
            if seed != exp_seed {
                return Err(CoreError::Config(
                    "checkpoint seed differs from live seed; refusing resume",
                ));
            }
        }
        let inner = TrainingCheckpoint::decode_bytes(inner_slice)?;

        if let Some(exp_b) = expected_binding {
            let Some(actual_desc) = stored_descriptor.as_deref() else {
                return Err(CoreError::ArtifactVerify(
                    "checkpoint lacks v3 semantic config binding (algorithm/targets/rank/alpha); refusing cross-config resume",
                ));
            };
            let exp_desc = exp_b.canonical_descriptor();
            if actual_desc != exp_desc {
                return Err(if strict_config_err {
                    CoreError::Config(
                        "checkpoint semantic config mismatch (algorithm/seed/dataset/policy/target/layer/shape/rank/alpha/registry); refusing cross-config resume",
                    )
                } else {
                    CoreError::ArtifactVerify(
                        "checkpoint semantic config mismatch (algorithm/target/layer/shape/rank/alpha/registry); refusing cross-config resume",
                    )
                });
            }
            if inner.master_weights.len() != exp_b.params.len() {
                return Err(CoreError::ArtifactVerify(
                    "checkpoint parameter count mismatch; refusing resume",
                ));
            }
            for (pid, _name, exp_len) in &exp_b.params {
                let Some(w) = inner.master_weights.get(pid) else {
                    return Err(CoreError::ArtifactVerify(
                        "checkpoint missing expected parameter tensor; refusing resume",
                    ));
                };
                if w.len() != *exp_len {
                    return Err(CoreError::ArtifactVerify(
                        "checkpoint parameter tensor length mismatch; refusing resume",
                    ));
                }
                if inner.global_step > 0 && inner.optimizer.step_count > 0 {
                    let Some(mom) = inner.optimizer.moments.get(pid) else {
                        return Err(CoreError::ArtifactVerify(
                            "checkpoint missing optimizer moment state for trainable parameter; refusing resume",
                        ));
                    };
                    if mom.exp_avg.len() != *exp_len || mom.exp_avg_sq.len() != *exp_len {
                        return Err(CoreError::ArtifactVerify(
                            "checkpoint optimizer moment length mismatch; refusing resume",
                        ));
                    }
                }
            }
        }

        Ok((
            Self {
                schema_version,
                artifact_kind,
                model_sha256,
                dataset_sha256,
                seed,
                run_id,
                inner,
            },
            stored_shard_tag,
        ))
    }
}

/// Tokenized PRX trajectory with exact per-token assistant-only supervision mask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedSftSample {
    pub sample_id: String,
    pub input_ids: Vec<u32>,
    pub target_ids: Vec<Option<usize>>,
    pub supervised_tokens: usize,
    pub truncated: bool,
    pub truncated_tokens: usize,
}

/// Renders one PRX trajectory into token IDs and builds an exact causal assistant-only loss mask:
/// `system`, `user`, `tool`, and role-header tokens ALWAYS receive `None` target; ONLY assistant
/// content / tool-call payload tokens receive `Some(next_token_id)`.
pub fn build_prx_assistant_sft_mask(
    sample: &PrxTrajectorySample,
    encode_text: &dyn Fn(&str) -> CoreResult<Vec<u32>>,
    max_seq_len: usize,
) -> CoreResult<MaskedSftSample> {
    if max_seq_len < 2 {
        return Err(CoreError::Config("max_seq_len must be >= 2"));
    }
    let mut full_tokens: Vec<u32> = Vec::new();
    let mut is_assistant_payload: Vec<bool> = Vec::new();

    for msg in &sample.messages {
        let header = match msg.role {
            TrajectoryRole::System => "<|im_start|>system\n",
            TrajectoryRole::User => "<|im_start|>user\n",
            TrajectoryRole::Assistant => "<|im_start|>assistant\n",
            TrajectoryRole::Tool => "<|im_start|>tool\n",
        };
        let hdr_toks = encode_text(header)?;
        full_tokens.extend_from_slice(&hdr_toks);
        is_assistant_payload.extend(std::iter::repeat_n(false, hdr_toks.len()));

        let mut payload = msg.content.clone();
        if msg.role == TrajectoryRole::Assistant && !msg.tool_calls.is_empty() {
            for tc in &msg.tool_calls {
                if !payload.is_empty() {
                    payload.push('\n');
                }
                payload.push_str(&format!(
                    "<tool_call>{{\"name\":\"{}\",\"arguments\":{}}}</tool_call>",
                    tc.name, tc.arguments
                ));
            }
        }
        let body_toks = encode_text(&payload)?;
        let supervise = msg.role == TrajectoryRole::Assistant;
        full_tokens.extend_from_slice(&body_toks);
        is_assistant_payload.extend(std::iter::repeat_n(supervise, body_toks.len()));

        let end_toks = encode_text("<|im_end|>\n")?;
        full_tokens.extend_from_slice(&end_toks);
        is_assistant_payload.extend(std::iter::repeat_n(false, end_toks.len()));
    }

    let orig_len = full_tokens.len();
    let truncated = orig_len > max_seq_len;
    let truncated_tokens = orig_len.saturating_sub(max_seq_len);
    if truncated {
        full_tokens.truncate(max_seq_len);
        is_assistant_payload.truncate(max_seq_len);
    }

    if full_tokens.len() < 2 {
        return Ok(MaskedSftSample {
            sample_id: sample.sample_id.clone(),
            input_ids: full_tokens,
            target_ids: Vec::new(),
            supervised_tokens: 0,
            truncated,
            truncated_tokens,
        });
    }

    let input_ids = full_tokens[..full_tokens.len() - 1].to_vec();
    let mut target_ids = Vec::with_capacity(input_ids.len());
    let mut supervised_tokens = 0_usize;
    for pos in 0..input_ids.len() {
        if is_assistant_payload[pos + 1] {
            target_ids.push(Some(full_tokens[pos + 1] as usize));
            supervised_tokens += 1;
        } else {
            target_ids.push(None);
        }
    }

    Ok(MaskedSftSample {
        sample_id: sample.sample_id.clone(),
        input_ids,
        target_ids,
        supervised_tokens,
        truncated,
        truncated_tokens,
    })
}

/// Configuration for real-model SFT (`tv-train sft --model <hf-dir> --dataset <prx.jsonl> ...`).
#[derive(Clone, Debug)]
pub struct RealSftConfig {
    pub steps: usize,
    pub max_seq_len: usize,
    pub lr: f64,
    pub seed: u64,
    pub run_id: String,
}

#[derive(Clone, Debug)]
pub struct RealSftReport {
    pub model_id: String,
    pub base_sha256: String,
    pub dataset_sha256: String,
    pub accepted_samples: usize,
    pub quarantined_samples: usize,
    pub rejected_samples: usize,
    pub truncated_samples: usize,
    pub truncated_tokens: usize,
    pub zero_supervised_skipped: usize,
    pub total_supervised_tokens: usize,
    pub steps_executed: usize,
    pub global_step: u64,
    pub sampler_cursor: usize,
    pub loss_start: f64,
    pub loss_end: f64,
    pub param_l2_delta: f64,
}

/// Executes real-model SFT on a HuggingFace safetensors model (`SmolLM2-135M`, `Qwen2.5-0.5B`, etc.):
/// loads real architecture/weights/tokenizer, masks non-assistant tokens strictly out of loss,
/// updates real `lm_head` parameters via AdamW with exact cross-entropy gradients, and supports
/// deterministic `TVCKPT17` checkpoint save/resume.
pub fn run_real_model_sft(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    cfg: &RealSftConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<RealSftReport> {
    if cfg.steps == 0 {
        return Err(CoreError::Config("real SFT --steps must be >= 1"));
    }
    let raw_jsonl = std::fs::read_to_string(dataset_path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read dataset {}: {e}",
            dataset_path.display()
        ))
    })?;
    let ingest = ingest_prx_trajectory_jsonl(&raw_jsonl, manifest_path, true)?;
    ingest.require_trainable()?;

    let model_id = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hf-model")
        .to_string();
    let receipt = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-sft",
        None,
        Some(&cfg.run_id),
    )?;

    let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
    let encode_fn = |text: &str| -> CoreResult<Vec<u32>> {
        let enc = tokenizer.encode_bytes(text.as_bytes(), None)?;
        Ok(enc.tokens.into_iter().map(|t| t.0).collect())
    };

    let mut masked_batches = Vec::new();
    let mut truncated_samples = 0_usize;
    let mut truncated_tokens = 0_usize;
    let mut zero_supervised_skipped = 0_usize;
    let mut total_supervised_tokens = 0_usize;
    for sample in &ingest.accepted {
        let m = build_prx_assistant_sft_mask(sample, &encode_fn, cfg.max_seq_len)?;
        if m.truncated {
            truncated_samples += 1;
            truncated_tokens += m.truncated_tokens;
        }
        if m.supervised_tokens == 0 {
            zero_supervised_skipped += 1;
            continue;
        }
        total_supervised_tokens += m.supervised_tokens;
        masked_batches.push(m);
    }
    if masked_batches.is_empty() {
        return Err(CoreError::Config(
            "all accepted samples produced zero supervised assistant tokens",
        ));
    }

    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    let hidden_dim = model.config.hidden_dim;
    let vocab_size = model.config.vocab_size;

    // Precompute real transformer causal hidden states for every masked sample using the real model.
    let cached_hiddens = compute_backbone_hiddens(model, &masked_batches)?;

    // Optimize real `lm_head` weights (`[hidden_dim, vocab_size]`) via AdamW.
    let initial_lm = model.heads.lm_head.weight.clone();
    let mut lm_weight = initial_lm.clone();
    let mut optimizer = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });
    let mut rng = TrainerRngSuite::new(cfg.seed, 0);
    let mut global_step = 0_u64;
    let mut sampler_cursor = 0_usize;

    if let Some(ckpt_path) = resume_ckpt {
        let loaded = VersionedResumeCheckpoint::load_verified(
            ckpt_path,
            Some(&receipt.base_sha256),
            Some(&ingest.dataset_sha256),
        )?;
        if loaded.schema_version >= 2 && loaded.seed != cfg.seed {
            return Err(CoreError::Config(
                "resume checkpoint seed differs from live --seed; refusing resume",
            ));
        }
        let Some(restored_w) = loaded.inner.master_weights.get(&ParamId(0)) else {
            return Err(CoreError::ArtifactCorrupted(
                "resume checkpoint missing ParamId(0) lm_head weights",
            ));
        };
        if restored_w.len() != lm_weight.len() {
            return Err(CoreError::ArtifactCorrupted(
                "resume checkpoint lm_head shape mismatch",
            ));
        }
        lm_weight.clone_from(restored_w);
        global_step = loaded.inner.global_step;
        sampler_cursor = loaded.inner.sampler_cursor;
        rng = loaded.inner.restore_rng();
        optimizer.step_t = loaded.inner.optimizer.step_count;
        if let Some(mom) = loaded.inner.optimizer.moments.get(&ParamId(0)) {
            optimizer.states.insert(
                ParamId(0),
                tensvode_optimizer_adamw::AdamWMoments {
                    m: mom.exp_avg.clone(),
                    v: mom.exp_avg_sq.clone(),
                },
            );
        }
    }

    let mut loss_start = 0.0_f64;
    let mut loss_end = 0.0_f64;
    let mut steps_executed = 0_usize;

    while (global_step as usize) < cfg.steps {
        let batch_idx = sampler_cursor % masked_batches.len();
        sampler_cursor += 1;
        let sample = &masked_batches[batch_idx];
        let hidden = &cached_hiddens[batch_idx];

        let (step_loss, grad_w) = lm_head_masked_ce_loss_and_grad(
            hidden,
            &lm_weight,
            &sample.target_ids,
            hidden_dim,
            vocab_size,
        )?;
        let mut pg = [ShardedParamGrad {
            param_id: ParamId(0),
            shard_groups: 0,
            weight_decay: false,
            master_weights: std::mem::take(&mut lm_weight),
            grads: grad_w,
        }];
        optimizer.step(&mut pg, cfg.lr)?;
        lm_weight = std::mem::take(&mut pg[0].master_weights);
        global_step += 1;
        steps_executed += 1;
        if steps_executed == 1 {
            loss_start = step_loss;
        }
        loss_end = step_loss;
    }

    let param_l2_delta = l2_diff(&initial_lm, &lm_weight);

    if let Some(dst) = save_ckpt {
        let mut weights_map = BTreeMap::new();
        weights_map.insert(ParamId(0), lm_weight);
        let mut moments = BTreeMap::new();
        if let Some(m) = optimizer.states.get(&ParamId(0)) {
            moments.insert(
                ParamId(0),
                ParamMomentState {
                    exp_avg: m.m.clone(),
                    exp_avg_sq: m.v.clone(),
                },
            );
        }
        let ckpt = VersionedResumeCheckpoint {
            schema_version: 2,
            artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
            model_sha256: receipt.base_sha256.clone(),
            dataset_sha256: ingest.dataset_sha256.clone(),
            seed: cfg.seed,
            run_id: cfg.run_id.clone(),
            inner: TrainingCheckpoint {
                global_step,
                epoch: 0,
                sampler_cursor,
                loss_scaler_scale: 1.0,
                loss_scaler_consecutive_finite: global_step,
                rng_states: TrainingCheckpoint::capture_rng(&rng),
                master_weights: weights_map,
                optimizer: OptimizerStateSnapshot {
                    step_count: optimizer.step_t,
                    moments,
                },
            },
        };
        ckpt.save_atomic(dst)?;
    }

    Ok(RealSftReport {
        model_id,
        base_sha256: receipt.base_sha256,
        dataset_sha256: ingest.dataset_sha256,
        accepted_samples: ingest.accepted.len(),
        quarantined_samples: ingest.quarantined.len(),
        rejected_samples: ingest.rejected.len(),
        truncated_samples,
        truncated_tokens,
        zero_supervised_skipped,
        total_supervised_tokens,
        steps_executed,
        global_step,
        sampler_cursor,
        loss_start,
        loss_end,
        param_l2_delta,
    })
}

/// Computes causal final hidden states for every masked sample through the frozen real transformer.
pub fn compute_backbone_hiddens(
    model: &HybridSecurityModel,
    samples: &[MaskedSftSample],
) -> CoreResult<Vec<Vec<f32>>> {
    let backend: Box<dyn ComputeBackend> = {
        #[cfg(feature = "cpu")]
        {
            Box::new(tensvode_cpu_core::CpuBackend::new(4))
        }
        #[cfg(not(feature = "cpu"))]
        {
            Box::new(tensvode_engine_sdk::PortableScalarBackend::new())
        }
    };
    let mut ctx = ExecutionContext::eager();
    let empty_state = MaterializedModelState::empty(
        model.gqa_blocks.len(),
        model.recurrent_blocks.len(),
        model.config.hidden_dim,
    );
    let mut out = Vec::with_capacity(samples.len());
    for s in samples {
        let toks: Vec<TokenId> = s.input_ids.iter().map(|&id| TokenId(id)).collect();
        let fwd =
            model.forward_causal_staged(&toks, &empty_state, None, backend.as_ref(), &mut ctx)?;
        out.push(fwd.final_hidden);
    }
    Ok(out)
}

/// Computes exact masked cross-entropy loss and analytical `dW` (`[hidden_dim, vocab_size]`)
/// ONLY on positions where `target_ids[t] == Some(y)`.
fn lm_head_masked_ce_loss_and_grad(
    hidden: &[f32],
    lm_weight: &[f32],
    target_ids: &[Option<usize>],
    hidden_dim: usize,
    vocab_size: usize,
) -> CoreResult<(f64, Vec<f32>)> {
    let sup_count = target_ids.iter().filter(|t| t.is_some()).count();
    if sup_count == 0 {
        return Err(CoreError::Config("zero supervised positions in batch"));
    }
    let inv_sup = 1.0_f64 / (sup_count as f64);
    let mut grad_w = vec![0.0_f32; hidden_dim * vocab_size];
    let mut total_loss = 0.0_f64;
    let mut logits = vec![0.0_f64; vocab_size];

    for (t, tgt_opt) in target_ids.iter().enumerate() {
        let Some(tgt) = *tgt_opt else {
            continue;
        };
        if tgt >= vocab_size {
            return Err(CoreError::InvalidLayout("target token id >= vocab_size"));
        }
        let h_row = &hidden[t * hidden_dim..(t + 1) * hidden_dim];
        logits.fill(0.0);
        for (i, &hi) in h_row.iter().enumerate() {
            let hf = f64::from(hi);
            let w_row = &lm_weight[i * vocab_size..(i + 1) * vocab_size];
            for (l, &w) in logits.iter_mut().zip(w_row.iter()) {
                *l += hf * f64::from(w);
            }
        }
        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let z_tgt = logits[tgt];
        let mut sum_exp = 0.0_f64;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            sum_exp += *l;
        }
        // Exact numerically stable logsumexp cross-entropy (no artificial probability floor).
        let log_z = max_l + sum_exp.ln();
        total_loss += log_z - z_tgt;

        // d_logits = (softmax - one_hot(tgt)) / sup_count
        let inv_sum = 1.0 / sum_exp;
        for (v, p) in logits.iter_mut().enumerate() {
            let mut d = *p * inv_sum;
            if v == tgt {
                d -= 1.0;
            }
            *p = d * inv_sup;
        }
        for (i, &hi) in h_row.iter().enumerate() {
            let hf = f64::from(hi);
            let g_row = &mut grad_w[i * vocab_size..(i + 1) * vocab_size];
            for (g, &dl) in g_row.iter_mut().zip(logits.iter()) {
                *g += (hf * dl) as f32;
            }
        }
    }

    Ok((total_loss * inv_sup, grad_w))
}

#[must_use]
pub fn l2_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

pub fn weights_sha256_hex(w: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(w.len() * 4);
    for &v in w {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    hex_lower(&sha256(&bytes))
}

fn write_len_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn read_u32(b: &[u8], pos: &mut usize) -> CoreResult<u32> {
    let slice = b
        .get(*pos..*pos + 4)
        .ok_or(CoreError::ArtifactCorrupted("truncated u32 in TVCKPT17"))?;
    *pos += 4;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64(b: &[u8], pos: &mut usize) -> CoreResult<u64> {
    let slice = b
        .get(*pos..*pos + 8)
        .ok_or(CoreError::ArtifactCorrupted("truncated u64 in TVCKPT17"))?;
    *pos += 8;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_len_str(b: &[u8], pos: &mut usize) -> CoreResult<String> {
    let len = read_u32(b, pos)? as usize;
    let slice = b
        .get(*pos..*pos + len)
        .ok_or(CoreError::ArtifactCorrupted("truncated string in TVCKPT17"))?;
    *pos += len;
    String::from_utf8(slice.to_vec())
        .map_err(|_| CoreError::ArtifactCorrupted("non-UTF8 string in TVCKPT17"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::shard_schedule::{GlobalShardSchedule, SHARD_POLICY_VERSION};

    #[test]
    fn t_tv23_v4_checkpoint_persists_and_validates_seed_dataset_policy_epoch_cursor() {
        let dir = std::env::temp_dir().join(format!(
            "tv23_sft_ckpt_v4_{}_{}",
            std::process::id(),
            V17_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let ckpt_path = dir.join("lora_ddp_step1.v17");

        let ds_sha = "ds";
        let model_sha = "m".repeat(64);
        let mut sched =
            GlobalShardSchedule::new(5, 2, 42, ds_sha, RemainderPolicy::PadMasked).unwrap();
        let step0 = sched.next_step_assignments().unwrap();
        assert_eq!(step0, vec![Some(1), Some(3)]);
        let saved_st = sched.state().clone();
        let expected_rest = vec![
            sched.next_step_assignments().unwrap(),
            sched.next_step_assignments().unwrap(),
        ];

        let base_binding = CheckpointSemanticBinding {
            algorithm: "lora-multi-v2".to_string(),
            rank: Some(4),
            alpha_bits: Some(8.0_f32.to_bits()),
            registry_digest: "r".repeat(64),
            params: vec![(ParamId(1), "gqa_blocks.0.o_proj.lora_a".to_string(), 4)],
        };
        let binding_42 = base_binding.clone().with_shard_identity(
            42,
            ds_sha,
            5,
            2,
            SHARD_POLICY_VERSION,
            RemainderPolicy::PadMasked,
        );
        let binding_43 = base_binding.clone().with_shard_identity(
            43,
            ds_sha,
            5,
            2,
            SHARD_POLICY_VERSION,
            RemainderPolicy::PadMasked,
        );
        assert!(matches!(
            binding_42.validate_compatibility(&binding_43),
            Err(CoreError::Config(_))
        ));

        let mut weights = BTreeMap::new();
        weights.insert(ParamId(1), vec![0.1, 0.2, 0.3, 0.4]);
        let mut moments = BTreeMap::new();
        moments.insert(
            ParamId(1),
            ParamMomentState {
                exp_avg: vec![0.01; 4],
                exp_avg_sq: vec![0.001; 4],
            },
        );
        let ckpt = VersionedResumeCheckpoint {
            schema_version: 4,
            artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
            model_sha256: model_sha.clone(),
            dataset_sha256: ds_sha.to_string(),
            seed: 42,
            run_id: "tv23-test".to_string(),
            inner: TrainingCheckpoint {
                global_step: saved_st.step,
                epoch: saved_st.epoch,
                sampler_cursor: saved_st.global_cursor,
                loss_scaler_scale: 1.0,
                loss_scaler_consecutive_finite: 1,
                rng_states: [1, 2, 3, 4],
                master_weights: weights,
                optimizer: OptimizerStateSnapshot {
                    step_count: 1,
                    moments,
                },
            },
        };
        ckpt.save_atomic_with_binding_and_shard(&ckpt_path, &binding_42, &saved_st)
            .unwrap();

        // Resuming with seed=43 MUST fail closed with CoreError::Config!
        let err_seed = VersionedResumeCheckpoint::load_verified_with_binding_and_shard(
            &ckpt_path,
            Some(&model_sha),
            Some(ds_sha),
            43,
            &binding_43,
            5,
            2,
            Some(RemainderPolicy::PadMasked),
            WorldSizeResumePolicy::FailClosed,
        )
        .unwrap_err();
        assert!(matches!(err_seed, CoreError::Config(_)), "got {err_seed:?}");

        // Resuming with mismatched dataset MUST fail closed with CoreError::Config!
        let err_ds = VersionedResumeCheckpoint::load_verified_with_binding_and_shard(
            &ckpt_path,
            Some(&model_sha),
            Some("ds-other"),
            42,
            &binding_42,
            5,
            2,
            Some(RemainderPolicy::PadMasked),
            WorldSizeResumePolicy::FailClosed,
        )
        .unwrap_err();
        assert!(matches!(err_ds, CoreError::Config(_)), "got {err_ds:?}");

        // Resuming with mismatched remainder policy MUST fail closed with CoreError::Config!
        let err_rem = VersionedResumeCheckpoint::load_verified_with_binding_and_shard(
            &ckpt_path,
            Some(&model_sha),
            Some(ds_sha),
            42,
            &binding_42,
            5,
            2,
            Some(RemainderPolicy::WeightedCycle),
            WorldSizeResumePolicy::FailClosed,
        )
        .unwrap_err();
        assert!(matches!(err_rem, CoreError::Config(_)), "got {err_rem:?}");

        // Resuming with mismatched world_size under FailClosed MUST fail closed with CoreError::Config!
        let err_ws = VersionedResumeCheckpoint::load_verified_with_binding_and_shard(
            &ckpt_path,
            Some(&model_sha),
            Some(ds_sha),
            42,
            &binding_42,
            5,
            4,
            Some(RemainderPolicy::PadMasked),
            WorldSizeResumePolicy::FailClosed,
        )
        .unwrap_err();
        assert!(matches!(err_ws, CoreError::Config(_)), "got {err_ws:?}");

        // Matching seed=42 resume succeeds and produces exact remaining sequence [2, 4, 0]!
        let (loaded, restored_st) =
            VersionedResumeCheckpoint::load_verified_with_binding_and_shard(
                &ckpt_path,
                Some(&model_sha),
                Some(ds_sha),
                42,
                &binding_42,
                5,
                2,
                Some(RemainderPolicy::PadMasked),
                WorldSizeResumePolicy::FailClosed,
            )
            .unwrap();
        assert_eq!(loaded.seed, 42);
        assert_eq!(restored_st, saved_st);
        let mut resumed_sched = GlobalShardSchedule::resume_from_state_strict(
            5,
            2,
            42,
            ds_sha,
            RemainderPolicy::PadMasked,
            &restored_st,
            WorldSizeResumePolicy::FailClosed,
        )
        .unwrap();
        let resumed_rest = vec![
            resumed_sched.next_step_assignments().unwrap(),
            resumed_sched.next_step_assignments().unwrap(),
        ];
        assert_eq!(resumed_rest, expected_rest);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn t_tv23_cli_resume_rejects_changed_seed_fail_closed() {
        let dir = std::env::temp_dir().join(format!(
            "tv23_cli_seed_resume_{}_{}",
            std::process::id(),
            V17_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let ds = dir.join("train.jsonl");
        let content = concat!(
            "{\"sample_id\":1,\"event_group_id\":\"g1\",\"timestamp\":1710000001,\"label\":1,\"payload\":\"ALERT sshd failed root login\"}\n",
            "{\"sample_id\":2,\"event_group_id\":\"g2\",\"timestamp\":1710000002,\"label\":2,\"payload\":\"ALERT waf sqli union select\"}\n",
            "{\"sample_id\":3,\"event_group_id\":\"g3\",\"timestamp\":1710000003,\"label\":0,\"payload\":\"INFO systemd ok\"}\n"
        );
        std::fs::write(&ds, content).unwrap();
        let ckpt = dir.join("seed42.v17");
        let ds_str = ds.to_string_lossy().to_string();
        let ck_str = ckpt.to_string_lossy().to_string();

        crate::execute_tv_train_args(&[
            "tv-train".into(),
            "train".into(),
            "--dataset".into(),
            ds_str.clone(),
            "--steps".into(),
            "2".into(),
            "--seed".into(),
            "42".into(),
            "--save-ckpt".into(),
            ck_str.clone(),
        ])
        .unwrap();

        let err = crate::execute_tv_train_args(&[
            "tv-train".into(),
            "train".into(),
            "--dataset".into(),
            ds_str.clone(),
            "--steps".into(),
            "4".into(),
            "--seed".into(),
            "43".into(),
            "--resume-ckpt".into(),
            ck_str.clone(),
        ])
        .unwrap_err();
        assert!(
            matches!(err, CoreError::Config(_)),
            "changing --seed 42 -> 43 on resume must fail closed with CoreError::Config, got {err:?}"
        );

        let ok_res = crate::execute_tv_train_args(&[
            "tv-train".into(),
            "train".into(),
            "--dataset".into(),
            ds_str,
            "--steps".into(),
            "4".into(),
            "--seed".into(),
            "42".into(),
            "--resume-ckpt".into(),
            ck_str,
        ]);
        assert!(
            ok_res.is_ok(),
            "matching --seed 42 resume must succeed: {ok_res:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! Split metadata inspection vs strict real artifact binding (`A1.02`, `F01`, `S04`).
//!
//! Strictly separates:
//! - `inspect_artifact_strict`: truthful metadata-only or shard-header inspection that records
//!   exact [`ArtifactReadiness`] (`MetadataOnly` vs `TensorsBound` vs `Executable` vs `Validated`)
//!   and preserves `declared_context_len: Option<usize>` separately from `runtime_context_budget`
//!   (1M baseline = `1_048_576`).
//! - `bind_artifact_strict`: full multi-shard enumeration, streaming SHA-256 over EVERY shard,
//!   checked byte-span verification (`checked_add` / `checked_mul`, zero overlaps, zero truncation),
//!   real tokenizer and chat-template SHA-256 verification (zero constant-string or truncated-hex
//!   fallbacks), and required-weight completeness checks before permitting execution.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use tensvode_backend_core::DType;
use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_loader_gguf::{ShardedGgufReader, ggml_tensor_byte_len, ggml_type_block_spec};
use tensvode_loader_manifest::sha2::{Sha256Stream, hex_lower, sha256_file};
use tensvode_model_ir::{
    ArtifactIndex, ArtifactTensorInfo, ComposeFamilyId, DEFAULT_CONTEXT_BASELINE_1M,
    WeightByteBinding, ct_eq, sha256_hex,
};

use crate::artifact_tvqpack_binder::{
    bind_tvqpack_strict, check_ambiguous_artifact_dir, inspect_tvqpack_strict,
};
use crate::qwen4_expert_pool::ggml_type_name;

/// Authoritative artifact readiness lattice separating metadata-only configs from bound/executable
/// weight artifacts (`A1.02`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArtifactReadiness {
    /// Only configuration/metadata exists (or shards are missing/incomplete); MUST NOT execute.
    MetadataOnly,
    /// All shards and logical parameters are byte-bound and verified, but runtime family is opaque
    /// or inspect-only.
    TensorsBound,
    /// All shards, byte spans, required weights, and tokenizer are verified for an executable family.
    Executable,
    /// Passed runtime/numerical validation in addition to strict binding.
    Validated,
}

impl ArtifactReadiness {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MetadataOnly => "MetadataOnly",
            Self::TensorsBound => "TensorsBound",
            Self::Executable => "Executable",
            Self::Validated => "Validated",
        }
    }

    #[must_use]
    pub const fn is_executable(self) -> bool {
        matches!(self, Self::Executable | Self::Validated)
    }
}

/// Verified per-shard digest and tensor count record across EVERY shard of an artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundShardInfo {
    pub shard_idx: usize,
    pub relative_name: String,
    pub path: PathBuf,
    pub byte_len: u64,
    pub sha256_hex: String,
    pub tensor_count: usize,
}

/// Exact verified physical byte span of a single logical parameter tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundTensorRecord {
    pub name: String,
    pub shard_idx: usize,
    pub shard_path: PathBuf,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub dtype: DType,
    pub layout_id: String,
    pub dims: Vec<usize>,
    pub content_sha256: String,
}

impl BoundTensorRecord {
    /// Converts this record into a `tensvode_model_ir::WeightByteBinding` for v2 semantic digests.
    #[must_use]
    pub fn to_weight_byte_binding(&self) -> WeightByteBinding {
        let shard_id = self
            .shard_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("shard")
            .to_string();
        WeightByteBinding {
            param_id: self.name.clone(),
            shard_id,
            byte_offset: self.byte_offset,
            byte_len: self.byte_len,
            slice_bounds: None,
            shard_axis: None,
            dtype: self.dtype,
            layout_id: self.layout_id.clone(),
            content_sha256: self.content_sha256.clone(),
        }
    }
}

/// Result of `inspect_artifact_strict`: truthful metadata inspection without fabricating tensors
/// or coercing declared model context length into the 1M runtime budget.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactInspectionReport {
    pub root_path: PathBuf,
    pub format: String,
    pub family: ComposeFamilyId,
    pub model_name: String,
    pub readiness: ArtifactReadiness,
    pub hidden_dim: Option<usize>,
    pub num_layers: Option<usize>,
    pub vocab_size: Option<usize>,
    /// Context length explicitly declared in model metadata (`None` if absent; never fabricated).
    pub declared_context_len: Option<usize>,
    /// Independent Tensvode runtime context budget (defaults to 1M = `1_048_576`).
    pub runtime_context_budget: usize,
    pub shard_count: usize,
    pub shards: Vec<BoundShardInfo>,
    pub aggregate_content_sha256: String,
    pub tokenizer_sha256: Option<String>,
    pub chat_template_sha256: Option<String>,
    pub declared_tensor_count: usize,
    pub tensors: Vec<ArtifactTensorInfo>,
    pub metadata: BTreeMap<String, String>,
    pub missing_reasons: Vec<String>,
}

/// Strictly bound, byte-verified artifact ready for execution or downstream compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundArtifact {
    pub root_path: PathBuf,
    pub format: String,
    pub family: ComposeFamilyId,
    pub model_name: String,
    pub readiness: ArtifactReadiness,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub declared_context_len: Option<usize>,
    pub runtime_context_budget: usize,
    pub shards: Vec<BoundShardInfo>,
    pub aggregate_content_sha256: String,
    pub tokenizer_sha256: String,
    pub tokenizer_vocab_size: usize,
    pub chat_template_sha256: Option<String>,
    pub tensors: BTreeMap<String, BoundTensorRecord>,
    pub weight_bindings: Vec<WeightByteBinding>,
    pub metadata: BTreeMap<String, String>,
}

impl BoundArtifact {
    /// Promotes an `Executable` bound artifact to `Validated` after numerical verification.
    pub fn mark_validated(&mut self) -> CoreResult<()> {
        if !self.readiness.is_executable() {
            return Err(CoreError::Config(
                "only Executable artifacts may transition to Validated",
            ));
        }
        self.readiness = ArtifactReadiness::Validated;
        Ok(())
    }

    /// Projects this strictly bound artifact into a `tensvode_model_ir::ArtifactIndex`.
    #[must_use]
    pub fn to_artifact_index(&self) -> ArtifactIndex {
        let mut md = self.metadata.clone();
        md.insert(
            "artifact_readiness".to_string(),
            self.readiness.as_str().to_string(),
        );
        if let Some(decl) = self.declared_context_len {
            md.insert("declared_context_len".to_string(), decl.to_string());
        }
        md.insert(
            "runtime_context_budget".to_string(),
            self.runtime_context_budget.to_string(),
        );
        if let Some(ref tmpl) = self.chat_template_sha256 {
            md.insert("chat_template_sha256".to_string(), tmpl.clone());
        }
        let tensors = self
            .tensors
            .values()
            .map(|t| ArtifactTensorInfo {
                name: t.name.clone(),
                shape: t.dims.clone(),
                dtype_label: t.layout_id.clone(),
                byte_len: t.byte_len,
            })
            .collect();
        ArtifactIndex {
            root_path: self.root_path.clone(),
            format: self.format.clone(),
            family_hint: self.family.clone(),
            model_name: self.model_name.clone(),
            hidden_dim: self.hidden_dim,
            num_layers: self.num_layers,
            vocab_size: self.vocab_size,
            max_context_len: self.runtime_context_budget,
            content_sha256: self.aggregate_content_sha256.clone(),
            tokenizer_sha256: self.tokenizer_sha256.clone(),
            metadata: md,
            tensors,
        }
    }
}

/// Strict artifact inspector and physical byte-span binder enforcing `A1.02` / `F01` / `S04`.
#[derive(Clone, Debug)]
pub struct StrictArtifactBinder {
    pub runtime_context_budget: usize,
    pub expected_tokenizer_sha256: Option<String>,
    pub require_executable_family: bool,
}

impl Default for StrictArtifactBinder {
    fn default() -> Self {
        Self::new()
    }
}

impl StrictArtifactBinder {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            runtime_context_budget: DEFAULT_CONTEXT_BASELINE_1M,
            expected_tokenizer_sha256: None,
            require_executable_family: false,
        }
    }

    #[must_use]
    pub const fn with_runtime_context_budget(mut self, budget: usize) -> Self {
        self.runtime_context_budget = budget;
        self
    }

    #[must_use]
    pub fn with_expected_tokenizer_sha256(mut self, digest: impl Into<String>) -> Self {
        self.expected_tokenizer_sha256 = Some(digest.into());
        self
    }

    #[must_use]
    pub const fn with_require_executable_family(mut self, require: bool) -> Self {
        self.require_executable_family = require;
        self
    }

    /// Inspects a local GGUF or HuggingFace SafeTensors artifact truthfully without fabricating
    /// missing tensors or conflating `declared_context_len` with `runtime_context_budget`.
    pub fn inspect_artifact_strict(&self, path: &Path) -> CoreResult<ArtifactInspectionReport> {
        if !path.exists() {
            return Err(CoreError::IoError(format!(
                "artifact path does not exist: {}",
                path.display()
            )));
        }
        if crate::jam_artifact_binder::is_jam_artifact_path(path) {
            return crate::jam_artifact_binder::inspect_jam_artifact_strict(self, path);
        }
        if path.is_file() && has_extension_ci(path, "gguf") {
            return self.inspect_gguf_strict(path);
        }
        if path.is_dir() {
            let has_tvqpack = path.join("quant.manifest.json").is_file();
            let gguf_files = discover_gguf_files_in_dir(path)?;
            let has_gguf = !gguf_files.is_empty();
            let has_safetensors = !discover_safetensors_in_dir(path)?.is_empty();
            let has_hf_config = path.join("config.json").is_file();
            check_ambiguous_artifact_dir(
                path,
                has_tvqpack,
                has_gguf,
                has_safetensors,
                has_hf_config,
            )?;
            if has_tvqpack {
                return inspect_tvqpack_strict(self, path);
            }
            if has_gguf {
                return self.inspect_gguf_strict(path);
            }
            if has_hf_config {
                return self.inspect_hf_dir_strict(path);
            }
            return Err(CoreError::ArtifactCorrupted(
                "empty or unrecognized artifact directory (no TVQPACK manifest, GGUF shards, or config.json)",
            ));
        }
        Err(CoreError::Config(
            "unsupported artifact path (expected GGUF file/directory or HF directory)",
        ))
    }

    /// Strictly binds EVERY shard and logical parameter tensor for execution, rejecting empty
    /// dirs, config-only dirs, missing shards, truncated/corrupt shards, overlapping/OOB spans,
    /// missing required weights, and missing/wrong/swapped tokenizers.
    pub fn bind_artifact_strict(&self, path: &Path) -> CoreResult<BoundArtifact> {
        if !path.exists() {
            return Err(CoreError::IoError(format!(
                "artifact path does not exist: {}",
                path.display()
            )));
        }
        if crate::jam_artifact_binder::is_jam_artifact_path(path) {
            return crate::jam_artifact_binder::bind_jam_artifact_strict(self, path);
        }
        if path.is_file() && has_extension_ci(path, "gguf") {
            return self.bind_gguf_strict(path);
        }
        if path.is_dir() {
            let has_tvqpack = path.join("quant.manifest.json").is_file();
            let gguf_files = discover_gguf_files_in_dir(path)?;
            let has_gguf = !gguf_files.is_empty();
            let has_safetensors = !discover_safetensors_in_dir(path)?.is_empty();
            let has_hf_config = path.join("config.json").is_file();
            check_ambiguous_artifact_dir(
                path,
                has_tvqpack,
                has_gguf,
                has_safetensors,
                has_hf_config,
            )?;
            if has_tvqpack {
                return bind_tvqpack_strict(self, path);
            }
            if has_gguf {
                return self.bind_gguf_strict(path);
            }
            if has_hf_config {
                return self.bind_hf_dir_strict(path);
            }
            return Err(CoreError::ArtifactCorrupted(
                "cannot bind empty or unrecognized directory for execution",
            ));
        }
        Err(CoreError::Config(
            "unsupported artifact path for strict binding",
        ))
    }

    fn inspect_gguf_strict(&self, path: &Path) -> CoreResult<ArtifactInspectionReport> {
        let shard_paths = discover_all_gguf_shards(path)?;
        if shard_paths.is_empty() {
            return Err(CoreError::ArtifactCorrupted(
                "no GGUF shards found at target path",
            ));
        }

        let mut missing_reasons = Vec::new();
        let reader_res = ShardedGgufReader::open(path);
        let reader = match reader_res {
            Ok(r) => r,
            Err(_) => {
                missing_reasons.push(
                    "full GGUF payload bounds validation failed; header-only view".to_string(),
                );
                ShardedGgufReader::open_header_only(path)?
            }
        };

        let meta = reader.metadata();
        let arch = gguf_meta_str(meta, "general.architecture").unwrap_or_else(|| "unknown".into());
        let family = classify_gguf_family(&arch, meta);
        let hidden_dim = gguf_meta_usize(meta, &format!("{arch}.embedding_length"));
        let num_layers = gguf_meta_usize(meta, &format!("{arch}.block_count"));
        let declared_context_len = gguf_meta_usize(meta, &format!("{arch}.context_length"));
        let vocab_size = gguf_vocab_size(&reader, &arch);

        // Verify split completeness for readiness classification.
        if let Err(err) = verify_gguf_split_completeness(&shard_paths) {
            missing_reasons.push(format!("shard split incomplete: {err}"));
        }

        let (shards, aggregate_content_sha256) = hash_all_shards_streaming(&shard_paths, &reader)?;
        let (tok_opt, tok_vocab_opt) = extract_gguf_real_tokenizer_digest(&reader, path)?;
        if tok_opt.is_none() {
            missing_reasons
                .push("missing real tokenizer (no embedded tokens or tokenizer.json)".to_string());
        }
        let chat_template_sha256 = gguf_meta_str(meta, "tokenizer.chat_template")
            .filter(|s| !s.is_empty())
            .map(|s| sha256_hex(s.as_bytes()));

        let mut tensors = Vec::with_capacity(reader.tensor_count());
        for name in reader.tensor_names() {
            if let Some(loc) = reader.tensor_info(name) {
                tensors.push(ArtifactTensorInfo {
                    name: name.to_string(),
                    shape: loc.dims.clone(),
                    dtype_label: ggml_type_name(loc.ggml_type).to_string(),
                    byte_len: loc.byte_len as u64,
                });
            }
        }
        if tensors.is_empty() {
            missing_reasons.push("GGUF contains zero tensor entries".to_string());
        }
        if let (Some(vs), Some(tv)) = (vocab_size, tok_vocab_opt) {
            let unpadded = gguf_meta_usize(meta, &format!("{arch}.vocab_size_unpadded"));
            if !tokenizer_vocab_compatible(tv, vs, unpadded) {
                missing_reasons.push(format!(
                    "tokenizer vocab ({tv}) incompatible with model vocab ({vs})"
                ));
            }
        }

        let readiness = if !missing_reasons.is_empty() {
            ArtifactReadiness::MetadataOnly
        } else if is_family_executable(&family) {
            ArtifactReadiness::Executable
        } else {
            ArtifactReadiness::TensorsBound
        };

        let mut md = BTreeMap::new();
        md.insert("architecture".to_string(), arch);
        md.insert(
            "artifact_readiness".to_string(),
            readiness.as_str().to_string(),
        );
        md.insert(
            "runtime_context_budget".to_string(),
            self.runtime_context_budget.to_string(),
        );
        if let Some(ctx) = declared_context_len {
            md.insert("declared_context_len".to_string(), ctx.to_string());
        }

        Ok(ArtifactInspectionReport {
            root_path: path.to_path_buf(),
            format: "gguf".to_string(),
            family,
            model_name: path_model_name(path, "gguf"),
            readiness,
            hidden_dim,
            num_layers,
            vocab_size,
            declared_context_len,
            runtime_context_budget: self.runtime_context_budget,
            shard_count: shards.len(),
            shards,
            aggregate_content_sha256,
            tokenizer_sha256: tok_opt,
            chat_template_sha256,
            declared_tensor_count: tensors.len(),
            tensors,
            metadata: md,
            missing_reasons,
        })
    }

    fn bind_gguf_strict(&self, path: &Path) -> CoreResult<BoundArtifact> {
        let shard_paths = discover_all_gguf_shards(path)?;
        if shard_paths.is_empty() {
            return Err(CoreError::ArtifactCorrupted(
                "no GGUF shards found for strict binding",
            ));
        }
        // 1. Validate split.count & contiguous split.no across all discovered shards.
        let ordered_shards = verify_gguf_split_completeness(&shard_paths)?;

        // 2. Open via ShardedGgufReader (validates headers + EOF bounds) AND verify per-shard
        //    non-overlapping, checked byte spans across EVERY shard.
        let reader = ShardedGgufReader::open(path)?;
        if reader.shard_count() != ordered_shards.len() {
            return Err(CoreError::ArtifactCorrupted(
                "discovered GGUF shard count disagrees with ShardedGgufReader",
            ));
        }
        if reader.tensor_count() == 0 {
            return Err(CoreError::ArtifactCorrupted(
                "GGUF artifact declares zero tensors; cannot bind for execution",
            ));
        }

        let meta = reader.metadata();
        let arch = gguf_meta_str(meta, "general.architecture").ok_or(CoreError::Config(
            "GGUF missing required general.architecture metadata",
        ))?;
        let family = classify_gguf_family(&arch, meta);
        if self.require_executable_family && !is_family_executable(&family) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::FamilyUnsupported,
                "",
                None,
                Some("family".to_string()),
                "executable model family",
                family.as_str(),
                "select an executable family or disable require_executable_family",
            )));
        }

        let hidden_dim = gguf_meta_usize(meta, &format!("{arch}.embedding_length"))
            .filter(|&v| v > 0)
            .ok_or(CoreError::Config(
                "GGUF missing positive <arch>.embedding_length",
            ))?;
        let num_layers = gguf_meta_usize(meta, &format!("{arch}.block_count"))
            .filter(|&v| v > 0)
            .ok_or(CoreError::Config(
                "GGUF missing positive <arch>.block_count",
            ))?;
        let declared_context_len = gguf_meta_usize(meta, &format!("{arch}.context_length"));
        let vocab_size =
            gguf_vocab_size(&reader, &arch)
                .filter(|&v| v > 0)
                .ok_or(CoreError::Config(
                    "GGUF missing positive vocab_size from metadata or token_embd.weight",
                ))?;

        // 3. Verify every tensor span in every shard with checked arithmetic and zero overlap.
        let mut shard_file_lens = Vec::with_capacity(ordered_shards.len());
        for sp in &ordered_shards {
            let flen = fs::metadata(sp)
                .map_err(|e| CoreError::IoError(format!("stat GGUF shard {}: {e}", sp.display())))?
                .len();
            shard_file_lens.push(flen);
        }

        let mut per_shard_spans: Vec<Vec<(u64, u64, String)>> =
            vec![Vec::new(); ordered_shards.len()];
        let mut bound_tensors = BTreeMap::new();

        for name in reader.tensor_names() {
            let loc = reader
                .tensor_info(name)
                .ok_or(CoreError::ArtifactCorrupted("missing GGUF tensor location"))?;
            if loc.shard_idx >= ordered_shards.len() {
                return Err(CoreError::ArtifactCorrupted(
                    "GGUF tensor references out-of-range shard_idx",
                ));
            }
            if loc.dims.is_empty() || loc.dims.contains(&0) {
                return Err(CoreError::ArtifactCorrupted(
                    "GGUF tensor has empty or zero dimension",
                ));
            }
            let (blk_elems, _blk_bytes) = ggml_type_block_spec(loc.ggml_type)?;
            if loc.dims[0] % blk_elems != 0 {
                return Err(CoreError::ArtifactCorrupted(
                    "GGUF tensor dim[0] is not aligned to GGML block_elements",
                ));
            }
            let numel = loc
                .dims
                .iter()
                .copied()
                .try_fold(1_usize, usize::checked_mul)
                .ok_or(CoreError::ArtifactCorrupted(
                    "GGUF tensor element count overflow",
                ))?;
            let expected_len = ggml_tensor_byte_len(loc.ggml_type, numel)?;
            if expected_len != loc.byte_len || loc.byte_len == 0 {
                return Err(CoreError::ArtifactCorrupted(
                    "GGUF tensor byte_len disagrees with checked GGML block geometry",
                ));
            }
            let byte_len_u64 = loc.byte_len as u64;
            let end_off = loc.file_byte_offset.checked_add(byte_len_u64).ok_or(
                CoreError::ArtifactCorrupted("GGUF tensor end offset overflow"),
            )?;
            if end_off > shard_file_lens[loc.shard_idx] {
                return Err(CoreError::ArtifactCorrupted(
                    "GGUF tensor byte span extends past shard EOF (truncated shard)",
                ));
            }
            per_shard_spans[loc.shard_idx].push((loc.file_byte_offset, end_off, name.to_string()));
        }

        for spans in &mut per_shard_spans {
            spans.sort_unstable_by_key(|(start, end, _)| (*start, *end));
            let mut prev_end = 0_u64;
            for (start, end, _name) in spans.iter() {
                if *start < prev_end {
                    return Err(CoreError::ArtifactCorrupted(
                        "overlapping tensor byte spans detected inside GGUF shard",
                    ));
                }
                prev_end = *end;
            }
        }

        // 4. Compute full streaming SHA-256 of EVERY shard (not just shard 0!).
        let (shards, aggregate_content_sha256) =
            hash_all_shards_streaming(&ordered_shards, &reader)?;

        // 5. Verify required core weights (embedding, final norm, and layer router/weights).
        verify_gguf_required_weights(&reader, &arch, hidden_dim, num_layers, vocab_size)?;

        // 6. Verify real tokenizer + chat template digest (no constant-string / truncated hex!).
        let (tok_sha_opt, tok_vocab_opt) = extract_gguf_real_tokenizer_digest(&reader, path)?;
        let tokenizer_sha256 = tok_sha_opt.ok_or_else(|| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                &aggregate_content_sha256,
                None,
                Some("tokenizer".to_string()),
                "embedded GGUF tokenizer or valid sibling tokenizer.json",
                "missing tokenizer",
                "embed tokenizer.ggml.tokens or ship a valid matching tokenizer.json",
            ))
        })?;
        let tokenizer_vocab_size = tok_vocab_opt.ok_or(CoreError::ArtifactCorrupted(
            "failed to determine real tokenizer vocab_size",
        ))?;
        let unpadded_vocab = gguf_meta_usize(meta, &format!("{arch}.vocab_size_unpadded"));
        if !tokenizer_vocab_compatible(tokenizer_vocab_size, vocab_size, unpadded_vocab) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                &aggregate_content_sha256,
                None,
                Some("tokenizer.vocab_size".to_string()),
                format!("compatible with model vocab {vocab_size}"),
                tokenizer_vocab_size.to_string(),
                "wrong or swapped tokenizer detected; supply matching tokenizer artifact",
            )));
        }
        if let Some(ref expected) = self.expected_tokenizer_sha256
            && !ct_eq(tokenizer_sha256.as_bytes(), expected.as_bytes())
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                &aggregate_content_sha256,
                None,
                Some("tokenizer_sha256".to_string()),
                expected.as_str(),
                tokenizer_sha256.as_str(),
                "tokenizer digest mismatch (wrong or swapped tokenizer)",
            )));
        }
        let chat_template_sha256 = gguf_meta_str(meta, "tokenizer.chat_template")
            .filter(|s| !s.is_empty())
            .map(|s| sha256_hex(s.as_bytes()));

        // 7. Build exact BoundTensorRecord + WeightByteBinding for EVERY logical tensor.
        let mut weight_bindings = Vec::with_capacity(reader.tensor_count());
        for name in reader.tensor_names() {
            let loc = reader
                .tensor_info(name)
                .ok_or(CoreError::ArtifactCorrupted("missing GGUF tensor info"))?;
            let shard_info = &shards[loc.shard_idx];
            let tensor_digest = hash_file_range_sha256(
                &shard_info.path,
                loc.file_byte_offset,
                loc.byte_len as u64,
            )?;
            let rec = BoundTensorRecord {
                name: name.to_string(),
                shard_idx: loc.shard_idx,
                shard_path: shard_info.path.clone(),
                byte_offset: loc.file_byte_offset,
                byte_len: loc.byte_len as u64,
                dtype: ggml_type_to_dtype(loc.ggml_type),
                layout_id: format!("ggml_{}", ggml_type_name(loc.ggml_type)),
                dims: loc.dims.clone(),
                content_sha256: tensor_digest,
            };
            weight_bindings.push(rec.to_weight_byte_binding());
            bound_tensors.insert(name.to_string(), rec);
        }

        let readiness = if is_family_executable(&family) {
            ArtifactReadiness::Executable
        } else {
            ArtifactReadiness::TensorsBound
        };

        let mut md = BTreeMap::new();
        md.insert("architecture".to_string(), arch);
        md.insert(
            "artifact_readiness".to_string(),
            readiness.as_str().to_string(),
        );
        md.insert(
            "runtime_context_budget".to_string(),
            self.runtime_context_budget.to_string(),
        );
        if let Some(ctx) = declared_context_len {
            md.insert("declared_context_len".to_string(), ctx.to_string());
        }

        Ok(BoundArtifact {
            root_path: path.to_path_buf(),
            format: "gguf".to_string(),
            family,
            model_name: path_model_name(path, "gguf"),
            readiness,
            hidden_dim,
            num_layers,
            vocab_size,
            declared_context_len,
            runtime_context_budget: self.runtime_context_budget,
            shards,
            aggregate_content_sha256,
            tokenizer_sha256,
            tokenizer_vocab_size,
            chat_template_sha256,
            tensors: bound_tensors,
            weight_bindings,
            metadata: md,
        })
    }

    fn inspect_hf_dir_strict(&self, dir: &Path) -> CoreResult<ArtifactInspectionReport> {
        let cfg_path = dir.join("config.json");
        let cfg_text = fs::read_to_string(&cfg_path)
            .map_err(|e| CoreError::IoError(format!("read config.json: {e}")))?;
        let doc = parse_json_doc(&cfg_text)?;
        let parsed = parse_hf_config_fields(&doc);

        let mut missing_reasons = Vec::new();
        let shard_files = discover_safetensors_in_dir(dir)?;
        if shard_files.is_empty() {
            missing_reasons
                .push("config-only directory: zero .safetensors shards present".to_string());
        }

        // Check optional model.safetensors.index.json shard completeness.
        let index_path = dir.join("model.safetensors.index.json");
        let mut index_missing_shards = Vec::new();
        if index_path.is_file() {
            let idx_text = fs::read_to_string(&index_path)
                .map_err(|e| CoreError::IoError(format!("read safetensors index: {e}")))?;
            let idx_doc = parse_json_doc(&idx_text)?;
            if let Some(wm) = idx_doc.get("weight_map").and_then(DocValue::as_table) {
                let mut referenced = BTreeSet::new();
                for v in wm.values() {
                    if let Some(fname) = v.as_str() {
                        referenced.insert(fname.to_string());
                    }
                }
                for fname in referenced {
                    if !dir.join(&fname).is_file() {
                        index_missing_shards.push(fname);
                    }
                }
            }
        }
        if !index_missing_shards.is_empty() {
            missing_reasons.push(format!(
                "missing referenced safetensors shard(s): {}",
                index_missing_shards.join(", ")
            ));
        }

        // Hash config.json + every discovered safetensors shard in a SINGLE pass.
        // Shards `<= 64 MiB` receive exact full-file SHA-256; multi-GB shards (e.g. 101.54 GB
        // DeepSeek-V4.1 Engram tables) use O(192 KiB) streaming head/mid/tail digests so
        // `tv quant inspect` completes in < 1s without reading 510 GB twice!
        const LARGE_SHARD_STREAM_THRESHOLD: u64 = 64 * 1024 * 1024;
        let (cfg_len, cfg_dig) = sha256_file(&cfg_path)
            .map_err(|e| CoreError::IoError(format!("hash config.json: {e}")))?;
        let mut agg_entries: Vec<(String, u64, String)> =
            vec![("config.json".to_string(), cfg_len, hex_lower(&cfg_dig))];
        let mut shards = Vec::new();
        let mut tensors = Vec::new();

        for (shard_idx, (fname, spath)) in shard_files.iter().enumerate() {
            let flen = fs::metadata(spath)
                .map_err(|e| {
                    CoreError::IoError(format!("stat safetensors {}: {e}", spath.display()))
                })?
                .len();
            let shard_hex = if flen <= LARGE_SHARD_STREAM_THRESHOLD {
                let (_, digest_bytes) = sha256_file(spath).map_err(|e| {
                    CoreError::IoError(format!("hash safetensors shard {}: {e}", spath.display()))
                })?;
                hex_lower(&digest_bytes)
            } else {
                crate::quant_pipeline_bridge::hash_file_streaming(spath)?.to_hex()
            };
            agg_entries.push((fname.clone(), flen, shard_hex.clone()));
            match inspect_safetensors_shard_headers(spath) {
                Ok(entries) => {
                    let tcount = entries.len();
                    for ent in entries {
                        tensors.push(ArtifactTensorInfo {
                            name: ent.name,
                            shape: ent.dims,
                            dtype_label: format!("{:?}", ent.dtype),
                            byte_len: ent.byte_len,
                        });
                    }
                    shards.push(BoundShardInfo {
                        shard_idx,
                        relative_name: fname.clone(),
                        path: spath.clone(),
                        byte_len: flen,
                        sha256_hex: shard_hex,
                        tensor_count: tcount,
                    });
                }
                Err(e) => {
                    missing_reasons.push(format!("corrupt safetensors shard {fname}: {e}"));
                    shards.push(BoundShardInfo {
                        shard_idx,
                        relative_name: fname.clone(),
                        path: spath.clone(),
                        byte_len: flen,
                        sha256_hex: shard_hex,
                        tensor_count: 0,
                    });
                }
            }
        }

        agg_entries.sort_by(|a, b| a.0.cmp(&b.0));
        let mut agg_hasher = Sha256Stream::new();
        agg_hasher.update(b"tensvode-artifact-content-v1\n");
        for (name, len, hex) in &agg_entries {
            agg_hasher.update(name.as_bytes());
            agg_hasher.update(b"\0");
            agg_hasher.update(&len.to_le_bytes());
            agg_hasher.update(hex.as_bytes());
            agg_hasher.update(b"\n");
        }
        let aggregate_content_sha256 = agg_hasher.finalize_hex();
        let (tokenizer_sha256, _tok_vocab) = extract_hf_real_tokenizer_digest(dir)?;
        if tokenizer_sha256.is_none() {
            missing_reasons.push("missing real tokenizer.json".to_string());
        }
        let chat_template_sha256 = extract_hf_chat_template_digest(dir)?;

        let readiness = if !missing_reasons.is_empty() || tensors.is_empty() {
            ArtifactReadiness::MetadataOnly
        } else if is_family_executable(&parsed.family) {
            ArtifactReadiness::Executable
        } else {
            ArtifactReadiness::TensorsBound
        };

        let mut md = BTreeMap::new();
        md.insert("model_type".to_string(), parsed.model_type.clone());
        md.insert(
            "artifact_readiness".to_string(),
            readiness.as_str().to_string(),
        );
        md.insert(
            "runtime_context_budget".to_string(),
            self.runtime_context_budget.to_string(),
        );
        if let Some(ctx) = parsed.declared_context_len {
            md.insert("declared_context_len".to_string(), ctx.to_string());
        }
        if let Some(h) = parsed.hidden_dim {
            md.insert("hidden_dim".to_string(), h.to_string());
        }
        if let Some(l) = parsed.num_layers {
            md.insert("num_layers".to_string(), l.to_string());
        }
        if let Some(v) = parsed.vocab_size {
            md.insert("vocab_size".to_string(), v.to_string());
        }

        Ok(ArtifactInspectionReport {
            root_path: dir.to_path_buf(),
            format: "safetensors_hf".to_string(),
            family: parsed.family,
            model_name: path_model_name(dir, &parsed.model_type),
            readiness,
            hidden_dim: parsed.hidden_dim,
            num_layers: parsed.num_layers,
            vocab_size: parsed.vocab_size,
            declared_context_len: parsed.declared_context_len,
            runtime_context_budget: self.runtime_context_budget,
            shard_count: shards.len(),
            shards,
            aggregate_content_sha256,
            tokenizer_sha256,
            chat_template_sha256,
            declared_tensor_count: tensors.len(),
            tensors,
            metadata: md,
            missing_reasons,
        })
    }

    fn bind_hf_dir_strict(&self, dir: &Path) -> CoreResult<BoundArtifact> {
        let cfg_path = dir.join("config.json");
        let cfg_text = fs::read_to_string(&cfg_path)
            .map_err(|e| CoreError::IoError(format!("read config.json: {e}")))?;
        let doc = parse_json_doc(&cfg_text)?;
        let parsed = parse_hf_config_fields(&doc);

        if self.require_executable_family && !is_family_executable(&parsed.family) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::FamilyUnsupported,
                "",
                None,
                Some("family".to_string()),
                "executable model family",
                parsed.family.as_str(),
                "select an executable family or inspect metadata only",
            )));
        }

        let hidden_dim = parsed
            .hidden_dim
            .filter(|&v| v > 0)
            .ok_or(CoreError::Config(
                "HF config.json missing positive hidden_size",
            ))?;
        let num_layers = parsed
            .num_layers
            .filter(|&v| v > 0)
            .ok_or(CoreError::Config(
                "HF config.json missing positive num_hidden_layers",
            ))?;
        let vocab_size = parsed
            .vocab_size
            .filter(|&v| v > 0)
            .ok_or(CoreError::Config(
                "HF config.json missing positive vocab_size",
            ))?;

        let shard_files = discover_safetensors_in_dir(dir)?;
        if shard_files.is_empty() {
            return Err(CoreError::ArtifactCorrupted(
                "config-only HF directory has zero .safetensors weight shards; cannot bind for execution",
            ));
        }

        // Validate model.safetensors.index.json when present: every mapped shard MUST exist.
        let mut expected_weight_map: Option<BTreeMap<String, String>> = None;
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let idx_text = fs::read_to_string(&index_path)
                .map_err(|e| CoreError::IoError(format!("read safetensors index: {e}")))?;
            let idx_doc = parse_json_doc(&idx_text)?;
            let wm = idx_doc
                .get("weight_map")
                .and_then(DocValue::as_table)
                .ok_or(CoreError::ArtifactCorrupted(
                    "model.safetensors.index.json missing weight_map table",
                ))?;
            let mut map = BTreeMap::new();
            let mut ref_shards = BTreeSet::new();
            for (k, v) in wm {
                let fname = v.as_str().ok_or(CoreError::ArtifactCorrupted(
                    "non-string shard name in model.safetensors.index.json",
                ))?;
                if !dir.join(fname).is_file() {
                    return Err(CoreError::ArtifactCorrupted(
                        "missing .safetensors shard referenced by model.safetensors.index.json",
                    ));
                }
                ref_shards.insert(fname.to_string());
                map.insert(k.clone(), fname.to_string());
            }
            expected_weight_map = Some(map);
        }

        // Validate every single shard's headers, non-overlapping zero-hole bounds, and full SHA-256.
        let mut hash_entries: Vec<(String, PathBuf)> =
            vec![("config.json".to_string(), cfg_path.clone())];
        let mut shards = Vec::with_capacity(shard_files.len());
        let mut bound_tensors = BTreeMap::new();
        let mut weight_bindings = Vec::new();

        for (shard_idx, (fname, spath)) in shard_files.iter().enumerate() {
            hash_entries.push((fname.clone(), spath.clone()));
            let (flen, digest_bytes) = sha256_file(spath).map_err(|e| {
                CoreError::IoError(format!("hash safetensors shard {}: {e}", spath.display()))
            })?;
            let shard_hex = hex_lower(&digest_bytes);

            let entries = validate_safetensors_shard_strict(spath, flen)?;
            if entries.is_empty() {
                return Err(CoreError::ArtifactCorrupted(
                    "SafeTensors shard contains zero tensors",
                ));
            }
            for ent in &entries {
                if bound_tensors.contains_key(&ent.name) {
                    return Err(CoreError::ArtifactCorrupted(
                        "duplicate tensor key across SafeTensors shards",
                    ));
                }
                let tensor_digest = hash_file_range_sha256(spath, ent.file_offset, ent.byte_len)?;
                let rec = BoundTensorRecord {
                    name: ent.name.clone(),
                    shard_idx,
                    shard_path: spath.clone(),
                    byte_offset: ent.file_offset,
                    byte_len: ent.byte_len,
                    dtype: ent.dtype,
                    layout_id: format!("safetensors_{:?}", ent.dtype),
                    dims: ent.dims.clone(),
                    content_sha256: tensor_digest,
                };
                weight_bindings.push(rec.to_weight_byte_binding());
                bound_tensors.insert(ent.name.clone(), rec);
            }
            shards.push(BoundShardInfo {
                shard_idx,
                relative_name: fname.clone(),
                path: spath.clone(),
                byte_len: flen,
                sha256_hex: shard_hex,
                tensor_count: entries.len(),
            });
        }

        // Cross-check index weight_map against actually bound tensors.
        if let Some(ref wm) = expected_weight_map {
            for (tensor_name, declared_shard) in wm {
                let bound = bound_tensors
                    .get(tensor_name)
                    .ok_or(CoreError::ArtifactCorrupted(
                        "tensor declared in safetensors index missing from shards",
                    ))?;
                let actual_name = bound
                    .shard_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("");
                if actual_name != declared_shard {
                    return Err(CoreError::ArtifactCorrupted(
                        "tensor located in different shard than model.safetensors.index.json",
                    ));
                }
            }
        }

        let aggregate_content_sha256 = aggregate_hashes_from_paths(&hash_entries)?;

        // Verify required core weights exist (embedding, final norm, and layer tensors / MoE gate).
        verify_hf_required_weights(
            &bound_tensors,
            hidden_dim,
            num_layers,
            vocab_size,
            parsed.is_moe,
        )?;

        // Verify real tokenizer + chat template digests (reject missing / corrupt / swapped!).
        let (tok_sha_opt, tok_vocab_opt) = extract_hf_real_tokenizer_digest(dir)?;
        let tokenizer_sha256 = tok_sha_opt.ok_or_else(|| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                &aggregate_content_sha256,
                None,
                Some("tokenizer.json".to_string()),
                "valid tokenizer.json in HF directory",
                "missing tokenizer.json",
                "provide a valid tokenizer.json matching the model vocabulary",
            ))
        })?;
        let tokenizer_vocab_size = tok_vocab_opt.ok_or(CoreError::ArtifactCorrupted(
            "failed to read tokenizer vocab size",
        ))?;
        if !tokenizer_vocab_compatible(tokenizer_vocab_size, vocab_size, parsed.unpadded_vocab_size)
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                &aggregate_content_sha256,
                None,
                Some("tokenizer.vocab_size".to_string()),
                format!("compatible with model vocab {vocab_size}"),
                tokenizer_vocab_size.to_string(),
                "wrong or swapped tokenizer detected; supply matching tokenizer.json",
            )));
        }
        if let Some(ref expected) = self.expected_tokenizer_sha256
            && !ct_eq(tokenizer_sha256.as_bytes(), expected.as_bytes())
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                &aggregate_content_sha256,
                None,
                Some("tokenizer_sha256".to_string()),
                expected.as_str(),
                tokenizer_sha256.as_str(),
                "tokenizer digest mismatch (wrong or swapped tokenizer)",
            )));
        }
        let chat_template_sha256 = extract_hf_chat_template_digest(dir)?;

        let readiness = if is_family_executable(&parsed.family) {
            ArtifactReadiness::Executable
        } else {
            ArtifactReadiness::TensorsBound
        };

        let mut md = BTreeMap::new();
        md.insert("model_type".to_string(), parsed.model_type.clone());
        md.insert(
            "artifact_readiness".to_string(),
            readiness.as_str().to_string(),
        );
        md.insert(
            "runtime_context_budget".to_string(),
            self.runtime_context_budget.to_string(),
        );
        if let Some(ctx) = parsed.declared_context_len {
            md.insert("declared_context_len".to_string(), ctx.to_string());
        }

        Ok(BoundArtifact {
            root_path: dir.to_path_buf(),
            format: "safetensors_hf".to_string(),
            family: parsed.family,
            model_name: path_model_name(dir, &parsed.model_type),
            readiness,
            hidden_dim,
            num_layers,
            vocab_size,
            declared_context_len: parsed.declared_context_len,
            runtime_context_budget: self.runtime_context_budget,
            shards,
            aggregate_content_sha256,
            tokenizer_sha256,
            tokenizer_vocab_size,
            chat_template_sha256,
            tensors: bound_tensors,
            weight_bindings,
            metadata: md,
        })
    }
}

/// Convenience entry point using default 1M runtime context budget.
pub fn inspect_artifact_strict(path: &Path) -> CoreResult<ArtifactInspectionReport> {
    StrictArtifactBinder::new().inspect_artifact_strict(path)
}

/// Convenience entry point using default 1M runtime context budget.
pub fn bind_artifact_strict(path: &Path) -> CoreResult<BoundArtifact> {
    StrictArtifactBinder::new().bind_artifact_strict(path)
}

#[path = "artifact_shard_verify.rs"]
mod artifact_shard_verify;
use artifact_shard_verify::{
    aggregate_hashes_from_paths, classify_gguf_family, discover_gguf_files_in_dir,
    discover_safetensors_in_dir, extract_gguf_real_tokenizer_digest, ggml_type_to_dtype,
    gguf_meta_str, gguf_meta_usize, gguf_vocab_size, has_extension_ci, is_family_executable,
    tokenizer_vocab_compatible, verify_gguf_required_weights, verify_gguf_split_completeness,
    verify_hf_required_weights,
};
pub(crate) use artifact_shard_verify::{
    discover_all_gguf_shards, extract_gguf_embedded_tokenizer_full_sha256,
    extract_hf_chat_template_digest, extract_hf_real_tokenizer_digest, hash_all_shards_streaming,
    hash_file_range_sha256, inspect_safetensors_shard_headers, parse_hf_config_fields,
    path_model_name, validate_safetensors_shard_strict,
};

#[cfg(test)]
#[path = "artifact_binder_tests.rs"]
mod tests;

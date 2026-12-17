//! `TVQPACK` v1.0 transactional container builder (`package.seal.v1`), verifier
//! (`package.verify.v1`), streaming Merkle reader (`package.stream_verify.v1`),
//! and re-exports of Delta/Standalone materialization & path guards (§7.1, §7.2, Q18, Q71, Q74).

pub use crate::delta::{
    DELTA_PARENT_VERIFY_EXIT_CODE, materialize_standalone, materialize_standalone_chain,
    seal_delta_from_parent, seal_delta_from_parent_sources,
};
pub use crate::fs_publish::{open_safe_file_under, open_safe_path_under};

use ed25519_dalek::SigningKey;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{CancelToken, Digest};
use tensvode_quant_ir::QuantBindingTable;

use crate::fs_publish::{
    StagingDirGuard, check_cancel, publish_directory_exclusive, read_safe_file_bounded,
    reopen_and_verify_engram_small_pages_file, reopen_and_verify_shard_4m,
    reopen_and_verify_shard_4m_file, sync_directory, write_aligned_shard,
    write_and_verify_engram_shard, write_file_fsync,
};

const MAX_MRKL_FILE_BYTES: usize = 64 * 1024 * 1024;
const MAX_QIDX_FILE_BYTES: usize = 64 * 1024 * 1024;
const MAX_PMRK_FILE_BYTES: usize = 512 * 1024 * 1024;
use crate::manifest::{
    AlignmentTier, ENGRAM_PAGES_CAPABILITY, EngramPageTableRef, MAX_ROOT_MANIFEST_BYTES,
    ParentDependency, QuantManifest, ShardRecord, TVQPACK_MAGIC, TVQPACK_MAJOR_VERSION,
    TVQPACK_MINOR_VERSION, validate_manifest,
};
use crate::merkle::{
    EngramLeafTable, EngramPageAnchor, EngramPageGeometry, MerkleTree4M, VerifiedEngramGather,
    VerifiedLeafCache4M, stream_verify_slice_4m, verify_and_gather_engram_rows,
};
use crate::qidx::{QidxTree, SegmentKey, SegmentRecord};

/// Canonical relative path of the root manifest inside a `TVQPACK` directory.
pub const MANIFEST_REL_PATH: &str = "quant.manifest.json";
/// Canonical relative path of the bounded B-Tree segment index.
pub const QIDX_REL_PATH: &str = "index/segments.qidx";

static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Default maximum byte size per regular `.tvq` weight shard (`4 GiB`).
pub const DEFAULT_MAX_WEIGHT_SHARD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Segment payload queued for packing by [`PackageBuilder`].
#[derive(Clone, Debug)]
pub struct SegmentInput {
    pub key: SegmentKey,
    pub alignment: AlignmentTier,
    pub payload: Vec<u8>,
}

/// Streaming or in-memory payload source for [`SegmentSource`].
pub enum SegmentPayload {
    /// Materialized bytes in memory.
    InMemory(Vec<u8>),
    /// Zero-allocation slice streamed directly from a source file (`[offset..offset + byte_len]`).
    FileSlice {
        path: PathBuf,
        offset: u64,
        byte_len: u64,
    },
    /// Lazy per-tensor producer invoked once during shard sealing and immediately dropped.
    Lazy {
        estimated_bytes: u64,
        producer: Box<dyn FnOnce() -> CoreResult<Vec<u8>> + Send>,
    },
}

impl SegmentPayload {
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        match self {
            Self::InMemory(b) => b.len() as u64,
            Self::FileSlice { byte_len, .. } => *byte_len,
            Self::Lazy {
                estimated_bytes, ..
            } => *estimated_bytes,
        }
    }
}

/// Segment source queued for bounded-RAM streaming packing by [`PackageBuilder`].
pub struct SegmentSource {
    pub key: SegmentKey,
    pub alignment: AlignmentTier,
    pub payload: SegmentPayload,
}

impl From<SegmentInput> for SegmentSource {
    fn from(inp: SegmentInput) -> Self {
        Self {
            key: inp.key,
            alignment: inp.alignment,
            payload: SegmentPayload::InMemory(inp.payload),
        }
    }
}

/// Engram dual-tensor input (`[row_count, 256]` FP8 weights + `[row_count, 8]` UE8M0 scales)
/// queued for dual-cursor interleaved paging inside [`PackageBuilder`].
#[derive(Clone, Debug)]
pub struct EngramShardInput {
    pub layer_id: u32,
    pub row_count: u64,
    pub page_bytes: u64,
    pub weight_bytes: Vec<u8>,
    pub scale_bytes: Vec<u8>,
}

/// Streaming or in-memory Engram table source accepted by [`PackageBuilder`] (`A2-C4`).
#[derive(Clone, Debug)]
pub enum EngramShardSource {
    /// In-memory dual buffers (`weight_bytes.len() == row_count * 256`, `scale_bytes.len() == row_count * 8`).
    InMemory(EngramShardInput),
    /// Dual-cursor file-backed raw weights + scales streamed in O(`page_bytes`) RAM.
    DualFile {
        layer_id: u32,
        row_count: u64,
        page_bytes: u64,
        weight_path: PathBuf,
        weight_offset: u64,
        scale_path: PathBuf,
        scale_offset: u64,
    },
    /// Existing verified paged `.tvp` Engram shard copied & re-verified page-by-page in O(`page_bytes`) RAM.
    PagedTvpFile {
        layer_id: u32,
        row_count: u64,
        page_bytes: u64,
        source_package_dir: PathBuf,
        source_rel_path: String,
        source_shard_id: u64,
        expected_small_page_root: Digest,
    },
}

impl EngramShardSource {
    #[must_use]
    pub const fn layer_id(&self) -> u32 {
        match self {
            Self::InMemory(inp) => inp.layer_id,
            Self::DualFile { layer_id, .. } | Self::PagedTvpFile { layer_id, .. } => *layer_id,
        }
    }

    #[must_use]
    pub const fn page_bytes(&self) -> u64 {
        match self {
            Self::InMemory(inp) => inp.page_bytes,
            Self::DualFile { page_bytes, .. } | Self::PagedTvpFile { page_bytes, .. } => {
                *page_bytes
            }
        }
    }
}

/// Summary returned upon atomic publication of a sealed `TVQPACK` directory (`package.seal.v1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealedPackageSummary {
    pub root_digest: Digest,
    pub manifest: QuantManifest,
    pub segment_count: usize,
    pub total_shard_bytes: u64,
}

/// Transactional `TVQPACK` v1.0 builder implementing `package.seal.v1` (§7.1, §7.2, Q18, Q71).
pub struct PackageBuilder {
    model_family: String,
    source_model_rev: String,
    graph_ref: Digest,
    binding_id: Digest,
    required_capabilities: BTreeSet<String>,
    excluded_branches: BTreeSet<String>,
    parent_dependency: Option<ParentDependency>,
    signing: Option<(String, SigningKey)>,
    deduplicate_segments: bool,
    max_weight_shard_bytes: u64,
    binding_table: Option<QuantBindingTable>,
    segments: Vec<SegmentSource>,
    engram_tables: Vec<EngramShardSource>,
}

impl PackageBuilder {
    /// Creates a new `TVQPACK` builder anchored to `graph_ref` and `binding_id`.
    #[must_use]
    pub fn new(
        model_family: impl Into<String>,
        source_model_rev: impl Into<String>,
        graph_ref: Digest,
        binding_id: Digest,
    ) -> Self {
        Self {
            model_family: model_family.into(),
            source_model_rev: source_model_rev.into(),
            graph_ref,
            binding_id,
            required_capabilities: BTreeSet::new(),
            excluded_branches: BTreeSet::new(),
            parent_dependency: None,
            signing: None,
            deduplicate_segments: false,
            max_weight_shard_bytes: DEFAULT_MAX_WEIGHT_SHARD_BYTES,
            binding_table: None,
            segments: Vec::new(),
            engram_tables: Vec::new(),
        }
    }

    pub fn with_capability(&mut self, cap: impl Into<String>) -> &mut Self {
        self.required_capabilities.insert(cap.into());
        self
    }

    pub fn with_excluded_branch(&mut self, branch: impl Into<String>) -> &mut Self {
        self.excluded_branches.insert(branch.into());
        self
    }

    pub fn with_parent_dependency(&mut self, dep: ParentDependency) -> &mut Self {
        self.parent_dependency = Some(dep);
        self
    }

    pub fn with_signing_key(&mut self, key_id: impl Into<String>, key: SigningKey) -> &mut Self {
        self.signing = Some((key_id.into(), key));
        self
    }

    pub fn with_deduplicate_segments(&mut self, enabled: bool) -> &mut Self {
        self.deduplicate_segments = enabled;
        self
    }

    pub fn with_max_weight_shard_bytes(&mut self, max_bytes: u64) -> &mut Self {
        self.max_weight_shard_bytes = max_bytes.max(64 * 1024);
        self
    }

    pub fn with_binding_table(&mut self, table: QuantBindingTable) -> &mut Self {
        self.binding_table = Some(table);
        self
    }

    pub fn add_segment(
        &mut self,
        key: SegmentKey,
        alignment: AlignmentTier,
        payload: Vec<u8>,
    ) -> &mut Self {
        self.segments.push(SegmentSource {
            key,
            alignment,
            payload: SegmentPayload::InMemory(payload),
        });
        self
    }

    /// Queues a streaming file-backed, lazy, or in-memory segment payload.
    pub fn add_segment_source(&mut self, source: SegmentSource) -> &mut Self {
        self.segments.push(source);
        self
    }

    pub fn add_engram_table(&mut self, input: EngramShardInput) -> &mut Self {
        self.engram_tables.push(EngramShardSource::InMemory(input));
        self
    }

    /// Queues a streaming file-backed or in-memory Engram table source (`A2-C4`).
    pub fn add_engram_source(&mut self, source: EngramShardSource) -> &mut Self {
        self.engram_tables.push(source);
        self
    }

    /// Writes shards into a private same-filesystem staging directory, `fsync`s, independently
    /// reopens & re-verifies every leaf hash, writes `.qidx` & `quant.manifest.json`, and
    /// atomically publishes without overwriting an existing destination.
    pub fn seal(
        mut self,
        out_dir: &Path,
        cancel: Option<&CancelToken>,
    ) -> CoreResult<SealedPackageSummary> {
        check_cancel(cancel, "package.seal.v1")?;

        if let Some(ref table) = self.binding_table {
            table.validate()?;
            if table.binding_id() != self.binding_id {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "package.seal.v1",
                    "QuantBindingTable::binding_id disagrees with builder binding_id",
                ));
            }
            if self.parent_dependency.is_none() {
                let mut available = BTreeSet::new();
                for seg in &self.segments {
                    available.insert(seg.key.variant_id);
                    if let SegmentPayload::InMemory(ref bytes) = seg.payload {
                        available.insert(Digest::hash_raw(bytes));
                    }
                }
                table.verify_closure(&available)?;
            }
        }

        let parent_dir = out_dir
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "package.seal.v1",
                    "destination package path must have a valid parent directory",
                )
            })?;
        fs::create_dir_all(parent_dir).map_err(|err| {
            CoreError::IoError(format!("failed creating parent directory: {err}"))
        })?;

        let dest_name = out_dir
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "package.seal.v1",
                    "destination package directory name must be valid UTF-8",
                )
            })?;

        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let stage_path = parent_dir.join(format!(
            ".tvqpack-stage-{dest_name}-{}-{seq}",
            std::process::id()
        ));
        let mut stage_guard = StagingDirGuard::create(stage_path)?;
        let stage_root = stage_guard.path().to_path_buf();

        for sub in ["weights", "tables", "index", "integrity"] {
            fs::create_dir_all(stage_root.join(sub))
                .map_err(|err| CoreError::IoError(format!("failed creating `{sub}`: {err}")))?;
        }

        let mut by_tier: BTreeMap<AlignmentTier, Vec<SegmentSource>> = BTreeMap::new();
        let mut seen_keys = BTreeSet::new();
        for seg in self.segments {
            seg.key.validate()?;
            if !seen_keys.insert(seg.key.clone()) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "package.seal.v1",
                    format!("duplicate segment key `{}`", seg.key.param_key_id),
                ));
            }
            by_tier.entry(seg.alignment).or_default().push(seg);
        }

        let mut shards: Vec<ShardRecord> = Vec::new();
        let mut qidx_records: Vec<SegmentRecord> = Vec::new();
        let mut next_shard_id: u64 = 0;
        let mut total_shard_bytes: u64 = 0;
        let max_shard_bytes = self.max_weight_shard_bytes.max(64 * 1024);

        for (tier, mut list) in by_tier {
            check_cancel(cancel, "package.seal.v1")?;
            list.sort_by(|a, b| a.key.cmp(&b.key));
            let align = tier.as_u64();

            // Partition tier into bounded-size shards (default 4 GiB) while keeping every single
            // shard small enough for fast 4 MiB Merkle verification and small `.mrkl` footprints.
            let mut batches: Vec<Vec<SegmentSource>> = Vec::new();
            let mut cur_batch: Vec<SegmentSource> = Vec::new();
            let mut cur_est: u64 = 0;
            for seg in list {
                let est = seg.payload.estimated_bytes().max(align);
                let aligned_est = est.saturating_add(align.saturating_sub(1)) & !(align - 1);
                if !cur_batch.is_empty() && cur_est.saturating_add(aligned_est) > max_shard_bytes {
                    batches.push(cur_batch);
                    cur_batch = Vec::new();
                    cur_est = 0;
                }
                cur_est = cur_est.saturating_add(aligned_est);
                cur_batch.push(seg);
            }
            if !cur_batch.is_empty() {
                batches.push(cur_batch);
            }

            for batch in batches {
                check_cancel(cancel, "package.seal.v1")?;
                let shard_id = next_shard_id;
                next_shard_id += 1;
                let rel_path = format!("weights/shard_{shard_id:04}_a{align}.tvq");
                let abs_path = stage_root.join(&rel_path);

                let (written_len, recs) = write_aligned_shard(
                    &abs_path,
                    shard_id,
                    align,
                    batch,
                    self.deduplicate_segments,
                    cancel,
                )?;
                let tree_4m = reopen_and_verify_shard_4m(&abs_path, shard_id, written_len, cancel)?;
                write_file_fsync(
                    &stage_root.join(format!("integrity/shard_{shard_id:04}.mrkl")),
                    &tree_4m.to_mrkl_bytes(),
                )?;

                shards.push(ShardRecord {
                    shard_id,
                    relative_path: rel_path,
                    byte_len: written_len,
                    merkle_root_4m: tree_4m.root(),
                    alignment: align,
                });
                total_shard_bytes =
                    total_shard_bytes.checked_add(written_len).ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::BlockGeometry,
                            "package.seal.v1",
                            "total_shard_bytes u64 overflow",
                        )
                    })?;
                qidx_records.extend(recs);
            }
        }

        self.engram_tables.sort_by_key(EngramShardSource::layer_id);
        let mut engram_refs: Vec<EngramPageTableRef> = Vec::new();
        let mut seen_layers = BTreeSet::new();
        for tbl in self.engram_tables {
            check_cancel(cancel, "package.seal.v1")?;
            let layer_id = tbl.layer_id();
            if !seen_layers.insert(layer_id) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "package.seal.v1",
                    format!("duplicate Engram layer_id {layer_id}"),
                ));
            }
            self.required_capabilities
                .insert(ENGRAM_PAGES_CAPABILITY.to_owned());
            let shard_id = next_shard_id;
            next_shard_id += 1;
            let (shard_rec, tbl_ref) =
                write_and_verify_engram_shard(&stage_root, shard_id, &tbl, cancel)?;
            let byte_len = shard_rec.byte_len;
            shards.push(shard_rec);
            engram_refs.push(tbl_ref);
            total_shard_bytes = total_shard_bytes.checked_add(byte_len).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "package.seal.v1",
                    "total_shard_bytes u64 overflow",
                )
            })?;
        }

        qidx_records.sort_by_key(SegmentRecord::key);
        let segment_count = qidx_records.len();
        let qidx = QidxTree::build(qidx_records)?;
        let qidx_abs = stage_root.join(QIDX_REL_PATH);
        write_file_fsync(&qidx_abs, qidx.as_bytes())?;
        let reopened_qidx = fs::read(&qidx_abs)
            .map_err(|err| CoreError::IoError(format!("failed reopening .qidx: {err}")))?;
        let shard_limits: BTreeMap<u64, u64> =
            shards.iter().map(|s| (s.shard_id, s.byte_len)).collect();
        let _ =
            QidxTree::from_bytes_verified(&reopened_qidx, qidx.root_sha256(), Some(&shard_limits))?;

        let mut manifest = QuantManifest {
            magic: TVQPACK_MAGIC.to_owned(),
            major: TVQPACK_MAJOR_VERSION,
            minor: TVQPACK_MINOR_VERSION,
            model_family: self.model_family,
            source_model_rev: self.source_model_rev,
            graph_ref: self.graph_ref,
            binding_id: self.binding_id,
            required_capabilities: self.required_capabilities.into_iter().collect(),
            excluded_branches: self.excluded_branches.into_iter().collect(),
            index_root_sha256: qidx.root_sha256(),
            shards,
            engram_page_tables: engram_refs,
            parent_dependency: self.parent_dependency,
            signature_key_id: None,
            signature_ed25519_hex: None,
        };

        let mut self_pubkeys = BTreeMap::new();
        if let Some((key_id, signing_key)) = self.signing {
            let pub_bytes = signing_key.verifying_key().to_bytes();
            manifest.sign(key_id.clone(), &signing_key)?;
            self_pubkeys.insert(key_id, pub_bytes);
        }

        let manifest_bytes = manifest.to_canonical_json_bytes()?;
        let self_caps: BTreeSet<String> = manifest.required_capabilities.iter().cloned().collect();
        let _ = validate_manifest(&manifest_bytes, &self_caps, &self_pubkeys)?;
        write_file_fsync(&stage_root.join(MANIFEST_REL_PATH), &manifest_bytes)?;
        for sub in ["weights", "tables", "index", "integrity"] {
            sync_directory(&stage_root.join(sub))?;
        }
        sync_directory(&stage_root)?;

        check_cancel(cancel, "package.seal.v1")?;

        publish_directory_exclusive(&stage_root, out_dir, parent_dir, dest_name)?;
        stage_guard.disarm();
        sync_directory(parent_dir)?;

        let root_digest = manifest.root_digest();
        Ok(SealedPackageSummary {
            root_digest,
            manifest,
            segment_count,
            total_shard_bytes,
        })
    }
}

/// Verified open handle to a `TVQPACK` v1.0 directory (`package.verify.v1` / `package.stream_verify.v1`).
#[derive(Debug)]
pub struct VerifiedPackageHandle {
    package_dir: PathBuf,
    manifest: QuantManifest,
    root_digest: Digest,
    qidx: QidxTree,
    shards_by_id: BTreeMap<u64, ShardRecord>,
    shard_trees: BTreeMap<u64, MerkleTree4M>,
    engram_refs: BTreeMap<u32, EngramPageTableRef>,
    engram_leaf_tables: BTreeMap<u32, Arc<EngramLeafTable>>,
    leaf_cache_4m: VerifiedLeafCache4M,
}

/// Immutable, lock-free snapshot of an Engram small-page Merkle table anchored to the verified
/// package root, enabling Phase A background SSD reads + BLAKE3 Merkle verification completely
/// outside [`VerifiedPackageHandle`] mutex locks.
#[derive(Clone)]
pub struct EngramLockFreeVerifier {
    package_dir: PathBuf,
    relative_path: String,
    shard_id: u64,
    layer_id: u32,
    row_count: u64,
    page_bytes: u64,
    leaf_table: Arc<EngramLeafTable>,
}

impl EngramLockFreeVerifier {
    #[must_use]
    pub const fn row_count(&self) -> u64 {
        self.row_count
    }

    #[must_use]
    pub const fn page_bytes(&self) -> u64 {
        self.page_bytes
    }

    /// Gathers and cryptographically verifies `264 B` Engram rows using an isolated file handle
    /// and zero shared handle lock contention.
    pub fn gather_verified_rows(&self, row_ids: &[u64]) -> CoreResult<VerifiedEngramGather> {
        let mut file = open_safe_file_under(&self.package_dir, &self.relative_path)?;
        self.gather_verified_rows_from(&mut file, row_ids)
    }

    /// Gathers and cryptographically verifies `264 B` Engram rows from a caller-provided reader
    /// (e.g. a 16 KiB Direct-I/O / `F_NOCACHE` file handle) with zero shared lock contention.
    pub fn gather_verified_rows_from<R: Read + Seek>(
        &self,
        reader: &mut R,
        row_ids: &[u64],
    ) -> CoreResult<VerifiedEngramGather> {
        verify_and_gather_engram_rows(
            reader,
            self.shard_id,
            self.layer_id,
            self.row_count,
            self.page_bytes,
            row_ids,
            EngramPageAnchor::LeafTable(&self.leaf_table),
        )
    }
}

impl VerifiedPackageHandle {
    /// Verifies `quant.manifest.json`, capability gates, Ed25519 signature, `.qidx` root,
    /// shard lengths & Merkle tree anchors (`package.verify.v1`).
    pub fn open_and_verify(
        package_dir: &Path,
        supported_caps: &BTreeSet<String>,
        trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
        require_signature: bool,
    ) -> CoreResult<Self> {
        let manifest_bytes =
            read_safe_file_bounded(package_dir, MANIFEST_REL_PATH, MAX_ROOT_MANIFEST_BYTES + 1)?;
        let manifest = validate_manifest(&manifest_bytes, supported_caps, trusted_pubkeys)?;
        if require_signature && manifest.signature_key_id.is_none() {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "package.verify.v1",
                "manifest is unsigned while require_signature=true",
            ));
        }

        let mut shard_limits = BTreeMap::new();
        let mut shards_by_id = BTreeMap::new();
        let mut shard_trees = BTreeMap::new();
        for shard in &manifest.shards {
            let shard_file = open_safe_file_under(package_dir, &shard.relative_path)?;
            let meta = shard_file.metadata().map_err(|err| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "package.verify.v1",
                    format!(
                        "failed reading shard metadata `{}`: {err}",
                        shard.relative_path
                    ),
                )
            })?;
            if !meta.is_file() || meta.len() != shard.byte_len {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "package.verify.v1",
                    format!(
                        "shard `{}` length {} != manifest byte_len {}",
                        shard.relative_path,
                        meta.len(),
                        shard.byte_len
                    ),
                ));
            }
            let mrkl_rel = format!("integrity/shard_{:04}.mrkl", shard.shard_id);
            let mrkl_bytes =
                read_safe_file_bounded(package_dir, &mrkl_rel, MAX_MRKL_FILE_BYTES + 1).map_err(
                    |err| {
                        CoreError::quant(
                            QuantErrorCode::MerkleVerifyFailed,
                            "package.verify.v1",
                            format!("missing or unreadable shard Merkle tree `{mrkl_rel}`: {err}"),
                        )
                    },
                )?;
            if mrkl_bytes.len() > MAX_MRKL_FILE_BYTES {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "package.verify.v1",
                    format!("shard Merkle file `{mrkl_rel}` exceeds bounded size cap"),
                ));
            }
            let tree = MerkleTree4M::from_mrkl_bytes_verified(
                &mrkl_bytes,
                shard.shard_id,
                shard.byte_len,
                shard.merkle_root_4m,
            )?;
            shard_limits.insert(shard.shard_id, shard.byte_len);
            shards_by_id.insert(shard.shard_id, shard.clone());
            shard_trees.insert(shard.shard_id, tree);
        }

        let qidx_bytes =
            read_safe_file_bounded(package_dir, QIDX_REL_PATH, MAX_QIDX_FILE_BYTES + 1).map_err(
                |err| {
                    CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "package.verify.v1",
                        format!("failed reading `{QIDX_REL_PATH}`: {err}"),
                    )
                },
            )?;
        if qidx_bytes.len() > MAX_QIDX_FILE_BYTES {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "package.verify.v1",
                format!("`{QIDX_REL_PATH}` exceeds bounded size cap"),
            ));
        }
        let qidx = QidxTree::from_bytes_verified(
            &qidx_bytes,
            manifest.index_root_sha256,
            Some(&shard_limits),
        )?;

        let mut engram_refs = BTreeMap::new();
        let mut engram_leaf_tables = BTreeMap::new();
        for tbl in &manifest.engram_page_tables {
            let _ = open_safe_file_under(package_dir, &tbl.relative_path)?;
            let pmrk_rel = format!("integrity/engram_l{}.pmrk", tbl.layer_id);
            let pmrk_bytes = read_safe_file_bounded(
                package_dir,
                &pmrk_rel,
                MAX_PMRK_FILE_BYTES + 1,
            )
            .map_err(|err| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "package.verify.v1",
                    format!(
                        "missing or unreadable Engram small-page Merkle file `{pmrk_rel}`: {err}"
                    ),
                )
            })?;
            if pmrk_bytes.len() > MAX_PMRK_FILE_BYTES {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "package.verify.v1",
                    format!("Engram Merkle file `{pmrk_rel}` exceeds bounded size cap"),
                ));
            }
            let leaf_table = EngramLeafTable::from_pmrk_bytes_verified(
                &pmrk_bytes,
                tbl.shard_id,
                tbl.layer_id,
                tbl.row_count,
                tbl.page_bytes,
                tbl.small_page_root,
            )?;
            engram_refs.insert(tbl.layer_id, tbl.clone());
            engram_leaf_tables.insert(tbl.layer_id, Arc::new(leaf_table));
        }

        let root_digest = manifest.root_digest();
        Ok(Self {
            package_dir: package_dir.to_path_buf(),
            manifest,
            root_digest,
            qidx,
            shards_by_id,
            shard_trees,
            engram_refs,
            engram_leaf_tables,
            leaf_cache_4m: VerifiedLeafCache4M::new(),
        })
    }

    #[must_use]
    pub fn manifest(&self) -> &QuantManifest {
        &self.manifest
    }

    #[must_use]
    pub const fn root_digest(&self) -> Digest {
        self.root_digest
    }

    #[must_use]
    pub fn qidx(&self) -> &QidxTree {
        &self.qidx
    }

    #[must_use]
    pub fn package_dir(&self) -> &Path {
        &self.package_dir
    }

    pub(crate) fn shard_alignment(&self, shard_id: u64) -> CoreResult<AlignmentTier> {
        let shard = self.shards_by_id.get(&shard_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "VerifiedPackageHandle::shard_alignment",
                format!("shard {shard_id} missing from handle"),
            )
        })?;
        AlignmentTier::from_u64(shard.alignment)
    }

    /// Reads and cryptographically authenticates a segment by [`SegmentKey`] via
    /// `package.stream_verify.v1`.
    pub fn read_verified_segment(
        &mut self,
        key: &SegmentKey,
        cancel: Option<&CancelToken>,
    ) -> CoreResult<Vec<u8>> {
        let rec = self.qidx.lookup(key)?.ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "package.stream_verify.v1",
                format!("segment `{}` not found in .qidx", key.param_key_id),
            )
        })?;
        self.read_verified_record(&rec, cancel)
    }

    /// Reads and authenticates a known [`SegmentRecord`].
    pub fn read_verified_record(
        &mut self,
        rec: &SegmentRecord,
        cancel: Option<&CancelToken>,
    ) -> CoreResult<Vec<u8>> {
        if rec.payload_bytes > rec.aligned_bytes {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "package.stream_verify.v1",
                format!(
                    "untrusted segment `{}` has payload_bytes {} > aligned_bytes {}",
                    rec.param_key_id, rec.payload_bytes, rec.aligned_bytes
                ),
            ));
        }
        let shard = self.shards_by_id.get(&rec.shard_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "package.stream_verify.v1",
                format!("missing shard {}", rec.shard_id),
            )
        })?;
        let end_off = rec
            .offset_bytes
            .checked_add(rec.aligned_bytes)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "package.stream_verify.v1",
                    "segment offset + aligned_bytes overflow",
                )
            })?;
        if end_off > shard.byte_len {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "package.stream_verify.v1",
                format!(
                    "segment `{}` range {}..{} exceeds shard {} length {}",
                    rec.param_key_id, rec.offset_bytes, end_off, shard.shard_id, shard.byte_len
                ),
            ));
        }
        let tree = self.shard_trees.get(&rec.shard_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "package.stream_verify.v1",
                format!("missing Merkle tree for shard {}", rec.shard_id),
            )
        })?;
        let mut file = open_safe_file_under(&self.package_dir, &shard.relative_path)?;
        let aligned_buf = stream_verify_slice_4m(
            &mut file,
            shard.shard_id,
            shard.byte_len,
            shard.merkle_root_4m,
            tree,
            rec.offset_bytes,
            rec.aligned_bytes,
            Some(&mut self.leaf_cache_4m),
            cancel,
        )?;
        let payload_len = usize::try_from(rec.payload_bytes).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "package.stream_verify.v1",
                "payload_bytes exceeds usize",
            )
        })?;
        if payload_len > aligned_buf.len() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "package.stream_verify.v1",
                "payload_bytes exceeds verified aligned buffer length",
            ));
        }
        if aligned_buf[payload_len..].iter().any(|&b| b != 0) {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "package.stream_verify.v1",
                "non-zero alignment padding detected in segment",
            ));
        }
        let payload = aligned_buf[..payload_len].to_vec();
        if Digest::hash_raw(&payload) != rec.content_sha256 {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "package.stream_verify.v1",
                format!("segment `{}` content_sha256 mismatch", rec.param_key_id),
            ));
        }
        Ok(payload)
    }

    /// Reads and 4 MiB Merkle-verifies a subslice `[sub_offset..sub_offset + sub_len]` within a
    /// verified [`SegmentRecord`] without materializing the entire tensor (ideal for single-row
    /// embedding lookups in multi-gigabyte `embed.weight` segments).
    pub fn read_verified_subslice(
        &mut self,
        rec: &SegmentRecord,
        sub_offset: u64,
        sub_len: u64,
        cancel: Option<&CancelToken>,
    ) -> CoreResult<Vec<u8>> {
        let sub_end = sub_offset.checked_add(sub_len).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "package.stream_verify.v1",
                "subslice offset + len overflow",
            )
        })?;
        if sub_end > rec.payload_bytes {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "package.stream_verify.v1",
                format!(
                    "subslice {}..{} exceeds segment `{}` payload_bytes {}",
                    sub_offset, sub_end, rec.param_key_id, rec.payload_bytes
                ),
            ));
        }
        let shard = self.shards_by_id.get(&rec.shard_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "package.stream_verify.v1",
                format!("missing shard {}", rec.shard_id),
            )
        })?;
        let abs_off = rec.offset_bytes.checked_add(sub_offset).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "package.stream_verify.v1",
                "subslice shard offset overflow",
            )
        })?;
        let tree = self.shard_trees.get(&rec.shard_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "package.stream_verify.v1",
                format!("missing Merkle tree for shard {}", rec.shard_id),
            )
        })?;
        let mut file = open_safe_file_under(&self.package_dir, &shard.relative_path)?;
        stream_verify_slice_4m(
            &mut file,
            shard.shard_id,
            shard.byte_len,
            shard.merkle_root_4m,
            tree,
            abs_off,
            sub_len,
            Some(&mut self.leaf_cache_4m),
            cancel,
        )
    }

    /// Performs full offline verification of every 4 MiB shard tree, every Engram small-page tree,
    /// AND every `.qidx` regular segment's `content_sha256` and zero alignment padding (`A2-M1`).
    pub fn verify_all_shards_full(&self, cancel: Option<&CancelToken>) -> CoreResult<()> {
        for shard in &self.manifest.shards {
            let mut file = open_safe_file_under(&self.package_dir, &shard.relative_path)?;
            let tree =
                reopen_and_verify_shard_4m_file(&mut file, shard.shard_id, shard.byte_len, cancel)?;
            if tree.root() != shard.merkle_root_4m {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "VerifiedPackageHandle::verify_all_shards_full",
                    format!("shard {} full 4 MiB Merkle root mismatch", shard.shard_id),
                ));
            }
        }
        // Group `.qidx` records by shard_id and stream-verify each segment's content_sha256 and
        // zero alignment padding (A2-M1).
        let mut by_shard: BTreeMap<u64, Vec<&SegmentRecord>> = BTreeMap::new();
        for rec in self.qidx.records() {
            by_shard.entry(rec.shard_id).or_default().push(rec);
        }
        let mut scratch = vec![0_u8; 64 * 1024];
        for (shard_id, recs) in by_shard {
            let shard = self.shards_by_id.get(&shard_id).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "VerifiedPackageHandle::verify_all_shards_full",
                    format!("segment references missing shard {shard_id}"),
                )
            })?;
            let mut file = open_safe_file_under(&self.package_dir, &shard.relative_path)?;
            for rec in recs {
                check_cancel(cancel, "VerifiedPackageHandle::verify_all_shards_full")?;
                if rec.payload_bytes > rec.aligned_bytes {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "VerifiedPackageHandle::verify_all_shards_full",
                        format!(
                            "segment `{}` payload_bytes {} > aligned_bytes {}",
                            rec.param_key_id, rec.payload_bytes, rec.aligned_bytes
                        ),
                    ));
                }
                let end_off = rec
                    .offset_bytes
                    .checked_add(rec.aligned_bytes)
                    .ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::BlockGeometry,
                            "VerifiedPackageHandle::verify_all_shards_full",
                            "segment span overflow",
                        )
                    })?;
                if end_off > shard.byte_len {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "VerifiedPackageHandle::verify_all_shards_full",
                        format!(
                            "segment `{}` span exceeds shard {} len",
                            rec.param_key_id, shard_id
                        ),
                    ));
                }
                file.seek(SeekFrom::Start(rec.offset_bytes))
                    .map_err(|err| {
                        CoreError::quant(
                            QuantErrorCode::IoAlignmentOrShortRead,
                            "VerifiedPackageHandle::verify_all_shards_full",
                            format!("seek failed for segment `{}`: {err}", rec.param_key_id),
                        )
                    })?;
                let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
                let mut rem = rec.payload_bytes;
                while rem > 0 {
                    let take = (rem as usize).min(scratch.len());
                    file.read_exact(&mut scratch[..take]).map_err(|err| {
                        CoreError::quant(
                            QuantErrorCode::IoAlignmentOrShortRead,
                            "VerifiedPackageHandle::verify_all_shards_full",
                            format!("short read in segment `{}`: {err}", rec.param_key_id),
                        )
                    })?;
                    sha2::Digest::update(&mut hasher, &scratch[..take]);
                    rem -= take as u64;
                }
                let mut digest_bytes = [0_u8; 32];
                digest_bytes.copy_from_slice(&sha2::Digest::finalize(hasher));
                if Digest(digest_bytes) != rec.content_sha256 {
                    return Err(CoreError::quant(
                        QuantErrorCode::MerkleVerifyFailed,
                        "VerifiedPackageHandle::verify_all_shards_full",
                        format!("segment `{}` content_sha256 mismatch", rec.param_key_id),
                    ));
                }
                let mut pad_rem = rec.aligned_bytes - rec.payload_bytes;
                while pad_rem > 0 {
                    let take = (pad_rem as usize).min(scratch.len());
                    file.read_exact(&mut scratch[..take]).map_err(|err| {
                        CoreError::quant(
                            QuantErrorCode::IoAlignmentOrShortRead,
                            "VerifiedPackageHandle::verify_all_shards_full",
                            format!(
                                "short read in segment `{}` padding: {err}",
                                rec.param_key_id
                            ),
                        )
                    })?;
                    if scratch[..take].iter().any(|&b| b != 0) {
                        return Err(CoreError::quant(
                            QuantErrorCode::MerkleVerifyFailed,
                            "VerifiedPackageHandle::verify_all_shards_full",
                            format!(
                                "non-zero alignment padding in segment `{}`",
                                rec.param_key_id
                            ),
                        ));
                    }
                    pad_rem -= take as u64;
                }
            }
        }
        for tbl in &self.manifest.engram_page_tables {
            let mut file = open_safe_file_under(&self.package_dir, &tbl.relative_path)?;
            let geom = EngramPageGeometry::compute(tbl.row_count, tbl.page_bytes)?;
            reopen_and_verify_engram_small_pages_file(
                &mut file,
                tbl.shard_id,
                tbl.layer_id,
                geom,
                tbl.small_page_root,
            )?;
        }
        Ok(())
    }

    /// Gathers and cryptographically verifies Engram `264 B` rows for `layer_id` (`engram.verify_pages.v1`)
    /// using the O(1) root-anchored resident [`EngramLeafTable`].
    pub fn gather_verified_engram_rows(
        &self,
        layer_id: u32,
        row_ids: &[u64],
    ) -> CoreResult<VerifiedEngramGather> {
        let tbl = self.engram_refs.get(&layer_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "engram.verify_pages.v1",
                format!("no EngramPageTableRef for layer {layer_id}"),
            )
        })?;
        let leaf_table = self.engram_leaf_tables.get(&layer_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "engram.verify_pages.v1",
                format!("missing EngramLeafTable for layer {layer_id}"),
            )
        })?;
        let mut file = open_safe_file_under(&self.package_dir, &tbl.relative_path)?;
        verify_and_gather_engram_rows(
            &mut file,
            tbl.shard_id,
            tbl.layer_id,
            tbl.row_count,
            tbl.page_bytes,
            row_ids,
            EngramPageAnchor::LeafTable(leaf_table.as_ref()),
        )
    }

    /// Exports an immutable, lock-free [`EngramLockFreeVerifier`] snapshot for `layer_id` so
    /// background prefetch threads execute Phase A SSD I/O + BLAKE3 Merkle verification without
    /// acquiring any lock on [`VerifiedPackageHandle`].
    pub fn engram_lockfree_verifier(&self, layer_id: u32) -> CoreResult<EngramLockFreeVerifier> {
        let tbl = self.engram_refs.get(&layer_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "engram.verify_pages.v1",
                format!("no EngramPageTableRef for layer {layer_id}"),
            )
        })?;
        let leaf_table = self.engram_leaf_tables.get(&layer_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "engram.verify_pages.v1",
                format!("missing EngramLeafTable for layer {layer_id}"),
            )
        })?;
        Ok(EngramLockFreeVerifier {
            package_dir: self.package_dir.clone(),
            relative_path: tbl.relative_path.clone(),
            shard_id: tbl.shard_id,
            layer_id: tbl.layer_id,
            row_count: tbl.row_count,
            page_bytes: tbl.page_bytes,
            leaf_table: Arc::clone(leaf_table),
        })
    }
}

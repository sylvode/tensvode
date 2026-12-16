//! `TVQPACK` v1.0 transactional container builder (`package.seal.v1`), verifier
//! (`package.verify.v1`), streaming Merkle reader (`package.stream_verify.v1`),
//! and re-exports of Delta/Standalone materialization & path guards (§7.1, §7.2, Q18, Q71, Q74).

pub use crate::delta::{
    DELTA_PARENT_VERIFY_EXIT_CODE, materialize_standalone, seal_delta_from_parent,
};
pub use crate::fs_publish::open_safe_path_under;

use ed25519_dalek::SigningKey;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{CancelToken, Digest};
use tensvode_quant_ir::QuantBindingTable;

use crate::fs_publish::{
    StagingDirGuard, check_cancel, publish_directory_exclusive, read_bounded_file,
    reopen_and_verify_engram_small_pages, reopen_and_verify_shard_4m, sync_directory,
    write_aligned_shard, write_and_verify_engram_shard, write_file_fsync,
};
use crate::manifest::{
    AlignmentTier, ENGRAM_PAGES_CAPABILITY, EngramPageTableRef, MAX_ROOT_MANIFEST_BYTES,
    ParentDependency, QuantManifest, ShardRecord, TVQPACK_MAGIC, TVQPACK_MAJOR_VERSION,
    TVQPACK_MINOR_VERSION, validate_manifest,
};
use crate::merkle::{
    EngramPageAnchor, EngramPageGeometry, EngramSmallPageTree, MerkleTree4M, VerifiedEngramGather,
    VerifiedLeafCache4M, stream_verify_slice_4m, verify_and_gather_engram_rows,
};
use crate::qidx::{QidxTree, SegmentKey, SegmentRecord};

/// Canonical relative path of the root manifest inside a `TVQPACK` directory.
pub const MANIFEST_REL_PATH: &str = "quant.manifest.json";
/// Canonical relative path of the bounded B-Tree segment index.
pub const QIDX_REL_PATH: &str = "index/segments.qidx";

static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Segment payload queued for packing by [`PackageBuilder`].
#[derive(Clone, Debug)]
pub struct SegmentInput {
    pub key: SegmentKey,
    pub alignment: AlignmentTier,
    pub payload: Vec<u8>,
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
    binding_table: Option<QuantBindingTable>,
    segments: Vec<SegmentInput>,
    engram_tables: Vec<EngramShardInput>,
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
        self.segments.push(SegmentInput {
            key,
            alignment,
            payload,
        });
        self
    }

    pub fn add_engram_table(&mut self, input: EngramShardInput) -> &mut Self {
        self.engram_tables.push(input);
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
                    available.insert(Digest::hash_raw(&seg.payload));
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

        let mut by_tier: BTreeMap<AlignmentTier, Vec<SegmentInput>> = BTreeMap::new();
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

        for (tier, mut list) in by_tier {
            check_cancel(cancel, "package.seal.v1")?;
            list.sort_by(|a, b| a.key.cmp(&b.key));
            let shard_id = next_shard_id;
            next_shard_id += 1;
            let align = tier.as_u64();
            let rel_path = format!("weights/shard_{shard_id:04}_a{align}.tvq");
            let abs_path = stage_root.join(&rel_path);

            let (written_len, recs) = write_aligned_shard(
                &abs_path,
                shard_id,
                align,
                &list,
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
            total_shard_bytes = total_shard_bytes.checked_add(written_len).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "package.seal.v1",
                    "total_shard_bytes u64 overflow",
                )
            })?;
            qidx_records.extend(recs);
        }

        self.engram_tables.sort_by_key(|e| e.layer_id);
        let mut engram_refs: Vec<EngramPageTableRef> = Vec::new();
        let mut seen_layers = BTreeSet::new();
        for tbl in self.engram_tables {
            check_cancel(cancel, "package.seal.v1")?;
            if !seen_layers.insert(tbl.layer_id) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "package.seal.v1",
                    format!("duplicate Engram layer_id {}", tbl.layer_id),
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
        sync_directory(&stage_root);

        check_cancel(cancel, "package.seal.v1")?;

        publish_directory_exclusive(&stage_root, out_dir, parent_dir, dest_name)?;
        stage_guard.disarm();
        sync_directory(parent_dir);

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
    engram_trees: BTreeMap<u32, EngramSmallPageTree>,
    leaf_cache_4m: VerifiedLeafCache4M,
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
        let manifest_path = open_safe_path_under(package_dir, MANIFEST_REL_PATH)?;
        let manifest_bytes = read_bounded_file(&manifest_path, MAX_ROOT_MANIFEST_BYTES + 1)?;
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
            let shard_path = open_safe_path_under(package_dir, &shard.relative_path)?;
            let meta = fs::metadata(&shard_path).map_err(|err| {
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
            let mrkl_path = open_safe_path_under(package_dir, &mrkl_rel).map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "package.verify.v1",
                    format!("missing shard Merkle tree `{mrkl_rel}`"),
                )
            })?;
            let mrkl_bytes = fs::read(&mrkl_path).map_err(|err| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "package.verify.v1",
                    format!("failed reading `{mrkl_rel}`: {err}"),
                )
            })?;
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

        let qidx_path = open_safe_path_under(package_dir, QIDX_REL_PATH)?;
        let qidx_bytes = fs::read(&qidx_path).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "package.verify.v1",
                format!("failed reading `{QIDX_REL_PATH}`: {err}"),
            )
        })?;
        let qidx = QidxTree::from_bytes_verified(
            &qidx_bytes,
            manifest.index_root_sha256,
            Some(&shard_limits),
        )?;

        let mut engram_refs = BTreeMap::new();
        let mut engram_trees = BTreeMap::new();
        for tbl in &manifest.engram_page_tables {
            let _ = open_safe_path_under(package_dir, &tbl.relative_path)?;
            let pmrk_rel = format!("integrity/engram_l{}.pmrk", tbl.layer_id);
            let pmrk_path = open_safe_path_under(package_dir, &pmrk_rel).map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "package.verify.v1",
                    format!("missing Engram small-page Merkle file `{pmrk_rel}`"),
                )
            })?;
            let pmrk_bytes = fs::read(&pmrk_path).map_err(|err| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "package.verify.v1",
                    format!("failed reading `{pmrk_rel}`: {err}"),
                )
            })?;
            let tree = EngramSmallPageTree::from_pmrk_bytes_verified(
                &pmrk_bytes,
                tbl.shard_id,
                tbl.layer_id,
                tbl.row_count,
                tbl.page_bytes,
                tbl.small_page_root,
            )?;
            engram_refs.insert(tbl.layer_id, tbl.clone());
            engram_trees.insert(tbl.layer_id, tree);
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
            engram_trees,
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
        let shard = self.shards_by_id.get(&rec.shard_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "package.stream_verify.v1",
                format!("missing shard {}", rec.shard_id),
            )
        })?;
        let tree = self.shard_trees.get(&rec.shard_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "package.stream_verify.v1",
                format!("missing Merkle tree for shard {}", rec.shard_id),
            )
        })?;
        let shard_path = open_safe_path_under(&self.package_dir, &shard.relative_path)?;
        let mut file = File::open(&shard_path).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "package.stream_verify.v1",
                format!("failed opening shard `{}`: {err}", shard.relative_path),
            )
        })?;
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

    /// Performs full offline verification of every 4 MiB shard tree and every Engram small-page tree.
    pub fn verify_all_shards_full(&self, cancel: Option<&CancelToken>) -> CoreResult<()> {
        for shard in &self.manifest.shards {
            let shard_path = open_safe_path_under(&self.package_dir, &shard.relative_path)?;
            let tree =
                reopen_and_verify_shard_4m(&shard_path, shard.shard_id, shard.byte_len, cancel)?;
            if tree.root() != shard.merkle_root_4m {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "VerifiedPackageHandle::verify_all_shards_full",
                    format!("shard {} full 4 MiB Merkle root mismatch", shard.shard_id),
                ));
            }
        }
        for tbl in &self.manifest.engram_page_tables {
            let shard_path = open_safe_path_under(&self.package_dir, &tbl.relative_path)?;
            let geom = EngramPageGeometry::compute(tbl.row_count, tbl.page_bytes)?;
            reopen_and_verify_engram_small_pages(
                &shard_path,
                tbl.shard_id,
                tbl.layer_id,
                geom,
                tbl.small_page_root,
            )?;
        }
        Ok(())
    }

    /// Gathers and cryptographically verifies Engram `264 B` rows for `layer_id` (`engram.verify_pages.v1`).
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
        let tree = self.engram_trees.get(&layer_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "engram.verify_pages.v1",
                format!("missing EngramSmallPageTree for layer {layer_id}"),
            )
        })?;
        let shard_path = open_safe_path_under(&self.package_dir, &tbl.relative_path)?;
        let mut file = File::open(&shard_path).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "engram.verify_pages.v1",
                format!("failed opening Engram shard `{}`: {err}", tbl.relative_path),
            )
        })?;
        verify_and_gather_engram_rows(
            &mut file,
            tbl.shard_id,
            tbl.layer_id,
            tbl.row_count,
            tbl.page_bytes,
            row_ids,
            EngramPageAnchor::Tree(tree),
        )
    }
}

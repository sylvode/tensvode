//! `tensvode-quant-pack` — `TVQPACK` v1.0 directory container, capability & Ed25519 signature
//! verification, bounded `.qidx` B-Tree segment index, dual-tree Merkle authentication
//! (4 MiB shard tree `0x00`/`0x01` + `tv.engram.pages.v1` small-page tree `0x20`/`0x21`),
//! atomic non-overwriting publish, Delta/Standalone materialization, hardware-bound discardable
//! repack caches, and read-only legacy artifact migration (`Q18`, `Q26`, `Q47`, `Q71`, `Q74`).

pub mod container;
pub mod delta;
pub mod engram_pages;
pub mod fs_publish;
pub mod manifest;
pub mod merkle;
pub mod migrate;
pub mod qidx;
mod qidx_codec;
pub mod repack_cache;
mod strict_json;

#[cfg(test)]
mod tests;

pub use container::{
    DEFAULT_MAX_WEIGHT_SHARD_BYTES, DELTA_PARENT_VERIFY_EXIT_CODE, EngramLockFreeVerifier,
    EngramShardInput, EngramShardSource, MANIFEST_REL_PATH, PackageBuilder, QIDX_REL_PATH,
    SealedPackageSummary, SegmentInput, SegmentPayload, SegmentSource, VerifiedPackageHandle,
    materialize_standalone, materialize_standalone_chain, open_safe_path_under,
    seal_delta_from_parent, seal_delta_from_parent_sources,
};
pub use fs_publish::open_safe_file_under;
pub use manifest::{
    AlignmentTier, ENGRAM_PAGES_CAPABILITY, EngramPageTableRef, MAX_ROOT_MANIFEST_BYTES,
    ParentDependency, QuantManifest, SegmentRole, ShardRecord, TVQPACK_MAGIC,
    TVQPACK_MAJOR_VERSION, TVQPACK_MINOR_VERSION, validate_manifest, validate_manifest_semantics,
    validate_safe_rel_path,
};
pub use merkle::{
    ENGRAM_PAGE_4K, ENGRAM_PAGE_16K, ENGRAM_ROW_BYTES, ENGRAM_SCALE_ROW_BYTES,
    ENGRAM_SMALL_PAGE_INTERNAL_DOMAIN, ENGRAM_SMALL_PAGE_LEAF_DOMAIN, ENGRAM_WEIGHT_ROW_BYTES,
    EngramLeafTable, EngramPageAnchor, EngramPageGeometry, EngramPagedBuildOutput,
    EngramSmallPageTree, MERKLE_4M_INTERNAL_DOMAIN, MERKLE_4M_LEAF_DOMAIN, MERKLE_LEAF_4M_BYTES,
    MerkleProof, MerkleTree4M, VerifiedEngramGather, VerifiedLeafCache4M, build_4m_merkle_tree,
    build_4m_merkle_tree_from_bytes, build_engram_paged_shard_interleaved,
    engram_small_page_internal_hash, engram_small_page_leaf_hash, merkle_4m_internal_hash,
    merkle_4m_leaf_hash, stream_verify_slice_4m, verify_4m_leaf_proof,
    verify_and_gather_engram_rows, verify_and_gather_engram_rows_with_geometry,
};
pub use migrate::{
    LegacyFormatKind, MIGRATE_LEDGER_SCHEMA, MigrateAction, MigrateLedger, MigrateLedgerEntry,
    MigrateRequest, RollbackTarget, migrate_legacy_file_to_package, verify_legacy_rollback_target,
    verify_package_rollback_target,
};
pub use qidx::{
    MAX_QIDX_DEPTH, MAX_QIDX_PAGE_BYTES, QIDX_MAGIC, QidxTree, SegmentKey, SegmentRecord,
};
pub use repack_cache::{
    CachedRepackedSlab, DeviceRepackCache, PackCacheKey, RepackCacheEntryMeta, inverse_repack_kind,
};
pub use tensvode_quant_core::{
    CancelToken, CoreError, CoreResult, Digest, QuantErrorCode, StreamingDigest,
};
pub use tensvode_quant_ir::{ParamKey, QuantBindingTable};

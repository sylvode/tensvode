//! Discardable device repack cache keyed by `(package_root_digest, chip_fingerprint,
//! driver_version, alignment_bytes)` stored strictly outside the immutable source package
//! (§7.1, Q26).

use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_codec::{RepackKind, layout_repack};
use tensvode_quant_core::{CanonicalEncoder, Digest, checked_align_up};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};

use crate::manifest::AlignmentTier;

const PACK_CACHE_KEY_DOMAIN: &str = "pack_cache_key";

/// Hardware- and driver-bound key for discardable device repack caches (Q26).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackCacheKey {
    pub package_root_digest: Digest,
    pub chip_fingerprint: String,
    pub driver_version: String,
    pub alignment_bytes: u64,
}

impl PackCacheKey {
    /// Validates package anchor, non-empty hardware/driver identifiers, and alignment tier.
    pub fn validate(&self) -> CoreResult<()> {
        if self.package_root_digest == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "PackCacheKey::validate",
                "package_root_digest must be non-zero",
            ));
        }
        validate_non_empty_id("PackCacheKey.chip_fingerprint", &self.chip_fingerprint)?;
        validate_no_host_path("PackCacheKey.chip_fingerprint", &self.chip_fingerprint)?;
        validate_non_empty_id("PackCacheKey.driver_version", &self.driver_version)?;
        validate_no_host_path("PackCacheKey.driver_version", &self.driver_version)?;
        let _ = AlignmentTier::from_u64(self.alignment_bytes)?;
        Ok(())
    }

    /// Computes canonical `TVQ1:pack_cache_key` SHA-256 digest.
    #[must_use]
    pub fn digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        enc.write_digest(&self.package_root_digest);
        enc.write_str(&self.chip_fingerprint);
        enc.write_str(&self.driver_version);
        enc.write_u64(self.alignment_bytes);
        enc.finish_domain(PACK_CACHE_KEY_DOMAIN)
    }
}

/// Metadata sidecar stored alongside each cached repacked slab.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepackCacheEntryMeta {
    pub cache_key: PackCacheKey,
    pub cache_key_digest: Digest,
    pub segment_id: String,
    pub repack_tag: String,
    pub source_canonical_sha256: Digest,
    pub repacked_payload_len: u64,
    pub aligned_slab_len: u64,
    pub slab_sha256: Digest,
}

/// Verified aligned repacked slab loaded from [`DeviceRepackCache`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedRepackedSlab {
    pub meta: RepackCacheEntryMeta,
    pub aligned_bytes: Vec<u8>,
}

impl CachedRepackedSlab {
    /// Returns the logical repacked payload bytes (excluding zero alignment tail padding).
    #[must_use]
    pub fn payload(&self) -> &[u8] {
        &self.aligned_bytes[..self.meta.repacked_payload_len as usize]
    }
}

/// Returns the exact mathematical inverse of a [`RepackKind`].
#[must_use]
pub const fn inverse_repack_kind(kind: RepackKind) -> RepackKind {
    match kind {
        RepackKind::Q6kLinearToInterleaved => RepackKind::Q6kInterleavedToLinear,
        RepackKind::Q6kInterleavedToLinear => RepackKind::Q6kLinearToInterleaved,
        RepackKind::Q40AdjacentToSplitHalf => RepackKind::Q40SplitHalfToAdjacent,
        RepackKind::Q40SplitHalfToAdjacent => RepackKind::Q40AdjacentToSplitHalf,
    }
}

const fn repack_kind_tag(kind: RepackKind) -> &'static str {
    match kind {
        RepackKind::Q6kLinearToInterleaved => "q6k_linear_to_interleaved.v1",
        RepackKind::Q6kInterleavedToLinear => "q6k_interleaved_to_linear.v1",
        RepackKind::Q40AdjacentToSplitHalf => "q40_adjacent_to_split_half.v1",
        RepackKind::Q40SplitHalfToAdjacent => "q40_split_half_to_adjacent.v1",
    }
}

/// Discardable package-external cache storing verified lossless aligned device slabs (Q26).
#[derive(Clone, Debug)]
pub struct DeviceRepackCache {
    cache_root: PathBuf,
}

impl DeviceRepackCache {
    /// Opens or initializes a discardable repack cache at `cache_root`.
    pub fn new(cache_root: PathBuf) -> CoreResult<Self> {
        fs::create_dir_all(&cache_root).map_err(|err| {
            CoreError::IoError(format!("failed creating repack cache dir: {err}"))
        })?;
        Ok(Self { cache_root })
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.cache_root
    }

    /// Enforces §7.1: device repack cache MUST live strictly outside the immutable source package.
    pub fn ensure_outside_package(&self, package_dir: &Path) -> CoreResult<()> {
        let pkg_canon = fs::canonicalize(package_dir).unwrap_or_else(|_| package_dir.to_path_buf());
        let cache_canon =
            fs::canonicalize(&self.cache_root).unwrap_or_else(|_| self.cache_root.clone());
        if cache_canon == pkg_canon || cache_canon.starts_with(&pkg_canon) {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "DeviceRepackCache::ensure_outside_package",
                "device repack cache must reside outside the immutable source TVQPACK directory",
            ));
        }
        Ok(())
    }

    /// Losslessly repacks `canonical_bytes` using `layout.repack.v1`, verifies exact byte-for-byte
    /// roundtrip invertibility, zero-pads to `key.alignment_bytes`, and stores the verified slab.
    pub fn put_repacked_slab(
        &self,
        key: &PackCacheKey,
        segment_id: &str,
        kind: RepackKind,
        canonical_bytes: &[u8],
    ) -> CoreResult<RepackCacheEntryMeta> {
        let repacked = layout_repack(kind, canonical_bytes)?;
        let inv = inverse_repack_kind(kind);
        self.put_custom_repacked_slab(
            key,
            segment_id,
            repack_kind_tag(kind),
            canonical_bytes,
            &repacked,
            |buf| layout_repack(inv, buf),
        )
    }

    /// Stores a custom repacked slab after proving lossless bit-exact invertibility via `inverse_fn`.
    ///
    /// Rejects any lossy transformation pretending to be a layout repack with
    /// [`QuantErrorCode::LossyNotAuthorized`] (exit 59, Q26).
    pub fn put_custom_repacked_slab<F>(
        &self,
        key: &PackCacheKey,
        segment_id: &str,
        repack_tag: &str,
        canonical_bytes: &[u8],
        repacked_bytes: &[u8],
        inverse_fn: F,
    ) -> CoreResult<RepackCacheEntryMeta>
    where
        F: FnOnce(&[u8]) -> CoreResult<Vec<u8>>,
    {
        key.validate()?;
        validate_non_empty_id("DeviceRepackCache.segment_id", segment_id)?;
        validate_no_host_path("DeviceRepackCache.segment_id", segment_id)?;
        validate_non_empty_id("DeviceRepackCache.repack_tag", repack_tag)?;

        if canonical_bytes.is_empty() || repacked_bytes.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "DeviceRepackCache::put_custom_repacked_slab",
                "repack payload must be non-empty",
            ));
        }

        let source_canonical_sha256 = Digest::hash_raw(canonical_bytes);
        let roundtrip = inverse_fn(repacked_bytes)?;
        if roundtrip != canonical_bytes || Digest::hash_raw(&roundtrip) != source_canonical_sha256 {
            return Err(CoreError::quant(
                QuantErrorCode::LossyNotAuthorized,
                "DeviceRepackCache::put_custom_repacked_slab",
                "repack transform failed lossless inverse check; refusing lossy repack in cache",
            ));
        }

        let payload_len = repacked_bytes.len() as u64;
        let aligned_len = checked_align_up(payload_len, key.alignment_bytes)?;
        let mut aligned_slab = vec![0_u8; aligned_len as usize];
        aligned_slab[..repacked_bytes.len()].copy_from_slice(repacked_bytes);
        let slab_sha256 = Digest::hash_raw(&aligned_slab);

        let cache_key_digest = key.digest();
        let meta = RepackCacheEntryMeta {
            cache_key: key.clone(),
            cache_key_digest,
            segment_id: segment_id.to_owned(),
            repack_tag: repack_tag.to_owned(),
            source_canonical_sha256,
            repacked_payload_len: payload_len,
            aligned_slab_len: aligned_len,
            slab_sha256,
        };

        let (bucket_dir, slab_path, meta_path) = self.entry_paths(&cache_key_digest, segment_id);
        fs::create_dir_all(&bucket_dir)
            .map_err(|err| CoreError::IoError(format!("failed creating cache bucket: {err}")))?;
        let meta_bytes = serde_json::to_vec_pretty(&meta).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "DeviceRepackCache::put",
                format!("meta serialization failed: {err}"),
            )
        })?;
        atomic_write_file(&slab_path, &aligned_slab)?;
        atomic_write_file(&meta_path, &meta_bytes)?;
        Ok(meta)
    }

    /// Looks up a verified repacked slab for `(key, segment_id, expected_canonical_sha256)`.
    ///
    /// Returns `Ok(None)` cleanly on cache miss (including cross-chip, cross-driver, or
    /// cross-alignment mismatch). Returns `MerkleVerifyFailed` (exit 62) if an existing
    /// cached slab is corrupted or tampered on disk.
    pub fn get_repacked_slab(
        &self,
        key: &PackCacheKey,
        segment_id: &str,
        expected_canonical_sha256: Digest,
    ) -> CoreResult<Option<CachedRepackedSlab>> {
        key.validate()?;
        validate_non_empty_id("DeviceRepackCache.segment_id", segment_id)?;
        let cache_key_digest = key.digest();
        let (_bucket_dir, slab_path, meta_path) = self.entry_paths(&cache_key_digest, segment_id);
        if !meta_path.is_file() || !slab_path.is_file() {
            return Ok(None);
        }

        let meta_raw = fs::read(&meta_path)
            .map_err(|err| CoreError::IoError(format!("failed reading cache meta: {err}")))?;
        let meta: RepackCacheEntryMeta = serde_json::from_slice(&meta_raw).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "DeviceRepackCache::get_repacked_slab",
                format!("corrupted repack cache metadata: {err}"),
            )
        })?;

        if meta.cache_key != *key
            || meta.cache_key_digest != cache_key_digest
            || meta.segment_id != segment_id
            || meta.source_canonical_sha256 != expected_canonical_sha256
        {
            return Ok(None);
        }

        let slab_bytes = fs::read(&slab_path)
            .map_err(|err| CoreError::IoError(format!("failed reading cache slab: {err}")))?;
        if slab_bytes.len() as u64 != meta.aligned_slab_len
            || !meta.aligned_slab_len.is_multiple_of(key.alignment_bytes)
            || meta.repacked_payload_len > meta.aligned_slab_len
        {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "DeviceRepackCache::get_repacked_slab",
                "cached slab length or alignment mismatch",
            ));
        }
        if slab_bytes[meta.repacked_payload_len as usize..]
            .iter()
            .any(|&b| b != 0)
        {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "DeviceRepackCache::get_repacked_slab",
                "non-zero tail padding in cached repack slab",
            ));
        }
        if Digest::hash_raw(&slab_bytes) != meta.slab_sha256 {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "DeviceRepackCache::get_repacked_slab",
                "cached repack slab SHA-256 verification failed",
            ));
        }

        Ok(Some(CachedRepackedSlab {
            meta,
            aligned_bytes: slab_bytes,
        }))
    }

    /// Discards the entire derived repack cache without modifying any source package.
    pub fn discard_all(&self) -> CoreResult<()> {
        if self.cache_root.exists() {
            fs::remove_dir_all(&self.cache_root).map_err(|err| {
                CoreError::IoError(format!("failed discarding repack cache: {err}"))
            })?;
        }
        Ok(())
    }

    fn entry_paths(&self, key_digest: &Digest, segment_id: &str) -> (PathBuf, PathBuf, PathBuf) {
        let bucket = self.cache_root.join(key_digest.to_hex());
        let seg_hash = Digest::hash_domain("repack_seg", segment_id.as_bytes()).to_hex();
        let slab = bucket.join(format!("{seg_hash}.slab"));
        let meta = bucket.join(format!("{seg_hash}.meta.json"));
        (bucket, slab, meta)
    }
}

fn atomic_write_file(dest: &Path, data: &[u8]) -> CoreResult<()> {
    static CACHE_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = CACHE_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dest.with_extension(format!("tmp.{}.{seq}", std::process::id()));
    {
        let mut f = File::create(&tmp)
            .map_err(|err| CoreError::IoError(format!("failed creating cache temp file: {err}")))?;
        f.write_all(data)
            .map_err(|err| CoreError::IoError(format!("failed writing cache temp file: {err}")))?;
        f.sync_all()
            .map_err(|err| CoreError::IoError(format!("failed fsyncing cache temp file: {err}")))?;
    }
    fs::rename(&tmp, dest)
        .map_err(|err| CoreError::IoError(format!("failed publishing cache file: {err}")))?;
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        crate::fs_publish::sync_directory(parent)?;
    }
    Ok(())
}

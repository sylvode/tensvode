//! `tensvode-export-layout` — Separate hardware-prepacked artifact variant generator (`TVPK` v1,
//! 16KB Apple Silicon `bytesNoCopy` page alignment & AVX-512 / Tensor Core micro-panel tiling),
//! hardware/driver/alignment-bound package-external repack caches (`Q26`), and verified `TVQPACK`
//! v1.0 symmetric-int container sealing/reading helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use tensvode_core_dtype::f16_to_f32;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_loader_layout::{
    PREPACK_FORMAT_VERSION, PREPACK_MAGIC, parse_prepacked_variant, repack_f32_into_tiles,
};
pub use tensvode_quant_pack::{
    AlignmentTier, CachedRepackedSlab, CancelToken, DeviceRepackCache, Digest, PackCacheKey,
    PackageBuilder, ParentDependency, RepackCacheEntryMeta, SealedPackageSummary, SegmentKey,
    SegmentRole, VerifiedPackageHandle, inverse_repack_kind,
};

#[must_use]
pub const fn align_up_offset(offset: usize, alignment: usize) -> usize {
    let mask = alignment.saturating_sub(1);
    (offset + mask) & !mask
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrepackTargetSpec {
    pub target_arch_tag: String,
    /// Required OS VM page alignment (e.g., `16384` for Apple Silicon Metal `bytesNoCopy`, `4096` for Linux x86_64/CUDA).
    pub page_align: u32,
    pub tile_m: u16,
    pub tile_n: u16,
}

impl PrepackTargetSpec {
    #[must_use]
    pub fn apple_silicon_16k() -> Self {
        Self {
            target_arch_tag: "apple-m-16k-simd32".to_string(),
            page_align: 16_384,
            tile_m: 8,
            tile_n: 8,
        }
    }

    #[must_use]
    pub fn x86_avx512_4k() -> Self {
        Self {
            target_arch_tag: "x86_64-avx512-zmm16".to_string(),
            page_align: 4_096,
            tile_m: 6,
            tile_n: 16,
        }
    }
}

/// Repacks `[rows, cols]` row-major FP32 weights into `(tile_m, tile_n)` micro-panels and wraps them
/// inside a page-aligned `TVPK` v1 prepacked variant container verified immediately via `parse_prepacked_variant`!
pub fn build_prepacked_tvpk_variant(
    row_major_f32: &[f32],
    rows: usize,
    cols: usize,
    spec: &PrepackTargetSpec,
) -> CoreResult<Vec<u8>> {
    let align = spec.page_align as usize;
    if align == 0
        || !align.is_power_of_two()
        || spec.target_arch_tag.is_empty()
        || spec.target_arch_tag.len() > 128
    {
        return Err(CoreError::Config(
            "invalid PrepackTargetSpec alignment or arch_tag",
        ));
    }

    let (tiled, _padded_r, _padded_c) = repack_f32_into_tiles(
        row_major_f32,
        rows,
        cols,
        spec.tile_m as usize,
        spec.tile_n as usize,
    )?;
    let payload_len = tiled
        .len()
        .checked_mul(4)
        .ok_or(CoreError::InvalidLayout("TVPK payload byte overflow"))?;
    let payload_len_u32 = u32::try_from(payload_len)
        .map_err(|_| CoreError::InvalidLayout("TVPK payload exceeds u32"))?;

    let tag_bytes = spec.target_arch_tag.as_bytes();
    let header_unaligned_len = 24 + tag_bytes.len();
    let payload_offset = align_up_offset(header_unaligned_len, align);

    let mut out = Vec::with_capacity(payload_offset + payload_len);
    out.extend_from_slice(PREPACK_MAGIC);
    out.extend_from_slice(&PREPACK_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&spec.page_align.to_le_bytes());
    out.extend_from_slice(&spec.tile_m.to_le_bytes());
    out.extend_from_slice(&spec.tile_n.to_le_bytes());
    out.extend_from_slice(&(tag_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload_len_u32.to_le_bytes());
    out.extend_from_slice(tag_bytes);
    out.resize(payload_offset, 0_u8);

    for &v in &tiled {
        if !v.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite weight rejected in build_prepacked_tvpk_variant",
            ));
        }
        out.extend_from_slice(&v.to_le_bytes());
    }

    // Immediate round-trip structural verification through `loader-layout`!
    let (hdr, slice) = parse_prepacked_variant(&out, &spec.target_arch_tag)?;
    if hdr.payload_offset % align != 0 || slice.len() != payload_len {
        return Err(CoreError::ArtifactCorrupted(
            "TVPK self-validation failed page alignment check",
        ));
    }
    Ok(out)
}

/// Hardware/driver/alignment-bound repack cache strictly external to an immutable source package (`Q26`).
#[derive(Clone, Debug)]
pub struct PackageRepackCacheBinding {
    pub source_package_dir: PathBuf,
    pub cache_key: PackCacheKey,
    pub cache: DeviceRepackCache,
}

impl PackageRepackCacheBinding {
    /// Binds a discardable [`DeviceRepackCache`] keyed by `(package_root_digest, chip_fingerprint,
    /// driver_version, alignment_bytes)` strictly outside `source_package_dir` (`Q26`).
    pub fn bind_outside_package(
        source_package_dir: &Path,
        cache_root: &Path,
        package_root_digest: Digest,
        chip_fingerprint: impl Into<String>,
        driver_version: impl Into<String>,
        alignment_bytes: u64,
    ) -> CoreResult<Self> {
        let cache_key = PackCacheKey {
            package_root_digest,
            chip_fingerprint: chip_fingerprint.into(),
            driver_version: driver_version.into(),
            alignment_bytes,
        };
        cache_key.validate()?;
        let cache = DeviceRepackCache::new(cache_root.to_path_buf())?;
        cache.ensure_outside_package(source_package_dir)?;
        Ok(Self {
            source_package_dir: source_package_dir.to_path_buf(),
            cache_key,
            cache,
        })
    }

    /// Looks up or losslessly builds & caches a page-aligned `TVPK` micro-panel slab outside
    /// the immutable source package, verifying exact bit-for-bit inverse unpacking (`Q26`).
    pub fn get_or_build_tvpk_slab(
        &self,
        segment_id: &str,
        row_major_f32: &[f32],
        rows: usize,
        cols: usize,
        spec: &PrepackTargetSpec,
    ) -> CoreResult<CachedRepackedSlab> {
        if u64::from(spec.page_align) != self.cache_key.alignment_bytes {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "PackageRepackCacheBinding::get_or_build_tvpk_slab",
                format!(
                    "PrepackTargetSpec page_align={} != cache_key alignment_bytes={}",
                    spec.page_align, self.cache_key.alignment_bytes
                ),
            ));
        }
        let mut canonical_bytes = Vec::with_capacity(row_major_f32.len() * 4);
        for &v in row_major_f32 {
            if !v.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "PackageRepackCacheBinding::get_or_build_tvpk_slab",
                    "non-finite weight rejected prior to repack cache store",
                ));
            }
            canonical_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let canonical_sha = Digest::hash_raw(&canonical_bytes);
        if let Some(hit) =
            self.cache
                .get_repacked_slab(&self.cache_key, segment_id, canonical_sha)?
        {
            return Ok(hit);
        }
        let tvpk = build_prepacked_tvpk_variant(row_major_f32, rows, cols, spec)?;
        let arch = spec.target_arch_tag.clone();
        let _meta = self.cache.put_custom_repacked_slab(
            &self.cache_key,
            segment_id,
            &arch,
            &canonical_bytes,
            &tvpk,
            |repacked| unpack_tvpk_to_row_major_le_bytes(repacked, rows, cols, &arch),
        )?;
        self.cache
            .get_repacked_slab(&self.cache_key, segment_id, canonical_sha)?
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "PackageRepackCacheBinding::get_or_build_tvpk_slab",
                    "cached TVPK slab disappeared immediately after store",
                )
            })
    }

    /// Looks up a previously cached slab without rebuilding on miss.
    pub fn get_slab(
        &self,
        segment_id: &str,
        expected_canonical_sha256: Digest,
    ) -> CoreResult<Option<CachedRepackedSlab>> {
        self.cache
            .get_repacked_slab(&self.cache_key, segment_id, expected_canonical_sha256)
    }

    /// Discards the derived repack cache without touching `source_package_dir`.
    pub fn discard_cache(&self) -> CoreResult<()> {
        self.cache.discard_all()
    }
}

fn unpack_tvpk_to_row_major_le_bytes(
    tvpk: &[u8],
    rows: usize,
    cols: usize,
    expected_arch_tag: &str,
) -> CoreResult<Vec<u8>> {
    let (hdr, payload) = parse_prepacked_variant(tvpk, expected_arch_tag)?;
    let tm = usize::from(hdr.tile_m);
    let tn = usize::from(hdr.tile_n);
    if tm == 0 || tn == 0 || !payload.len().is_multiple_of(4) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "unpack_tvpk_to_row_major_le_bytes",
            "invalid TVPK tile geometry or payload size",
        ));
    }
    let padded_r = rows.div_ceil(tm) * tm;
    let padded_c = cols.div_ceil(tn) * tn;
    let expected_floats = padded_r.saturating_mul(padded_c);
    if payload.len() != expected_floats.saturating_mul(4) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "unpack_tvpk_to_row_major_le_bytes",
            "TVPK payload length mismatch against padded tile count",
        ));
    }
    let mut out = vec![0_u8; rows * cols * 4];
    let mut tile_off = 0_usize;
    for r0 in (0..padded_r).step_by(tm) {
        for c0 in (0..padded_c).step_by(tn) {
            for lr in 0..tm {
                for lc in 0..tn {
                    let r = r0 + lr;
                    let c = c0 + lc;
                    let bytes = &payload[tile_off..tile_off + 4];
                    tile_off += 4;
                    if r < rows && c < cols {
                        let dst = (r * cols + c) * 4;
                        out[dst..dst + 4].copy_from_slice(bytes);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Decoded symmetric integer tensor payload loaded from a verified `TVQPACK` v1.0 directory.
#[derive(Clone, Debug, PartialEq)]
pub struct SymIntTvqpackPayload {
    pub root_digest: Digest,
    pub param_key: String,
    pub bits: u8,
    pub group_size: usize,
    pub num_elements: usize,
    pub weights_f32: Vec<f32>,
}

/// Seals a verified `TVQPACK` v1.0 directory carrying packed LSB0 symmetric-int codes,
/// FP16 group scales, and slot geometry metadata.
#[allow(clippy::too_many_arguments)]
pub fn seal_sym_int_tvqpack_package(
    out_dir: &Path,
    model_family: &str,
    source_rev: &str,
    param_key: &str,
    variant_id: Digest,
    bits: u8,
    group_size: usize,
    num_elements: usize,
    scales_f16_le: Vec<u8>,
    packed_codes: Vec<u8>,
) -> CoreResult<SealedPackageSummary> {
    let _ = decode_sym_int_f16_lsb0(
        bits,
        group_size,
        num_elements,
        &scales_f16_le,
        &packed_codes,
    )?;
    let graph_ref = Digest::hash_domain("graph", format!("{model_family}:{param_key}").as_bytes());
    let binding_id = Digest::hash_domain("binding", variant_id.as_bytes());
    let mut meta = Vec::with_capacity(9);
    meta.push(bits);
    meta.extend_from_slice(&(group_size as u32).to_le_bytes());
    meta.extend_from_slice(&(num_elements as u32).to_le_bytes());

    let mut builder = PackageBuilder::new(model_family, source_rev, graph_ref, binding_id);
    builder.add_segment(
        SegmentKey::new(param_key, variant_id, SegmentRole::Codes, 0, 0),
        AlignmentTier::Regular64,
        packed_codes,
    );
    builder.add_segment(
        SegmentKey::new(param_key, variant_id, SegmentRole::Scales, 0, 0),
        AlignmentTier::Regular64,
        scales_f16_le,
    );
    builder.add_segment(
        SegmentKey::new(param_key, variant_id, SegmentRole::SlotLayout, 0, 0),
        AlignmentTier::Regular64,
        meta,
    );
    builder.seal(out_dir, None)
}

/// Opens a `TVQPACK` v1.0 directory strictly from disk, executes full 4 MiB Merkle verification,
/// and decodes its symmetric-int FP16-scale weights bit-identically.
pub fn read_verified_sym_int_tvqpack_package(pkg_dir: &Path) -> CoreResult<SymIntTvqpackPayload> {
    let caps = BTreeSet::new();
    let pubkeys = BTreeMap::new();
    let mut handle = VerifiedPackageHandle::open_and_verify(pkg_dir, &caps, &pubkeys, false)?;
    handle.verify_all_shards_full(None)?;
    let records = handle.qidx().records().to_vec();
    let mut param_key = String::new();
    let (mut codes, mut scales, mut meta) = (Vec::new(), Vec::new(), Vec::new());
    for rec in &records {
        let payload = handle.read_verified_record(rec, None)?;
        if param_key.is_empty() {
            param_key.clone_from(&rec.param_key_id);
        }
        match rec.role {
            SegmentRole::Codes => codes = payload,
            SegmentRole::Scales => scales = payload,
            SegmentRole::SlotLayout => meta = payload,
            _ => {}
        }
    }
    if meta.len() != 9 {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "read_verified_sym_int_tvqpack_package",
            "TVQPACK missing 9-byte SlotLayout metadata segment",
        ));
    }
    let bits = meta[0];
    let group_size = u32::from_le_bytes([meta[1], meta[2], meta[3], meta[4]]) as usize;
    let num_elements = u32::from_le_bytes([meta[5], meta[6], meta[7], meta[8]]) as usize;
    let weights_f32 = decode_sym_int_f16_lsb0(bits, group_size, num_elements, &scales, &codes)?;
    Ok(SymIntTvqpackPayload {
        root_digest: handle.root_digest(),
        param_key,
        bits,
        group_size,
        num_elements,
        weights_f32,
    })
}

/// Bit-exact LSB0 symmetric-int + FP16-scale dequantizer matching `weight.dequantize.v1` (`Q09`).
pub fn decode_sym_int_f16_lsb0(
    bits: u8,
    group_size: usize,
    num_elements: usize,
    scales_f16_le: &[u8],
    packed_codes: &[u8],
) -> CoreResult<Vec<f32>> {
    if !matches!(bits, 2 | 3 | 4 | 6 | 8) || group_size == 0 || num_elements == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_sym_int_f16_lsb0",
            "invalid symmetric bits, group_size, or num_elements",
        ));
    }
    let num_groups = num_elements.div_ceil(group_size);
    let group_code_bytes = (group_size * usize::from(bits)).div_ceil(8);
    if scales_f16_le.len() != num_groups * 2
        || packed_codes.len() != num_groups.saturating_mul(group_code_bytes)
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_sym_int_f16_lsb0",
            "scales or packed_codes byte length mismatch",
        ));
    }
    let sign_bit = 1_u32 << (bits - 1);
    let mask = (1_u32 << bits) - 1;
    let modulus = 1_i32 << bits;
    let mut out = Vec::with_capacity(num_elements);
    for g in 0..num_groups {
        let s_bits = u16::from_le_bytes([scales_f16_le[g * 2], scales_f16_le[g * 2 + 1]]);
        if s_bits == 0x8000 || (s_bits & 0x8000) != 0 || !f16_to_f32(s_bits).is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "decode_sym_int_f16_lsb0",
                format!("invalid FP16 scale 0x{s_bits:04x} at group {g}"),
            ));
        }
        let scale = f16_to_f32(s_bits);
        let raw_group = &packed_codes[g * group_code_bytes..(g + 1) * group_code_bytes];
        let valid_len = (num_elements - g * group_size).min(group_size);
        for pos in 0..group_size {
            let bit_off = pos * usize::from(bits);
            let mut acc = 0_u32;
            for b_idx in 0..usize::from(bits) {
                let abs_bit = bit_off + b_idx;
                let byte = raw_group[abs_bit / 8];
                if ((byte >> (abs_bit % 8)) & 1) != 0 {
                    acc |= 1_u32 << b_idx;
                }
            }
            let code = acc & mask;
            if code == sign_bit {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "decode_sym_int_f16_lsb0",
                    format!("reserved symmetric min code at group {g} pos {pos}"),
                ));
            }
            if pos >= valid_len {
                if code != 0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "decode_sym_int_f16_lsb0",
                        format!("dirty tail padding code at group {g} pos {pos}"),
                    ));
                }
                continue;
            }
            let q = if (code & sign_bit) != 0 {
                (code as i32) - modulus
            } else {
                code as i32
            };
            out.push((q as f32) * scale);
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn apple_16k_tvpk_prepacked_variant_roundtrips_through_loader_layout_at_exact_16kb_offset() {
        let weights: Vec<f32> = (0..30).map(|i| (i as f32) * 0.25).collect();
        let spec = PrepackTargetSpec::apple_silicon_16k();
        let tvpk = build_prepacked_tvpk_variant(&weights, 5, 6, &spec).unwrap();

        let (hdr, payload) = parse_prepacked_variant(&tvpk, "apple-m-16k-simd32").unwrap();
        assert_eq!(hdr.payload_offset, 16_384);
        // 5x6 padded to 8x8 tile -> 64 floats * 4B = 256 bytes
        assert_eq!(payload.len(), 256);
        // Mismatched architecture tag triggers clean fallback error!
        assert!(parse_prepacked_variant(&tvpk, "x86_64-avx512-zmm16").is_err());
    }

    #[test]
    fn t_q26_export_layout_pos() {
        let base = std::env::temp_dir().join(format!("tv_q26_layout_pos_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let pkg_dir = base.join("immutable_source_pkg");
        let cache_dir = base.join("external_repack_cache");
        fs::create_dir_all(&pkg_dir).unwrap();
        let root_digest = Digest::hash_domain("pkg_root", b"q26_test_pkg");

        let spec = PrepackTargetSpec::apple_silicon_16k();
        let binding = PackageRepackCacheBinding::bind_outside_package(
            &pkg_dir,
            &cache_dir,
            root_digest,
            "apple_m4_max",
            "metal_3.2",
            16_384,
        )
        .unwrap();

        let weights: Vec<f32> = (0..30).map(|i| (i as f32) * 0.5 - 3.0).collect();
        let slab1 = binding
            .get_or_build_tvpk_slab("blk.0.attn_q", &weights, 5, 6, &spec)
            .unwrap();
        assert_eq!(slab1.aligned_bytes.len() % 16_384, 0);
        // Second lookup hits cache cleanly with identical slab digest.
        let slab2 = binding
            .get_or_build_tvpk_slab("blk.0.attn_q", &weights, 5, 6, &spec)
            .unwrap();
        assert_eq!(slab1.meta.slab_sha256, slab2.meta.slab_sha256);

        // Changing driver version produces a clean cache miss (never reuses stale driver slab).
        let other_driver = PackageRepackCacheBinding::bind_outside_package(
            &pkg_dir,
            &cache_dir,
            root_digest,
            "apple_m4_max",
            "metal_3.3",
            16_384,
        )
        .unwrap();
        assert!(
            other_driver
                .get_slab("blk.0.attn_q", slab1.meta.source_canonical_sha256)
                .unwrap()
                .is_none()
        );

        // Discarding cache leaves source package directory completely untouched.
        binding.discard_cache().unwrap();
        assert!(!cache_dir.exists());
        assert!(pkg_dir.exists());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn t_q26_export_layout_neg() {
        let base = std::env::temp_dir().join(format!("tv_q26_layout_neg_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let pkg_dir = base.join("immutable_pkg");
        let inside_cache = pkg_dir.join("forbidden_cache");
        let outside_cache = base.join("outside_cache");
        fs::create_dir_all(&pkg_dir).unwrap();
        let root_digest = Digest::hash_domain("pkg_root", b"q26_neg");

        // 1. Cache inside immutable source package rejected with ClosureIncomplete (exit 58).
        let inside_err = PackageRepackCacheBinding::bind_outside_package(
            &pkg_dir,
            &inside_cache,
            root_digest,
            "apple_m4",
            "metal_3.2",
            16_384,
        )
        .unwrap_err();
        assert_eq!(
            inside_err.quant_code(),
            Some(QuantErrorCode::ClosureIncomplete)
        );
        assert_eq!(inside_err.cli_exit_code(), 58);

        // 2. Mismatched alignment between PrepackTargetSpec and PackCacheKey -> IoAlignmentOrShortRead (63).
        let binding = PackageRepackCacheBinding::bind_outside_package(
            &pkg_dir,
            &outside_cache,
            root_digest,
            "x86_avx512",
            "linux_6.8",
            4_096,
        )
        .unwrap();
        let align_err = binding
            .get_or_build_tvpk_slab(
                "blk.0.w",
                &[1.0; 16],
                4,
                4,
                &PrepackTargetSpec::apple_silicon_16k(),
            )
            .unwrap_err();
        assert_eq!(
            align_err.quant_code(),
            Some(QuantErrorCode::IoAlignmentOrShortRead)
        );
        assert_eq!(align_err.cli_exit_code(), 63);

        // 3. Lossy repack rejected with LossyNotAuthorized (exit 59).
        let lossy_err = binding
            .cache
            .put_custom_repacked_slab(
                &binding.cache_key,
                "blk.0.lossy",
                "fake_lossy",
                &[1, 2, 3, 4],
                &[1, 2, 3, 4],
                |_| Ok(vec![1, 2, 3, 9]),
            )
            .unwrap_err();
        assert_eq!(
            lossy_err.quant_code(),
            Some(QuantErrorCode::LossyNotAuthorized)
        );
        assert_eq!(lossy_err.cli_exit_code(), 59);
        let _ = fs::remove_dir_all(&base);
    }
}

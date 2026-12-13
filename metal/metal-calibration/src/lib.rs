//! `tensvode-metal-calibration` — Splash-inspired local hardware micro-benchmark calibrator:
//! enumerates legal threadgroup & tile candidates within device shared-memory limits and binds
//! results to hardware/OS/kernel fingerprints with conservative fallback.

use tensvode_metal_device::{AppleGpuFamily, MetalDeviceProfile};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalTileConfig {
    pub block_m: u32,
    pub block_n: u32,
    pub block_k: u32,
    pub simdgroups_per_threadgroup: u32,
    pub from_calibrated_cache: bool,
}

impl MetalTileConfig {
    #[must_use]
    pub const fn conservative_static(family: AppleGpuFamily) -> Self {
        match family {
            AppleGpuFamily::Apple7M1 | AppleGpuFamily::Apple8M2 => Self {
                block_m: 32,
                block_n: 32,
                block_k: 16,
                simdgroups_per_threadgroup: 4,
                from_calibrated_cache: false,
            },
            AppleGpuFamily::Apple9M3 | AppleGpuFamily::Apple9M4 => Self {
                block_m: 64,
                block_n: 64,
                block_k: 32,
                simdgroups_per_threadgroup: 8,
                from_calibrated_cache: false,
            },
        }
    }

    #[must_use]
    pub const fn required_fp16_threadgroup_bytes(self) -> usize {
        ((self.block_m * self.block_k + self.block_k * self.block_n) as usize) * 2
    }

    #[must_use]
    pub const fn is_legal_for_device(self, profile: &MetalDeviceProfile) -> bool {
        self.block_m >= 16
            && self.block_m % 8 == 0
            && self.block_n >= 16
            && self.block_n % 8 == 0
            && self.block_k >= 8
            && self.block_k % 8 == 0
            && self.simdgroups_per_threadgroup >= 1
            && self.simdgroups_per_threadgroup <= 32
            && self.required_fp16_threadgroup_bytes() <= profile.max_threadgroup_memory_bytes
    }
}

/// Enumerates all legal Splash-style candidate tile configurations respecting `profile.max_threadgroup_memory_bytes`.
#[must_use]
pub fn enumerate_legal_tile_candidates(profile: &MetalDeviceProfile) -> Vec<MetalTileConfig> {
    let mut out = Vec::new();
    for &bm in &[16_u32, 32, 64, 128] {
        for &bn in &[16_u32, 32, 64, 128] {
            for &bk in &[8_u32, 16, 32] {
                for &sg in &[2_u32, 4, 8, 16] {
                    let cand = MetalTileConfig {
                        block_m: bm,
                        block_n: bn,
                        block_k: bk,
                        simdgroups_per_threadgroup: sg,
                        from_calibrated_cache: true,
                    };
                    if cand.is_legal_for_device(profile) {
                        out.push(cand);
                    }
                }
            }
        }
    }
    out
}

/// Serializes a calibrated tile entry bound to `(arch_tag, os_build_tag, kernel_sha256_prefix, shape_bucket)`.
#[must_use]
pub fn serialize_calibrated_tile_entry(
    profile: &MetalDeviceProfile,
    kernel_sha256_prefix: &str,
    shape_bucket: u32,
    cfg: MetalTileConfig,
) -> String {
    format!(
        "{}|{}|{}|{}|{},{},{},{}",
        profile.descriptor.arch_tag,
        profile.os_build_tag,
        kernel_sha256_prefix,
        shape_bucket,
        cfg.block_m,
        cfg.block_n,
        cfg.block_k,
        cfg.simdgroups_per_threadgroup
    )
}

/// Parses a local calibration cache table (`arch|os_build|kernel_hash|bucket|bm,bn,bk,sg`);
/// any malformed line, illegal shared-memory footprint, or version/hash mismatch safely falls back to `conservative_static`!
#[must_use]
pub fn lookup_or_fallback_tile(
    profile: &MetalDeviceProfile,
    kernel_sha256_prefix: &str,
    shape_bucket: u32,
    raw_cache_text: Option<&str>,
) -> MetalTileConfig {
    let fallback = MetalTileConfig::conservative_static(profile.family);
    let Some(text) = raw_cache_text else {
        return fallback;
    };
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('|').collect();
        if parts.len() != 5 {
            continue;
        }
        let Ok(bucket) = parts[3].parse::<u32>() else {
            continue;
        };
        if parts[0] != profile.descriptor.arch_tag
            || parts[1] != profile.os_build_tag
            || parts[2] != kernel_sha256_prefix
            || bucket != shape_bucket
        {
            continue;
        }
        let nums: Vec<Option<u32>> = parts[4].split(',').map(|s| s.parse::<u32>().ok()).collect();
        if nums.len() != 4 {
            return fallback;
        }
        if let (Some(bm), Some(bn), Some(bk), Some(sg)) = (nums[0], nums[1], nums[2], nums[3]) {
            let cand = MetalTileConfig {
                block_m: bm,
                block_n: bn,
                block_k: bk,
                simdgroups_per_threadgroup: sg,
                from_calibrated_cache: true,
            };
            if cand.is_legal_for_device(profile) {
                return cand;
            }
        }
        return fallback;
    }
    fallback
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrator_enumerates_legal_candidates_and_falls_back_on_os_upgrade_or_overflow() {
        let m3 =
            MetalDeviceProfile::simulated_apple_silicon(AppleGpuFamily::Apple9M3, 16, "24C101");
        let cands = enumerate_legal_tile_candidates(&m3);
        assert!(!cands.is_empty());
        assert!(cands.iter().all(|c| c.is_legal_for_device(&m3)));

        let chosen = MetalTileConfig {
            block_m: 64,
            block_n: 32,
            block_k: 16,
            simdgroups_per_threadgroup: 4,
            from_calibrated_cache: true,
        };
        let line = serialize_calibrated_tile_entry(&m3, "a91c04f2", 64, chosen);
        let hit = lookup_or_fallback_tile(&m3, "a91c04f2", 64, Some(&line));
        assert_eq!(hit, chosen);
        assert!(hit.from_calibrated_cache);

        // OS build upgrade -> cache miss -> conservative static fallback!
        let m3_upgraded =
            MetalDeviceProfile::simulated_apple_silicon(AppleGpuFamily::Apple9M3, 16, "24D60");
        let fb = lookup_or_fallback_tile(&m3_upgraded, "a91c04f2", 64, Some(&line));
        assert!(!fb.from_calibrated_cache);

        // Corrupted excessive shared memory tile (512x512x128 > 32KB) -> rejected -> conservative static fallback!
        let bad_line = "metal-apple9-m3|24C101|a91c04f2|64|512,512,128,8";
        let fb2 = lookup_or_fallback_tile(&m3, "a91c04f2", 64, Some(bad_line));
        assert!(!fb2.from_calibrated_cache);
    }
}

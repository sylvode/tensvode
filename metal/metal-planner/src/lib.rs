//! `tensvode-metal-planner` — Combines calibration library, tensor shape/alignment, thermal state,
//! and `MetalPsoCache` to select verified PSOs with deterministic baseline fallback.

use tensvode_core_error::CoreResult;
use tensvode_metal_calibration::{MetalTileConfig, lookup_or_fallback_tile};
use tensvode_metal_device::{AppleThermalState, MetalDeviceProfile};
use tensvode_metal_kernels::{
    MetalPsoCache, MslSpecializationKey, SpecializedMetalPso, builtin_msl_kernels,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedMetalDispatch {
    pub pso: SpecializedMetalPso,
    pub tile: MetalTileConfig,
    pub pso_cache_hit: bool,
    pub thermal_throttled: bool,
}

#[must_use]
pub fn plan_metal_gemm(
    profile: &MetalDeviceProfile,
    m_rows: u32,
    cache_text: Option<&str>,
) -> MetalTileConfig {
    let bucket = m_rows.next_power_of_two().clamp(16, 4096);
    let k_hash = builtin_msl_kernels()[0].sha256_prefix;
    let mut tile = lookup_or_fallback_tile(profile, k_hash, bucket, cache_text);
    // Under Serious/Critical thermal throttling, cap simdgroups_per_threadgroup to reduce peak power draw
    if matches!(
        profile.thermal_state,
        AppleThermalState::Serious | AppleThermalState::Critical
    ) && tile.simdgroups_per_threadgroup > 4
    {
        tile.simdgroups_per_threadgroup = 4;
        tile.block_m = tile.block_m.min(32);
        tile.block_n = tile.block_n.min(32);
    }
    tile
}

/// Full PSO selection pipeline resolving `(MetalTileConfig, SpecializedMetalPso)` and falling back to
/// conservative static tiles if calibrated constants fail device legality or alignment.
pub fn select_verified_gemm_pso(
    profile: &MetalDeviceProfile,
    pso_cache: &MetalPsoCache,
    m_rows: u32,
    k_cols: u32,
    n_cols: u32,
    byte_alignment: usize,
    calibration_cache_text: Option<&str>,
) -> CoreResult<PlannedMetalDispatch> {
    let mut tile = plan_metal_gemm(profile, m_rows, calibration_cache_text);
    if byte_alignment < 16
        || k_cols % 8 != 0
        || n_cols % 8 != 0
        || !tile.is_legal_for_device(profile)
    {
        tile = MetalTileConfig::conservative_static(profile.family);
    }
    let key = MslSpecializationKey {
        entry_point: builtin_msl_kernels()[0].entry_point,
        constants_u32: [
            tile.block_m,
            tile.block_n,
            tile.block_k,
            tile.simdgroups_per_threadgroup,
        ],
    };
    let (pso, hit) = pso_cache.get_or_compile(key)?;
    let throttled = matches!(
        profile.thermal_state,
        AppleThermalState::Serious | AppleThermalState::Critical
    );
    Ok(PlannedMetalDispatch {
        pso,
        tile,
        pso_cache_hit: hit,
        thermal_throttled: throttled,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_metal_calibration::serialize_calibrated_tile_entry;
    use tensvode_metal_device::AppleGpuFamily;

    #[test]
    fn planner_caches_verified_pso_and_throttles_under_serious_thermal_state() {
        let mut prof =
            MetalDeviceProfile::simulated_apple_silicon(AppleGpuFamily::Apple9M4, 24, "24D60");
        let pso_cache = MetalPsoCache::new();
        let cal_tile = MetalTileConfig {
            block_m: 64,
            block_n: 64,
            block_k: 16,
            simdgroups_per_threadgroup: 8,
            from_calibrated_cache: true,
        };
        let cal_txt = serialize_calibrated_tile_entry(&prof, "a91c04f2", 64, cal_tile);

        let plan1 =
            select_verified_gemm_pso(&prof, &pso_cache, 48, 128, 128, 16, Some(&cal_txt)).unwrap();
        assert!(plan1.tile.from_calibrated_cache);
        assert!(!plan1.pso_cache_hit);

        let plan2 =
            select_verified_gemm_pso(&prof, &pso_cache, 48, 128, 128, 16, Some(&cal_txt)).unwrap();
        assert!(plan2.pso_cache_hit);

        prof.thermal_state = AppleThermalState::Critical;
        let plan_hot =
            select_verified_gemm_pso(&prof, &pso_cache, 48, 128, 128, 16, Some(&cal_txt)).unwrap();
        assert!(plan_hot.thermal_throttled);
        assert!(plan_hot.tile.simdgroups_per_threadgroup <= 4);
    }
}

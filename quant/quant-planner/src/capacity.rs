//! Five-metric quantization capacity accounting and DeepSeek-V4.1-Flash-1214 reference calculators (`Q23`, `DS.5`, `DS.6`).

use serde::{Deserialize, Serialize};
use tensvode_quant_core::{CoreError, CoreResult, QuantErrorCode};

/// Mandatory 1M context baseline (`1,048,576` tokens).
pub const BASELINE_CONTEXT_TOKENS_1M: u64 = 1_048_576;

/// One gibibyte (`2^30` bytes).
pub const GIB: u64 = 1_073_741_824;

/// One mebibyte (`2^20` bytes).
pub const MIB: u64 = 1_048_576;

/// DeepSeek-V4.1-Flash-1214 routed MoE layer count (`40`).
pub const DS41_ROUTED_LAYERS: u64 = 40;

/// DeepSeek-V4.1-Flash-1214 routed experts per layer (`384`).
pub const DS41_ROUTED_EXPERTS_PER_LAYER: u64 = 384;

/// DeepSeek-V4.1-Flash-1214 projections per routed expert (`gate`, `up`, `down`).
pub const DS41_PROJECTIONS_PER_EXPERT: u64 = 3;

/// DeepSeek-V4.1-Flash-1214 total routed MoE projections (`40 * 384 * 3 = 46,080`).
pub const DS41_ROUTED_PROJECTIONS: u64 =
    DS41_ROUTED_LAYERS * DS41_ROUTED_EXPERTS_PER_LAYER * DS41_PROJECTIONS_PER_EXPERT;

/// DeepSeek-V4.1-Flash-1214 projection dimensions (`5120 * 2304 = 11,796,480` scalars).
pub const DS41_PROJECTION_ROWS: u64 = 5_120;
pub const DS41_PROJECTION_COLS: u64 = 2_304;
pub const DS41_SCALARS_PER_PROJECTION: u64 = DS41_PROJECTION_ROWS * DS41_PROJECTION_COLS;

/// DeepSeek-V4.1-Flash-1214 total routed MoE scalar count (`543,581,798,400`).
pub const DS41_ROUTED_SCALARS: u64 = DS41_ROUTED_PROJECTIONS * DS41_SCALARS_PER_PROJECTION;

/// DeepSeek-V4.1-Flash-1214 Engram table row counts for layers 1 and 14 (`DS.5`).
pub const DS41_ENGRAM_L1_ROWS: u64 = 384_006_168;
pub const DS41_ENGRAM_L14_ROWS: u64 = 384_016_682;
pub const DS41_ENGRAM_TOTAL_ROWS: u64 = DS41_ENGRAM_L1_ROWS + DS41_ENGRAM_L14_ROWS;

/// Interleaved Engram row size (`256 B FP8 + 8 B UE8M0 = 264 B`).
pub const DS41_ENGRAM_ROW_BYTES: u64 = 264;

/// SHA-256 leaf digest size in bytes.
pub const SHA256_BYTES: u64 = 32;

/// 4 KiB Engram small-page physical constants (`DS.5`).
pub const DS41_ENGRAM_4K_PAGE_BYTES: u64 = 4_096;
pub const DS41_ENGRAM_4K_ROWS_PER_PAGE: u64 = DS41_ENGRAM_4K_PAGE_BYTES / DS41_ENGRAM_ROW_BYTES;
pub const DS41_ENGRAM_4K_L1_PAGES: u64 = DS41_ENGRAM_L1_ROWS.div_ceil(DS41_ENGRAM_4K_ROWS_PER_PAGE);
pub const DS41_ENGRAM_4K_L14_PAGES: u64 =
    DS41_ENGRAM_L14_ROWS.div_ceil(DS41_ENGRAM_4K_ROWS_PER_PAGE);
pub const DS41_ENGRAM_4K_TOTAL_PAGES: u64 = DS41_ENGRAM_4K_L1_PAGES + DS41_ENGRAM_4K_L14_PAGES;
pub const DS41_ENGRAM_4K_SSD_BYTES: u64 = DS41_ENGRAM_4K_TOTAL_PAGES * DS41_ENGRAM_4K_PAGE_BYTES;
pub const DS41_ENGRAM_4K_LEAF_HASH_BYTES: u64 = DS41_ENGRAM_4K_TOTAL_PAGES * SHA256_BYTES;

/// 16 KiB Engram small-page physical constants (`DS.5`, `396,398,912 B` leaf hash table).
pub const DS41_ENGRAM_16K_PAGE_BYTES: u64 = 16_384;
pub const DS41_ENGRAM_16K_ROWS_PER_PAGE: u64 = DS41_ENGRAM_16K_PAGE_BYTES / DS41_ENGRAM_ROW_BYTES;
pub const DS41_ENGRAM_16K_L1_PAGES: u64 =
    DS41_ENGRAM_L1_ROWS.div_ceil(DS41_ENGRAM_16K_ROWS_PER_PAGE);
pub const DS41_ENGRAM_16K_L14_PAGES: u64 =
    DS41_ENGRAM_L14_ROWS.div_ceil(DS41_ENGRAM_16K_ROWS_PER_PAGE);
pub const DS41_ENGRAM_16K_TOTAL_PAGES: u64 = DS41_ENGRAM_16K_L1_PAGES + DS41_ENGRAM_16K_L14_PAGES;
pub const DS41_ENGRAM_16K_SSD_BYTES: u64 = DS41_ENGRAM_16K_TOTAL_PAGES * DS41_ENGRAM_16K_PAGE_BYTES;
pub const DS41_ENGRAM_16K_LEAF_HASH_BYTES: u64 = DS41_ENGRAM_16K_TOTAL_PAGES * SHA256_BYTES;

/// Two-layer resident Engram dense projections (`q_weight`, `k_weight`, `wkv.weight`, `wkv.scale`).
/// Per layer: `4*5120*2 + 4*5120*2 + 25600*6144 + 800*192 = 157,521,920 B`; two layers = `315,043,840 B`.
pub const DS41_ENGRAM_RESIDENT_PROJ_BYTES: u64 = 315_043_840;

/// Fixed non-routed resident weights for DS V4.1 TextOnly (`~11.57 GiB`, `ceil(11.57 * 2^30)`).
pub const DS41_FIXED_TEXT_ONLY_BYTES: u64 = 12_423_192_904;

/// Fixed non-routed resident weights for DS V4.1 TextPlusMtp (`~16.60 GiB`, `ceil(16.60 * 2^30)`).
pub const DS41_FIXED_TEXT_PLUS_MTP_BYTES: u64 = 17_824_114_279;

/// Fixed non-routed resident weights for DS V4.1 FullMultimodal (`~17.46 GiB`, exact spec byte count).
pub const DS41_FIXED_FULL_MULTIMODAL_BYTES: u64 = 18_750_564_608;

/// DeepSeek-V4.1-Flash-1214 fixed non-routed deployment branch profile (`DS.6`, §8.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Ds41FixedProfile {
    /// Text backbone + two-layer resident Engram dense projections (~11.57 GiB).
    TextOnly,
    /// Text backbone + resident Engram dense projections + 3-layer DSpark MTP (~16.60 GiB).
    TextPlusMtp,
    /// Full multimodal package: Text + 3-layer DSpark MTP + ViT + biased Aligner (~17.46 GiB).
    FullMultimodal,
}

impl Ds41FixedProfile {
    /// Exact reference fixed non-routed resident byte count for this DS V4.1 profile.
    #[must_use]
    pub const fn fixed_resident_bytes(self) -> u64 {
        match self {
            Self::TextOnly => DS41_FIXED_TEXT_ONLY_BYTES,
            Self::TextPlusMtp => DS41_FIXED_TEXT_PLUS_MTP_BYTES,
            Self::FullMultimodal => DS41_FIXED_FULL_MULTIMODAL_BYTES,
        }
    }
}

/// Physical page size tier for `tv.engram.pages.v1` SSD small-page Merkle verification (`DS.5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Ds41EngramPageTier {
    /// 4 KiB pages (`15` rows/page, `51,201,525` pages, `1,638,448,800 B` leaf hash table).
    Page4KiB,
    /// 16 KiB pages (`62` rows/page, `12,387,466` pages, `396,398,912 B` leaf hash table).
    Page16KiB,
}

/// Exact page and integrity accounting for DS V4.1 Engram tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ds41EngramPageAccounting {
    pub page_bytes: u64,
    pub rows_per_page: u64,
    pub zero_tail_bytes_per_page: u64,
    pub l1_pages: u64,
    pub l14_pages: u64,
    pub total_pages: u64,
    pub ssd_padded_bytes: u64,
    pub leaf_hash_table_bytes: u64,
    pub worst_case_token_read_bytes: u64,
}

impl Ds41EngramPageTier {
    /// Returns exact deterministic page counts, SSD bytes, and leaf hash table bytes (`DS.5`).
    #[must_use]
    pub const fn accounting(self) -> Ds41EngramPageAccounting {
        match self {
            Self::Page4KiB => Ds41EngramPageAccounting {
                page_bytes: DS41_ENGRAM_4K_PAGE_BYTES,
                rows_per_page: DS41_ENGRAM_4K_ROWS_PER_PAGE,
                zero_tail_bytes_per_page: DS41_ENGRAM_4K_PAGE_BYTES
                    - DS41_ENGRAM_4K_ROWS_PER_PAGE * DS41_ENGRAM_ROW_BYTES,
                l1_pages: DS41_ENGRAM_4K_L1_PAGES,
                l14_pages: DS41_ENGRAM_4K_L14_PAGES,
                total_pages: DS41_ENGRAM_4K_TOTAL_PAGES,
                ssd_padded_bytes: DS41_ENGRAM_4K_SSD_BYTES,
                leaf_hash_table_bytes: DS41_ENGRAM_4K_LEAF_HASH_BYTES,
                worst_case_token_read_bytes: 48 * DS41_ENGRAM_4K_PAGE_BYTES,
            },
            Self::Page16KiB => Ds41EngramPageAccounting {
                page_bytes: DS41_ENGRAM_16K_PAGE_BYTES,
                rows_per_page: DS41_ENGRAM_16K_ROWS_PER_PAGE,
                zero_tail_bytes_per_page: DS41_ENGRAM_16K_PAGE_BYTES
                    - DS41_ENGRAM_16K_ROWS_PER_PAGE * DS41_ENGRAM_ROW_BYTES,
                l1_pages: DS41_ENGRAM_16K_L1_PAGES,
                l14_pages: DS41_ENGRAM_16K_L14_PAGES,
                total_pages: DS41_ENGRAM_16K_TOTAL_PAGES,
                ssd_padded_bytes: DS41_ENGRAM_16K_SSD_BYTES,
                leaf_hash_table_bytes: DS41_ENGRAM_16K_LEAF_HASH_BYTES,
                worst_case_token_read_bytes: 48 * DS41_ENGRAM_16K_PAGE_BYTES,
            },
        }
    }
}

/// Inputs for five-metric quantization capacity accounting (`Q23`, `DS.6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapacityInput {
    /// Total quantized routed weight scalars (must be `>= 1`).
    pub routed_scalars: u64,
    /// Pure index / lattice code bit count across routed scalars.
    pub index_bits: u128,
    /// Total routed weight bytes including codes, scales, codebooks, sparse residuals, bitmaps,
    /// popcnt rank indices, and intra-weight alignment.
    pub routed_weight_bytes: u64,
    /// Fixed non-routed resident weights (attention, routers, shared experts, Engram dense projs, MTP, vision).
    pub resident_fixed_bytes: u64,
    /// Auxiliary resident metadata (e.g., Engram 16 KiB flat leaf hash table `396,398,912 B`).
    pub resident_aux_bytes: u64,
    /// Non-resident package payload (e.g., SSD-paged Engram tables, `.qidx`, `.mrkl`, manifest, shard padding).
    pub non_resident_package_bytes: u64,
}

/// Transparent five-metric capacity accounting report (`Q23`, `DS.6`, `Q45`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapacityReport {
    /// Pure index / lattice code bits per routed scalar.
    pub bpw_index: f64,
    /// Full routed weight bits per routed scalar (including scales, bitmaps, popcnt ranks, codebooks, alignment).
    pub bpw_weights: f64,
    /// Full package bits per routed scalar (`total_package_bytes * 8 / routed_scalars`).
    pub bpw_package: f64,
    /// Fixed non-routed resident weight bytes.
    pub resident_fixed_bytes: u64,
    /// Total package byte footprint across routed weights, fixed weights, auxiliary tables, and SSD segments.
    pub total_package_bytes: u64,
    /// Total resident weight + auxiliary footprint (`routed_weight_bytes + resident_fixed_bytes + resident_aux_bytes`).
    pub total_resident_bytes: u64,
    /// Exact routed weight byte count.
    pub routed_weight_bytes: u64,
    /// Exact resident auxiliary metadata byte count (e.g. Engram leaf hash table).
    pub resident_aux_bytes: u64,
    /// Exact non-resident SSD/package overhead byte count.
    pub non_resident_package_bytes: u64,
    /// Total routed scalar count used as the bpw denominator.
    pub routed_scalars: u64,
    /// Exact index bit count.
    pub index_bits: u128,
}

impl CapacityReport {
    /// Computes the five-metric capacity report using overflow-checked integer arithmetic.
    pub fn compute(input: CapacityInput) -> CoreResult<Self> {
        if input.routed_scalars == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CapacityReport::compute",
                "routed_scalars must be >= 1",
            ));
        }
        let min_index_bytes = input.index_bits.div_ceil(8);
        if u128::from(input.routed_weight_bytes) < min_index_bytes {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CapacityReport::compute",
                format!(
                    "routed_weight_bytes ({}) cannot be smaller than ceil(index_bits / 8) ({min_index_bytes})",
                    input.routed_weight_bytes
                ),
            ));
        }

        let total_resident_bytes = input
            .routed_weight_bytes
            .checked_add(input.resident_fixed_bytes)
            .and_then(|v| v.checked_add(input.resident_aux_bytes))
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "CapacityReport::compute",
                    "total_resident_bytes u64 overflow",
                )
            })?;

        let total_package_bytes = total_resident_bytes
            .checked_add(input.non_resident_package_bytes)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "CapacityReport::compute",
                    "total_package_bytes u64 overflow",
                )
            })?;

        let denom = input.routed_scalars as f64;
        let bpw_index = (input.index_bits as f64) / denom;
        let bpw_weights = (f64::from(8_u32) * (input.routed_weight_bytes as f64)) / denom;
        let bpw_package = (f64::from(8_u32) * (total_package_bytes as f64)) / denom;

        Ok(Self {
            bpw_index,
            bpw_weights,
            bpw_package,
            resident_fixed_bytes: input.resident_fixed_bytes,
            total_package_bytes,
            total_resident_bytes,
            routed_weight_bytes: input.routed_weight_bytes,
            resident_aux_bytes: input.resident_aux_bytes,
            non_resident_package_bytes: input.non_resident_package_bytes,
            routed_scalars: input.routed_scalars,
            index_bits: input.index_bits,
        })
    }
}

/// Computes exact ideal pure-bitstream byte size for DS V4.1 routed scalars at rational bitrate
/// `numerator / denominator` bpw (e.g., `100 / 100 -> 67,947,724,800 B`, `115 / 100 -> 78,139,883,520 B`).
pub fn ds41_ideal_routed_bitstream_bytes(numerator: u64, denominator: u64) -> CoreResult<u64> {
    if denominator == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds41_ideal_routed_bitstream_bytes",
            "denominator must be >= 1",
        ));
    }
    let total_bits = u128::from(DS41_ROUTED_SCALARS)
        .checked_mul(u128::from(numerator))
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ds41_ideal_routed_bitstream_bytes",
                "bitstream numerator u128 overflow",
            )
        })?
        .div_ceil(u128::from(denominator));
    let bytes = total_bits.div_ceil(8);
    u64::try_from(bytes).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds41_ideal_routed_bitstream_bytes",
            "ideal bitstream bytes exceed u64",
        )
    })
}

/// Builds a transparent five-metric `CapacityReport` for DeepSeek-V4.1-Flash-1214 (`DS.5`, `DS.6`, §8.3).
///
/// - `profile`: selects fixed resident weights (`TextOnly` ~11.57 GiB, `TextPlusMtp` ~16.60 GiB,
///   `FullMultimodal` ~17.46 GiB / `18,750,564,608 B`).
/// - `index_bpw_num / index_bpw_den`: nominal index bitrate (e.g. `115 / 100` for R4, `100 / 100` for R5).
/// - `routed_metadata_overhead_bytes`: scales, codebooks, bitmaps, popcnt rank indices, and alignment added
///   on top of ideal pure routed bitstream bytes.
/// - `engram_tier`: selects `Page4KiB` or `Page16KiB` (`396,398,912 B` leaf hash table).
/// - `resident_engram_leaf_hashes`: whether the Engram leaf hash table is kept resident in RAM.
/// - `include_engram_ssd_in_package`: whether the SSD-paged Engram table shards are counted in `total_package_bytes`.
pub fn ds41_reference_capacity(
    profile: Ds41FixedProfile,
    index_bpw_num: u64,
    index_bpw_den: u64,
    routed_metadata_overhead_bytes: u64,
    engram_tier: Ds41EngramPageTier,
    resident_engram_leaf_hashes: bool,
    include_engram_ssd_in_package: bool,
) -> CoreResult<CapacityReport> {
    if index_bpw_den == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds41_reference_capacity",
            "index_bpw_den must be >= 1",
        ));
    }
    let index_bits = u128::from(DS41_ROUTED_SCALARS)
        .checked_mul(u128::from(index_bpw_num))
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ds41_reference_capacity",
                "index_bits u128 overflow",
            )
        })?
        / u128::from(index_bpw_den);
    let ideal_bytes = ds41_ideal_routed_bitstream_bytes(index_bpw_num, index_bpw_den)?;
    let routed_weight_bytes = ideal_bytes
        .checked_add(routed_metadata_overhead_bytes)
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ds41_reference_capacity",
                "routed_weight_bytes u64 overflow",
            )
        })?;
    let engram = engram_tier.accounting();
    let resident_aux_bytes = if resident_engram_leaf_hashes {
        engram.leaf_hash_table_bytes
    } else {
        0
    };
    let non_resident_package_bytes = if include_engram_ssd_in_package {
        let hash_on_disk = if resident_engram_leaf_hashes {
            0
        } else {
            engram.leaf_hash_table_bytes
        };
        engram
            .ssd_padded_bytes
            .checked_add(hash_on_disk)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "ds41_reference_capacity",
                    "engram non_resident_package_bytes u64 overflow",
                )
            })?
    } else {
        0
    };

    CapacityReport::compute(CapacityInput {
        routed_scalars: DS41_ROUTED_SCALARS,
        index_bits,
        routed_weight_bytes,
        resident_fixed_bytes: profile.fixed_resident_bytes(),
        resident_aux_bytes,
        non_resident_package_bytes,
    })
}

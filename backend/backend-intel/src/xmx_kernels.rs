//! Intel Xe2/Xe3 XMX DPAS (`8x16` sub-group matrix) kernel templates, architecture profiles,
//! and launch planners for W4A16/INT4/NVFP4 GEMV, Fused RMSNorm+SwiGLU, Gated DeltaNet,
//! Paged FlashAttention + SWA Ring, and zero-copy Unified Memory (`zeMemAllocShared`) dispatch.

use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};

/// Intel discrete GPU and Core Ultra unified-memory iGPU microarchitecture profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntelXeArchProfile {
    /// Core Ultra Series 2 Lunar Lake (`xe2_lpg`): 8 Xe2 Cores, up to 64 GB LPDDR5X Unified Memory,
    /// XMX FP16/BF16/INT8/INT4 DPAS engine + CPU AVX-512/VNNI synergy.
    Xe2LpgLunarLake,
    /// Core Ultra Series 2 Arrow Lake-H (`xe2_lpg_plus`): 8 Xe-LPG+ Cores, up to 128 GB Unified Memory.
    XeLpgPlusArrowLake,
    /// Core Ultra Series 3 Panther Lake (`xe3_lpg`): 12 Xe3 Cores, up to 128 GB Unified Memory,
    /// next-gen XMX FP16/BF16/FP8/INT4 matrix engines.
    Xe3LpgPantherLake,
    /// Intel Arc Battlemage (`xe2_hpg`, Arc B580 / B570): 20 Xe2 Cores, 12 GB GDDR6, 456 GB/s.
    Xe2HpgBattlemage,
    /// Intel Data Center GPU Max (`xe_hpc`, Ponte Vecchio): 128 GB HBM2e, 3.2 TB/s, XMX BF16/FP16/TF32.
    XeHpcPonteVecchio,
    /// Unprobed placeholder when no Level Zero driver or simulation profile is active.
    Unprobed,
}

impl IntelXeArchProfile {
    #[must_use]
    pub const fn arch_tag(self) -> &'static str {
        match self {
            Self::Xe2LpgLunarLake => "xe2_lpg",
            Self::XeLpgPlusArrowLake => "xe2_lpg_plus",
            Self::Xe3LpgPantherLake => "xe3_lpg",
            Self::Xe2HpgBattlemage => "xe2_hpg",
            Self::XeHpcPonteVecchio => "xe_hpc",
            Self::Unprobed => "xe-unprobed",
        }
    }

    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Xe2LpgLunarLake => {
                "Intel Core Ultra Series 2 Lunar Lake (Xe2-LPG Unified Memory)"
            }
            Self::XeLpgPlusArrowLake => {
                "Intel Core Ultra Series 2 Arrow Lake-H (Xe-LPG+ Unified Memory)"
            }
            Self::Xe3LpgPantherLake => {
                "Intel Core Ultra Series 3 Panther Lake (Xe3-LPG Unified Memory)"
            }
            Self::Xe2HpgBattlemage => "Intel Arc B580 Battlemage (Xe2-HPG 12GB GDDR6)",
            Self::XeHpcPonteVecchio => {
                "Intel Data Center GPU Max Ponte Vecchio (Xe-HPC 128GB HBM2e)"
            }
            Self::Unprobed => "Intel oneAPI Level Zero Unprobed Device",
        }
    }

    #[must_use]
    pub const fn is_unified_memory(self) -> bool {
        matches!(
            self,
            Self::Xe2LpgLunarLake | Self::XeLpgPlusArrowLake | Self::Xe3LpgPantherLake
        )
    }

    #[must_use]
    pub const fn prefers_zero_copy_shared_usm(self) -> bool {
        self.is_unified_memory()
    }

    #[must_use]
    pub const fn supports_cpu_vnni_synergy(self) -> bool {
        self.is_unified_memory()
    }

    #[must_use]
    pub const fn xe_core_count(self) -> u32 {
        match self {
            Self::Xe2LpgLunarLake | Self::XeLpgPlusArrowLake => 8,
            Self::Xe3LpgPantherLake => 12,
            Self::Xe2HpgBattlemage => 20,
            Self::XeHpcPonteVecchio => 128,
            Self::Unprobed => 0,
        }
    }

    #[must_use]
    pub const fn sub_group_width(self) -> u32 {
        if matches!(self, Self::Unprobed) {
            0
        } else {
            16
        }
    }

    /// XMX systolic DPAS `(M, N, K)` tile shape executed per sub-group instruction.
    #[must_use]
    pub const fn dpas_tile_shape(self) -> (u32, u32, u32) {
        if matches!(self, Self::Unprobed) {
            (0, 0, 0)
        } else {
            (8, 16, 16)
        }
    }

    #[must_use]
    pub const fn default_memory_bytes(self) -> u64 {
        match self {
            Self::Xe2LpgLunarLake => 32_u64 << 30,
            Self::XeLpgPlusArrowLake => 96_u64 << 30,
            Self::Xe3LpgPantherLake | Self::XeHpcPonteVecchio => 128_u64 << 30,
            Self::Xe2HpgBattlemage => 12_u64 << 30,
            Self::Unprobed => 0,
        }
    }

    #[must_use]
    pub const fn max_unified_memory_bytes(self) -> u64 {
        match self {
            Self::Xe2LpgLunarLake => 64_u64 << 30,
            Self::XeLpgPlusArrowLake | Self::Xe3LpgPantherLake | Self::XeHpcPonteVecchio => {
                128_u64 << 30
            }
            Self::Xe2HpgBattlemage => 12_u64 << 30,
            Self::Unprobed => 0,
        }
    }

    #[must_use]
    pub const fn peak_bandwidth_gbps(self) -> u32 {
        match self {
            Self::Xe2LpgLunarLake => 136,
            Self::XeLpgPlusArrowLake => 120,
            Self::Xe3LpgPantherLake => 170,
            Self::Xe2HpgBattlemage => 456,
            Self::XeHpcPonteVecchio => 3200,
            Self::Unprobed => 0,
        }
    }

    #[must_use]
    pub const fn supports_xmx_fp8(self) -> bool {
        matches!(self, Self::Xe3LpgPantherLake)
    }

    #[must_use]
    pub const fn supports_xmx_int4(self) -> bool {
        matches!(
            self,
            Self::Xe2LpgLunarLake
                | Self::XeLpgPlusArrowLake
                | Self::Xe3LpgPantherLake
                | Self::Xe2HpgBattlemage
        )
    }

    #[must_use]
    pub const fn supports_xmx_tf32(self) -> bool {
        matches!(
            self,
            Self::XeHpcPonteVecchio | Self::Xe2HpgBattlemage | Self::Xe3LpgPantherLake
        )
    }

    #[must_use]
    pub fn supported_dtypes(self) -> Vec<DType> {
        match self {
            Self::Unprobed => Vec::new(),
            Self::Xe3LpgPantherLake => vec![
                DType::FP32,
                DType::FP16,
                DType::BF16,
                DType::FP8E4M3,
                DType::FP8E5M2,
                DType::INT8,
                DType::INT32,
            ],
            _ => vec![
                DType::FP32,
                DType::FP16,
                DType::BF16,
                DType::INT8,
                DType::INT32,
            ],
        }
    }

    /// Classifies an Intel GPU from its PCI device ID, marketing name, and integrated flag.
    #[must_use]
    pub fn classify_device(device_id: u32, name: &str, integrated: bool) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("panther") || lower.contains("xe3") || (device_id & 0xFF00) == 0xB000 {
            return Self::Xe3LpgPantherLake;
        }
        if lower.contains("lunar") || lower.contains("140v") || (device_id & 0xFF00) == 0x6400 {
            return Self::Xe2LpgLunarLake;
        }
        if lower.contains("arrow") || (device_id & 0xFF00) == 0x7D00 {
            return Self::XeLpgPlusArrowLake;
        }
        if lower.contains("battlemage")
            || lower.contains("b580")
            || lower.contains("b570")
            || (device_id & 0xFF00) == 0xE200
        {
            return Self::Xe2HpgBattlemage;
        }
        if lower.contains("max") || lower.contains("ponte") || (device_id & 0xFF00) == 0x0B00 {
            return Self::XeHpcPonteVecchio;
        }
        if integrated {
            Self::Xe2LpgLunarLake
        } else {
            Self::Xe2HpgBattlemage
        }
    }
}

/// Unified Shared Memory (USM) placement strategy for Level Zero buffer allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UsmPlacementPolicy {
    ZeroCopySharedUsm,
    ExplicitDeviceUsm,
}

impl UsmPlacementPolicy {
    #[must_use]
    pub const fn for_profile(profile: IntelXeArchProfile) -> Self {
        if profile.prefers_zero_copy_shared_usm() {
            Self::ZeroCopySharedUsm
        } else {
            Self::ExplicitDeviceUsm
        }
    }
}

/// Supported Intel XMX DPAS / sub-group compute kernel families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum XmxKernelKind {
    W4A16Int4Gemv,
    FusedRmsNormSwiGlu,
    GatedDeltaNetScan,
    PagedFlashAttentionSwa,
}

/// Validated Level Zero / SPIR-V ND-range launch plan for an XMX kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XmxLaunchPlan {
    pub kernel: XmxKernelKind,
    pub profile: IntelXeArchProfile,
    pub global_work_size: [u32; 3],
    pub local_work_size: [u32; 3],
    pub sub_group_size: u32,
    pub dpas_m: u32,
    pub dpas_n: u32,
    pub dpas_k: u32,
    pub slm_bytes: u32,
    pub usm_policy: UsmPlacementPolicy,
    pub use_cpu_vnni_prefetch: bool,
}

fn require_probed(profile: IntelXeArchProfile) -> CoreResult<(u32, u32, u32, u32)> {
    if profile == IntelXeArchProfile::Unprobed {
        return Err(CoreError::Unsupported(
            "cannot plan XMX kernel launch for unprobed Intel XPU profile",
        ));
    }
    let (dm, dn, dk) = profile.dpas_tile_shape();
    Ok((profile.sub_group_width(), dm, dn, dk))
}

fn ceil_div_u32(val: u32, divisor: u32) -> u32 {
    val.saturating_add(divisor.saturating_sub(1)) / divisor
}

/// Plans an XMX DPAS `8x16` W4A16 / INT4 / NVFP4 GEMV or small-batch GEMM launch.
pub fn plan_w4a16_xmx_gemv(
    profile: IntelXeArchProfile,
    m: u32,
    n: u32,
    k: u32,
    group_size: u32,
) -> CoreResult<XmxLaunchPlan> {
    let (sg, dm, dn, dk) = require_probed(profile)?;
    if m == 0 || n == 0 || k == 0 || group_size == 0 || !group_size.is_multiple_of(32) {
        return Err(CoreError::InvalidLayout(
            "W4A16 XMX GEMV requires non-zero M, N, K and group_size multiple of 32",
        ));
    }
    let (wg_n, wg_m) = (sg * 4, 4);
    Ok(XmxLaunchPlan {
        kernel: XmxKernelKind::W4A16Int4Gemv,
        profile,
        global_work_size: [
            ceil_div_u32(n, wg_n) * wg_n,
            ceil_div_u32(m, wg_m) * wg_m,
            1,
        ],
        local_work_size: [wg_n, wg_m, 1],
        sub_group_size: sg,
        dpas_m: dm,
        dpas_n: dn,
        dpas_k: dk,
        slm_bytes: (wg_n * 16 * 2) + (wg_m * 16 * 2),
        usm_policy: UsmPlacementPolicy::for_profile(profile),
        use_cpu_vnni_prefetch: profile.supports_cpu_vnni_synergy() && m <= 4,
    })
}

/// Plans a fused RMSNorm + SwiGLU sub-group reduction kernel.
pub fn plan_fused_rmsnorm_swiglu(
    profile: IntelXeArchProfile,
    rows: u32,
    hidden: u32,
    ffn_dim: u32,
) -> CoreResult<XmxLaunchPlan> {
    let (sg, dm, dn, dk) = require_probed(profile)?;
    if rows == 0 || hidden == 0 || ffn_dim == 0 {
        return Err(CoreError::InvalidLayout(
            "Fused RMSNorm+SwiGLU requires non-zero rows, hidden, and ffn_dim",
        ));
    }
    let local_x = (sg * 8).min(256);
    Ok(XmxLaunchPlan {
        kernel: XmxKernelKind::FusedRmsNormSwiGlu,
        profile,
        global_work_size: [rows.saturating_mul(local_x), 1, 1],
        local_work_size: [local_x, 1, 1],
        sub_group_size: sg,
        dpas_m: dm,
        dpas_n: dn,
        dpas_k: dk,
        slm_bytes: (local_x / sg) * 4 + hidden.min(4096) * 2,
        usm_policy: UsmPlacementPolicy::for_profile(profile),
        use_cpu_vnni_prefetch: false,
    })
}

/// Plans a Gated DeltaNet linear recurrent state update kernel across batch and heads.
pub fn plan_gated_deltanet(
    profile: IntelXeArchProfile,
    batch: u32,
    heads: u32,
    head_dim: u32,
    seq_len: u32,
) -> CoreResult<XmxLaunchPlan> {
    let (sg, dm, dn, dk) = require_probed(profile)?;
    if batch == 0 || heads == 0 || head_dim == 0 || seq_len == 0 || !head_dim.is_multiple_of(sg) {
        return Err(CoreError::InvalidLayout(
            "Gated DeltaNet requires non-zero dims and head_dim divisible by sub_group_width",
        ));
    }
    let local_x = head_dim.min(128);
    Ok(XmxLaunchPlan {
        kernel: XmxKernelKind::GatedDeltaNetScan,
        profile,
        global_work_size: [local_x, heads, batch],
        local_work_size: [local_x, 1, 1],
        sub_group_size: sg,
        dpas_m: dm,
        dpas_n: dn,
        dpas_k: dk,
        slm_bytes: head_dim.saturating_mul(head_dim).min(16_384) * 2,
        usm_policy: UsmPlacementPolicy::for_profile(profile),
        use_cpu_vnni_prefetch: profile.supports_cpu_vnni_synergy() && seq_len == 1,
    })
}

/// Plans a Paged FlashAttention + Sliding Window Attention (SWA) ring-buffer kernel.
#[allow(clippy::too_many_arguments)]
pub fn plan_paged_flash_attention_swa(
    profile: IntelXeArchProfile,
    batch: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_len: u32,
    page_size: u32,
    swa_window: u32,
) -> CoreResult<XmxLaunchPlan> {
    let (sg, dm, dn, dk) = require_probed(profile)?;
    if batch == 0
        || num_q_heads == 0
        || num_kv_heads == 0
        || !num_q_heads.is_multiple_of(num_kv_heads)
        || head_dim == 0
        || page_size == 0
        || swa_window == 0
    {
        return Err(CoreError::InvalidLayout(
            "Paged FlashAttention SWA requires valid GQA head ratio and non-zero page/window sizes",
        ));
    }
    let local_x = sg * 4;
    let pages = ceil_div_u32(kv_len.min(swa_window).max(1), page_size);
    Ok(XmxLaunchPlan {
        kernel: XmxKernelKind::PagedFlashAttentionSwa,
        profile,
        global_work_size: [local_x, num_q_heads, batch],
        local_work_size: [local_x, 1, 1],
        sub_group_size: sg,
        dpas_m: dm,
        dpas_n: dn,
        dpas_k: dk,
        slm_bytes: page_size.min(64) * head_dim * 4 + pages.min(64) * 4,
        usm_policy: UsmPlacementPolicy::for_profile(profile),
        use_cpu_vnni_prefetch: profile.supports_cpu_vnni_synergy() && kv_len <= swa_window,
    })
}

/// Returns the SYCL / OpenCL-C SPIR-V XMX DPAS (`8x16`) kernel source template for a kernel family.
#[must_use]
pub const fn xmx_kernel_source(kind: XmxKernelKind, profile: IntelXeArchProfile) -> &'static str {
    match (kind, profile.prefers_zero_copy_shared_usm()) {
        (XmxKernelKind::W4A16Int4Gemv, true) => {
            "// Intel Xe2/Xe3 Unified Memory (zeMemAllocShared) W4A16/INT4 XMX DPAS 8x16 GEMV\n\
             __attribute__((intel_reqd_sub_group_size(16)))\n\
             kernel void tv_xmx_w4a16_gemv_usm(global const half* act, global const uchar* q4_w,\n\
               global const half* scales, global float* out, int k, int n) {\n\
               float8 acc = (float8)(0.0f); /* intel_sub_group_f16_f16_matrix_mad_k16 */\n\
             }\n"
        }
        (XmxKernelKind::W4A16Int4Gemv, false) => {
            "// Intel Arc Battlemage / Data Center Max Discrete XMX DPAS 8x16 W4A16/INT4 GEMV\n\
             __attribute__((intel_reqd_sub_group_size(16)))\n\
             kernel void tv_xmx_w4a16_gemv_dev(global const half* act, global const uchar* q4_w,\n\
               global const half* scales, global float* out, int k, int n) {\n\
               float8 acc = (float8)(0.0f); /* intel_sub_group_f16_f16_matrix_mad_k16 */\n\
             }\n"
        }
        (XmxKernelKind::FusedRmsNormSwiGlu, _) => {
            "// Intel Xe2/Xe3 Sub-Group Fused RMSNorm + SwiGLU\n\
             __attribute__((intel_reqd_sub_group_size(16)))\n\
             kernel void tv_xmx_fused_rmsnorm_swiglu(global const float* x, global const float* w,\n\
               global float* gate, global float* up, global float* out, float eps) {\n\
               /* sub_group_reduce_add(sq) -> rsqrt -> silu(gate) * up */\n\
             }\n"
        }
        (XmxKernelKind::GatedDeltaNetScan, _) => {
            "// Intel Xe2/Xe3 XMX Gated DeltaNet Linear Recurrent Scan\n\
             __attribute__((intel_reqd_sub_group_size(16)))\n\
             kernel void tv_xmx_gated_deltanet(global float* state, global const half* q,\n\
               global const half* k, global const half* v, global const float* beta) {\n\
               /* S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T */\n\
             }\n"
        }
        (XmxKernelKind::PagedFlashAttentionSwa, _) => {
            "// Intel Xe2/Xe3 XMX Paged FlashAttention + SWA Ring Buffer\n\
             __attribute__((intel_reqd_sub_group_size(16)))\n\
             kernel void tv_xmx_paged_flash_attn_swa(global const half* q, global const half* k_pages,\n\
               global const half* v_pages, global const int* block_table, global float* out, int swa_window) {\n\
               /* online softmax + DPAS QK^T and PV over ring-indexed KV pages */\n\
             }\n"
        }
    }
}

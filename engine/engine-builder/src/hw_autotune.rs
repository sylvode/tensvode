//! Apple Silicon and host hardware auto-tuner for zero-config Qwen4 inference defaults.
//!
//! Detects unified memory capacity safely (without `unsafe` code) to distinguish compact
//! 32 GB Apple Silicon laptops (e.g., M2 Max 32 GB) from 64 GB balanced systems and 128 GB+
//! workstations (e.g., M5 Max 128 GB). Explicit environment variables always override
//! auto-tuned defaults.

/// Byte constant for 1 GiB.
pub const GIB: u64 = 1024 * 1024 * 1024;
/// Default initial dynamic KV allocation in tokens.
pub const DEFAULT_INITIAL_KV_TOKENS: usize = 4096;
/// Default logical maximum context length when `TV_QWEN4_MAX_SEQ_LEN` / `TV_MAX_SEQ_LEN` is unset (1M).
pub const DEFAULT_MAX_SEQ_LEN: usize = 1_048_576;

/// Detected Apple Silicon chip generation for cross-generation Metal kernel auto-tuning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppleSiliconGen {
    Apple7M1,
    Apple8M2,
    Apple9M3M4,
    Apple10M5,
    Other,
}

/// Detected Apple Silicon GPU core tier (Base / Pro / Max / Ultra).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppleGpuTier {
    Base,
    Pro,
    Max,
    Ultra,
}

/// Unified Apple Silicon GPU + memory profile driving zero-config prefill tile size,
/// Split-KV FlashDecoding partition count, and prefix checkpoint bank depth across M1..M5.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppleGpuProfile {
    pub generation: AppleSiliconGen,
    pub gpu_tier: AppleGpuTier,
    pub estimated_gpu_cores: usize,
    pub memory_tier: HardwareMemoryTier,
    pub recommended_prefill_tile: usize,
    pub recommended_split_kv_splits: usize,
    pub recommended_prefix_slots: usize,
}

/// Classifies an Apple Silicon brand string and RAM size into an [`AppleGpuProfile`].
#[must_use]
pub fn classify_apple_gpu_profile(
    brand: &str,
    total_ram_bytes: u64,
    unified_memory: bool,
) -> AppleGpuProfile {
    let hw = classify_hardware_profile(total_ram_bytes, unified_memory);
    let lower = brand.to_ascii_lowercase();
    let generation = if lower.contains("m5") {
        AppleSiliconGen::Apple10M5
    } else if lower.contains("m4") || lower.contains("m3") {
        AppleSiliconGen::Apple9M3M4
    } else if lower.contains("m2") {
        AppleSiliconGen::Apple8M2
    } else if lower.contains("m1") {
        AppleSiliconGen::Apple7M1
    } else {
        AppleSiliconGen::Other
    };
    let gpu_tier = if lower.contains("ultra") {
        AppleGpuTier::Ultra
    } else if lower.contains("max") {
        AppleGpuTier::Max
    } else if lower.contains("pro") {
        AppleGpuTier::Pro
    } else {
        AppleGpuTier::Base
    };
    let estimated_gpu_cores = match (generation, gpu_tier) {
        (_, AppleGpuTier::Ultra) => 64,
        (AppleSiliconGen::Apple10M5 | AppleSiliconGen::Apple9M3M4, AppleGpuTier::Max) => 40,
        (AppleSiliconGen::Apple8M2, AppleGpuTier::Max) => 38,
        (AppleSiliconGen::Apple7M1, AppleGpuTier::Max) => 32,
        (_, AppleGpuTier::Max) => 32,
        (_, AppleGpuTier::Pro) => 18,
        (_, AppleGpuTier::Base) => 10,
    };
    let recommended_prefill_tile = if !unified_memory
        || total_ram_bytes < 24 * GIB
        || (matches!(gpu_tier, AppleGpuTier::Base) && total_ram_bytes < 32 * GIB)
    {
        256
    } else {
        512
    };
    let recommended_split_kv_splits = match gpu_tier {
        AppleGpuTier::Ultra | AppleGpuTier::Max => 32,
        AppleGpuTier::Pro => 16,
        AppleGpuTier::Base => 8,
    };
    let recommended_prefix_slots = if total_ram_bytes >= 32 * GIB { 3 } else { 2 };
    AppleGpuProfile {
        generation,
        gpu_tier,
        estimated_gpu_cores,
        memory_tier: hw.tier,
        recommended_prefill_tile,
        recommended_split_kv_splits,
        recommended_prefix_slots,
    }
}

/// Detects the current host's [`AppleGpuProfile`] using safe `sysctl` queries (zero `unsafe`).
#[must_use]
pub fn detect_apple_gpu_profile() -> AppleGpuProfile {
    let total_ram_bytes = detect_total_ram_bytes().unwrap_or(16 * GIB);
    let unified_memory = cfg!(all(target_os = "macos", target_arch = "aarch64"));
    let brand = detect_cpu_brand_string().unwrap_or_default();
    classify_apple_gpu_profile(&brand, total_ram_bytes, unified_memory)
}

fn detect_cpu_brand_string() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        let output = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        String::from_utf8(output.stdout)
            .ok()
            .map(|s| s.trim().to_string())
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Coarse hardware memory tier used to derive zero-config Qwen4 execution defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HardwareMemoryTier {
    /// Unified-memory Apple Silicon host with <= 48 GB RAM (e.g., 16/24/32/36 GB M2 Max).
    Compact32Gb,
    /// Unified-memory Apple Silicon host with 48..96 GB RAM (e.g., 48/64 GB).
    Balanced64Gb,
    /// Unified-memory Apple Silicon workstation with >= 96 GB RAM (e.g., 128 GB M5 Max).
    Workstation128GbPlus,
    /// Non-unified or CPU-only host without Apple Silicon unified GPU memory.
    CpuOnly,
}

/// Detected host memory and GPU working-set profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwareProfile {
    /// Total physical host RAM in bytes.
    pub total_ram_bytes: u64,
    /// Whether CPU and GPU share a unified memory pool (Apple Silicon).
    pub unified_memory: bool,
    /// Recommended GPU working-set budget in bytes (`0` when `unified_memory == false`).
    pub gpu_working_set_bytes: u64,
    /// Derived memory tier for auto-tuning.
    pub tier: HardwareMemoryTier,
}

/// Resolved Qwen4 runtime tuning configuration after combining hardware defaults and env vars.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4AutoTuneConfig {
    /// Q4 fast-decode level (`0` = exact default, `1` = balanced fast, `2` = aggressive fast).
    pub q4_fast_mode: u8,
    /// Whether per-head symmetric INT8 KV cache compression is enabled.
    pub kv_int8: bool,
    /// Whether 32 GB low-memory MoE expert streaming is enabled.
    pub streaming_experts_32g: bool,
    /// Initial dynamically allocated KV capacity in tokens.
    pub initial_kv_tokens: usize,
    /// Maximum logical context length in tokens.
    pub max_seq_len: usize,
    /// Optional thinking token budget (`None` = unlimited).
    pub think_budget: Option<usize>,
    /// Whether the sparse Top-K attention indexer is enabled for long contexts.
    pub sparse_indexer: bool,
}

/// Classifies a `(total_ram_bytes, unified_memory)` pair into a `HardwareProfile`.
#[must_use]
pub const fn classify_hardware_profile(
    total_ram_bytes: u64,
    unified_memory: bool,
) -> HardwareProfile {
    if !unified_memory || total_ram_bytes == 0 {
        return HardwareProfile {
            total_ram_bytes,
            unified_memory: false,
            gpu_working_set_bytes: 0,
            tier: HardwareMemoryTier::CpuOnly,
        };
    }
    // Apple Silicon Metal default recommendedMaxWorkingSetSize is ~75% of unified RAM.
    let gpu_working_set_bytes = (total_ram_bytes / 4).saturating_mul(3);
    let tier = if total_ram_bytes >= 96 * GIB {
        HardwareMemoryTier::Workstation128GbPlus
    } else if total_ram_bytes >= 48 * GIB {
        HardwareMemoryTier::Balanced64Gb
    } else {
        HardwareMemoryTier::Compact32Gb
    };
    HardwareProfile {
        total_ram_bytes,
        unified_memory: true,
        gpu_working_set_bytes,
        tier,
    }
}

/// Detects the current host's physical memory and unified-GPU profile using pure safe Rust.
#[must_use]
pub fn detect_hardware_profile() -> HardwareProfile {
    let total_ram_bytes = detect_total_ram_bytes().unwrap_or(16 * GIB);
    let unified_memory = cfg!(all(target_os = "macos", target_arch = "aarch64"));
    classify_hardware_profile(total_ram_bytes, unified_memory)
}

fn detect_total_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let output = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8(output.stdout).ok()?;
        text.trim().parse::<u64>().ok()
    }
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_linux_meminfo_bytes(&meminfo)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_linux_meminfo_bytes(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kib_str = rest.split_whitespace().next()?;
            let kib = kib_str.parse::<u64>().ok()?;
            return kib.checked_mul(1024);
        }
    }
    None
}

fn parse_env_bool(raw: &str) -> Option<bool> {
    let v = raw.trim();
    if v == "1"
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("yes")
        || v.eq_ignore_ascii_case("on")
    {
        Some(true)
    } else if v == "0"
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("no")
        || v.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else {
        None
    }
}

fn parse_env_think_budget(raw: &str) -> Option<Option<usize>> {
    let v = raw.trim();
    if v.is_empty() || v == "0" || v.eq_ignore_ascii_case("none") || v.eq_ignore_ascii_case("off") {
        return Some(None);
    }
    v.parse::<usize>().ok().map(Some)
}

/// Resolves the optimal Qwen4 configuration for `profile` and `model_bytes`, applying strict
/// precedence for explicit process environment variables:
/// - `TV_QWEN4_Q4_FAST`
/// - `TV_QWEN4_KV_INT8`
/// - `TV_LOW_MEM_32G`
/// - `TV_QWEN4_MAX_SEQ_LEN`
/// - `TV_QWEN4_THINK_BUDGET`
/// - `TV_QWEN4_SPARSE_INDEXER`
#[must_use]
pub fn resolve_qwen4_autotune(profile: &HardwareProfile, model_bytes: u64) -> Qwen4AutoTuneConfig {
    resolve_qwen4_autotune_with_env(profile, model_bytes, |key| std::env::var(key).ok())
}

/// Deterministic core of `resolve_qwen4_autotune` accepting an environment lookup function.
#[must_use]
pub fn resolve_qwen4_autotune_with_env<F>(
    profile: &HardwareProfile,
    model_bytes: u64,
    get_env: F,
) -> Qwen4AutoTuneConfig
where
    F: Fn(&str) -> Option<String>,
{
    let max_seq_len = get_env("TV_QWEN4_MAX_SEQ_LEN")
        .or_else(|| get_env("TV_MAX_SEQ_LEN"))
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_MAX_SEQ_LEN);

    let initial_kv_tokens = DEFAULT_INITIAL_KV_TOKENS.min(max_seq_len);

    // Hardware-tier auto-tuned defaults before environment overrides.
    let (mut q4_fast_mode, mut kv_int8, mut streaming_experts_32g, mut sparse_indexer) =
        match profile.tier {
            HardwareMemoryTier::Compact32Gb => {
                (2_u8, true, model_bytes > 24 * GIB, max_seq_len >= 8192)
            }
            HardwareMemoryTier::Balanced64Gb => (
                u8::from(model_bytes > 24 * GIB),
                max_seq_len >= 65_536 || model_bytes > 40 * GIB,
                model_bytes > 48 * GIB,
                max_seq_len >= 16_384,
            ),
            HardwareMemoryTier::Workstation128GbPlus => {
                (0_u8, max_seq_len >= 65_536, false, max_seq_len >= 32_768)
            }
            HardwareMemoryTier::CpuOnly => (0_u8, max_seq_len >= 65_536, false, false),
        };

    let mut think_budget: Option<usize> = None;

    // Explicit environment variables always take strict precedence over auto-tuned defaults.
    if let Some(raw) = get_env("TV_QWEN4_Q4_FAST") {
        if let Ok(mode) = raw.trim().parse::<u8>() {
            q4_fast_mode = mode.min(2);
        }
    }
    if let Some(raw) = get_env("TV_QWEN4_KV_INT8") {
        if let Some(flag) = parse_env_bool(&raw) {
            kv_int8 = flag;
        }
    }
    if let Some(raw) = get_env("TV_LOW_MEM_32G") {
        if let Some(flag) = parse_env_bool(&raw) {
            streaming_experts_32g = flag;
        }
    }
    if let Some(raw) = get_env("TV_QWEN4_THINK_BUDGET") {
        if let Some(parsed) = parse_env_think_budget(&raw) {
            think_budget = parsed;
        }
    }
    if let Some(raw) = get_env("TV_QWEN4_SPARSE_INDEXER") {
        if let Some(flag) = parse_env_bool(&raw) {
            sparse_indexer = flag;
        }
    }

    Qwen4AutoTuneConfig {
        q4_fast_mode,
        kv_int8,
        streaming_experts_32g,
        initial_kv_tokens,
        max_seq_len,
        think_budget,
        sparse_indexer,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn env_from(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: BTreeMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |key: &str| map.get(key).cloned()
    }

    #[test]
    fn compact_32gb_m2_max_autotunes_for_32gib_qwen4_35b() {
        let m2_32g = classify_hardware_profile(32 * GIB, true);
        assert_eq!(m2_32g.tier, HardwareMemoryTier::Compact32Gb);
        assert!(m2_32g.unified_memory);
        assert_eq!(m2_32g.gpu_working_set_bytes, 24 * GIB);

        let cfg = resolve_qwen4_autotune_with_env(&m2_32g, 32 * GIB, env_from(&[]));
        assert_eq!(cfg.q4_fast_mode, 2);
        assert!(cfg.kv_int8);
        assert!(cfg.streaming_experts_32g);
        assert_eq!(cfg.initial_kv_tokens, 4096);
        assert_eq!(cfg.max_seq_len, 1_048_576);
        assert!(cfg.sparse_indexer);
        assert_eq!(cfg.think_budget, None);

        // Smaller 16 GiB model on 32 GB M2 Max does not force expert streaming.
        let cfg_small = resolve_qwen4_autotune_with_env(&m2_32g, 16 * GIB, env_from(&[]));
        assert!(!cfg_small.streaming_experts_32g);
        assert_eq!(cfg_small.q4_fast_mode, 2);
        assert!(cfg_small.kv_int8);
    }

    #[test]
    fn balanced_64gb_autotunes_moderately() {
        let host_64g = classify_hardware_profile(64 * GIB, true);
        assert_eq!(host_64g.tier, HardwareMemoryTier::Balanced64Gb);
        assert_eq!(host_64g.gpu_working_set_bytes, 48 * GIB);

        let cfg = resolve_qwen4_autotune_with_env(&host_64g, 32 * GIB, env_from(&[]));
        assert_eq!(cfg.q4_fast_mode, 1);
        assert!(cfg.kv_int8);
        assert!(!cfg.streaming_experts_32g);
        assert_eq!(cfg.initial_kv_tokens, 4096);
        assert_eq!(cfg.max_seq_len, 1_048_576);

        let cfg_32k = resolve_qwen4_autotune_with_env(
            &host_64g,
            32 * GIB,
            env_from(&[("TV_QWEN4_MAX_SEQ_LEN", "32768")]),
        );
        assert!(!cfg_32k.kv_int8);

        // Long 131K context on 64 GB auto-enables INT8 KV.
        let cfg_long = resolve_qwen4_autotune_with_env(
            &host_64g,
            32 * GIB,
            env_from(&[("TV_QWEN4_MAX_SEQ_LEN", "131072")]),
        );
        assert!(cfg_long.kv_int8);
        assert_eq!(cfg_long.max_seq_len, 131_072);
    }

    #[test]
    fn workstation_128gb_m5_max_autotunes_full_gpu_residency() {
        let m5_128g = classify_hardware_profile(128 * GIB, true);
        assert_eq!(m5_128g.tier, HardwareMemoryTier::Workstation128GbPlus);
        assert_eq!(m5_128g.gpu_working_set_bytes, 96 * GIB);

        let cfg = resolve_qwen4_autotune_with_env(&m5_128g, 32 * GIB, env_from(&[]));
        assert_eq!(cfg.q4_fast_mode, 0);
        assert!(cfg.kv_int8);
        assert!(!cfg.streaming_experts_32g);
        assert_eq!(cfg.initial_kv_tokens, 4096);
        assert_eq!(cfg.max_seq_len, 1_048_576);
        assert!(cfg.sparse_indexer);

        let cfg_32k = resolve_qwen4_autotune_with_env(
            &m5_128g,
            32 * GIB,
            env_from(&[("TV_QWEN4_MAX_SEQ_LEN", "32768")]),
        );
        assert!(!cfg_32k.kv_int8);

        // At >= 65536 context on 128 GB M5 Max, INT8 KV auto-enables unless overridden.
        let cfg_64k = resolve_qwen4_autotune_with_env(
            &m5_128g,
            32 * GIB,
            env_from(&[("TV_QWEN4_MAX_SEQ_LEN", "65536")]),
        );
        assert!(cfg_64k.kv_int8);
        assert!(!cfg_64k.streaming_experts_32g);
        assert_eq!(cfg_64k.q4_fast_mode, 0);
    }

    #[test]
    fn explicit_env_vars_strictly_override_autotune_defaults() {
        let m2_32g = classify_hardware_profile(32 * GIB, true);
        let cfg = resolve_qwen4_autotune_with_env(
            &m2_32g,
            32 * GIB,
            env_from(&[
                ("TV_QWEN4_Q4_FAST", "0"),
                ("TV_QWEN4_KV_INT8", "0"),
                ("TV_LOW_MEM_32G", "false"),
                ("TV_QWEN4_MAX_SEQ_LEN", "262144"),
                ("TV_QWEN4_THINK_BUDGET", "1024"),
                ("TV_QWEN4_SPARSE_INDEXER", "0"),
            ]),
        );
        assert_eq!(cfg.q4_fast_mode, 0);
        assert!(!cfg.kv_int8);
        assert!(!cfg.streaming_experts_32g);
        assert_eq!(cfg.max_seq_len, 262_144);
        assert_eq!(cfg.initial_kv_tokens, 4096);
        assert_eq!(cfg.think_budget, Some(1024));
        assert!(!cfg.sparse_indexer);

        let m5_128g = classify_hardware_profile(128 * GIB, true);
        let cfg_m5_override = resolve_qwen4_autotune_with_env(
            &m5_128g,
            32 * GIB,
            env_from(&[
                ("TV_QWEN4_Q4_FAST", "2"),
                ("TV_QWEN4_KV_INT8", "1"),
                ("TV_LOW_MEM_32G", "1"),
                ("TV_QWEN4_THINK_BUDGET", "0"),
                ("TV_QWEN4_SPARSE_INDEXER", "true"),
            ]),
        );
        assert_eq!(cfg_m5_override.q4_fast_mode, 2);
        assert!(cfg_m5_override.kv_int8);
        assert!(cfg_m5_override.streaming_experts_32g);
        assert_eq!(cfg_m5_override.think_budget, None);
        assert!(cfg_m5_override.sparse_indexer);
    }

    #[test]
    fn detect_hardware_profile_and_linux_meminfo_parser() {
        let live = detect_hardware_profile();
        assert!(live.total_ram_bytes >= GIB);

        let sample = "MemTotal:       67108864 kB\nMemFree:        12345678 kB\n";
        assert_eq!(parse_linux_meminfo_bytes(sample), Some(64 * GIB));

        let cpu_only = classify_hardware_profile(64 * GIB, false);
        assert_eq!(cpu_only.tier, HardwareMemoryTier::CpuOnly);
        assert_eq!(cpu_only.gpu_working_set_bytes, 0);
    }

    #[test]
    fn apple_gpu_profile_autotunes_across_m1_to_m5_tiers() {
        let m1_base = classify_apple_gpu_profile("Apple M1", 16 * GIB, true);
        assert_eq!(m1_base.generation, AppleSiliconGen::Apple7M1);
        assert_eq!(m1_base.gpu_tier, AppleGpuTier::Base);
        assert_eq!(m1_base.recommended_prefill_tile, 256);
        assert_eq!(m1_base.recommended_split_kv_splits, 8);
        assert_eq!(m1_base.recommended_prefix_slots, 2);

        let m2_pro = classify_apple_gpu_profile("Apple M2 Pro", 32 * GIB, true);
        assert_eq!(m2_pro.generation, AppleSiliconGen::Apple8M2);
        assert_eq!(m2_pro.gpu_tier, AppleGpuTier::Pro);
        assert_eq!(m2_pro.recommended_prefill_tile, 512);
        assert_eq!(m2_pro.recommended_split_kv_splits, 16);
        assert_eq!(m2_pro.recommended_prefix_slots, 3);

        let m2_max = classify_apple_gpu_profile("Apple M2 Max", 32 * GIB, true);
        assert_eq!(m2_max.generation, AppleSiliconGen::Apple8M2);
        assert_eq!(m2_max.gpu_tier, AppleGpuTier::Max);
        assert_eq!(m2_max.estimated_gpu_cores, 38);
        assert_eq!(m2_max.recommended_prefill_tile, 512);
        assert_eq!(m2_max.recommended_split_kv_splits, 32);

        let m5_max = classify_apple_gpu_profile("Apple M5 Max", 128 * GIB, true);
        assert_eq!(m5_max.generation, AppleSiliconGen::Apple10M5);
        assert_eq!(m5_max.gpu_tier, AppleGpuTier::Max);
        assert_eq!(m5_max.estimated_gpu_cores, 40);
        assert_eq!(m5_max.recommended_split_kv_splits, 32);
    }
}

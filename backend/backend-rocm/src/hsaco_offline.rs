//! GPU-less offline real-ROCm-compiler `.hsaco` verification harness across heterogeneous AMD
//! architectures (`gfx942` CDNA 3 Wave64, `gfx1201` RDNA 4 Wave32, `gfx1151` Strix Halo Wave32).
//!
//! Exports the complete zero-omission production HIP module catalog (`38` `extern "C" __global__`
//! entry points across `5` modules), compiles every module via dynamically loaded real
//! `libhiprtc.so` (`hiprtcCompileProgram`), parses the emitted ELF64 `EM_AMDGPU` (`0xE0`) HSA code
//! objects to verify `EF_AMDGPU_MACH_*` target flags and exported kernel + `.kd` descriptor
//! symbols, runs mandatory negative controls (syntax/undefined intrinsic & invalid `gfx0000` ISA),
//! and stamps provenance strictly as `offline_real_rocm_compiler_hsaco_verified` (`0` GPU events).

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::Digest;

use crate::dense::{
    ROCM_DENSE_KERNEL_NAMES, ROCM_DENSE_MODULE_LABEL, build_rocm_dense_kernels_source,
};
use crate::hiprtc::DynamicHipRtc;
use crate::quant_subset::{
    ROCM_SYM_INT4_KERNEL_NAMES, ROCM_SYM_INT4_MODULE_LABEL, build_rocm_sym_int4_kernels_source,
};
use crate::rocm_inkling2_kernels::{
    ROCM_INKLING2_KERNEL_NAMES, ROCM_INKLING2_MODULE_LABEL, build_rocm_inkling2_kernels_source,
};
use crate::rocm_kernels::{
    HIP_FUSED_RMSNORM_SWIGLU_KERNEL, HIP_STRIX_HALO_ZERO_COPY_UNIFIED_KERNEL,
    HIP_SYM_INT4_G32_GEMV_W4A16_KERNEL, ROCM_DEVICE_PRELUDE_CPP, all_rocm_kernels,
};
use crate::rocm_nf4::{
    ROCM_NF4_KERNEL_NAMES, ROCM_NF4_MODULE_LABEL, build_rocm_nf4_kernels_source,
};

// --- Verified ELF64 AMDGPU HSA constants (ROCm 7.2 LLVM `llvm/BinaryFormat/ELF.h`) ---
pub const ELF_MAGIC: [u8; 4] = *b"\x7fELF";
pub const ELFCLASS64: u8 = 2;
pub const ELFDATA2LSB: u8 = 1;
pub const ELFOSABI_AMDGPU_HSA: u8 = 0x40;
pub const ET_DYN: u16 = 3;
pub const EM_AMDGPU: u16 = 0x00e0;
pub const EF_AMDGPU_MACH_MASK: u32 = 0x0000_00ff;
pub const EF_AMDGPU_MACH_AMDGCN_GFX942: u32 = 0x04c;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1151: u32 = 0x04a;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1201: u32 = 0x04e;
pub const AMDHSA_KERNEL_DESCRIPTOR_BYTES: u64 = 64;

const ELF64_EHDR_BYTES: usize = 64;
const ELF64_SHDR_BYTES: usize = 64;
const ELF64_SYM_BYTES: usize = 24;
const SHT_SYMTAB: u32 = 2;
const SHT_DYNSYM: u32 = 11;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;

/// Default 3-architecture pre-GPU offline `.hsaco` compilation matrix.
pub const ROCM_OFFLINE_TARGET_ARCHES: &[&str] = &["gfx942", "gfx1201", "gfx1151"];

/// Honest Anti-Fake-Green Gate 6 provenance tag separating offline real-compiler `.hsaco`
/// generation from live physical GPU execution (`hardware_measured`).
pub const ROCM_OFFLINE_PROVENANCE_TAG: &str = "offline_real_rocm_compiler_hsaco_verified";

/// Standalone module label covering the remaining `rocm_kernels.rs` catalog templates.
pub const ROCM_CATALOG_TEMPLATES_MODULE_LABEL: &str = "tv_rocm_catalog_templates_v1";

/// Kernel entry points in [`ROCM_CATALOG_TEMPLATES_MODULE_LABEL`] (`tv_rocm_causal_gqa_f32` is
/// already compiled in [`ROCM_DENSE_MODULE_LABEL`]).
pub const ROCM_CATALOG_TEMPLATES_KERNEL_NAMES: &[&str] = &[
    "tv_rocm_sym_int4_g32_gemv_w4a16_tpl",
    "tv_rocm_fused_rmsnorm_swiglu",
    "tv_rocm_strix_halo_unified_axpy",
];

/// Exact total count of unique production `extern "C" __global__` HIP kernels across all 5 modules.
pub const ROCM_TOTAL_PRODUCTION_KERNELS: usize = 38;

/// Builds the self-contained HIP C++ source for [`ROCM_CATALOG_TEMPLATES_MODULE_LABEL`].
#[must_use]
pub fn build_rocm_catalog_templates_source() -> String {
    let mut s = String::with_capacity(
        ROCM_DEVICE_PRELUDE_CPP.len()
            + HIP_SYM_INT4_G32_GEMV_W4A16_KERNEL.len()
            + HIP_FUSED_RMSNORM_SWIGLU_KERNEL.len()
            + HIP_STRIX_HALO_ZERO_COPY_UNIFIED_KERNEL.len()
            + 16,
    );
    s.push_str(ROCM_DEVICE_PRELUDE_CPP);
    s.push('\n');
    s.push_str(HIP_SYM_INT4_G32_GEMV_W4A16_KERNEL);
    s.push('\n');
    s.push_str(HIP_FUSED_RMSNORM_SWIGLU_KERNEL);
    s.push('\n');
    s.push_str(HIP_STRIX_HALO_ZERO_COPY_UNIFIED_KERNEL);
    s
}

/// Returns the expected `EF_AMDGPU_MACH` low-8-bit `e_flags` code for a supported `gfx*` target.
pub fn expected_ef_amdgpu_mach(arch_tag: &str) -> CoreResult<u32> {
    match arch_tag.trim() {
        "gfx942" => Ok(EF_AMDGPU_MACH_AMDGCN_GFX942),
        "gfx1201" => Ok(EF_AMDGPU_MACH_AMDGCN_GFX1201),
        "gfx1151" => Ok(EF_AMDGPU_MACH_AMDGCN_GFX1151),
        other => Err(CoreError::Config(match other {
            "" => "empty gfx* architecture tag in HSACO ELF verifier",
            _ => "unsupported gfx* architecture tag in HSACO ELF mach table",
        })),
    }
}

/// Returns the expected hardware wavefront width (`64` for CDNA 3 `gfx942`, `32` for RDNA `gfx1201`/`gfx1151`).
pub fn expected_arch_wavefront_size(arch_tag: &str) -> CoreResult<u32> {
    match arch_tag.trim() {
        "gfx942" => Ok(64),
        "gfx1201" | "gfx1151" => Ok(32),
        _ => Err(CoreError::Config(
            "unsupported gfx* architecture tag for wavefront width check",
        )),
    }
}

/// Production HIP module descriptor pairing its label, expected `__global__` symbols, and source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmProductionModuleSpec {
    pub module_label: &'static str,
    pub kernel_names: &'static [&'static str],
    pub source: String,
    pub source_sha256: String,
}

/// Returns all 5 production HIP modules (`38` unique `__global__` kernels, zero omissions).
#[must_use]
pub fn all_production_rocm_hip_modules() -> Vec<RocmProductionModuleSpec> {
    let raw: [(&'static str, &'static [&'static str], String); 5] = [
        (
            ROCM_DENSE_MODULE_LABEL,
            ROCM_DENSE_KERNEL_NAMES,
            build_rocm_dense_kernels_source(),
        ),
        (
            ROCM_SYM_INT4_MODULE_LABEL,
            ROCM_SYM_INT4_KERNEL_NAMES,
            build_rocm_sym_int4_kernels_source(),
        ),
        (
            ROCM_NF4_MODULE_LABEL,
            ROCM_NF4_KERNEL_NAMES,
            build_rocm_nf4_kernels_source(),
        ),
        (
            ROCM_INKLING2_MODULE_LABEL,
            ROCM_INKLING2_KERNEL_NAMES,
            build_rocm_inkling2_kernels_source(),
        ),
        (
            ROCM_CATALOG_TEMPLATES_MODULE_LABEL,
            ROCM_CATALOG_TEMPLATES_KERNEL_NAMES,
            build_rocm_catalog_templates_source(),
        ),
    ];
    raw.into_iter()
        .map(|(module_label, kernel_names, source)| {
            let source_sha256 = Digest::hash_raw(source.as_bytes()).to_hex();
            RocmProductionModuleSpec {
                module_label,
                kernel_names,
                source,
                source_sha256,
            }
        })
        .collect()
}

/// Scans `source` for `extern "C" __global__ void <name>` definitions and returns them in order.
#[must_use]
pub fn extract_global_kernel_entry_names(source: &str) -> Vec<String> {
    let marker = "extern \"C\" __global__ void ";
    let mut names = Vec::new();
    let mut rest = source;
    while let Some(idx) = rest.find(marker) {
        rest = &rest[idx + marker.len()..];
        let trimmed = rest.trim_start();
        let end = trimmed
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(trimmed.len());
        if end > 0 {
            names.push(trimmed[..end].to_string());
        }
        rest = &trimmed[end..];
    }
    names
}

/// Verifies static source completeness across all 5 production modules (`38` unique kernels,
/// zero `#include` directives, and 100% coverage of `all_rocm_kernels()`).
pub fn verify_production_catalog_completeness() -> CoreResult<usize> {
    let modules = all_production_rocm_hip_modules();
    let mut unique = BTreeSet::new();
    for m in &modules {
        if m.source.contains("#include") {
            return Err(CoreError::InvalidLayout(
                "production ROCm HIP module contains forbidden external #include directive",
            ));
        }
        let parsed = extract_global_kernel_entry_names(&m.source);
        let expected: Vec<String> = m.kernel_names.iter().map(|s| (*s).to_string()).collect();
        if parsed != expected {
            return Err(CoreError::InvalidLayout(
                "production ROCm module __global__ definitions diverge from declared kernel_names",
            ));
        }
        for &k in m.kernel_names {
            if !unique.insert(k) {
                return Err(CoreError::InvalidLayout(
                    "duplicate kernel entry across production ROCm modules",
                ));
            }
        }
    }
    for desc in all_rocm_kernels() {
        if !unique.contains(desc.entry_name) {
            return Err(CoreError::InvalidLayout(
                "catalog kernel from all_rocm_kernels() missing from offline HSACO suite",
            ));
        }
    }
    if unique.len() != ROCM_TOTAL_PRODUCTION_KERNELS {
        return Err(CoreError::InvalidLayout(
            "unexpected total production ROCm HIP kernel count",
        ));
    }
    Ok(unique.len())
}

/// Verified ELF64 AMDGPU HSA header and symbol-table summary for one compiled `.hsaco` object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmHsacoElfInspection {
    pub arch_tag: String,
    pub code_bytes_len: usize,
    pub code_sha256: String,
    pub os_abi: u8,
    pub abi_version: u8,
    pub e_type: u16,
    pub e_machine: u16,
    pub e_flags: u32,
    pub ef_amdgpu_mach: u32,
    pub verified_func_symbols: Vec<String>,
    pub verified_kd_symbols: Vec<String>,
}

fn read_u16_le(buf: &[u8], off: usize) -> CoreResult<u16> {
    let s = buf
        .get(off..off + 2)
        .ok_or(CoreError::InvalidLayout("truncated ELF64 u16 field"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> CoreResult<u32> {
    let s = buf
        .get(off..off + 4)
        .ok_or(CoreError::InvalidLayout("truncated ELF64 u32 field"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> CoreResult<u64> {
    let s = buf
        .get(off..off + 8)
        .ok_or(CoreError::InvalidLayout("truncated ELF64 u64 field"))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

/// Parses and validates a raw ELF64 `EM_AMDGPU` `.hsaco` code object against `expected_arch` and
/// `expected_kernels` (requiring both `<kernel>` `STT_FUNC` and `<kernel>.kd` 64-byte `STT_OBJECT`).
pub fn inspect_amdgpu_hsaco_elf(
    code_bytes: &[u8],
    expected_arch: &str,
    expected_kernels: &[&str],
) -> CoreResult<RocmHsacoElfInspection> {
    if code_bytes.len() < ELF64_EHDR_BYTES || code_bytes[0..4] != ELF_MAGIC {
        return Err(CoreError::InvalidLayout(
            "HSACO code object missing ELF64 magic (\\x7fELF)",
        ));
    }
    if code_bytes[4] != ELFCLASS64 || code_bytes[5] != ELFDATA2LSB {
        return Err(CoreError::InvalidLayout(
            "HSACO code object is not little-endian ELF64",
        ));
    }
    let os_abi = code_bytes[7];
    let abi_version = code_bytes[8];
    if os_abi != ELFOSABI_AMDGPU_HSA {
        return Err(CoreError::InvalidLayout(
            "HSACO code object EI_OSABI is not ELFOSABI_AMDGPU_HSA (0x40)",
        ));
    }
    let e_type = read_u16_le(code_bytes, 16)?;
    let e_machine = read_u16_le(code_bytes, 18)?;
    if e_type != ET_DYN || e_machine != EM_AMDGPU {
        return Err(CoreError::InvalidLayout(
            "HSACO code object is not ET_DYN + EM_AMDGPU (0x00e0)",
        ));
    }
    let e_shoff = usize::try_from(read_u64_le(code_bytes, 40)?)
        .map_err(|_| CoreError::InvalidLayout("ELF64 e_shoff overflow"))?;
    let e_flags = read_u32_le(code_bytes, 48)?;
    let ef_mach = e_flags & EF_AMDGPU_MACH_MASK;
    let exp_mach = expected_ef_amdgpu_mach(expected_arch)?;
    if ef_mach != exp_mach {
        return Err(CoreError::InvalidLayout(
            "HSACO ELF e_flags EF_AMDGPU_MACH does not match target gfx* architecture",
        ));
    }
    let e_shentsize = usize::from(read_u16_le(code_bytes, 58)?);
    let e_shnum = usize::from(read_u16_le(code_bytes, 60)?);
    if e_shnum == 0 || e_shentsize < ELF64_SHDR_BYTES {
        return Err(CoreError::InvalidLayout(
            "HSACO ELF64 missing section header table",
        ));
    }
    let sh_end = e_shoff
        .checked_add(
            e_shnum
                .checked_mul(e_shentsize)
                .ok_or(CoreError::InvalidLayout("ELF64 shdr size overflow"))?,
        )
        .ok_or(CoreError::InvalidLayout("ELF64 shdr table overflow"))?;
    if sh_end > code_bytes.len() {
        return Err(CoreError::InvalidLayout(
            "HSACO ELF64 section header table out of bounds",
        ));
    }

    let mut func_syms = BTreeSet::new();
    let mut kd_syms = BTreeSet::new();

    for s_idx in 0..e_shnum {
        let sh_off = e_shoff + s_idx * e_shentsize;
        let sh_type = read_u32_le(code_bytes, sh_off + 4)?;
        if sh_type != SHT_SYMTAB && sh_type != SHT_DYNSYM {
            continue;
        }
        let sym_offset = usize::try_from(read_u64_le(code_bytes, sh_off + 24)?)
            .map_err(|_| CoreError::InvalidLayout("ELF64 symtab offset overflow"))?;
        let sym_size = usize::try_from(read_u64_le(code_bytes, sh_off + 32)?)
            .map_err(|_| CoreError::InvalidLayout("ELF64 symtab size overflow"))?;
        let str_link = usize::try_from(read_u32_le(code_bytes, sh_off + 40)?)
            .map_err(|_| CoreError::InvalidLayout("ELF64 sh_link overflow"))?;
        let sym_entsize = usize::try_from(read_u64_le(code_bytes, sh_off + 56)?)
            .map_err(|_| CoreError::InvalidLayout("ELF64 syment overflow"))?
            .max(ELF64_SYM_BYTES);
        if str_link >= e_shnum {
            return Err(CoreError::InvalidLayout("ELF64 sh_link out of range"));
        }
        let str_sh = e_shoff + str_link * e_shentsize;
        let str_off = usize::try_from(read_u64_le(code_bytes, str_sh + 24)?)
            .map_err(|_| CoreError::InvalidLayout("ELF64 strtab offset overflow"))?;
        let str_sz = usize::try_from(read_u64_le(code_bytes, str_sh + 32)?)
            .map_err(|_| CoreError::InvalidLayout("ELF64 strtab size overflow"))?;
        let strtab = code_bytes
            .get(str_off..str_off.saturating_add(str_sz))
            .ok_or(CoreError::InvalidLayout("ELF64 strtab out of bounds"))?;
        let symtab = code_bytes
            .get(sym_offset..sym_offset.saturating_add(sym_size))
            .ok_or(CoreError::InvalidLayout("ELF64 symtab out of bounds"))?;

        let n_syms = symtab.len() / sym_entsize;
        for i in 0..n_syms {
            let base = i * sym_entsize;
            let st_name = usize::try_from(read_u32_le(symtab, base)?)
                .map_err(|_| CoreError::InvalidLayout("ELF64 st_name overflow"))?;
            let st_info = symtab[base + 4];
            let st_shndx = read_u16_le(symtab, base + 6)?;
            let st_size = read_u64_le(symtab, base + 16)?;
            if st_name == 0 || st_shndx == 0 || st_name >= strtab.len() {
                continue;
            }
            let tail = &strtab[st_name..];
            let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
            let Ok(sym_name) = core::str::from_utf8(&tail[..nul]) else {
                continue;
            };
            let st_type = st_info & 0x0f;
            if st_type == STT_FUNC && st_size > 0 {
                func_syms.insert(sym_name.to_string());
            } else if st_type == STT_OBJECT
                && sym_name.ends_with(".kd")
                && st_size == AMDHSA_KERNEL_DESCRIPTOR_BYTES
            {
                kd_syms.insert(sym_name.to_string());
            }
        }
    }

    let mut verified_funcs = Vec::with_capacity(expected_kernels.len());
    let mut verified_kds = Vec::with_capacity(expected_kernels.len());
    for &k in expected_kernels {
        if !func_syms.contains(k) {
            return Err(CoreError::IoError(format!(
                "HSACO ELF for `{expected_arch}` missing STT_FUNC entry symbol `{k}`"
            )));
        }
        let kd = format!("{k}.kd");
        if !kd_syms.contains(&kd) {
            return Err(CoreError::IoError(format!(
                "HSACO ELF for `{expected_arch}` missing 64-byte kernel descriptor `{kd}`"
            )));
        }
        verified_funcs.push(k.to_string());
        verified_kds.push(kd);
    }

    Ok(RocmHsacoElfInspection {
        arch_tag: expected_arch.trim().to_string(),
        code_bytes_len: code_bytes.len(),
        code_sha256: Digest::hash_raw(code_bytes).to_hex(),
        os_abi,
        abi_version,
        e_type,
        e_machine,
        e_flags,
        ef_amdgpu_mach: ef_mach,
        verified_func_symbols: verified_funcs,
        verified_kd_symbols: verified_kds,
    })
}

/// Result of compiling one `(module, arch)` pair via real `libhiprtc.so` + ELF64 verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmOfflineCompiledArtifact {
    pub module_label: String,
    pub arch_tag: String,
    pub expected_wavefront_size: u32,
    pub source_sha256: String,
    pub hsaco_sha256: String,
    pub hsaco_bytes: usize,
    pub e_flags: u32,
    pub ef_amdgpu_mach: u32,
    pub kernel_count: usize,
    pub compile_log: String,
}

/// Summary of the offline 3-architecture real-`libhiprtc` `.hsaco` compilation + negative-control suite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmOfflineHiprtcSuiteReport {
    pub provenance: &'static str,
    pub hardware_executed: bool,
    pub hip_event_completions: u64,
    pub hiprtc_loaded_path: String,
    pub hiprtc_version: (i32, i32),
    pub architectures: Vec<String>,
    pub modules_count: usize,
    pub unique_kernels_per_arch: usize,
    pub total_compiled_kernel_entrypoints: usize,
    pub artifacts: Vec<RocmOfflineCompiledArtifact>,
    pub neg_undefined_intrinsic_rejected: bool,
    pub neg_invalid_arch_gfx0000_rejected: bool,
}

/// Compiles all 5 production HIP modules (`38` unique kernels) across `arches` using a real
/// non-mock [`DynamicHipRtc`], verifies every emitted ELF64 `EM_AMDGPU` `.hsaco` and its exported
/// symbols, runs both mandatory negative controls, and optionally writes `.hip` + `.hsaco` files
/// into `dump_dir`.
#[cfg(unix)]
pub fn compile_and_verify_offline_hiprtc_suite(
    rtc: &DynamicHipRtc,
    arches: &[&str],
    dump_dir: Option<&Path>,
) -> CoreResult<RocmOfflineHiprtcSuiteReport> {
    if rtc.is_mock_hiprtc() {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "compile_and_verify_offline_hiprtc_suite",
            "mock HIPRTC library rejected from offline real-ROCm-compiler HSACO gate",
        ));
    }
    if arches.is_empty() {
        return Err(CoreError::Config(
            "offline HIPRTC verification requires at least one target gfx* architecture",
        ));
    }
    let unique_kernels = verify_production_catalog_completeness()?;
    let modules = all_production_rocm_hip_modules();

    if let Some(dir) = dump_dir {
        fs::create_dir_all(dir).map_err(|e| {
            CoreError::IoError(format!(
                "failed to create offline HSACO dump directory `{}`: {e}",
                dir.display()
            ))
        })?;
        for m in &modules {
            let src_path = dir.join(format!("{}.hip", m.module_label));
            fs::write(&src_path, m.source.as_bytes()).map_err(|e| {
                CoreError::IoError(format!("failed writing `{}`: {e}", src_path.display()))
            })?;
        }
    }

    let compile_flags = ["-O3", "-Wall", "-Wextra", "-Werror"];
    let mut artifacts = Vec::with_capacity(modules.len() * arches.len());
    let mut arch_list = Vec::with_capacity(arches.len());

    for &raw_arch in arches {
        let arch = raw_arch.trim();
        let exp_wave = expected_arch_wavefront_size(arch)?;
        arch_list.push(arch.to_string());
        for m in &modules {
            let prog_name = format!("{}.hip", m.module_label);
            let compiled = rtc.compile_hip_source(&m.source, &prog_name, arch, &compile_flags)?;
            if compiled.is_mock {
                return Err(CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "compile_and_verify_offline_hiprtc_suite",
                    "mock compiled object rejected",
                ));
            }
            let elf = inspect_amdgpu_hsaco_elf(&compiled.code_bytes, arch, m.kernel_names)?;
            if let Some(dir) = dump_dir {
                let hsaco_path = dir.join(format!("{}__{}__hiprtc.hsaco", m.module_label, arch));
                fs::write(&hsaco_path, &compiled.code_bytes).map_err(|e| {
                    CoreError::IoError(format!("failed writing `{}`: {e}", hsaco_path.display()))
                })?;
            }
            artifacts.push(RocmOfflineCompiledArtifact {
                module_label: m.module_label.to_string(),
                arch_tag: arch.to_string(),
                expected_wavefront_size: exp_wave,
                source_sha256: m.source_sha256.clone(),
                hsaco_sha256: elf.code_sha256,
                hsaco_bytes: elf.code_bytes_len,
                e_flags: elf.e_flags,
                ef_amdgpu_mach: elf.ef_amdgpu_mach,
                kernel_count: elf.verified_func_symbols.len(),
                compile_log: compiled.compile_log,
            });
        }
    }

    // Negative Control 1: undefined intrinsic + syntax error MUST fail closed in real libhiprtc.
    let broken_src = r#"
extern "C" __global__ void tv_rocm_neg_broken_kernel(float* out) {
    out[0] = __tv_nonexistent_rocm_builtin_intrinsic_999(1.0f)
}
"#;
    let first_arch = arch_list[0].as_str();
    if rtc
        .compile_hip_source(broken_src, "neg_broken.hip", first_arch, &["-O3"])
        .is_ok()
    {
        return Err(CoreError::IoError(
            "HIPRTC negative control failed: broken kernel source unexpectedly compiled"
                .to_string(),
        ));
    }

    // Negative Control 2: bogus `--gpu-architecture=gfx0000` MUST fail closed in real libhiprtc.
    let valid_probe = r#"
extern "C" __global__ void tv_rocm_neg_arch_probe(float* out) {
    out[0] = 1.0f;
}
"#;
    if rtc
        .compile_hip_source(valid_probe, "neg_arch.hip", "gfx0000", &["-O3"])
        .is_ok()
    {
        return Err(CoreError::IoError(
            "HIPRTC negative control failed: invalid target architecture gfx0000 unexpectedly compiled"
                .to_string(),
        ));
    }

    Ok(RocmOfflineHiprtcSuiteReport {
        provenance: ROCM_OFFLINE_PROVENANCE_TAG,
        hardware_executed: false,
        hip_event_completions: 0,
        hiprtc_loaded_path: rtc.loaded_path().to_string(),
        hiprtc_version: rtc.version(),
        total_compiled_kernel_entrypoints: unique_kernels * arch_list.len(),
        architectures: arch_list,
        modules_count: modules.len(),
        unique_kernels_per_arch: unique_kernels,
        artifacts,
        neg_undefined_intrinsic_rejected: true,
        neg_invalid_arch_gfx0000_rejected: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_minimal_synthetic_amdgpu_elf(e_machine: u16, e_flags: u32, func_sym: &str) -> Vec<u8> {
        let kd_sym = format!("{func_sym}.kd");
        let mut strtab = vec![0_u8];
        let func_name_off = strtab.len() as u32;
        strtab.extend_from_slice(func_sym.as_bytes());
        strtab.push(0);
        let kd_name_off = strtab.len() as u32;
        strtab.extend_from_slice(kd_sym.as_bytes());
        strtab.push(0);
        while !strtab.len().is_multiple_of(8) {
            strtab.push(0);
        }

        let mut symtab = vec![0_u8; ELF64_SYM_BYTES * 3];
        // sym[1]: STT_FUNC (bind=GLOBAL(1)<<4 | STT_FUNC(2) = 0x12), shndx=1, size=32
        symtab[24..28].copy_from_slice(&func_name_off.to_le_bytes());
        symtab[28] = 0x12;
        symtab[30..32].copy_from_slice(&1_u16.to_le_bytes());
        symtab[40..48].copy_from_slice(&32_u64.to_le_bytes());
        // sym[2]: STT_OBJECT `.kd` (0x11), shndx=1, size=64
        symtab[48..52].copy_from_slice(&kd_name_off.to_le_bytes());
        symtab[52] = 0x11;
        symtab[54..56].copy_from_slice(&1_u16.to_le_bytes());
        symtab[64..72].copy_from_slice(&AMDHSA_KERNEL_DESCRIPTOR_BYTES.to_le_bytes());

        let str_off = ELF64_EHDR_BYTES;
        let sym_off = str_off + strtab.len();
        let sh_off = sym_off + symtab.len();
        let mut elf = vec![0_u8; sh_off + ELF64_SHDR_BYTES * 3];
        elf[0..4].copy_from_slice(&ELF_MAGIC);
        elf[4] = ELFCLASS64;
        elf[5] = ELFDATA2LSB;
        elf[6] = 1;
        elf[7] = ELFOSABI_AMDGPU_HSA;
        elf[8] = 4;
        elf[16..18].copy_from_slice(&ET_DYN.to_le_bytes());
        elf[18..20].copy_from_slice(&e_machine.to_le_bytes());
        elf[20..24].copy_from_slice(&1_u32.to_le_bytes());
        elf[40..48].copy_from_slice(&(sh_off as u64).to_le_bytes());
        elf[48..52].copy_from_slice(&e_flags.to_le_bytes());
        elf[52..54].copy_from_slice(&(ELF64_EHDR_BYTES as u16).to_le_bytes());
        elf[58..60].copy_from_slice(&(ELF64_SHDR_BYTES as u16).to_le_bytes());
        elf[60..62].copy_from_slice(&3_u16.to_le_bytes());

        elf[str_off..str_off + strtab.len()].copy_from_slice(&strtab);
        elf[sym_off..sym_off + symtab.len()].copy_from_slice(&symtab);

        // shdr[1]: SHT_STRTAB (3)
        let sh1 = sh_off + ELF64_SHDR_BYTES;
        elf[sh1 + 4..sh1 + 8].copy_from_slice(&3_u32.to_le_bytes());
        elf[sh1 + 24..sh1 + 32].copy_from_slice(&(str_off as u64).to_le_bytes());
        elf[sh1 + 32..sh1 + 40].copy_from_slice(&(strtab.len() as u64).to_le_bytes());

        // shdr[2]: SHT_DYNSYM (11), sh_link = 1
        let sh2 = sh_off + ELF64_SHDR_BYTES * 2;
        elf[sh2 + 4..sh2 + 8].copy_from_slice(&SHT_DYNSYM.to_le_bytes());
        elf[sh2 + 24..sh2 + 32].copy_from_slice(&(sym_off as u64).to_le_bytes());
        elf[sh2 + 32..sh2 + 40].copy_from_slice(&(symtab.len() as u64).to_le_bytes());
        elf[sh2 + 40..sh2 + 44].copy_from_slice(&1_u32.to_le_bytes());
        elf[sh2 + 56..sh2 + 64].copy_from_slice(&(ELF64_SYM_BYTES as u64).to_le_bytes());
        elf
    }

    #[test]
    fn production_catalog_covers_all_38_unique_global_kernels_without_includes() -> CoreResult<()> {
        let count = verify_production_catalog_completeness()?;
        assert_eq!(count, 38);
        let modules = all_production_rocm_hip_modules();
        assert_eq!(modules.len(), 5);
        Ok(())
    }

    #[test]
    fn elf64_amdgpu_inspector_validates_mach_flags_and_rejects_mutations() -> CoreResult<()> {
        let valid_942 = build_minimal_synthetic_amdgpu_elf(EM_AMDGPU, 0x54c, "tv_k0");
        let rep = inspect_amdgpu_hsaco_elf(&valid_942, "gfx942", &["tv_k0"])?;
        assert_eq!(rep.ef_amdgpu_mach, EF_AMDGPU_MACH_AMDGCN_GFX942);
        assert_eq!(rep.verified_func_symbols, vec!["tv_k0"]);
        assert_eq!(rep.verified_kd_symbols, vec!["tv_k0.kd"]);

        // Negative Control A: wrong target arch (`gfx1201` expects `0x4e`, not `0x4c`)
        assert!(inspect_amdgpu_hsaco_elf(&valid_942, "gfx1201", &["tv_k0"]).is_err());
        // Negative Control B: missing expected kernel entry symbol
        assert!(inspect_amdgpu_hsaco_elf(&valid_942, "gfx942", &["tv_k0", "tv_missing"]).is_err());
        // Negative Control C: wrong ELF e_machine (`EM_X86_64 = 62`)
        let wrong_mach = build_minimal_synthetic_amdgpu_elf(62, 0x54c, "tv_k0");
        assert!(inspect_amdgpu_hsaco_elf(&wrong_mach, "gfx942", &["tv_k0"]).is_err());
        Ok(())
    }
}

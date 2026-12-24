//! Atomic SHA-256 content-addressed disk cache (`temp file + sync + rename`) for compiled HIPRTC
//! device code objects, with integrity verification and automatic recovery from corrupted entries.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_quant_core::{CanonicalEncoder, Digest};

use crate::hiprtc::DynamicHipRtc;

/// Current binary cache envelope & kernel parameter ABI layout version.
pub const ROCM_KERNEL_ABI_LAYOUT_VERSION: u32 = 1;

const CACHE_ENVELOPE_MAGIC: &[u8; 8] = b"TVRK0001";
const CACHE_ENVELOPE_HEADER_BYTES: usize = 40; // 8B magic + 32B raw SHA-256

static TEMP_FILE_NONCE: AtomicU64 = AtomicU64::new(1);

/// All domain parameters folded into the deterministic SHA-256 kernel cache key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmKernelCacheKeyInput<'a> {
    pub program_name: &'a str,
    pub source: &'a str,
    pub extra_flags: &'a [&'a str],
    pub arch_tag: &'a str,
    pub wavefront_size: u32,
    pub hiprtc_version: (i32, i32),
    pub driver_version: i32,
    pub runtime_version: i32,
    pub is_simulated: bool,
    pub abi_layout_version: u32,
}

impl RocmKernelCacheKeyInput<'_> {
    /// Computes the canonical `TVQ1:` domain-tagged SHA-256 cache key digest.
    #[must_use]
    pub fn compute_digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        enc.write_str(self.program_name);
        enc.write_str(self.source);
        enc.write_str(self.arch_tag);
        enc.write_u64(self.extra_flags.len() as u64);
        for &flag in self.extra_flags {
            enc.write_str(flag);
        }
        enc.write_u32(self.wavefront_size);
        enc.write_i64(i64::from(self.hiprtc_version.0));
        enc.write_i64(i64::from(self.hiprtc_version.1));
        enc.write_i64(i64::from(self.driver_version));
        enc.write_i64(i64::from(self.runtime_version));
        enc.write_bool(self.is_simulated);
        enc.write_u32(self.abi_layout_version);
        enc.finish_domain("tv.rocm.kernel_cache.v1")
    }
}

/// Verified compiled code object retrieved from or inserted into [`RocmAtomicKernelCache`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmCachedKernelArtifact {
    pub cache_key_sha256: String,
    pub code_sha256: String,
    pub code_bytes: Vec<u8>,
    pub cache_hit: bool,
    pub corrupted_entry_rebuilt: bool,
}

/// Audit record tracking a loaded HIP module and its per-kernel code SHA-256 digests
/// separately from model weight files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmLoadedKernelDigest {
    pub module_label: String,
    pub arch_tag: String,
    pub cache_key_sha256: String,
    pub code_sha256: String,
    pub kernel_names: Vec<String>,
    pub cache_hit: bool,
}

/// Resolves the default on-disk HIP kernel cache directory:
/// `TV_ROCM_CACHE_DIR` -> `$HOME/.cache/tensvode/rocm_kernels` -> `<temp_dir>/tensvode_rocm_kernels`.
#[must_use]
pub fn default_rocm_kernel_cache_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("TV_ROCM_CACHE_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join(".cache")
                .join("tensvode")
                .join("rocm_kernels");
        }
    }
    std::env::temp_dir().join("tensvode_rocm_kernels")
}

/// Content-addressed atomic file cache for compiled HIPRTC code objects.
#[derive(Clone, Debug)]
pub struct RocmAtomicKernelCache {
    root_dir: PathBuf,
}

impl Default for RocmAtomicKernelCache {
    fn default() -> Self {
        Self::new_default_dir()
    }
}

impl RocmAtomicKernelCache {
    #[must_use]
    pub fn new_default_dir() -> Self {
        Self {
            root_dir: default_rocm_kernel_cache_dir(),
        }
    }

    #[must_use]
    pub fn with_dir(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
        }
    }

    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    #[must_use]
    pub fn entry_path(&self, cache_key_hex: &str) -> PathBuf {
        self.root_dir.join(format!("{cache_key_hex}.tvrk"))
    }

    fn try_read_verified(&self, path: &Path) -> Result<Option<(Vec<u8>, String)>, ()> {
        let raw = match fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err(()),
        };
        if raw.len() <= CACHE_ENVELOPE_HEADER_BYTES || &raw[..8] != CACHE_ENVELOPE_MAGIC {
            return Err(());
        }
        let code_bytes = raw[CACHE_ENVELOPE_HEADER_BYTES..].to_vec();
        let actual_digest = Digest::hash_raw(&code_bytes);
        if actual_digest.as_bytes().as_slice() != &raw[8..40] {
            return Err(());
        }
        Ok(Some((code_bytes, actual_digest.to_hex())))
    }

    fn write_atomic(
        &self,
        final_path: &Path,
        code_digest: &Digest,
        code_bytes: &[u8],
    ) -> CoreResult<()> {
        fs::create_dir_all(&self.root_dir).map_err(|e| {
            CoreError::IoError(format!(
                "failed to create ROCm kernel cache directory `{}`: {e}",
                self.root_dir.display()
            ))
        })?;
        let seq = TEMP_FILE_NONCE.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let file_stem = final_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("kernel");
        let tmp_path = self
            .root_dir
            .join(format!(".tmp_{file_stem}_{pid}_{seq}.tvrk"));

        let write_res = (|| -> CoreResult<()> {
            let mut f = File::create(&tmp_path).map_err(|e| {
                CoreError::IoError(format!(
                    "failed to create temporary ROCm kernel cache file `{}`: {e}",
                    tmp_path.display()
                ))
            })?;
            f.write_all(CACHE_ENVELOPE_MAGIC)
                .and_then(|()| f.write_all(code_digest.as_bytes()))
                .and_then(|()| f.write_all(code_bytes))
                .and_then(|()| f.sync_all())
                .map_err(|e| {
                    CoreError::IoError(format!(
                        "failed writing ROCm kernel cache envelope `{}`: {e}",
                        tmp_path.display()
                    ))
                })?;
            drop(f);
            fs::rename(&tmp_path, final_path).map_err(|e| {
                CoreError::IoError(format!(
                    "atomic rename failed for ROCm kernel cache `{}` -> `{}`: {e}",
                    tmp_path.display(),
                    final_path.display()
                ))
            })?;
            Ok(())
        })();

        if write_res.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        write_res
    }

    /// Looks up a verified compiled code object by content digest or compiles via `hiprtc` and
    /// atomically persists the resulting binary envelope.
    #[cfg(unix)]
    pub fn get_or_compile(
        &self,
        hiprtc: &DynamicHipRtc,
        input: &RocmKernelCacheKeyInput<'_>,
    ) -> CoreResult<RocmCachedKernelArtifact> {
        let key_digest = input.compute_digest();
        let key_hex = key_digest.to_hex();
        let final_path = self.entry_path(&key_hex);

        let mut corrupted_entry_rebuilt = false;
        match self.try_read_verified(&final_path) {
            Ok(Some((code_bytes, code_sha256))) => {
                return Ok(RocmCachedKernelArtifact {
                    cache_key_sha256: key_hex,
                    code_sha256,
                    code_bytes,
                    cache_hit: true,
                    corrupted_entry_rebuilt: false,
                });
            }
            Ok(None) => {}
            Err(()) => {
                let _ = fs::remove_file(&final_path);
                corrupted_entry_rebuilt = true;
            }
        }

        let compiled = hiprtc.compile_hip_source(
            input.source,
            input.program_name,
            input.arch_tag,
            input.extra_flags,
        )?;
        let code_digest = Digest::hash_raw(&compiled.code_bytes);
        self.write_atomic(&final_path, &code_digest, &compiled.code_bytes)?;

        Ok(RocmCachedKernelArtifact {
            cache_key_sha256: key_hex,
            code_sha256: code_digest.to_hex(),
            code_bytes: compiled.code_bytes,
            cache_hit: false,
            corrupted_entry_rebuilt,
        })
    }
}

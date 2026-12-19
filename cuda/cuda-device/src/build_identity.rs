//! CUDA build, module, weight-scale, and atomic cache generation identity (`U15`, `artifact-id.json`).
//!
//! Guarantees that changing target arch (including downgrade), compiler flags, toolchain,
//! or weight scale digest NEVER collides in the PTX/module cache, and concurrent writers install
//! atomically via unique per-process/per-call temp files with corruption detection on reload.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_error::{CoreError, CoreResult};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Complete CUDA compilation & runtime module cache identity (`U15`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaBuildCacheIdentity {
    pub requested_arch: String,
    pub actual_compiled_arch: String,
    pub arch_downgraded: bool,
    pub toolchain_id: String,
    pub compiler_flags: Vec<String>,
    pub source_digest: String,
    pub module_ptx_digest: String,
    pub weight_digest: String,
    pub scale_digest: String,
}

fn fnv1a_hex_256(parts: &[&str]) -> String {
    // 4 independent 64-bit FNV-1a lanes with distinct domain offsets -> 256-bit deterministic hex key
    // without adding any external crate dependency to `cuda-device`.
    let seeds: [u64; 4] = [
        0xcbf2_9ce4_8422_2325,
        0x8422_2325_cbf2_9ce4,
        0x9e37_79b9_7f4a_7c15,
        0xbf58_476d_1ce4_e5b9,
    ];
    let mut out = String::with_capacity(64);
    for (lane, &seed) in seeds.iter().enumerate() {
        let mut h = seed ^ ((lane as u64).wrapping_mul(0x1000_0000_01b3));
        for &p in parts {
            for &b in p.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h ^= 0xff;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        out.push_str(&format!("{h:016x}"));
    }
    out
}

/// Computes a deterministic 256-bit hex digest over raw bytes for PTX/module verification (`U15`).
#[must_use]
pub fn digest_bytes_hex(bytes: &[u8]) -> String {
    let hex_len = format!("{}", bytes.len());
    let seeds: [u64; 4] = [
        0xcbf2_9ce4_8422_2325,
        0x517c_c1b7_2722_0a95,
        0x9e37_79b9_7f4a_7c15,
        0xd6e8_feb8_6659_fd93,
    ];
    let mut out = String::with_capacity(64);
    for (lane, &seed) in seeds.iter().enumerate() {
        let mut h = seed ^ (bytes.len() as u64).wrapping_add(lane as u64 * 31);
        for (i, &b) in bytes.iter().enumerate() {
            h ^= u64::from(b).wrapping_add((i as u64).rotate_left((lane * 7) as u32));
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for &b in hex_len.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        out.push_str(&format!("{h:016x}"));
    }
    out
}

impl CudaBuildCacheIdentity {
    /// Builds an identity record, automatically flagging `arch_downgraded` whenever
    /// `actual_compiled_arch != requested_arch`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        requested_arch: impl Into<String>,
        actual_compiled_arch: impl Into<String>,
        toolchain_id: impl Into<String>,
        compiler_flags: Vec<String>,
        source_digest: impl Into<String>,
        module_ptx_digest: impl Into<String>,
        weight_digest: impl Into<String>,
        scale_digest: impl Into<String>,
    ) -> Self {
        let req = requested_arch.into();
        let act = actual_compiled_arch.into();
        let arch_downgraded = req != act;
        Self {
            requested_arch: req,
            actual_compiled_arch: act,
            arch_downgraded,
            toolchain_id: toolchain_id.into(),
            compiler_flags,
            source_digest: source_digest.into(),
            module_ptx_digest: module_ptx_digest.into(),
            weight_digest: weight_digest.into(),
            scale_digest: scale_digest.into(),
        }
    }

    /// Computes a collision-resistant cache key incorporating arch, downgrade flag, toolchain,
    /// compiler flags, source, PTX module, weight digest, and weight scale digest (`U15`).
    #[must_use]
    pub fn cache_key(&self) -> String {
        let flags_joined = self.compiler_flags.join(" ");
        let downgraded = if self.arch_downgraded { "1" } else { "0" };
        fnv1a_hex_256(&[
            &self.requested_arch,
            &self.actual_compiled_arch,
            downgraded,
            &self.toolchain_id,
            &flags_joined,
            &self.source_digest,
            &self.module_ptx_digest,
            &self.weight_digest,
            &self.scale_digest,
        ])
    }
}

/// Atomically installs a compiled artifact into `cache_dir/<key>.ptx` using a unique
/// per-PID/per-sequence temporary file + rename, alongside `<key>.digest` for corruption checks.
pub fn atomic_install_cached_module(
    cache_dir: &Path,
    cache_key: &str,
    ptx_bytes: &[u8],
) -> CoreResult<PathBuf> {
    if cache_key.trim().is_empty() || ptx_bytes.is_empty() {
        return Err(CoreError::Config(
            "cache_key and ptx_bytes must be non-empty",
        ));
    }
    fs::create_dir_all(cache_dir).map_err(|e| {
        CoreError::IoError(format!("create cache dir {}: {e}", cache_dir.display()))
    })?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_path = cache_dir.join(format!("{cache_key}.{pid}.{seq}.ptx.tmp"));
    let final_path = cache_dir.join(format!("{cache_key}.ptx"));
    let dig_tmp = cache_dir.join(format!("{cache_key}.{pid}.{seq}.digest.tmp"));
    let dig_final = cache_dir.join(format!("{cache_key}.digest"));

    let digest = digest_bytes_hex(ptx_bytes);
    fs::write(&tmp_path, ptx_bytes)
        .map_err(|e| CoreError::IoError(format!("write temp cache {}: {e}", tmp_path.display())))?;
    fs::write(&dig_tmp, digest.as_bytes()).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        CoreError::IoError(format!("write temp digest {}: {e}", dig_tmp.display()))
    })?;
    fs::rename(&tmp_path, &final_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        let _ = fs::remove_file(&dig_tmp);
        CoreError::IoError(format!("atomic rename {}: {e}", final_path.display()))
    })?;
    fs::rename(&dig_tmp, &dig_final).map_err(|e| {
        let _ = fs::remove_file(&dig_tmp);
        CoreError::IoError(format!("atomic rename {}: {e}", dig_final.display()))
    })?;
    Ok(final_path)
}

/// Loads a cached PTX module and verifies its stored digest, failing closed on corruption (`U15`).
pub fn load_verified_cached_module(cache_dir: &Path, cache_key: &str) -> CoreResult<Vec<u8>> {
    let ptx_path = cache_dir.join(format!("{cache_key}.ptx"));
    let dig_path = cache_dir.join(format!("{cache_key}.digest"));
    let bytes = fs::read(&ptx_path)
        .map_err(|e| CoreError::IoError(format!("read cached ptx {}: {e}", ptx_path.display())))?;
    let expected = fs::read_to_string(&dig_path).map_err(|_| {
        CoreError::ArtifactCorrupted("missing digest sidecar for cached CUDA module")
    })?;
    let actual = digest_bytes_hex(&bytes);
    if actual != expected.trim() {
        return Err(CoreError::ArtifactCorrupted(
            "cached CUDA PTX module corrupted (digest mismatch)",
        ));
    }
    Ok(bytes)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn u15_detects_scale_flag_downgrade_corruption_and_concurrent_atomic_writes() {
        let base = CudaBuildCacheIdentity::new(
            "compute_100",
            "compute_100",
            "nvrtc-12.8",
            vec!["--use_fast_math".into()],
            "src_aaa",
            "ptx_bbb",
            "w_ccc",
            "scale_v1",
        );
        assert!(!base.arch_downgraded);

        // 1. Same weights, different scale digest -> MUST produce distinct key!
        let diff_scale = CudaBuildCacheIdentity::new(
            "compute_100",
            "compute_100",
            "nvrtc-12.8",
            vec!["--use_fast_math".into()],
            "src_aaa",
            "ptx_bbb",
            "w_ccc",
            "scale_v2",
        );
        assert_ne!(base.cache_key(), diff_scale.cache_key());

        // 2. Changed compiler flags -> distinct key!
        let diff_flags = CudaBuildCacheIdentity::new(
            "compute_100",
            "compute_100",
            "nvrtc-12.8",
            vec!["--fmad=false".into()],
            "src_aaa",
            "ptx_bbb",
            "w_ccc",
            "scale_v1",
        );
        assert_ne!(base.cache_key(), diff_flags.cache_key());

        // 3. Architecture downgrade (compute_100 -> compute_90) explicitly flagged & distinct key!
        let downgraded = CudaBuildCacheIdentity::new(
            "compute_100",
            "compute_90",
            "nvrtc-12.8",
            vec!["--use_fast_math".into()],
            "src_aaa",
            "ptx_bbb",
            "w_ccc",
            "scale_v1",
        );
        assert!(downgraded.arch_downgraded);
        assert_ne!(base.cache_key(), downgraded.cache_key());

        // 4. Concurrent atomic writes to the same key succeed without corruption.
        let dir = std::env::temp_dir().join(format!("tv_u15_cache_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let key = base.cache_key();
        let payload = b".version 8.5\n.target sm_90\n\0".to_vec();
        std::thread::scope(|s| {
            for _ in 0..4 {
                let d = dir.clone();
                let k = key.clone();
                let p = payload.clone();
                s.spawn(move || {
                    atomic_install_cached_module(&d, &k, &p).unwrap();
                });
            }
        });
        assert_eq!(load_verified_cached_module(&dir, &key).unwrap(), payload);

        // 5. Corrupt 1 byte -> fail-closed ArtifactCorrupted.
        let ptx_path = dir.join(format!("{key}.ptx"));
        let mut corrupted = payload;
        corrupted[0] ^= 0x55;
        fs::write(&ptx_path, &corrupted).unwrap();
        assert!(matches!(
            load_verified_cached_module(&dir, &key).unwrap_err(),
            CoreError::ArtifactCorrupted(_)
        ));
        let _ = fs::remove_dir_all(&dir);
    }
}

//! `tensvode-loader-mmap` — Exclusive mapping owner:
//! 1. External filesystem paths ALWAYS read into private managed memory within budget & verify SHA-256
//!    (hardlinks sharing kernel inode via `link(2)` are never trusted as immutable proof).
//! 2. Zero-copy read-only `memmap2::Mmap` is enabled ONLY on OS-sealed immutable objects (Linux `memfd`)
//!    after verifying `F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL` on the SAME FD,
//!    followed by recomputing SHA-256 over the `memmap2::Mmap` bytes!

#![allow(unsafe_code)]

use std::fs::File;
use std::io::Read;
use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_manifest::sha2::sha256;

/// Immutable verified artifact bytes backed either by private managed heap or a verified sealed `memmap2::Mmap`.
#[derive(Debug)]
pub enum VerifiedArtifactBacking {
    ManagedPrivate(Vec<u8>),
    #[cfg(target_os = "linux")]
    SealedReadOnlyMmap(SealedMmapRegion),
}

impl VerifiedArtifactBacking {
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::ManagedPrivate(v) => v.as_slice(),
            #[cfg(target_os = "linux")]
            Self::SealedReadOnlyMmap(region) => region.as_bytes(),
        }
    }

    #[must_use]
    pub const fn is_zero_copy_mmap(&self) -> bool {
        match self {
            Self::ManagedPrivate(_) => false,
            #[cfg(target_os = "linux")]
            Self::SealedReadOnlyMmap(_) => true,
        }
    }
}

/// Reads an external file path into private managed memory up to `expected_len` and checks `expected_sha256`.
pub fn load_external_path_managed(
    path: &Path,
    expected_len: usize,
    expected_sha256: &[u8; 32],
) -> CoreResult<VerifiedArtifactBacking> {
    let mut file = File::open(path).map_err(|e| CoreError::IoError(e.to_string()))?;
    let mut buf = vec![0_u8; expected_len];
    file.read_exact(&mut buf)
        .map_err(|_| CoreError::ArtifactCorrupted("short read or truncated artifact shard"))?;

    let mut probe = [0_u8; 1];
    let extra = file
        .read(&mut probe)
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    if extra != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "artifact shard longer than manifest budget",
        ));
    }

    let actual_digest = sha256(&buf);
    if &actual_digest != expected_sha256 {
        return Err(CoreError::ArtifactVerify(
            "managed artifact SHA-256 mismatch",
        ));
    }
    Ok(VerifiedArtifactBacking::ManagedPrivate(buf))
}

#[cfg(target_os = "linux")]
mod linux_sealed {
    use super::*;
    use memmap2::{Mmap, MmapOptions};
    use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};

    const F_ADD_SEALS: i32 = 1033;
    const F_GET_SEALS: i32 = 1034;
    pub const F_SEAL_SEAL: i32 = 0x0001;
    pub const F_SEAL_SHRINK: i32 = 0x0002;
    pub const F_SEAL_GROW: i32 = 0x0004;
    pub const F_SEAL_WRITE: i32 = 0x0008;
    pub const REQUIRED_SEALS: i32 = F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
    const MFD_ALLOW_SEALING: u32 = 0x0002;

    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        fn memfd_create(name: *const i8, flags: u32) -> i32;
        fn write(fd: i32, buf: *const core::ffi::c_void, count: usize) -> isize;
    }

    #[derive(Debug)]
    pub struct SealedMmapRegion {
        _file: File,
        mmap: Option<Mmap>,
    }

    impl SealedMmapRegion {
        #[must_use]
        pub fn as_bytes(&self) -> &[u8] {
            match &self.mmap {
                Some(m) => m.as_ref(),
                None => &[],
            }
        }
    }

    /// Helper creating and sealing an immutable `memfd` for verified zero-copy loading or testing.
    pub fn create_sealed_memfd(payload: &[u8], seals_to_apply: i32) -> CoreResult<OwnedFd> {
        let name = b"tv_immutable\0";
        // SAFETY: `name` is a NUL-terminated static byte array; `MFD_ALLOW_SEALING` is valid.
        let raw_fd = unsafe { memfd_create(name.as_ptr().cast(), MFD_ALLOW_SEALING) };
        if raw_fd < 0 {
            return Err(CoreError::IoError("memfd_create failed".to_string()));
        }
        // SAFETY: `raw_fd` is a freshly created valid file descriptor owned exclusively here.
        let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let mut written = 0_usize;
        while written < payload.len() {
            // SAFETY: `payload[written..]` is a valid slice and `owned` is an open memfd.
            let n = unsafe {
                write(
                    owned.as_raw_fd(),
                    payload[written..].as_ptr().cast(),
                    payload.len() - written,
                )
            };
            if n <= 0 {
                return Err(CoreError::IoError("memfd write failed".to_string()));
            }
            written += n as usize;
        }
        // SAFETY: `F_ADD_SEALS` takes an `i32` seal bitmask argument on an open sealable memfd.
        let rc = unsafe { fcntl(owned.as_raw_fd(), F_ADD_SEALS, seals_to_apply) };
        if rc < 0 {
            return Err(CoreError::ArtifactVerify("fcntl F_ADD_SEALS failed"));
        }
        Ok(owned)
    }

    /// Enforces the strict immutable mapping sequence on `fd`:
    /// Step 1: Query `F_GET_SEALS` on the SAME `fd` and require `WRITE | GROW | SHRINK | SEAL`.
    /// Step 2: Establish read-only `memmap2::Mmap` of exact `expected_len`.
    /// Step 3: Recompute SHA-256 over `memmap2::Mmap` bytes AFTER seal check and match `expected_sha256`.
    pub fn map_verified_sealed_fd(
        fd: OwnedFd,
        expected_len: usize,
        expected_sha256: &[u8; 32],
    ) -> CoreResult<VerifiedArtifactBacking> {
        let raw: RawFd = fd.as_raw_fd();
        let _borrowed: BorrowedFd<'_> = fd.as_fd();
        // Step 1: Verify all 4 mandatory seals on this exact FD
        // SAFETY: `F_GET_SEALS` takes no varargs and queries kernel seal mask on valid `raw`.
        let seals = unsafe { fcntl(raw, F_GET_SEALS) };
        if seals < 0 || (seals & REQUIRED_SEALS) != REQUIRED_SEALS {
            return Err(CoreError::ArtifactVerify(
                "zero-copy rejected: FD lacks full F_SEAL_WRITE|GROW|SHRINK|SEAL seal set",
            ));
        }

        let file = File::from(fd);
        let meta = file
            .metadata()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        if meta.len() != (expected_len as u64) {
            return Err(CoreError::ArtifactCorrupted(
                "sealed FD byte length differs from manifest",
            ));
        }

        if expected_len == 0 {
            let empty_digest = sha256(&[]);
            if &empty_digest != expected_sha256 {
                return Err(CoreError::ArtifactVerify(
                    "empty sealed FD SHA-256 mismatch",
                ));
            }
            return Ok(VerifiedArtifactBacking::SealedReadOnlyMmap(
                SealedMmapRegion {
                    _file: file,
                    mmap: None,
                },
            ));
        }

        // Step 2: Establish read-only `memmap2::Mmap`
        // SAFETY: `file` is verified kernel-sealed with `F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL`,
        // guaranteeing no process can ever mutate or truncate the underlying pages (`memmap2::MmapOptions` safety contract).
        let mmap = unsafe {
            MmapOptions::new()
                .len(expected_len)
                .map(&file)
                .map_err(|e| CoreError::IoError(format!("memmap2 sealed map failed: {e}")))?
        };
        let region = SealedMmapRegion {
            _file: file,
            mmap: Some(mmap),
        };

        // Step 3: Recompute SHA-256 AFTER seal verification over mapped view (defeating pre-seal hash TOCTOU!)
        let actual_digest = sha256(region.as_bytes());
        if &actual_digest != expected_sha256 {
            return Err(CoreError::ArtifactVerify(
                "post-seal mapped SHA-256 verification failed",
            ));
        }
        Ok(VerifiedArtifactBacking::SealedReadOnlyMmap(region))
    }
}

#[cfg(target_os = "linux")]
pub use linux_sealed::{
    F_SEAL_GROW, F_SEAL_SEAL, F_SEAL_SHRINK, F_SEAL_WRITE, REQUIRED_SEALS, SealedMmapRegion,
    create_sealed_memfd, map_verified_sealed_fd,
};

#[cfg(all(test, target_os = "linux"))]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn memfd_requires_all_four_seals_and_post_seal_sha256_defeats_preseal_tamper() {
        let honest = b"tensvode-immutable-weights-v1";
        let honest_sha = sha256(honest);

        let partial_fd = create_sealed_memfd(honest, F_SEAL_GROW | F_SEAL_SHRINK).unwrap();
        assert!(map_verified_sealed_fd(partial_fd, honest.len(), &honest_sha).is_err());

        let tampered_fd =
            create_sealed_memfd(b"tensvode-TAMPERED!-weights-v1", REQUIRED_SEALS).unwrap();
        assert!(map_verified_sealed_fd(tampered_fd, honest.len(), &honest_sha).is_err());

        let valid_fd = create_sealed_memfd(honest, REQUIRED_SEALS).unwrap();
        let mapped = map_verified_sealed_fd(valid_fd, honest.len(), &honest_sha).unwrap();
        assert!(mapped.is_zero_copy_mmap());
        assert_eq!(mapped.as_bytes(), honest);
    }
}

//! Contiguous 4 KiB NVMe slab file I/O, parallel ChaCha20-Poly1305 AEAD block codec,
//! fast 4-lane integrity checksum, master-key management, and zero-dependency JSON manifest
//! codec for `Qwen4SsdKvBridge`.

use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, compiler_fence};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, TokenId};
use tensvode_kv_core::CacheIsolationKey;
use tensvode_kv_persist::chacha20poly1305::{aead_open, aead_seal};
use tensvode_loader_manifest::sha2::{hkdf_sha256_32, sha256};

pub(super) const AEAD_BLOCK_SIZE: usize = 64 * 1024;
pub(super) const AEAD_TAG_LEN: usize = 16;
const ENC_BLOCK_STRIDE: usize = AEAD_BLOCK_SIZE + AEAD_TAG_LEN;
const MAX_AEAD_THREADS: usize = 8;

pub(super) const MANIFEST_VERSION: u32 = 2;

pub(super) static FALLBACK_ENTROPY_CTR: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SnapshotManifestEntry {
    pub(super) domain_raw: u64,
    pub(super) model_fp_sha256: [u8; 32],
    pub(super) branch_commitment: [u8; 32],
    pub(super) start_page: u64,
    pub(super) num_pages: u64,
    pub(super) byte_len: u64,
    pub(super) encrypted: bool,
    pub(super) salt: [u8; 16],
    pub(super) base_nonce: [u8; 12],
    pub(super) checksum_u64: u64,
    pub(super) write_seq: u64,
    pub(super) prefix_tokens: Vec<TokenId>,
}

pub(super) fn io_err(e: impl std::fmt::Display) -> CoreError {
    CoreError::IoError(e.to_string())
}

/// Portable positioned file I/O wrapper (ZERO `mmap`, 100% safe Rust).
pub(super) struct SlabFile {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: std::sync::Mutex<File>,
}

impl SlabFile {
    pub(super) fn open_rw(path: &Path) -> CoreResult<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(io_err)?;
        #[cfg(unix)]
        {
            Ok(Self { file })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {
                file: std::sync::Mutex::new(file),
            })
        }
    }

    pub(super) fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> CoreResult<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(buf, offset).map_err(io_err)
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut g = self.file.lock().map_err(|_| io_err("slab lock poisoned"))?;
            g.seek(SeekFrom::Start(offset)).map_err(io_err)?;
            g.read_exact(buf).map_err(io_err)
        }
    }

    pub(super) fn write_all_at(&self, buf: &[u8], offset: u64) -> CoreResult<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.write_all_at(buf, offset).map_err(io_err)
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom};
            let mut g = self.file.lock().map_err(|_| io_err("slab lock poisoned"))?;
            g.seek(SeekFrom::Start(offset)).map_err(io_err)?;
            g.write_all(buf).map_err(io_err)
        }
    }

    pub(super) fn sync_all(&self) -> CoreResult<()> {
        #[cfg(unix)]
        {
            self.file.sync_all().map_err(io_err)
        }
        #[cfg(not(unix))]
        {
            self.file
                .lock()
                .map_err(|_| io_err("slab lock poisoned"))?
                .sync_all()
                .map_err(io_err)
        }
    }

    pub(super) fn len(&self) -> CoreResult<u64> {
        #[cfg(unix)]
        {
            self.file.metadata().map(|m| m.len()).map_err(io_err)
        }
        #[cfg(not(unix))]
        {
            self.file
                .lock()
                .map_err(|_| io_err("slab lock poisoned"))?
                .metadata()
                .map(|m| m.len())
                .map_err(io_err)
        }
    }

    pub(super) fn set_len(&self, new_len: u64) -> CoreResult<()> {
        #[cfg(unix)]
        {
            self.file.set_len(new_len).map_err(io_err)
        }
        #[cfg(not(unix))]
        {
            self.file
                .lock()
                .map_err(|_| io_err("slab lock poisoned"))?
                .set_len(new_len)
                .map_err(io_err)
        }
    }
}

pub(super) fn compute_mb_s(bytes: usize, elapsed_secs: f64) -> f64 {
    let secs = elapsed_secs.max(1e-9);
    if !secs.is_finite() {
        return 0.0;
    }
    (bytes as f64 / (1024.0 * 1024.0)) / secs
}

pub(super) fn encrypted_payload_len(byte_len: usize, num_blocks: usize) -> CoreResult<usize> {
    let tags_bytes = num_blocks
        .checked_mul(AEAD_TAG_LEN)
        .ok_or(CoreError::ResourceExhausted(
            "encrypted payload size overflow",
        ))?;
    byte_len
        .checked_add(tags_bytes)
        .ok_or(CoreError::ResourceExhausted(
            "encrypted payload size overflow",
        ))
}

fn worker_thread_count(num_blocks: usize) -> usize {
    if num_blocks <= 1 {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(MAX_AEAD_THREADS)
        .min(num_blocks)
}

fn block_nonce(base_nonce: &[u8; 12], block_idx: u64) -> [u8; 12] {
    let mut nonce = *base_nonce;
    let base_ctr = u64::from_le_bytes([
        base_nonce[4],
        base_nonce[5],
        base_nonce[6],
        base_nonce[7],
        base_nonce[8],
        base_nonce[9],
        base_nonce[10],
        base_nonce[11],
    ]);
    nonce[4..12].copy_from_slice(&base_ctr.wrapping_add(block_idx).to_le_bytes());
    nonce
}

#[allow(clippy::too_many_arguments)]
pub(super) fn seal_blocks_parallel(
    subkey: &[u8; 32],
    base_nonce: &[u8; 12],
    domain_id: IsolationDomainId,
    model_fp: &[u8; 32],
    branch_commitment: &[u8; 32],
    start_page: u64,
    total_blocks_u32: u32,
    byte_len_u64: u64,
    plaintext: &[u8],
    enc_out: &mut [u8],
) -> bool {
    let num_blocks = plaintext.len().div_ceil(AEAD_BLOCK_SIZE);
    let num_threads = worker_thread_count(num_blocks);
    let blocks_per_thread = num_blocks.div_ceil(num_threads);
    let pt_chunk_bytes = blocks_per_thread * AEAD_BLOCK_SIZE;
    let enc_chunk_bytes = blocks_per_thread * ENC_BLOCK_STRIDE;

    let ok = AtomicBool::new(true);
    let seal_chunk = |first_block: usize, pt_sub: &[u8], enc_sub: &mut [u8]| {
        for (local_i, (pt_block, enc_block)) in pt_sub
            .chunks(AEAD_BLOCK_SIZE)
            .zip(enc_sub.chunks_mut(ENC_BLOCK_STRIDE))
            .enumerate()
        {
            let block_idx = first_block + local_i;
            let nonce = block_nonce(base_nonce, block_idx as u64);
            let aad = build_block_aad(
                domain_id,
                model_fp,
                branch_commitment,
                start_page,
                block_idx as u32,
                total_blocks_u32,
                byte_len_u64,
            );
            let (ct, tag) = aead_seal(subkey, &nonce, &aad, pt_block);
            if ct.len() != pt_block.len() || enc_block.len() != pt_block.len() + AEAD_TAG_LEN {
                ok.store(false, Ordering::Relaxed);
                return;
            }
            enc_block[..ct.len()].copy_from_slice(&ct);
            enc_block[ct.len()..].copy_from_slice(&tag);
        }
    };

    if num_threads <= 1 {
        seal_chunk(0, plaintext, enc_out);
    } else {
        std::thread::scope(|scope| {
            for (t_idx, (pt_sub, enc_sub)) in plaintext
                .chunks(pt_chunk_bytes)
                .zip(enc_out.chunks_mut(enc_chunk_bytes))
                .enumerate()
            {
                let first_block = t_idx * blocks_per_thread;
                let ok_ref = &ok;
                scope.spawn(move || {
                    for (local_i, (pt_block, enc_block)) in pt_sub
                        .chunks(AEAD_BLOCK_SIZE)
                        .zip(enc_sub.chunks_mut(ENC_BLOCK_STRIDE))
                        .enumerate()
                    {
                        if !ok_ref.load(Ordering::Relaxed) {
                            return;
                        }
                        let block_idx = first_block + local_i;
                        let nonce = block_nonce(base_nonce, block_idx as u64);
                        let aad = build_block_aad(
                            domain_id,
                            model_fp,
                            branch_commitment,
                            start_page,
                            block_idx as u32,
                            total_blocks_u32,
                            byte_len_u64,
                        );
                        let (ct, tag) = aead_seal(subkey, &nonce, &aad, pt_block);
                        if ct.len() != pt_block.len()
                            || enc_block.len() != pt_block.len() + AEAD_TAG_LEN
                        {
                            ok_ref.store(false, Ordering::Relaxed);
                            return;
                        }
                        enc_block[..ct.len()].copy_from_slice(&ct);
                        enc_block[ct.len()..].copy_from_slice(&tag);
                    }
                });
            }
        });
    }
    ok.load(Ordering::Relaxed)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn open_blocks_parallel(
    subkey: &[u8; 32],
    base_nonce: &[u8; 12],
    domain_id: IsolationDomainId,
    model_fp: &[u8; 32],
    branch_commitment: &[u8; 32],
    start_page: u64,
    total_blocks_u32: u32,
    byte_len_u64: u64,
    enc_in: &[u8],
    pt_out: &mut [u8],
) -> bool {
    let num_blocks = pt_out.len().div_ceil(AEAD_BLOCK_SIZE);
    let num_threads = worker_thread_count(num_blocks);
    let blocks_per_thread = num_blocks.div_ceil(num_threads);
    let pt_chunk_bytes = blocks_per_thread * AEAD_BLOCK_SIZE;
    let enc_chunk_bytes = blocks_per_thread * ENC_BLOCK_STRIDE;

    let auth_ok = AtomicBool::new(true);
    let open_chunk = |first_block: usize, enc_sub: &[u8], pt_sub: &mut [u8]| {
        for (local_i, (enc_block, pt_block)) in enc_sub
            .chunks(ENC_BLOCK_STRIDE)
            .zip(pt_sub.chunks_mut(AEAD_BLOCK_SIZE))
            .enumerate()
        {
            if !auth_ok.load(Ordering::Relaxed) {
                return;
            }
            if enc_block.len() != pt_block.len() + AEAD_TAG_LEN {
                auth_ok.store(false, Ordering::Relaxed);
                return;
            }
            let (ct, tag_slice) = enc_block.split_at(pt_block.len());
            let mut tag = [0_u8; AEAD_TAG_LEN];
            tag.copy_from_slice(tag_slice);
            let block_idx = first_block + local_i;
            let nonce = block_nonce(base_nonce, block_idx as u64);
            let aad = build_block_aad(
                domain_id,
                model_fp,
                branch_commitment,
                start_page,
                block_idx as u32,
                total_blocks_u32,
                byte_len_u64,
            );
            let Some(mut opened) = aead_open(subkey, &nonce, &aad, ct, &tag) else {
                auth_ok.store(false, Ordering::Relaxed);
                return;
            };
            if opened.len() != pt_block.len() {
                zeroize_bytes(&mut opened);
                auth_ok.store(false, Ordering::Relaxed);
                return;
            }
            pt_block.copy_from_slice(&opened);
            zeroize_bytes(&mut opened);
        }
    };

    if num_threads <= 1 {
        open_chunk(0, enc_in, pt_out);
    } else {
        std::thread::scope(|scope| {
            for (t_idx, (enc_sub, pt_sub)) in enc_in
                .chunks(enc_chunk_bytes)
                .zip(pt_out.chunks_mut(pt_chunk_bytes))
                .enumerate()
            {
                let first_block = t_idx * blocks_per_thread;
                let ok_ref = &auth_ok;
                scope.spawn(move || {
                    for (local_i, (enc_block, pt_block)) in enc_sub
                        .chunks(ENC_BLOCK_STRIDE)
                        .zip(pt_sub.chunks_mut(AEAD_BLOCK_SIZE))
                        .enumerate()
                    {
                        if !ok_ref.load(Ordering::Relaxed) {
                            return;
                        }
                        if enc_block.len() != pt_block.len() + AEAD_TAG_LEN {
                            ok_ref.store(false, Ordering::Relaxed);
                            return;
                        }
                        let (ct, tag_slice) = enc_block.split_at(pt_block.len());
                        let mut tag = [0_u8; AEAD_TAG_LEN];
                        tag.copy_from_slice(tag_slice);
                        let block_idx = first_block + local_i;
                        let nonce = block_nonce(base_nonce, block_idx as u64);
                        let aad = build_block_aad(
                            domain_id,
                            model_fp,
                            branch_commitment,
                            start_page,
                            block_idx as u32,
                            total_blocks_u32,
                            byte_len_u64,
                        );
                        let Some(mut opened) = aead_open(subkey, &nonce, &aad, ct, &tag) else {
                            ok_ref.store(false, Ordering::Relaxed);
                            return;
                        };
                        if opened.len() != pt_block.len() {
                            zeroize_bytes(&mut opened);
                            ok_ref.store(false, Ordering::Relaxed);
                            return;
                        }
                        pt_block.copy_from_slice(&opened);
                        zeroize_bytes(&mut opened);
                    }
                });
            }
        });
    }
    auth_ok.load(Ordering::Relaxed)
}

/// Fast 4-lane 64-bit word-parallel integrity checksum (~30-50 GB/s on Apple Silicon).
pub(super) fn fast_checksum_u64(data: &[u8]) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;

    let mut acc1 = P1.wrapping_add(P2);
    let mut acc2 = P2;
    let mut acc3 = 0_u64;
    let mut acc4 = 0_u64.wrapping_sub(P1);

    let mut chunks = data.chunks_exact(32);
    for chunk in &mut chunks {
        let w0 = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let w1 = u64::from_le_bytes([
            chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
        ]);
        let w2 = u64::from_le_bytes([
            chunk[16], chunk[17], chunk[18], chunk[19], chunk[20], chunk[21], chunk[22], chunk[23],
        ]);
        let w3 = u64::from_le_bytes([
            chunk[24], chunk[25], chunk[26], chunk[27], chunk[28], chunk[29], chunk[30], chunk[31],
        ]);
        acc1 = acc1
            .wrapping_add(w0.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1);
        acc2 = acc2
            .wrapping_add(w1.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1);
        acc3 = acc3
            .wrapping_add(w2.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1);
        acc4 = acc4
            .wrapping_add(w3.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1);
    }

    let mut h = acc1
        .rotate_left(1)
        .wrapping_add(acc2.rotate_left(7))
        .wrapping_add(acc3.rotate_left(12))
        .wrapping_add(acc4.rotate_left(18));
    h ^= data.len() as u64;

    let mut rem = chunks.remainder();
    while rem.len() >= 8 {
        let w = u64::from_le_bytes([
            rem[0], rem[1], rem[2], rem[3], rem[4], rem[5], rem[6], rem[7],
        ]);
        h ^= w.wrapping_mul(P2).rotate_left(31).wrapping_mul(P1);
        h = h.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        rem = &rem[8..];
    }
    for &b in rem {
        h ^= u64::from(b).wrapping_mul(P5);
        h = h.rotate_left(11).wrapping_mul(P1);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^= h >> 32;
    h
}

pub(super) fn first_16(src: &[u8; 32]) -> [u8; 16] {
    let mut out = [0_u8; 16];
    out.copy_from_slice(&src[..16]);
    out
}

pub(super) fn build_isolation_key(domain: IsolationDomainId, fp: &[u8; 32]) -> CacheIsolationKey {
    CacheIsolationKey {
        isolation_domain: domain,
        weights_digest_128: first_16(fp),
        kv_layout_fingerprint: u64::from_le_bytes(fp[16..24].try_into().unwrap_or([0; 8])),
        tokenizer_digest_64: u64::from_le_bytes(fp[24..32].try_into().unwrap_or([0; 8])),
        rope_config_digest_64: 0x5157_454E_3453_5344,
        adapter_stack_digest_128: [0_u8; 16],
    }
}

pub(super) fn derive_subkey(
    master: &[u8; 32],
    salt: &[u8; 16],
    domain: IsolationDomainId,
    fp: &[u8; 32],
) -> [u8; 32] {
    let mut info = Vec::with_capacity(58);
    info.extend_from_slice(b"tv-qwen4-ssd-kv-v2");
    info.extend_from_slice(&domain.raw().to_le_bytes());
    info.extend_from_slice(fp);
    hkdf_sha256_32(master, salt, &info)
}

fn build_block_aad(
    domain: IsolationDomainId,
    fp: &[u8; 32],
    branch: &[u8; 32],
    start_page: u64,
    block_index: u32,
    total_blocks: u32,
    byte_len: u64,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(116);
    aad.extend_from_slice(b"tv-qwen4-slab-aad-v2");
    aad.extend_from_slice(&domain.raw().to_le_bytes());
    aad.extend_from_slice(fp);
    aad.extend_from_slice(branch);
    aad.extend_from_slice(&start_page.to_le_bytes());
    aad.extend_from_slice(&block_index.to_le_bytes());
    aad.extend_from_slice(&total_blocks.to_le_bytes());
    aad.extend_from_slice(&byte_len.to_le_bytes());
    aad
}

pub(super) fn zeroize_bytes(buf: &mut [u8]) {
    buf.fill(0);
    compiler_fence(Ordering::SeqCst);
}

pub(super) fn fill_random_bytes(dest: &mut [u8]) -> CoreResult<()> {
    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = File::open("/dev/urandom") {
            if f.read_exact(dest).is_ok() {
                return Ok(());
            }
        }
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_nanos());
    let pid = std::process::id();
    let mut off = 0_usize;
    while off < dest.len() {
        let ctr = FALLBACK_ENTROPY_CTR.fetch_add(1, Ordering::Relaxed);
        let mut seed = Vec::with_capacity(28);
        seed.extend_from_slice(&now.to_le_bytes());
        seed.extend_from_slice(&pid.to_le_bytes());
        seed.extend_from_slice(&ctr.to_le_bytes());
        let block = sha256(&seed);
        let take = (dest.len() - off).min(block.len());
        dest[off..off + take].copy_from_slice(&block[..take]);
        off += take;
    }
    Ok(())
}

pub(super) fn load_or_create_master_key(key_path: &Path) -> CoreResult<[u8; 32]> {
    if key_path.is_file() {
        let mut raw = fs::read(key_path).map_err(io_err)?;
        if raw.len() != 32 {
            zeroize_bytes(&mut raw);
            return Err(CoreError::ArtifactCorrupted(
                "slab_key.bin must be 32 bytes",
            ));
        }
        let mut key = [0_u8; 32];
        key.copy_from_slice(&raw);
        zeroize_bytes(&mut raw);
        return Ok(key);
    }
    let mut key = [0_u8; 32];
    fill_random_bytes(&mut key)?;
    let tmp = key_path.with_extension("bin.tmp");
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)
            .map_err(io_err)?;
        f.write_all(&key).map_err(io_err)?;
        f.sync_all().map_err(io_err)?;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600)).map_err(io_err)?;
    }
    #[cfg(not(unix))]
    {
        let mut f = File::create(&tmp).map_err(io_err)?;
        f.write_all(&key).map_err(io_err)?;
        f.sync_all().map_err(io_err)?;
    }
    fs::rename(&tmp, key_path).map_err(io_err)?;
    sync_parent_dir(key_path)?;
    Ok(key)
}

pub(super) fn write_atomic(
    tmp_path: &Path,
    dst_path: &Path,
    data: &[u8],
    sync: bool,
) -> CoreResult<()> {
    {
        let mut f = File::create(tmp_path).map_err(io_err)?;
        f.write_all(data).map_err(io_err)?;
        if sync {
            f.sync_all().map_err(io_err)?;
        }
    }
    fs::rename(tmp_path, dst_path).map_err(io_err)?;
    if sync {
        sync_parent_dir(dst_path)?;
    }
    Ok(())
}

fn sync_parent_dir(path: &Path) -> CoreResult<()> {
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        let dir_path = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        File::open(dir_path)
            .and_then(|d| d.sync_all())
            .map_err(io_err)?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

// ============================================================================
// Compact Zero-Dependency JSON Manifest Serializer and Strict Parser
// ============================================================================

pub(super) struct ParsedManifest {
    pub(super) version: u32,
    pub(super) next_page_id: u64,
    pub(super) nonce_counter: u64,
    pub(super) write_seq: u64,
    pub(super) entries: Vec<SnapshotManifestEntry>,
}

pub(super) fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn decode_hex_array<const N: usize>(hex: &str) -> Option<[u8; N]> {
    let raw = hex.as_bytes();
    if raw.len() != N * 2 {
        return None;
    }
    let nib = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    };
    let mut out = [0_u8; N];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (nib(raw[i * 2])? << 4) | nib(raw[i * 2 + 1])?;
    }
    Some(out)
}

pub(super) fn serialize_manifest_json(
    next_page_id: u64,
    nonce_counter: u64,
    write_seq: u64,
    entries: &[SnapshotManifestEntry],
) -> String {
    let mut out = String::with_capacity(256 + entries.len() * 320);
    let _ = write!(
        out,
        "{{\"version\":{MANIFEST_VERSION},\"next_page_id\":{next_page_id},\"nonce_counter\":{nonce_counter},\"write_seq\":{write_seq},\"entries\":["
    );
    for (ei, e) in entries.iter().enumerate() {
        if ei > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"domain_raw\":{},\"model_fp_hex\":\"{}\",\"branch_hex\":\"{}\",\"start_page\":{},\"num_pages\":{},\"byte_len\":{},\"encrypted\":{},\"salt_hex\":\"{}\",\"base_nonce_hex\":\"{}\",\"checksum_u64\":{},\"write_seq\":{},\"tokens\":[",
            e.domain_raw,
            encode_hex(&e.model_fp_sha256),
            encode_hex(&e.branch_commitment),
            e.start_page,
            e.num_pages,
            e.byte_len,
            if e.encrypted { "true" } else { "false" },
            encode_hex(&e.salt),
            encode_hex(&e.base_nonce),
            e.checksum_u64,
            e.write_seq,
        );
        for (ti, tok) in e.prefix_tokens.iter().enumerate() {
            if ti > 0 {
                out.push(',');
            }
            let _ = write!(out, "{}", tok.0);
        }
        out.push_str("]}");
    }
    out.push_str("]}\n");
    out
}

struct JsonCursor<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    const fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn expect(&mut self, b: u8) -> Option<()> {
        self.skip_ws();
        (self.src.get(self.pos) == Some(&b)).then(|| self.pos += 1)
    }

    fn parse_str(&mut self) -> Option<&'a str> {
        self.expect(b'"')?;
        let start = self.pos;
        while self.pos < self.src.len() && self.src[self.pos] != b'"' {
            if self.src[self.pos] == b'\\' {
                return None;
            }
            self.pos += 1;
        }
        let end = self.pos;
        self.expect(b'"')?;
        std::str::from_utf8(&self.src[start..end]).ok()
    }

    fn parse_u64(&mut self) -> Option<u64> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        (start < self.pos).then(|| {
            std::str::from_utf8(&self.src[start..self.pos])
                .ok()?
                .parse()
                .ok()
        })?
    }

    fn parse_bool(&mut self) -> Option<bool> {
        self.skip_ws();
        if self.src[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Some(true)
        } else if self.src[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Some(false)
        } else {
            None
        }
    }

    fn field_u64(&mut self, name: &str) -> Option<u64> {
        (self.parse_str()? == name).then_some(())?;
        self.expect(b':')?;
        self.parse_u64()
    }

    fn field_bool(&mut self, name: &str) -> Option<bool> {
        (self.parse_str()? == name).then_some(())?;
        self.expect(b':')?;
        self.parse_bool()
    }

    fn field_str(&mut self, name: &str) -> Option<&'a str> {
        (self.parse_str()? == name).then_some(())?;
        self.expect(b':')?;
        self.parse_str()
    }

    fn parse_array<T>(&mut self, mut item: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.peek() != Some(b']') {
            loop {
                out.push(item(self)?);
                if self.peek() == Some(b',') {
                    self.expect(b',')?;
                } else {
                    break;
                }
            }
        }
        self.expect(b']')?;
        Some(out)
    }
}

pub(super) fn parse_manifest_json(raw: &str) -> Option<ParsedManifest> {
    let mut c = JsonCursor::new(raw);
    c.expect(b'{')?;
    let version = u32::try_from(c.field_u64("version")?).ok()?;
    c.expect(b',')?;
    let next_page_id = c.field_u64("next_page_id")?;
    c.expect(b',')?;
    let nonce_counter = c.field_u64("nonce_counter")?;
    c.expect(b',')?;
    let write_seq = c.field_u64("write_seq")?;
    c.expect(b',')?;
    (c.parse_str()? == "entries").then_some(())?;
    c.expect(b':')?;
    let entries = c.parse_array(parse_entry_json)?;
    c.expect(b'}')?;
    Some(ParsedManifest {
        version,
        next_page_id,
        nonce_counter,
        write_seq,
        entries,
    })
}

fn parse_entry_json(c: &mut JsonCursor<'_>) -> Option<SnapshotManifestEntry> {
    c.expect(b'{')?;
    let domain_raw = c.field_u64("domain_raw")?;
    c.expect(b',')?;
    let model_fp_sha256 = decode_hex_array::<32>(c.field_str("model_fp_hex")?)?;
    c.expect(b',')?;
    let branch_commitment = decode_hex_array::<32>(c.field_str("branch_hex")?)?;
    c.expect(b',')?;
    let start_page = c.field_u64("start_page")?;
    c.expect(b',')?;
    let num_pages = c.field_u64("num_pages")?;
    c.expect(b',')?;
    let byte_len = c.field_u64("byte_len")?;
    c.expect(b',')?;
    let encrypted = c.field_bool("encrypted")?;
    c.expect(b',')?;
    let salt = decode_hex_array::<16>(c.field_str("salt_hex")?)?;
    c.expect(b',')?;
    let base_nonce = decode_hex_array::<12>(c.field_str("base_nonce_hex")?)?;
    c.expect(b',')?;
    let checksum_u64 = c.field_u64("checksum_u64")?;
    c.expect(b',')?;
    let write_seq = c.field_u64("write_seq")?;
    c.expect(b',')?;
    (c.parse_str()? == "tokens").then_some(())?;
    c.expect(b':')?;
    let prefix_tokens = c.parse_array(|cur| u32::try_from(cur.parse_u64()?).ok().map(TokenId))?;
    c.expect(b'}')?;
    Some(SnapshotManifestEntry {
        domain_raw,
        model_fp_sha256,
        branch_commitment,
        start_page,
        num_pages,
        byte_len,
        encrypted,
        salt,
        base_nonce,
        checksum_u64,
        write_seq,
        prefix_tokens,
    })
}

#[derive(Clone, Debug)]
struct ActivePrefixLease {
    lease_id: u64,
    domain_raw: u64,
    prefix_tokens: Vec<TokenId>,
}

/// Tracks active SSD KV prefix leases so eviction never drops an active leased entry or any
/// ancestor/descendant snapshot along its prefix subtree.
#[derive(Clone, Debug, Default)]
pub(super) struct ActivePrefixLeaseTable {
    next_id: u64,
    leases: Vec<ActivePrefixLease>,
}

impl ActivePrefixLeaseTable {
    pub(super) fn acquire(
        &mut self,
        domain_id: IsolationDomainId,
        prefix_tokens: &[TokenId],
    ) -> u64 {
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let id = self.next_id;
        self.leases.push(ActivePrefixLease {
            lease_id: id,
            domain_raw: domain_id.raw(),
            prefix_tokens: prefix_tokens.to_vec(),
        });
        id
    }

    pub(super) fn release(&mut self, lease_id: u64) -> bool {
        if let Some(idx) = self.leases.iter().position(|l| l.lease_id == lease_id) {
            self.leases.swap_remove(idx);
            true
        } else {
            false
        }
    }

    #[must_use]
    pub(super) fn len(&self) -> usize {
        self.leases.len()
    }

    /// Returns `true` if `entry` belongs to an actively leased subtree (equal, ancestor prefix,
    /// or descendant extension within the same isolation domain).
    #[must_use]
    pub(super) fn protects_entry(&self, entry: &SnapshotManifestEntry) -> bool {
        self.leases.iter().any(|l| {
            l.domain_raw == entry.domain_raw
                && !l.prefix_tokens.is_empty()
                && !entry.prefix_tokens.is_empty()
                && (l.prefix_tokens.starts_with(&entry.prefix_tokens)
                    || entry.prefix_tokens.starts_with(&l.prefix_tokens))
        })
    }
}

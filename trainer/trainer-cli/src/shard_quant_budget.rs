//! Cross-process global weight consistency verification and rank-0-only atomic
//! generation publish coordination (`TV-22`) extracted from `shard_schedule.rs`.

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::CollectiveCommunicator;
use tensvode_trainer_checkpoint::sha256_bytes;

use super::{decode_sha256_hex_32, encode_sha256_hex_32};

pub const CURRENT_GENERATION_FILE: &str = "current_generation.json";
pub const CURRENT_GENERATION_TMP_FILE: &str = "current_generation.json.tmp";
static GEN_PUBLISH_SEQ: AtomicU64 = AtomicU64::new(1);

/// Maps a finite non-negative `f32` monotonically to `u32` so `MIN u32` on `!encoded` computes global MAX.
#[must_use]
pub fn nonneg_f32_to_ordered_u32(v: f32) -> u32 {
    if !v.is_finite() {
        return u32::MAX;
    }
    v.max(0.0).to_bits()
}

/// Inverse of [`nonneg_f32_to_ordered_u32`].
#[must_use]
pub fn ordered_u32_to_nonneg_f32(bits: u32) -> f32 {
    if bits == u32::MAX {
        return f32::INFINITY;
    }
    f32::from_bits(bits)
}

/// Cross-process global weight consistency report verified via collectives across ALL `world_size` ranks (`TV-22`).
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalRankParityReport {
    pub world_size: usize,
    pub verified_across_all_ranks: bool,
    pub bit_exact_across_all_ranks: bool,
    /// Verified global upper/exact bound on `max_{r1, r2, i} |w_{r1}[i] - w_{r2}[i]|`.
    /// `None` if global verification could not be executed (NEVER fake `0.0`!).
    pub max_rank_weight_diff: Option<f64>,
    pub rms_rank_deviation: Option<f64>,
}

/// Computes exact global bit-identity (SHA-256 digest consensus) AND cross-rank weight deviation
/// across ALL `world_size` ranks via `CollectiveCommunicator` (`TV-22`).
/// Works identically for multi-process (`local_ranks == 1`) and single-process multi-rank setups!
pub fn compute_global_weight_consistency_with_comm(
    local_weights: &[f32],
    comm: &dyn CollectiveCommunicator,
) -> CoreResult<GlobalRankParityReport> {
    let w = comm.world_size();
    if w == 0 {
        return Err(CoreError::Config("world_size must be >= 1"));
    }

    // 1. Exact SHA-256 consensus across ALL ranks in ONE `all_gather_f32` call
    //    (each of the 16 `u16` chunks of the 32-byte digest is exact in IEEE-754 `f32`).
    let mut raw_bytes = Vec::with_capacity(local_weights.len() * 4);
    for &v in local_weights {
        raw_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    let digest = sha256_bytes(&raw_bytes);
    let mut digest_f32 = [0.0_f32; 16];
    for (idx, chunk) in digest.chunks_exact(2).enumerate() {
        digest_f32[idx] = f32::from(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    let gathered_digests = comm.all_gather_f32(&digest_f32)?;
    if gathered_digests.len() != w * 16 {
        return Err(CoreError::InvalidLayout(
            "global weight digest gather length mismatch",
        ));
    }
    let ref_digest = &gathered_digests[..16];
    let bit_exact = (1..w).all(|r| {
        let slice = &gathered_digests[r * 16..(r + 1) * 16];
        slice
            .iter()
            .zip(ref_digest.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    });

    // 2. Global finiteness consensus across ALL ranks (also acts as a full cross-rank barrier
    //    before any subsequent f32 collective on in-process communicators!).
    let local_all_finite = u32::from(local_weights.iter().all(|v| v.is_finite()));
    let global_all_finite = comm.all_reduce_min_u32(local_all_finite)?;
    if global_all_finite == 0 {
        return Ok(GlobalRankParityReport {
            world_size: w,
            verified_across_all_ranks: true,
            bit_exact_across_all_ranks: false,
            max_rank_weight_diff: Some(f64::INFINITY),
            rms_rank_deviation: Some(f64::INFINITY),
        });
    }
    if bit_exact {
        return Ok(GlobalRankParityReport {
            world_size: w,
            verified_across_all_ranks: true,
            bit_exact_across_all_ranks: true,
            max_rank_weight_diff: Some(0.0),
            rms_rank_deviation: Some(0.0),
        });
    }

    // 3. Global elementwise mean via `all_reduce_sum_f32` -> local deviation from mean -> global max & RMS!
    let summed = comm.all_reduce_sum_f32(local_weights)?;
    let inv_w = 1.0_f64 / (w as f64);
    let mut local_max_dev = 0.0_f64;
    let mut local_sum_sq = 0.0_f64;
    for (&lw, &sw) in local_weights.iter().zip(&summed) {
        let mean = f64::from(sw) * inv_w;
        let dev = (f64::from(lw) - mean).abs();
        if dev > local_max_dev {
            local_max_dev = dev;
        }
        local_sum_sq += dev * dev;
    }

    let global_sum_sq = comm.all_reduce_sum_f64(&[local_sum_sq])?[0];
    let gathered_max = comm.all_gather_f32(&[local_max_dev as f32])?;
    let global_max_dev = gathered_max
        .into_iter()
        .fold(0.0_f64, |acc, v| acc.max(f64::from(v.max(0.0))));
    let rms_dev = (global_sum_sq / ((w * local_weights.len().max(1)) as f64)).sqrt();

    // For world_size == 2, `2 * max_i |w_r[i] - mean[i]| == max_i |w_0[i] - w_1[i]|` exactly;
    // for world_size > 2 it is a tight non-zero upper bound guaranteed > 0 when any rank differs.
    let max_diff = (2.0 * global_max_dev)
        .max(rms_dev)
        .max(f64::from(f32::EPSILON));

    Ok(GlobalRankParityReport {
        world_size: w,
        verified_across_all_ranks: true,
        bit_exact_across_all_ranks: false,
        max_rank_weight_diff: Some(max_diff),
        rms_rank_deviation: Some(rms_dev),
    })
}

/// Minimal collective interface required by the multi-rank atomic publish coordinator (`TV-22`).
/// Implemented identically for CPU `CollectiveCommunicator` (`CommPublishAdapter`) and GPU
/// `CudaNcclCluster` so host tests exercise the exact same coordination logic as NCCL!
pub trait PublishCoordinatorComm {
    fn barrier_pre_publish(&self) -> CoreResult<()>;
    fn all_reduce_commit_vote(&self, local_ok: bool) -> CoreResult<bool>;
    fn broadcast_digest_from_writer(
        &self,
        is_writer: bool,
        digest: Option<[u8; 32]>,
    ) -> CoreResult<[u8; 32]>;
}

/// Adapts any [`CollectiveCommunicator`] into [`PublishCoordinatorComm`] using distinct collective
/// slots (`f64` pre-barrier -> `u32` commit vote -> `f32` all-gather digest broadcast) so
/// back-to-back calls on `InProcessRankComm` are 100% race-free (`TV-22`).
pub struct CommPublishAdapter<'a>(pub &'a dyn CollectiveCommunicator);

impl PublishCoordinatorComm for CommPublishAdapter<'_> {
    fn barrier_pre_publish(&self) -> CoreResult<()> {
        let _ = self.0.all_reduce_sum_f64(&[1.0])?;
        Ok(())
    }

    fn all_reduce_commit_vote(&self, local_ok: bool) -> CoreResult<bool> {
        Ok(self.0.all_reduce_min_u32(u32::from(local_ok))? == 1)
    }

    fn broadcast_digest_from_writer(
        &self,
        is_writer: bool,
        digest: Option<[u8; 32]>,
    ) -> CoreResult<[u8; 32]> {
        let mut local = [0.0_f32; 17];
        if is_writer {
            let bytes = digest.ok_or(CoreError::ArtifactVerify(
                "writer rank missing 32-byte digest for collective broadcast",
            ))?;
            local[0] = 1.0_f32;
            for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
                local[idx + 1] = f32::from(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        let gathered = self.0.all_gather_f32(&local)?;
        let w = self.0.world_size();
        if gathered.len() != w * 17 {
            return Err(CoreError::InvalidLayout(
                "publish digest gather length mismatch across ranks",
            ));
        }
        let mut found: Option<[u8; 32]> = None;
        for r in 0..w {
            let row = &gathered[r * 17..(r + 1) * 17];
            if row[0] >= 0.5_f32 {
                if found.is_some() {
                    return Err(CoreError::Config(
                        "multiple writer ranks attempted digest broadcast",
                    ));
                }
                let mut out = [0_u8; 32];
                for idx in 0..16 {
                    let word = row[idx + 1].round() as u16;
                    let le = word.to_le_bytes();
                    out[idx * 2] = le[0];
                    out[idx * 2 + 1] = le[1];
                }
                found = Some(out);
            }
        }
        found.ok_or(CoreError::ArtifactVerify(
            "no writer rank supplied digest during collective broadcast",
        ))
    }
}

/// Outcome returned to EVERY rank after a successful coordinated rank-0 publish (`TV-22`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoordinatedPublishOutcome {
    pub bundle_sha256: String,
    pub published_by_this_rank: bool,
}

/// Coordinates rank-0-only status publish (`TV-22`): captures ALL writer operations inside a
/// `Result` closure BEFORE entering the collective commit vote so no local writer error can
/// bypass the collective and hang non-writer ranks!
pub fn coordinate_rank0_publish_status<C, F>(
    is_writer: bool,
    comm: &C,
    writer_fn: F,
) -> CoreResult<()>
where
    C: PublishCoordinatorComm + ?Sized,
    F: FnOnce() -> CoreResult<()>,
{
    comm.barrier_pre_publish()?;
    let writer_res: CoreResult<()> = if is_writer { writer_fn() } else { Ok(()) };
    let commit_ok = comm.all_reduce_commit_vote(writer_res.is_ok())?;
    if !commit_ok {
        writer_res?;
        return Err(CoreError::IoError(
            "global rank 0 atomic publish failed (aborted unanimously across all ranks)"
                .to_string(),
        ));
    }
    Ok(())
}

/// Coordinates rank-0-only bundle publish WITH 32-byte digest broadcast (`TV-22`):
/// 1. Synchronizes all ranks prior to write.
/// 2. Captures ALL writer operations inside `writer_fn` BEFORE the collective vote.
/// 3. Broadcasts unanimous commit status (`MIN u32`); on failure ALL ranks exit cleanly with `Err`.
/// 4. On success, broadcasts the exact 32-byte `bundle_sha256` from writer to ALL ranks so
///    non-writer ranks receive the real 64-char hex digest (never empty string!).
pub fn coordinate_rank0_publish_with_digest<C, F>(
    is_writer: bool,
    comm: &C,
    writer_fn: F,
) -> CoreResult<CoordinatedPublishOutcome>
where
    C: PublishCoordinatorComm + ?Sized,
    F: FnOnce() -> CoreResult<String>,
{
    comm.barrier_pre_publish()?;
    let writer_res: CoreResult<Option<[u8; 32]>> = if is_writer {
        writer_fn().and_then(|hex| decode_sha256_hex_32(&hex).map(Some))
    } else {
        Ok(None)
    };
    let commit_ok = comm.all_reduce_commit_vote(writer_res.is_ok())?;
    if !commit_ok {
        return match writer_res {
            Err(e) => Err(e),
            Ok(_) => Err(CoreError::IoError(
                "global rank 0 LoRA publish failed (aborted unanimously across all ranks)"
                    .to_string(),
            )),
        };
    }
    let local_bytes = writer_res.unwrap_or(None);
    let broadcast_bytes = comm.broadcast_digest_from_writer(is_writer, local_bytes)?;
    Ok(CoordinatedPublishOutcome {
        bundle_sha256: encode_sha256_hex_32(&broadcast_bytes),
        published_by_this_rank: is_writer,
    })
}

/// Coordinates rank-0-only atomic publish with collective `MIN u32` commit-status broadcast (`TV-22`).
/// Non-zero ranks NEVER write to shared output/checkpoint directories and ALWAYS observe failure if rank 0 fails.
pub fn execute_rank0_atomic_publish_with_comm<T, F>(
    global_rank: usize,
    comm: &dyn CollectiveCommunicator,
    publish_fn: F,
) -> CoreResult<Option<T>>
where
    F: FnOnce() -> CoreResult<T>,
{
    let adapter = CommPublishAdapter(comm);
    let mut rank0_value: Option<T> = None;
    coordinate_rank0_publish_status(global_rank == 0, &adapter, || {
        rank0_value = Some(publish_fn()?);
        Ok(())
    })?;
    Ok(rank0_value)
}

/// Pointer record stored atomically in `<target_dir>/current_generation.json` (`TV-22`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedGenerationPointer {
    pub schema_version: u32,
    pub generation: u64,
    pub generation_dir: String,
    pub bundle_sha256: String,
}

impl PublishedGenerationPointer {
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"schema_version\":{},\"generation\":{},\"generation_dir\":\"{}\",\"bundle_sha256\":\"{}\"}}\n",
            self.schema_version,
            self.generation,
            escape_json_ascii(&self.generation_dir),
            escape_json_ascii(&self.bundle_sha256),
        )
    }

    pub fn from_json(raw: &str) -> CoreResult<Self> {
        let trimmed = raw.trim();
        if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
            return Err(CoreError::ArtifactCorrupted(
                "malformed current_generation.json object",
            ));
        }
        let schema_version = extract_json_u64(trimmed, "schema_version")?
            .try_into()
            .map_err(|_| CoreError::ArtifactCorrupted("invalid schema_version in pointer"))?;
        if schema_version != 1 {
            return Err(CoreError::ArtifactVerify(
                "unsupported current_generation.json schema_version",
            ));
        }
        let generation = extract_json_u64(trimmed, "generation")?;
        let generation_dir = extract_json_str(trimmed, "generation_dir")?;
        if !is_safe_generation_dir_name(&generation_dir) {
            return Err(CoreError::ArtifactCorrupted(
                "unsafe or invalid generation_dir in current_generation.json",
            ));
        }
        let bundle_sha256 = extract_json_str(trimmed, "bundle_sha256")?;
        Ok(Self {
            schema_version,
            generation,
            generation_dir,
            bundle_sha256,
        })
    }
}

fn escape_json_ascii(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn is_safe_generation_dir_name(name: &str) -> bool {
    name.starts_with("gen_")
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn find_json_field_value<'a>(json: &'a str, key: &str) -> CoreResult<&'a str> {
    let needle = format!("\"{key}\"");
    let idx = json.find(&needle).ok_or(CoreError::ArtifactCorrupted(
        "missing field in current_generation.json",
    ))?;
    let rest = &json[idx + needle.len()..];
    let rest = rest.trim_start();
    let rest = rest.strip_prefix(':').ok_or(CoreError::ArtifactCorrupted(
        "missing colon in current_generation.json",
    ))?;
    Ok(rest.trim_start())
}

fn extract_json_u64(json: &str, key: &str) -> CoreResult<u64> {
    let rest = find_json_field_value(json, key)?;
    let end = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if end == 0 {
        return Err(CoreError::ArtifactCorrupted(
            "invalid integer field in current_generation.json",
        ));
    }
    rest[..end]
        .parse::<u64>()
        .map_err(|_| CoreError::ArtifactCorrupted("u64 overflow in current_generation.json"))
}

fn extract_json_str(json: &str, key: &str) -> CoreResult<String> {
    let rest = find_json_field_value(json, key)?;
    let rest = rest.strip_prefix('"').ok_or(CoreError::ArtifactCorrupted(
        "expected string in current_generation.json",
    ))?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Ok(out),
            '\\' => {
                let esc = chars.next().ok_or(CoreError::ArtifactCorrupted(
                    "unterminated escape in current_generation.json",
                ))?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    _ => {
                        return Err(CoreError::ArtifactCorrupted(
                            "unsupported escape in current_generation.json",
                        ));
                    }
                }
            }
            c => out.push(c),
        }
    }
    Err(CoreError::ArtifactCorrupted(
        "unterminated string in current_generation.json",
    ))
}

pub(super) fn next_generation_nonce() -> u64 {
    let seq = GEN_PUBLISH_SEQ.fetch_add(1, Ordering::Relaxed);
    (u64::from(std::process::id()) << 32) | (seq & 0xFFFF_FFFF)
}

fn sync_dir(dir: &Path) -> CoreResult<()> {
    #[cfg(unix)]
    {
        let f = fs::File::open(dir).map_err(|e| {
            CoreError::IoError(format!("open dir for fsync {}: {e}", dir.display()))
        })?;
        f.sync_all()
            .map_err(|e| CoreError::IoError(format!("fsync dir {}: {e}", dir.display())))?;
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
}

fn sync_tree_recursive(root: &Path) -> CoreResult<()> {
    let entries = fs::read_dir(root)
        .map_err(|e| CoreError::IoError(format!("read_dir {}: {e}", root.display())))?;
    for ent in entries {
        let ent = ent.map_err(|e| CoreError::IoError(format!("dir entry: {e}")))?;
        let path = ent.path();
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| CoreError::IoError(format!("metadata {}: {e}", path.display())))?;
        if meta.is_dir() {
            sync_tree_recursive(&path)?;
        } else if meta.is_file() {
            let f = fs::File::open(&path).map_err(|e| {
                CoreError::IoError(format!("open file for fsync {}: {e}", path.display()))
            })?;
            f.sync_all()
                .map_err(|e| CoreError::IoError(format!("fsync file {}: {e}", path.display())))?;
        }
    }
    sync_dir(root)
}

/// Reads and validates `<target_dir>/current_generation.json` and returns the pointer plus the
/// resolved immutable generation directory path (`TV-22`).
pub fn read_current_generation(
    target_dir: &Path,
) -> CoreResult<(PublishedGenerationPointer, PathBuf)> {
    let marker = target_dir.join(CURRENT_GENERATION_FILE);
    let raw = fs::read_to_string(&marker)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", marker.display())))?;
    let ptr = PublishedGenerationPointer::from_json(&raw)?;
    let gen_dir = target_dir.join(&ptr.generation_dir);
    if !gen_dir.is_dir() {
        return Err(CoreError::ArtifactCorrupted(
            "current_generation.json points to missing generation directory",
        ));
    }
    Ok((ptr, gen_dir))
}

/// Allocates a unique hidden generation-stamped staging directory inside `target_dir` for
/// rank-0-only immutable generation publication (`TV-22`).
pub fn create_generation_staging_dir(
    target_dir: &Path,
    generation_step: u64,
) -> CoreResult<PathBuf> {
    fs::create_dir_all(target_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", target_dir.display())))?;
    let nonce = next_generation_nonce();
    let staging = target_dir.join(format!(".staging_gen_{generation_step:08}_{nonce:016x}"));
    fs::create_dir(&staging)
        .map_err(|e| CoreError::IoError(format!("mkdir staging {}: {e}", staging.display())))?;
    Ok(staging)
}

/// Atomically publishes `staging_dir` as an immutable generation directory
/// (`gen_{generation:08}_{nonce:016x}/`) containing all weights & manifests, fsyncs every file and
/// directory, and ONLY AS THE FINAL ATOMIC STEP switches `current_generation.json` via
/// `current_generation.json.tmp` -> `sync_all()` -> `rename` -> parent dir fsync (`TV-22`).
/// NEVER overwrites previous generation weights in-place!
pub fn commit_generation_staging_dir_with_digest(
    staging_dir: &Path,
    target_dir: &Path,
    generation_step: u64,
    bundle_sha256: Option<&str>,
) -> CoreResult<PublishedGenerationPointer> {
    if !staging_dir.is_dir() {
        return Err(CoreError::IoError(format!(
            "generation staging dir missing: {}",
            staging_dir.display()
        )));
    }
    sync_tree_recursive(staging_dir)?;

    let nonce = next_generation_nonce();
    let gen_dir_name = format!("gen_{generation_step:08}_{nonce:016x}");
    let gen_dir = target_dir.join(&gen_dir_name);
    if gen_dir.exists() {
        return Err(CoreError::IoError(format!(
            "immutable generation dir collision: {}",
            gen_dir.display()
        )));
    }
    fs::rename(staging_dir, &gen_dir).map_err(|e| {
        CoreError::IoError(format!(
            "promote immutable generation {} -> {}: {e}",
            staging_dir.display(),
            gen_dir.display()
        ))
    })?;
    sync_dir(&gen_dir)?;
    sync_dir(target_dir)?;

    let pointer = PublishedGenerationPointer {
        schema_version: 1,
        generation: generation_step,
        generation_dir: gen_dir_name,
        bundle_sha256: bundle_sha256.unwrap_or("").to_string(),
    };
    let json_payload = pointer.to_json();
    let marker_tmp = target_dir.join(CURRENT_GENERATION_TMP_FILE);
    let marker_final = target_dir.join(CURRENT_GENERATION_FILE);

    let write_tmp_res = (|| -> CoreResult<()> {
        let mut f = fs::File::create(&marker_tmp).map_err(|e| {
            CoreError::IoError(format!(
                "create generation pointer temp {}: {e}",
                marker_tmp.display()
            ))
        })?;
        f.write_all(json_payload.as_bytes()).map_err(|e| {
            CoreError::IoError(format!(
                "write generation pointer temp {}: {e}",
                marker_tmp.display()
            ))
        })?;
        f.sync_all().map_err(|e| {
            CoreError::IoError(format!(
                "fsync generation pointer temp {}: {e}",
                marker_tmp.display()
            ))
        })?;
        Ok(())
    })();
    if let Err(e) = write_tmp_res {
        if marker_tmp.is_file() {
            let _ = fs::remove_file(&marker_tmp);
        }
        let _ = fs::remove_dir_all(&gen_dir);
        return Err(e);
    }

    if let Err(e) = fs::rename(&marker_tmp, &marker_final) {
        if marker_tmp.is_file() {
            let _ = fs::remove_file(&marker_tmp);
        }
        let _ = fs::remove_dir_all(&gen_dir);
        return Err(CoreError::IoError(format!(
            "commit generation pointer {} -> {}: {e}",
            marker_tmp.display(),
            marker_final.display()
        )));
    }
    sync_dir(target_dir)?;
    Ok(pointer)
}

/// Backwards-compatible immutable generation commit wrapper (`TV-22`).
pub fn commit_generation_staging_dir(
    staging_dir: &Path,
    target_dir: &Path,
    generation_step: u64,
) -> CoreResult<()> {
    let _ =
        commit_generation_staging_dir_with_digest(staging_dir, target_dir, generation_step, None)?;
    Ok(())
}

/// Stages, validates digest, and atomically commits an immutable generation directory, cleaning up
/// staging artifacts on any error (`TV-22`).
pub fn publish_generation_dir<F>(
    target_dir: &Path,
    generation_step: u64,
    write_staging_fn: F,
) -> CoreResult<PublishedGenerationPointer>
where
    F: FnOnce(&Path) -> CoreResult<String>,
{
    let staging = create_generation_staging_dir(target_dir, generation_step)?;
    let digest = match write_staging_fn(&staging) {
        Ok(d) => d,
        Err(e) => {
            let _ = fs::remove_dir_all(&staging);
            return Err(e);
        }
    };
    if let Err(e) = decode_sha256_hex_32(&digest) {
        let _ = fs::remove_dir_all(&staging);
        return Err(e);
    }
    match commit_generation_staging_dir_with_digest(
        &staging,
        target_dir,
        generation_step,
        Some(&digest),
    ) {
        Ok(ptr) => Ok(ptr),
        Err(e) => {
            if staging.exists() {
                let _ = fs::remove_dir_all(&staging);
            }
            Err(e)
        }
    }
}

/// End-to-end multi-rank generation publish coordinator combining rank-0-only immutable generation
/// publishing, collective commit voting, and 32-byte digest broadcast (`TV-22`).
pub fn coordinate_rank0_generation_publish<C, F>(
    is_writer: bool,
    comm: &C,
    target_dir: &Path,
    generation_step: u64,
    write_staging_fn: F,
) -> CoreResult<CoordinatedPublishOutcome>
where
    C: PublishCoordinatorComm + ?Sized,
    F: FnOnce(&Path) -> CoreResult<String>,
{
    coordinate_rank0_publish_with_digest(is_writer, comm, || {
        let ptr = publish_generation_dir(target_dir, generation_step, write_staging_fn)?;
        Ok(ptr.bundle_sha256)
    })
}

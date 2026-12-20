//! Non-blocking PRX RSI Trajectory Tap (`prx-trajectory-v1`, Spec §9).
//!
//! - Uses a bounded non-blocking `SyncSender` ring feeding a dedicated background writer thread so
//!   token decode latency is never stalled by disk I/O.
//! - Redacts Bearer tokens, `tvk_` / `sk-` API keys, `api_key=` parameters, and PEM private keys.
//! - Strips raw audio/video payloads by default unless `record_media_debug == true`.
//! - Fails closed (`CoreError::ArtifactVerify("HOLDOUT_EXPOSED: ...")`, exit `32`) if the output
//!   path targets any `sealed_holdout` directory!

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::thread::{self, JoinHandle};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_server_core::{RealtimeTransportKind, TrajectoryTapConfig};

/// Canonical schema version for PRX RSI streaming trajectory records.
pub const PRX_TRAJECTORY_SCHEMA_V1: &str = "prx-trajectory-v1";

/// One recorded real-time interaction / action / barge-in trajectory event.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryRecord {
    pub schema: String,
    pub rt_session_id: String,
    pub isolation_domain: u64,
    pub turn_index: u32,
    pub event_kind: String,
    pub ts_us: u64,
    pub transport: RealtimeTransportKind,
    pub token_count: usize,
    pub ttft_ms: Option<f64>,
    pub barge_in_latency_ms: Option<f64>,
    pub stale_frames_dropped: u64,
    pub action_status: Option<String>,
    pub summary_redacted: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_debug_b64: Option<String>,
}

/// Verified dataset manifest written alongside the JSONL trajectory log.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryDatasetManifest {
    pub schema: String,
    pub jsonl_path: String,
    pub record_count: u64,
    pub dropped_records: u64,
    #[serde(default)]
    pub write_errors: u64,
    pub bytes_written: u64,
    pub sha256_hex: String,
}

enum TapCommand {
    Record(Box<TrajectoryRecord>),
}

/// Validates that `path` does not point into any `sealed_holdout` directory (RT22 iron rule).
pub fn validate_non_holdout_path(path: &Path) -> CoreResult<()> {
    let raw_lower = path.to_string_lossy().to_ascii_lowercase();
    if raw_lower.contains("sealed_holdout") {
        return Err(CoreError::ArtifactVerify(
            "HOLDOUT_EXPOSED: trajectory output path inside sealed_holdout is forbidden",
        ));
    }
    for comp in path.components() {
        if let Component::Normal(os) = comp
            && os
                .to_string_lossy()
                .to_ascii_lowercase()
                .contains("holdout")
            && os.to_string_lossy().to_ascii_lowercase().contains("sealed")
        {
            return Err(CoreError::ArtifactVerify(
                "HOLDOUT_EXPOSED: trajectory output path inside sealed_holdout is forbidden",
            ));
        }
    }
    Ok(())
}

/// Redacts sensitive credentials (Bearer tokens, `tvk_` / `sk-` API keys, `api_key=`, PEM private keys).
#[must_use]
pub fn redact_sensitive_text(input: &str) -> String {
    let mut s = input.to_string();
    // 1. Redact PEM private key blocks completely.
    while let Some(begin) = s.find("-----BEGIN ") {
        if let Some(end_rel) = s[begin..].find("-----END ") {
            let end_start = begin + end_rel;
            let end_finish = s[end_start..].find("-----").map_or(s.len(), |off| {
                let after_first = end_start + off + 5;
                s[after_first..]
                    .find("-----")
                    .map_or(s.len(), |off2| after_first + off2 + 5)
            });
            s.replace_range(begin..end_finish, "[REDACTED_PEM_KEY]");
        } else {
            s.replace_range(begin.., "[REDACTED_PEM_KEY]");
            break;
        }
    }
    // 2. Redact Bearer <token>, tvk_<hex>, sk-<key>, api_key=<val>
    s = redact_prefixed_token(&s, "Bearer ", "Bearer [REDACTED]");
    s = redact_prefixed_token(&s, "bearer ", "bearer [REDACTED]");
    s = redact_prefixed_token(&s, "tvk_", "[REDACTED_TVK]");
    s = redact_prefixed_token(&s, "sk-", "[REDACTED_SK]");
    s = redact_prefixed_token(&s, "api_key=", "api_key=[REDACTED]");
    s
}

fn redact_prefixed_token(input: &str, prefix: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find(prefix) {
        out.push_str(&rest[..pos]);
        out.push_str(replacement);
        let after = &rest[pos + prefix.len()..];
        let token_len = after
            .bytes()
            .take_while(|b| {
                b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'+' | b'/' | b'=')
            })
            .count();
        rest = &after[token_len..];
    }
    out.push_str(rest);
    out
}

/// Non-blocking bounded-ring trajectory recorder for PRX RSI training corpora.
pub struct RealtimeTrajectoryTap {
    tx: Option<SyncSender<TapCommand>>,
    record_media_debug: bool,
    dropped_counter: Arc<AtomicU64>,
    write_errors: Arc<AtomicU64>,
    output_path: PathBuf,
    manifest_path: PathBuf,
    worker: Option<JoinHandle<CoreResult<TrajectoryDatasetManifest>>>,
}

fn open_exclusive_trajectory_file(requested: &Path) -> CoreResult<(PathBuf, File)> {
    use std::fs::OpenOptions;
    // Fast path: create requested path exclusively without truncating any existing file.
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(requested)
    {
        Ok(f) => return Ok((requested.to_path_buf(), f)),
        Err(e) if e.kind() != std::io::ErrorKind::AlreadyExists => {
            return Err(CoreError::IoError(format!(
                "failed to create trajectory file {}: {e}",
                requested.display()
            )));
        }
        Err(_) => {}
    }
    // Restart on an existing path: allocate an exclusive run-stamped shard file instead of truncating.
    let pid = std::process::id();
    let stem = requested
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("trajectory");
    let ext = requested
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("jsonl");
    let parent = requested.parent().unwrap_or_else(|| Path::new("."));
    for seq in 1_u32..=10_000 {
        let candidate = parent.join(format!("{stem}.run-{pid}-{seq:04}.{ext}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => return Ok((candidate, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(CoreError::IoError(format!(
                    "failed to create exclusive trajectory shard {}: {e}",
                    candidate.display()
                )));
            }
        }
    }
    Err(CoreError::IoError(
        "exhausted exclusive trajectory shard suffixes".to_string(),
    ))
}

fn publish_manifest_atomic(path: &Path, manifest: &TrajectoryDatasetManifest) -> CoreResult<()> {
    let manifest_json = serde_json::to_string_pretty(manifest)
        .map_err(|e| CoreError::IoError(format!("manifest serialization failed: {e}")))?;
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(format!(".tmp.{}", std::process::id()));
    let tmp_path = PathBuf::from(tmp);
    {
        let mut f = File::create(&tmp_path)
            .map_err(|e| CoreError::IoError(format!("manifest tmp create failed: {e}")))?;
        f.write_all(manifest_json.as_bytes())
            .map_err(|e| CoreError::IoError(format!("manifest tmp write failed: {e}")))?;
        f.sync_all()
            .map_err(|e| CoreError::IoError(format!("manifest tmp sync failed: {e}")))?;
    }
    fs::rename(&tmp_path, path)
        .map_err(|e| CoreError::IoError(format!("manifest atomic rename failed: {e}")))
}

impl RealtimeTrajectoryTap {
    /// Opens a background trajectory writer at `cfg.output_path`, rejecting `sealed_holdout` paths
    /// and never truncating pre-existing trajectory logs on restart.
    pub fn open(cfg: &TrajectoryTapConfig) -> CoreResult<Option<Self>> {
        let Some(ref path) = cfg.output_path else {
            return Ok(None);
        };
        validate_non_holdout_path(path)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| CoreError::IoError(format!("failed to create trajectory dir: {e}")))?;
        }
        let (actual_path, file) = open_exclusive_trajectory_file(path)?;
        let manifest_path = manifest_path_for(&actual_path);
        validate_non_holdout_path(&manifest_path)?;

        let ring_cap = cfg.ring_capacity.max(16);
        let (tx, rx) = mpsc::sync_channel::<TapCommand>(ring_cap);
        let dropped_counter = Arc::new(AtomicU64::new(0));
        let write_errors = Arc::new(AtomicU64::new(0));
        let dropped_clone = Arc::clone(&dropped_counter);
        let write_err_clone = Arc::clone(&write_errors);
        let out_path_clone = actual_path.clone();
        let manifest_path_clone = manifest_path.clone();

        let worker = thread::Builder::new()
            .name("tv-rt-trajectory".to_string())
            .spawn(move || {
                let mut writer = BufWriter::new(file);
                let mut hasher = Sha256::new();
                let mut record_count = 0_u64;
                let mut bytes_written = 0_u64;

                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        TapCommand::Record(rec) => {
                            let Ok(mut line) = serde_json::to_string(&rec) else {
                                write_err_clone.fetch_add(1, Ordering::AcqRel);
                                continue;
                            };
                            line.push('\n');
                            let raw = line.as_bytes();
                            if writer.write_all(raw).is_err() || writer.flush().is_err() {
                                write_err_clone.fetch_add(1, Ordering::AcqRel);
                                continue;
                            }
                            hasher.update(raw);
                            record_count = record_count.saturating_add(1);
                            bytes_written = bytes_written.saturating_add(raw.len() as u64);
                            let snap_hex = hex_lower(&hasher.clone().finalize());
                            let snap_manifest = TrajectoryDatasetManifest {
                                schema: PRX_TRAJECTORY_SCHEMA_V1.to_string(),
                                jsonl_path: out_path_clone.display().to_string(),
                                record_count,
                                dropped_records: dropped_clone.load(Ordering::Acquire),
                                write_errors: write_err_clone.load(Ordering::Acquire),
                                bytes_written,
                                sha256_hex: snap_hex,
                            };
                            if publish_manifest_atomic(&manifest_path_clone, &snap_manifest)
                                .is_err()
                            {
                                write_err_clone.fetch_add(1, Ordering::AcqRel);
                            }
                        }
                    }
                }
                if let Err(e) = writer.flush() {
                    write_err_clone.fetch_add(1, Ordering::AcqRel);
                    return Err(CoreError::IoError(format!("trajectory flush failed: {e}")));
                }
                if let Err(e) = writer.get_ref().sync_data() {
                    write_err_clone.fetch_add(1, Ordering::AcqRel);
                    return Err(CoreError::IoError(format!("trajectory sync failed: {e}")));
                }

                let digest = hasher.finalize();
                let sha256_hex = hex_lower(&digest);
                let manifest = TrajectoryDatasetManifest {
                    schema: PRX_TRAJECTORY_SCHEMA_V1.to_string(),
                    jsonl_path: out_path_clone.display().to_string(),
                    record_count,
                    dropped_records: dropped_clone.load(Ordering::Acquire),
                    write_errors: write_err_clone.load(Ordering::Acquire),
                    bytes_written,
                    sha256_hex,
                };
                publish_manifest_atomic(&manifest_path_clone, &manifest)?;
                Ok(manifest)
            })
            .map_err(|e| CoreError::IoError(format!("failed to spawn trajectory thread: {e}")))?;

        Ok(Some(Self {
            tx: Some(tx),
            record_media_debug: cfg.record_media_debug,
            dropped_counter,
            write_errors,
            output_path: actual_path,
            manifest_path,
            worker: Some(worker),
        }))
    }

    /// Enqueues a trajectory event without blocking the inference/decode thread.
    /// Automatically redacts sensitive text and strips media payloads unless `record_media_debug`.
    pub fn record_nonblocking(&self, mut record: TrajectoryRecord) {
        record.schema = PRX_TRAJECTORY_SCHEMA_V1.to_string();
        record.summary_redacted = redact_sensitive_text(&record.summary_redacted);
        if !self.record_media_debug {
            record.media_debug_b64 = None;
        }
        let Some(ref tx) = self.tx else {
            self.dropped_counter.fetch_add(1, Ordering::AcqRel);
            return;
        };
        if let Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) =
            tx.try_send(TapCommand::Record(Box::new(record)))
        {
            self.dropped_counter.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Number of events dropped due to bounded ring saturation.
    #[must_use]
    pub fn dropped_records(&self) -> u64 {
        self.dropped_counter.load(Ordering::Acquire)
    }

    /// Number of write, flush, or manifest publish errors encountered by the background writer.
    #[must_use]
    pub fn write_errors(&self) -> u64 {
        self.write_errors.load(Ordering::Acquire)
    }

    /// Output JSONL path.
    #[must_use]
    pub fn output_path(&self) -> &Path {
        &self.output_path
    }

    /// Accompanying SHA-256 dataset manifest path.
    #[must_use]
    pub fn manifest_path(&self) -> &Path {
        &self.manifest_path
    }

    /// Closes the sender so queued items drain without blocking even on a full ring, joins the
    /// background writer, and returns the SHA-256 verified [`TrajectoryDatasetManifest`].
    pub fn flush_and_close(mut self) -> CoreResult<TrajectoryDatasetManifest> {
        drop(self.tx.take());
        if let Some(handle) = self.worker.take() {
            handle
                .join()
                .map_err(|_| CoreError::IoError("trajectory writer thread panicked".to_string()))?
        } else {
            Err(CoreError::IoError(
                "trajectory tap already closed".to_string(),
            ))
        }
    }
}

impl Drop for RealtimeTrajectoryTap {
    fn drop(&mut self) {
        // Drop sender first so rx.recv() drains cleanly and exits without deadlocking on a full ring.
        drop(self.tx.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn manifest_path_for(jsonl: &Path) -> PathBuf {
    let mut os = jsonl.as_os_str().to_os_string();
    os.push(".manifest.json");
    PathBuf::from(os)
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn rt22_trajectory_redacts_secrets_writes_sha256_and_blocks_sealed_holdout() {
        let holdout = PathBuf::from("/tmp/datasets/sealed_holdout/leak.jsonl");
        let err = validate_non_holdout_path(&holdout).unwrap_err();
        assert_eq!(err.cli_exit_code(), 32);

        let dir = std::env::temp_dir().join(format!("tv_rt22_traj_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let out_file = dir.join("traj.jsonl");
        let cfg = TrajectoryTapConfig::with_path(out_file.clone(), false);
        let tap = RealtimeTrajectoryTap::open(&cfg).unwrap().unwrap();
        tap.record_nonblocking(TrajectoryRecord {
            schema: String::new(),
            rt_session_id: "rt_42".to_string(),
            isolation_domain: 7,
            turn_index: 1,
            event_kind: "barge_in".to_string(),
            ts_us: 1000,
            transport: RealtimeTransportKind::QuicNative,
            token_count: 12,
            ttft_ms: Some(14.2),
            barge_in_latency_ms: Some(22.5),
            stale_frames_dropped: 1,
            action_status: Some("rejected_stale_frame".to_string()),
            summary_redacted: "Authorization: Bearer secret123 key tvk_0123456789abcdef -----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----".to_string(),
            media_debug_b64: Some("AAAA".to_string()),
        });
        let manifest = tap.flush_and_close().unwrap();
        assert_eq!(manifest.record_count, 1);
        assert_eq!(manifest.sha256_hex.len(), 64);

        let contents = fs::read_to_string(&out_file).unwrap();
        assert!(contents.contains(PRX_TRAJECTORY_SCHEMA_V1));
        assert!(!contents.contains("secret123"));
        assert!(!contents.contains("tvk_0123456789abcdef"));
        assert!(!contents.contains("BEGIN PRIVATE KEY"));
        assert!(!contents.contains("media_debug_b64"));

        // Verify SHA-256 matches actual file bytes
        let mut h = Sha256::new();
        h.update(contents.as_bytes());
        assert_eq!(manifest.sha256_hex, hex_lower(&h.finalize()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn trajectory_restart_never_truncates_and_full_ring_drop_completes_promptly() {
        let dir = std::env::temp_dir().join(format!("tv_traj_excl_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let out_file = dir.join("traj.jsonl");

        // Run 1 writes 1 record.
        let mut cfg = TrajectoryTapConfig::with_path(out_file.clone(), false);
        cfg.ring_capacity = 16;
        let tap1 = RealtimeTrajectoryTap::open(&cfg).unwrap().unwrap();
        let make_rec = |turn: u32| TrajectoryRecord {
            schema: String::new(),
            rt_session_id: "rt_1".to_string(),
            isolation_domain: 1,
            turn_index: turn,
            event_kind: "assistant_turn".to_string(),
            ts_us: u64::from(turn),
            transport: RealtimeTransportKind::TcpWebSocket,
            token_count: 5,
            ttft_ms: None,
            barge_in_latency_ms: None,
            stale_frames_dropped: 0,
            action_status: None,
            summary_redacted: format!("turn-{turn}"),
            media_debug_b64: None,
        };
        tap1.record_nonblocking(make_rec(1));
        let m1 = tap1.flush_and_close().unwrap();
        assert_eq!(m1.record_count, 1);

        // Run 2 on the same configured path must NOT truncate Run 1; allocates exclusive shard.
        let tap2 = RealtimeTrajectoryTap::open(&cfg).unwrap().unwrap();
        assert_ne!(tap2.output_path(), out_file.as_path());
        for i in 0..64 {
            tap2.record_nonblocking(make_rec(i + 10));
        }
        let start = std::time::Instant::now();
        let m2 = tap2.flush_and_close().unwrap();
        assert!(start.elapsed() < std::time::Duration::from_secs(3));
        assert_eq!(m2.record_count + m2.dropped_records, 64);
        assert_eq!(m2.write_errors, 0);

        // Run 1 file remains completely intact.
        let run1_text = fs::read_to_string(&out_file).unwrap();
        assert!(run1_text.contains("turn-1"));
        let _ = fs::remove_dir_all(&dir);
    }
}

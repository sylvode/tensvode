//! Disk-indexed trajectory reconciler with causal quarantine (`D05`, `§6.1`, `A-N3-01`, `V11`),
//! connected-component group splitting (`A-N3-02`), and transactional `PadMasked` multi-rank
//! batch cursors (`V02`, `V09`).

pub use crate::{
    BoundActionInstance, MAX_SYSTEM_ONE_CHOICE_OPTIONS, MAX_SYSTEM_ONE_SCORE_LEVELS,
    MIN_SYSTEM_ONE_CHOICE_OPTIONS, MIN_SYSTEM_ONE_SCORE_LEVELS, PrxAttemptOutcome,
    PrxAttemptRecord, PrxGroupExecutionReport, PrxOutboundAttemptLedger, PrxTransportResult,
    SystemOneAnswerBuilder, SystemOneCodec, SystemOneQuestion, SystemOneQuestionAnswer,
    SystemOneQuestionKind, SystemOneUsage, SystemOneWireRequest, SystemOneWireResponse,
    is_valid_system_one_question_id,
};

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{
    ActionEventOutcome, ActionEventV1, ActionRequestV1, ActionResponseV1, CostNormalizationSpec,
    MAX_ACTION_CANDIDATES_WIRE, is_valid_wire_id_token, reject_duplicate_json_keys, sha256_hex,
    validate_action_wire_triplet,
};

/// Single JSONL trajectory step record stored on disk (`§6.1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryJsonlRecord {
    pub project_id: String,
    pub family_id: String,
    pub template_id: String,
    pub snapshot_id: String,
    pub trajectory_id: String,
    pub action_group_id: String,
    pub subdecision_index: u64,
    pub request: ActionRequestV1,
    pub response: ActionResponseV1,
    pub event: ActionEventV1,
    #[serde(default)]
    pub acceptable_action_ids: Vec<String>,
    #[serde(default)]
    pub abstention_target: bool,
    #[serde(default)]
    pub prompt_token_ids: Vec<u32>,
    #[serde(default)]
    pub teacher_answer_token_ids: Vec<u32>,
    #[serde(default)]
    pub post_execution_observation: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuarantineReason {
    MalformedOrDuplicateJsonKey,
    CausalExecutionNotAfterCutoff,
    CausalSuccessorBeforeExecution,
    DualTerminalAndTruncated,
    FutureObservationOrRewardLeakedInInput,
    DuplicateRequestSubdecision,
    DuplicateToolCallId,
    HierarchyOrLineageMismatch,
    InvalidAcceptableActionId,
    WireContractViolation,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantineEntry {
    pub line_number: usize,
    pub line_offset: u64,
    pub byte_len: u32,
    pub trajectory_id: Option<String>,
    pub request_id: Option<String>,
    pub reason: QuarantineReason,
    pub detail: String,
}

/// Explicit quarantine manifest guaranteeing zero silent dropping and zero contamination (`A-N3-01`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantineManifest {
    pub entries: Vec<QuarantineEntry>,
    pub quarantined_trajectories: BTreeSet<String>,
}

/// Task-specific supervision eligibility derived strictly from causal event facts (`§6.1`, `A-N3-01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisionEligibility {
    pub lm_supervised: bool,
    pub choice_supervised: bool,
    pub choice_abstention_only: bool,
    pub successor_supervised: bool,
    pub value_supervised: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryIndexEntry {
    pub entry_ordinal: usize,
    pub line_number: usize,
    pub line_offset: u64,
    pub byte_len: u32,
    pub project_id: String,
    pub family_id: String,
    pub template_id: String,
    pub snapshot_id: String,
    pub trajectory_id: String,
    pub action_group_id: String,
    pub subdecision_index: u64,
    pub candidate_count: u16,
    pub eligibility: SupervisionEligibility,
}

/// Active window memory tracker proving `O(window)` active decoded byte scaling (`V11`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowMemoryAccounting {
    pub max_window_records_cap: usize,
    pub last_window_records: usize,
    pub last_window_decoded_bytes: usize,
    pub peak_window_decoded_bytes: usize,
    pub total_windows_read: u64,
}

/// Disk-backed JSONL trajectory index bound to source `(byte_len, sha256)` (`D05`, `V11`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrajectoryDiskIndex {
    pub source_path: PathBuf,
    pub source_byte_len: u64,
    pub source_sha256: String,
    pub max_candidates_cap: usize,
    pub entries: Vec<TrajectoryIndexEntry>,
    pub quarantine: QuarantineManifest,
    #[serde(skip)]
    pub window_accounting: WindowMemoryAccounting,
}

impl TrajectoryDiskIndex {
    pub fn build_from_jsonl_file(
        source_path: &Path,
        max_candidates_cap: usize,
    ) -> CoreResult<Self> {
        let cap = max_candidates_cap.clamp(1, MAX_ACTION_CANDIDATES_WIRE);
        let file = File::open(source_path)
            .map_err(|e| CoreError::IoError(format!("open {}: {e}", source_path.display())))?;
        let mut reader = BufReader::new(file);
        let mut hasher = Sha256::new();
        let mut offset: u64 = 0;
        let mut line_no: usize = 0;
        let mut staged_entries: Vec<TrajectoryIndexEntry> = Vec::new();
        let mut quarantine = QuarantineManifest::default();
        let mut seen_req_sub: BTreeMap<(String, u64), String> = BTreeMap::new();
        let mut seen_tool_calls: BTreeMap<String, String> = BTreeMap::new();
        let mut raw_buf = Vec::with_capacity(4096);

        loop {
            raw_buf.clear();
            let n = reader
                .read_until(b'\n', &mut raw_buf)
                .map_err(|e| CoreError::IoError(format!("read {}: {e}", source_path.display())))?;
            if n == 0 {
                break;
            }
            line_no += 1;
            let line_offset = offset;
            hasher.update(&raw_buf);
            offset = offset
                .checked_add(n as u64)
                .ok_or(CoreError::InvalidLayout("JSONL byte offset overflow"))?;

            let mut slice_len = raw_buf.len();
            while slice_len > 0 && matches!(raw_buf[slice_len - 1], b'\n' | b'\r') {
                slice_len -= 1;
            }
            let line_bytes = &raw_buf[..slice_len];
            if line_bytes.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let byte_len = u32::try_from(slice_len)
                .map_err(|_| CoreError::ResourceExhausted("JSONL line exceeds 4 GiB"))?;

            let Ok(line_str) = std::str::from_utf8(line_bytes) else {
                quarantine.entries.push(QuarantineEntry {
                    line_number: line_no,
                    line_offset,
                    byte_len,
                    trajectory_id: None,
                    request_id: None,
                    reason: QuarantineReason::MalformedOrDuplicateJsonKey,
                    detail: "invalid UTF-8".into(),
                });
                continue;
            };
            if reject_duplicate_json_keys(line_str).is_err() {
                quarantine.entries.push(QuarantineEntry {
                    line_number: line_no,
                    line_offset,
                    byte_len,
                    trajectory_id: None,
                    request_id: None,
                    reason: QuarantineReason::MalformedOrDuplicateJsonKey,
                    detail: "duplicate JSON key".into(),
                });
                continue;
            }
            let raw_val: Value = match serde_json::from_str(line_str) {
                Ok(v) => v,
                Err(e) => {
                    quarantine.entries.push(QuarantineEntry {
                        line_number: line_no,
                        line_offset,
                        byte_len,
                        trajectory_id: None,
                        request_id: None,
                        reason: QuarantineReason::MalformedOrDuplicateJsonKey,
                        detail: format!("JSON parse error: {e}"),
                    });
                    continue;
                }
            };
            if has_unexpected_future_key_in_request(&raw_val) {
                let (tid, rid) = extract_ids_best_effort(&raw_val);
                if let Some(ref t) = tid {
                    quarantine.quarantined_trajectories.insert(t.clone());
                }
                quarantine.entries.push(QuarantineEntry {
                    line_number: line_no,
                    line_offset,
                    byte_len,
                    trajectory_id: tid,
                    request_id: rid,
                    reason: QuarantineReason::FutureObservationOrRewardLeakedInInput,
                    detail: "future/reward key inside request object".into(),
                });
                continue;
            }
            let rec: TrajectoryJsonlRecord = match serde_json::from_value(raw_val.clone()) {
                Ok(r) => r,
                Err(e) => {
                    let (tid, rid) = extract_ids_best_effort(&raw_val);
                    if let Some(ref t) = tid {
                        quarantine.quarantined_trajectories.insert(t.clone());
                    }
                    quarantine.entries.push(QuarantineEntry {
                        line_number: line_no,
                        line_offset,
                        byte_len,
                        trajectory_id: tid,
                        request_id: rid,
                        reason: QuarantineReason::WireContractViolation,
                        detail: format!("deserialization error: {e}"),
                    });
                    continue;
                }
            };
            if let Err((reason, detail)) =
                reconcile_single_record(&rec, cap, &mut seen_req_sub, &mut seen_tool_calls)
            {
                if matches!(
                    reason,
                    QuarantineReason::DuplicateRequestSubdecision
                        | QuarantineReason::DuplicateToolCallId
                ) {
                    if let Some(prev) =
                        seen_req_sub.get(&(rec.request.request_id.clone(), rec.subdecision_index))
                    {
                        quarantine.quarantined_trajectories.insert(prev.clone());
                    }
                    if let Some(ref tc) = rec.event.tool_call_id
                        && let Some(prev) = seen_tool_calls.get(tc)
                    {
                        quarantine.quarantined_trajectories.insert(prev.clone());
                    }
                }
                quarantine
                    .quarantined_trajectories
                    .insert(rec.trajectory_id.clone());
                quarantine.entries.push(QuarantineEntry {
                    line_number: line_no,
                    line_offset,
                    byte_len,
                    trajectory_id: Some(rec.trajectory_id),
                    request_id: Some(rec.request.request_id),
                    reason,
                    detail,
                });
                continue;
            }

            let eligibility = derive_supervision_eligibility(&rec);
            staged_entries.push(TrajectoryIndexEntry {
                entry_ordinal: 0,
                line_number: line_no,
                line_offset,
                byte_len,
                project_id: rec.project_id,
                family_id: rec.family_id,
                template_id: rec.template_id,
                snapshot_id: rec.snapshot_id,
                trajectory_id: rec.trajectory_id,
                action_group_id: rec.action_group_id,
                subdecision_index: rec.subdecision_index,
                candidate_count: rec.request.candidates.len() as u16,
                eligibility,
            });
        }

        let mut clean_entries = Vec::with_capacity(staged_entries.len());
        for mut entry in staged_entries {
            if quarantine
                .quarantined_trajectories
                .contains(&entry.trajectory_id)
            {
                quarantine.entries.push(QuarantineEntry {
                    line_number: entry.line_number,
                    line_offset: entry.line_offset,
                    byte_len: entry.byte_len,
                    trajectory_id: Some(entry.trajectory_id),
                    request_id: None,
                    reason: QuarantineReason::HierarchyOrLineageMismatch,
                    detail: "sibling step in trajectory was quarantined".into(),
                });
            } else {
                entry.entry_ordinal = clean_entries.len();
                clean_entries.push(entry);
            }
        }
        let source_sha256: String = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        Ok(Self {
            source_path: source_path.to_path_buf(),
            source_byte_len: offset,
            source_sha256,
            max_candidates_cap: cap,
            entries: clean_entries,
            quarantine,
            window_accounting: WindowMemoryAccounting::default(),
        })
    }

    pub fn verify_source_unchanged(&self) -> CoreResult<()> {
        let meta = fs::metadata(&self.source_path)
            .map_err(|e| CoreError::IoError(format!("stat {}: {e}", self.source_path.display())))?;
        if meta.len() != self.source_byte_len {
            return Err(CoreError::ArtifactVerify(
                "trajectory JSONL byte length drifted",
            ));
        }
        let mut f = File::open(&self.source_path)
            .map_err(|e| CoreError::IoError(format!("open {}: {e}", self.source_path.display())))?;
        let mut hasher = Sha256::new();
        let mut buf = [0_u8; 64 * 1024];
        loop {
            let n = f.read(&mut buf).map_err(|e| {
                CoreError::IoError(format!("read {}: {e}", self.source_path.display()))
            })?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let hex: String = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if hex != self.source_sha256 {
            return Err(CoreError::ArtifactVerify(
                "trajectory JSONL SHA-256 drifted",
            ));
        }
        Ok(())
    }

    pub fn save_index_atomic(&self, index_path: &Path) -> CoreResult<()> {
        let payload = serde_json::to_vec_pretty(self)
            .map_err(|_| CoreError::Config("failed to serialize TrajectoryDiskIndex"))?;
        let tmp = index_path.with_extension(format!("tmp.{}", std::process::id()));
        let mut f = File::create(&tmp)
            .map_err(|e| CoreError::IoError(format!("create {}: {e}", tmp.display())))?;
        f.write_all(&payload)
            .and_then(|()| f.sync_all())
            .map_err(|e| CoreError::IoError(format!("write {}: {e}", tmp.display())))?;
        fs::rename(&tmp, index_path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            CoreError::IoError(format!("rename {}: {e}", index_path.display()))
        })
    }

    pub fn load_verified(index_path: &Path) -> CoreResult<Self> {
        let raw = fs::read_to_string(index_path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", index_path.display())))?;
        reject_duplicate_json_keys(&raw)?;
        let idx: Self = serde_json::from_str(&raw)
            .map_err(|_| CoreError::ArtifactCorrupted("malformed TrajectoryDiskIndex JSON"))?;
        idx.verify_source_unchanged()?;
        Ok(idx)
    }

    /// Seeks and decodes ONLY the requested microbatch window (`O(window)` active memory, `V11`).
    pub fn decode_microbatch_window(
        &mut self,
        ordinals: &[usize],
        max_window_records: usize,
    ) -> CoreResult<Vec<TrajectoryJsonlRecord>> {
        if max_window_records == 0 || ordinals.len() > max_window_records {
            return Err(CoreError::ResourceExhausted(
                "window exceeds max_window_records",
            ));
        }
        let meta = fs::metadata(&self.source_path)
            .map_err(|e| CoreError::IoError(format!("stat {}: {e}", self.source_path.display())))?;
        if meta.len() != self.source_byte_len {
            return Err(CoreError::ArtifactVerify(
                "source trajectory file size changed",
            ));
        }
        let mut f = File::open(&self.source_path)
            .map_err(|e| CoreError::IoError(format!("open {}: {e}", self.source_path.display())))?;
        let mut records = Vec::with_capacity(ordinals.len());
        let mut window_bytes: usize = 0;
        for &ord in ordinals {
            let entry = self.entries.get(ord).ok_or(CoreError::InvalidLayout(
                "TrajectoryDiskIndex ordinal out of bounds",
            ))?;
            let end_off = entry
                .line_offset
                .checked_add(u64::from(entry.byte_len))
                .ok_or(CoreError::InvalidLayout("window offset overflow"))?;
            if end_off > self.source_byte_len {
                return Err(CoreError::ArtifactCorrupted(
                    "index entry exceeds source_byte_len",
                ));
            }
            f.seek(SeekFrom::Start(entry.line_offset))
                .map_err(|e| CoreError::IoError(format!("seek {}: {e}", entry.line_offset)))?;
            let mut buf = vec![0_u8; entry.byte_len as usize];
            f.read_exact(&mut buf)
                .map_err(|e| CoreError::IoError(format!("short read: {e}")))?;
            window_bytes = window_bytes.saturating_add(buf.len());
            records.push(
                serde_json::from_slice(&buf)
                    .map_err(|_| CoreError::ArtifactCorrupted("corrupted JSONL window record"))?,
            );
        }
        self.window_accounting.max_window_records_cap = max_window_records;
        self.window_accounting.last_window_records = records.len();
        self.window_accounting.last_window_decoded_bytes = window_bytes;
        self.window_accounting.peak_window_decoded_bytes = self
            .window_accounting
            .peak_window_decoded_bytes
            .max(window_bytes);
        self.window_accounting.total_windows_read += 1;
        Ok(records)
    }
}

fn has_unexpected_future_key_in_request(raw_val: &Value) -> bool {
    raw_val
        .get("request")
        .and_then(Value::as_object)
        .is_some_and(|req_obj| {
            req_obj.keys().any(|k| {
                matches!(
                    k.as_str(),
                    "reward"
                        | "reward_evidence"
                        | "post_observation"
                        | "next_observation"
                        | "successor_ref"
                        | "actual_id"
                )
            })
        })
}

fn extract_ids_best_effort(raw_val: &Value) -> (Option<String>, Option<String>) {
    let tid = raw_val
        .get("trajectory_id")
        .or_else(|| raw_val.get("event").and_then(|e| e.get("trajectory_id")))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let rid = raw_val
        .get("request")
        .and_then(|r| r.get("request_id"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    (tid, rid)
}

fn reconcile_single_record(
    rec: &TrajectoryJsonlRecord,
    max_candidates_cap: usize,
    seen_req_sub: &mut BTreeMap<(String, u64), String>,
    seen_tool_calls: &mut BTreeMap<String, String>,
) -> Result<(), (QuarantineReason, String)> {
    for tok in [
        &rec.project_id,
        &rec.family_id,
        &rec.template_id,
        &rec.snapshot_id,
        &rec.trajectory_id,
        &rec.action_group_id,
    ] {
        if !is_valid_wire_id_token(tok) {
            return Err((
                QuarantineReason::HierarchyOrLineageMismatch,
                "invalid hierarchy ID".into(),
            ));
        }
    }
    if rec.family_id != rec.event.family_id
        || rec.trajectory_id != rec.event.trajectory_id
        || rec.action_group_id != rec.event.action_group_id
        || rec.subdecision_index != rec.event.subdecision_index
    {
        return Err((
            QuarantineReason::HierarchyOrLineageMismatch,
            "hierarchy mismatch vs event".into(),
        ));
    }
    if rec.event.terminal && rec.event.truncated {
        return Err((
            QuarantineReason::DualTerminalAndTruncated,
            "terminal && truncated".into(),
        ));
    }
    if let Some(exec_ev) = rec.event.execution_event {
        if exec_ev <= rec.event.cutoff_event {
            return Err((
                QuarantineReason::CausalExecutionNotAfterCutoff,
                "exec <= cutoff".into(),
            ));
        }
        if rec.event.successor_event.is_some_and(|se| se < exec_ev) {
            return Err((
                QuarantineReason::CausalSuccessorBeforeExecution,
                "successor < exec".into(),
            ));
        }
    }
    let leaked = |needle: &str| {
        !needle.trim().is_empty()
            && (rec.request.observation.contains(needle)
                || rec.request.goal.contains(needle)
                || rec.request.history.iter().any(|h| h.contains(needle)))
    };
    if rec
        .post_execution_observation
        .as_deref()
        .is_some_and(leaked)
        || rec.event.reward_evidence.as_deref().is_some_and(leaked)
    {
        return Err((
            QuarantineReason::FutureObservationOrRewardLeakedInInput,
            "future observation/reward leaked into request".into(),
        ));
    }
    validate_action_wire_triplet(
        &rec.request,
        &rec.response,
        &rec.event,
        None,
        max_candidates_cap,
    )
    .map_err(|e| (QuarantineReason::WireContractViolation, e.to_string()))?;

    let cand_ids: BTreeSet<&str> = rec
        .request
        .candidates
        .iter()
        .map(|c| c.action_id.as_str())
        .collect();
    if rec
        .acceptable_action_ids
        .iter()
        .any(|id| !cand_ids.contains(id.as_str()))
    {
        return Err((
            QuarantineReason::InvalidAcceptableActionId,
            "acceptable ID absent".into(),
        ));
    }
    if seen_req_sub
        .insert(
            (rec.request.request_id.clone(), rec.subdecision_index),
            rec.trajectory_id.clone(),
        )
        .is_some()
    {
        return Err((
            QuarantineReason::DuplicateRequestSubdecision,
            "duplicate request subdecision".into(),
        ));
    }
    if let Some(ref tc) = rec.event.tool_call_id
        && seen_tool_calls
            .insert(tc.clone(), rec.trajectory_id.clone())
            .is_some()
    {
        return Err((
            QuarantineReason::DuplicateToolCallId,
            "duplicate tool_call_id".into(),
        ));
    }
    Ok(())
}

fn derive_supervision_eligibility(rec: &TrajectoryJsonlRecord) -> SupervisionEligibility {
    let k = rec.request.candidates.len();
    let has_pos = !rec.acceptable_action_ids.is_empty();
    let choice_abstention_only = k >= 2 && !has_pos && rec.abstention_target;
    let choice_supervised = k >= 2 && (has_pos || rec.abstention_target);
    let successor_supervised = matches!(
        rec.event.outcome,
        ActionEventOutcome::Success | ActionEventOutcome::Failure
    ) && rec.event.actual_id.is_some()
        && rec.event.execution_event.is_some()
        && rec.event.successor_event.is_some()
        && rec.event.successor_ref.is_some()
        && !rec.event.truncated;
    SupervisionEligibility {
        lm_supervised: !rec.teacher_answer_token_ids.is_empty(),
        choice_supervised,
        choice_abstention_only,
        successor_supervised,
        value_supervised: rec.event.reward.is_some() && !rec.event.truncated,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrajectorySplit {
    Train,
    Val,
    CalibrateBase,
    CalibrateCascade,
    Test,
    BlindTest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupSplitWeights {
    pub train: u32,
    pub val: u32,
    pub calibrate: u32,
    pub test: u32,
    pub blind_test: u32,
}

impl Default for GroupSplitWeights {
    fn default() -> Self {
        Self {
            train: 60,
            val: 10,
            calibrate: 10,
            test: 10,
            blind_test: 10,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupSplitPlan {
    pub component_count: usize,
    pub entry_splits: Vec<TrajectorySplit>,
    pub split_entry_ordinals: BTreeMap<TrajectorySplit, Vec<usize>>,
    pub split_digest: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainOnlyCorpusStats {
    pub train_record_count: usize,
    pub train_observed_max_k: usize,
    pub train_choice_supervised_count: usize,
    pub train_successor_supervised_count: usize,
    pub train_mean_normalized_cost: f64,
    pub train_known_cost_count: usize,
    pub train_vocab_max_token_id: Option<u32>,
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let gp = self.parent[self.parent[x]];
            self.parent[x] = gp;
            x = gp;
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

/// Connected-component group splitting BEFORE augmentation (`§6.1`, `A-N3-02`).
/// Fails closed if `Val` is empty (never borrows `Test` or `BlindTest` for `Val`).
pub fn split_connected_trajectory_groups(
    entries: &[TrajectoryIndexEntry],
    weights: GroupSplitWeights,
    seed: u64,
) -> CoreResult<GroupSplitPlan> {
    if entries.is_empty() || weights.train == 0 || weights.val == 0 {
        return Err(CoreError::Config(
            "GroupSplitPlan requires non-empty entries and positive train & val weights",
        ));
    }
    let n = entries.len();
    let mut dsu = DisjointSet::new(n);
    let mut by_key: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, e) in entries.iter().enumerate() {
        for k in [
            format!("fam::{}", e.family_id),
            format!("pfam::{}::{}", e.project_id, e.family_id),
            format!("tmpl::{}", e.template_id),
            format!("ptmpl::{}::{}", e.project_id, e.template_id),
            format!("snap::{}", e.snapshot_id),
            format!("psnap::{}::{}", e.project_id, e.snapshot_id),
            format!("traj::{}", e.trajectory_id),
        ] {
            if let Some(&prev) = by_key.get(&k) {
                dsu.union(prev, idx);
            } else {
                by_key.insert(k, idx);
            }
        }
    }

    let mut comp_members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for idx in 0..n {
        comp_members.entry(dsu.find(idx)).or_default().push(idx);
    }
    let mut ranked_comps: Vec<(String, Vec<usize>)> = comp_members
        .into_values()
        .map(|members| {
            let f = &entries[members[0]];
            let key = format!(
                "{seed:016x}:{}:{}:{}:{}",
                f.project_id, f.family_id, f.template_id, f.snapshot_id
            );
            (sha256_hex(key.as_bytes()), members)
        })
        .collect();
    ranked_comps.sort_by(|a, b| a.0.cmp(&b.0));

    let component_count = ranked_comps.len();
    if component_count < 2 {
        return Err(CoreError::Config(
            "validation split is empty: need >= 2 disjoint connected components for train and val",
        ));
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum MacroBucket {
        Train,
        Val,
        Calibrate,
        Test,
        BlindTest,
    }

    let mut comp_buckets = Vec::with_capacity(component_count);
    comp_buckets.push(MacroBucket::Val);
    comp_buckets.push(MacroBucket::Train);
    let mut optional_cycle = Vec::new();
    if weights.calibrate > 0 {
        optional_cycle.push(MacroBucket::Calibrate);
    }
    if weights.test > 0 {
        optional_cycle.push(MacroBucket::Test);
    }
    if weights.blind_test > 0 {
        optional_cycle.push(MacroBucket::BlindTest);
    }
    let total_w = u64::from(weights.train)
        + u64::from(weights.val)
        + u64::from(weights.calibrate)
        + u64::from(weights.test)
        + u64::from(weights.blind_test);

    for ci in 2..component_count {
        if ci - 2 < optional_cycle.len() {
            comp_buckets.push(optional_cycle[ci - 2]);
            continue;
        }
        let slot = ((ci as u64).wrapping_mul(37)) % total_w;
        let t_end = u64::from(weights.train);
        let v_end = t_end + u64::from(weights.val);
        let c_end = v_end + u64::from(weights.calibrate);
        let te_end = c_end + u64::from(weights.test);
        comp_buckets.push(if slot < t_end {
            MacroBucket::Train
        } else if slot < v_end {
            MacroBucket::Val
        } else if slot < c_end {
            MacroBucket::Calibrate
        } else if slot < te_end {
            MacroBucket::Test
        } else {
            MacroBucket::BlindTest
        });
    }

    let mut cal_trajs = BTreeSet::new();
    for ((_, members), &b) in ranked_comps.iter().zip(comp_buckets.iter()) {
        if b == MacroBucket::Calibrate {
            for &m in members {
                cal_trajs.insert(entries[m].trajectory_id.clone());
            }
        }
    }
    let cal_map: BTreeMap<String, TrajectorySplit> = cal_trajs
        .into_iter()
        .enumerate()
        .map(|(i, t)| {
            (
                t,
                if i % 2 == 0 {
                    TrajectorySplit::CalibrateBase
                } else {
                    TrajectorySplit::CalibrateCascade
                },
            )
        })
        .collect();

    let mut entry_splits = vec![TrajectorySplit::Train; n];
    let mut split_entry_ordinals: BTreeMap<TrajectorySplit, Vec<usize>> = BTreeMap::new();
    for ((_, members), bucket) in ranked_comps.iter().zip(comp_buckets) {
        for &m in members {
            let sp = match bucket {
                MacroBucket::Train => TrajectorySplit::Train,
                MacroBucket::Val => TrajectorySplit::Val,
                MacroBucket::Test => TrajectorySplit::Test,
                MacroBucket::BlindTest => TrajectorySplit::BlindTest,
                MacroBucket::Calibrate => *cal_map
                    .get(&entries[m].trajectory_id)
                    .unwrap_or(&TrajectorySplit::CalibrateBase),
            };
            entry_splits[m] = sp;
            split_entry_ordinals.entry(sp).or_default().push(m);
        }
    }
    for list in split_entry_ordinals.values_mut() {
        list.sort_unstable();
    }
    if split_entry_ordinals
        .get(&TrajectorySplit::Val)
        .is_none_or(Vec::is_empty)
    {
        return Err(CoreError::Config(
            "validation split is empty; borrowing test for val forbidden",
        ));
    }
    verify_zero_cross_split_leakage(entries, &entry_splits)?;

    let mut summary = String::with_capacity(n * 8);
    for (i, sp) in entry_splits.iter().enumerate() {
        use std::fmt::Write as _;
        let _ = write!(summary, "{i}:{sp:?};");
    }
    Ok(GroupSplitPlan {
        component_count,
        entry_splits,
        split_entry_ordinals,
        split_digest: sha256_hex(summary.as_bytes()),
    })
}

fn verify_zero_cross_split_leakage(
    entries: &[TrajectoryIndexEntry],
    entry_splits: &[TrajectorySplit],
) -> CoreResult<()> {
    let macro_tag = |sp: TrajectorySplit| -> u8 {
        match sp {
            TrajectorySplit::Train => 0,
            TrajectorySplit::Val => 1,
            TrajectorySplit::CalibrateBase | TrajectorySplit::CalibrateCascade => 2,
            TrajectorySplit::Test => 3,
            TrajectorySplit::BlindTest => 4,
        }
    };
    let mut group_owners: BTreeMap<String, u8> = BTreeMap::new();
    let mut traj_owners: BTreeMap<&str, TrajectorySplit> = BTreeMap::new();
    for (e, &sp) in entries.iter().zip(entry_splits.iter()) {
        let mtag = macro_tag(sp);
        for key in [
            format!("fam::{}", e.family_id),
            format!("tmpl::{}", e.template_id),
            format!("snap::{}", e.snapshot_id),
        ] {
            if let Some(&prev) = group_owners.get(&key) {
                if prev != mtag {
                    return Err(CoreError::ArtifactVerify(
                        "HOLDOUT_EXPOSED: group leaked across splits",
                    ));
                }
            } else {
                group_owners.insert(key, mtag);
            }
        }
        if let Some(&prev_sp) = traj_owners.get(e.trajectory_id.as_str()) {
            if prev_sp != sp {
                return Err(CoreError::ArtifactVerify(
                    "trajectory_id split across multiple splits",
                ));
            }
        } else {
            traj_owners.insert(e.trajectory_id.as_str(), sp);
        }
    }
    Ok(())
}

pub fn compute_train_only_corpus_stats(
    index: &mut TrajectoryDiskIndex,
    split_plan: &GroupSplitPlan,
    cost_spec: &CostNormalizationSpec,
    window_size: usize,
) -> CoreResult<TrainOnlyCorpusStats> {
    cost_spec.validate()?;
    let win = window_size.max(1);
    let train_ordinals = split_plan
        .split_entry_ordinals
        .get(&TrajectorySplit::Train)
        .cloned()
        .unwrap_or_default();
    if train_ordinals.is_empty() {
        return Err(CoreError::Config("Train split contains zero records"));
    }
    let mut max_k = 0_usize;
    let mut choice_cnt = 0_usize;
    let mut succ_cnt = 0_usize;
    let mut cost_sum = 0.0_f64;
    let mut cost_cnt = 0_usize;
    let mut max_tok: Option<u32> = None;

    for chunk in train_ordinals.chunks(win) {
        let recs = index.decode_microbatch_window(chunk, win)?;
        for (&ord, rec) in chunk.iter().zip(recs.iter()) {
            let entry = &index.entries[ord];
            max_k = max_k.max(rec.request.candidates.len());
            choice_cnt += usize::from(entry.eligibility.choice_supervised);
            succ_cnt += usize::from(entry.eligibility.successor_supervised);
            for c in &rec.request.candidates {
                if let Some(ms) = c.cost_estimate_ms {
                    cost_sum += cost_spec.normalize_estimate_ms(ms)?;
                    cost_cnt += 1;
                }
            }
            for &t in rec
                .prompt_token_ids
                .iter()
                .chain(rec.teacher_answer_token_ids.iter())
            {
                max_tok = Some(max_tok.map_or(t, |cur| cur.max(t)));
            }
        }
    }
    Ok(TrainOnlyCorpusStats {
        train_record_count: train_ordinals.len(),
        train_observed_max_k: max_k,
        train_choice_supervised_count: choice_cnt,
        train_successor_supervised_count: succ_cnt,
        train_mean_normalized_cost: if cost_cnt > 0 {
            cost_sum / (cost_cnt as f64)
        } else {
            0.0
        },
        train_known_cost_count: cost_cnt,
        train_vocab_max_token_id: max_tok,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PadMaskedSlot {
    pub rank: usize,
    pub local_slot: usize,
    pub sample_ordinal: Option<usize>,
    pub valid_mask: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedPadMaskedWindow {
    pub candidate_step: u64,
    pub candidate_offset: usize,
    pub candidate_rng_state: u64,
    pub per_rank_slots: Vec<Vec<PadMaskedSlot>>,
    pub real_sample_count: usize,
}

/// Deterministic, transactional multi-rank `PadMasked` cursor (`V02`, `V09`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PadMaskedBatchCursor {
    pub sample_ordinals: Vec<usize>,
    pub world_size: usize,
    pub microbatch_per_rank: usize,
    pub committed_step: u64,
    pub committed_offset: usize,
    pub committed_rng_state: u64,
}

impl PadMaskedBatchCursor {
    pub fn try_new(
        sample_ordinals: Vec<usize>,
        world_size: usize,
        microbatch_per_rank: usize,
        seed: u64,
    ) -> CoreResult<Self> {
        if sample_ordinals.is_empty() || world_size == 0 || microbatch_per_rank == 0 {
            return Err(CoreError::Config("invalid PadMaskedBatchCursor parameters"));
        }
        Ok(Self {
            sample_ordinals,
            world_size,
            microbatch_per_rank,
            committed_step: 0,
            committed_offset: 0,
            committed_rng_state: seed ^ 0x9E37_79B9_7F4A_7C15,
        })
    }

    #[must_use]
    pub fn is_epoch_exhausted(&self) -> bool {
        self.committed_offset >= self.sample_ordinals.len()
    }

    pub fn stage_next_window(&self) -> CoreResult<Option<StagedPadMaskedWindow>> {
        if self.is_epoch_exhausted() {
            return Ok(None);
        }
        let global_width = self
            .world_size
            .checked_mul(self.microbatch_per_rank)
            .ok_or(CoreError::InvalidLayout("global batch width overflow"))?;
        let take_real = (self.sample_ordinals.len() - self.committed_offset).min(global_width);
        let mut per_rank_slots =
            vec![Vec::with_capacity(self.microbatch_per_rank); self.world_size];
        for g in 0..global_width {
            let rank = g % self.world_size;
            let local_slot = g / self.world_size;
            let (sample_ordinal, valid_mask) = if g < take_real {
                (Some(self.sample_ordinals[self.committed_offset + g]), true)
            } else {
                (None, false)
            };
            per_rank_slots[rank].push(PadMaskedSlot {
                rank,
                local_slot,
                sample_ordinal,
                valid_mask,
            });
        }
        let next_rng = self
            .committed_rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        Ok(Some(StagedPadMaskedWindow {
            candidate_step: self.committed_step + 1,
            candidate_offset: self.committed_offset + take_real,
            candidate_rng_state: next_rng,
            per_rank_slots,
            real_sample_count: take_real,
        }))
    }

    pub fn commit_staged_window(
        &mut self,
        staged: &StagedPadMaskedWindow,
        window_had_valid_supervision: bool,
    ) -> CoreResult<bool> {
        if staged.candidate_step != self.committed_step + 1 {
            return Err(CoreError::Config(
                "staged step mismatch in PadMaskedBatchCursor",
            ));
        }
        if !window_had_valid_supervision {
            return Ok(false);
        }
        self.committed_step = staged.candidate_step;
        self.committed_offset = staged.candidate_offset;
        self.committed_rng_state = staged.candidate_rng_state;
        Ok(true)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PaddedParamShard {
    pub rank: usize,
    pub shard_width: usize,
    pub values: Vec<f32>,
    pub valid_mask: Vec<bool>,
}

pub fn shard_parameter_pad_masked(
    values: &[f32],
    world_size: usize,
) -> CoreResult<Vec<PaddedParamShard>> {
    if values.is_empty() || world_size == 0 {
        return Err(CoreError::InvalidLayout(
            "invalid shard_parameter_pad_masked arguments",
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault("non-finite parameter value"));
    }
    let shard_width = values.len().div_ceil(world_size);
    let mut shards = Vec::with_capacity(world_size);
    for rank in 0..world_size {
        let start = rank * shard_width;
        let mut s_vals = vec![0.0_f32; shard_width];
        let mut s_mask = vec![false; shard_width];
        for i in 0..shard_width {
            if start + i < values.len() {
                s_vals[i] = values[start + i];
                s_mask[i] = true;
            }
        }
        shards.push(PaddedParamShard {
            rank,
            shard_width,
            values: s_vals,
            valid_mask: s_mask,
        });
    }
    Ok(shards)
}

pub fn reduce_sum_and_norm_padded_shards(
    per_rank_grad_shards: &[Vec<PaddedParamShard>],
) -> CoreResult<(Vec<f32>, f64)> {
    if per_rank_grad_shards.is_empty() {
        return Err(CoreError::InvalidLayout("empty per_rank_grad_shards"));
    }
    let world_size = per_rank_grad_shards.len();
    if per_rank_grad_shards[0].len() != world_size {
        return Err(CoreError::InvalidLayout(
            "shard count must equal world_size",
        ));
    }
    let shard_width = per_rank_grad_shards[0][0].shard_width;
    for r in per_rank_grad_shards {
        if r.len() != world_size {
            return Err(CoreError::InvalidLayout(
                "mismatched shard count across ranks",
            ));
        }
        for sh in r {
            if sh.values.len() != shard_width
                || sh.valid_mask.len() != shard_width
                || sh.values.iter().any(|v| !v.is_finite())
            {
                return Err(CoreError::NumericalFault(
                    "non-finite or malformed rank shard",
                ));
            }
        }
    }
    let mut reduced = Vec::new();
    let mut norm_sq = 0.0_f64;
    for s_idx in 0..world_size {
        for i in 0..shard_width {
            let valid = per_rank_grad_shards[0][s_idx].valid_mask[i];
            if !valid {
                continue;
            }
            let mut sum_f32 = 0.0_f32;
            for r in per_rank_grad_shards {
                if r[s_idx].valid_mask[i] != valid {
                    return Err(CoreError::InvalidLayout(
                        "inconsistent valid_mask across ranks",
                    ));
                }
                sum_f32 += r[s_idx].values[i];
            }
            if !sum_f32.is_finite() {
                return Err(CoreError::NumericalFault(
                    "post-reduction FP32 overflow rejected jointly",
                ));
            }
            let v64 = f64::from(sum_f32);
            norm_sq += v64 * v64;
            reduced.push(sum_f32);
        }
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() {
        return Err(CoreError::NumericalFault("non-finite reduced norm"));
    }
    Ok((reduced, norm))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};
    use tensvode_model_ir::{
        ActionBackendUsed, ActionCandidateKind, ActionCandidateV1, ActionDecisionStatus,
        ActionEventSource, ActionRequestMode, ActionScoreRowV1, TV_ACTION_EVENT_SCHEMA_V1,
        TV_ACTION_REQUEST_SCHEMA_V1, TV_ACTION_RESPONSE_SCHEMA_V1,
    };

    fn tmp_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!(
            "tv_traj_{tag}_{}_{nanos}.jsonl",
            std::process::id()
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn make_rec(
        fam: &str,
        tmpl: &str,
        snap: &str,
        traj: &str,
        req_id: &str,
        tc_id: Option<&str>,
        k: usize,
        terminal: bool,
        with_succ: bool,
    ) -> TrajectoryJsonlRecord {
        let candidates: Vec<ActionCandidateV1> = (0..k)
            .map(|i| ActionCandidateV1 {
                action_id: format!("act_{i}"),
                operation: "read_log".into(),
                description: format!("Read job {i}"),
                object_ref: format!("job-{i}"),
                args_digest: format!("{:064x}", i + 1),
                kind: ActionCandidateKind::Bound,
                cost_estimate_ms: Some(40 + (i as u64) * 10),
            })
            .collect();
        let mut req = ActionRequestV1 {
            schema: TV_ACTION_REQUEST_SCHEMA_V1.into(),
            request_id: req_id.into(),
            question_id: "next_action".into(),
            step_id: "s1".into(),
            revision: 1,
            catalog_generation: "cat-1".into(),
            policy_version: "r2".into(),
            profile_digest: "4".repeat(64),
            expected_release: "rel-r2".into(),
            mode: ActionRequestMode::Propose,
            domain: "ci".into(),
            goal: "Diagnose failed job".into(),
            observation: "Job 0 failed".into(),
            history: vec![],
            budget_ms: 500,
            candidates,
            request_digest: String::new(),
        };
        req.request_digest = req.compute_digest().unwrap();
        let rem = if k > 1 { 0.3 / ((k - 1) as f64) } else { 0.0 };
        let scores: Vec<ActionScoreRowV1> = (0..k)
            .map(|i| ActionScoreRowV1 {
                action_id: format!("act_{i}"),
                rank_score: if i == 0 { 2.0 } else { 1.0 - (i as f64) * 0.01 },
                choice_prob: Some(if k == 1 {
                    1.0
                } else if i == 0 {
                    0.7
                } else {
                    rem
                }),
            })
            .collect();
        let selected_id = (k >= 2).then(|| "act_0".to_string());
        let resp = ActionResponseV1 {
            schema: TV_ACTION_RESPONSE_SCHEMA_V1.into(),
            request_id: req.request_id.clone(),
            question_id: req.question_id.clone(),
            step_id: req.step_id.clone(),
            revision: 1,
            catalog_generation: "cat-1".into(),
            policy_version: "r2".into(),
            profile_digest: "4".repeat(64),
            expected_release: "rel-r2".into(),
            request_digest: req.request_digest.clone(),
            generation_id: 1,
            executed_release: "rel-r2".into(),
            backend: if k == 0 {
                ActionBackendUsed::None
            } else {
                ActionBackendUsed::Direct
            },
            status: if k == 0 {
                ActionDecisionStatus::NeedsCandidates
            } else if k == 1 {
                ActionDecisionStatus::Abstain
            } else {
                ActionDecisionStatus::Selected
            },
            reason: "ok".into(),
            selected_id: selected_id.clone(),
            scores,
            p_correct: (k >= 2).then_some(0.8),
            calibrator_digest: (k >= 2).then(|| "c".repeat(64)),
            fallback_reason: None,
        };
        let exec = k >= 2 && tc_id.is_some();
        let evt = ActionEventV1 {
            schema: TV_ACTION_EVENT_SCHEMA_V1.into(),
            request_id: req.request_id.clone(),
            step_id: "s1".into(),
            request_digest: req.request_digest.clone(),
            family_id: fam.into(),
            trajectory_id: traj.into(),
            action_group_id: "grp-1".into(),
            subdecision_index: 0,
            tool_call_id: exec.then(|| tc_id.unwrap().to_string()),
            actual_id: exec.then(|| selected_id.unwrap()),
            outcome: if exec {
                ActionEventOutcome::Success
            } else {
                ActionEventOutcome::Declined
            },
            source: ActionEventSource::Greedy,
            behavior_logp: None,
            policy_digest: None,
            cutoff_event: 10,
            execution_event: exec.then_some(11),
            successor_event: (exec && with_succ).then_some(12),
            successor_ref: (exec && with_succ).then(|| "obs_next".into()),
            elapsed_ms: exec.then_some(35),
            terminal,
            truncated: false,
            reward: terminal.then_some(1.0),
            reward_evidence: terminal.then(|| "e".repeat(64)),
        };
        TrajectoryJsonlRecord {
            project_id: "proj-ci".into(),
            family_id: fam.into(),
            template_id: tmpl.into(),
            snapshot_id: snap.into(),
            trajectory_id: traj.into(),
            action_group_id: "grp-1".into(),
            subdecision_index: 0,
            request: req,
            response: resp,
            event: evt,
            acceptable_action_ids: if k >= 2 { vec!["act_0".into()] } else { vec![] },
            abstention_target: false,
            prompt_token_ids: vec![11, 12],
            teacher_answer_token_ids: vec![21],
            post_execution_observation: Some("UNIQUE_FUTURE_OBS_991".into()),
        }
    }

    #[test]
    fn a_n3_01_a_n3_02_and_v11_disk_index_quarantine_group_split_and_window_ram() {
        let path = tmp_path("reconcile");
        let mut lines = Vec::new();
        for fi in 0..6 {
            let term = fi == 5;
            let r1 = make_rec(
                &format!("fam-{fi:03}"),
                &format!("tmpl-{fi:03}"),
                &format!("snap-{fi:03}"),
                &format!("traj-{fi:03}-a"),
                &format!("req-{fi:03}-a"),
                Some(&format!("tc-{fi:03}-a")),
                3,
                term,
                !term,
            );
            let r2 = make_rec(
                &format!("fam-{fi:03}"),
                &format!("tmpl-{fi:03}"),
                &format!("snap-{fi:03}"),
                &format!("traj-{fi:03}-b"),
                &format!("req-{fi:03}-b"),
                Some(&format!("tc-{fi:03}-b")),
                3,
                false,
                true,
            );
            lines.push(serde_json::to_string(&r1).unwrap());
            lines.push(serde_json::to_string(&r2).unwrap());
        }

        // Causal violations -> quarantined with 0 contamination!
        let mut bad1 = make_rec(
            "fam-b1",
            "tmpl-b1",
            "snap-b1",
            "traj-b1",
            "req-b1",
            Some("tc-b1"),
            2,
            false,
            true,
        );
        bad1.event.execution_event = Some(10);
        lines.push(serde_json::to_string(&bad1).unwrap());

        let mut bad2 = make_rec(
            "fam-b2",
            "tmpl-b2",
            "snap-b2",
            "traj-b2",
            "req-b2",
            Some("tc-b2"),
            2,
            true,
            false,
        );
        bad2.event.truncated = true;
        lines.push(serde_json::to_string(&bad2).unwrap());

        let mut bad3 = make_rec(
            "fam-b3",
            "tmpl-b3",
            "snap-b3",
            "traj-b3",
            "req-b3",
            Some("tc-b3"),
            2,
            false,
            true,
        );
        bad3.request.observation = "Leaked UNIQUE_FUTURE_OBS_991".into();
        bad3.request.request_digest = bad3.request.compute_digest().unwrap();
        bad3.response.request_digest = bad3.request.request_digest.clone();
        bad3.event.request_digest = bad3.request.request_digest.clone();
        lines.push(serde_json::to_string(&bad3).unwrap());

        fs::write(&path, lines.join("\n") + "\n").unwrap();
        let mut idx = TrajectoryDiskIndex::build_from_jsonl_file(&path, 32).unwrap();
        assert_eq!(idx.entries.len(), 12);
        assert_eq!(idx.quarantine.entries.len(), 3);

        // Legal terminal step participates in choice supervision, NOT successor supervision (`A-N3-01`)
        let term_e = idx
            .entries
            .iter()
            .find(|e| e.trajectory_id == "traj-005-a")
            .unwrap();
        assert!(term_e.eligibility.choice_supervised && !term_e.eligibility.successor_supervised);

        let plan =
            split_connected_trajectory_groups(&idx.entries, GroupSplitWeights::default(), 2026)
                .unwrap();
        assert!(!plan.split_entry_ordinals[&TrajectorySplit::Val].is_empty());
        assert!(
            plan.split_entry_ordinals
                .contains_key(&TrajectorySplit::CalibrateBase)
        );
        assert!(
            plan.split_entry_ordinals
                .contains_key(&TrajectorySplit::CalibrateCascade)
        );
        assert!(
            split_connected_trajectory_groups(
                &idx.entries[..2],
                GroupSplitWeights::default(),
                2026
            )
            .is_err()
        );

        let stats_before =
            compute_train_only_corpus_stats(&mut idx, &plan, &CostNormalizationSpec::default(), 2)
                .unwrap();

        // V11: Compare 1x (6 uniform records) vs 10x (60 uniform records) with window = 2 -> active window RAM is O(window)!
        let (p1, p10) = (tmp_path("v11_1x"), tmp_path("v11_10x"));
        let build_n = |n: usize| -> String {
            (0..n)
                .map(|i| {
                    serde_json::to_string(&make_rec(
                        &format!("fam-{i:04}"),
                        &format!("tmpl-{i:04}"),
                        &format!("snap-{i:04}"),
                        &format!("traj-{i:04}"),
                        &format!("req-{i:04}"),
                        Some(&format!("tc-{i:04}")),
                        3,
                        false,
                        true,
                    ))
                    .unwrap()
                })
                .collect::<Vec<_>>()
                .join("\n")
                + "\n"
        };
        fs::write(&p1, build_n(6)).unwrap();
        fs::write(&p10, build_n(60)).unwrap();
        let mut i1 = TrajectoryDiskIndex::build_from_jsonl_file(&p1, 32).unwrap();
        let mut i10 = TrajectoryDiskIndex::build_from_jsonl_file(&p10, 32).unwrap();
        assert_eq!(i10.source_byte_len, 10 * i1.source_byte_len);
        for c in (0..6_usize).collect::<Vec<_>>().chunks(2) {
            let _ = i1.decode_microbatch_window(c, 2).unwrap();
        }
        for c in (0..60_usize).collect::<Vec<_>>().chunks(2) {
            let _ = i10.decode_microbatch_window(c, 2).unwrap();
        }
        assert_eq!(
            i10.window_accounting.peak_window_decoded_bytes,
            i1.window_accounting.peak_window_decoded_bytes
        );

        // A-N3-02: Modifying Test split K from 3 to 19 leaves TrainOnlyCorpusStats 100% unchanged!
        let test_traj = idx.entries[plan.split_entry_ordinals[&TrajectorySplit::Test][0]]
            .trajectory_id
            .clone();
        let mod_lines: Vec<String> = lines[..12]
            .iter()
            .map(|raw| {
                let r: TrajectoryJsonlRecord = serde_json::from_str(raw).unwrap();
                if r.trajectory_id == test_traj {
                    serde_json::to_string(&make_rec(
                        &r.family_id,
                        &r.template_id,
                        &r.snapshot_id,
                        &r.trajectory_id,
                        &r.request.request_id,
                        r.event.tool_call_id.as_deref(),
                        19,
                        r.event.terminal,
                        r.event.successor_ref.is_some(),
                    ))
                    .unwrap()
                } else {
                    raw.clone()
                }
            })
            .collect();
        let p_mod = tmp_path("mod_test_k");
        fs::write(&p_mod, mod_lines.join("\n") + "\n").unwrap();
        let mut idx_mod = TrajectoryDiskIndex::build_from_jsonl_file(&p_mod, 32).unwrap();
        let plan_mod =
            split_connected_trajectory_groups(&idx_mod.entries, GroupSplitWeights::default(), 2026)
                .unwrap();
        let stats_after = compute_train_only_corpus_stats(
            &mut idx_mod,
            &plan_mod,
            &CostNormalizationSpec::default(),
            2,
        )
        .unwrap();
        assert_eq!(stats_before, stats_after);

        for f in [&path, &p1, &p10, &p_mod] {
            let _ = fs::remove_file(f);
        }
    }

    #[test]
    fn v09_and_v02_pad_masked_cursor_and_param_shards() {
        let mut cursor = PadMaskedBatchCursor::try_new(vec![10, 11, 12, 13, 14], 2, 2, 99).unwrap();
        let w_empty = cursor.stage_next_window().unwrap().unwrap();
        let snap = cursor.clone();
        assert!(!cursor.commit_staged_window(&w_empty, false).unwrap());
        assert_eq!(cursor, snap);

        let mut visited = Vec::new();
        let mut pads = 0_usize;
        while let Some(win) = cursor.stage_next_window().unwrap() {
            for r_slots in &win.per_rank_slots {
                for s in r_slots {
                    if s.valid_mask {
                        visited.push(s.sample_ordinal.unwrap());
                    } else {
                        pads += 1;
                    }
                }
            }
            assert!(cursor.commit_staged_window(&win, true).unwrap());
        }
        visited.sort_unstable();
        assert_eq!(visited, vec![10, 11, 12, 13, 14]);
        assert_eq!(pads, 3);

        let p = [1.0_f32, 2.0, 2.0, 4.0, 0.0];
        let mut r0 = shard_parameter_pad_masked(&p, 2).unwrap();
        r0[1].values[2] = 9999.0;
        let mut r1 = shard_parameter_pad_masked(&[0.0_f32; 5], 2).unwrap();
        r1[1].values[2] = 9999.0;
        let (red, norm) = reduce_sum_and_norm_padded_shards(&[r0, r1]).unwrap();
        assert_eq!(red, p);
        assert!((norm - 5.0).abs() < 1e-9);

        let big = [f32::MAX * 0.75; 5];
        assert!(
            reduce_sum_and_norm_padded_shards(&[
                shard_parameter_pad_masked(&big, 2).unwrap(),
                shard_parameter_pad_masked(&big, 2).unwrap()
            ])
            .is_err()
        );
    }
}

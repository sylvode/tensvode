//! TV-03 / J2 PRX multi-turn trajectory ingestion, schema/role/tool-call validation,
//! duplicate & cross-split group leakage quarantine/rejection, and manifest digest verification.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_manifest::sha2::{hex_lower, sha256};

use crate::rsi_json::{RsiJson, parse_json};

pub const PRX_TRAJECTORY_SCHEMA_V1: &str = "prx-trajectory-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrajectoryRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrajectoryToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrajectoryMessage {
    pub role: TrajectoryRole,
    pub content: String,
    pub tool_calls: Vec<TrajectoryToolCall>,
    pub tool_call_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrxTrajectorySample {
    pub schema_version: String,
    pub sample_id: String,
    pub rollout_id: Option<String>,
    pub root_task: Option<String>,
    pub snapshot_id: Option<String>,
    pub repo_commit: Option<String>,
    pub patch_digest: Option<String>,
    pub content_sha256: String,
    pub task_family: String,
    pub group_id: String,
    pub split: String,
    pub messages: Vec<TrajectoryMessage>,
}

impl PrxTrajectorySample {
    /// Canonical join key linking a trajectory sample to a `tv-evidence-v1` `rollout_id`.
    #[must_use]
    pub fn rollout_join_key(&self) -> &str {
        self.rollout_id.as_deref().unwrap_or(&self.sample_id)
    }
}

fn compute_messages_content_sha256(messages: &[TrajectoryMessage]) -> String {
    let mut payload = Vec::new();
    for m in messages {
        let role_tag = match m.role {
            TrajectoryRole::System => b"sys:" as &[u8],
            TrajectoryRole::User => b"usr:",
            TrajectoryRole::Assistant => b"ast:",
            TrajectoryRole::Tool => b"tol:",
        };
        payload.extend_from_slice(role_tag);
        payload.extend_from_slice(m.content.as_bytes());
        payload.push(0x1f);
        for tc in &m.tool_calls {
            payload.extend_from_slice(tc.id.as_bytes());
            payload.push(b':');
            payload.extend_from_slice(tc.name.as_bytes());
            payload.push(b':');
            payload.extend_from_slice(tc.arguments.as_bytes());
            payload.push(0x1e);
        }
        if let Some(tid) = &m.tool_call_id {
            payload.extend_from_slice(tid.as_bytes());
        }
        payload.push(0x0a);
    }
    hex_lower(&sha256(&payload))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordIssue {
    pub line_number: usize,
    pub sample_id: Option<String>,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub struct PrxIngestReport {
    pub dataset_sha256: String,
    pub total_input: usize,
    pub accepted: Vec<PrxTrajectorySample>,
    pub quarantined: Vec<RecordIssue>,
    pub rejected: Vec<RecordIssue>,
    pub cross_split_overlap_groups: Vec<String>,
}

impl PrxIngestReport {
    #[must_use]
    pub fn reason_counts(&self) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for issue in self.quarantined.iter().chain(self.rejected.iter()) {
            *counts.entry(issue.reason.clone()).or_insert(0) += 1;
        }
        counts
    }

    #[must_use]
    pub fn summary_line(&self, dataset_path: &str) -> String {
        let reasons: Vec<String> = self
            .reason_counts()
            .into_iter()
            .map(|(k, v)| format!("{k}:{v}"))
            .collect();
        let reason_str = if reasons.is_empty() {
            "none".to_string()
        } else {
            reasons.join(",")
        };
        format!(
            "tv-train ingest: dataset={dataset_path} total={} accepted={} quarantined={} rejected={} dataset_sha256={} reasons={reason_str}",
            self.total_input,
            self.accepted.len(),
            self.quarantined.len(),
            self.rejected.len(),
            self.dataset_sha256,
        )
    }

    /// Enforces J2 training gate: no cross-split group leakage and at least 1 accepted sample.
    pub fn require_trainable(&self) -> CoreResult<()> {
        if !self.cross_split_overlap_groups.is_empty() {
            return Err(CoreError::Config(
                "cross-split group_id leakage detected; refusing to start training",
            ));
        }
        if self.accepted.is_empty() {
            return Err(CoreError::Config(
                "zero accepted training samples after validation; refusing to start training",
            ));
        }
        Ok(())
    }
}

/// Optional J2 manifest file verifying `schema_version`, expected `split`, and `dataset_sha256`.
pub fn verify_dataset_manifest(
    manifest_path: &Path,
    actual_dataset_sha256: &str,
    expected_training_only: bool,
) -> CoreResult<()> {
    let raw = std::fs::read_to_string(manifest_path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read dataset manifest {}: {e}",
            manifest_path.display()
        ))
    })?;
    let val = parse_json(&raw)?;
    let schema = val
        .get("schema_version")
        .or_else(|| val.get("schema"))
        .and_then(RsiJson::as_str)
        .ok_or(CoreError::Config("manifest missing schema_version"))?;
    if schema != PRX_TRAJECTORY_SCHEMA_V1 {
        return Err(CoreError::Config("manifest has unknown schema_version"));
    }
    let expected_sha = val
        .get("dataset_sha256")
        .or_else(|| val.get("sha256_hex"))
        .and_then(RsiJson::as_str)
        .ok_or(CoreError::Config("manifest missing dataset_sha256"))?;
    if expected_sha != actual_dataset_sha256 {
        return Err(CoreError::ArtifactCorrupted(
            "manifest dataset_sha256 mismatch against JSONL file",
        ));
    }
    if expected_training_only {
        if let Some(split) = val.get("split").and_then(RsiJson::as_str) {
            if !is_training_split(split) {
                return Err(CoreError::Config(
                    "manifest split is not an approved dev/train split",
                ));
            }
        }
    }
    Ok(())
}

/// Parses and validates a PRX multi-turn trajectory JSONL stream under J2 rules.
///
/// Guarantees `report.total_input == report.accepted.len() + report.quarantined.len() + report.rejected.len()`.
pub fn ingest_prx_trajectory_jsonl(
    raw: &str,
    manifest_path: Option<&Path>,
    training_only: bool,
) -> CoreResult<PrxIngestReport> {
    let dataset_sha256 = hex_lower(&sha256(raw.as_bytes()));
    if let Some(mp) = manifest_path {
        verify_dataset_manifest(mp, &dataset_sha256, training_only)?;
    }

    let mut total_input = 0_usize;
    let mut seen_ids = BTreeSet::new();
    let mut train_groups = BTreeSet::new();
    let mut eval_groups = BTreeSet::new();
    let mut provisional: Vec<(usize, PrxTrajectorySample)> = Vec::new();
    let mut quarantined = Vec::new();
    let mut rejected = Vec::new();

    for (idx, raw_line) in raw.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        total_input += 1;

        let parsed = match parse_json(trimmed) {
            Ok(v) => v,
            Err(_) => {
                quarantined.push(RecordIssue {
                    line_number: line_no,
                    sample_id: None,
                    reason: "malformed_json".to_string(),
                });
                continue;
            }
        };

        // Support live `RealtimeTrajectoryTap` events (`schema: "prx-trajectory-v1"` + `rt_session_id` + `event_kind`).
        if parsed.get("schema_version").is_none()
            && parsed.get("schema").and_then(RsiJson::as_str) == Some(PRX_TRAJECTORY_SCHEMA_V1)
            && let Some(rt_sid) = parsed
                .get("rt_session_id")
                .and_then(RsiJson::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            && let Some(event_kind) = parsed
                .get("event_kind")
                .and_then(RsiJson::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            let turn_idx = parsed
                .get("turn_index")
                .and_then(RsiJson::as_f64)
                .map_or(0_u64, |v| v as u64);
            let ts_us = parsed
                .get("ts_us")
                .and_then(RsiJson::as_f64)
                .map_or(0_u64, |v| v as u64);
            let tok_cnt = parsed
                .get("token_count")
                .and_then(RsiJson::as_f64)
                .map_or(0_u64, |v| v as u64);
            let summary = parsed
                .get("summary_redacted")
                .and_then(RsiJson::as_str)
                .unwrap_or("");
            let sid = format!("{rt_sid}:t{turn_idx}:{event_kind}:{ts_us}");
            if !seen_ids.insert(sid.clone()) {
                quarantined.push(RecordIssue {
                    line_number: line_no,
                    sample_id: Some(sid),
                    reason: "duplicate_sample_id".to_string(),
                });
                continue;
            }
            let rt_split = parsed
                .get("split")
                .and_then(RsiJson::as_str)
                .unwrap_or("train");
            if !is_training_split(rt_split) {
                rejected.push(RecordIssue {
                    line_number: line_no,
                    sample_id: Some(sid),
                    reason: "disallowed_split_for_training".to_string(),
                });
                continue;
            }
            train_groups.insert(rt_sid.to_string());
            let messages = vec![
                TrajectoryMessage {
                    role: TrajectoryRole::User,
                    content: if summary.is_empty() {
                        format!("[realtime:{event_kind}]")
                    } else {
                        summary.to_string()
                    },
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                TrajectoryMessage {
                    role: TrajectoryRole::Assistant,
                    content: format!("realtime_event={event_kind} token_count={tok_cnt}"),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
            ];
            let content_sha256 = compute_messages_content_sha256(&messages);
            provisional.push((
                line_no,
                PrxTrajectorySample {
                    schema_version: PRX_TRAJECTORY_SCHEMA_V1.to_string(),
                    sample_id: sid,
                    rollout_id: Some(format!("{rt_sid}:t{turn_idx}")),
                    root_task: Some(format!("realtime_{event_kind}")),
                    snapshot_id: None,
                    repo_commit: None,
                    patch_digest: None,
                    content_sha256,
                    task_family: format!("realtime_{event_kind}"),
                    group_id: rt_sid.to_string(),
                    split: rt_split.to_string(),
                    messages,
                },
            ));
            continue;
        }

        let sample_id = parsed
            .get("sample_id")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let schema = parsed
            .get("schema_version")
            .and_then(RsiJson::as_str)
            .unwrap_or("");
        if schema != PRX_TRAJECTORY_SCHEMA_V1 {
            rejected.push(RecordIssue {
                line_number: line_no,
                sample_id,
                reason: "unknown_schema_version".to_string(),
            });
            continue;
        }

        let Some(sid) = sample_id else {
            quarantined.push(RecordIssue {
                line_number: line_no,
                sample_id: None,
                reason: "missing_sample_id".to_string(),
            });
            continue;
        };
        if !seen_ids.insert(sid.clone()) {
            quarantined.push(RecordIssue {
                line_number: line_no,
                sample_id: Some(sid),
                reason: "duplicate_sample_id".to_string(),
            });
            continue;
        }

        let task_family = parsed
            .get("task_family")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let group_id = parsed
            .get("group_id")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let split = parsed
            .get("split")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let (Some(task_family), Some(group_id), Some(split)) = (task_family, group_id, split)
        else {
            quarantined.push(RecordIssue {
                line_number: line_no,
                sample_id: Some(sid),
                reason: "missing_required_metadata".to_string(),
            });
            continue;
        };

        if is_training_split(split) {
            train_groups.insert(group_id.to_string());
        } else if is_eval_split(split) {
            eval_groups.insert(group_id.to_string());
        } else {
            rejected.push(RecordIssue {
                line_number: line_no,
                sample_id: Some(sid),
                reason: "unknown_split".to_string(),
            });
            continue;
        }

        if training_only && !is_training_split(split) {
            rejected.push(RecordIssue {
                line_number: line_no,
                sample_id: Some(sid),
                reason: "disallowed_split_for_training".to_string(),
            });
            continue;
        }

        let messages = match parse_and_validate_messages(&parsed) {
            Ok(msgs) => msgs,
            Err(reason) => {
                quarantined.push(RecordIssue {
                    line_number: line_no,
                    sample_id: Some(sid),
                    reason: reason.to_string(),
                });
                continue;
            }
        };

        let rollout_id = parsed
            .get("rollout_id")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let root_task = parsed
            .get("root_task")
            .or_else(|| parsed.get("task_id"))
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let snapshot_id = parsed
            .get("snapshot_id")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let repo_commit = parsed
            .get("repo_commit")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let patch_digest = parsed
            .get("patch_digest")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let content_sha256 = compute_messages_content_sha256(&messages);

        provisional.push((
            line_no,
            PrxTrajectorySample {
                schema_version: schema.to_string(),
                sample_id: sid,
                rollout_id,
                root_task,
                snapshot_id,
                repo_commit,
                patch_digest,
                content_sha256,
                task_family: task_family.to_string(),
                group_id: group_id.to_string(),
                split: split.to_string(),
                messages,
            },
        ));
    }

    let overlap: BTreeSet<String> = train_groups.intersection(&eval_groups).cloned().collect();
    let mut accepted = Vec::with_capacity(provisional.len());
    for (line_no, sample) in provisional {
        if overlap.contains(&sample.group_id) {
            rejected.push(RecordIssue {
                line_number: line_no,
                sample_id: Some(sample.sample_id),
                reason: "cross_split_group_leakage".to_string(),
            });
        } else {
            accepted.push(sample);
        }
    }

    Ok(PrxIngestReport {
        dataset_sha256,
        total_input,
        accepted,
        quarantined,
        rejected,
        cross_split_overlap_groups: overlap.into_iter().collect(),
    })
}

fn is_training_split(split: &str) -> bool {
    matches!(split, "dev" | "train")
}

fn is_eval_split(split: &str) -> bool {
    matches!(
        split,
        "eval" | "val" | "validation" | "test" | "sealed_test" | "blind"
    )
}

fn parse_and_validate_messages(obj: &RsiJson) -> Result<Vec<TrajectoryMessage>, &'static str> {
    let raw_msgs = obj
        .get("messages")
        .and_then(RsiJson::as_array)
        .filter(|a| !a.is_empty())
        .ok_or("missing_messages")?;

    let mut out = Vec::with_capacity(raw_msgs.len());
    let mut emitted_call_ids = BTreeSet::new();
    let mut pending_call_ids = BTreeSet::new();
    let mut has_assistant_target = false;

    for (idx, m) in raw_msgs.iter().enumerate() {
        let role_str = m
            .get("role")
            .and_then(RsiJson::as_str)
            .ok_or("missing_role")?;
        let role = match role_str {
            "system" => TrajectoryRole::System,
            "user" => TrajectoryRole::User,
            "assistant" => TrajectoryRole::Assistant,
            "tool" => TrajectoryRole::Tool,
            _ => return Err("invalid_role"),
        };
        if role == TrajectoryRole::System && idx != 0 {
            return Err("misplaced_system_role");
        }
        let content = m
            .get("content")
            .and_then(RsiJson::as_str)
            .unwrap_or("")
            .to_string();

        let mut tool_calls = Vec::new();
        if let Some(arr) = m.get("tool_calls").and_then(RsiJson::as_array) {
            if role != TrajectoryRole::Assistant {
                return Err("non_assistant_tool_calls");
            }
            for tc in arr {
                let id = tc
                    .get("id")
                    .and_then(RsiJson::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or("missing_tool_call_id")?
                    .to_string();
                let name = tc
                    .get("name")
                    .and_then(RsiJson::as_str)
                    .or_else(|| {
                        tc.get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(RsiJson::as_str)
                    })
                    .filter(|s| !s.is_empty())
                    .ok_or("missing_tool_call_name")?
                    .to_string();
                let arguments = tc
                    .get("arguments")
                    .and_then(RsiJson::as_str)
                    .or_else(|| {
                        tc.get("function")
                            .and_then(|f| f.get("arguments"))
                            .and_then(RsiJson::as_str)
                    })
                    .unwrap_or("{}")
                    .to_string();
                if !emitted_call_ids.insert(id.clone()) {
                    return Err("duplicate_tool_call_id");
                }
                pending_call_ids.insert(id.clone());
                tool_calls.push(TrajectoryToolCall {
                    id,
                    name,
                    arguments,
                });
            }
        }

        let tool_call_id = m
            .get("tool_call_id")
            .and_then(RsiJson::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        if role == TrajectoryRole::Tool {
            let Some(ref tcid) = tool_call_id else {
                return Err("orphan_tool_result");
            };
            if !emitted_call_ids.contains(tcid) {
                return Err("orphan_tool_result");
            }
            if !pending_call_ids.remove(tcid) {
                return Err("duplicate_tool_result");
            }
        } else if role == TrajectoryRole::Assistant
            && (!content.trim().is_empty() || !tool_calls.is_empty())
        {
            has_assistant_target = true;
        }

        out.push(TrajectoryMessage {
            role,
            content,
            tool_calls,
            tool_call_id,
        });
    }

    if !pending_call_ids.is_empty() {
        return Err("dangling_tool_call");
    }
    if !has_assistant_target {
        return Err("no_assistant_supervision");
    }
    Ok(out)
}

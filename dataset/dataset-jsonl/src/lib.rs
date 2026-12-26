//! `tensvode-dataset-jsonl` — Streaming security log JSONL & TSV parser, PRX System-One
//! multi-question protocol codec & outbound attempt ledger (`D04`, `§10.2`, `A-N1-01`, `A-N1-02`),
//! bound action instance verification, and disk-indexed trajectory dataset (`D05`).

pub mod trajectory_index;

pub use trajectory_index::{
    GroupSplitPlan, GroupSplitWeights, PadMaskedBatchCursor, PadMaskedSlot, PaddedParamShard,
    QuarantineEntry, QuarantineManifest, QuarantineReason, StagedPadMaskedWindow,
    SupervisionEligibility, TrainOnlyCorpusStats, TrajectoryDiskIndex, TrajectoryIndexEntry,
    TrajectoryJsonlRecord, TrajectorySplit, WindowMemoryAccounting,
    compute_train_only_corpus_stats, reduce_sum_and_norm_padded_shards, shard_parameter_pad_masked,
    split_connected_trajectory_groups,
};

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_dataset_core::{DatasetSplit, SecurityTrainingSample};
use tensvode_model_ir::{
    ActionCandidateKind, ActionCandidateV1, MAX_ACTION_CANDIDATES_WIRE, MAX_SAFE_WIRE_UINT,
    canonical_json_sha256_excluding, is_valid_lower_sha256, is_valid_wire_id_token,
    reject_duplicate_json_keys, write_canonical_compact_json,
};

/// Minimum Choice option count in PRX System-One multi-question requests (`§10.2`).
pub const MIN_SYSTEM_ONE_CHOICE_OPTIONS: usize = 2;
/// Maximum Choice option count in PRX System-One multi-question requests (`§10.2`).
pub const MAX_SYSTEM_ONE_CHOICE_OPTIONS: usize = MAX_ACTION_CANDIDATES_WIRE;
/// Minimum Score level count in PRX System-One multi-question requests (`§10.2`).
pub const MIN_SYSTEM_ONE_SCORE_LEVELS: usize = 2;
/// Maximum Score level count in PRX System-One multi-question requests (`§10.2`).
pub const MAX_SYSTEM_ONE_SCORE_LEVELS: usize = 10;

// ============================================================================
// Existing Security TSV & JSONL Stream Parser
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MalformedLinePolicy {
    FailFast,
    QuarantineBadLines,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonlIngestReport {
    pub samples: Vec<SecurityTrainingSample>,
    pub quarantined_line_numbers: Vec<usize>,
}

/// Parses compact tab-separated security records `sample_id\tevent_group\ttimestamp\tlabel\tpayload`.
pub fn parse_security_records(
    text: &str,
    split: DatasetSplit,
) -> CoreResult<Vec<SecurityTrainingSample>> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.splitn(5, '\t').collect();
        if parts.len() != 5 {
            return Err(CoreError::Config(
                "expected 5 tab-separated columns in security dataset",
            ));
        }
        let sample_id = parts[0]
            .parse::<u64>()
            .map_err(|_| CoreError::Config("invalid sample_id"))?;
        let timestamp_epoch_sec = parts[2]
            .parse::<u64>()
            .map_err(|_| CoreError::Config("invalid timestamp"))?;
        let class_label = parts[3]
            .parse::<usize>()
            .map_err(|_| CoreError::Config("invalid class_label"))?;
        out.push(SecurityTrainingSample {
            sample_id,
            event_group_id: parts[1].to_string(),
            timestamp_epoch_sec,
            split,
            raw_bytes: parts[4].as_bytes().to_vec(),
            class_label,
            positive_pair_bytes: None,
        });
    }
    Ok(out)
}

/// Parses JSONL streams where each line is a JSON object containing
/// `{"sample_id":1,"event_group_id":"grp-1","timestamp":1700000000,"label":2,"payload":"..."}`.
pub fn parse_security_jsonl_stream(
    jsonl: &str,
    split: DatasetSplit,
    policy: MalformedLinePolicy,
) -> CoreResult<JsonlIngestReport> {
    let mut samples = Vec::new();
    let mut quarantined = Vec::new();

    for (line_idx, raw_line) in jsonl.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match parse_single_json_record(trimmed, split) {
            Ok(sample) => samples.push(sample),
            Err(err) => match policy {
                MalformedLinePolicy::FailFast => return Err(err),
                MalformedLinePolicy::QuarantineBadLines => quarantined.push(line_idx + 1),
            },
        }
    }
    Ok(JsonlIngestReport {
        samples,
        quarantined_line_numbers: quarantined,
    })
}

fn parse_single_json_record(line: &str, split: DatasetSplit) -> CoreResult<SecurityTrainingSample> {
    if !line.starts_with('{') || !line.ends_with('}') {
        return Err(CoreError::Config("JSONL line must be a JSON object"));
    }
    let sample_id = extract_json_u64(line, "\"sample_id\"")?;
    let event_group_id = extract_json_string(line, "\"event_group_id\"")?;
    let timestamp_epoch_sec = extract_json_u64(line, "\"timestamp\"")?;
    let class_label = extract_json_u64(line, "\"label\"")? as usize;
    let payload_str = extract_json_string(line, "\"payload\"")?;

    let mut clean_bytes = Vec::with_capacity(payload_str.len());
    for &b in payload_str.as_bytes() {
        if b == 0 {
            clean_bytes.extend_from_slice(b"\\x00");
        } else {
            clean_bytes.push(b);
        }
    }
    let positive_pair_bytes = extract_json_string(line, "\"positive_pair\"")
        .ok()
        .map(String::into_bytes);

    Ok(SecurityTrainingSample {
        sample_id,
        event_group_id,
        timestamp_epoch_sec,
        split,
        raw_bytes: clean_bytes,
        class_label,
        positive_pair_bytes,
    })
}

fn extract_json_u64(obj: &str, key: &str) -> CoreResult<u64> {
    let pos = obj
        .find(key)
        .ok_or(CoreError::Config("missing integer key in JSONL record"))?;
    let after = &obj[pos + key.len()..];
    let colon = after
        .find(':')
        .ok_or(CoreError::Config("missing ':' after JSONL key"))?;
    let val_slice = after[colon + 1..].trim_start();
    let end = val_slice
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(val_slice.len());
    if end == 0 {
        return Err(CoreError::Config(
            "expected unsigned integer in JSONL field",
        ));
    }
    val_slice[..end]
        .parse::<u64>()
        .map_err(|_| CoreError::Config("integer overflow in JSONL field"))
}

fn extract_json_string(obj: &str, key: &str) -> CoreResult<String> {
    let pos = obj
        .find(key)
        .ok_or(CoreError::Config("missing string key in JSONL record"))?;
    let after = &obj[pos + key.len()..];
    let colon = after
        .find(':')
        .ok_or(CoreError::Config("missing ':' after JSONL string key"))?;
    let rest = after[colon + 1..].trim_start();
    if !rest.starts_with('"') {
        return Err(CoreError::Config("expected opening '\"' for JSONL string"));
    }
    let bytes = rest.as_bytes();
    let mut i = 1_usize;
    let mut out = String::new();
    while i < bytes.len() {
        let ch = bytes[i];
        if ch == b'"' {
            return Ok(out);
        }
        if ch == b'\\' {
            i += 1;
            if i >= bytes.len() {
                return Err(CoreError::Config("unterminated escape in JSONL string"));
            }
            match bytes[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    if i + 4 >= bytes.len() {
                        return Err(CoreError::Config("truncated \\uXXXX escape"));
                    }
                    let hex = std::str::from_utf8(&bytes[i + 1..i + 5])
                        .map_err(|_| CoreError::Config("bad hex in \\uXXXX"))?;
                    let code = u32::from_str_radix(hex, 16)
                        .map_err(|_| CoreError::Config("invalid hex digits in \\uXXXX"))?;
                    let c = char::from_u32(code)
                        .ok_or(CoreError::Config("invalid scalar value in \\uXXXX"))?;
                    out.push(c);
                    i += 4;
                }
                _ => return Err(CoreError::Config("unsupported JSON escape character")),
            }
        } else {
            let s = std::str::from_utf8(&rest.as_bytes()[i..])
                .map_err(|_| CoreError::Config("invalid UTF-8 in JSONL string"))?;
            let first = s
                .chars()
                .next()
                .ok_or(CoreError::Config("empty char slice"))?;
            out.push(first);
            i += first.len_utf8();
            continue;
        }
        i += 1;
    }
    Err(CoreError::Config("unterminated string in JSONL record"))
}

// ============================================================================
// D04: PRX System-One Wire Codec, Attempt Accounting & BoundActionInstance
// ============================================================================

/// Validates PRX System-One question keys `^q-[0-9a-fA-F]{1,64}$`.
#[must_use]
pub fn is_valid_system_one_question_id(qid: &str) -> bool {
    let Some(hex) = qid.strip_prefix("q-") else {
        return false;
    };
    !hex.is_empty() && hex.len() <= 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

fn verify_json_numbers_finite(val: &Value) -> CoreResult<()> {
    match val {
        Value::Null | Value::Bool(_) | Value::String(_) => Ok(()),
        Value::Number(n) => {
            if n.as_u64().is_none()
                && n.as_i64().is_none()
                && !n.as_f64().is_some_and(f64::is_finite)
            {
                return Err(CoreError::NumericalFault(
                    "non-finite or unrepresentable JSON number in SystemOne payload",
                ));
            }
            Ok(())
        }
        Value::Array(arr) => arr.iter().try_for_each(verify_json_numbers_finite),
        Value::Object(map) => map.values().try_for_each(verify_json_numbers_finite),
    }
}

/// Strictly typed PRX System-One question primitive (`choice` | `score` | `noul`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SystemOneQuestionKind {
    Choice {
        options: Vec<(String, String)>,
    },
    Score {
        levels: Vec<String>,
    },
    Noul {
        false_criteria: String,
        true_criteria: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemOneQuestion {
    pub question_id: String,
    pub instructions: String,
    pub kind: SystemOneQuestionKind,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SystemOneWireRequest {
    pub model: String,
    pub questions: BTreeMap<String, SystemOneQuestion>,
    pub state: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SystemOneQuestionAnswer {
    Choice {
        probabilities: BTreeMap<String, f64>,
        selected: Option<String>,
    },
    Score {
        probabilities: Vec<f64>,
        expected_score: f64,
    },
    Noul {
        p_false: f64,
        p_true: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemOneUsage {
    pub input: u64,
    pub output: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SystemOneWireResponse {
    pub model: String,
    pub answers: BTreeMap<String, SystemOneQuestionAnswer>,
    pub usage: SystemOneUsage,
}

/// Strict parser & canonical compact UTF-8 encoder shared by health checks and live calls (`D04`).
pub struct SystemOneCodec;

impl SystemOneCodec {
    pub fn parse_request_strict(raw: &str) -> CoreResult<SystemOneWireRequest> {
        reject_duplicate_json_keys(raw)?;
        let root: Value = serde_json::from_str(raw)
            .map_err(|_| CoreError::Config("malformed JSON in SystemOneWireRequest"))?;
        verify_json_numbers_finite(&root)?;
        let obj = root.as_object().ok_or(CoreError::Config(
            "SystemOneWireRequest must be a JSON object",
        ))?;
        for k in obj.keys() {
            if !matches!(k.as_str(), "model" | "questions" | "state") {
                return Err(CoreError::Config(
                    "unknown top-level key in SystemOneWireRequest",
                ));
            }
        }
        let model = obj
            .get("model")
            .and_then(Value::as_str)
            .ok_or(CoreError::Config("SystemOneWireRequest missing `model`"))?;
        if !is_valid_wire_id_token(model) {
            return Err(CoreError::Config(
                "invalid `model` identifier in SystemOneWireRequest",
            ));
        }
        let q_map = obj
            .get("questions")
            .and_then(Value::as_object)
            .ok_or(CoreError::Config(
                "SystemOneWireRequest missing `questions`",
            ))?;
        if q_map.is_empty() || q_map.len() > MAX_ACTION_CANDIDATES_WIRE {
            return Err(CoreError::Config(
                "SystemOneWireRequest `questions` must have 1..=255 entries",
            ));
        }
        let mut questions = BTreeMap::new();
        for (qid, qval) in q_map {
            if !is_valid_system_one_question_id(qid) {
                return Err(CoreError::Config("question ID must match `q-<hex>`"));
            }
            let qobj = qval
                .as_object()
                .ok_or(CoreError::Config("question entry must be JSON object"))?;
            for qk in qobj.keys() {
                if !matches!(qk.as_str(), "type" | "instructions" | "criteria") {
                    return Err(CoreError::Config("unknown field in SystemOneQuestion"));
                }
            }
            let qtype = qobj
                .get("type")
                .and_then(Value::as_str)
                .ok_or(CoreError::Config("SystemOneQuestion missing `type`"))?;
            let instructions =
                qobj.get("instructions")
                    .and_then(Value::as_str)
                    .ok_or(CoreError::Config(
                        "SystemOneQuestion missing `instructions`",
                    ))?;
            if instructions.trim().is_empty() || instructions.chars().count() > 8192 {
                return Err(CoreError::Config(
                    "SystemOneQuestion `instructions` out of bounds",
                ));
            }
            let criteria = qobj
                .get("criteria")
                .ok_or(CoreError::Config("SystemOneQuestion missing `criteria`"))?;
            let kind = Self::parse_question_kind(qtype, criteria)?;
            questions.insert(
                qid.clone(),
                SystemOneQuestion {
                    question_id: qid.clone(),
                    instructions: instructions.to_string(),
                    kind,
                },
            );
        }
        Ok(SystemOneWireRequest {
            model: model.to_string(),
            questions,
            state: obj.get("state").cloned().filter(|v| !v.is_null()),
        })
    }

    fn parse_question_kind(qtype: &str, criteria: &Value) -> CoreResult<SystemOneQuestionKind> {
        match qtype {
            "choice" => {
                let mut options = Vec::new();
                let mut seen = BTreeSet::new();
                if let Some(map) = criteria.as_object() {
                    for (k, v) in map {
                        let desc = v
                            .as_str()
                            .ok_or(CoreError::Config("choice value must be str"))?;
                        if !is_valid_wire_id_token(k)
                            || desc.trim().is_empty()
                            || !seen.insert(k.clone())
                        {
                            return Err(CoreError::Config(
                                "invalid or duplicate choice option key",
                            ));
                        }
                        options.push((k.clone(), desc.to_string()));
                    }
                } else if let Some(arr) = criteria.as_array() {
                    for item in arr {
                        let (k, desc) = if let Some(s) = item.as_str() {
                            (s, s)
                        } else if let Some(o) = item.as_object() {
                            let key = o
                                .get("key")
                                .and_then(Value::as_str)
                                .ok_or(CoreError::Config("choice item missing `key`"))?;
                            let d = o.get("description").and_then(Value::as_str).unwrap_or(key);
                            (key, d)
                        } else {
                            return Err(CoreError::Config("invalid choice criteria array item"));
                        };
                        if !is_valid_wire_id_token(k)
                            || desc.trim().is_empty()
                            || !seen.insert(k.to_string())
                        {
                            return Err(CoreError::Config(
                                "invalid or duplicate choice option key",
                            ));
                        }
                        options.push((k.to_string(), desc.to_string()));
                    }
                } else {
                    return Err(CoreError::Config(
                        "choice `criteria` must be object or array",
                    ));
                }
                if !(MIN_SYSTEM_ONE_CHOICE_OPTIONS..=MAX_SYSTEM_ONE_CHOICE_OPTIONS)
                    .contains(&options.len())
                {
                    return Err(CoreError::InvalidLayout(
                        "SystemOne Choice options must be 2..=255",
                    ));
                }
                Ok(SystemOneQuestionKind::Choice { options })
            }
            "score" => {
                let raw_levels = criteria
                    .as_array()
                    .or_else(|| {
                        criteria
                            .as_object()
                            .and_then(|o| o.get("levels"))
                            .and_then(Value::as_array)
                    })
                    .ok_or(CoreError::Config(
                        "score `criteria` must be array or {levels}",
                    ))?;
                if !(MIN_SYSTEM_ONE_SCORE_LEVELS..=MAX_SYSTEM_ONE_SCORE_LEVELS)
                    .contains(&raw_levels.len())
                {
                    return Err(CoreError::InvalidLayout(
                        "SystemOne Score levels must be 2..=10",
                    ));
                }
                let mut levels = Vec::with_capacity(raw_levels.len());
                let mut seen = BTreeSet::new();
                for lv in raw_levels {
                    let label = lv
                        .as_str()
                        .map(ToOwned::to_owned)
                        .or_else(|| lv.as_i64().map(|i| i.to_string()))
                        .ok_or(CoreError::Config("score level must be string or integer"))?;
                    if label.trim().is_empty() || !seen.insert(label.clone()) {
                        return Err(CoreError::Config("empty or duplicate score level"));
                    }
                    levels.push(label);
                }
                Ok(SystemOneQuestionKind::Score { levels })
            }
            "noul" => {
                let map = criteria
                    .as_object()
                    .ok_or(CoreError::Config("noul `criteria` must be object"))?;
                if map.len() != 2 {
                    return Err(CoreError::Config(
                        "noul `criteria` requires exact `false` and `true` keys",
                    ));
                }
                let f_desc = map
                    .get("false")
                    .and_then(Value::as_str)
                    .ok_or(CoreError::Config(
                        "noul `criteria` missing explicit `false`",
                    ))?;
                let t_desc = map
                    .get("true")
                    .and_then(Value::as_str)
                    .ok_or(CoreError::Config("noul `criteria` missing explicit `true`"))?;
                if f_desc.trim().is_empty() || t_desc.trim().is_empty() {
                    return Err(CoreError::Config("noul descriptions must be non-empty"));
                }
                Ok(SystemOneQuestionKind::Noul {
                    false_criteria: f_desc.to_string(),
                    true_criteria: t_desc.to_string(),
                })
            }
            _ => Err(CoreError::Config(
                "unknown SystemOne primitive (expected choice/score/noul)",
            )),
        }
    }

    pub fn encode_request_canonical(req: &SystemOneWireRequest) -> CoreResult<String> {
        if !is_valid_wire_id_token(&req.model) || req.questions.is_empty() {
            return Err(CoreError::Config("invalid model or empty questions"));
        }
        let mut q_obj = Map::new();
        for (qid, q) in &req.questions {
            if !is_valid_system_one_question_id(qid) || qid != &q.question_id {
                return Err(CoreError::Config("inconsistent question_id"));
            }
            let mut entry = Map::new();
            entry.insert("instructions".into(), Value::String(q.instructions.clone()));
            match &q.kind {
                SystemOneQuestionKind::Choice { options } => {
                    if !(MIN_SYSTEM_ONE_CHOICE_OPTIONS..=MAX_SYSTEM_ONE_CHOICE_OPTIONS)
                        .contains(&options.len())
                    {
                        return Err(CoreError::InvalidLayout(
                            "Choice option count out of 2..=255",
                        ));
                    }
                    entry.insert("type".into(), Value::String("choice".into()));
                    let arr = options
                        .iter()
                        .map(|(k, d)| {
                            Value::Object(Map::from_iter([
                                ("key".into(), Value::String(k.clone())),
                                ("description".into(), Value::String(d.clone())),
                            ]))
                        })
                        .collect();
                    entry.insert("criteria".into(), Value::Array(arr));
                }
                SystemOneQuestionKind::Score { levels } => {
                    if !(MIN_SYSTEM_ONE_SCORE_LEVELS..=MAX_SYSTEM_ONE_SCORE_LEVELS)
                        .contains(&levels.len())
                    {
                        return Err(CoreError::InvalidLayout("Score level count out of 2..=10"));
                    }
                    entry.insert("type".into(), Value::String("score".into()));
                    entry.insert(
                        "criteria".into(),
                        Value::Array(levels.iter().cloned().map(Value::String).collect()),
                    );
                }
                SystemOneQuestionKind::Noul {
                    false_criteria,
                    true_criteria,
                } => {
                    entry.insert("type".into(), Value::String("noul".into()));
                    entry.insert(
                        "criteria".into(),
                        Value::Object(Map::from_iter([
                            ("false".into(), Value::String(false_criteria.clone())),
                            ("true".into(), Value::String(true_criteria.clone())),
                        ])),
                    );
                }
            }
            q_obj.insert(qid.clone(), Value::Object(entry));
        }
        let mut top = Map::from_iter([
            ("model".into(), Value::String(req.model.clone())),
            ("questions".into(), Value::Object(q_obj)),
        ]);
        if let Some(ref st) = req.state {
            verify_json_numbers_finite(st)?;
            top.insert("state".into(), st.clone());
        }
        let mut out = String::new();
        write_canonical_compact_json(&Value::Object(top), &mut out)?;
        Ok(out)
    }

    pub fn build_health_probe_request(model: &str) -> CoreResult<(SystemOneWireRequest, String)> {
        let req = SystemOneWireRequest {
            model: model.to_string(),
            questions: BTreeMap::from([(
                "q-0001".into(),
                SystemOneQuestion {
                    question_id: "q-0001".into(),
                    instructions: "Health probe readiness check".into(),
                    kind: SystemOneQuestionKind::Noul {
                        false_criteria: "not_ready".into(),
                        true_criteria: "ready".into(),
                    },
                },
            )]),
            state: None,
        };
        let raw = Self::encode_request_canonical(&req)?;
        Ok((req, raw))
    }

    pub fn encode_response_canonical(resp: &SystemOneWireResponse) -> CoreResult<String> {
        if resp.usage.input > MAX_SAFE_WIRE_UINT || resp.usage.output > MAX_SAFE_WIRE_UINT {
            return Err(CoreError::Config("SystemOneUsage exceeds safe wire uint"));
        }
        let mut ans_obj = Map::new();
        for (qid, ans) in &resp.answers {
            let v = match ans {
                SystemOneQuestionAnswer::Choice {
                    probabilities,
                    selected,
                } => {
                    let mut pm = Map::new();
                    for (k, &p) in probabilities {
                        let num = serde_json::Number::from_f64(p)
                            .ok_or(CoreError::NumericalFault("non-finite Choice prob"))?;
                        pm.insert(k.clone(), Value::Number(num));
                    }
                    Value::Object(Map::from_iter([
                        ("type".into(), Value::String("choice".into())),
                        ("probabilities".into(), Value::Object(pm)),
                        (
                            "selected".into(),
                            selected
                                .as_ref()
                                .map_or(Value::Null, |s| Value::String(s.clone())),
                        ),
                    ]))
                }
                SystemOneQuestionAnswer::Score {
                    probabilities,
                    expected_score,
                } => {
                    let mut arr = Vec::with_capacity(probabilities.len());
                    for &p in probabilities {
                        arr.push(Value::Number(
                            serde_json::Number::from_f64(p)
                                .ok_or(CoreError::NumericalFault("non-finite Score prob"))?,
                        ));
                    }
                    let exp_n = serde_json::Number::from_f64(*expected_score)
                        .ok_or(CoreError::NumericalFault("non-finite expected_score"))?;
                    Value::Object(Map::from_iter([
                        ("type".into(), Value::String("score".into())),
                        ("probabilities".into(), Value::Array(arr)),
                        ("expected_score".into(), Value::Number(exp_n)),
                    ]))
                }
                SystemOneQuestionAnswer::Noul { p_false, p_true } => {
                    let nf = serde_json::Number::from_f64(*p_false)
                        .ok_or(CoreError::NumericalFault("non-finite Noul false"))?;
                    let nt = serde_json::Number::from_f64(*p_true)
                        .ok_or(CoreError::NumericalFault("non-finite Noul true"))?;
                    Value::Object(Map::from_iter([
                        ("type".into(), Value::String("noul".into())),
                        (
                            "probabilities".into(),
                            Value::Object(Map::from_iter([
                                ("false".into(), Value::Number(nf)),
                                ("true".into(), Value::Number(nt)),
                            ])),
                        ),
                    ]))
                }
            };
            ans_obj.insert(qid.clone(), v);
        }
        let top = Value::Object(Map::from_iter([
            ("model".into(), Value::String(resp.model.clone())),
            ("answers".into(), Value::Object(ans_obj)),
            (
                "usage".into(),
                Value::Object(Map::from_iter([
                    ("input".into(), Value::Number(resp.usage.input.into())),
                    ("output".into(), Value::Number(resp.usage.output.into())),
                ])),
            ),
        ]));
        let mut out = String::new();
        write_canonical_compact_json(&top, &mut out)?;
        Ok(out)
    }

    pub fn parse_response_strict(
        raw: &str,
        req: &SystemOneWireRequest,
    ) -> CoreResult<SystemOneWireResponse> {
        reject_duplicate_json_keys(raw)?;
        let root: Value = serde_json::from_str(raw)
            .map_err(|_| CoreError::Config("malformed JSON in SystemOneWireResponse"))?;
        verify_json_numbers_finite(&root)?;
        let obj = root.as_object().ok_or(CoreError::Config(
            "SystemOneWireResponse must be JSON object",
        ))?;
        for k in obj.keys() {
            if !matches!(k.as_str(), "model" | "answers" | "usage") {
                return Err(CoreError::Config(
                    "unknown top-level key in SystemOneWireResponse",
                ));
            }
        }
        if obj.get("model").and_then(Value::as_str) != Some(req.model.as_str()) {
            return Err(CoreError::ArtifactVerify(
                "SystemOneWireResponse model mismatch",
            ));
        }
        let usage_obj = obj
            .get("usage")
            .and_then(Value::as_object)
            .ok_or(CoreError::Config("SystemOneWireResponse missing `usage`"))?;
        let input = usage_obj
            .get("input")
            .and_then(Value::as_u64)
            .ok_or(CoreError::Config("bad usage.input"))?;
        let output = usage_obj
            .get("output")
            .and_then(Value::as_u64)
            .ok_or(CoreError::Config("bad usage.output"))?;
        let ans_map = obj
            .get("answers")
            .and_then(Value::as_object)
            .ok_or(CoreError::Config("SystemOneWireResponse missing `answers`"))?;
        if ans_map.len() != req.questions.len() {
            return Err(CoreError::ArtifactVerify(
                "SystemOneWireResponse question count mismatch (uniform backfill forbidden)",
            ));
        }
        let mut builder = SystemOneAnswerBuilder::new(req);
        for (qid, aval) in ans_map {
            let q = req.questions.get(qid).ok_or(CoreError::ArtifactVerify(
                "unexpected question_id in answers",
            ))?;
            let aobj = aval
                .as_object()
                .ok_or(CoreError::Config("answer must be object"))?;
            let parsed = Self::parse_single_answer(q, aobj)?;
            builder.record_independent_answer(qid, &format!("wire:{qid}"), parsed)?;
        }
        builder.build(SystemOneUsage { input, output })
    }

    fn parse_single_answer(
        q: &SystemOneQuestion,
        aobj: &Map<String, Value>,
    ) -> CoreResult<SystemOneQuestionAnswer> {
        let atype = aobj
            .get("type")
            .and_then(Value::as_str)
            .ok_or(CoreError::Config("missing answer type"))?;
        match (&q.kind, atype) {
            (SystemOneQuestionKind::Choice { .. }, "choice") => {
                let pmap = aobj
                    .get("probabilities")
                    .and_then(Value::as_object)
                    .ok_or(CoreError::Config("missing choice probabilities"))?;
                let mut probabilities = BTreeMap::new();
                for (k, v) in pmap {
                    probabilities.insert(
                        k.clone(),
                        v.as_f64()
                            .ok_or(CoreError::NumericalFault("bad choice prob"))?,
                    );
                }
                let selected = match aobj.get("selected") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => Some(s.clone()),
                    _ => return Err(CoreError::Config("invalid choice selected")),
                };
                Ok(SystemOneQuestionAnswer::Choice {
                    probabilities,
                    selected,
                })
            }
            (SystemOneQuestionKind::Score { .. }, "score") => {
                let parr = aobj
                    .get("probabilities")
                    .and_then(Value::as_array)
                    .ok_or(CoreError::Config("missing score probabilities"))?;
                let probabilities = parr
                    .iter()
                    .map(|v| {
                        v.as_f64()
                            .ok_or(CoreError::NumericalFault("bad score prob"))
                    })
                    .collect::<CoreResult<Vec<_>>>()?;
                let expected_score = aobj
                    .get("expected_score")
                    .and_then(Value::as_f64)
                    .ok_or(CoreError::NumericalFault("missing expected_score"))?;
                Ok(SystemOneQuestionAnswer::Score {
                    probabilities,
                    expected_score,
                })
            }
            (SystemOneQuestionKind::Noul { .. }, "noul") => {
                let pmap = aobj
                    .get("probabilities")
                    .and_then(Value::as_object)
                    .ok_or(CoreError::Config("missing noul probabilities"))?;
                if pmap.len() != 2 {
                    return Err(CoreError::Config(
                        "noul requires exact false/true probabilities",
                    ));
                }
                let p_false = pmap
                    .get("false")
                    .and_then(Value::as_f64)
                    .ok_or(CoreError::Config("missing false"))?;
                let p_true = pmap
                    .get("true")
                    .and_then(Value::as_f64)
                    .ok_or(CoreError::Config("missing true"))?;
                Ok(SystemOneQuestionAnswer::Noul { p_false, p_true })
            }
            _ => Err(CoreError::ArtifactVerify("answer primitive mismatch")),
        }
    }
}

/// Per-question independent answer builder banning probability broadcast & uniform backfill (`A-N1-01`).
pub struct SystemOneAnswerBuilder<'a> {
    req: &'a SystemOneWireRequest,
    answers: BTreeMap<String, SystemOneQuestionAnswer>,
    used_eval_tokens: BTreeSet<String>,
}

impl<'a> SystemOneAnswerBuilder<'a> {
    #[must_use]
    pub fn new(req: &'a SystemOneWireRequest) -> Self {
        Self {
            req,
            answers: BTreeMap::new(),
            used_eval_tokens: BTreeSet::new(),
        }
    }

    pub fn record_independent_answer(
        &mut self,
        question_id: &str,
        evaluation_token: &str,
        answer: SystemOneQuestionAnswer,
    ) -> CoreResult<()> {
        if evaluation_token.trim().is_empty() {
            return Err(CoreError::Config("empty per-question evaluation_token"));
        }
        let q = self
            .req
            .questions
            .get(question_id)
            .ok_or(CoreError::Config("unknown question_id"))?;
        if self.answers.contains_key(question_id) {
            return Err(CoreError::Config("duplicate question_id answer"));
        }
        if !self.used_eval_tokens.insert(evaluation_token.to_string()) {
            return Err(CoreError::ArtifactVerify(
                "probability broadcast rejected: distinct questions cannot reuse one evaluation_token",
            ));
        }
        Self::validate_answer(q, &answer)?;
        self.answers.insert(question_id.to_string(), answer);
        Ok(())
    }

    fn validate_answer(q: &SystemOneQuestion, ans: &SystemOneQuestionAnswer) -> CoreResult<()> {
        match (&q.kind, ans) {
            (
                SystemOneQuestionKind::Choice { options },
                SystemOneQuestionAnswer::Choice {
                    probabilities,
                    selected,
                },
            ) => {
                if probabilities.len() != options.len() {
                    return Err(CoreError::InvalidLayout("Choice option count mismatch"));
                }
                let mut sum = 0.0_f64;
                let mut max_p = f64::NEG_INFINITY;
                for (k, _) in options {
                    let &p = probabilities
                        .get(k)
                        .ok_or(CoreError::ArtifactVerify("missing Choice option"))?;
                    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                        return Err(CoreError::NumericalFault("Choice prob out of [0, 1]"));
                    }
                    sum += p;
                    max_p = max_p.max(p);
                }
                if (sum - 1.0).abs() > 1e-5 {
                    return Err(CoreError::NumericalFault("Choice probs do not sum to 1"));
                }
                let ties = probabilities
                    .values()
                    .filter(|&&p| (p - max_p).abs() <= 1e-12)
                    .count();
                if let Some(sel) = selected {
                    if ties > 1
                        || probabilities
                            .get(sel)
                            .is_none_or(|&p| (p - max_p).abs() > 1e-12)
                    {
                        return Err(CoreError::Config("invalid or tied Choice `selected` key"));
                    }
                }
                Ok(())
            }
            (
                SystemOneQuestionKind::Score { levels },
                SystemOneQuestionAnswer::Score {
                    probabilities,
                    expected_score,
                },
            ) => {
                if probabilities.len() != levels.len() || !expected_score.is_finite() {
                    return Err(CoreError::InvalidLayout(
                        "Score answer length or expected_score invalid",
                    ));
                }
                let mut sum = 0.0_f64;
                for &p in probabilities {
                    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                        return Err(CoreError::NumericalFault("Score prob out of [0, 1]"));
                    }
                    sum += p;
                }
                if (sum - 1.0).abs() > 1e-5 {
                    return Err(CoreError::NumericalFault("Score probs do not sum to 1"));
                }
                Ok(())
            }
            (
                SystemOneQuestionKind::Noul { .. },
                SystemOneQuestionAnswer::Noul { p_false, p_true },
            ) => {
                if !p_false.is_finite()
                    || !p_true.is_finite()
                    || !(0.0..=1.0).contains(p_false)
                    || !(0.0..=1.0).contains(p_true)
                    || ((*p_false + *p_true) - 1.0).abs() > 1e-5
                {
                    return Err(CoreError::NumericalFault(
                        "Noul probs must be in [0, 1] and sum to 1",
                    ));
                }
                Ok(())
            }
            _ => Err(CoreError::ArtifactVerify(
                "question vs answer primitive mismatch",
            )),
        }
    }

    pub fn build(self, usage: SystemOneUsage) -> CoreResult<SystemOneWireResponse> {
        if self.answers.len() != self.req.questions.len() {
            return Err(CoreError::ArtifactVerify(
                "incomplete SystemOne answers: uniform 1/count backfill forbidden",
            ));
        }
        if usage.input > MAX_SAFE_WIRE_UINT || usage.output > MAX_SAFE_WIRE_UINT {
            return Err(CoreError::Config("SystemOneUsage exceeds safe wire uint"));
        }
        Ok(SystemOneWireResponse {
            model: self.req.model.clone(),
            answers: self.answers,
            usage,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrxAttemptOutcome {
    Success,
    Timeout,
    RetryableTransportError,
    FatalRemoteError,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrxAttemptRecord {
    pub attempt_index: usize,
    pub question_id: String,
    pub payload_bytes: usize,
    pub duration_ms: u64,
    pub is_retry: bool,
    pub outcome: PrxAttemptOutcome,
}

#[derive(Clone, Debug)]
pub enum PrxTransportResult<T> {
    Ok { value: T, duration_ms: u64 },
    Timeout { duration_ms: u64 },
    RetryableTransportError { duration_ms: u64, reason: String },
    FatalError { duration_ms: u64, reason: String },
}

#[derive(Clone, Debug, PartialEq)]
pub struct PrxGroupExecutionReport<T> {
    pub group_answers: Option<BTreeMap<String, T>>,
    pub refused_pre_send: bool,
    pub abort_reason: Option<String>,
    pub attempts_sent: usize,
    pub elapsed_ms: u64,
    pub remaining_budget_ms: u64,
}

/// Shared parent-budget outbound guard and attempt ledger (`D04`, `A-N1-02`).
#[derive(Clone, Debug)]
pub struct PrxOutboundAttemptLedger {
    pub parent_budget_ms: u64,
    pub elapsed_ms: u64,
    pub max_payload_bytes: usize,
    pub retry_wait_ms: u64,
    pub min_attempt_ms: u64,
    pub is_loopback_endpoint: bool,
    pub remote_enabled: bool,
    pub retries_used: usize,
    pub attempts: Vec<PrxAttemptRecord>,
}

impl PrxOutboundAttemptLedger {
    pub fn try_new(
        parent_budget_ms: u64,
        max_payload_bytes: usize,
        retry_wait_ms: u64,
        min_attempt_ms: u64,
        is_loopback_endpoint: bool,
        remote_enabled: bool,
    ) -> CoreResult<Self> {
        if parent_budget_ms == 0 || max_payload_bytes == 0 || min_attempt_ms == 0 {
            return Err(CoreError::Config("invalid PrxOutboundAttemptLedger limits"));
        }
        Ok(Self {
            parent_budget_ms,
            elapsed_ms: 0,
            max_payload_bytes,
            retry_wait_ms,
            min_attempt_ms,
            is_loopback_endpoint,
            remote_enabled,
            retries_used: 0,
            attempts: Vec::new(),
        })
    }

    #[must_use]
    pub const fn remaining_budget_ms(&self) -> u64 {
        self.parent_budget_ms.saturating_sub(self.elapsed_ms)
    }

    #[must_use]
    pub fn attempts_sent(&self) -> usize {
        self.attempts.len()
    }

    pub fn pre_send_check(&self, payload: &str, contains_secret_flag: bool) -> CoreResult<()> {
        if !self.is_loopback_endpoint && !self.remote_enabled {
            return Err(CoreError::Config(
                "remote endpoint disabled (`remote_enabled == false`)",
            ));
        }
        if payload.len() > self.max_payload_bytes {
            return Err(CoreError::ResourceExhausted(
                "payload exceeds max_payload_bytes",
            ));
        }
        if contains_secret_flag || contains_unredacted_secret_marker(payload) {
            return Err(CoreError::Config(
                "payload contains unredacted secret marker",
            ));
        }
        if self.remaining_budget_ms() < self.min_attempt_ms {
            return Err(CoreError::ResourceExhausted(
                "remaining budget < min_attempt_ms",
            ));
        }
        Ok(())
    }

    fn record_attempt(
        &mut self,
        qid: &str,
        bytes: usize,
        dur: u64,
        is_retry: bool,
        outcome: PrxAttemptOutcome,
    ) {
        let capped = dur.min(self.remaining_budget_ms());
        self.elapsed_ms = self.elapsed_ms.saturating_add(capped);
        self.attempts.push(PrxAttemptRecord {
            attempt_index: self.attempts.len(),
            question_id: qid.to_string(),
            payload_bytes: bytes,
            duration_ms: capped,
            is_retry,
            outcome,
        });
    }

    fn abort_report<T>(&self, pre_send: bool, reason: String) -> PrxGroupExecutionReport<T> {
        PrxGroupExecutionReport {
            group_answers: None,
            refused_pre_send: pre_send,
            abort_reason: Some(reason),
            attempts_sent: self.attempts.len(),
            elapsed_ms: self.elapsed_ms,
            remaining_budget_ms: self.remaining_budget_ms(),
        }
    }

    pub fn execute_multi_question_group<T, F>(
        &mut self,
        questions_and_payloads: &[(String, String)],
        contains_secret_flag: bool,
        mut send_fn: F,
    ) -> PrxGroupExecutionReport<T>
    where
        F: FnMut(&str, &str, u64, bool) -> PrxTransportResult<T>,
    {
        if questions_and_payloads.is_empty() {
            return self.abort_report(true, "empty_question_group".into());
        }
        for (_, payload) in questions_and_payloads {
            if let Err(e) = self.pre_send_check(payload, contains_secret_flag) {
                return self.abort_report(true, e.to_string());
            }
        }
        let mut collected = BTreeMap::new();
        for (qid, payload) in questions_and_payloads {
            let rem = self.remaining_budget_ms();
            if rem < self.min_attempt_ms {
                return self.abort_report(false, format!("budget_exhausted_before_{qid}"));
            }
            match send_fn(qid, payload, rem, false) {
                PrxTransportResult::Ok { value, duration_ms } if duration_ms <= rem => {
                    self.record_attempt(
                        qid,
                        payload.len(),
                        duration_ms,
                        false,
                        PrxAttemptOutcome::Success,
                    );
                    collected.insert(qid.clone(), value);
                }
                PrxTransportResult::Ok { duration_ms, .. }
                | PrxTransportResult::Timeout { duration_ms } => {
                    self.record_attempt(
                        qid,
                        payload.len(),
                        duration_ms,
                        false,
                        PrxAttemptOutcome::Timeout,
                    );
                    return self.abort_report(false, format!("timeout_on_{qid}"));
                }
                PrxTransportResult::FatalError {
                    duration_ms,
                    reason,
                } => {
                    self.record_attempt(
                        qid,
                        payload.len(),
                        duration_ms,
                        false,
                        PrxAttemptOutcome::FatalRemoteError,
                    );
                    return self.abort_report(false, format!("fatal_on_{qid}:{reason}"));
                }
                PrxTransportResult::RetryableTransportError {
                    duration_ms,
                    reason,
                } => {
                    self.record_attempt(
                        qid,
                        payload.len(),
                        duration_ms,
                        false,
                        PrxAttemptOutcome::RetryableTransportError,
                    );
                    let needed = self.retry_wait_ms.saturating_add(self.min_attempt_ms);
                    if !self.is_loopback_endpoint
                        || self.retries_used >= 1
                        || self.remaining_budget_ms() < needed
                    {
                        return self
                            .abort_report(false, format!("retry_ineligible_on_{qid}:{reason}"));
                    }
                    self.retries_used += 1;
                    self.elapsed_ms = self.elapsed_ms.saturating_add(self.retry_wait_ms);
                    let rem2 = self.remaining_budget_ms();
                    match send_fn(qid, payload, rem2, true) {
                        PrxTransportResult::Ok {
                            value,
                            duration_ms: d2,
                        } if d2 <= rem2 => {
                            self.record_attempt(
                                qid,
                                payload.len(),
                                d2,
                                true,
                                PrxAttemptOutcome::Success,
                            );
                            collected.insert(qid.clone(), value);
                        }
                        other => {
                            let (d2, outc) = match other {
                                PrxTransportResult::Ok { duration_ms: d, .. }
                                | PrxTransportResult::Timeout { duration_ms: d } => {
                                    (d, PrxAttemptOutcome::Timeout)
                                }
                                PrxTransportResult::RetryableTransportError {
                                    duration_ms: d,
                                    ..
                                } => (d, PrxAttemptOutcome::RetryableTransportError),
                                PrxTransportResult::FatalError { duration_ms: d, .. } => {
                                    (d, PrxAttemptOutcome::FatalRemoteError)
                                }
                            };
                            self.record_attempt(qid, payload.len(), d2, true, outc);
                            return self.abort_report(false, format!("retry_failed_on_{qid}"));
                        }
                    }
                }
            }
        }
        PrxGroupExecutionReport {
            group_answers: Some(collected),
            refused_pre_send: false,
            abort_reason: None,
            attempts_sent: self.attempts.len(),
            elapsed_ms: self.elapsed_ms,
            remaining_budget_ms: self.remaining_budget_ms(),
        }
    }
}

pub(crate) fn contains_unredacted_secret_marker(s: &str) -> bool {
    s.contains("-----BEGIN PRIVATE KEY-----")
        || s.contains("-----BEGIN RSA PRIVATE KEY-----")
        || s.contains("Authorization: Bearer ")
        || s.contains("sk-live-")
        || s.contains("ghp_")
}

/// Snapshot-bound concrete action instance (`D04`, `§10.2`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundActionInstance {
    pub action_id: String,
    pub capability_ref: String,
    pub operation: String,
    pub object_ref: String,
    pub object_version: String,
    pub args_digest: String,
    pub opaque_sensitive_ref: Option<String>,
    pub catalog_generation: String,
    pub policy_version: String,
    pub step_id: String,
    pub snapshot_revision: u64,
}

impl BoundActionInstance {
    pub fn validate(&self) -> CoreResult<()> {
        for tok in [
            &self.action_id,
            &self.capability_ref,
            &self.operation,
            &self.object_ref,
            &self.object_version,
            &self.catalog_generation,
            &self.policy_version,
            &self.step_id,
        ] {
            if !is_valid_wire_id_token(tok) {
                return Err(CoreError::Config(
                    "invalid identifier token in BoundActionInstance",
                ));
            }
        }
        if !is_valid_lower_sha256(&self.args_digest) || self.snapshot_revision > MAX_SAFE_WIRE_UINT
        {
            return Err(CoreError::Config(
                "invalid args_digest or snapshot_revision",
            ));
        }
        if let Some(ref opq) = self.opaque_sensitive_ref
            && (!opq.starts_with("opaque:")
                || !is_valid_wire_id_token(opq)
                || contains_unredacted_secret_marker(opq))
        {
            return Err(CoreError::Config(
                "opaque_sensitive_ref must be `opaque:<id>` handle",
            ));
        }
        Ok(())
    }

    pub fn binding_digest(&self) -> CoreResult<String> {
        self.validate()?;
        let val = serde_json::to_value(self)
            .map_err(|_| CoreError::Config("failed to serialize BoundActionInstance"))?;
        canonical_json_sha256_excluding(&val, None)
    }

    pub fn to_wire_candidate(
        &self,
        description: impl Into<String>,
        kind: ActionCandidateKind,
        cost_estimate_ms: Option<u64>,
    ) -> CoreResult<ActionCandidateV1> {
        self.validate()?;
        let desc = description.into();
        if desc.trim().is_empty()
            || desc.chars().count() > 4096
            || contains_unredacted_secret_marker(&desc)
        {
            return Err(CoreError::Config(
                "invalid description in to_wire_candidate",
            ));
        }
        if cost_estimate_ms.is_some_and(|ms| ms > MAX_SAFE_WIRE_UINT) {
            return Err(CoreError::Config("cost_estimate_ms exceeds safe wire uint"));
        }
        Ok(ActionCandidateV1 {
            action_id: self.action_id.clone(),
            operation: self.operation.clone(),
            description: desc,
            object_ref: self.object_ref.clone(),
            args_digest: self.args_digest.clone(),
            kind,
            cost_estimate_ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_live_execution_gate(
        &self,
        live_snapshot_revision: u64,
        live_catalog_generation: &str,
        live_policy_version: &str,
        live_step_id: &str,
        live_object_version: &str,
        live_args_digest: &str,
    ) -> CoreResult<()> {
        self.validate()?;
        if self.snapshot_revision != live_snapshot_revision
            || self.catalog_generation != live_catalog_generation
            || self.policy_version != live_policy_version
            || self.step_id != live_step_id
            || self.object_version != live_object_version
            || self.args_digest != live_args_digest
        {
            return Err(CoreError::ArtifactVerify(
                "stale BoundActionInstance rejected at execution gate",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn parses_escaped_jsonl_records_and_quarantines_corrupt_lines() {
        let stream = r#"
{"sample_id": 101, "event_group_id": "evt-ssh-1", "timestamp": 1710000010, "label": 1, "payload": "Failed login \"root\"\tport=22\u0000"}
{BROKEN_JSON_LINE_2}
{"sample_id": 102, "event_group_id": "evt-waf-2", "timestamp": 1710000020, "label": 2, "payload": "SELECT * FROM users"}
"#;
        assert!(
            parse_security_jsonl_stream(stream, DatasetSplit::Train, MalformedLinePolicy::FailFast)
                .is_err()
        );
        let rep = parse_security_jsonl_stream(
            stream,
            DatasetSplit::Train,
            MalformedLinePolicy::QuarantineBadLines,
        )
        .unwrap();
        assert_eq!(rep.samples.len(), 2);
        assert_eq!(rep.quarantined_line_numbers, vec![3]);
        let p0 = String::from_utf8(rep.samples[0].raw_bytes.clone()).unwrap();
        assert!(p0.contains("\"root\"\tport=22\\x00"));
    }

    #[test]
    fn a_n1_01_system_one_codec_mixed_questions_rejects_broadcast_backfill_and_invalid_bounds() {
        let raw_req = r#"{"model":"inkling2-mini-r2","questions":{"q-01":{"type":"choice","instructions":"Pick primary","criteria":{"a":"Job A","b":"Job B"}},"q-02":{"type":"choice","instructions":"Pick reversed","criteria":[{"key":"b","description":"Job B"},{"key":"c","description":"Job C"}]},"q-03":{"type":"score","instructions":"Severity","criteria":["low","med","high"]},"q-04":{"type":"noul","instructions":"Escalate?","criteria":{"false":"no","true":"yes"}}},"state":{"turn":3}}"#;
        let req = SystemOneCodec::parse_request_strict(raw_req).unwrap();
        let canonical = SystemOneCodec::encode_request_canonical(&req).unwrap();
        assert_eq!(
            SystemOneCodec::parse_request_strict(&canonical).unwrap(),
            req
        );

        let (h_req, h_raw) =
            SystemOneCodec::build_health_probe_request("inkling2-mini-r2").unwrap();
        assert_eq!(SystemOneCodec::parse_request_strict(&h_raw).unwrap(), h_req);

        assert!(SystemOneCodec::parse_request_strict(r#"{"model":"m","model":"m2","questions":{"q-1":{"type":"noul","instructions":"i","criteria":{"false":"f","true":"t"}}}}"#).is_err());
        assert!(SystemOneCodec::parse_request_strict(r#"{"model":"m","questions":{"q-1":{"type":"freeform","instructions":"i","criteria":["a","b"]}}}"#).is_err());
        assert!(SystemOneCodec::parse_request_strict(r#"{"model":"m","questions":{"q-1":{"type":"choice","instructions":"i","criteria":{"only":"one"}}}}"#).is_err());
        assert!(SystemOneCodec::parse_request_strict(r#"{"model":"m","questions":{"q-1":{"type":"score","instructions":"i","criteria":["0","1","2","3","4","5","6","7","8","9","10"]}}}"#).is_err());

        // Anti-broadcast negative control
        let mut bcast = SystemOneAnswerBuilder::new(&req);
        bcast
            .record_independent_answer(
                "q-01",
                "shared_tok",
                SystemOneQuestionAnswer::Choice {
                    probabilities: BTreeMap::from([("a".into(), 0.8), ("b".into(), 0.2)]),
                    selected: Some("a".into()),
                },
            )
            .unwrap();
        assert!(
            bcast
                .record_independent_answer(
                    "q-02",
                    "shared_tok",
                    SystemOneQuestionAnswer::Choice {
                        probabilities: BTreeMap::from([("b".into(), 0.8), ("c".into(), 0.2)]),
                        selected: Some("b".into())
                    }
                )
                .is_err()
        );

        // Anti-uniform-backfill negative control
        let mut partial = SystemOneAnswerBuilder::new(&req);
        partial
            .record_independent_answer(
                "q-01",
                "ev1",
                SystemOneQuestionAnswer::Choice {
                    probabilities: BTreeMap::from([("a".into(), 0.75), ("b".into(), 0.25)]),
                    selected: Some("a".into()),
                },
            )
            .unwrap();
        assert!(
            partial
                .build(SystemOneUsage {
                    input: 10,
                    output: 4
                })
                .is_err()
        );

        let mut ok_b = SystemOneAnswerBuilder::new(&req);
        ok_b.record_independent_answer(
            "q-01",
            "ev1",
            SystemOneQuestionAnswer::Choice {
                probabilities: BTreeMap::from([("a".into(), 0.75), ("b".into(), 0.25)]),
                selected: Some("a".into()),
            },
        )
        .unwrap();
        ok_b.record_independent_answer(
            "q-02",
            "ev2",
            SystemOneQuestionAnswer::Choice {
                probabilities: BTreeMap::from([("b".into(), 0.15), ("c".into(), 0.85)]),
                selected: Some("c".into()),
            },
        )
        .unwrap();
        ok_b.record_independent_answer(
            "q-03",
            "ev3",
            SystemOneQuestionAnswer::Score {
                probabilities: vec![0.1, 0.3, 0.6],
                expected_score: 2.5,
            },
        )
        .unwrap();
        ok_b.record_independent_answer(
            "q-04",
            "ev4",
            SystemOneQuestionAnswer::Noul {
                p_false: 0.2,
                p_true: 0.8,
            },
        )
        .unwrap();
        let resp = ok_b
            .build(SystemOneUsage {
                input: 42,
                output: 12,
            })
            .unwrap();
        let resp_json = SystemOneCodec::encode_response_canonical(&resp).unwrap();
        assert_eq!(
            SystemOneCodec::parse_response_strict(&resp_json, &req).unwrap(),
            resp
        );
    }

    #[test]
    fn a_n1_02_outbound_ledger_zero_send_on_refusal_q3_timeout_abort_and_single_retry() {
        let qs = vec![
            ("q-01".to_string(), r#"{"q":1}"#.to_string()),
            ("q-02".to_string(), r#"{"q":2}"#.to_string()),
            ("q-03".to_string(), r#"{"q":3}"#.to_string()),
        ];
        let mut wire_calls = 0_usize;
        let mut remote =
            PrxOutboundAttemptLedger::try_new(300, 1024, 10, 20, false, false).unwrap();
        let r0 = remote.execute_multi_question_group(&qs, false, |_, _, _, _| {
            wire_calls += 1;
            PrxTransportResult::Ok {
                value: 1_u32,
                duration_ms: 10,
            }
        });
        assert!(
            r0.refused_pre_send
                && r0.group_answers.is_none()
                && wire_calls == 0
                && remote.attempts_sent() == 0
        );

        let mut sec = PrxOutboundAttemptLedger::try_new(300, 1024, 10, 20, true, false).unwrap();
        let r_sec = sec.execute_multi_question_group(
            &[("q-01".into(), "Authorization: Bearer secret".into())],
            false,
            |_, _, _, _| {
                wire_calls += 1;
                PrxTransportResult::Ok {
                    value: 1_u32,
                    duration_ms: 10,
                }
            },
        );
        assert!(r_sec.refused_pre_send && wire_calls == 0 && sec.attempts_sent() == 0);

        // Question 3 timeout -> whole group aborts with None!
        let mut q3 = PrxOutboundAttemptLedger::try_new(200, 1024, 10, 20, true, false).unwrap();
        let r_q3 = q3.execute_multi_question_group(&qs, false, |qid, _, _, _| {
            if qid == "q-03" {
                PrxTransportResult::Timeout { duration_ms: 80 }
            } else {
                PrxTransportResult::Ok {
                    value: qid.to_string(),
                    duration_ms: 30,
                }
            }
        });
        assert!(r_q3.group_answers.is_none() && r_q3.attempts_sent == 3 && r_q3.elapsed_ms == 140);

        // At-most-once loopback retry
        let mut ret = PrxOutboundAttemptLedger::try_new(200, 1024, 15, 25, true, false).unwrap();
        let r_ret = ret.execute_multi_question_group(&qs[..2], false, |qid, _, _, is_retry| {
            if qid == "q-01" && !is_retry {
                PrxTransportResult::RetryableTransportError {
                    duration_ms: 20,
                    reason: "reset".into(),
                }
            } else {
                PrxTransportResult::Ok {
                    value: format!("ok_{qid}"),
                    duration_ms: 25,
                }
            }
        });
        assert_eq!(r_ret.group_answers.as_ref().map(BTreeMap::len), Some(2));
        assert_eq!(r_ret.attempts_sent, 3);
        assert_eq!(ret.retries_used, 1);
    }

    #[test]
    fn bound_action_instance_preserves_identity_and_blocks_stale_execution() {
        let b = BoundActionInstance {
            action_id: "act_job_9".into(),
            capability_ref: "cap.ci.read_log".into(),
            operation: "read_log".into(),
            object_ref: "job-9".into(),
            object_version: "v4".into(),
            args_digest: "a".repeat(64),
            opaque_sensitive_ref: Some("opaque:tok-9812".into()),
            catalog_generation: "cat-9".into(),
            policy_version: "pol-r2".into(),
            step_id: "step-3".into(),
            snapshot_revision: 7,
        };
        assert_eq!(b.binding_digest().unwrap().len(), 64);
        assert!(
            b.verify_live_execution_gate(7, "cat-9", "pol-r2", "step-3", "v4", &"a".repeat(64))
                .is_ok()
        );
        assert!(
            b.verify_live_execution_gate(8, "cat-9", "pol-r2", "step-3", "v4", &"a".repeat(64))
                .is_err()
        );
    }
}

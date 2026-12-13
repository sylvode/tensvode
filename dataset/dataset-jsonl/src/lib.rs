//! `tensvode-dataset-jsonl` — Streaming security log JSONL & TSV parser with RFC-8259 string
//! unescaping, schema enforcement, control-byte sanitization, and row-level quarantine.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_dataset_core::{DatasetSplit, SecurityTrainingSample};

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

    // Replace NUL control bytes with escaped hex `\x00` so downstream C/log consumers stay safe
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
        .map(|s| s.into_bytes());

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
}

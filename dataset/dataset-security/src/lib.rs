//! `tensvode-dataset-security` — Security-domain training corpus processors: pre-ingest secret/PII
//! scrubbing, non-executable malware payload defanging/isolation, label-domain validation, and
//! synthetic adversarial corpus generation.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_dataset_core::{DatasetSplit, SecurityTrainingSample};

pub const SECRET_PLACEHOLDER: &str = "<REDACTED_SECRET>";
pub const EMAIL_PLACEHOLDER: &str = "<REDACTED_EMAIL>";

#[must_use]
pub fn build_synthetic_security_corpus(
    count: usize,
    split: DatasetSplit,
    base_ts: u64,
) -> Vec<SecurityTrainingSample> {
    let templates: [(&[u8], usize); 4] = [
        (
            b"INFO systemd[1]: Started daily apt download activities.",
            0,
        ),
        (
            b"ALERT sshd[4412]: Failed password for root from 198.51.100.77 port 51234",
            1,
        ),
        (b"WARN waf: GET /login?user=admin'%20OR%201=1-- HTTP/1.1", 2),
        (
            b"DLP secret_scan: api_key=tv_live_99887766554433221100 exposed",
            3,
        ),
    ];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let (tpl, lbl) = templates[i % templates.len()];
        out.push(SecurityTrainingSample {
            sample_id: (i as u64) + 1,
            event_group_id: format!("sec-evt-{split:?}-{i}"),
            timestamp_epoch_sec: base_ts + (i as u64) * 10,
            split,
            raw_bytes: tpl.to_vec(),
            class_label: lbl,
            positive_pair_bytes: None,
        });
    }
    out
}

/// Pre-ingest sanitizer scrubbing live API tokens (`tv_live_*`, `sk-*`, `AKIA*`, `ghp_*`) and email
/// addresses so real credentials never enter training checkpoints or model memorization!
#[must_use]
pub fn scrub_pre_ingest_secrets_and_pii(raw_text: &str) -> String {
    let secret_prefixes = ["tv_live_", "sk-", "AKIA", "ghp_", "Bearer "];
    let mut out = String::with_capacity(raw_text.len());
    for token in raw_text.split_inclusive(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';')
    {
        let (core, trail) = match token.char_indices().next_back() {
            Some((idx, ch)) if ch.is_ascii_whitespace() || ch == ',' || ch == ';' => {
                (&token[..idx], &token[idx..])
            }
            _ => (token, ""),
        };

        if let Some((lhs, rhs)) = core.split_once('=') {
            if secret_prefixes.iter().any(|p| rhs.starts_with(p)) && rhs.len() >= 10 {
                out.push_str(lhs);
                out.push('=');
                out.push_str(SECRET_PLACEHOLDER);
                out.push_str(trail);
                continue;
            }
            if looks_like_email(rhs) {
                out.push_str(lhs);
                out.push('=');
                out.push_str(EMAIL_PLACEHOLDER);
                out.push_str(trail);
                continue;
            }
        }
        if secret_prefixes
            .iter()
            .any(|p| core.starts_with(p) && core.len() >= p.len() + 6)
        {
            if core.starts_with("Bearer ") {
                out.push_str("Bearer ");
            }
            out.push_str(SECRET_PLACEHOLDER);
            out.push_str(trail);
            continue;
        }
        if looks_like_email(core) {
            out.push_str(EMAIL_PLACEHOLDER);
            out.push_str(trail);
            continue;
        }
        out.push_str(core);
        out.push_str(trail);
    }
    out
}

fn looks_like_email(tok: &str) -> bool {
    let Some((user, domain)) = tok.split_once('@') else {
        return false;
    };
    !user.is_empty()
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && user
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "._+-".contains(c))
}

/// Encapsulates potentially hostile binary/script malware payloads into a deterministic, non-executable
/// hex-framed & URI-defanged training envelope (`http://` -> `hxxp://`, `<TV_NONEXEC_PAYLOAD hex="...">`)
/// preventing accidental execution by eval/notebook/shell pipelines.
#[must_use]
pub fn encapsulate_non_executable_payload(raw_payload: &[u8]) -> Vec<u8> {
    if let Ok(utf8) = std::str::from_utf8(raw_payload) {
        if utf8.bytes().all(|b| b.is_ascii_graphic() || b == b' ') {
            let defanged = utf8
                .replace("http://", "hxxp://")
                .replace("https://", "hxxps://")
                .replace("<script", "<defanged_script");
            return format!("<TV_SAFE_TEXT>{defanged}</TV_SAFE_TEXT>").into_bytes();
        }
    }
    let mut hex = String::with_capacity(raw_payload.len() * 2);
    for &b in raw_payload {
        use core::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    format!(
        "<TV_NONEXEC_HEX len=\"{}\">{hex}</TV_NONEXEC_HEX>",
        raw_payload.len()
    )
    .into_bytes()
}

/// Audits that every sample's `class_label < num_classes` and `raw_bytes` is non-empty.
pub fn validate_security_label_domain(
    samples: &[SecurityTrainingSample],
    num_classes: usize,
) -> CoreResult<()> {
    if num_classes < 2 {
        return Err(CoreError::Config(
            "security classifier requires num_classes >= 2",
        ));
    }
    for s in samples {
        if s.raw_bytes.is_empty() {
            return Err(CoreError::Config(
                "empty raw_bytes in security training sample",
            ));
        }
        if s.class_label >= num_classes {
            return Err(CoreError::Config(
                "security sample class_label exceeds declared taxonomy num_classes",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn scrubs_live_secrets_and_emails_and_defangs_hostile_payloads() {
        let log =
            "user=alice@corp.example.org key=tv_live_abcdef0123456789 token=sk-9876543210abcdef";
        let clean = scrub_pre_ingest_secrets_and_pii(log);
        assert!(!clean.contains("alice@corp.example.org"));
        assert!(!clean.contains("tv_live_abcdef"));
        assert!(!clean.contains("sk-987654"));
        assert!(clean.contains(SECRET_PLACEHOLDER));
        assert!(clean.contains(EMAIL_PLACEHOLDER));

        let xss = encapsulate_non_executable_payload(b"<script src=\"http://evil.example/a.js\">");
        let xss_str = String::from_utf8(xss).unwrap();
        assert!(xss_str.contains("hxxp://evil.example"));
        assert!(xss_str.contains("<defanged_script"));

        let elf_stub = encapsulate_non_executable_payload(&[0x7f, b'E', b'L', b'F', 0x02, 0x00]);
        assert!(
            String::from_utf8(elf_stub)
                .unwrap()
                .starts_with("<TV_NONEXEC_HEX")
        );
    }
}

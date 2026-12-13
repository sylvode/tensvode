//! `tensvode-decode-stream` — Incremental UTF-8 detokenization with multi-token stop-string
//! holdback window, `PrivateTainted` tail KV page marking on stop-string crop, and EOF `U+FFFD`
//! lossy flush parity with `String::from_utf8_lossy`.

use tensvode_core_traits::IncrementalDetokenizer;
use tensvode_decode_core::FinishReason;
use tensvode_kv_core::PageShareEligibility;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamChunk {
    pub delta_text: String,
    pub stop_matched: bool,
    pub finish_reason: Option<FinishReason>,
    pub tail_page_eligibility: PageShareEligibility,
}

/// Stateful streaming guard holding back any suffix that is a proper prefix of any stop string,
/// preventing partial stop-string leakage across token boundaries and tainting tail KV pages
/// if a stop string crops already-materialized tokens!
pub struct StopStringStreamController<D: IncrementalDetokenizer> {
    detok: D,
    stop_strings: Vec<String>,
    holdback_buf: String,
    stopped: bool,
    tail_eligibility: PageShareEligibility,
}

impl<D: IncrementalDetokenizer> StopStringStreamController<D> {
    pub fn new(detok: D, stop_strings: Vec<String>) -> Self {
        let filtered: Vec<String> = stop_strings.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            detok,
            stop_strings: filtered,
            holdback_buf: String::new(),
            stopped: false,
            tail_eligibility: PageShareEligibility::CleanShareable,
        }
    }

    #[must_use]
    pub const fn tail_page_eligibility(&self) -> PageShareEligibility {
        self.tail_eligibility
    }

    pub fn push_token_bytes(&mut self, raw_bytes: &[u8]) -> StreamChunk {
        if self.stopped {
            return StreamChunk {
                delta_text: String::new(),
                stop_matched: true,
                finish_reason: Some(FinishReason::StopString),
                tail_page_eligibility: self.tail_eligibility,
            };
        }
        let decoded = self.detok.push_token_bytes(raw_bytes);
        self.holdback_buf.push_str(&decoded);
        self.evaluate_holdback(false)
    }

    /// Flushes remaining held-back text and any incomplete trailing UTF-8 bytes (`U+FFFD`) at normal EOF.
    pub fn finish_eof(&mut self) -> StreamChunk {
        if self.stopped {
            return StreamChunk {
                delta_text: String::new(),
                stop_matched: true,
                finish_reason: Some(FinishReason::StopString),
                tail_page_eligibility: self.tail_eligibility,
            };
        }
        let tail_lossy = self.detok.finish_lossy();
        self.holdback_buf.push_str(&tail_lossy);
        self.evaluate_holdback(true)
    }

    fn evaluate_holdback(&mut self, is_eof: bool) -> StreamChunk {
        // 1. Check earliest complete stop-string match inside `holdback_buf`
        let mut earliest_match: Option<usize> = None;
        for stop in &self.stop_strings {
            if let Some(idx) = self.holdback_buf.find(stop.as_str()) {
                earliest_match = Some(earliest_match.map_or(idx, |cur| cur.min(idx)));
            }
        }
        if let Some(crop_pos) = earliest_match {
            let safe_emit = self.holdback_buf[..crop_pos].to_string();
            self.holdback_buf.clear();
            self.stopped = true;
            // Invariant: stop-string crop invalidates tail KV page from public/shared reuse!
            self.tail_eligibility = PageShareEligibility::PrivateTainted;
            return StreamChunk {
                delta_text: safe_emit,
                stop_matched: true,
                finish_reason: Some(FinishReason::StopString),
                tail_page_eligibility: self.tail_eligibility,
            };
        }

        if is_eof || self.stop_strings.is_empty() {
            let all = std::mem::take(&mut self.holdback_buf);
            return StreamChunk {
                delta_text: all,
                stop_matched: false,
                finish_reason: None,
                tail_page_eligibility: self.tail_eligibility,
            };
        }

        // 2. Compute longest suffix of `holdback_buf` that is a proper prefix of any stop string
        let mut max_keep_suffix = 0_usize;
        for stop in &self.stop_strings {
            let max_check = stop.len().saturating_sub(1).min(self.holdback_buf.len());
            for suffix_len in (1..=max_check).rev() {
                let start = self.holdback_buf.len() - suffix_len;
                if self.holdback_buf.is_char_boundary(start)
                    && stop.starts_with(&self.holdback_buf[start..])
                {
                    if suffix_len > max_keep_suffix {
                        max_keep_suffix = suffix_len;
                    }
                    break;
                }
            }
        }

        let emit_end = self.holdback_buf.len() - max_keep_suffix;
        let emitted = self.holdback_buf[..emit_end].to_string();
        self.holdback_buf.drain(..emit_end);
        StreamChunk {
            delta_text: emitted,
            stop_matched: false,
            finish_reason: None,
            tail_page_eligibility: self.tail_eligibility,
        }
    }
}

/// Production incremental byte-to-UTF-8 decoder matching `String::from_utf8_lossy` at EOF.
#[derive(Clone, Debug, Default)]
pub struct Utf8StreamDetokenizer {
    buf: Vec<u8>,
}

impl Utf8StreamDetokenizer {
    #[must_use]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }
}

impl IncrementalDetokenizer for Utf8StreamDetokenizer {
    fn push_token_bytes(&mut self, raw_bytes: &[u8]) -> String {
        self.buf.extend_from_slice(raw_bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.buf.clear();
                    break;
                }
                Err(e) => {
                    let v = e.valid_up_to();
                    if v > 0 {
                        if let Ok(p) = std::str::from_utf8(&self.buf[..v]) {
                            out.push_str(p);
                        }
                        self.buf.drain(..v);
                    }
                    match e.error_len() {
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.buf.drain(..bad);
                        }
                        None => break,
                    }
                }
            }
        }
        out
    }

    fn finish_lossy(&mut self) -> String {
        if self.buf.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestLossyDetok {
        buf: Vec<u8>,
    }

    impl TestLossyDetok {
        fn new() -> Self {
            Self { buf: Vec::new() }
        }
    }

    impl IncrementalDetokenizer for TestLossyDetok {
        fn push_token_bytes(&mut self, bytes: &[u8]) -> String {
            self.buf.extend_from_slice(bytes);
            let mut out = String::new();
            loop {
                match std::str::from_utf8(&self.buf) {
                    Ok(valid) => {
                        out.push_str(valid);
                        self.buf.clear();
                        break;
                    }
                    Err(e) => {
                        let v = e.valid_up_to();
                        if v > 0 {
                            if let Ok(p) = std::str::from_utf8(&self.buf[..v]) {
                                out.push_str(p);
                            }
                            self.buf.drain(..v);
                        }
                        match e.error_len() {
                            Some(bad) => {
                                out.push('\u{FFFD}');
                                self.buf.drain(..bad);
                            }
                            None => break,
                        }
                    }
                }
            }
            out
        }

        fn finish_lossy(&mut self) -> String {
            if self.buf.is_empty() {
                return String::new();
            }
            let s = String::from_utf8_lossy(&self.buf).into_owned();
            self.buf.clear();
            s
        }
    }

    #[test]
    fn cross_token_stop_string_never_leaks_and_taints_tail_page() {
        let mut ctrl =
            StopStringStreamController::new(TestLossyDetok::new(), vec!["</ALERT>".to_string()]);
        let c1 = ctrl.push_token_bytes(b"safe</AL");
        // Must hold back `</AL` and only emit `safe`!
        assert_eq!(c1.delta_text, "safe");
        assert!(!c1.stop_matched);
        assert_eq!(
            c1.tail_page_eligibility,
            PageShareEligibility::CleanShareable
        );

        let c2 = ctrl.push_token_bytes(b"ERT>trailing_secret");
        assert_eq!(c2.delta_text, "");
        assert!(c2.stop_matched);
        assert_eq!(c2.finish_reason, Some(FinishReason::StopString));
        assert_eq!(
            c2.tail_page_eligibility,
            PageShareEligibility::PrivateTainted
        );
    }

    #[test]
    fn split_multibyte_utf8_and_truncated_eof_match_batch_lossy_utf8() {
        // Split 4-byte emoji 🚀 [0xF0, 0x9F, 0x9A, 0x80] across 3 chunks + truncated trailing [0xE4, 0xB8]
        let chunks: [&[u8]; 4] = [&[0xF0], &[0x9F, 0x9A], &[0x80, b'!'], &[0xE4, 0xB8]];
        let mut all_raw = Vec::new();
        let mut streamed = String::new();
        let mut ctrl = StopStringStreamController::new(TestLossyDetok::new(), Vec::new());
        for ch in chunks {
            all_raw.extend_from_slice(ch);
            streamed.push_str(&ctrl.push_token_bytes(ch).delta_text);
        }
        streamed.push_str(&ctrl.finish_eof().delta_text);
        let batch = String::from_utf8_lossy(&all_raw).into_owned();
        assert_eq!(streamed, batch);
        assert_eq!(streamed, "🚀!\u{FFFD}");
    }
}

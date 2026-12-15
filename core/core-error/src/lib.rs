//! `tensvode-core-error` — Matchable error taxonomy across inference, composition,
//! and training subsystems.

use std::fmt;
use tensvode_core_types::DeviceId;

/// Deterministic 14-variant error code taxonomy for `tv-compose/v1` graph validation,
/// compilation, execution, and hot-swap governance (CLI exit codes `10..=23`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComposeErrorCode {
    /// Circular data/control dependency detected in `GraphSpec` (`E_GRAPH_CYCLE`, exit 10).
    GraphCycle,
    /// Reference to an undeclared value, node, or region identifier (`E_VALUE_UNKNOWN`, exit 11).
    ValueUnknown,
    /// Incompatible port dtype, shape, semantic tag, norm stage, or pos encoding (`E_PORT_SEMANTICS`, exit 12).
    PortSemantics,
    /// Conflicting weight slice, alias group, or quant superblock boundary (`E_WEIGHT_ALIAS`, exit 13).
    WeightAlias,
    /// Weight content SHA-256 or tokenizer digest mismatch (`E_WEIGHT_DIGEST`, exit 14).
    WeightDigest,
    /// Incompatible or aliased recurrent/KV state slot semantics (`E_STATE_INCOMPATIBLE`, exit 15).
    StateIncompatible,
    /// Unsupported loop depth or variable-depth policy violation (`E_DEPTH_UNSUPPORTED`, exit 16).
    DepthUnsupported,
    /// Observer tap byte budget or capture limit exceeded (`E_TAP_LIMIT`, exit 17).
    TapLimit,
    /// Requested capability or training tier not supported on target backend (`E_BACKEND_CAP`, exit 18).
    BackendCap,
    /// Disallowed implicit fallback to another backend (`E_BACKEND_FALLBACK`, exit 19).
    BackendFallback,
    /// Model family not supported for requested composition operation (`E_FAMILY_UNSUPPORTED`, exit 20).
    FamilyUnsupported,
    /// Unpinned or drifted `TV_*` environment snapshot during execution (`E_ENV_UNPINNED`, exit 21).
    EnvUnpinned,
    /// Runtime latency, memory, or loop compute budget exceeded (`E_BUDGET`, exit 22).
    BudgetExceeded,
    /// Stale hot-swap snapshot generation or mismatched approval digest (`E_STALE_SNAPSHOT`, exit 23).
    StaleSnapshot,
}

impl ComposeErrorCode {
    /// Stable machine-readable `E_*` identifier.
    #[must_use]
    pub const fn code_str(self) -> &'static str {
        match self {
            Self::GraphCycle => "E_GRAPH_CYCLE",
            Self::ValueUnknown => "E_VALUE_UNKNOWN",
            Self::PortSemantics => "E_PORT_SEMANTICS",
            Self::WeightAlias => "E_WEIGHT_ALIAS",
            Self::WeightDigest => "E_WEIGHT_DIGEST",
            Self::StateIncompatible => "E_STATE_INCOMPATIBLE",
            Self::DepthUnsupported => "E_DEPTH_UNSUPPORTED",
            Self::TapLimit => "E_TAP_LIMIT",
            Self::BackendCap => "E_BACKEND_CAP",
            Self::BackendFallback => "E_BACKEND_FALLBACK",
            Self::FamilyUnsupported => "E_FAMILY_UNSUPPORTED",
            Self::EnvUnpinned => "E_ENV_UNPINNED",
            Self::BudgetExceeded => "E_BUDGET",
            Self::StaleSnapshot => "E_STALE_SNAPSHOT",
        }
    }

    /// Stable CLI process exit code (`10..=23`) corresponding to this error variant.
    #[must_use]
    pub const fn exit_code(self) -> u8 {
        match self {
            Self::GraphCycle => 10,
            Self::ValueUnknown => 11,
            Self::PortSemantics => 12,
            Self::WeightAlias => 13,
            Self::WeightDigest => 14,
            Self::StateIncompatible => 15,
            Self::DepthUnsupported => 16,
            Self::TapLimit => 17,
            Self::BackendCap => 18,
            Self::BackendFallback => 19,
            Self::FamilyUnsupported => 20,
            Self::EnvUnpinned => 21,
            Self::BudgetExceeded => 22,
            Self::StaleSnapshot => 23,
        }
    }

    /// All 14 canonical error codes in ascending exit-code order.
    pub const ALL: [Self; 14] = [
        Self::GraphCycle,
        Self::ValueUnknown,
        Self::PortSemantics,
        Self::WeightAlias,
        Self::WeightDigest,
        Self::StateIncompatible,
        Self::DepthUnsupported,
        Self::TapLimit,
        Self::BackendCap,
        Self::BackendFallback,
        Self::FamilyUnsupported,
        Self::EnvUnpinned,
        Self::BudgetExceeded,
        Self::StaleSnapshot,
    ];
}

impl fmt::Display for ComposeErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code_str())
    }
}

/// Structured runtime diagnostic payload carried by [`CoreError::Compose`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposeDiagnostic {
    pub code: ComposeErrorCode,
    pub graph_digest: String,
    pub node_or_region: Option<String>,
    pub port_or_state: Option<String>,
    pub expected: String,
    pub actual: String,
    pub fix_hint: &'static str,
}

impl ComposeDiagnostic {
    /// Builds a structured composition diagnostic.
    #[must_use]
    pub fn new(
        code: ComposeErrorCode,
        graph_digest: impl Into<String>,
        node_or_region: Option<String>,
        port_or_state: Option<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        fix_hint: &'static str,
    ) -> Self {
        Self {
            code,
            graph_digest: graph_digest.into(),
            node_or_region,
            port_or_state,
            expected: expected.into(),
            actual: actual.into(),
            fix_hint,
        }
    }

    /// Serializes this diagnostic as canonical deterministic JSON.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::with_capacity(256);
        out.push('{');
        out.push_str("\"actual\":");
        push_json_escaped(&mut out, &self.actual);
        out.push_str(",\"code\":");
        push_json_escaped(&mut out, self.code.code_str());
        out.push_str(",\"exit_code\":");
        out.push_str(&self.code.exit_code().to_string());
        out.push_str(",\"expected\":");
        push_json_escaped(&mut out, &self.expected);
        out.push_str(",\"fix_hint\":");
        push_json_escaped(&mut out, self.fix_hint);
        out.push_str(",\"graph_digest\":");
        push_json_escaped(&mut out, &self.graph_digest);
        out.push_str(",\"node_or_region\":");
        match &self.node_or_region {
            Some(v) => push_json_escaped(&mut out, v),
            None => out.push_str("null"),
        }
        out.push_str(",\"port_or_state\":");
        match &self.port_or_state {
            Some(v) => push_json_escaped(&mut out, v),
            None => out.push_str("null"),
        }
        out.push('}');
        out
    }
}

impl fmt::Display for ComposeDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (exit {}): expected {}, got {}",
            self.code.code_str(),
            self.code.exit_code(),
            self.expected,
            self.actual
        )?;
        if let Some(ref nr) = self.node_or_region {
            write!(f, " at node/region `{nr}`")?;
        }
        if let Some(ref ps) = self.port_or_state {
            write!(f, " port/state `{ps}`")?;
        }
        if !self.graph_digest.is_empty() {
            write!(f, " [graph={}]", self.graph_digest)?;
        }
        write!(f, "; hint: {}", self.fix_hint)
    }
}

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let code = c as u32;
                let _ = fmt::Write::write_fmt(out, format_args!("\\u{code:04x}"));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Canonical error categories shared across all Tensvode subsystems.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreError {
    Config(&'static str),
    ArtifactVerify(&'static str),
    ArtifactCorrupted(&'static str),
    InputLengthExceeded {
        actual_tokens: usize,
        max_window: usize,
    },
    GrammarDeadlock(&'static str),
    NumericalFault(&'static str),
    InvalidLayout(&'static str),
    ResourceExhausted(&'static str),
    Cancelled(&'static str),
    DeviceFault {
        device: DeviceId,
        reason: &'static str,
    },
    HandlePoisoned(&'static str),
    WouldDeadlock(&'static str),
    IoError(String),
    Unsupported(&'static str),
    Compose(Box<ComposeDiagnostic>),
}

impl CoreError {
    /// Constructs a boxed [`CoreError::Compose`] diagnostic without bloating `sizeof(CoreError)`.
    #[must_use]
    pub fn compose(diag: ComposeDiagnostic) -> Self {
        Self::Compose(Box::new(diag))
    }

    /// Returns the structured [`ComposeErrorCode`] if this is a composition diagnostic.
    #[must_use]
    pub fn compose_code(&self) -> Option<ComposeErrorCode> {
        match self {
            Self::Compose(diag) => Some(diag.code),
            _ => None,
        }
    }

    /// Maps any `CoreError` to the stable `tv compose` / `tv-train compose` CLI exit code.
    #[must_use]
    pub fn cli_exit_code(&self) -> u8 {
        match self {
            Self::Compose(diag) => diag.code.exit_code(),
            Self::Config(_) | Self::InvalidLayout(_) => 2,
            Self::ArtifactVerify(_) | Self::ArtifactCorrupted(_) => 3,
            Self::ResourceExhausted(_) | Self::InputLengthExceeded { .. } => 5,
            _ => 1,
        }
    }
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(msg) => write!(f, "configuration error: {msg}"),
            Self::ArtifactVerify(msg) => {
                write!(f, "artifact signature/digest verification failed: {msg}")
            }
            Self::ArtifactCorrupted(msg) => write!(f, "corrupted or out-of-bounds artifact: {msg}"),
            Self::InputLengthExceeded {
                actual_tokens,
                max_window,
            } => {
                write!(
                    f,
                    "input length {actual_tokens} exceeds max window {max_window}"
                )
            }
            Self::GrammarDeadlock(msg) => write!(f, "grammar mask left zero legal tokens: {msg}"),
            Self::NumericalFault(msg) => write!(f, "numerical invariant fault: {msg}"),
            Self::InvalidLayout(msg) => write!(f, "invalid tensor view/ragged layout: {msg}"),
            Self::ResourceExhausted(msg) => write!(f, "resource budget exhausted: {msg}"),
            Self::Cancelled(msg) => write!(f, "operation cancelled: {msg}"),
            Self::DeviceFault { device, reason } => write!(f, "device fault on {device}: {reason}"),
            Self::HandlePoisoned(msg) => write!(f, "handle poisoned by caught panic: {msg}"),
            Self::WouldDeadlock(msg) => write!(f, "re-entrant blocking call would deadlock: {msg}"),
            Self::IoError(msg) => write!(f, "I/O failure: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported capability: {msg}"),
            Self::Compose(diag) => write!(f, "{diag}"),
        }
    }
}

impl std::error::Error for CoreError {}

pub type CoreResult<T> = Result<T, CoreError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compose_error_codes_span_exit_10_to_23_uniquely() {
        for (idx, code) in ComposeErrorCode::ALL.iter().enumerate() {
            assert_eq!(code.exit_code(), 10 + idx as u8);
            assert!(code.code_str().starts_with("E_"));
            let diag = ComposeDiagnostic::new(
                *code,
                "abc123",
                Some("blk.3".to_string()),
                Some("hidden".to_string()),
                "FP32",
                "INT8",
                "insert explicit cast",
            );
            let err = CoreError::compose(diag);
            assert_eq!(err.compose_code(), Some(*code));
            assert_eq!(err.cli_exit_code(), code.exit_code());
            let json = match &err {
                CoreError::Compose(d) => d.to_canonical_json(),
                _ => String::new(),
            };
            assert!(json.contains(code.code_str()));
            assert!(json.contains("\"exit_code\":"));
        }
    }
}

//! `tensvode-core-error` — Matchable error taxonomy across inference and training subsystems.

use std::fmt;
use tensvode_core_types::DeviceId;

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
        }
    }
}

impl std::error::Error for CoreError {}

pub type CoreResult<T> = Result<T, CoreError>;

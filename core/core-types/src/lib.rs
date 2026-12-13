//! `tensvode-core-types` — Strongly-typed identifiers, byte/token units, and checked arithmetic.

use std::fmt;
use std::num::NonZeroU64;

macro_rules! define_id {
    ($name:ident, $inner:ty) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
        pub struct $name(pub $inner);

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", stringify!($name), self.0)
            }
        }
    };
}

define_id!(DeviceId, u16);
define_id!(PageId, u32);
define_id!(SeqId, u64);
define_id!(RequestId, u64);
define_id!(CandidateId, u64);
define_id!(ParamId, u32);
define_id!(TokenId, u32);
define_id!(AllocationId, u64);

/// Multi-tenant cache isolation domain identifier.
/// Domain `0` is reserved exclusively for operator-authorized immutable public prefixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IsolationDomainId(u64);

impl IsolationDomainId {
    /// Operator-authorized read-only public system prompt domain.
    #[must_use]
    pub const fn authorized_public() -> Self {
        Self(0)
    }

    /// Creates a private tenant isolation domain from a verified non-zero tenant ID.
    #[must_use]
    pub const fn private_tenant(id: NonZeroU64) -> Self {
        Self(id.get())
    }

    /// Fallible constructor rejecting `0` for tenant domains.
    #[must_use]
    pub const fn try_private(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(nz) => Some(Self(nz.get())),
            None => None,
        }
    }

    #[must_use]
    pub const fn is_public(self) -> bool {
        self.0 == 0
    }

    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Checked byte quantity preventing raw `usize` mix-ups with token counts or page indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ByteSize(pub usize);

impl ByteSize {
    #[must_use]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        match self.0.checked_add(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[must_use]
    pub const fn checked_mul(self, factor: usize) -> Option<Self> {
        match self.0.checked_mul(factor) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[must_use]
    pub const fn is_aligned_to(self, align: usize) -> bool {
        align.is_power_of_two() && (self.0 & (align - 1)) == 0
    }
}

/// Checked token count quantity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct TokenCount(pub usize);

impl TokenCount {
    #[must_use]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        match self.0.checked_add(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[must_use]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        match self.0.checked_sub(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
}

/// Half-open byte span `[start, end)` in original source input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ByteSpan {
    pub start: usize,
    pub end: usize,
    pub utf8_boundary_aligned: bool,
}

impl ByteSpan {
    /// Creates a checked half-open span against an original byte slice.
    #[must_use]
    pub fn checked_for_bytes(
        start: usize,
        end: usize,
        raw: &[u8],
        as_utf8_text: Option<&str>,
    ) -> Option<Self> {
        if start > end || end > raw.len() {
            return None;
        }
        let aligned = match as_utf8_text {
            Some(s) => s.is_char_boundary(start) && s.is_char_boundary(end),
            None => std::str::from_utf8(&raw[start..end]).is_ok(),
        };
        Some(Self {
            start,
            end,
            utf8_boundary_aligned: aligned,
        })
    }

    /// Expands `[start, end)` outward to nearest valid UTF-8 `char` boundaries on `&str` inputs.
    #[must_use]
    pub fn align_outward_to_str(mut start: usize, mut end: usize, text: &str) -> Option<Self> {
        if start > end || end > text.len() {
            return None;
        }
        while start > 0 && !text.is_char_boundary(start) {
            start -= 1;
        }
        while end < text.len() && !text.is_char_boundary(end) {
            end += 1;
        }
        Some(Self {
            start,
            end,
            utf8_boundary_aligned: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_span_utf8_alignment_expands_cleanly() {
        let s = "key\u{20AC}A\u{20AC}B";
        // '\u{20AC}' (Euro sign) starts at byte 7 and occupies bytes 7..10
        let aligned = ByteSpan::align_outward_to_str(8, 9, s);
        assert_eq!(
            aligned,
            Some(ByteSpan {
                start: 7,
                end: 10,
                utf8_boundary_aligned: true
            })
        );
        assert_eq!(&s[7..10], "\u{20AC}");
    }
}

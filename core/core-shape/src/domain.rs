//! Unified numeric, shape, mask, finiteness, and precision-policy domain guards (`B02`).
//!
//! Every validation failure carries both a distinct [`DomainViolationKind`] and an explicit
//! [`DomainLocation`] (`op`, `stage`, optional `axis` and element `index`) so callers and
//! verifiers can separate non-finite values, all-masked inputs, empty views, and integer overflow.

use std::error::Error;
use std::fmt;

use tensvode_core_error::CoreError;

/// Execution phase at which a mathematical or shape domain constraint failed (`B02`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MathOpStage {
    ShapeCheck,
    StrideCheck,
    MaskCheck,
    FiniteCheck,
    PrecisionPolicyCheck,
    Indexing,
    Reduction,
    Rounding,
    BudgetCheck,
}

impl MathOpStage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ShapeCheck => "shape_check",
            Self::StrideCheck => "stride_check",
            Self::MaskCheck => "mask_check",
            Self::FiniteCheck => "finite_check",
            Self::PrecisionPolicyCheck => "precision_policy_check",
            Self::Indexing => "indexing",
            Self::Reduction => "reduction",
            Self::Rounding => "rounding",
            Self::BudgetCheck => "budget_check",
        }
    }
}

/// Machine-readable location metadata attached to every [`DomainCheckError`] (`B02`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DomainLocation {
    pub op: &'static str,
    pub stage: MathOpStage,
    pub axis: Option<usize>,
    pub index: Option<usize>,
}

impl DomainLocation {
    #[must_use]
    pub const fn new(op: &'static str, stage: MathOpStage) -> Self {
        Self {
            op,
            stage,
            axis: None,
            index: None,
        }
    }

    #[must_use]
    pub const fn with_axis(mut self, axis: usize) -> Self {
        self.axis = Some(axis);
        self
    }

    #[must_use]
    pub const fn with_index(mut self, index: usize) -> Self {
        self.index = Some(index);
        self
    }
}

/// Specific class of non-finite IEEE-754 floating-point value observed during domain checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NonFiniteKind {
    NaN,
    PosInf,
    NegInf,
}

/// Distinct matchable violation taxonomy required by `B02` (never collapsed into a generic string).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DomainViolationKind {
    /// Non-finite IEEE-754 value (`NaN`, `+Inf`, `-Inf`) together with its raw bit pattern.
    NonFiniteValue { kind: NonFiniteKind, raw_bits: u64 },
    /// Every element of a mask or support set was masked out (zero legal candidates).
    AllMasked,
    /// A zero-element view/tensor was passed to an operation that requires non-empty input.
    EmptyView,
    /// Checked integer addition, multiplication, or narrowing conversion overflowed.
    ArithmeticOverflow,
    /// Rank exceeded limit or shape/stride ranks disagreed.
    InvalidRank,
    /// Mask length did not match the target axis or tensor length.
    InvalidMaskLength,
    /// Index, stride, or byte offset fell outside valid bounds.
    OutOfBounds,
    /// Precision, rounding, or subnormal policy parameters were contradictory or invalid.
    InvalidPrecisionPolicy,
}

impl DomainViolationKind {
    /// Stable canonical machine identifier for serialization and receipts.
    #[must_use]
    pub const fn code_str(self) -> &'static str {
        match self {
            Self::NonFiniteValue { .. } => "DOMAIN_NON_FINITE",
            Self::AllMasked => "DOMAIN_ALL_MASKED",
            Self::EmptyView => "DOMAIN_EMPTY_VIEW",
            Self::ArithmeticOverflow => "DOMAIN_ARITHMETIC_OVERFLOW",
            Self::InvalidRank => "DOMAIN_INVALID_RANK",
            Self::InvalidMaskLength => "DOMAIN_INVALID_MASK_LENGTH",
            Self::OutOfBounds => "DOMAIN_OUT_OF_BOUNDS",
            Self::InvalidPrecisionPolicy => "DOMAIN_INVALID_PRECISION_POLICY",
        }
    }
}

/// Structured domain validation failure carrying violation kind, operation stage, and coordinate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainCheckError {
    pub kind: DomainViolationKind,
    pub location: DomainLocation,
    pub detail: &'static str,
}

impl DomainCheckError {
    #[must_use]
    pub const fn new(
        kind: DomainViolationKind,
        location: DomainLocation,
        detail: &'static str,
    ) -> Self {
        Self {
            kind,
            location,
            detail,
        }
    }
}

impl fmt::Display for DomainCheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} at op={} stage={}",
            self.kind.code_str(),
            self.location.op,
            self.location.stage.as_str()
        )?;
        if let Some(axis) = self.location.axis {
            write!(f, " axis={axis}")?;
        }
        if let Some(idx) = self.location.index {
            write!(f, " index={idx}")?;
        }
        if let DomainViolationKind::NonFiniteValue { kind, raw_bits } = self.kind {
            write!(f, " non_finite={kind:?} bits=0x{raw_bits:016x}")?;
        }
        write!(f, ": {}", self.detail)
    }
}

impl Error for DomainCheckError {}

impl From<DomainCheckError> for CoreError {
    fn from(err: DomainCheckError) -> Self {
        match err.kind {
            DomainViolationKind::NonFiniteValue { .. }
            | DomainViolationKind::AllMasked
            | DomainViolationKind::ArithmeticOverflow => CoreError::NumericalFault(err.detail),
            DomainViolationKind::EmptyView
            | DomainViolationKind::InvalidRank
            | DomainViolationKind::InvalidMaskLength
            | DomainViolationKind::OutOfBounds => CoreError::InvalidLayout(err.detail),
            DomainViolationKind::InvalidPrecisionPolicy => CoreError::Config(err.detail),
        }
    }
}

/// Result alias for checked math/shape domain guards.
pub type DomainResult<T> = Result<T, DomainCheckError>;

/// Policy governing whether an all-masked input is rejected or accepted as an explicit empty support.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MaskPolicy {
    RequireAtLeastOneActive,
    AllowAllMasked,
}

/// Policy governing empty (`numel == 0`) views/slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EmptyViewPolicy {
    RejectEmpty,
    AllowEmpty,
}

/// Explicit rounding contract bound to numeric operators (`B02`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RoundingPolicy {
    ExactInteger,
    RoundToNearestEven,
    RoundToNearestEvenSaturating,
    RoundToNearestEvenNonSaturating,
    CeilPow2Ue8m0,
    RoundTowardZero,
}

/// Declared numeric execution precision contract (`B02`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrecisionPolicy {
    pub input_bits: u8,
    pub accum_bits: u8,
    pub output_bits: u8,
    pub rounding: RoundingPolicy,
    pub allow_subnormals: bool,
    pub flush_to_zero: bool,
    pub allow_fma: bool,
}

impl PrecisionPolicy {
    /// Validates internal consistency (e.g., `accum_bits >= output_bits`, cannot simultaneously
    /// require subnormals and flush subnormals to zero).
    pub fn validate(&self, op: &'static str) -> DomainResult<()> {
        let loc = DomainLocation::new(op, MathOpStage::PrecisionPolicyCheck);
        if self.input_bits == 0 || self.accum_bits == 0 || self.output_bits == 0 {
            return Err(DomainCheckError::new(
                DomainViolationKind::InvalidPrecisionPolicy,
                loc,
                "precision bit widths must be strictly positive",
            ));
        }
        if self.allow_subnormals && self.flush_to_zero {
            return Err(DomainCheckError::new(
                DomainViolationKind::InvalidPrecisionPolicy,
                loc,
                "precision policy cannot simultaneously preserve subnormals and flush-to-zero",
            ));
        }
        if self.accum_bits < self.output_bits {
            return Err(DomainCheckError::new(
                DomainViolationKind::InvalidPrecisionPolicy,
                loc,
                "accumulation bit width cannot be narrower than output bit width",
            ));
        }
        Ok(())
    }
}

/// Checked dimension product `dims[0] * dims[1] * ...` with exact overflow axis reporting.
pub fn checked_dim_product(dims: &[usize], op: &'static str) -> DomainResult<usize> {
    let mut acc = 1_usize;
    for (axis, &d) in dims.iter().enumerate() {
        acc = acc.checked_mul(d).ok_or_else(|| {
            DomainCheckError::new(
                DomainViolationKind::ArithmeticOverflow,
                DomainLocation::new(op, MathOpStage::ShapeCheck).with_axis(axis),
                "dimension element-count product overflowed usize",
            )
        })?;
    }
    Ok(acc)
}

/// Checked byte size `checked_dim_product(dims) * item_bytes`.
pub fn checked_byte_size(
    dims: &[usize],
    item_bytes: usize,
    op: &'static str,
) -> DomainResult<usize> {
    if item_bytes == 0 {
        return Err(DomainCheckError::new(
            DomainViolationKind::InvalidPrecisionPolicy,
            DomainLocation::new(op, MathOpStage::ShapeCheck),
            "item_bytes must be strictly positive",
        ));
    }
    let numel = checked_dim_product(dims, op)?;
    numel.checked_mul(item_bytes).ok_or_else(|| {
        DomainCheckError::new(
            DomainViolationKind::ArithmeticOverflow,
            DomainLocation::new(op, MathOpStage::ShapeCheck),
            "tensor byte size product overflowed usize",
        )
    })
}

/// Checked index addition `base + delta` with explicit upper bound validation (`< limit`).
pub fn checked_add_bounded(
    base: usize,
    delta: usize,
    limit: usize,
    op: &'static str,
) -> DomainResult<usize> {
    let sum = base.checked_add(delta).ok_or_else(|| {
        DomainCheckError::new(
            DomainViolationKind::ArithmeticOverflow,
            DomainLocation::new(op, MathOpStage::Indexing),
            "index addition overflowed usize",
        )
    })?;
    if sum >= limit {
        return Err(DomainCheckError::new(
            DomainViolationKind::OutOfBounds,
            DomainLocation::new(op, MathOpStage::Indexing).with_index(sum),
            "computed index is out of bounds",
        ));
    }
    Ok(sum)
}

/// Validates an empty-view policy on a dimension slice, returning checked `numel`.
pub fn check_view_non_empty(
    dims: &[usize],
    policy: EmptyViewPolicy,
    op: &'static str,
) -> DomainResult<usize> {
    let numel = checked_dim_product(dims, op)?;
    if numel == 0 && policy == EmptyViewPolicy::RejectEmpty {
        let zero_axis = dims.iter().position(|&d| d == 0);
        let mut loc = DomainLocation::new(op, MathOpStage::ShapeCheck);
        if let Some(ax) = zero_axis {
            loc = loc.with_axis(ax);
        }
        return Err(DomainCheckError::new(
            DomainViolationKind::EmptyView,
            loc,
            "empty tensor view is rejected by operator policy",
        ));
    }
    Ok(numel)
}

/// Validates a boolean mask (`true` = active/unmasked, `false` = masked out) and returns active count.
pub fn validate_bool_mask(
    mask: &[bool],
    expected_len: usize,
    policy: MaskPolicy,
    op: &'static str,
) -> DomainResult<usize> {
    if mask.len() != expected_len {
        return Err(DomainCheckError::new(
            DomainViolationKind::InvalidMaskLength,
            DomainLocation::new(op, MathOpStage::MaskCheck),
            "boolean mask length does not match expected axis length",
        ));
    }
    if mask.is_empty() {
        return Err(DomainCheckError::new(
            DomainViolationKind::EmptyView,
            DomainLocation::new(op, MathOpStage::MaskCheck),
            "boolean mask is empty",
        ));
    }
    let active = mask.iter().filter(|&&b| b).count();
    if active == 0 && policy == MaskPolicy::RequireAtLeastOneActive {
        return Err(DomainCheckError::new(
            DomainViolationKind::AllMasked,
            DomainLocation::new(op, MathOpStage::MaskCheck),
            "all mask positions are masked out (zero active entries)",
        ));
    }
    Ok(active)
}

/// Validates an additive attention/logit mask (`f32`): finite values are active, `-inf` is masked,
/// while `NaN` or `+inf` are rejected as `NonFiniteValue`, and all-`-inf` is rejected as `AllMasked`.
pub fn validate_additive_mask_f32(
    mask: &[f32],
    expected_len: usize,
    policy: MaskPolicy,
    op: &'static str,
) -> DomainResult<usize> {
    if mask.len() != expected_len {
        return Err(DomainCheckError::new(
            DomainViolationKind::InvalidMaskLength,
            DomainLocation::new(op, MathOpStage::MaskCheck),
            "additive mask length does not match expected axis length",
        ));
    }
    if mask.is_empty() {
        return Err(DomainCheckError::new(
            DomainViolationKind::EmptyView,
            DomainLocation::new(op, MathOpStage::MaskCheck),
            "additive mask is empty",
        ));
    }
    let mut active = 0_usize;
    for (idx, &v) in mask.iter().enumerate() {
        if v.is_nan() {
            return Err(DomainCheckError::new(
                DomainViolationKind::NonFiniteValue {
                    kind: NonFiniteKind::NaN,
                    raw_bits: u64::from(v.to_bits()),
                },
                DomainLocation::new(op, MathOpStage::MaskCheck).with_index(idx),
                "additive mask contains NaN",
            ));
        }
        if v.is_infinite() && v.is_sign_positive() {
            return Err(DomainCheckError::new(
                DomainViolationKind::NonFiniteValue {
                    kind: NonFiniteKind::PosInf,
                    raw_bits: u64::from(v.to_bits()),
                },
                DomainLocation::new(op, MathOpStage::MaskCheck).with_index(idx),
                "additive mask contains +Inf",
            ));
        }
        if v.is_finite() {
            active += 1;
        }
    }
    if active == 0 && policy == MaskPolicy::RequireAtLeastOneActive {
        return Err(DomainCheckError::new(
            DomainViolationKind::AllMasked,
            DomainLocation::new(op, MathOpStage::MaskCheck),
            "all additive mask positions are -Inf (zero active entries)",
        ));
    }
    Ok(active)
}

/// Checks that every `f32` value is finite, reporting the exact offending index and raw bit pattern.
pub fn check_all_finite_f32(
    vals: &[f32],
    op: &'static str,
    stage: MathOpStage,
) -> DomainResult<()> {
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            let kind = if v.is_nan() {
                NonFiniteKind::NaN
            } else if v.is_sign_positive() {
                NonFiniteKind::PosInf
            } else {
                NonFiniteKind::NegInf
            };
            return Err(DomainCheckError::new(
                DomainViolationKind::NonFiniteValue {
                    kind,
                    raw_bits: u64::from(v.to_bits()),
                },
                DomainLocation::new(op, stage).with_index(idx),
                "f32 input contains non-finite value",
            ));
        }
    }
    Ok(())
}

/// Checks that every `f64` value is finite, reporting the exact offending index and raw bit pattern.
pub fn check_all_finite_f64(
    vals: &[f64],
    op: &'static str,
    stage: MathOpStage,
) -> DomainResult<()> {
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            let kind = if v.is_nan() {
                NonFiniteKind::NaN
            } else if v.is_sign_positive() {
                NonFiniteKind::PosInf
            } else {
                NonFiniteKind::NegInf
            };
            return Err(DomainCheckError::new(
                DomainViolationKind::NonFiniteValue {
                    kind,
                    raw_bits: v.to_bits(),
                },
                DomainLocation::new(op, stage).with_index(idx),
                "f64 input contains non-finite value",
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
    fn b02_separates_non_finite_all_masked_empty_view_and_overflow_with_location() {
        // 1. Non-finite value carries exact index, stage, kind, and raw bits.
        let nf = check_all_finite_f32(&[1.0, f32::NAN, 2.0], "softmax", MathOpStage::FiniteCheck)
            .unwrap_err();
        assert!(matches!(
            nf.kind,
            DomainViolationKind::NonFiniteValue {
                kind: NonFiniteKind::NaN,
                ..
            }
        ));
        assert_eq!(nf.location.op, "softmax");
        assert_eq!(nf.location.stage, MathOpStage::FiniteCheck);
        assert_eq!(nf.location.index, Some(1));

        let pos_inf =
            check_all_finite_f64(&[0.0, 1.0, f64::INFINITY], "kl", MathOpStage::Reduction)
                .unwrap_err();
        assert!(matches!(
            pos_inf.kind,
            DomainViolationKind::NonFiniteValue {
                kind: NonFiniteKind::PosInf,
                ..
            }
        ));
        assert_eq!(pos_inf.location.index, Some(2));
        assert_eq!(pos_inf.location.stage, MathOpStage::Reduction);

        // 2. All-masked returns distinct AllMasked (both bool and additive -Inf masks).
        let am_bool = validate_bool_mask(
            &[false, false, false],
            3,
            MaskPolicy::RequireAtLeastOneActive,
            "sample",
        )
        .unwrap_err();
        assert_eq!(am_bool.kind, DomainViolationKind::AllMasked);

        let am_add = validate_additive_mask_f32(
            &[f32::NEG_INFINITY, f32::NEG_INFINITY],
            2,
            MaskPolicy::RequireAtLeastOneActive,
            "attend",
        )
        .unwrap_err();
        assert_eq!(am_add.kind, DomainViolationKind::AllMasked);

        // +Inf inside additive mask is NonFiniteValue, NOT AllMasked.
        let bad_add = validate_additive_mask_f32(
            &[0.0, f32::INFINITY],
            2,
            MaskPolicy::RequireAtLeastOneActive,
            "attend",
        )
        .unwrap_err();
        assert!(matches!(
            bad_add.kind,
            DomainViolationKind::NonFiniteValue {
                kind: NonFiniteKind::PosInf,
                ..
            }
        ));
        assert_eq!(bad_add.location.index, Some(1));

        // 3. Empty view returns distinct EmptyView carrying the zero axis.
        let ev =
            check_view_non_empty(&[4, 0, 8], EmptyViewPolicy::RejectEmpty, "matmul").unwrap_err();
        assert_eq!(ev.kind, DomainViolationKind::EmptyView);
        assert_eq!(ev.location.axis, Some(1));

        // 4. Arithmetic overflow returns distinct ArithmeticOverflow carrying the overflow axis.
        let ov = checked_dim_product(&[usize::MAX, 2], "matmul").unwrap_err();
        assert_eq!(ov.kind, DomainViolationKind::ArithmeticOverflow);
        assert_eq!(ov.location.axis, Some(1));

        let byte_ov = checked_byte_size(&[usize::MAX / 2, 1], 4, "alloc").unwrap_err();
        assert_eq!(byte_ov.kind, DomainViolationKind::ArithmeticOverflow);

        // Verify all four violation codes are strictly distinct.
        let codes = [
            nf.kind.code_str(),
            am_bool.kind.code_str(),
            ev.kind.code_str(),
            ov.kind.code_str(),
        ];
        for i in 0..codes.len() {
            for j in (i + 1)..codes.len() {
                assert_ne!(codes[i], codes[j]);
            }
        }
    }

    #[test]
    fn b02_validates_precision_policy_and_bounded_indexing() {
        let valid = PrecisionPolicy {
            input_bits: 16,
            accum_bits: 32,
            output_bits: 16,
            rounding: RoundingPolicy::RoundToNearestEven,
            allow_subnormals: true,
            flush_to_zero: false,
            allow_fma: false,
        };
        assert!(valid.validate("gemm").is_ok());

        let contradictory = PrecisionPolicy {
            allow_subnormals: true,
            flush_to_zero: true,
            ..valid
        };
        assert_eq!(
            contradictory.validate("gemm").unwrap_err().kind,
            DomainViolationKind::InvalidPrecisionPolicy
        );

        let narrow_acc = PrecisionPolicy {
            accum_bits: 8,
            output_bits: 16,
            ..valid
        };
        assert_eq!(
            narrow_acc.validate("gemm").unwrap_err().kind,
            DomainViolationKind::InvalidPrecisionPolicy
        );

        assert_eq!(checked_add_bounded(5, 3, 10, "rope").unwrap(), 8);
        assert_eq!(
            checked_add_bounded(5, 5, 10, "rope").unwrap_err().kind,
            DomainViolationKind::OutOfBounds
        );
        assert_eq!(
            checked_add_bounded(usize::MAX, 1, usize::MAX, "rope")
                .unwrap_err()
                .kind,
            DomainViolationKind::ArithmeticOverflow
        );
    }
}

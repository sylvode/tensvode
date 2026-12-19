//! `tensvode-core-shape` — `i128` signed-stride reachability, empty-view alignment,
//! $O(D\log D)$ stride-dominance write-alias check, `RaggedBatchDesc` host invariants,
//! and unified checked domain/mask/finiteness/precision guards (`B02`).

pub mod domain;

pub use domain::{
    DomainCheckError, DomainLocation, DomainResult, DomainViolationKind, EmptyViewPolicy,
    MaskPolicy, MathOpStage, NonFiniteKind, PrecisionPolicy, RoundingPolicy, check_all_finite_f32,
    check_all_finite_f64, check_view_non_empty, checked_add_bounded, checked_byte_size,
    checked_dim_product, validate_additive_mask_f32, validate_bool_mask,
};

use tensvode_core_error::{CoreError, CoreResult};

pub const MAX_TENSOR_RANK: usize = 6;

/// Stack-resident tensor shape up to 6 dimensions (zero hot-path heap allocation).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: [usize; MAX_TENSOR_RANK],
    rank: u8,
}

impl Shape {
    pub fn new(slice: &[usize]) -> CoreResult<Self> {
        if slice.len() > MAX_TENSOR_RANK {
            return Err(CoreError::InvalidLayout(
                "tensor rank exceeds MAX_TENSOR_RANK (6)",
            ));
        }
        let mut dims = [0_usize; MAX_TENSOR_RANK];
        dims[..slice.len()].copy_from_slice(slice);
        Ok(Self {
            dims,
            rank: slice.len() as u8,
        })
    }

    #[must_use]
    pub fn as_slice(&self) -> &[usize] {
        &self.dims[..usize::from(self.rank)]
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        usize::from(self.rank)
    }

    #[must_use]
    pub fn checked_numel(&self) -> Option<usize> {
        let mut prod = 1_usize;
        for &d in self.as_slice() {
            prod = prod.checked_mul(d)?;
        }
        Some(prod)
    }

    #[must_use]
    pub fn contiguous_strides(&self) -> Option<Strides> {
        let r = self.rank();
        let mut st = [0_isize; MAX_TENSOR_RANK];
        let mut acc = 1_isize;
        for idx in (0..r).rev() {
            st[idx] = acc;
            let dim_i = isize::try_from(self.as_slice()[idx]).ok()?;
            acc = acc.checked_mul(dim_i.max(1))?;
        }
        Some(Strides {
            vals: st,
            rank: self.rank,
        })
    }
}

/// Stack-resident signed element strides matching `Shape` rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Strides {
    vals: [isize; MAX_TENSOR_RANK],
    rank: u8,
}

impl Strides {
    pub fn new(slice: &[isize]) -> CoreResult<Self> {
        if slice.len() > MAX_TENSOR_RANK {
            return Err(CoreError::InvalidLayout(
                "stride rank exceeds MAX_TENSOR_RANK (6)",
            ));
        }
        let mut vals = [0_isize; MAX_TENSOR_RANK];
        vals[..slice.len()].copy_from_slice(slice);
        Ok(Self {
            vals,
            rank: slice.len() as u8,
        })
    }

    #[must_use]
    pub fn as_slice(&self) -> &[isize] {
        &self.vals[..usize::from(self.rank)]
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        usize::from(self.rank)
    }
}

/// Tri-state write-overlap proof outcome for dense strided views (`D01A`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteOverlapStatus {
    /// Mathematically proven disjoint (empty view, 0-rank scalar, or $O(D\log D)$ stride-dominant).
    ProvenDisjoint,
    /// Confirmed self-overlapping write addresses (e.g., zero-stride broadcast or exact divisor stride).
    ConfirmedOverlap { reason: &'static str },
    /// Fast stride-dominance check failed without proving overlap; conservatively rejected for writes.
    UnprovenConservativeReject { reason: &'static str },
}

/// Validated dense strided view descriptor enforcing checked stride bounds and write-overlap safety invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseViewSpec {
    pub shape: Shape,
    pub strides: Strides,
    pub base_byte_offset: usize,
    pub item_bytes: usize,
    pub reachable_byte_range: (usize, usize),
    pub writable_non_overlapping: bool,
}

impl DenseViewSpec {
    /// Validates rank parity, natural alignment (even on empty views!), `i128` signed reachability,
    /// and if `require_writable` is true, enforces the $O(D\log D)$ sorted-stride dominance criterion.
    pub fn validate(
        shape: Shape,
        strides: Strides,
        base_byte_offset: usize,
        item_bytes: usize,
        natural_align: usize,
        backing_bytes: usize,
        require_writable: bool,
    ) -> CoreResult<Self> {
        if shape.rank() != strides.rank() {
            return Err(CoreError::InvalidLayout("shape and strides rank mismatch"));
        }
        if item_bytes == 0 || !natural_align.is_power_of_two() {
            return Err(CoreError::InvalidLayout(
                "invalid item_bytes or non-power-of-two alignment",
            ));
        }
        if base_byte_offset % natural_align != 0 {
            return Err(CoreError::InvalidLayout(
                "base_byte_offset violates natural alignment",
            ));
        }
        if base_byte_offset > backing_bytes {
            return Err(CoreError::InvalidLayout(
                "base_byte_offset exceeds backing buffer length",
            ));
        }

        let dims = shape.as_slice();
        let strs = strides.as_slice();

        // Empty tensor (at least one axis == 0): zero dereferenceable elements, base already verified aligned & <= backing
        if dims.contains(&0) {
            return Ok(Self {
                shape,
                strides,
                base_byte_offset,
                item_bytes,
                reachable_byte_range: (base_byte_offset, base_byte_offset),
                writable_non_overlapping: true,
            });
        }

        // Non-empty (including 0-rank scalar which has 1 element at [base, base + item_bytes))
        let base_i128 = i128::try_from(base_byte_offset)
            .map_err(|_| CoreError::InvalidLayout("base_byte_offset i128 overflow"))?;
        let item_i128 = i128::try_from(item_bytes)
            .map_err(|_| CoreError::InvalidLayout("item_bytes i128 overflow"))?;
        let backing_i128 = i128::try_from(backing_bytes)
            .map_err(|_| CoreError::InvalidLayout("backing_bytes i128 overflow"))?;

        let mut min_elem_move: i128 = 0;
        let mut max_elem_move: i128 = 0;

        for (&n, &s) in dims.iter().zip(strs.iter()) {
            let extent_minus_one = i128::try_from(n - 1)
                .map_err(|_| CoreError::InvalidLayout("dimension i128 conversion failed"))?;
            let stride_i128 = i128::try_from(s)
                .map_err(|_| CoreError::InvalidLayout("stride i128 conversion failed"))?;
            let d = extent_minus_one
                .checked_mul(stride_i128)
                .ok_or(CoreError::InvalidLayout(
                    "checked stride*extent i128 overflow",
                ))?;
            if d < 0 {
                min_elem_move = min_elem_move
                    .checked_add(d)
                    .ok_or(CoreError::InvalidLayout("min_elem_move i128 underflow"))?;
            } else {
                max_elem_move = max_elem_move
                    .checked_add(d)
                    .ok_or(CoreError::InvalidLayout("max_elem_move i128 overflow"))?;
            }
        }

        let min_byte_delta = min_elem_move
            .checked_mul(item_i128)
            .ok_or(CoreError::InvalidLayout("min_byte_delta i128 overflow"))?;
        let max_elems_span = max_elem_move
            .checked_add(1)
            .ok_or(CoreError::InvalidLayout("max_elems_span i128 overflow"))?;
        let max_byte_delta = max_elems_span
            .checked_mul(item_i128)
            .ok_or(CoreError::InvalidLayout("max_byte_delta i128 overflow"))?;

        let b_min = base_i128
            .checked_add(min_byte_delta)
            .ok_or(CoreError::InvalidLayout("b_min i128 overflow"))?;
        let b_max = base_i128
            .checked_add(max_byte_delta)
            .ok_or(CoreError::InvalidLayout("b_max i128 overflow"))?;

        if b_min < 0 || b_max > backing_i128 || b_min >= b_max {
            return Err(CoreError::InvalidLayout(
                "reachable strided byte range escapes backing allocation",
            ));
        }

        let overlap_status = Self::check_stride_dominance_checked(dims, strs)?;
        let non_overlapping = matches!(overlap_status, WriteOverlapStatus::ProvenDisjoint);
        if require_writable && !non_overlapping {
            return Err(CoreError::InvalidLayout(
                "writable view rejected: strides fail dominance test (potential self-aliasing)",
            ));
        }

        let lo_usize = usize::try_from(b_min)
            .map_err(|_| CoreError::InvalidLayout("b_min usize conversion failed"))?;
        let hi_usize = usize::try_from(b_max)
            .map_err(|_| CoreError::InvalidLayout("b_max usize conversion failed"))?;

        Ok(Self {
            shape,
            strides,
            base_byte_offset,
            item_bytes,
            reachable_byte_range: (lo_usize, hi_usize),
            writable_non_overlapping: non_overlapping,
        })
    }

    /// Validates a dense view and returns both the validated [`DenseViewSpec`] (for read/write
    /// checks) and its explicit [`WriteOverlapStatus`] classification (`D01A`).
    pub fn validate_with_overlap_status(
        shape: Shape,
        strides: Strides,
        base_byte_offset: usize,
        item_bytes: usize,
        natural_align: usize,
        backing_bytes: usize,
        require_writable: bool,
    ) -> CoreResult<(Self, WriteOverlapStatus)> {
        let status = Self::check_stride_dominance_checked(shape.as_slice(), strides.as_slice())?;
        let spec = Self::validate(
            shape,
            strides,
            base_byte_offset,
            item_bytes,
            natural_align,
            backing_bytes,
            require_writable,
        )?;
        Ok((spec, status))
    }

    /// Checked $O(D \log D)$ sorted-stride dominance proof enforcing rank matching and
    /// `MAX_TENSOR_RANK` bounds, distinguishing [`WriteOverlapStatus::ProvenDisjoint`],
    /// [`WriteOverlapStatus::ConfirmedOverlap`], and [`WriteOverlapStatus::UnprovenConservativeReject`].
    pub fn check_stride_dominance_checked(
        dims: &[usize],
        strs: &[isize],
    ) -> CoreResult<WriteOverlapStatus> {
        if dims.len() != strs.len() {
            return Err(CoreError::InvalidLayout("shape and strides rank mismatch"));
        }
        if dims.len() > MAX_TENSOR_RANK {
            return Err(CoreError::InvalidLayout(
                "tensor rank exceeds MAX_TENSOR_RANK (6)",
            ));
        }
        if dims.contains(&0) {
            return Ok(WriteOverlapStatus::ProvenDisjoint);
        }
        let mut active = [(0_u128, 0_u128); MAX_TENSOR_RANK];
        let mut count = 0_usize;
        for (&n, &s) in dims.iter().zip(strs.iter()) {
            if n > 1 {
                let abs_s = s.unsigned_abs() as u128;
                if abs_s == 0 {
                    return Ok(WriteOverlapStatus::ConfirmedOverlap {
                        reason: "zero_stride_broadcast_on_active_axis",
                    });
                }
                active[count] = (n as u128, abs_s);
                count += 1;
            }
        }
        active[..count].sort_unstable_by_key(|pair| pair.1);
        for idx in 0..count.saturating_sub(1) {
            let (n_cur, s_cur) = active[idx];
            let (_, s_next) = active[idx + 1];
            match n_cur.checked_mul(s_cur) {
                Some(min_required) if s_next >= min_required => {}
                Some(_) => {
                    if s_next % s_cur == 0 && (s_next / s_cur) < n_cur {
                        return Ok(WriteOverlapStatus::ConfirmedOverlap {
                            reason: "stride_multiple_collision_within_extent",
                        });
                    }
                    return Ok(WriteOverlapStatus::UnprovenConservativeReject {
                        reason: "stride_dominance_criterion_unproven",
                    });
                }
                None => {
                    return Ok(WriteOverlapStatus::UnprovenConservativeReject {
                        reason: "stride_extent_product_overflow",
                    });
                }
            }
        }
        Ok(WriteOverlapStatus::ProvenDisjoint)
    }

    /// $O(D \log D)$ sorted-stride dominance proof:
    /// Rejects rank mismatch or rank > `MAX_TENSOR_RANK`, filters axes with `n_k > 1`,
    /// requires `|s_k| > 0`, sorts ascending by `|s_k|`, and verifies `|s_{r+1}| >= n_r * |s_r|`.
    #[must_use]
    pub fn check_stride_dominance(dims: &[usize], strs: &[isize]) -> bool {
        matches!(
            Self::check_stride_dominance_checked(dims, strs),
            Ok(WriteOverlapStatus::ProvenDisjoint)
        )
    }
}

/// Host-validated ragged variable-length batch layout descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RaggedBatchDesc {
    pub batch_version: u64,
    pub cu_seqlens: Vec<i32>,
    pub max_seqlen_in_batch: u32,
    pub total_tokens: usize,
    pub seq_start_positions: Vec<u32>,
    pub max_context_window: u32,
    pub causal_doc_mask: bool,
}

impl RaggedBatchDesc {
    #[must_use]
    pub fn batch_size(&self) -> usize {
        self.cu_seqlens.len().saturating_sub(1)
    }

    pub fn from_seqlens(seq_lengths: &[u32]) -> CoreResult<Self> {
        let max_w = seq_lengths.iter().copied().max().unwrap_or(0).max(4096);
        Self::validate_new(1, seq_lengths, vec![0; seq_lengths.len()], max_w, true)
    }

    pub fn validate_new(
        batch_version: u64,
        seq_lengths: &[u32],
        seq_start_positions: Vec<u32>,
        max_context_window: u32,
        causal_doc_mask: bool,
    ) -> CoreResult<Self> {
        if seq_lengths.len() != seq_start_positions.len() {
            return Err(CoreError::InvalidLayout(
                "seq_lengths and seq_start_positions length mismatch",
            ));
        }
        let mut cu = Vec::with_capacity(seq_lengths.len() + 1);
        cu.push(0_i32);
        let mut total: usize = 0;
        let mut max_seq: u32 = 0;

        for (&len, &start_pos) in seq_lengths.iter().zip(seq_start_positions.iter()) {
            let end_pos = start_pos
                .checked_add(len)
                .ok_or(CoreError::InvalidLayout("start_pos + seq_len u32 overflow"))?;
            if end_pos > max_context_window {
                return Err(CoreError::InputLengthExceeded {
                    actual_tokens: end_pos as usize,
                    max_window: max_context_window as usize,
                });
            }
            total = total
                .checked_add(len as usize)
                .ok_or(CoreError::InvalidLayout(
                    "ragged total_tokens usize overflow",
                ))?;
            let cu_i32 = i32::try_from(total).map_err(|_| {
                CoreError::InvalidLayout("ragged total_tokens exceeds i32::MAX kernel index limit")
            })?;
            cu.push(cu_i32);
            if len > max_seq {
                max_seq = len;
            }
        }

        Ok(Self {
            batch_version,
            cu_seqlens: cu,
            max_seqlen_in_batch: max_seq,
            total_tokens: total,
            seq_start_positions,
            max_context_window,
            causal_doc_mask,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn table_driven_strided_view_and_dominance_invariants() {
        // 1. [2, 2] FP32 with strides [4, 1] requires 24B: 24B passes, 16B MUST reject!
        let sh22 = Shape::new(&[2, 2]).unwrap();
        let st41 = Strides::new(&[4, 1]).unwrap();
        let ok24 = DenseViewSpec::validate(sh22, st41, 0, 4, 4, 24, true).unwrap();
        assert_eq!(ok24.reachable_byte_range, (0, 24));
        assert!(DenseViewSpec::validate(sh22, st41, 0, 4, 4, 16, false).is_err());

        // 2. Negative stride read-only allowed; writable with valid dominance allowed
        let sh3 = Shape::new(&[3]).unwrap();
        let st_neg = Strides::new(&[-1]).unwrap();
        let neg_view = DenseViewSpec::validate(sh3, st_neg, 8, 4, 4, 12, false).unwrap();
        assert_eq!(neg_view.reachable_byte_range, (0, 12));
        // base=4 with -8 delta underflows below 0 -> rejected!
        assert!(DenseViewSpec::validate(sh3, st_neg, 4, 4, 4, 12, false).is_err());

        // 3. Empty view (`0 in shape`) with OOB base or misaligned base MUST reject (preventing slice::from_raw_parts UB!)
        let sh_empty = Shape::new(&[0, 8]).unwrap();
        let st_empty = Strides::new(&[8, 1]).unwrap();
        assert!(DenseViewSpec::validate(sh_empty, st_empty, 16, 4, 4, 16, true).is_ok());
        assert!(DenseViewSpec::validate(sh_empty, st_empty, 32, 4, 4, 16, false).is_err());
        assert!(DenseViewSpec::validate(sh_empty, st_empty, 2, 4, 4, 16, false).is_err());

        // 4. Broadcast view (`stride = 0` on `n > 1`): read-only OK, writable REJECTED!
        let sh_bcast = Shape::new(&[4, 3]).unwrap();
        let st_bcast = Strides::new(&[0, 1]).unwrap();
        assert!(DenseViewSpec::validate(sh_bcast, st_bcast, 0, 4, 4, 12, false).is_ok());
        assert!(DenseViewSpec::validate(sh_bcast, st_bcast, 0, 4, 4, 12, true).is_err());

        // 5. Self-overlapping positive distinct strides: shape=[3,3], strides=[2,1]
        // Aliases at offsets 2 ((0,2) == (1,0)) and 4 ((1,2) == (2,0)): read-only OK, writable REJECTED!
        let sh33 = Shape::new(&[3, 3]).unwrap();
        let st21 = Strides::new(&[2, 1]).unwrap();
        assert!(DenseViewSpec::validate(sh33, st21, 0, 4, 4, 28, false).is_ok());
        assert!(DenseViewSpec::validate(sh33, st21, 0, 4, 4, 28, true).is_err());

        // 6. Zero-rank scalar `[]` occupies [base, base + item_bytes)
        let sh0 = Shape::new(&[]).unwrap();
        let st0 = Strides::new(&[]).unwrap();
        let sc = DenseViewSpec::validate(sh0, st0, 4, 4, 4, 8, true).unwrap();
        assert_eq!(sc.reachable_byte_range, (4, 8));
        assert!(DenseViewSpec::validate(sh0, st0, 8, 4, 4, 8, false).is_err());
    }

    #[test]
    fn ragged_batch_desc_validates_offsets_and_context_window() {
        let rag = RaggedBatchDesc::validate_new(7, &[3, 0, 5], vec![16, 0, 4], 32, true).unwrap();
        assert_eq!(rag.cu_seqlens, vec![0, 3, 3, 8]);
        assert_eq!(rag.max_seqlen_in_batch, 5);
        assert_eq!(rag.total_tokens, 8);
        assert!(RaggedBatchDesc::validate_new(8, &[10], vec![25], 32, true).is_err());
    }
}

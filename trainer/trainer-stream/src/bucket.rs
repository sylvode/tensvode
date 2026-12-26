//! Independent D2H gradient return pool (`GradSlabState`) and `FixedOffsetGradSlab` fixing
//! MegaTrain's sparse gradient offset-shift bug (`D12`, `§7.1` row 4, `§7.3`, `V01`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_backend_event::{CompletionSet, CompletionStatus, EventTracker, SubmissionTicket};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;

/// Independent gradient return slab lifecycle (`§7.3`: separate release signal from weight slots!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GradSlabState {
    Reserved,
    Filling,
    D2H,
    HostReady,
    Accumulated,
    Free,
}

/// Fixed slice geometry for one parameter inside a [`FixedOffsetGradSlab`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabParamLayout {
    pub param_id: ParamId,
    pub offset: usize,
    pub len: usize,
}

/// Unpacked per-parameter gradient entry read on host after `D2H` event completion (`V01`).
#[derive(Clone, Debug, PartialEq)]
pub struct UnpackedParamGradEntry {
    pub param_id: ParamId,
    pub hit: bool,
    pub grad: Vec<f32>,
}

/// Host snapshot produced by [`FixedOffsetGradSlab::read_to_host_after_d2h`].
#[derive(Clone, Debug, PartialEq)]
pub struct HostUnpackedGradSlab {
    pub slab_id: usize,
    pub param_version: u64,
    pub owner_rank: usize,
    pub hit_bitmap: Vec<bool>,
    pub raw_slab_values: Vec<f32>,
    pub entries: Vec<UnpackedParamGradEntry>,
}

impl HostUnpackedGradSlab {
    /// Formats `hit_bitmap` as a binary string (e.g. `"101"` for `V01`).
    #[must_use]
    pub fn hit_bitstring(&self) -> String {
        self.hit_bitmap
            .iter()
            .map(|&b| if b { '1' } else { '0' })
            .collect()
    }
}

/// Fixed-offset sparse-safe gradient slab (`§7.1` row 4, `V01`):
/// - Every parameter permanently occupies `[offset .. offset + len)`.
/// - Unhit parameters are explicitly zero-filled (overwriting any stale or non-zero sentinel bytes)
///   and marked `hit_bitmap[i] = false`, so subsequent parameters NEVER shift left!
/// - Host reads are strictly blocked until `d2h_completion` reports `Completed` via [`EventTracker`].
#[derive(Clone, Debug)]
pub struct FixedOffsetGradSlab {
    slab_id: usize,
    state: GradSlabState,
    param_version: u64,
    owner_rank: usize,
    layouts: Vec<SlabParamLayout>,
    total_elems: usize,
    slab_buffer: Vec<f32>,
    hit_bitmap: Vec<bool>,
    d2h_completion: CompletionSet,
}

impl FixedOffsetGradSlab {
    /// Builds a contiguous fixed-offset slab from `(ParamId, len)` pairs.
    pub fn from_param_lengths(
        slab_id: usize,
        params: &[(ParamId, usize)],
        param_version: u64,
        owner_rank: usize,
    ) -> CoreResult<Self> {
        if params.is_empty() {
            return Err(CoreError::Config(
                "FixedOffsetGradSlab requires at least one parameter",
            ));
        }
        let mut layouts = Vec::with_capacity(params.len());
        let mut seen = BTreeSet::new();
        let mut cursor = 0_usize;
        for &(pid, len) in params {
            if len == 0 {
                return Err(CoreError::InvalidLayout(
                    "FixedOffsetGradSlab parameter length must be >= 1",
                ));
            }
            if !seen.insert(pid) {
                return Err(CoreError::InvalidLayout(
                    "duplicate ParamId in FixedOffsetGradSlab layout",
                ));
            }
            let next = cursor.checked_add(len).ok_or(CoreError::ResourceExhausted(
                "FixedOffsetGradSlab total element count overflowed usize",
            ))?;
            layouts.push(SlabParamLayout {
                param_id: pid,
                offset: cursor,
                len,
            });
            cursor = next;
        }
        Ok(Self {
            slab_id,
            state: GradSlabState::Free,
            param_version,
            owner_rank,
            hit_bitmap: vec![false; layouts.len()],
            layouts,
            total_elems: cursor,
            slab_buffer: vec![0.0_f32; cursor],
            d2h_completion: CompletionSet::new(),
        })
    }

    #[must_use]
    pub const fn slab_id(&self) -> usize {
        self.slab_id
    }

    #[must_use]
    pub const fn state(&self) -> GradSlabState {
        self.state
    }

    #[must_use]
    pub const fn total_elems(&self) -> usize {
        self.total_elems
    }

    #[must_use]
    pub fn layouts(&self) -> &[SlabParamLayout] {
        &self.layouts
    }

    #[must_use]
    pub fn hit_bitmap(&self) -> &[bool] {
        &self.hit_bitmap
    }

    #[must_use]
    pub fn raw_slab_buffer(&self) -> &[f32] {
        &self.slab_buffer
    }

    /// Pre-fills the underlying buffer with a non-zero sentinel value for `V01` unhit-zeroing audits.
    pub fn prefill_sentinel(&mut self, sentinel: f32) -> CoreResult<()> {
        if !matches!(self.state, GradSlabState::Free | GradSlabState::Reserved) {
            return Err(CoreError::InvalidLayout(
                "prefill_sentinel only valid on Free or Reserved slab",
            ));
        }
        self.slab_buffer.fill(sentinel);
        Ok(())
    }

    /// Transitions `Free -> Reserved` for `param_version`.
    pub fn reserve(&mut self, param_version: u64) -> CoreResult<()> {
        if self.state != GradSlabState::Free {
            return Err(CoreError::ResourceExhausted(
                "cannot reserve FixedOffsetGradSlab that is not Free",
            ));
        }
        self.param_version = param_version;
        self.d2h_completion = CompletionSet::new();
        self.state = GradSlabState::Reserved;
        Ok(())
    }

    /// Packs a sparse map of hit parameter gradients into fixed offsets (`Reserved -> Filling`),
    /// explicitly zeroing every unhit span and recording exact `hit_bitmap` bits (`V01`).
    pub fn pack_sparse_slab(
        &mut self,
        expected_param_version: u64,
        hit_contributions: &BTreeMap<ParamId, Vec<f32>>,
    ) -> CoreResult<()> {
        if self.state == GradSlabState::Free {
            self.reserve(expected_param_version)?;
        }
        if self.state != GradSlabState::Reserved {
            return Err(CoreError::InvalidLayout(
                "pack_sparse_slab requires GradSlabState::Reserved (or Free)",
            ));
        }
        if self.param_version != expected_param_version {
            return Err(CoreError::InvalidLayout(
                "FixedOffsetGradSlab param_version mismatch during pack_sparse_slab",
            ));
        }

        let known_ids: BTreeSet<ParamId> = self.layouts.iter().map(|l| l.param_id).collect();
        for (pid, g) in hit_contributions {
            if !known_ids.contains(pid) {
                return Err(CoreError::InvalidLayout(
                    "hit_contributions contains ParamId not belonging to this FixedOffsetGradSlab",
                ));
            }
            if g.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite gradient rejected while packing FixedOffsetGradSlab",
                ));
            }
        }

        self.state = GradSlabState::Filling;

        for (idx, layout) in self.layouts.iter().enumerate() {
            let dst = &mut self.slab_buffer[layout.offset..layout.offset + layout.len];
            if let Some(grad) = hit_contributions.get(&layout.param_id) {
                if grad.len() != layout.len {
                    return Err(CoreError::InvalidLayout(
                        "hit contribution length mismatch with SlabParamLayout",
                    ));
                }
                dst.copy_from_slice(grad);
                self.hit_bitmap[idx] = true;
            } else {
                // V01 mandatory zero-fill: overwrites any stale data or non-zero sentinels!
                dst.fill(0.0_f32);
                self.hit_bitmap[idx] = false;
            }
        }

        Ok(())
    }

    /// Enqueues D2H transfer (`Filling -> D2H`) with an independent D2H completion ticket.
    pub fn enqueue_d2h(&mut self, d2h_ticket: SubmissionTicket) -> CoreResult<()> {
        if self.state != GradSlabState::Filling {
            return Err(CoreError::InvalidLayout(
                "enqueue_d2h requires GradSlabState::Filling",
            ));
        }
        self.d2h_completion.insert_ticket(d2h_ticket);
        self.state = GradSlabState::D2H;
        Ok(())
    }

    /// Polls `EventTracker` for D2H completion and unpacks each parameter strictly from its fixed
    /// offset (`D2H -> HostReady`, `V01`). Refuses to read while D2H is `Pending`!
    pub fn read_to_host_after_d2h(
        &mut self,
        tracker: &dyn EventTracker,
    ) -> CoreResult<HostUnpackedGradSlab> {
        if !matches!(self.state, GradSlabState::D2H | GradSlabState::HostReady) {
            return Err(CoreError::InvalidLayout(
                "read_to_host_after_d2h requires GradSlabState::D2H or HostReady",
            ));
        }
        if tracker.poll(&self.d2h_completion)? != CompletionStatus::Completed {
            return Err(CoreError::WouldDeadlock(
                "cannot read FixedOffsetGradSlab on host before D2H completion ticket finishes",
            ));
        }
        self.state = GradSlabState::HostReady;

        let mut entries = Vec::with_capacity(self.layouts.len());
        for (idx, layout) in self.layouts.iter().enumerate() {
            let slice = &self.slab_buffer[layout.offset..layout.offset + layout.len];
            entries.push(UnpackedParamGradEntry {
                param_id: layout.param_id,
                hit: self.hit_bitmap[idx],
                grad: slice.to_vec(),
            });
        }

        Ok(HostUnpackedGradSlab {
            slab_id: self.slab_id,
            param_version: self.param_version,
            owner_rank: self.owner_rank,
            hit_bitmap: self.hit_bitmap.clone(),
            raw_slab_values: self.slab_buffer.clone(),
            entries,
        })
    }

    /// Transitions `HostReady -> Accumulated -> Free` after host accumulation completes.
    pub fn mark_accumulated_and_release(&mut self) -> CoreResult<()> {
        if self.state != GradSlabState::HostReady {
            return Err(CoreError::InvalidLayout(
                "mark_accumulated_and_release requires GradSlabState::HostReady",
            ));
        }
        self.state = GradSlabState::Accumulated;
        self.d2h_completion = CompletionSet::new();
        self.hit_bitmap.fill(false);
        self.state = GradSlabState::Free;
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_event::{ControllableEventTracker, TicketIssuer, TimelineId};
    use tensvode_core_types::DeviceId;

    #[test]
    fn v01_sparse_slab_sentinel_zero_fill_101_bitmap_and_d2h_fence_enforcement() {
        let tracker = ControllableEventTracker::new();
        let tl_d2h = TimelineId {
            device: DeviceId(0),
            generation: 1,
            queue: 2,
        };
        let mut issuer = TicketIssuer::new(tl_d2h);

        let pa = ParamId(1);
        let pb = ParamId(2);
        let pc = ParamId(3);
        let mut slab =
            FixedOffsetGradSlab::from_param_lengths(0, &[(pa, 2), (pb, 3), (pc, 1)], 7, 0).unwrap();

        // Pre-fill entire slab with non-zero sentinel 88.0_f32 (`V01`)!
        slab.reserve(7).unwrap();
        slab.prefill_sentinel(88.0_f32).unwrap();

        // B (len=3) is unhit; A=[1.25, -2.5], C=[3.75]
        let contribs = BTreeMap::from([(pa, vec![1.25_f32, -2.5]), (pc, vec![3.75_f32])]);
        slab.pack_sparse_slab(7, &contribs).unwrap();
        assert_eq!(slab.state(), GradSlabState::Filling);

        let d2h_ticket = issuer.issue_next();
        slab.enqueue_d2h(d2h_ticket).unwrap();
        assert_eq!(slab.state(), GradSlabState::D2H);

        // Premature host read BEFORE D2H ticket completes MUST fail!
        assert!(slab.read_to_host_after_d2h(&tracker).is_err());

        // Advance D2H completion -> host read succeeds with exact [a0, a1, 0, 0, 0, c0] & "101"!
        tracker.advance_completed(d2h_ticket);
        let unpacked = slab.read_to_host_after_d2h(&tracker).unwrap();
        assert_eq!(
            unpacked.raw_slab_values,
            vec![1.25, -2.5, 0.0, 0.0, 0.0, 3.75]
        );
        assert_eq!(unpacked.hit_bitmap, vec![true, false, true]);
        assert_eq!(unpacked.hit_bitstring(), "101");
        assert_eq!(unpacked.entries[0].grad, vec![1.25, -2.5]);
        assert!(unpacked.entries[0].hit);
        assert_eq!(unpacked.entries[1].grad, vec![0.0, 0.0, 0.0]);
        assert!(!unpacked.entries[1].hit);
        assert_eq!(unpacked.entries[2].grad, vec![3.75]);
        assert!(unpacked.entries[2].hit);

        slab.mark_accumulated_and_release().unwrap();
        assert_eq!(slab.state(), GradSlabState::Free);
    }
}

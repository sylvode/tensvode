//! `VersionedHostStore` and completion-fenced `PinnedSlabPool` (`D11`, `§7.3`, `V06`):
//! - Separates trainable FP32 master weight buffers from read-only frozen source descriptors.
//! - Prevents recycling any pinned DMA page until all tickets in its `CompletionSet` report
//!   [`CompletionStatus::Completed`] via [`EventTracker`].
//! - Rejects stale-generation handle reads/writes and version-mismatched reads.

use std::collections::BTreeMap;

use tensvode_backend_event::{CompletionSet, CompletionStatus, EventTracker};
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::{PageId, ParamId};

use crate::catalog::{ParamCatalog, ParamSourceSlice};
use crate::range_io::WeightRangeReader;

/// Generation-stamped handle to a host-pinned DMA slab (`D11`, `V06`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedPageHandle {
    pub page_id: PageId,
    pub generation: u64,
    pub byte_len: usize,
}

#[derive(Debug)]
struct PinnedSlabSlot {
    page_id: PageId,
    generation: u64,
    in_use: bool,
    active_byte_len: usize,
    buffer: Vec<u8>,
    retire_fence: CompletionSet,
}

/// Bounded host-pinned page pool fenced by hardware [`CompletionSet`] completion (`D11`, `§7.3`).
#[derive(Debug)]
pub struct PinnedSlabPool {
    page_capacity_bytes: usize,
    total_pool_bytes: u64,
    slots: Vec<PinnedSlabSlot>,
}

impl PinnedSlabPool {
    pub fn new(
        num_pages: usize,
        page_capacity_bytes: usize,
        pinned_budget_limit_bytes: u64,
    ) -> CoreResult<Self> {
        if num_pages == 0 || page_capacity_bytes == 0 {
            return Err(CoreError::Config(
                "PinnedSlabPool num_pages and page_capacity_bytes must be >= 1",
            ));
        }
        let total_usize =
            num_pages
                .checked_mul(page_capacity_bytes)
                .ok_or(CoreError::ResourceExhausted(
                    "PinnedSlabPool total byte product overflowed usize",
                ))?;
        let total_pool_bytes = u64::try_from(total_usize).map_err(|_| {
            CoreError::ResourceExhausted("PinnedSlabPool total byte count overflowed u64")
        })?;
        if total_pool_bytes > pinned_budget_limit_bytes {
            return Err(CoreError::ResourceExhausted(
                "PinnedSlabPool exceeds pinned_subset_limit_bytes budget",
            ));
        }
        let max_pages_u32 = u32::try_from(num_pages)
            .map_err(|_| CoreError::Config("PinnedSlabPool num_pages exceeds u32"))?;

        let mut slots = Vec::with_capacity(num_pages);
        for idx in 0..max_pages_u32 {
            slots.push(PinnedSlabSlot {
                page_id: PageId(idx),
                generation: 0,
                in_use: false,
                active_byte_len: 0,
                buffer: vec![0_u8; page_capacity_bytes],
                retire_fence: CompletionSet::new(),
            });
        }
        Ok(Self {
            page_capacity_bytes,
            total_pool_bytes,
            slots,
        })
    }

    #[must_use]
    pub const fn page_capacity_bytes(&self) -> usize {
        self.page_capacity_bytes
    }

    #[must_use]
    pub const fn total_pool_bytes(&self) -> u64 {
        self.total_pool_bytes
    }

    #[must_use]
    pub fn num_pages(&self) -> usize {
        self.slots.len()
    }

    /// Acquires a pinned page only if it is NOT in use AND all prior DMA tickets in its
    /// `retire_fence` have completed (`V06`).
    pub fn acquire(
        &mut self,
        requested_bytes: usize,
        tracker: &dyn EventTracker,
    ) -> CoreResult<PinnedPageHandle> {
        if requested_bytes == 0 || requested_bytes > self.page_capacity_bytes {
            return Err(CoreError::ResourceExhausted(
                "requested pinned page bytes zero or exceeds page_capacity_bytes",
            ));
        }
        for slot in &mut self.slots {
            if slot.in_use {
                continue;
            }
            if !slot.retire_fence.is_empty()
                && tracker.poll(&slot.retire_fence)? != CompletionStatus::Completed
            {
                // Pending DMA ticket: page CANNOT be recycled!
                continue;
            }
            slot.retire_fence = CompletionSet::new();
            slot.generation =
                slot.generation
                    .checked_add(1)
                    .ok_or(CoreError::ResourceExhausted(
                        "pinned page generation u64 overflow",
                    ))?;
            slot.in_use = true;
            slot.active_byte_len = requested_bytes;
            slot.buffer[..requested_bytes].fill(0);
            return Ok(PinnedPageHandle {
                page_id: slot.page_id,
                generation: slot.generation,
                byte_len: requested_bytes,
            });
        }
        Err(CoreError::ResourceExhausted(
            "no pinned slab page available (all pages active or awaiting DMA completion)",
        ))
    }

    fn slot_checked(&self, handle: PinnedPageHandle) -> CoreResult<&PinnedSlabSlot> {
        let idx = usize::try_from(handle.page_id.0)
            .map_err(|_| CoreError::InvalidLayout("invalid PageId index"))?;
        let slot = self.slots.get(idx).ok_or(CoreError::InvalidLayout(
            "PageId out of bounds in PinnedSlabPool",
        ))?;
        if !slot.in_use
            || slot.generation != handle.generation
            || slot.active_byte_len != handle.byte_len
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                "",
                None,
                Some(format!("pinned_page_{}", handle.page_id.0)),
                format!("in_use=true gen={}", slot.generation),
                format!("in_use={} handle_gen={}", slot.in_use, handle.generation),
                "do not access released or stale-generation PinnedPageHandle",
            )));
        }
        Ok(slot)
    }

    fn slot_checked_mut(&mut self, handle: PinnedPageHandle) -> CoreResult<&mut PinnedSlabSlot> {
        let idx = usize::try_from(handle.page_id.0)
            .map_err(|_| CoreError::InvalidLayout("invalid PageId index"))?;
        let slot = self.slots.get_mut(idx).ok_or(CoreError::InvalidLayout(
            "PageId out of bounds in PinnedSlabPool",
        ))?;
        if !slot.in_use
            || slot.generation != handle.generation
            || slot.active_byte_len != handle.byte_len
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                "",
                None,
                Some(format!("pinned_page_{}", handle.page_id.0)),
                format!("in_use=true gen={}", slot.generation),
                format!("in_use={} handle_gen={}", slot.in_use, handle.generation),
                "do not mutate released or stale-generation PinnedPageHandle",
            )));
        }
        Ok(slot)
    }

    pub fn write_bytes(&mut self, handle: PinnedPageHandle, src: &[u8]) -> CoreResult<()> {
        if src.len() != handle.byte_len {
            return Err(CoreError::InvalidLayout(
                "write_bytes length mismatch with PinnedPageHandle",
            ));
        }
        let slot = self.slot_checked_mut(handle)?;
        slot.buffer[..handle.byte_len].copy_from_slice(src);
        Ok(())
    }

    pub fn read_bytes(&self, handle: PinnedPageHandle) -> CoreResult<&[u8]> {
        let slot = self.slot_checked(handle)?;
        Ok(&slot.buffer[..handle.byte_len])
    }

    pub fn write_f32_slice(&mut self, handle: PinnedPageHandle, values: &[f32]) -> CoreResult<()> {
        let expected_bytes = values
            .len()
            .checked_mul(4)
            .ok_or(CoreError::InvalidLayout("f32 byte length overflow"))?;
        if expected_bytes != handle.byte_len {
            return Err(CoreError::InvalidLayout(
                "write_f32_slice byte length mismatch with PinnedPageHandle",
            ));
        }
        let slot = self.slot_checked_mut(handle)?;
        for (chunk, &val) in slot.buffer[..expected_bytes]
            .chunks_exact_mut(4)
            .zip(values.iter())
        {
            chunk.copy_from_slice(&val.to_le_bytes());
        }
        Ok(())
    }

    pub fn read_f32_vec(&self, handle: PinnedPageHandle) -> CoreResult<Vec<f32>> {
        if handle.byte_len % 4 != 0 {
            return Err(CoreError::InvalidLayout(
                "PinnedPageHandle byte_len is not a multiple of 4 for f32 read",
            ));
        }
        let raw = self.read_bytes(handle)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Marks `handle` retired while attaching `dma_fence`; the underlying page cannot be
    /// re-acquired until `tracker.poll(&dma_fence)` reports `Completed` (`V06`).
    pub fn release_with_fence(
        &mut self,
        handle: PinnedPageHandle,
        dma_fence: CompletionSet,
    ) -> CoreResult<()> {
        let slot = self.slot_checked_mut(handle)?;
        slot.retire_fence.merge_from(&dma_fence);
        slot.in_use = false;
        slot.active_byte_len = 0;
        Ok(())
    }
}

/// Versioned host parameter store separating trainable FP32 master weights from read-only frozen
/// range descriptors (`D11`, `§7.2–§7.4`, `§8.2`).
#[derive(Debug)]
pub struct VersionedHostStore {
    param_version: u64,
    catalog: ParamCatalog,
    trainable_master_f32: BTreeMap<ParamId, Vec<f32>>,
    frozen_descriptors: BTreeMap<ParamId, ParamSourceSlice>,
    pinned_pool: PinnedSlabPool,
}

impl VersionedHostStore {
    pub fn new(
        catalog: ParamCatalog,
        initial_trainable_master: BTreeMap<ParamId, Vec<f32>>,
        pinned_pool: PinnedSlabPool,
        initial_version: u64,
    ) -> CoreResult<Self> {
        let mut frozen_descriptors = BTreeMap::new();
        for (&cid, entry) in catalog.canonical_entries() {
            if entry.trainable {
                if entry.param_version != initial_version {
                    return Err(CoreError::Config(
                        "ParamCatalog initial trainable param_version mismatch",
                    ));
                }
                let buf = initial_trainable_master.get(&cid).ok_or(CoreError::Config(
                    "missing initial FP32 master weights for trainable canonical ParamId",
                ))?;
                if buf.len() != entry.numel || buf.iter().any(|v| !v.is_finite()) {
                    return Err(CoreError::InvalidLayout(
                        "initial trainable FP32 master weights have wrong length or non-finite value",
                    ));
                }
            } else {
                if initial_trainable_master.contains_key(&cid) {
                    return Err(CoreError::Config(
                        "frozen canonical ParamId must not hold mutable trainable master buffer",
                    ));
                }
                frozen_descriptors.insert(cid, entry.source.clone());
            }
        }
        if initial_trainable_master.len() != catalog.canonical_trainable_ids().len() {
            return Err(CoreError::Config(
                "initial_trainable_master contains unknown canonical ParamId",
            ));
        }

        Ok(Self {
            param_version: initial_version,
            catalog,
            trainable_master_f32: initial_trainable_master,
            frozen_descriptors,
            pinned_pool,
        })
    }

    #[must_use]
    pub const fn param_version(&self) -> u64 {
        self.param_version
    }

    #[must_use]
    pub const fn catalog(&self) -> &ParamCatalog {
        &self.catalog
    }

    #[must_use]
    pub const fn pinned_pool(&self) -> &PinnedSlabPool {
        &self.pinned_pool
    }

    pub fn pinned_pool_mut(&mut self) -> &mut PinnedSlabPool {
        &mut self.pinned_pool
    }

    #[must_use]
    pub fn frozen_descriptor(&self, canonical_id: ParamId) -> Option<&ParamSourceSlice> {
        self.frozen_descriptors.get(&canonical_id)
    }

    #[must_use]
    pub fn all_trainable_master_weights(&self) -> &BTreeMap<ParamId, Vec<f32>> {
        &self.trainable_master_f32
    }

    fn enforce_version(&self, expected_version: u64) -> CoreResult<()> {
        if expected_version != self.param_version {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                "",
                None,
                Some("param_version".into()),
                self.param_version.to_string(),
                expected_version.to_string(),
                "all weight reads within a step must bind the locked step param_version",
            )));
        }
        Ok(())
    }

    pub fn trainable_master_slice(
        &self,
        canonical_id: ParamId,
        expected_version: u64,
    ) -> CoreResult<&[f32]> {
        self.enforce_version(expected_version)?;
        self.trainable_master_f32
            .get(&canonical_id)
            .map(Vec::as_slice)
            .ok_or(CoreError::InvalidLayout(
                "requested canonical ParamId is not a trainable master buffer",
            ))
    }

    /// Stages a canonical parameter (or logical alias view projected via `AliasLayoutTransform`)
    /// as FP32 into a fenced [`PinnedPageHandle`] at `expected_version`.
    ///
    /// - Trainable parameters read from `trainable_master_f32`.
    /// - Frozen parameters stream on-demand via `reader` from `frozen_descriptors` and verify
    ///   their sealed `frozen_sha256` without allocating persistent host master storage!
    pub fn stage_logical_param_f32_to_pinned(
        &mut self,
        logical_id: ParamId,
        expected_version: u64,
        reader: Option<&dyn WeightRangeReader>,
        tracker: &dyn EventTracker,
    ) -> CoreResult<PinnedPageHandle> {
        self.enforce_version(expected_version)?;
        let desc =
            self.catalog
                .resolve_logical(logical_id)
                .cloned()
                .ok_or(CoreError::InvalidLayout(
                    "unknown logical ParamId in stage_logical_param_f32_to_pinned",
                ))?;
        let canon_id = desc.canonical_param_id;
        let entry = self
            .catalog
            .canonical_entry(canon_id)
            .ok_or(CoreError::InvalidLayout("missing canonical entry"))?;
        let numel = entry.numel;

        let canonical_f32: Vec<f32> = if entry.trainable {
            self.trainable_master_f32
                .get(&canon_id)
                .ok_or(CoreError::InvalidLayout("missing trainable master buffer"))?
                .clone()
        } else {
            let rdr = reader.ok_or(CoreError::Config(
                "WeightRangeReader required to stream frozen parameter into pinned page",
            ))?;
            let src = self
                .frozen_descriptors
                .get(&canon_id)
                .ok_or(CoreError::InvalidLayout("missing frozen source descriptor"))?;
            let elem_bytes = src.wire_dtype.element_bytes() as u64;
            if src.byte_offset % elem_bytes != 0 {
                return Err(CoreError::InvalidLayout(
                    "frozen source byte_offset not aligned to wire_dtype element_bytes",
                ));
            }
            let vals = rdr.read_tensor_f32(&src.shard_rel_path, &src.tensor_name, 0, numel)?;
            self.catalog.verify_frozen_weights(canon_id, &vals)?;
            vals
        };

        let view_f32 = desc.transform.project_canonical_to_view(&canonical_f32)?;
        let req_bytes = view_f32
            .len()
            .checked_mul(4)
            .ok_or(CoreError::ResourceExhausted(
                "pinned staging f32 byte overflow",
            ))?;
        let handle = self.pinned_pool.acquire(req_bytes, tracker)?;
        self.pinned_pool.write_f32_slice(handle, &view_f32)?;
        Ok(handle)
    }

    /// Atomically publishes committed `next_version = expected_version + 1` trainable FP32 master
    /// weights after validating every `ParamId`, length, finiteness, and frozen immutability (`V05`).
    pub fn apply_committed_candidates(
        &mut self,
        expected_version: u64,
        next_version: u64,
        updates: &BTreeMap<ParamId, Vec<f32>>,
    ) -> CoreResult<()> {
        self.enforce_version(expected_version)?;
        if next_version
            != expected_version
                .checked_add(1)
                .ok_or(CoreError::NumericalFault("param_version u64 overflow"))?
        {
            return Err(CoreError::InvalidLayout(
                "apply_committed_candidates requires next_version == expected_version + 1",
            ));
        }

        // Phase 1: pre-validate ALL updates before mutating a single weight!
        for (pid, next_w) in updates {
            let entry = self
                .catalog
                .canonical_entry(*pid)
                .ok_or(CoreError::InvalidLayout(
                    "candidate update references unknown canonical ParamId",
                ))?;
            if !entry.trainable || self.frozen_descriptors.contains_key(pid) {
                return Err(CoreError::NumericalFault(
                    "attempted to publish candidate update to frozen canonical parameter",
                ));
            }
            if next_w.len() != entry.numel {
                return Err(CoreError::InvalidLayout(
                    "candidate master weight length mismatch with canonical entry",
                ));
            }
            if next_w.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite candidate master weight rejected before host publish",
                ));
            }
        }

        // Phase 2: commit atomically in memory
        self.catalog
            .advance_param_version(expected_version, next_version)?;
        for (pid, next_w) in updates {
            if let Some(slot) = self.trainable_master_f32.get_mut(pid) {
                slot.clone_from(next_w);
            }
        }
        self.param_version = next_version;
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_autodiff_tape::ParamAliasTable;
    use tensvode_backend_event::{ControllableEventTracker, TicketIssuer, TimelineId};
    use tensvode_core_dtype::DType;
    use tensvode_core_types::DeviceId;

    use crate::catalog::{AliasLayoutTransform, LogicalParamRegistration};

    #[test]
    fn v06_pinned_pool_blocks_recycle_until_dma_ticket_completes_and_rejects_stale_generation() {
        let tracker = ControllableEventTracker::new();
        let tl = TimelineId {
            device: DeviceId(0),
            generation: 1,
            queue: 0,
        };
        let mut issuer = TicketIssuer::new(tl);
        let mut pool = PinnedSlabPool::new(1, 64, 64).unwrap();

        let h1 = pool.acquire(16, &tracker).unwrap();
        assert_eq!(h1.generation, 1);
        pool.write_f32_slice(h1, &[1.0, 2.0, 3.0, 4.0]).unwrap();

        // Release with pending H2D DMA ticket
        let t1 = issuer.issue_next();
        let mut fence = CompletionSet::new();
        fence.insert_ticket(t1);
        pool.release_with_fence(h1, fence).unwrap();

        // Stale handle read MUST fail immediately
        assert!(pool.read_f32_vec(h1).is_err());
        // Acquire while DMA ticket t1 is still Pending MUST fail!
        assert!(pool.acquire(16, &tracker).is_err());

        // Complete DMA ticket -> page can now be recycled with generation = 2!
        tracker.advance_completed(t1);
        let h2 = pool.acquire(16, &tracker).unwrap();
        assert_eq!(h2.page_id, h1.page_id);
        assert_eq!(h2.generation, 2);
        // Old handle h1 (generation 1) STILL rejected!
        assert!(pool.read_f32_vec(h1).is_err());
        assert_eq!(pool.read_f32_vec(h2).unwrap(), vec![0.0; 4]);
    }

    #[test]
    fn d11_versioned_host_store_isolates_versions_and_protects_frozen_params() {
        let mut table = ParamAliasTable::new();
        let p_train = ParamId(1);
        let p_frozen = ParamId(2);
        table.register_owned(p_train, 4).unwrap();
        let frozen_w = [0.25_f32, -0.5, 0.75, 1.0];
        table.register_frozen(p_frozen, &frozen_w, None).unwrap();

        let regs = vec![
            LogicalParamRegistration {
                logical_param_id: p_train,
                logical_name: "lora_a".into(),
                declared_canonical_id: Some(p_train),
                declared_alias_group: None,
                transform: AliasLayoutTransform::Identity,
                trainable: true,
                weight_decay: false,
                explicitly_cloned_from: None,
                source: Some(ParamSourceSlice {
                    shard_rel_path: "s.safetensors".into(),
                    tensor_name: "lora_a".into(),
                    byte_offset: 0,
                    byte_len: 16,
                    wire_dtype: DType::FP32,
                    shape: vec![2, 2],
                }),
                preferred_owner_rank: Some(0),
                frozen_sha256: None,
            },
            LogicalParamRegistration {
                logical_param_id: p_frozen,
                logical_name: "base_w".into(),
                declared_canonical_id: Some(p_frozen),
                declared_alias_group: None,
                transform: AliasLayoutTransform::Identity,
                trainable: false,
                weight_decay: false,
                explicitly_cloned_from: None,
                source: Some(ParamSourceSlice {
                    shard_rel_path: "s.safetensors".into(),
                    tensor_name: "base_w".into(),
                    byte_offset: 16,
                    byte_len: 16,
                    wire_dtype: DType::FP32,
                    shape: vec![2, 2],
                }),
                preferred_owner_rank: Some(0),
                frozen_sha256: Some(crate::catalog::compute_f32_slice_sha256(&frozen_w)),
            },
        ];
        let catalog = ParamCatalog::build_from_alias_table(&table, &regs, 1, 5).unwrap();
        let pool = PinnedSlabPool::new(2, 64, 128).unwrap();
        let mut store = VersionedHostStore::new(
            catalog,
            BTreeMap::from([(p_train, vec![1.0, 2.0, 3.0, 4.0])]),
            pool,
            5,
        )
        .unwrap();

        // Wrong version read rejected
        assert!(store.trainable_master_slice(p_train, 4).is_err());
        assert_eq!(
            store.trainable_master_slice(p_train, 5).unwrap(),
            &[1.0, 2.0, 3.0, 4.0]
        );

        // Attempt to update frozen parameter rejected without mutating version 5!
        let bad_upd = BTreeMap::from([(p_frozen, vec![9.0; 4])]);
        assert!(store.apply_committed_candidates(5, 6, &bad_upd).is_err());
        assert_eq!(store.param_version(), 5);

        // Valid atomic publish 5 -> 6
        let ok_upd = BTreeMap::from([(p_train, vec![1.5, 2.5, 3.5, 4.5])]);
        store.apply_committed_candidates(5, 6, &ok_upd).unwrap();
        assert_eq!(store.param_version(), 6);
        assert_eq!(
            store.trainable_master_slice(p_train, 6).unwrap(),
            &[1.5, 2.5, 3.5, 4.5]
        );
    }
}

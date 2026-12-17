//! Deterministic causal LRU and clairvoyant Belady MIN replay engines for `expert.replay_trace.v1`.

use crate::trace_replay::{SanitizedRouteStep, TraceReplayMode, TraceReplayPolicy};
use std::collections::{BTreeMap, BTreeSet};
use tensvode_quant_core::{CancelToken, CoreError, CoreResult, QuantErrorCode, checked_align_up};

pub(crate) type ExpertKey = (u32, u32);

#[derive(Clone, Copy, Debug)]
struct SlotEntry {
    last_used_tick: u64,
    is_unconsumed_prefetch: bool,
}

pub(crate) fn physical_bytes_for_mode(
    mode: TraceReplayMode,
    logical_expert_bytes: u64,
    ssd_align: u64,
) -> CoreResult<u64> {
    match mode {
        TraceReplayMode::AllResident | TraceReplayMode::SlotSwapIndex => Ok(logical_expert_bytes),
        TraceReplayMode::Materialized => checked_align_up(logical_expert_bytes, 4_096),
        TraceReplayMode::RealSsd | TraceReplayMode::FutureOracleUpperBound => {
            let aligned = checked_align_up(logical_expert_bytes, ssd_align)?;
            // Account for 32-byte Merkle leaf verification digest read per 4 MiB shard leaf.
            let merkle_leaves = aligned.div_ceil(4 * 1024 * 1024);
            aligned.checked_add(merkle_leaves * 32).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "expert.replay_trace.v1",
                    "physical SSD byte calculation overflow",
                )
            })
        }
        TraceReplayMode::IdealHit => Ok(0),
    }
}

pub(crate) fn replay_causal_lru(
    steps: &[SanitizedRouteStep],
    mode: TraceReplayMode,
    policy: TraceReplayPolicy,
    cancel: &CancelToken,
) -> CoreResult<(u64, u64, u64, u64, u64, u64, u64)> {
    let mut slots: BTreeMap<ExpertKey, SlotEntry> = BTreeMap::new();
    let mut seen_bytes: BTreeMap<ExpertKey, u64> = BTreeMap::new();
    let mut tick = 0_u64;
    let mut hits = 0_u64;
    let mut misses = 0_u64;
    let mut prefetched = 0_u64;
    let mut consumed = 0_u64;
    let mut wasted = 0_u64;
    let mut physical_read_bytes = 0_u64;

    let max_prefetch_resident = policy
        .slot_capacity
        .saturating_sub(policy.demand_reserved_slots);

    for step in steps {
        cancel.check("expert.replay_trace.v1")?;
        let mut step_pinned: BTreeSet<ExpertKey> = BTreeSet::new();
        for (&origin, &bytes) in step.origin_ids.iter().zip(step.bytes_per_expert.iter()) {
            tick += 1;
            let key = (step.layer_idx, origin);
            seen_bytes.insert(key, bytes);
            step_pinned.insert(key);
            if let Some(entry) = slots.get_mut(&key) {
                hits += 1;
                if entry.is_unconsumed_prefetch {
                    entry.is_unconsumed_prefetch = false;
                    consumed += 1;
                }
                entry.last_used_tick = tick;
            } else {
                misses += 1;
                if slots.len() >= policy.slot_capacity {
                    evict_lru_slot(&mut slots, &step_pinned, &mut wasted);
                }
                let read_b = physical_bytes_for_mode(mode, bytes, policy.ssd_page_align_bytes)?;
                physical_read_bytes = physical_read_bytes.checked_add(read_b).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "expert.replay_trace.v1",
                        "physical_read_bytes overflow",
                    )
                })?;
                slots.insert(
                    key,
                    SlotEntry {
                        last_used_tick: tick,
                        is_unconsumed_prefetch: false,
                    },
                );
            }
        }

        // Strictly causal online prefetch: predicts same origin_id on `layer_idx + 1`
        // without peeking at future steps, while respecting `demand_reserved_slots`.
        if policy.prefetch_lookahead > 0 && max_prefetch_resident > 0 {
            let next_layer = step.layer_idx.saturating_add(1);
            let mut issued = 0_usize;
            for &origin in &step.origin_ids {
                if issued >= policy.prefetch_lookahead {
                    break;
                }
                let cand = (next_layer, origin);
                if slots.contains_key(&cand) {
                    continue;
                }
                // Strictly causal (A2-M4): only use sizes observed from past steps (never peeking at future trace steps!).
                let Some(&cand_bytes) = seen_bytes.get(&cand) else {
                    continue;
                };
                let unconsumed_now = slots.values().filter(|e| e.is_unconsumed_prefetch).count();
                if unconsumed_now >= max_prefetch_resident {
                    break;
                }
                if slots.len() >= policy.slot_capacity {
                    evict_lru_slot(&mut slots, &step_pinned, &mut wasted);
                }
                let read_b =
                    physical_bytes_for_mode(mode, cand_bytes, policy.ssd_page_align_bytes)?;
                physical_read_bytes = physical_read_bytes.checked_add(read_b).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "expert.replay_trace.v1",
                        "physical_read_bytes overflow",
                    )
                })?;
                tick += 1;
                slots.insert(
                    cand,
                    SlotEntry {
                        last_used_tick: tick,
                        is_unconsumed_prefetch: true,
                    },
                );
                prefetched += 1;
                issued += 1;
            }
        }
    }

    let outstanding = slots.values().filter(|e| e.is_unconsumed_prefetch).count() as u64;
    Ok((
        hits,
        misses,
        prefetched,
        consumed,
        wasted,
        outstanding,
        physical_read_bytes,
    ))
}

fn evict_lru_slot(
    slots: &mut BTreeMap<ExpertKey, SlotEntry>,
    pinned: &BTreeSet<ExpertKey>,
    wasted: &mut u64,
) {
    let victim = slots
        .iter()
        .filter(|(k, _)| !pinned.contains(*k))
        .min_by_key(|(k, v)| (v.last_used_tick, *k))
        .or_else(|| slots.iter().min_by_key(|(k, v)| (v.last_used_tick, *k)))
        .map(|(k, _)| *k);
    if let Some(v_key) = victim
        && let Some(removed) = slots.remove(&v_key)
        && removed.is_unconsumed_prefetch
    {
        *wasted += 1;
    }
}

pub(crate) fn replay_future_oracle(
    steps: &[SanitizedRouteStep],
    known_bytes: &BTreeMap<ExpertKey, u64>,
    policy: TraceReplayPolicy,
    cancel: &CancelToken,
) -> CoreResult<(u64, u64, u64, u64, u64, u64, u64)> {
    let mut seq: Vec<(ExpertKey, u64)> = Vec::new();
    for step in steps {
        for (&origin, &bytes) in step.origin_ids.iter().zip(step.bytes_per_expert.iter()) {
            seq.push(((step.layer_idx, origin), bytes));
        }
    }

    let mut next_use = vec![usize::MAX; seq.len()];
    let mut last_seen: BTreeMap<ExpertKey, usize> = BTreeMap::new();
    for pos in (0..seq.len()).rev() {
        let key = seq[pos].0;
        if let Some(&nxt) = last_seen.get(&key) {
            next_use[pos] = nxt;
        }
        last_seen.insert(key, pos);
    }

    let mut resident: BTreeMap<ExpertKey, (usize, bool)> = BTreeMap::new();
    let mut hits = 0_u64;
    let mut misses = 0_u64;
    let mut prefetched = 0_u64;
    let mut consumed = 0_u64;
    let mut wasted = 0_u64;
    let mut physical_read_bytes = 0_u64;

    for (pos, &(key, bytes)) in seq.iter().enumerate() {
        if pos % 256 == 0 {
            cancel.check("expert.replay_trace.v1")?;
        }
        if let Some(entry) = resident.get_mut(&key) {
            hits += 1;
            if entry.1 {
                entry.1 = false;
                consumed += 1;
            }
            entry.0 = next_use[pos];
        } else {
            misses += 1;
            if resident.len() >= policy.slot_capacity {
                evict_belady_farthest(&mut resident, key, &mut wasted);
            }
            let read_b = physical_bytes_for_mode(
                TraceReplayMode::FutureOracleUpperBound,
                bytes,
                policy.ssd_page_align_bytes,
            )?;
            physical_read_bytes = physical_read_bytes.checked_add(read_b).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "expert.replay_trace.v1",
                    "oracle physical_read_bytes overflow",
                )
            })?;
            resident.insert(key, (next_use[pos], false));
        }

        if policy.prefetch_lookahead > 0 && policy.slot_capacity > 1 {
            let horizon = (pos + 1 + policy.prefetch_lookahead).min(seq.len());
            for (future_pos, &(f_key, _)) in seq.iter().enumerate().take(horizon).skip(pos + 1) {
                if resident.contains_key(&f_key) {
                    continue;
                }
                let Some(&f_bytes) = known_bytes.get(&f_key) else {
                    continue;
                };
                let can_evict_farther = resident
                    .iter()
                    .filter(|(k, _)| **k != key)
                    .any(|(_, &(nu, _))| nu > future_pos);
                if resident.len() < policy.slot_capacity || can_evict_farther {
                    if resident.len() >= policy.slot_capacity {
                        evict_belady_farthest(&mut resident, key, &mut wasted);
                    }
                    let read_b = physical_bytes_for_mode(
                        TraceReplayMode::FutureOracleUpperBound,
                        f_bytes,
                        policy.ssd_page_align_bytes,
                    )?;
                    physical_read_bytes =
                        physical_read_bytes.checked_add(read_b).ok_or_else(|| {
                            CoreError::quant(
                                QuantErrorCode::BlockGeometry,
                                "expert.replay_trace.v1",
                                "oracle prefetch physical_read_bytes overflow",
                            )
                        })?;
                    resident.insert(f_key, (future_pos, true));
                    prefetched += 1;
                }
            }
        }
    }

    let outstanding = resident.values().filter(|&&(_, p)| p).count() as u64;
    Ok((
        hits,
        misses,
        prefetched,
        consumed,
        wasted,
        outstanding,
        physical_read_bytes,
    ))
}

fn evict_belady_farthest(
    resident: &mut BTreeMap<ExpertKey, (usize, bool)>,
    keep_key: ExpertKey,
    wasted: &mut u64,
) {
    let victim = resident
        .iter()
        .filter(|(k, _)| **k != keep_key)
        .max_by_key(|(k, (next_u, _))| (*next_u, *k))
        .or_else(|| resident.iter().max_by_key(|(k, (next_u, _))| (*next_u, *k)))
        .map(|(k, _)| *k);
    if let Some(v_key) = victim
        && let Some((_, was_unconsumed)) = resident.remove(&v_key)
        && was_unconsumed
    {
        *wasted += 1;
    }
}

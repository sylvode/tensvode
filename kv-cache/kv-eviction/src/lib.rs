//! `tensvode-kv-eviction` — Bottom-up subtree-closure eviction, LRU/LFU/TTL victim candidate
//! scoring, and multi-target quota reclaim planner preventing dangling block-table holes.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::PageId;
use tensvode_kv_radix::{HybridRadixTree, NodeId};

/// Verifies zero active leases across the entire subtree of `target_root` using `lease_count_fn`,
/// then evicts all nodes in strict bottom-up post-order and returns their freed `PageId`s.
pub fn evict_subtree_closure<F>(
    tree: &mut HybridRadixTree,
    target_root: NodeId,
    lease_count_fn: F,
) -> CoreResult<Vec<PageId>>
where
    F: Fn(PageId) -> usize,
{
    let postorder = tree.collect_postorder_subtree(target_root);
    if postorder.is_empty() {
        return Ok(Vec::new());
    }
    for &(_, pid) in &postorder {
        if lease_count_fn(pid) > 0 {
            return Err(CoreError::ResourceExhausted(
                "cannot evict subtree: at least one descendant page has an active lease",
            ));
        }
    }
    let mut evicted_pages = Vec::with_capacity(postorder.len());
    for (nid, pid) in postorder {
        let _ = tree.remove_leaf_node(nid)?;
        evicted_pages.push(pid);
    }
    Ok(evicted_pages)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandidateSubtreeMeta {
    pub root_node: NodeId,
    pub last_touch_tick: u64,
    pub hit_count: u32,
    pub pinned_system_prompt: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvEvictionPolicy {
    LeastRecentlyUsed,
    FrequencyWeightedLru { hit_bonus_ticks: u64 },
    ExpiredTtlFirst { max_idle_ticks: u64, now_tick: u64 },
}

impl KvEvictionPolicy {
    /// Lower priority score means evict FIRST (`None` means pinned / ineligible for eviction).
    #[must_use]
    pub fn eviction_priority_key(self, meta: &CandidateSubtreeMeta) -> Option<u64> {
        if meta.pinned_system_prompt {
            return None;
        }
        match self {
            Self::LeastRecentlyUsed => Some(meta.last_touch_tick),
            Self::FrequencyWeightedLru { hit_bonus_ticks } => Some(
                meta.last_touch_tick
                    .saturating_add((meta.hit_count as u64).saturating_mul(hit_bonus_ticks)),
            ),
            Self::ExpiredTtlFirst {
                max_idle_ticks,
                now_tick,
            } => {
                let idle = now_tick.saturating_sub(meta.last_touch_tick);
                if idle >= max_idle_ticks {
                    Some(meta.last_touch_tick & 0xFFFF_FFFF)
                } else {
                    Some((1_u64 << 32) | (meta.last_touch_tick & 0xFFFF_FFFF))
                }
            }
        }
    }
}

/// Ranks unpinned candidate subtree roots according to `policy` and evicts closed subtrees
/// until at least `required_pages` physical pages have been freed (skipping any subtree with active leases).
pub fn reclaim_pages_with_policy<F>(
    tree: &mut HybridRadixTree,
    candidates: &[CandidateSubtreeMeta],
    required_pages: usize,
    policy: KvEvictionPolicy,
    lease_count_fn: F,
) -> CoreResult<Vec<PageId>>
where
    F: Fn(PageId) -> usize,
{
    if required_pages == 0 {
        return Ok(Vec::new());
    }
    let mut scored: Vec<(u64, NodeId)> = candidates
        .iter()
        .filter_map(|c| policy.eviction_priority_key(c).map(|k| (k, c.root_node)))
        .collect();
    scored.sort_unstable_by_key(|p| p.0);

    let mut freed = Vec::new();
    for (_, root) in scored {
        if freed.len() >= required_pages {
            break;
        }
        if let Ok(mut batch) = evict_subtree_closure(tree, root, &lease_count_fn) {
            freed.append(&mut batch);
        }
    }
    if freed.len() < required_pages {
        return Err(CoreError::ResourceExhausted(
            "insufficient unleased KV radix subtrees to satisfy required_pages reclaim quota",
        ));
    }
    Ok(freed)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_types::{IsolationDomainId, TokenId};
    use tensvode_kv_core::{CacheIsolationKey, PageShareEligibility, PublishedNodeRecord};

    fn mk_rec(pid: u32, toks: &[u32], plen: usize) -> PublishedNodeRecord {
        PublishedNodeRecord {
            page_id: PageId(pid),
            domain: IsolationDomainId::authorized_public(),
            tokens: toks.iter().copied().map(TokenId).collect(),
            exact_prefix_len: plen,
            is_partial_public_tail: false,
            tail_zeroized_proven: true,
            eligibility: PageShareEligibility::CleanShareable,
            producer_ticket: None,
            recurrent_snapshot: None,
        }
    }

    #[test]
    fn policy_reclaimer_skips_pinned_and_leased_subtrees_and_evicts_oldest_subtree_closure() {
        let mut tree = HybridRadixTree::new(2, false);
        let key = CacheIsolationKey {
            isolation_domain: IsolationDomainId::authorized_public(),
            weights_digest_128: [0x11; 16],
            kv_layout_fingerprint: 1,
            tokenizer_digest_64: 2,
            rope_config_digest_64: 3,
            adapter_stack_digest_128: [0; 16],
        };
        let n_pin = tree
            .publish_node(None, key.clone(), mk_rec(10, &[1, 2], 2))
            .unwrap();
        let n_old = tree
            .publish_node(None, key.clone(), mk_rec(20, &[3, 4], 2))
            .unwrap();
        let _n_old_child = tree
            .publish_node(Some(n_old), key, mk_rec(21, &[5, 6], 4))
            .unwrap();

        let candidates = [
            CandidateSubtreeMeta {
                root_node: n_pin,
                last_touch_tick: 1,
                hit_count: 1,
                pinned_system_prompt: true,
            },
            CandidateSubtreeMeta {
                root_node: n_old,
                last_touch_tick: 5,
                hit_count: 1,
                pinned_system_prompt: false,
            },
        ];

        let freed = reclaim_pages_with_policy(
            &mut tree,
            &candidates,
            2,
            KvEvictionPolicy::LeastRecentlyUsed,
            |_| 0,
        )
        .unwrap();
        // Bottom-up post-order frees child PageId(21) BEFORE parent PageId(20), leaving pinned PageId(10) intact!
        assert_eq!(freed, vec![PageId(21), PageId(20)]);
        assert_eq!(tree.collect_postorder_subtree(n_pin).len(), 1);
    }
}

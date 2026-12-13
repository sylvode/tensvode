//! `tensvode-kv-radix` — Isolation-aware prefix tree enforcing:
//! 1. `node_len <= prompt_len - 1` Frontier Invariant & exact snapshot boundary on hybrid models.
//! 2. Cross-queue `producer_ticket` device wait insertion (`enqueue_device_wait`) before read/D2H.
//! 3. `PrivateTainted` stop-string page rejection & bottom-up subtree-closure eviction.

use std::collections::HashMap;
use tensvode_backend_event::{CompletionSet, EventTracker, TimelineId};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, PageId, TokenId};
use tensvode_kv_core::{
    CacheIsolationKey, PageShareEligibility, PublishedNodeRecord, RecurrentCheckpoint,
};

pub type NodeId = u64;

#[derive(Clone, Debug)]
pub struct RadixNode {
    pub id: NodeId,
    pub parent: Option<NodeId>,
    pub children: Vec<NodeId>,
    pub key: CacheIsolationKey,
    pub record: PublishedNodeRecord,
    pub last_access_tick: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PrefixMatchOutcome {
    pub restored_len: usize,
    pub matched_pages: Vec<PageId>,
    pub recurrent_snapshot: Option<RecurrentCheckpoint>,
    pub matched_public_prefix: bool,
}

#[derive(Debug)]
pub struct HybridRadixTree {
    page_size: usize,
    has_recurrent_layers: bool,
    next_node_id: NodeId,
    tick: u64,
    nodes: HashMap<NodeId, RadixNode>,
    roots: Vec<NodeId>,
}

impl HybridRadixTree {
    #[must_use]
    pub fn new(page_size: usize, has_recurrent_layers: bool) -> Self {
        Self {
            page_size: page_size.max(1),
            has_recurrent_layers,
            next_node_id: 1,
            tick: 1,
            nodes: HashMap::new(),
            roots: Vec::new(),
        }
    }

    /// Publishes a materialized node into the radix tree.
    /// Rejects `PrivateTainted` pages, private pages claiming public domain, unzeroized partial public tails,
    /// or hybrid nodes lacking a paired `RecurrentCheckpoint` of matching length.
    pub fn publish_node(
        &mut self,
        parent: Option<NodeId>,
        key: CacheIsolationKey,
        record: PublishedNodeRecord,
    ) -> CoreResult<NodeId> {
        if record.eligibility == PageShareEligibility::PrivateTainted {
            return Err(CoreError::InvalidLayout(
                "stop-string cropped PrivateTainted page cannot be published to shared kv-radix",
            ));
        }
        if key.isolation_domain != record.domain {
            return Err(CoreError::Config(
                "isolation key domain differs from page domain",
            ));
        }
        if record.is_partial_public_tail {
            if !record.domain.is_public() {
                return Err(CoreError::Config(
                    "partial tail node only permitted for authorized public domain",
                ));
            }
            if !record.tail_zeroized_proven {
                return Err(CoreError::InvalidLayout(
                    "partial public tail requires proven zeroed tail slots",
                ));
            }
        } else if record.tokens.len() % self.page_size != 0 && !record.tokens.is_empty() {
            // Non-partial nodes must end on exact full-page boundary
            if record.exact_prefix_len % self.page_size != 0 {
                return Err(CoreError::InvalidLayout(
                    "shared private node must end on full page boundary",
                ));
            }
        }
        if self.has_recurrent_layers {
            match &record.recurrent_snapshot {
                Some(snap) if snap.exact_prefix_len == record.exact_prefix_len => {}
                _ => {
                    return Err(CoreError::InvalidLayout(
                        "hybrid model kv-radix node requires paired RecurrentCheckpoint at exact_prefix_len",
                    ));
                }
            }
        }

        let id = self.next_node_id;
        self.next_node_id += 1;
        self.tick += 1;
        let node = RadixNode {
            id,
            parent,
            children: Vec::new(),
            key,
            record,
            last_access_tick: self.tick,
        };
        self.nodes.insert(id, node);
        if let Some(pid) = parent {
            if let Some(pnode) = self.nodes.get_mut(&pid) {
                pnode.children.push(id);
            }
        } else {
            self.roots.push(id);
        }
        Ok(id)
    }

    /// Matches the longest valid prefix `<= prompt_tokens.len() - 1` (Frontier Invariant),
    /// checking private tenant domain AND authorized public domain, and inserting `enqueue_device_wait`
    /// onto `consumer_queue` for every matched page's `producer_ticket`!
    pub fn match_prefix_for_prompt(
        &mut self,
        tenant_key: &CacheIsolationKey,
        prompt_tokens: &[TokenId],
        consumer_queue: TimelineId,
        tracker: &dyn EventTracker,
    ) -> CoreResult<PrefixMatchOutcome> {
        if prompt_tokens.len() <= 1 {
            return Ok(PrefixMatchOutcome {
                restored_len: 0,
                matched_pages: Vec::new(),
                recurrent_snapshot: None,
                matched_public_prefix: false,
            });
        }
        let max_restore = prompt_tokens.len() - 1;
        let public_key = tenant_key.with_domain(IsolationDomainId::authorized_public());

        let mut best_node: Option<(NodeId, usize, bool)> = None;
        let all_ids: Vec<NodeId> = self.nodes.keys().copied().collect();
        for nid in all_ids {
            let Some(node) = self.nodes.get(&nid) else {
                continue;
            };
            let is_pub = node.key == public_key;
            let is_priv = node.key == *tenant_key;
            if !is_pub && !is_priv {
                continue;
            }
            let nlen = node.record.exact_prefix_len;
            if prompt_tokens.len() < node.record.tokens.len() {
                // Check if partial slice inside a pure-Transformer node is valid
                if self.has_recurrent_layers {
                    continue;
                }
            }
            if self.has_recurrent_layers {
                // Hybrid model STRICT rule: exact snapshot boundary `nlen <= max_restore` ONLY!
                if nlen > max_restore || !prompt_tokens.starts_with(&node.record.tokens) {
                    continue;
                }
                if best_node.is_none_or(|(_, best_len, _)| nlen > best_len) {
                    best_node = Some((nid, nlen, is_pub));
                }
            } else {
                // Pure Transformer: may match up to min(nlen, max_restore) if prefix tokens match
                let usable = nlen.min(max_restore);
                if usable > 0
                    && prompt_tokens[..usable] == node.record.tokens[..usable]
                    && best_node.is_none_or(|(_, best_len, _)| usable > best_len)
                {
                    best_node = Some((nid, usable, is_pub));
                }
            }
        }

        let Some((win_id, restored_len, used_pub)) = best_node else {
            return Ok(PrefixMatchOutcome {
                restored_len: 0,
                matched_pages: Vec::new(),
                recurrent_snapshot: None,
                matched_public_prefix: false,
            });
        };

        // Walk ancestor chain to collect ordered physical pages and enforce `producer_ticket` waits!
        let mut chain = Vec::new();
        let mut cur = Some(win_id);
        let mut required_waits = CompletionSet::new();
        let snap = self
            .nodes
            .get(&win_id)
            .and_then(|n| n.record.recurrent_snapshot.clone());

        while let Some(cid) = cur {
            if let Some(cnode) = self.nodes.get_mut(&cid) {
                self.tick += 1;
                cnode.last_access_tick = self.tick;
                chain.push(cnode.record.page_id);
                if let Some(ticket) = cnode.record.producer_ticket {
                    required_waits.insert_ticket(ticket);
                }
                cur = cnode.parent;
            } else {
                break;
            }
        }
        chain.reverse();

        if !required_waits.is_empty() && !tracker.queue_dominates(consumer_queue, &required_waits) {
            tracker.enqueue_device_wait(consumer_queue, &required_waits)?;
        }

        Ok(PrefixMatchOutcome {
            restored_len,
            matched_pages: chain,
            recurrent_snapshot: snap,
            matched_public_prefix: used_pub,
        })
    }

    /// Collects the bottom-up post-order subtree rooted at `target` (children before parent)
    /// for atomic Prefix-Closure Eviction.
    #[must_use]
    pub fn collect_postorder_subtree(&self, target: NodeId) -> Vec<(NodeId, PageId)> {
        let mut out = Vec::new();
        self.visit_postorder(target, &mut out);
        out
    }

    fn visit_postorder(&self, nid: NodeId, out: &mut Vec<(NodeId, PageId)>) {
        if let Some(node) = self.nodes.get(&nid) {
            for &child in &node.children {
                self.visit_postorder(child, out);
            }
            out.push((nid, node.record.page_id));
        }
    }

    pub fn remove_leaf_node(&mut self, nid: NodeId) -> CoreResult<PublishedNodeRecord> {
        let Some(node) = self.nodes.get(&nid) else {
            return Err(CoreError::InvalidLayout("radix node not found"));
        };
        if !node.children.is_empty() {
            return Err(CoreError::InvalidLayout(
                "subtree closure violation: cannot evict parent node while children remain indexed",
            ));
        }
        let removed = self
            .nodes
            .remove(&nid)
            .ok_or(CoreError::InvalidLayout("radix node vanished"))?;
        if let Some(pid) = removed.parent {
            if let Some(pnode) = self.nodes.get_mut(&pid) {
                pnode.children.retain(|&c| c != nid);
            }
        } else {
            self.roots.retain(|&r| r != nid);
        }
        Ok(removed.record)
    }

    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;
    use tensvode_backend_event::{ControllableEventTracker, TicketIssuer};
    use tensvode_core_types::DeviceId;

    fn sample_key(dom: IsolationDomainId) -> CacheIsolationKey {
        CacheIsolationKey {
            isolation_domain: dom,
            weights_digest_128: [1; 16],
            kv_layout_fingerprint: 1,
            tokenizer_digest_64: 2,
            rope_config_digest_64: 3,
            adapter_stack_digest_128: [0; 16],
        }
    }

    #[test]
    fn hybrid_exact_boundary_producer_ticket_wait_and_subtree_closure() {
        let tracker = ControllableEventTracker::new();
        let dev = DeviceId(0);
        let q_prod = TimelineId {
            device: dev,
            generation: 1,
            queue: 0,
        };
        let q_cons = TimelineId {
            device: dev,
            generation: 1,
            queue: 1,
        };
        let mut prod_issuer = TicketIssuer::new(q_prod);
        let prod_ticket = prod_issuer.issue_next();

        let pub_dom = IsolationDomainId::authorized_public();
        let ten_a = IsolationDomainId::private_tenant(NonZeroU64::new(101).unwrap());
        let ten_b = IsolationDomainId::private_tenant(NonZeroU64::new(202).unwrap());

        let mut tree = HybridRadixTree::new(16, true);
        let toks_16: Vec<TokenId> = (0..16).map(TokenId).collect();
        let toks_20: Vec<TokenId> = (0..20).map(TokenId).collect();

        // Publish Page 0 (len 16) + partial public tail Page 1 (len 20, h_20)
        let n0 = tree
            .publish_node(
                None,
                sample_key(pub_dom),
                PublishedNodeRecord {
                    page_id: PageId(0),
                    domain: pub_dom,
                    tokens: toks_16,
                    exact_prefix_len: 16,
                    is_partial_public_tail: false,
                    tail_zeroized_proven: true,
                    eligibility: PageShareEligibility::CleanShareable,
                    producer_ticket: Some(prod_ticket),
                    recurrent_snapshot: Some(RecurrentCheckpoint {
                        exact_prefix_len: 16,
                        hidden_state: vec![16.0],
                    }),
                },
            )
            .unwrap();
        let _n1 = tree
            .publish_node(
                Some(n0),
                sample_key(pub_dom),
                PublishedNodeRecord {
                    page_id: PageId(1),
                    domain: pub_dom,
                    tokens: toks_20.clone(),
                    exact_prefix_len: 20,
                    is_partial_public_tail: true,
                    tail_zeroized_proven: true,
                    eligibility: PageShareEligibility::CleanShareable,
                    producer_ticket: Some(prod_ticket),
                    recurrent_snapshot: Some(RecurrentCheckpoint {
                        exact_prefix_len: 20,
                        hidden_state: vec![20.0],
                    }),
                },
            )
            .unwrap();

        // 1. Prompt L=20 needs M <= 19: MUST NOT slice Page 1 to 19 paired with h_20! Must fall back to n0 (len 16)!
        let m_20 = tree
            .match_prefix_for_prompt(&sample_key(ten_a), &toks_20, q_cons, &tracker)
            .unwrap();
        assert_eq!(m_20.restored_len, 16);
        assert_eq!(m_20.recurrent_snapshot.unwrap().hidden_state, vec![16.0]);
        // And consumer queue q_cons MUST now dominate prod_ticket via enqueue_device_wait!
        let mut req = CompletionSet::new();
        req.insert_ticket(prod_ticket);
        assert!(tracker.queue_dominates(q_cons, &req));

        // 2. Prompt L=21 (1 user suffix token) allows M <= 20 -> exact restore of n1 (len 20, h_20)!
        let mut toks_21 = toks_20;
        toks_21.push(TokenId(99));
        let m_21 = tree
            .match_prefix_for_prompt(&sample_key(ten_a), &toks_21, q_cons, &tracker)
            .unwrap();
        assert_eq!(m_21.restored_len, 20);

        // 3. Private tenant A node is NEVER matched by tenant B (cross-tenant CacheMiss)!
        let priv_toks: Vec<TokenId> = (100..116).map(TokenId).collect();
        tree.publish_node(
            None,
            sample_key(ten_a),
            PublishedNodeRecord {
                page_id: PageId(5),
                domain: ten_a,
                tokens: priv_toks.clone(),
                exact_prefix_len: 16,
                is_partial_public_tail: false,
                tail_zeroized_proven: true,
                eligibility: PageShareEligibility::CleanShareable,
                producer_ticket: None,
                recurrent_snapshot: Some(RecurrentCheckpoint {
                    exact_prefix_len: 16,
                    hidden_state: vec![55.0],
                }),
            },
        )
        .unwrap();
        let mut query_b = priv_toks;
        query_b.push(TokenId(500));
        let m_b = tree
            .match_prefix_for_prompt(&sample_key(ten_b), &query_b, q_cons, &tracker)
            .unwrap();
        assert_eq!(m_b.restored_len, 0);

        // 4. Direct parent removal while child n1 exists MUST be rejected!
        assert!(tree.remove_leaf_node(n0).is_err());
    }
}

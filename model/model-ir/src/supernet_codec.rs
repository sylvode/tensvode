//! Canonical JSON codec and re-verifying deserializer for `SupernetSpec` (`B1.01`).

use std::collections::BTreeMap;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};

use crate::canonical::canonical_doc_sha256;
use crate::handoff::{DataRole, EntryMode, reject_duplicate_json_keys};
use crate::supernet::{
    CanonicalSubnetKey, ExpertSlotSpec, LayerExpertPool, LegalSubnetIndex, SharedEdgeSpec,
    SubnetConstraintSet, SupernetSpec, VerifiedCapabilityLabel,
};

impl SupernetSpec {
    #[must_use]
    pub fn to_canonical_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        let mut cons = BTreeMap::new();
        let map_u_vec = |src: &BTreeMap<usize, Vec<usize>>| -> DocValue {
            let mut t = BTreeMap::new();
            for (k, v) in src {
                t.insert(
                    k.to_string(),
                    DocValue::Array(v.iter().map(|&x| DocValue::Int(x as i64)).collect()),
                );
            }
            DocValue::Table(t)
        };
        let mut cg_tbl = BTreeMap::new();
        for (l, grps) in &self.constraints.coupled_groups {
            cg_tbl.insert(
                l.to_string(),
                DocValue::Array(
                    grps.iter()
                        .map(|g| {
                            DocValue::Array(g.iter().map(|&x| DocValue::Int(x as i64)).collect())
                        })
                        .collect(),
                ),
            );
        }
        let mut mx_tbl = BTreeMap::new();
        for (l, pairs) in &self.constraints.mutex_pairs {
            mx_tbl.insert(
                l.to_string(),
                DocValue::Array(
                    pairs
                        .iter()
                        .map(|&(a, b)| {
                            DocValue::Array(vec![DocValue::Int(a as i64), DocValue::Int(b as i64)])
                        })
                        .collect(),
                ),
            );
        }
        cons.insert("coupled_groups".to_string(), DocValue::Table(cg_tbl));
        cons.insert(
            "max_experts".to_string(),
            DocValue::Int(self.constraints.max_experts as i64),
        );
        cons.insert(
            "memory_cap_bytes".to_string(),
            DocValue::Int(self.constraints.memory_cap_bytes as i64),
        );
        cons.insert(
            "min_k".to_string(),
            DocValue::Int(self.constraints.min_k as i64),
        );
        cons.insert("mutex_pairs".to_string(), DocValue::Table(mx_tbl));
        cons.insert(
            "protected".to_string(),
            map_u_vec(&self.constraints.protected),
        );
        cons.insert(
            "required".to_string(),
            map_u_vec(&self.constraints.required),
        );
        cons.insert(
            "state_protocol".to_string(),
            DocValue::Str(self.constraints.state_protocol.clone()),
        );
        cons.insert(
            "width_block_align".to_string(),
            DocValue::Int(self.constraints.width_block_align as i64),
        );
        m.insert("constraints".to_string(), DocValue::Table(cons));

        m.insert(
            "data_roles".to_string(),
            DocValue::Array(
                self.data_roles
                    .iter()
                    .map(|r| DocValue::Str(r.as_str().to_string()))
                    .collect(),
            ),
        );
        m.insert(
            "entry_mode".to_string(),
            DocValue::Str(self.entry_mode.as_str().to_string()),
        );
        m.insert(
            "handoff_sha256".to_string(),
            DocValue::Str(self.handoff_sha256.clone()),
        );
        m.insert(
            "heldout_subnets".to_string(),
            DocValue::Array(
                self.heldout_subnets
                    .iter()
                    .map(CanonicalSubnetKey::to_doc)
                    .collect(),
            ),
        );
        m.insert(
            "layer_pools".to_string(),
            DocValue::Array(
                self.layer_pools
                    .iter()
                    .map(|p| {
                        let mut pm = BTreeMap::new();
                        pm.insert("e_original".to_string(), DocValue::Int(p.e_original as i64));
                        pm.insert(
                            "experts".to_string(),
                            DocValue::Array(
                                p.experts
                                    .iter()
                                    .map(|e| {
                                        let mut em = BTreeMap::new();
                                        em.insert(
                                            "capability_labels".to_string(),
                                            DocValue::Array(
                                                e.capability_labels
                                                    .iter()
                                                    .map(|c| {
                                                        let mut cm = BTreeMap::new();
                                                        cm.insert(
                                                            "evidence_sha256".to_string(),
                                                            DocValue::Str(
                                                                c.evidence_sha256.clone(),
                                                            ),
                                                        );
                                                        cm.insert(
                                                            "has_causal_ablation".to_string(),
                                                            DocValue::Bool(c.has_causal_ablation),
                                                        );
                                                        cm.insert(
                                                            "label".to_string(),
                                                            DocValue::Str(c.label.clone()),
                                                        );
                                                        DocValue::Table(cm)
                                                    })
                                                    .collect(),
                                            ),
                                        );
                                        em.insert(
                                            "channels".to_string(),
                                            DocValue::Array(
                                                e.channels
                                                    .iter()
                                                    .map(|&c| DocValue::Int(c as i64))
                                                    .collect(),
                                            ),
                                        );
                                        em.insert(
                                            "local_slot".to_string(),
                                            DocValue::Int(e.local_slot as i64),
                                        );
                                        em.insert(
                                            "original_expert_id".to_string(),
                                            DocValue::Int(e.original_expert_id as i64),
                                        );
                                        em.insert(
                                            "param_bytes".to_string(),
                                            DocValue::Int(e.param_bytes as i64),
                                        );
                                        if let Some(ref sg) = e.source_group {
                                            em.insert(
                                                "source_group".to_string(),
                                                DocValue::Str(sg.clone()),
                                            );
                                        }
                                        em.insert(
                                            "source_layer".to_string(),
                                            DocValue::Int(e.source_layer as i64),
                                        );
                                        em.insert(
                                            "tensor_keys".to_string(),
                                            DocValue::Array(
                                                e.tensor_keys
                                                    .iter()
                                                    .cloned()
                                                    .map(DocValue::Str)
                                                    .collect(),
                                            ),
                                        );
                                        DocValue::Table(em)
                                    })
                                    .collect(),
                            ),
                        );
                        pm.insert("k".to_string(), DocValue::Int(p.k as i64));
                        pm.insert(
                            "layer_index".to_string(),
                            DocValue::Int(p.layer_index as i64),
                        );
                        pm.insert(
                            "new_to_old".to_string(),
                            DocValue::Array(
                                p.new_to_old
                                    .iter()
                                    .map(|&v| DocValue::Int(v as i64))
                                    .collect(),
                            ),
                        );
                        pm.insert(
                            "old_to_new".to_string(),
                            DocValue::Array(
                                p.old_to_new
                                    .iter()
                                    .map(|opt| match opt {
                                        Some(v) => DocValue::Int(*v as i64),
                                        None => DocValue::Int(-1),
                                    })
                                    .collect(),
                            ),
                        );
                        pm.insert(
                            "shared_expert_bytes".to_string(),
                            DocValue::Int(p.shared_expert_bytes as i64),
                        );
                        pm.insert(
                            "shared_expert_preserved".to_string(),
                            DocValue::Bool(p.shared_expert_preserved),
                        );
                        pm.insert(
                            "width_child".to_string(),
                            DocValue::Int(p.width_child as i64),
                        );
                        DocValue::Table(pm)
                    })
                    .collect(),
            ),
        );
        m.insert(
            "parent_digest".to_string(),
            DocValue::Str(self.parent_digest.clone()),
        );
        m.insert("schema".to_string(), DocValue::Str(self.schema.clone()));
        m.insert(
            "shared_edges".to_string(),
            DocValue::Array(
                self.shared_edges
                    .iter()
                    .map(|se| {
                        let mut sm = BTreeMap::new();
                        sm.insert("edge_id".to_string(), DocValue::Str(se.edge_id.clone()));
                        sm.insert("from_node".to_string(), DocValue::Str(se.from_node.clone()));
                        sm.insert("required".to_string(), DocValue::Bool(se.required));
                        sm.insert(
                            "shared_bytes".to_string(),
                            DocValue::Int(se.shared_bytes as i64),
                        );
                        sm.insert(
                            "shared_param_id".to_string(),
                            DocValue::Str(se.shared_param_id.clone()),
                        );
                        sm.insert("to_node".to_string(), DocValue::Str(se.to_node.clone()));
                        DocValue::Table(sm)
                    })
                    .collect(),
            ),
        );
        m.insert(
            "state_protocol".to_string(),
            DocValue::Str(self.state_protocol.clone()),
        );
        m.insert(
            "supernet_id".to_string(),
            DocValue::Str(self.supernet_id.clone()),
        );
        m.insert(
            "tokenizer_sha256".to_string(),
            DocValue::Str(self.tokenizer_sha256.clone()),
        );
        m.insert(
            "topology_edges".to_string(),
            DocValue::Array(
                self.topology_edges
                    .iter()
                    .map(|(a, b)| {
                        DocValue::Array(vec![DocValue::Str(a.clone()), DocValue::Str(b.clone())])
                    })
                    .collect(),
            ),
        );
        m.insert(
            "topology_nodes".to_string(),
            DocValue::Array(
                self.topology_nodes
                    .iter()
                    .cloned()
                    .map(DocValue::Str)
                    .collect(),
            ),
        );
        m.insert(
            "version".to_string(),
            DocValue::Int(i64::from(self.version)),
        );
        DocValue::Table(m)
    }

    /// Canonical UTF-8 JSON representation.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        self.to_canonical_doc().to_canonical_json()
    }

    /// Deterministic SHA-256 digest of this supernet specification.
    #[must_use]
    pub fn canonical_sha256(&self) -> String {
        canonical_doc_sha256(&self.to_canonical_doc())
    }

    /// Deserializes and re-verifies a canonical `tv-supernet/v1` JSON document.
    pub fn from_json_str(raw: &str) -> CoreResult<(Self, LegalSubnetIndex)> {
        reject_duplicate_json_keys(raw)?;
        let doc = parse_json_doc(raw)?;

        let req_str = |d: &DocValue, k: &str| -> CoreResult<String> {
            d.get(k)
                .and_then(DocValue::as_str)
                .map(ToOwned::to_owned)
                .ok_or(CoreError::Config("missing string field in supernet JSON"))
        };
        let req_usize = |d: &DocValue, k: &str| -> CoreResult<usize> {
            d.get(k)
                .and_then(DocValue::as_usize)
                .ok_or(CoreError::Config("missing usize field in supernet JSON"))
        };
        let req_u64 = |d: &DocValue, k: &str| -> CoreResult<u64> {
            d.get(k)
                .and_then(DocValue::as_i64)
                .and_then(|v| u64::try_from(v).ok())
                .ok_or(CoreError::Config("missing u64 field in supernet JSON"))
        };
        let req_bool = |d: &DocValue, k: &str| -> CoreResult<bool> {
            d.get(k)
                .and_then(DocValue::as_bool)
                .ok_or(CoreError::Config("missing bool field in supernet JSON"))
        };
        let parse_u_vec = |v: &DocValue| -> CoreResult<Vec<usize>> {
            let arr = v
                .as_array()
                .ok_or(CoreError::Config("expected integer array in supernet JSON"))?;
            arr.iter()
                .map(|x| {
                    x.as_usize()
                        .ok_or(CoreError::Config("expected unsigned integer"))
                })
                .collect()
        };
        let parse_layer_vec_map =
            |d: &DocValue, k: &str| -> CoreResult<BTreeMap<usize, Vec<usize>>> {
                let mut out = BTreeMap::new();
                if let Some(tbl) = d.get(k).and_then(DocValue::as_table) {
                    for (lk, lv) in tbl {
                        let layer = lk
                            .parse::<usize>()
                            .map_err(|_| CoreError::Config("invalid layer key in supernet JSON"))?;
                        out.insert(layer, parse_u_vec(lv)?);
                    }
                }
                Ok(out)
            };

        let mut data_roles = Vec::new();
        for rv in doc
            .get("data_roles")
            .and_then(DocValue::as_array)
            .ok_or(CoreError::Config("missing data_roles"))?
        {
            let s = rv
                .as_str()
                .ok_or(CoreError::Config("data_role must be string"))?;
            data_roles.push(DataRole::parse(s)?);
        }

        let mut layer_pools = Vec::new();
        for pv in doc
            .get("layer_pools")
            .and_then(DocValue::as_array)
            .ok_or(CoreError::Config("missing layer_pools"))?
        {
            let mut experts = Vec::new();
            for ev in pv
                .get("experts")
                .and_then(DocValue::as_array)
                .ok_or(CoreError::Config("missing pool experts"))?
            {
                let mut capability_labels = Vec::new();
                if let Some(larr) = ev.get("capability_labels").and_then(DocValue::as_array) {
                    for lv in larr {
                        capability_labels.push(VerifiedCapabilityLabel {
                            label: req_str(lv, "label")?,
                            evidence_sha256: req_str(lv, "evidence_sha256")?,
                            has_causal_ablation: req_bool(lv, "has_causal_ablation")?,
                        });
                    }
                }
                let tensor_keys = ev
                    .get("tensor_keys")
                    .and_then(DocValue::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                experts.push(ExpertSlotSpec {
                    original_expert_id: req_usize(ev, "original_expert_id")?,
                    local_slot: req_usize(ev, "local_slot")?,
                    source_layer: req_usize(ev, "source_layer")?,
                    source_group: ev
                        .get("source_group")
                        .and_then(DocValue::as_str)
                        .map(ToOwned::to_owned),
                    tensor_keys,
                    channels: parse_u_vec(
                        ev.get("channels")
                            .ok_or(CoreError::Config("missing expert channels"))?,
                    )?,
                    param_bytes: req_u64(ev, "param_bytes")?,
                    capability_labels,
                });
            }
            let new_to_old = parse_u_vec(
                pv.get("new_to_old")
                    .ok_or(CoreError::Config("missing pool new_to_old"))?,
            )?;
            let mut old_to_new = Vec::new();
            for ov in pv
                .get("old_to_new")
                .and_then(DocValue::as_array)
                .ok_or(CoreError::Config("missing pool old_to_new"))?
            {
                match ov {
                    DocValue::Null => old_to_new.push(None),
                    DocValue::Int(i) if *i < 0 => old_to_new.push(None),
                    DocValue::Int(i) => {
                        old_to_new.push(Some(
                            usize::try_from(*i)
                                .map_err(|_| CoreError::Config("invalid old_to_new entry"))?,
                        ));
                    }
                    _ => return Err(CoreError::Config("invalid old_to_new entry")),
                }
            }
            layer_pools.push(LayerExpertPool {
                layer_index: req_usize(pv, "layer_index")?,
                e_original: req_usize(pv, "e_original")?,
                k: req_usize(pv, "k")?,
                experts,
                shared_expert_preserved: req_bool(pv, "shared_expert_preserved")?,
                shared_expert_bytes: req_u64(pv, "shared_expert_bytes")?,
                width_child: req_usize(pv, "width_child")?,
                new_to_old,
                old_to_new,
            });
        }

        let mut shared_edges = Vec::new();
        if let Some(sarr) = doc.get("shared_edges").and_then(DocValue::as_array) {
            for sv in sarr {
                shared_edges.push(SharedEdgeSpec {
                    edge_id: req_str(sv, "edge_id")?,
                    from_node: req_str(sv, "from_node")?,
                    to_node: req_str(sv, "to_node")?,
                    shared_param_id: req_str(sv, "shared_param_id")?,
                    shared_bytes: req_u64(sv, "shared_bytes")?,
                    required: req_bool(sv, "required")?,
                });
            }
        }

        let topology_nodes = doc
            .get("topology_nodes")
            .and_then(DocValue::as_array)
            .ok_or(CoreError::Config("missing topology_nodes"))?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(ToOwned::to_owned)
                    .ok_or(CoreError::Config("topology node must be string"))
            })
            .collect::<CoreResult<Vec<_>>>()?;

        let mut topology_edges = Vec::new();
        if let Some(earr) = doc.get("topology_edges").and_then(DocValue::as_array) {
            for ev in earr {
                let pair = ev
                    .as_array()
                    .ok_or(CoreError::Config("topology_edge must be 2-element array"))?;
                if pair.len() != 2 {
                    return Err(CoreError::Config("topology_edge must have 2 nodes"));
                }
                let a = pair[0]
                    .as_str()
                    .ok_or(CoreError::Config("topology_edge node must be string"))?;
                let b = pair[1]
                    .as_str()
                    .ok_or(CoreError::Config("topology_edge node must be string"))?;
                topology_edges.push((a.to_string(), b.to_string()));
            }
        }

        let cdoc = doc
            .get("constraints")
            .ok_or(CoreError::Config("missing constraints section"))?;
        let mut mutex_pairs = BTreeMap::new();
        if let Some(mt) = cdoc.get("mutex_pairs").and_then(DocValue::as_table) {
            for (lk, lv) in mt {
                let l = lk
                    .parse::<usize>()
                    .map_err(|_| CoreError::Config("invalid layer key in mutex_pairs"))?;
                let mut pairs = Vec::new();
                for p in lv
                    .as_array()
                    .ok_or(CoreError::Config("mutex_pairs layer entry must be array"))?
                {
                    let arr = p
                        .as_array()
                        .ok_or(CoreError::Config("mutex pair must be 2-element array"))?;
                    if arr.len() != 2 {
                        return Err(CoreError::Config("mutex pair must have length 2"));
                    }
                    pairs.push((
                        arr[0]
                            .as_usize()
                            .ok_or(CoreError::Config("invalid mutex id"))?,
                        arr[1]
                            .as_usize()
                            .ok_or(CoreError::Config("invalid mutex id"))?,
                    ));
                }
                mutex_pairs.insert(l, pairs);
            }
        }
        let mut coupled_groups = BTreeMap::new();
        if let Some(ct) = cdoc.get("coupled_groups").and_then(DocValue::as_table) {
            for (lk, lv) in ct {
                let l = lk
                    .parse::<usize>()
                    .map_err(|_| CoreError::Config("invalid layer key in coupled_groups"))?;
                let mut groups = Vec::new();
                for g in lv.as_array().ok_or(CoreError::Config(
                    "coupled_groups layer entry must be array",
                ))? {
                    groups.push(parse_u_vec(g)?);
                }
                coupled_groups.insert(l, groups);
            }
        }
        let constraints = SubnetConstraintSet {
            required: parse_layer_vec_map(cdoc, "required")?,
            protected: parse_layer_vec_map(cdoc, "protected")?,
            mutex_pairs,
            coupled_groups,
            min_k: req_usize(cdoc, "min_k")?,
            max_experts: req_usize(cdoc, "max_experts")?,
            width_block_align: req_usize(cdoc, "width_block_align")?,
            memory_cap_bytes: req_u64(cdoc, "memory_cap_bytes")?,
            state_protocol: req_str(cdoc, "state_protocol")?,
        };

        let mut heldout_subnets = Vec::new();
        if let Some(harr) = doc.get("heldout_subnets").and_then(DocValue::as_array) {
            for hv in harr {
                let ids = parse_layer_vec_map(hv, "ids")?;
                let mut widths = BTreeMap::new();
                if let Some(wt) = hv.get("widths").and_then(DocValue::as_table) {
                    for (lk, wv) in wt {
                        let l = lk
                            .parse::<usize>()
                            .map_err(|_| CoreError::Config("invalid heldout width layer"))?;
                        widths.insert(
                            l,
                            wv.as_usize()
                                .ok_or(CoreError::Config("invalid heldout width value"))?,
                        );
                    }
                }
                heldout_subnets.push(CanonicalSubnetKey::new(ids, widths)?);
            }
        }

        let spec = Self {
            schema: req_str(&doc, "schema")?,
            version: req_u64(&doc, "version")? as u32,
            supernet_id: req_str(&doc, "supernet_id")?,
            handoff_sha256: req_str(&doc, "handoff_sha256")?,
            parent_digest: req_str(&doc, "parent_digest")?,
            tokenizer_sha256: req_str(&doc, "tokenizer_sha256")?,
            entry_mode: EntryMode::parse(&req_str(&doc, "entry_mode")?)?,
            data_roles,
            layer_pools,
            shared_edges,
            topology_nodes,
            topology_edges,
            constraints,
            heldout_subnets,
            state_protocol: req_str(&doc, "state_protocol")?,
        };
        let index = spec.verify()?;
        Ok((spec, index))
    }
}

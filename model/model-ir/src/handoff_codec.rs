//! Canonical JSON codec and strict duplicate-key parser for `AHandoffManifest` (`A4.10`).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

use crate::canonical::{canonical_doc_sha256, sha256_hex};
use crate::handoff::{
    AHandoffManifest, DataRole, EntryMode, EvidenceKind, HandoffComponentRef, HandoffConstraints,
    HandoffEvidence, HandoffIdentity, HandoffQualityGate, HandoffStatus, HandoffSurgeryMapRef,
    HandoffTrainingSpec, TV_HANDOFF_FIXTURE_SCHEMA_V1, TV_HANDOFF_SCHEMA_V1,
};

/// Scans raw JSON text and rejects any object containing duplicate keys (matching `check_contracts.py`).
pub fn reject_duplicate_json_keys(raw: &str) -> CoreResult<()> {
    let bytes = raw.as_bytes();
    let mut pos = 0_usize;

    fn skip_ws(b: &[u8], pos: &mut usize) {
        while *pos < b.len() && matches!(b[*pos], b' ' | b'\t' | b'\n' | b'\r') {
            *pos += 1;
        }
    }

    fn scan_string(b: &[u8], pos: &mut usize) -> CoreResult<String> {
        if b.get(*pos) != Some(&b'"') {
            return Err(CoreError::Config("expected JSON string opening quote"));
        }
        *pos += 1;
        let start = *pos;
        while *pos < b.len() {
            match b[*pos] {
                b'\\' => {
                    *pos += 2;
                }
                b'"' => {
                    let s = std::str::from_utf8(&b[start..*pos])
                        .map_err(|_| CoreError::Config("invalid UTF-8 in JSON string"))?
                        .to_string();
                    *pos += 1;
                    return Ok(s);
                }
                _ => *pos += 1,
            }
        }
        Err(CoreError::Config("unterminated JSON string"))
    }

    fn scan_value(b: &[u8], pos: &mut usize, depth: usize) -> CoreResult<()> {
        if depth > 64 {
            return Err(CoreError::Config("JSON nesting depth exceeds limit"));
        }
        skip_ws(b, pos);
        match b.get(*pos) {
            Some(b'{') => {
                *pos += 1;
                let mut seen = BTreeSet::new();
                skip_ws(b, pos);
                if b.get(*pos) == Some(&b'}') {
                    *pos += 1;
                    return Ok(());
                }
                loop {
                    skip_ws(b, pos);
                    let key = scan_string(b, pos)?;
                    if !seen.insert(key) {
                        return Err(CoreError::Config("duplicate key in JSON object"));
                    }
                    skip_ws(b, pos);
                    if b.get(*pos) != Some(&b':') {
                        return Err(CoreError::Config("expected `:` after JSON key"));
                    }
                    *pos += 1;
                    scan_value(b, pos, depth + 1)?;
                    skip_ws(b, pos);
                    match b.get(*pos) {
                        Some(b',') => *pos += 1,
                        Some(b'}') => {
                            *pos += 1;
                            return Ok(());
                        }
                        _ => return Err(CoreError::Config("expected `,` or `}` in JSON object")),
                    }
                }
            }
            Some(b'[') => {
                *pos += 1;
                skip_ws(b, pos);
                if b.get(*pos) == Some(&b']') {
                    *pos += 1;
                    return Ok(());
                }
                loop {
                    scan_value(b, pos, depth + 1)?;
                    skip_ws(b, pos);
                    match b.get(*pos) {
                        Some(b',') => *pos += 1,
                        Some(b']') => {
                            *pos += 1;
                            return Ok(());
                        }
                        _ => return Err(CoreError::Config("expected `,` or `]` in JSON array")),
                    }
                }
            }
            Some(b'"') => {
                let _ = scan_string(b, pos)?;
                Ok(())
            }
            Some(_) => {
                while *pos < b.len()
                    && !matches!(b[*pos], b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r')
                {
                    *pos += 1;
                }
                Ok(())
            }
            None => Err(CoreError::Config("unexpected end of JSON input")),
        }
    }

    scan_value(bytes, &mut pos, 0)
}

impl AHandoffManifest {
    /// Serializes the fixture-contract core fields matching `contracts/handoff.schema.json`.
    #[must_use]
    pub fn to_fixture_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert(
            "ablation_sha256".to_string(),
            DocValue::Str(self.evidence.ablation_sha256.clone()),
        );
        m.insert(
            "access_granted".to_string(),
            DocValue::Bool(self.access_granted),
        );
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
            "evidence_kind".to_string(),
            DocValue::Str(self.evidence_kind.as_str().to_string()),
        );
        m.insert("mask_match".to_string(), DocValue::Bool(self.mask_match));
        m.insert(
            "negative_case_sha256".to_string(),
            DocValue::Str(self.evidence.negative_case_sha256.clone()),
        );
        m.insert(
            "nonzero_hits".to_string(),
            DocValue::Int(self.nonzero_hits as i64),
        );
        m.insert(
            "previous_sha256".to_string(),
            DocValue::Str(self.previous_sha256.clone()),
        );
        m.insert("purpose".to_string(), DocValue::Str(self.purpose.clone()));
        m.insert(
            "revert_match".to_string(),
            DocValue::Bool(self.revert_match),
        );
        m.insert("schema".to_string(), DocValue::Str(self.schema.clone()));
        m.insert(
            "split_policy_sha256".to_string(),
            DocValue::Str(self.evidence.split_policy_sha256.clone()),
        );
        m.insert(
            "status".to_string(),
            DocValue::Str(self.status.as_str().to_string()),
        );
        m.insert(
            "teacher_sha256".to_string(),
            DocValue::Str(self.teacher_digest.clone()),
        );
        m.insert(
            "teacher_tokenizer_sha256".to_string(),
            DocValue::Str(self.teacher_tokenizer_sha256.clone()),
        );
        m.insert(
            "unrecovered_sha256".to_string(),
            DocValue::Str(self.unrecovered_digest.clone()),
        );
        DocValue::Table(m)
    }

    /// Canonical UTF-8 JSON matching `contracts/handoff.schema.json` and `check_contracts.py`.
    #[must_use]
    pub fn to_fixture_canonical_json(&self) -> String {
        self.to_fixture_doc().to_canonical_json()
    }

    /// Canonical SHA-256 over the fixture schema representation (matches `check_contracts.py::digest`).
    #[must_use]
    pub fn fixture_canonical_sha256(&self) -> String {
        sha256_hex(self.to_fixture_canonical_json().as_bytes())
    }

    /// Produces the full canonical `DocValue` covering all production §8 sections.
    #[must_use]
    pub fn to_canonical_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert(
            "access_granted".to_string(),
            DocValue::Bool(self.access_granted),
        );
        m.insert(
            "components".to_string(),
            DocValue::Array(
                self.components
                    .iter()
                    .map(|c| {
                        let mut cm = BTreeMap::new();
                        let mut ag = BTreeMap::new();
                        for (k, v) in &c.alias_groups {
                            ag.insert(
                                k.clone(),
                                DocValue::Array(v.iter().cloned().map(DocValue::Str).collect()),
                            );
                        }
                        cm.insert("alias_groups".to_string(), DocValue::Table(ag));
                        cm.insert(
                            "component_id".to_string(),
                            DocValue::Str(c.component_id.clone()),
                        );
                        cm.insert("layout_id".to_string(), DocValue::Str(c.layout_id.clone()));
                        cm.insert("mode".to_string(), DocValue::Str(c.mode.clone()));
                        cm.insert(
                            "payload_sha256".to_string(),
                            DocValue::Str(c.payload_sha256.clone()),
                        );
                        cm.insert(
                            "source_provenance".to_string(),
                            DocValue::Str(c.source_provenance.clone()),
                        );
                        cm.insert(
                            "trainable_whitelist".to_string(),
                            DocValue::Array(
                                c.trainable_whitelist
                                    .iter()
                                    .cloned()
                                    .map(DocValue::Str)
                                    .collect(),
                            ),
                        );
                        DocValue::Table(cm)
                    })
                    .collect(),
            ),
        );

        let mut cons = BTreeMap::new();
        cons.insert(
            "coupled_groups".to_string(),
            DocValue::Array(
                self.constraints
                    .coupled_groups
                    .iter()
                    .map(|g| DocValue::Array(g.iter().map(|&x| DocValue::Int(x as i64)).collect()))
                    .collect(),
            ),
        );
        cons.insert(
            "hardware_memory_cap_bytes".to_string(),
            DocValue::Int(self.constraints.hardware_memory_cap_bytes as i64),
        );
        cons.insert(
            "max_experts_per_layer".to_string(),
            DocValue::Int(self.constraints.max_experts_per_layer as i64),
        );
        cons.insert(
            "min_k".to_string(),
            DocValue::Int(self.constraints.min_k as i64),
        );
        cons.insert(
            "mutex_pairs".to_string(),
            DocValue::Array(
                self.constraints
                    .mutex_pairs
                    .iter()
                    .map(|&(a, b)| {
                        DocValue::Array(vec![DocValue::Int(a as i64), DocValue::Int(b as i64)])
                    })
                    .collect(),
            ),
        );
        cons.insert(
            "state_protocol".to_string(),
            DocValue::Str(self.constraints.state_protocol.clone()),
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

        let mut ev = BTreeMap::new();
        ev.insert(
            "ablation_sha256".to_string(),
            DocValue::Str(self.evidence.ablation_sha256.clone()),
        );
        let mut dm = BTreeMap::new();
        for (k, v) in &self.evidence.dev_metrics {
            dm.insert(k.clone(), DocValue::Str(v.clone()));
        }
        ev.insert("dev_metrics".to_string(), DocValue::Table(dm));
        ev.insert(
            "has_causal_intervention".to_string(),
            DocValue::Bool(self.evidence.has_causal_intervention),
        );
        ev.insert(
            "has_random_control".to_string(),
            DocValue::Bool(self.evidence.has_random_control),
        );
        ev.insert(
            "negative_case_sha256".to_string(),
            DocValue::Str(self.evidence.negative_case_sha256.clone()),
        );
        if let Some(ref rb) = self.evidence.recovered_baseline_sha256 {
            ev.insert(
                "recovered_baseline_sha256".to_string(),
                DocValue::Str(rb.clone()),
            );
        }
        ev.insert(
            "split_policy_sha256".to_string(),
            DocValue::Str(self.evidence.split_policy_sha256.clone()),
        );
        m.insert("evidence".to_string(), DocValue::Table(ev));
        m.insert(
            "evidence_kind".to_string(),
            DocValue::Str(self.evidence_kind.as_str().to_string()),
        );

        let mut id = BTreeMap::new();
        id.insert(
            "created_at_unix".to_string(),
            DocValue::Int(self.identity.created_at_unix as i64),
        );
        id.insert(
            "engine_version".to_string(),
            DocValue::Str(self.identity.engine_version.clone()),
        );
        id.insert(
            "family".to_string(),
            DocValue::Str(self.identity.family.clone()),
        );
        id.insert(
            "graph_semantic_digest".to_string(),
            DocValue::Str(self.identity.graph_semantic_digest.clone()),
        );
        id.insert(
            "license_redistribution".to_string(),
            DocValue::Bool(self.identity.license_redistribution),
        );
        id.insert(
            "license_training".to_string(),
            DocValue::Bool(self.identity.license_training),
        );
        id.insert(
            "parent_digest".to_string(),
            DocValue::Str(self.identity.parent_digest.clone()),
        );
        id.insert(
            "producer".to_string(),
            DocValue::Str(self.identity.producer.clone()),
        );
        id.insert(
            "template_digest".to_string(),
            DocValue::Str(self.identity.template_digest.clone()),
        );
        id.insert(
            "tenant".to_string(),
            DocValue::Str(self.identity.tenant.clone()),
        );
        id.insert(
            "tokenizer_sha256".to_string(),
            DocValue::Str(self.identity.tokenizer_sha256.clone()),
        );
        m.insert("identity".to_string(), DocValue::Table(id));

        m.insert(
            "maps".to_string(),
            DocValue::Array(
                self.maps
                    .iter()
                    .map(|mp| {
                        let mut mm = BTreeMap::new();
                        mm.insert(
                            "channel_indices".to_string(),
                            DocValue::Array(
                                mp.channel_indices
                                    .iter()
                                    .map(|ch| {
                                        DocValue::Array(
                                            ch.iter().map(|&c| DocValue::Int(c as i64)).collect(),
                                        )
                                    })
                                    .collect(),
                            ),
                        );
                        mm.insert(
                            "digest_sha256".to_string(),
                            DocValue::Str(mp.digest_sha256.clone()),
                        );
                        mm.insert(
                            "e_original".to_string(),
                            DocValue::Int(mp.e_original as i64),
                        );
                        mm.insert("k".to_string(), DocValue::Int(mp.k as i64));
                        mm.insert(
                            "layer_index".to_string(),
                            DocValue::Int(mp.layer_index as i64),
                        );
                        mm.insert("map_id".to_string(), DocValue::Str(mp.map_id.clone()));
                        mm.insert(
                            "new_to_old".to_string(),
                            DocValue::Array(
                                mp.new_to_old
                                    .iter()
                                    .map(|&v| DocValue::Int(v as i64))
                                    .collect(),
                            ),
                        );
                        mm.insert(
                            "old_to_new".to_string(),
                            DocValue::Array(
                                mp.old_to_new
                                    .iter()
                                    .map(|opt| match opt {
                                        Some(v) => DocValue::Int(*v as i64),
                                        None => DocValue::Int(-1),
                                    })
                                    .collect(),
                            ),
                        );
                        mm.insert(
                            "protected".to_string(),
                            DocValue::Array(
                                mp.protected
                                    .iter()
                                    .map(|&v| DocValue::Int(v as i64))
                                    .collect(),
                            ),
                        );
                        mm.insert(
                            "quant_version".to_string(),
                            DocValue::Str(mp.quant_version.clone()),
                        );
                        mm.insert(
                            "schema_version".to_string(),
                            DocValue::Int(i64::from(mp.schema_version)),
                        );
                        mm.insert(
                            "shared_preserved".to_string(),
                            DocValue::Bool(mp.shared_preserved),
                        );
                        mm.insert(
                            "state_protocol".to_string(),
                            DocValue::Str(mp.state_protocol.clone()),
                        );
                        mm.insert(
                            "width_child".to_string(),
                            DocValue::Int(mp.width_child as i64),
                        );
                        mm.insert(
                            "width_parent".to_string(),
                            DocValue::Int(mp.width_parent as i64),
                        );
                        DocValue::Table(mm)
                    })
                    .collect(),
            ),
        );
        m.insert("mask_match".to_string(), DocValue::Bool(self.mask_match));
        m.insert(
            "nonzero_hits".to_string(),
            DocValue::Int(self.nonzero_hits as i64),
        );
        m.insert(
            "parent_digest".to_string(),
            DocValue::Str(self.parent_digest.clone()),
        );
        m.insert(
            "previous_sha256".to_string(),
            DocValue::Str(self.previous_sha256.clone()),
        );
        m.insert("purpose".to_string(), DocValue::Str(self.purpose.clone()));

        let mut q = BTreeMap::new();
        q.insert(
            "isolated_reload_match".to_string(),
            DocValue::Bool(self.quality.isolated_reload_match),
        );
        q.insert(
            "mask_match".to_string(),
            DocValue::Bool(self.quality.mask_match),
        );
        q.insert(
            "nonzero_hits".to_string(),
            DocValue::Int(self.quality.nonzero_hits as i64),
        );
        q.insert(
            "reinsertion_match".to_string(),
            DocValue::Bool(self.quality.reinsertion_match),
        );
        q.insert(
            "revert_match".to_string(),
            DocValue::Bool(self.quality.revert_match),
        );
        m.insert("quality".to_string(), DocValue::Table(q));

        m.insert(
            "revert_match".to_string(),
            DocValue::Bool(self.revert_match),
        );
        m.insert(
            "revoked_artifacts".to_string(),
            DocValue::Array(
                self.revoked_artifacts
                    .iter()
                    .cloned()
                    .map(DocValue::Str)
                    .collect(),
            ),
        );
        m.insert("schema".to_string(), DocValue::Str(self.schema.clone()));
        m.insert(
            "status".to_string(),
            DocValue::Str(self.status.as_str().to_string()),
        );
        m.insert(
            "teacher_digest".to_string(),
            DocValue::Str(self.teacher_digest.clone()),
        );
        m.insert(
            "teacher_tokenizer_sha256".to_string(),
            DocValue::Str(self.teacher_tokenizer_sha256.clone()),
        );

        let mut tr = BTreeMap::new();
        tr.insert(
            "entry_mode".to_string(),
            DocValue::Str(self.training.entry_mode.as_str().to_string()),
        );
        tr.insert(
            "frozen_params".to_string(),
            DocValue::Array(
                self.training
                    .frozen_params
                    .iter()
                    .cloned()
                    .map(DocValue::Str)
                    .collect(),
            ),
        );
        tr.insert(
            "has_fp_master_weights".to_string(),
            DocValue::Bool(self.training.has_fp_master_weights),
        );
        if let Some(seed) = self.training.init_seed {
            tr.insert("init_seed".to_string(), DocValue::Int(seed as i64));
        }
        tr.insert(
            "loss_version".to_string(),
            DocValue::Str(self.training.loss_version.clone()),
        );
        tr.insert(
            "trainable_params".to_string(),
            DocValue::Array(
                self.training
                    .trainable_params
                    .iter()
                    .cloned()
                    .map(DocValue::Str)
                    .collect(),
            ),
        );
        m.insert("training".to_string(), DocValue::Table(tr));

        m.insert(
            "unrecovered_digest".to_string(),
            DocValue::Str(self.unrecovered_digest.clone()),
        );
        m.insert(
            "version".to_string(),
            DocValue::Int(i64::from(self.version)),
        );
        DocValue::Table(m)
    }

    /// Deterministic canonical JSON string for full production handoff manifests.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        self.to_canonical_doc().to_canonical_json()
    }

    /// Deterministic SHA-256 digest of this handoff manifest (fixture schema uses fixture projection).
    #[must_use]
    pub fn canonical_sha256(&self) -> String {
        if self.schema == TV_HANDOFF_FIXTURE_SCHEMA_V1 {
            self.fixture_canonical_sha256()
        } else {
            canonical_doc_sha256(&self.to_canonical_doc())
        }
    }

    /// Parses either a `tv-handoff/v1` production JSON manifest or a `tv-prx-example/handoff/v1`
    /// fixture JSON document, rejecting duplicate keys and non-finite literals.
    pub fn from_json_str(raw: &str) -> CoreResult<Self> {
        reject_duplicate_json_keys(raw)?;
        let doc = parse_json_doc(raw)?;
        let schema = req_str(&doc, "schema")?;
        if schema == TV_HANDOFF_FIXTURE_SCHEMA_V1 {
            Self::parse_fixture_doc(&doc)
        } else if schema == TV_HANDOFF_SCHEMA_V1 {
            Self::parse_production_doc(&doc)
        } else {
            Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                "",
                None,
                Some("handoff.schema".to_string()),
                format!("{TV_HANDOFF_SCHEMA_V1} or {TV_HANDOFF_FIXTURE_SCHEMA_V1}"),
                schema,
                "supply a supported handoff schema version",
            )))
        }
    }

    fn parse_fixture_doc(doc: &DocValue) -> CoreResult<Self> {
        let tbl = doc
            .as_table()
            .ok_or(CoreError::Config("handoff document must be a JSON object"))?;
        let allowed: BTreeSet<&str> = [
            "schema",
            "purpose",
            "evidence_kind",
            "status",
            "nonzero_hits",
            "mask_match",
            "revert_match",
            "access_granted",
            "data_roles",
            "teacher_sha256",
            "teacher_tokenizer_sha256",
            "unrecovered_sha256",
            "negative_case_sha256",
            "ablation_sha256",
            "split_policy_sha256",
            "previous_sha256",
        ]
        .into_iter()
        .collect();
        for k in tbl.keys() {
            if !allowed.contains(k.as_str()) {
                return Err(CoreError::Config("unknown field in fixture handoff JSON"));
            }
        }
        let schema = req_str(doc, "schema")?;
        let purpose = req_str(doc, "purpose")?;
        let evidence_kind = EvidenceKind::parse(&req_str(doc, "evidence_kind")?)?;
        let status = HandoffStatus::parse(&req_str(doc, "status")?)?;
        let nonzero_hits = req_u64(doc, "nonzero_hits")?;
        let mask_match = req_bool(doc, "mask_match")?;
        let revert_match = req_bool(doc, "revert_match")?;
        let access_granted = req_bool(doc, "access_granted")?;
        let data_roles = parse_data_roles(doc, "data_roles")?;
        let teacher_digest = req_str(doc, "teacher_sha256")?;
        let teacher_tokenizer_sha256 = req_str(doc, "teacher_tokenizer_sha256")?;
        let unrecovered_digest = req_str(doc, "unrecovered_sha256")?;
        let negative_case_sha256 = req_str(doc, "negative_case_sha256")?;
        let ablation_sha256 = req_str(doc, "ablation_sha256")?;
        let split_policy_sha256 = req_str(doc, "split_policy_sha256")?;
        let previous_sha256 = req_str(doc, "previous_sha256")?;

        Ok(Self {
            schema,
            version: 1,
            purpose,
            status,
            evidence_kind,
            entry_mode: EntryMode::WarmStart,
            previous_sha256: previous_sha256.clone(),
            parent_digest: previous_sha256,
            teacher_digest: teacher_digest.clone(),
            teacher_tokenizer_sha256: teacher_tokenizer_sha256.clone(),
            unrecovered_digest,
            nonzero_hits,
            mask_match,
            revert_match,
            access_granted,
            revoked_artifacts: Vec::new(),
            data_roles,
            identity: HandoffIdentity {
                parent_digest: teacher_digest.clone(),
                graph_semantic_digest: teacher_digest,
                family: "toy_sparse_swiglu".to_string(),
                engine_version: "0.3.0".to_string(),
                template_digest: teacher_tokenizer_sha256.clone(),
                tokenizer_sha256: teacher_tokenizer_sha256,
                license_training: access_granted,
                license_redistribution: false,
                tenant: "fixture".to_string(),
                producer: "fixture".to_string(),
                created_at_unix: 0,
            },
            components: Vec::new(),
            maps: Vec::new(),
            evidence: HandoffEvidence {
                negative_case_sha256,
                ablation_sha256,
                split_policy_sha256,
                recovered_baseline_sha256: None,
                has_causal_intervention: false,
                has_random_control: false,
                dev_metrics: BTreeMap::new(),
            },
            constraints: HandoffConstraints {
                max_experts_per_layer: 0,
                min_k: 0,
                mutex_pairs: Vec::new(),
                coupled_groups: Vec::new(),
                state_protocol: "stateless".to_string(),
                hardware_memory_cap_bytes: 0,
            },
            training: HandoffTrainingSpec {
                entry_mode: EntryMode::WarmStart,
                trainable_params: Vec::new(),
                frozen_params: Vec::new(),
                loss_version: "v1".to_string(),
                has_fp_master_weights: false,
                init_seed: None,
            },
            quality: HandoffQualityGate {
                nonzero_hits,
                mask_match,
                revert_match,
                isolated_reload_match: false,
                reinsertion_match: false,
            },
        })
    }

    fn parse_production_doc(doc: &DocValue) -> CoreResult<Self> {
        let id_doc = doc.get("identity").ok_or(CoreError::Config(
            "missing `identity` section in handoff JSON",
        ))?;
        let ev_doc = doc.get("evidence").ok_or(CoreError::Config(
            "missing `evidence` section in handoff JSON",
        ))?;
        let cons_doc = doc.get("constraints").ok_or(CoreError::Config(
            "missing `constraints` section in handoff JSON",
        ))?;
        let tr_doc = doc.get("training").ok_or(CoreError::Config(
            "missing `training` section in handoff JSON",
        ))?;
        let q_doc = doc.get("quality").ok_or(CoreError::Config(
            "missing `quality` section in handoff JSON",
        ))?;

        let mut components = Vec::new();
        if let Some(arr) = doc.get("components").and_then(DocValue::as_array) {
            for cv in arr {
                let mut alias_groups = BTreeMap::new();
                if let Some(agt) = cv.get("alias_groups").and_then(DocValue::as_table) {
                    for (k, v) in agt {
                        alias_groups.insert(k.clone(), parse_str_array_val(v));
                    }
                }
                components.push(HandoffComponentRef {
                    component_id: req_str(cv, "component_id")?,
                    mode: req_str(cv, "mode")?,
                    payload_sha256: req_str(cv, "payload_sha256")?,
                    layout_id: req_str(cv, "layout_id")?,
                    trainable_whitelist: parse_str_array(cv, "trainable_whitelist"),
                    alias_groups,
                    source_provenance: req_str(cv, "source_provenance")?,
                });
            }
        }

        let mut maps = Vec::new();
        if let Some(arr) = doc.get("maps").and_then(DocValue::as_array) {
            for mv in arr {
                let new_to_old = parse_usize_array(mv, "new_to_old")?;
                let old_to_new_raw = mv
                    .get("old_to_new")
                    .and_then(DocValue::as_array)
                    .ok_or(CoreError::Config("missing old_to_new array in handoff map"))?;
                let mut old_to_new = Vec::with_capacity(old_to_new_raw.len());
                for item in old_to_new_raw {
                    match item {
                        DocValue::Null => old_to_new.push(None),
                        DocValue::Int(v) if *v < 0 => old_to_new.push(None),
                        DocValue::Int(v) => {
                            old_to_new.push(Some(usize::try_from(*v).map_err(|_| {
                                CoreError::Config("invalid old_to_new slot index")
                            })?));
                        }
                        _ => return Err(CoreError::Config("invalid old_to_new entry type")),
                    }
                }
                let mut channel_indices = Vec::new();
                if let Some(carr) = mv.get("channel_indices").and_then(DocValue::as_array) {
                    for row in carr {
                        let vals = row
                            .as_array()
                            .ok_or(CoreError::Config("channel_indices row must be array"))?;
                        let mut out = Vec::with_capacity(vals.len());
                        for x in vals {
                            out.push(
                                x.as_usize().ok_or(CoreError::Config(
                                    "channel index must be unsigned int",
                                ))?,
                            );
                        }
                        channel_indices.push(out);
                    }
                }
                maps.push(HandoffSurgeryMapRef {
                    map_id: req_str(mv, "map_id")?,
                    layer_index: req_usize(mv, "layer_index")?,
                    schema_version: req_u64(mv, "schema_version")? as u32,
                    e_original: req_usize(mv, "e_original")?,
                    k: req_usize(mv, "k")?,
                    new_to_old,
                    old_to_new,
                    protected: parse_usize_array(mv, "protected")?,
                    shared_preserved: req_bool(mv, "shared_preserved")?,
                    width_parent: req_usize(mv, "width_parent")?,
                    width_child: req_usize(mv, "width_child")?,
                    channel_indices,
                    state_protocol: req_str(mv, "state_protocol")?,
                    quant_version: req_str(mv, "quant_version")?,
                    digest_sha256: req_str(mv, "digest_sha256")?,
                });
            }
        }

        let mut dev_metrics = BTreeMap::new();
        if let Some(dmt) = ev_doc.get("dev_metrics").and_then(DocValue::as_table) {
            for (k, v) in dmt {
                if let Some(s) = v.as_str() {
                    dev_metrics.insert(k.clone(), s.to_string());
                }
            }
        }

        let mut mutex_pairs = Vec::new();
        if let Some(marr) = cons_doc.get("mutex_pairs").and_then(DocValue::as_array) {
            for pair in marr {
                let items = pair.as_array().ok_or(CoreError::Config(
                    "mutex_pairs entry must be 2-element array",
                ))?;
                if items.len() != 2 {
                    return Err(CoreError::Config("mutex_pairs entry must have 2 elements"));
                }
                let a = items[0]
                    .as_usize()
                    .ok_or(CoreError::Config("mutex pair element must be unsigned"))?;
                let b = items[1]
                    .as_usize()
                    .ok_or(CoreError::Config("mutex pair element must be unsigned"))?;
                mutex_pairs.push((a, b));
            }
        }
        let mut coupled_groups = Vec::new();
        if let Some(garr) = cons_doc.get("coupled_groups").and_then(DocValue::as_array) {
            for g in garr {
                let items = g
                    .as_array()
                    .ok_or(CoreError::Config("coupled_groups entry must be array"))?;
                let mut group = Vec::with_capacity(items.len());
                for x in items {
                    group.push(
                        x.as_usize()
                            .ok_or(CoreError::Config("coupled group member must be unsigned"))?,
                    );
                }
                coupled_groups.push(group);
            }
        }

        Ok(Self {
            schema: req_str(doc, "schema")?,
            version: req_u64(doc, "version")? as u32,
            purpose: req_str(doc, "purpose")?,
            status: HandoffStatus::parse(&req_str(doc, "status")?)?,
            evidence_kind: EvidenceKind::parse(&req_str(doc, "evidence_kind")?)?,
            entry_mode: EntryMode::parse(&req_str(doc, "entry_mode")?)?,
            previous_sha256: req_str(doc, "previous_sha256")?,
            parent_digest: req_str(doc, "parent_digest")?,
            teacher_digest: req_str(doc, "teacher_digest")?,
            teacher_tokenizer_sha256: req_str(doc, "teacher_tokenizer_sha256")?,
            unrecovered_digest: req_str(doc, "unrecovered_digest")?,
            nonzero_hits: req_u64(doc, "nonzero_hits")?,
            mask_match: req_bool(doc, "mask_match")?,
            revert_match: req_bool(doc, "revert_match")?,
            access_granted: req_bool(doc, "access_granted")?,
            revoked_artifacts: parse_str_array(doc, "revoked_artifacts"),
            data_roles: parse_data_roles(doc, "data_roles")?,
            identity: HandoffIdentity {
                parent_digest: req_str(id_doc, "parent_digest")?,
                graph_semantic_digest: req_str(id_doc, "graph_semantic_digest")?,
                family: req_str(id_doc, "family")?,
                engine_version: req_str(id_doc, "engine_version")?,
                template_digest: req_str(id_doc, "template_digest")?,
                tokenizer_sha256: req_str(id_doc, "tokenizer_sha256")?,
                license_training: req_bool(id_doc, "license_training")?,
                license_redistribution: req_bool(id_doc, "license_redistribution")?,
                tenant: req_str(id_doc, "tenant")?,
                producer: req_str(id_doc, "producer")?,
                created_at_unix: req_u64(id_doc, "created_at_unix")?,
            },
            components,
            maps,
            evidence: HandoffEvidence {
                negative_case_sha256: req_str(ev_doc, "negative_case_sha256")?,
                ablation_sha256: req_str(ev_doc, "ablation_sha256")?,
                split_policy_sha256: req_str(ev_doc, "split_policy_sha256")?,
                recovered_baseline_sha256: ev_doc
                    .get("recovered_baseline_sha256")
                    .and_then(DocValue::as_str)
                    .map(ToOwned::to_owned),
                has_causal_intervention: req_bool(ev_doc, "has_causal_intervention")?,
                has_random_control: req_bool(ev_doc, "has_random_control")?,
                dev_metrics,
            },
            constraints: HandoffConstraints {
                max_experts_per_layer: req_usize(cons_doc, "max_experts_per_layer")?,
                min_k: req_usize(cons_doc, "min_k")?,
                mutex_pairs,
                coupled_groups,
                state_protocol: req_str(cons_doc, "state_protocol")?,
                hardware_memory_cap_bytes: req_u64(cons_doc, "hardware_memory_cap_bytes")?,
            },
            training: HandoffTrainingSpec {
                entry_mode: EntryMode::parse(&req_str(tr_doc, "entry_mode")?)?,
                trainable_params: parse_str_array(tr_doc, "trainable_params"),
                frozen_params: parse_str_array(tr_doc, "frozen_params"),
                loss_version: req_str(tr_doc, "loss_version")?,
                has_fp_master_weights: req_bool(tr_doc, "has_fp_master_weights")?,
                init_seed: tr_doc
                    .get("init_seed")
                    .and_then(DocValue::as_i64)
                    .and_then(|v| u64::try_from(v).ok()),
            },
            quality: HandoffQualityGate {
                nonzero_hits: req_u64(q_doc, "nonzero_hits")?,
                mask_match: req_bool(q_doc, "mask_match")?,
                revert_match: req_bool(q_doc, "revert_match")?,
                isolated_reload_match: req_bool(q_doc, "isolated_reload_match")?,
                reinsertion_match: req_bool(q_doc, "reinsertion_match")?,
            },
        })
    }
}

fn req_str(doc: &DocValue, key: &str) -> CoreResult<String> {
    doc.get(key)
        .and_then(DocValue::as_str)
        .map(ToOwned::to_owned)
        .ok_or(CoreError::Config(
            "missing required string field in handoff JSON",
        ))
}

fn req_bool(doc: &DocValue, key: &str) -> CoreResult<bool> {
    doc.get(key)
        .and_then(DocValue::as_bool)
        .ok_or(CoreError::Config(
            "missing required bool field in handoff JSON",
        ))
}

fn req_u64(doc: &DocValue, key: &str) -> CoreResult<u64> {
    doc.get(key)
        .and_then(DocValue::as_i64)
        .and_then(|v| u64::try_from(v).ok())
        .ok_or(CoreError::Config(
            "missing required unsigned integer in handoff JSON",
        ))
}

fn req_usize(doc: &DocValue, key: &str) -> CoreResult<usize> {
    doc.get(key)
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::Config(
            "missing required usize field in handoff JSON",
        ))
}

fn parse_str_array(doc: &DocValue, key: &str) -> Vec<String> {
    doc.get(key).map(parse_str_array_val).unwrap_or_default()
}

fn parse_str_array_val(val: &DocValue) -> Vec<String> {
    val.as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn parse_usize_array(doc: &DocValue, key: &str) -> CoreResult<Vec<usize>> {
    let arr = doc
        .get(key)
        .and_then(DocValue::as_array)
        .ok_or(CoreError::Config(
            "missing required integer array in handoff JSON",
        ))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        out.push(v.as_usize().ok_or(CoreError::Config(
            "expected unsigned integer in handoff array",
        ))?);
    }
    Ok(out)
}

fn parse_data_roles(doc: &DocValue, key: &str) -> CoreResult<Vec<DataRole>> {
    let arr = doc
        .get(key)
        .and_then(DocValue::as_array)
        .ok_or(CoreError::Config("missing required data_roles array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let s = v
            .as_str()
            .ok_or(CoreError::Config("data_roles entries must be strings"))?;
        out.push(DataRole::parse(s)?);
    }
    Ok(out)
}

//! Versioned operator catalog (`OpRegistry`), authoritative `VerifiedGraph` verifier,
//! and `tv-graph-digest/v2` semantic digest bindings (`A1.03`).

use std::collections::BTreeMap;

use tensvode_core_config::DocValue;
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};

use crate::canonical::canonical_doc_sha256;
use crate::graph::GraphSpec;
pub use crate::graph_verify::{validate_topological_order, verify_graph_spec};
pub use crate::math_bindings::{OpBindingDiff, OpBindingSidecar, OpMathBinding};

/// Domain identifier for v2 canonical semantic graph digests.
pub const TV_GRAPH_DIGEST_V2_DOMAIN: &str = "tv-graph-digest/v2";

/// Registered operator specification enforced during graph verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisteredOpSpec {
    pub op: String,
    pub min_version: u32,
    pub max_version: u32,
    pub min_inputs: usize,
    pub min_outputs: usize,
    pub required_input_ports: Vec<String>,
    pub required_output_ports: Vec<String>,
    pub stateful: bool,
    pub supported_dtypes: Vec<DType>,
    /// Legacy overlay/patch ops whose runtime-synthesized params are bound via a required attribute.
    pub overlay_binding_attr: Option<String>,
}

impl RegisteredOpSpec {
    /// Checks whether a given operator version is supported by this registration.
    #[must_use]
    pub const fn supports_version(&self, version: u32) -> bool {
        version >= self.min_version && version <= self.max_version
    }

    /// Checks whether a given tensor `DType` is permitted on this operator's ports.
    #[must_use]
    pub fn supports_dtype(&self, dtype: DType) -> bool {
        self.supported_dtypes.contains(&dtype)
    }
}

/// Authoritative catalog of versioned Tensvode graph operators.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpRegistry {
    ops: BTreeMap<String, RegisteredOpSpec>,
}

impl Default for OpRegistry {
    fn default() -> Self {
        Self::default_catalog()
    }
}

impl OpRegistry {
    /// Creates an empty operator registry.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            ops: BTreeMap::new(),
        }
    }

    /// Creates the authoritative Tensvode operator catalog covering all valid TV operators
    /// and built-in composition/native region operators.
    #[must_use]
    pub fn default_catalog() -> Self {
        let mut reg = Self::empty();
        let all_dtypes = vec![
            DType::FP32,
            DType::FP16,
            DType::BF16,
            DType::FP8E4M3,
            DType::FP8E5M2,
            DType::FP8E8M0,
            DType::INT8,
            DType::INT32,
        ];
        let float_dtypes = vec![
            DType::FP32,
            DType::FP16,
            DType::BF16,
            DType::FP8E4M3,
            DType::FP8E5M2,
            DType::FP8E8M0,
        ];
        let float_and_quant = vec![
            DType::FP32,
            DType::FP16,
            DType::BF16,
            DType::FP8E4M3,
            DType::FP8E5M2,
            DType::FP8E8M0,
            DType::INT8,
        ];

        // 17 canonical Tensvode v2 graph operators.
        let canonical_specs: [(&str, usize, usize, bool, &[DType]); 17] = [
            ("Embedding", 1, 1, false, &all_dtypes),
            ("TransformerLayer", 1, 1, true, &all_dtypes),
            ("OpaqueNativeRegion", 1, 1, true, &all_dtypes),
            ("RmsNorm", 1, 1, false, &float_dtypes),
            ("MatMul", 1, 1, false, &float_and_quant),
            ("SwiGluFfn", 1, 1, false, &float_and_quant),
            ("MoeLayer", 1, 1, false, &float_and_quant),
            ("LatentMoeLayer", 1, 1, false, &float_and_quant),
            ("Attention", 1, 1, true, &float_and_quant),
            ("GdnRecurrent", 1, 1, true, &float_and_quant),
            ("Mamba2", 1, 1, true, &float_and_quant),
            ("ResidualAdd", 1, 1, false, &float_dtypes),
            ("LmHead", 1, 1, false, &float_and_quant),
            ("ActionHead", 1, 1, false, &float_dtypes),
            ("LowRankBridge", 1, 1, false, &float_and_quant),
            ("WritebackGate", 1, 1, false, &float_dtypes),
            ("TapObserver", 1, 0, false, &all_dtypes),
        ];
        for (name, min_in, min_out, stateful, dtypes) in canonical_specs {
            let _ = reg.register(RegisteredOpSpec {
                op: name.to_string(),
                min_version: 1,
                max_version: 2,
                min_inputs: min_in,
                min_outputs: min_out,
                required_input_ports: Vec::new(),
                required_output_ports: Vec::new(),
                stateful,
                supported_dtypes: dtypes.to_vec(),
                overlay_binding_attr: None,
            });
        }

        // Built-in importer / composition operators preserved for downstream compatibility.
        let compat_specs: [(&str, bool, Option<&str>); 11] = [
            ("Embed", false, None),
            ("Head", false, None),
            ("HybridBackbone", true, None),
            ("Inkling2Prelude", true, None),
            ("Inkling2LoopCore", true, None),
            ("Inkling2Epilogue", true, None),
            ("Qwen4ExpNativeBackbone", true, None),
            ("FinalNormLmHead", false, None),
            ("ReadOnlyHead", false, Some("head_bundle_sha256")),
            ("ZeroInitGatedWriteback", false, Some("initial_gate_zero")),
            ("CrossModelBridge", false, Some("source_model_sha256")),
        ];
        for (name, stateful, overlay_attr) in compat_specs {
            let _ = reg.register(RegisteredOpSpec {
                op: name.to_string(),
                min_version: 1,
                max_version: 2,
                min_inputs: 1,
                min_outputs: 1,
                required_input_ports: Vec::new(),
                required_output_ports: Vec::new(),
                stateful,
                supported_dtypes: all_dtypes.clone(),
                overlay_binding_attr: overlay_attr.map(ToOwned::to_owned),
            });
        }

        reg
    }

    /// Registers a versioned operator specification.
    pub fn register(&mut self, spec: RegisteredOpSpec) -> CoreResult<()> {
        if spec.op.trim().is_empty() {
            return Err(CoreError::Config("operator name cannot be empty"));
        }
        if spec.min_version == 0 || spec.min_version > spec.max_version {
            return Err(CoreError::Config(
                "operator version range must satisfy 1 <= min_version <= max_version",
            ));
        }
        if spec.supported_dtypes.is_empty() {
            return Err(CoreError::Config(
                "registered operator must support at least one DType",
            ));
        }
        self.ops.insert(spec.op.clone(), spec);
        Ok(())
    }

    /// Resolves a registered operator matching both `op` name and `version`.
    #[must_use]
    pub fn lookup(&self, op: &str, version: u32) -> Option<&RegisteredOpSpec> {
        self.ops
            .get(op)
            .filter(|spec| spec.supports_version(version))
    }

    /// Returns whether an operator name exists in this catalog.
    #[must_use]
    pub fn contains_op(&self, op: &str) -> bool {
        self.ops.contains_key(op)
    }

    /// Lists all registered operator names in deterministic sorted order.
    #[must_use]
    pub fn registered_names(&self) -> Vec<&str> {
        self.ops.keys().map(String::as_str).collect()
    }
}

/// Physical byte-level binding record for a graph weight parameter included in v2 digests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightByteBinding {
    pub param_id: String,
    pub shard_id: String,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub slice_bounds: Option<(usize, usize)>,
    pub shard_axis: Option<usize>,
    pub dtype: DType,
    pub layout_id: String,
    pub content_sha256: String,
}

impl WeightByteBinding {
    #[must_use]
    pub fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert("byte_len".to_string(), DocValue::Int(self.byte_len as i64));
        m.insert(
            "byte_offset".to_string(),
            DocValue::Int(self.byte_offset as i64),
        );
        m.insert(
            "content_sha256".to_string(),
            DocValue::Str(self.content_sha256.clone()),
        );
        m.insert(
            "dtype".to_string(),
            DocValue::Str(format!("{:?}", self.dtype)),
        );
        m.insert(
            "layout_id".to_string(),
            DocValue::Str(self.layout_id.clone()),
        );
        m.insert("param_id".to_string(), DocValue::Str(self.param_id.clone()));
        if let Some(axis) = self.shard_axis {
            m.insert("shard_axis".to_string(), DocValue::Int(axis as i64));
        }
        m.insert("shard_id".to_string(), DocValue::Str(self.shard_id.clone()));
        if let Some((lo, hi)) = self.slice_bounds {
            m.insert(
                "slice_bounds".to_string(),
                DocValue::Array(vec![DocValue::Int(lo as i64), DocValue::Int(hi as i64)]),
            );
        }
        DocValue::Table(m)
    }
}

/// Versioned surgery map reference included in v2 canonical semantic digests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurgeryMapDigestRef {
    pub map_id: String,
    pub version: u32,
    pub digest_sha256: String,
}

impl SurgeryMapDigestRef {
    #[must_use]
    pub fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert(
            "digest_sha256".to_string(),
            DocValue::Str(self.digest_sha256.clone()),
        );
        m.insert("map_id".to_string(), DocValue::Str(self.map_id.clone()));
        m.insert(
            "version".to_string(),
            DocValue::Int(i64::from(self.version)),
        );
        DocValue::Table(m)
    }
}

/// Complete external binding metadata folded into `tv-graph-digest/v2` semantic digests.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphDigestBinding {
    pub weight_bindings: Vec<WeightByteBinding>,
    pub tokenizer_sha256: Option<String>,
    pub template_sha256: Option<String>,
    pub node_state_refs: BTreeMap<String, Vec<String>>,
    pub surgery_maps: Vec<SurgeryMapDigestRef>,
}

impl GraphDigestBinding {
    #[must_use]
    pub fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        let mut srefs = BTreeMap::new();
        for (nid, refs) in &self.node_state_refs {
            srefs.insert(
                nid.clone(),
                DocValue::Array(refs.iter().cloned().map(DocValue::Str).collect()),
            );
        }
        m.insert("node_state_refs".to_string(), DocValue::Table(srefs));
        m.insert(
            "surgery_maps".to_string(),
            DocValue::Array(
                self.surgery_maps
                    .iter()
                    .map(SurgeryMapDigestRef::to_doc)
                    .collect(),
            ),
        );
        if let Some(ref tmpl) = self.template_sha256 {
            m.insert("template_sha256".to_string(), DocValue::Str(tmpl.clone()));
        }
        if let Some(ref tok) = self.tokenizer_sha256 {
            m.insert("tokenizer_sha256".to_string(), DocValue::Str(tok.clone()));
        }
        m.insert(
            "weight_bindings".to_string(),
            DocValue::Array(
                self.weight_bindings
                    .iter()
                    .map(WeightByteBinding::to_doc)
                    .collect(),
            ),
        );
        DocValue::Table(m)
    }
}

/// Computes `tv-graph-digest/v2` covering both the `GraphSpec` and full external byte/surgery bindings.
#[must_use]
pub fn canonical_semantic_digest_v2(spec: &GraphSpec, binding: &GraphDigestBinding) -> String {
    let mut root = BTreeMap::new();
    root.insert("binding".to_string(), binding.to_doc());
    root.insert(
        "domain".to_string(),
        DocValue::Str(TV_GRAPH_DIGEST_V2_DOMAIN.to_string()),
    );
    root.insert("graph".to_string(), spec.to_canonical_doc());
    canonical_doc_sha256(&DocValue::Table(root))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::TV_COMPOSE_SCHEMA_V1;
    use crate::canonical::sha256_hex;
    use crate::graph::{
        ComposeFamilyId, MissingPolicy, NodeSpec, NormStage, ObserverSpec, PosEncodingSpec,
        RegionSpec, RollbackStrategy, SemanticTag, StateKind, StateSpec, TokenSelector,
        VerifiedGraph, WeightProvenance,
    };
    use crate::graph::{DimExpr, PortSpec, RegionKind, WeightRef};
    use tensvode_core_error::ComposeErrorCode;

    fn make_port(dtype: DType, dim: usize, tag: SemanticTag, norm: NormStage) -> PortSpec {
        PortSpec {
            dtype,
            shape: vec![DimExpr::Static(dim)],
            layout: "row_major".to_string(),
            device: "cpu".to_string(),
            semantic_tag: tag,
            pos_encoding: PosEncodingSpec::None,
            norm_stage: norm,
            quant_scale: None,
        }
    }

    fn sample_graph_and_binding() -> (GraphSpec, GraphDigestBinding) {
        let hidden_port = make_port(DType::FP32, 16, SemanticTag::Hidden, NormStage::PostNorm);
        let tok_port = make_port(
            DType::INT32,
            16,
            SemanticTag::TokenIds,
            NormStage::Unnormalized,
        );
        let logit_port = make_port(
            DType::FP32,
            32,
            SemanticTag::Logits,
            NormStage::Unnormalized,
        );

        let graph = GraphSpec {
            schema: TV_COMPOSE_SCHEMA_V1.to_string(),
            opset: 1,
            family: ComposeFamilyId::MicroSecHybrid,
            model_name: "tv-test-a103".to_string(),
            hidden_dim: 16,
            vocab_size: 32,
            max_context_len: 1_048_576,
            inputs: BTreeMap::from([("token_ids".to_string(), tok_port)]),
            outputs: BTreeMap::from([("lm_logits".to_string(), logit_port.clone())]),
            nodes: vec![
                NodeSpec {
                    stable_id: "embed".to_string(),
                    op: "Embedding".to_string(),
                    op_version: 1,
                    region_id: "backbone".to_string(),
                    physical_layer: Some(0),
                    attrs: BTreeMap::from([("tie".to_string(), "false".to_string())]),
                    inputs: vec!["token_ids".to_string()],
                    outputs: vec!["h0".to_string()],
                    output_ports: BTreeMap::from([("h0".to_string(), hidden_port.clone())]),
                    input_ports: BTreeMap::new(),
                    params: vec!["embed.weight".to_string()],
                    effects: Vec::new(),
                },
                NodeSpec {
                    stable_id: "layer.0".to_string(),
                    op: "TransformerLayer".to_string(),
                    op_version: 1,
                    region_id: "backbone".to_string(),
                    physical_layer: Some(0),
                    attrs: BTreeMap::from([
                        ("state_refs".to_string(), "kv.0".to_string()),
                        ("max_physical_layers".to_string(), "4".to_string()),
                    ]),
                    inputs: vec!["h0".to_string()],
                    outputs: vec!["h1".to_string()],
                    output_ports: BTreeMap::from([("h1".to_string(), hidden_port.clone())]),
                    input_ports: BTreeMap::from([("h0".to_string(), hidden_port.clone())]),
                    params: vec!["layer.0.w".to_string()],
                    effects: vec![
                        "state_read:kv.0".to_string(),
                        "state_write:kv.0".to_string(),
                    ],
                },
                NodeSpec {
                    stable_id: "lm_head".to_string(),
                    op: "LmHead".to_string(),
                    op_version: 1,
                    region_id: "epilogue".to_string(),
                    physical_layer: Some(1),
                    attrs: BTreeMap::new(),
                    inputs: vec!["h1".to_string()],
                    outputs: vec!["lm_logits".to_string()],
                    output_ports: BTreeMap::from([("lm_logits".to_string(), logit_port)]),
                    input_ports: BTreeMap::from([("h1".to_string(), hidden_port)]),
                    params: vec!["lm_head.w".to_string()],
                    effects: vec!["read_only".to_string()],
                },
            ],
            regions: vec![
                RegionSpec {
                    region_id: "backbone".to_string(),
                    kind: RegionKind::Sequence,
                    node_ids: vec!["embed".to_string(), "layer.0".to_string()],
                    state_ids: vec!["kv.0".to_string()],
                },
                RegionSpec {
                    region_id: "epilogue".to_string(),
                    kind: RegionKind::Sequence,
                    node_ids: vec!["lm_head".to_string()],
                    state_ids: Vec::new(),
                },
            ],
            states: vec![StateSpec {
                state_id: "kv.0".to_string(),
                kind: StateKind::FullKv,
                slot_index: 0,
                readers: vec!["layer.0".to_string()],
                writers: vec!["layer.0".to_string()],
                rollback_strategy: RollbackStrategy::SnapshotRestore,
            }],
            weights: vec![
                WeightRef {
                    param_id: "embed.weight".to_string(),
                    artifact_sha256: sha256_hex(b"shard-0"),
                    tensor_key: "model.embed_tokens.weight".to_string(),
                    slice_bounds: Some((0, 512)),
                    shard_axis: Some(0),
                    transpose: false,
                    ggml_or_nf4_layout: "F32".to_string(),
                    block_elems: 1,
                    alias_group: Some("ag.embed".to_string()),
                    provenance: WeightProvenance::Artifact,
                    trainable: false,
                },
                WeightRef {
                    param_id: "layer.0.w".to_string(),
                    artifact_sha256: sha256_hex(b"shard-0"),
                    tensor_key: "model.layers.0.w".to_string(),
                    slice_bounds: Some((0, 256)),
                    shard_axis: Some(1),
                    transpose: false,
                    ggml_or_nf4_layout: "F32".to_string(),
                    block_elems: 1,
                    alias_group: None,
                    provenance: WeightProvenance::Artifact,
                    trainable: true,
                },
                WeightRef {
                    param_id: "lm_head.w".to_string(),
                    artifact_sha256: sha256_hex(b"shard-1"),
                    tensor_key: "lm_head.weight".to_string(),
                    slice_bounds: None,
                    shard_axis: None,
                    transpose: true,
                    ggml_or_nf4_layout: "F32".to_string(),
                    block_elems: 1,
                    alias_group: None,
                    provenance: WeightProvenance::Artifact,
                    trainable: false,
                },
            ],
            observers: vec![ObserverSpec {
                id: "obs.0".to_string(),
                site_selector: "layer.0.attn.out".to_string(),
                port: "h1".to_string(),
                channels: vec!["0".to_string()],
                token_selector: TokenSelector::LastValid,
                dtype: DType::FP32,
                retention: "step".to_string(),
                max_single_bytes: 1024,
                max_total_bytes: 4096,
                on_missing: MissingPolicy::Error,
            }],
            source_digests: BTreeMap::from([
                ("base_content_sha256".to_string(), sha256_hex(b"base")),
                ("tokenizer_sha256".to_string(), sha256_hex(b"tok")),
                ("template_sha256".to_string(), sha256_hex(b"tmpl")),
            ]),
        };

        let binding = GraphDigestBinding {
            weight_bindings: vec![WeightByteBinding {
                param_id: "layer.0.w".to_string(),
                shard_id: "model-00001-of-00002.safetensors".to_string(),
                byte_offset: 4096,
                byte_len: 1024,
                slice_bounds: Some((0, 256)),
                shard_axis: Some(1),
                dtype: DType::FP32,
                layout_id: "row_major_f32".to_string(),
                content_sha256: sha256_hex(b"layer0-bytes"),
            }],
            tokenizer_sha256: Some(sha256_hex(b"tok-v1")),
            template_sha256: Some(sha256_hex(b"tmpl-v1")),
            node_state_refs: BTreeMap::from([("layer.0".to_string(), vec!["kv.0".to_string()])]),
            surgery_maps: vec![SurgeryMapDigestRef {
                map_id: "map.l0".to_string(),
                version: 1,
                digest_sha256: sha256_hex(b"surgery-map-v1"),
            }],
        };

        (graph, binding)
    }

    #[test]
    fn t_a1_03_pos_every_semantic_field_invalidates_v2_digest_and_catalog_covers_all_ops() {
        let reg = OpRegistry::default_catalog();
        for required_op in [
            "Embedding",
            "TransformerLayer",
            "OpaqueNativeRegion",
            "RmsNorm",
            "MatMul",
            "SwiGluFfn",
            "MoeLayer",
            "LatentMoeLayer",
            "Attention",
            "GdnRecurrent",
            "Mamba2",
            "ResidualAdd",
            "LmHead",
            "ActionHead",
            "LowRankBridge",
            "WritebackGate",
            "TapObserver",
        ] {
            assert!(
                reg.lookup(required_op, 1).is_some(),
                "missing canonical op `{required_op}`"
            );
        }

        let (graph, binding) = sample_graph_and_binding();
        let verified = VerifiedGraph::verify_and_seal(graph.clone()).unwrap();
        assert_eq!(
            verified.topological_order(),
            &["embed", "layer.0", "lm_head"]
        );
        assert_eq!(
            verified.semantic_digest(),
            graph.canonical_semantic_digest()
        );

        let base_g_digest = graph.canonical_semantic_digest();
        let base_v2_digest = graph.canonical_semantic_digest_v2(&binding);

        type GraphMutation = (&'static str, Box<dyn FnOnce(&mut GraphSpec)>);
        type BindingMutation = (&'static str, Box<dyn FnOnce(&mut GraphDigestBinding)>);

        // Mutate every single semantic field of GraphSpec and verify digest invalidation.
        let mut graph_mutations: Vec<GraphMutation> = vec![
            (
                "schema",
                Box::new(|g| g.schema = "tv-compose/v99".to_string()),
            ),
            ("opset", Box::new(|g| g.opset = 2)),
            ("family", Box::new(|g| g.family = ComposeFamilyId::DenseHf)),
            (
                "model_name",
                Box::new(|g| g.model_name = "mutated".to_string()),
            ),
            ("hidden_dim", Box::new(|g| g.hidden_dim = 32)),
            ("vocab_size", Box::new(|g| g.vocab_size = 64)),
            (
                "max_context_len",
                Box::new(|g| g.max_context_len = 2_097_152),
            ),
            (
                "inputs.port",
                Box::new(|g| {
                    g.inputs.get_mut("token_ids").unwrap().layout = "col_major".to_string()
                }),
            ),
            (
                "outputs.port",
                Box::new(|g| g.outputs.get_mut("lm_logits").unwrap().dtype = DType::FP16),
            ),
            (
                "weight.param_id",
                Box::new(|g| g.weights[0].param_id = "embed.w2".to_string()),
            ),
            (
                "weight.artifact_sha256",
                Box::new(|g| g.weights[0].artifact_sha256 = sha256_hex(b"x")),
            ),
            (
                "weight.tensor_key",
                Box::new(|g| g.weights[0].tensor_key = "other.key".to_string()),
            ),
            (
                "weight.slice_bounds",
                Box::new(|g| g.weights[0].slice_bounds = Some((0, 256))),
            ),
            (
                "weight.shard_axis",
                Box::new(|g| g.weights[0].shard_axis = Some(1)),
            ),
            (
                "weight.transpose",
                Box::new(|g| g.weights[0].transpose = true),
            ),
            (
                "weight.layout",
                Box::new(|g| g.weights[0].ggml_or_nf4_layout = "Q4_K".to_string()),
            ),
            (
                "weight.block_elems",
                Box::new(|g| g.weights[0].block_elems = 32),
            ),
            (
                "weight.alias_group",
                Box::new(|g| g.weights[0].alias_group = Some("ag.other".to_string())),
            ),
            (
                "weight.provenance",
                Box::new(|g| g.weights[0].provenance = WeightProvenance::TiedAlias),
            ),
            (
                "weight.trainable",
                Box::new(|g| g.weights[0].trainable = true),
            ),
            (
                "source_digests.tokenizer",
                Box::new(|g| {
                    g.source_digests
                        .insert("tokenizer_sha256".to_string(), sha256_hex(b"tok2"));
                }),
            ),
            (
                "source_digests.template",
                Box::new(|g| {
                    g.source_digests
                        .insert("template_sha256".to_string(), sha256_hex(b"tmpl2"));
                }),
            ),
            (
                "node.stable_id",
                Box::new(|g| g.nodes[1].stable_id = "layer.0.alt".to_string()),
            ),
            (
                "node.op",
                Box::new(|g| g.nodes[1].op = "Attention".to_string()),
            ),
            ("node.op_version", Box::new(|g| g.nodes[1].op_version = 2)),
            (
                "node.physical_layer",
                Box::new(|g| g.nodes[1].physical_layer = Some(2)),
            ),
            (
                "node.region_id",
                Box::new(|g| g.nodes[1].region_id = "other_reg".to_string()),
            ),
            (
                "node.inputs",
                Box::new(|g| g.nodes[1].inputs.push("extra".to_string())),
            ),
            (
                "node.outputs",
                Box::new(|g| g.nodes[1].outputs.push("extra_out".to_string())),
            ),
            (
                "node.input_ports",
                Box::new(|g| {
                    g.nodes[1].input_ports.get_mut("h0").unwrap().norm_stage = NormStage::PreNorm
                }),
            ),
            (
                "node.output_ports",
                Box::new(|g| {
                    g.nodes[1].output_ports.get_mut("h1").unwrap().device = "cuda".to_string()
                }),
            ),
            (
                "node.params",
                Box::new(|g| g.nodes[1].params.push("extra.w".to_string())),
            ),
            (
                "node.effects",
                Box::new(|g| g.nodes[1].effects.push("kv_write".to_string())),
            ),
            (
                "node.attrs",
                Box::new(|g| {
                    g.nodes[1]
                        .attrs
                        .insert("kv_heads".to_string(), "8".to_string());
                }),
            ),
            (
                "region.region_id",
                Box::new(|g| g.regions[0].region_id = "r2".to_string()),
            ),
            (
                "region.kind",
                Box::new(|g| {
                    g.regions[0].kind = RegionKind::Route {
                        branches: vec!["b0".to_string()],
                    };
                }),
            ),
            (
                "region.node_ids",
                Box::new(|g| {
                    let _ = g.regions[0].node_ids.pop();
                }),
            ),
            (
                "region.state_ids",
                Box::new(|g| g.regions[0].state_ids.clear()),
            ),
            (
                "state.state_id",
                Box::new(|g| g.states[0].state_id = "kv.9".to_string()),
            ),
            (
                "state.kind",
                Box::new(|g| g.states[0].kind = StateKind::DeltaNetRecurrent),
            ),
            ("state.slot_index", Box::new(|g| g.states[0].slot_index = 1)),
            (
                "state.readers",
                Box::new(|g| g.states[0].readers.push("lm_head".to_string())),
            ),
            ("state.writers", Box::new(|g| g.states[0].writers.clear())),
            (
                "state.rollback_strategy",
                Box::new(|g| g.states[0].rollback_strategy = RollbackStrategy::ColdReplay),
            ),
            (
                "observer.site",
                Box::new(|g| g.observers[0].site_selector = "layer.0.ffn.out".to_string()),
            ),
        ];
        for (label, mutate) in graph_mutations.drain(..) {
            let mut g = graph.clone();
            mutate(&mut g);
            assert_ne!(
                g.canonical_semantic_digest(),
                base_g_digest,
                "mutating graph field `{label}` failed to invalidate digest"
            );
        }

        // Mutate every field of external GraphDigestBinding and verify v2 digest invalidation.
        let mut binding_mutations: Vec<BindingMutation> = vec![
            (
                "wb.param_id",
                Box::new(|b| b.weight_bindings[0].param_id = "p2".to_string()),
            ),
            (
                "wb.shard_id",
                Box::new(|b| b.weight_bindings[0].shard_id = "shard2".to_string()),
            ),
            (
                "wb.byte_offset",
                Box::new(|b| b.weight_bindings[0].byte_offset = 8192),
            ),
            (
                "wb.byte_len",
                Box::new(|b| b.weight_bindings[0].byte_len = 2048),
            ),
            (
                "wb.slice_bounds",
                Box::new(|b| b.weight_bindings[0].slice_bounds = Some((0, 128))),
            ),
            (
                "wb.shard_axis",
                Box::new(|b| b.weight_bindings[0].shard_axis = Some(0)),
            ),
            (
                "wb.dtype",
                Box::new(|b| b.weight_bindings[0].dtype = DType::BF16),
            ),
            (
                "wb.layout_id",
                Box::new(|b| b.weight_bindings[0].layout_id = "q4k_v1".to_string()),
            ),
            (
                "wb.content_sha256",
                Box::new(|b| b.weight_bindings[0].content_sha256 = sha256_hex(b"other")),
            ),
            (
                "tokenizer_sha256",
                Box::new(|b| b.tokenizer_sha256 = Some(sha256_hex(b"tok-v2"))),
            ),
            (
                "template_sha256",
                Box::new(|b| b.template_sha256 = Some(sha256_hex(b"tmpl-v2"))),
            ),
            (
                "node_state_refs",
                Box::new(|b| {
                    b.node_state_refs.insert(
                        "layer.0".to_string(),
                        vec!["kv.0".to_string(), "kv.1".to_string()],
                    );
                }),
            ),
            (
                "surgery_map.map_id",
                Box::new(|b| b.surgery_maps[0].map_id = "map.l1".to_string()),
            ),
            (
                "surgery_map.version",
                Box::new(|b| b.surgery_maps[0].version = 2),
            ),
            (
                "surgery_map.digest",
                Box::new(|b| b.surgery_maps[0].digest_sha256 = sha256_hex(b"surgery-map-v2")),
            ),
        ];
        for (label, mutate) in binding_mutations.drain(..) {
            let mut b = binding.clone();
            mutate(&mut b);
            assert_ne!(
                graph.canonical_semantic_digest_v2(&b),
                base_v2_digest,
                "mutating binding field `{label}` failed to invalidate v2 digest"
            );
        }
    }

    #[test]
    fn t_a1_03_neg_rejects_invalid_graphs_even_via_from_verified_parts_with_node_localization() {
        let (base, _) = sample_graph_and_binding();

        // 1. Forward reference (acyclic graph, but consumer precedes producer in node list).
        let mut g_fwd = base.clone();
        g_fwd.nodes.swap(1, 2); // lm_head now precedes layer.0
        for res in [
            VerifiedGraph::verify_and_seal(g_fwd.clone()),
            VerifiedGraph::from_verified_parts(
                g_fwd,
                vec!["embed".into(), "layer.0".into(), "lm_head".into()],
            ),
        ] {
            let err = res.unwrap_err();
            assert_eq!(err.compose_code(), Some(ComposeErrorCode::ValueUnknown));
            assert!(err.to_string().contains("lm_head"), "err={err}");
        }

        // 2. Multi-node cycle.
        let mut g_cyc = base.clone();
        g_cyc.nodes[0].inputs = vec!["h1".to_string()];
        for res in [
            VerifiedGraph::verify_and_seal(g_cyc.clone()),
            VerifiedGraph::from_verified_parts(
                g_cyc,
                vec!["embed".into(), "layer.0".into(), "lm_head".into()],
            ),
        ] {
            let err = res.unwrap_err();
            assert_eq!(err.compose_code(), Some(ComposeErrorCode::GraphCycle));
            assert!(err.to_string().contains("embed"), "err={err}");
        }

        // 3. Missing weight ref.
        let mut g_missing_w = base.clone();
        g_missing_w.nodes[1]
            .params
            .push("nonexistent.weight".to_string());
        for res in [
            VerifiedGraph::verify_and_seal(g_missing_w.clone()),
            VerifiedGraph::from_verified_parts(
                g_missing_w,
                vec!["embed".into(), "layer.0".into(), "lm_head".into()],
            ),
        ] {
            let err = res.unwrap_err();
            assert_eq!(err.compose_code(), Some(ComposeErrorCode::ValueUnknown));
            assert!(err.to_string().contains("layer.0"), "err={err}");
        }

        // 4. Dangling graph output.
        let mut g_out = base.clone();
        g_out.outputs.insert(
            "ghost_output".to_string(),
            make_port(DType::FP32, 16, SemanticTag::Hidden, NormStage::PostNorm),
        );
        let err_out = VerifiedGraph::from_verified_parts(
            g_out,
            vec!["embed".into(), "layer.0".into(), "lm_head".into()],
        )
        .unwrap_err();
        assert_eq!(err_out.compose_code(), Some(ComposeErrorCode::ValueUnknown));
        assert!(
            err_out.to_string().contains("ghost_output"),
            "err={err_out}"
        );

        // 5. Dangling region node.
        let mut g_reg = base.clone();
        g_reg.regions[0].node_ids.push("ghost_node".to_string());
        let err_reg = VerifiedGraph::from_verified_parts(
            g_reg,
            vec!["embed".into(), "layer.0".into(), "lm_head".into()],
        )
        .unwrap_err();
        assert_eq!(err_reg.compose_code(), Some(ComposeErrorCode::ValueUnknown));
        assert!(err_reg.to_string().contains("backbone"), "err={err_reg}");

        // 6. Unregistered op name.
        let mut g_op = base.clone();
        g_op.nodes[1].op = "UnregisteredMagicOp".to_string();
        let err_op = VerifiedGraph::from_verified_parts(
            g_op,
            vec!["embed".into(), "layer.0".into(), "lm_head".into()],
        )
        .unwrap_err();
        assert_eq!(err_op.compose_code(), Some(ComposeErrorCode::PortSemantics));
        assert!(err_op.to_string().contains("layer.0"), "err={err_op}");

        // 7. Shared read-only write conflict (state write by read_only node).
        let mut g_ro_state = base.clone();
        g_ro_state.nodes[1].effects.push("read_only".to_string());
        let err_ro_st = VerifiedGraph::from_verified_parts(
            g_ro_state,
            vec!["embed".into(), "layer.0".into(), "lm_head".into()],
        )
        .unwrap_err();
        assert_eq!(
            err_ro_st.compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
        assert!(err_ro_st.to_string().contains("layer.0"), "err={err_ro_st}");

        // 8. Shared read-only vs writable alias_group weight conflict.
        let mut g_ro_alias = base.clone();
        g_ro_alias.weights.push(WeightRef {
            param_id: "embed.weight.alias_mut".to_string(),
            artifact_sha256: sha256_hex(b"shard-0"),
            tensor_key: "model.embed_tokens.weight".to_string(),
            slice_bounds: Some((0, 512)),
            shard_axis: Some(0),
            transpose: false,
            ggml_or_nf4_layout: "F32".to_string(),
            block_elems: 1,
            alias_group: Some("ag.embed".to_string()),
            provenance: WeightProvenance::TiedAlias,
            trainable: true, // conflicts with embed.weight trainable=false in ag.embed!
        });
        let err_alias = VerifiedGraph::verify_and_seal(g_ro_alias).unwrap_err();
        assert_eq!(
            err_alias.compose_code(),
            Some(ComposeErrorCode::WeightAlias)
        );
        assert!(err_alias.to_string().contains("embed.weight.alias_mut"));

        // 9. Dangling state reference on node.
        let mut g_st_ref = base.clone();
        g_st_ref.nodes[1]
            .effects
            .push("state_read:kv.missing".to_string());
        let err_st_ref = VerifiedGraph::verify_and_seal(g_st_ref).unwrap_err();
        assert_eq!(
            err_st_ref.compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
        assert!(err_st_ref.to_string().contains("layer.0"));

        // 10. Forged topological_order passed to from_verified_parts.
        let err_forged = VerifiedGraph::from_verified_parts(
            base.clone(),
            vec!["lm_head".into(), "layer.0".into(), "embed".into()],
        )
        .unwrap_err();
        assert_eq!(
            err_forged.compose_code(),
            Some(ComposeErrorCode::GraphCycle)
        );

        // 11. Deserialized JSON always produces unverified GraphSpec and cannot bypass verification.
        let mut g_bad_json = base;
        g_bad_json.nodes[1].op = "BadDeserializedOp".to_string();
        let raw_json = g_bad_json.to_canonical_json();
        let unverified = GraphSpec::from_json_str(&raw_json).unwrap();
        let err_deser = VerifiedGraph::verify_and_seal(unverified).unwrap_err();
        assert_eq!(
            err_deser.compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );
        assert!(err_deser.to_string().contains("layer.0"));
    }
}

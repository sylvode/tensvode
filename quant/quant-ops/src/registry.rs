//! Versioned 64-operator `.v1` quantization registry and [`ReferenceOp`] trait (`Q08`, §4.2, §5.1).

use crate::registry_ops::BuiltinReferenceOp;
use std::collections::BTreeMap;
use std::sync::Arc;
use tensvode_quant_core::{
    ALL_OP_IDS, AcceptanceKind, CancelToken, CoreError, CoreResult, Digest, OpId, OpRegistryMeta,
    QuantErrorCode,
};
use tensvode_quant_ir::QuantPortSpec;

/// Canonical quantization operator error alias matching §4.2.
pub type QuantError = CoreError;

/// Typed attribute value passed to a [`ReferenceOp`].
#[derive(Clone, Debug, PartialEq)]
pub enum OpAttrValue {
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Str(String),
    Bytes(Vec<u8>),
    U64List(Vec<u64>),
    Digest(Digest),
}

/// Deterministic ordered attribute map attached to a [`ReferenceOp`] invocation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OpAttrs {
    entries: BTreeMap<String, OpAttrValue>,
}

impl OpAttrs {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_bool(mut self, key: impl Into<String>, value: bool) -> Self {
        self.entries.insert(key.into(), OpAttrValue::Bool(value));
        self
    }

    #[must_use]
    pub fn with_i64(mut self, key: impl Into<String>, value: i64) -> Self {
        self.entries.insert(key.into(), OpAttrValue::I64(value));
        self
    }

    #[must_use]
    pub fn with_u64(mut self, key: impl Into<String>, value: u64) -> Self {
        self.entries.insert(key.into(), OpAttrValue::U64(value));
        self
    }

    #[must_use]
    pub fn with_f64(mut self, key: impl Into<String>, value: f64) -> Self {
        self.entries.insert(key.into(), OpAttrValue::F64(value));
        self
    }

    #[must_use]
    pub fn with_str(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.entries
            .insert(key.into(), OpAttrValue::Str(value.into()));
        self
    }

    #[must_use]
    pub fn with_bytes(mut self, key: impl Into<String>, value: Vec<u8>) -> Self {
        self.entries.insert(key.into(), OpAttrValue::Bytes(value));
        self
    }

    #[must_use]
    pub fn with_u64_list(mut self, key: impl Into<String>, value: Vec<u64>) -> Self {
        self.entries.insert(key.into(), OpAttrValue::U64List(value));
        self
    }

    #[must_use]
    pub fn with_digest(mut self, key: impl Into<String>, value: Digest) -> Self {
        self.entries.insert(key.into(), OpAttrValue::Digest(value));
        self
    }

    pub fn insert(&mut self, key: impl Into<String>, value: OpAttrValue) {
        self.entries.insert(key.into(), value);
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&OpAttrValue> {
        self.entries.get(key)
    }

    #[must_use]
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.entries.get(key) {
            Some(OpAttrValue::Bool(v)) => Some(*v),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_i64(&self, key: &str) -> Option<i64> {
        match self.entries.get(key) {
            Some(OpAttrValue::I64(v)) => Some(*v),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        match self.entries.get(key) {
            Some(OpAttrValue::U64(v)) => Some(*v),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        match self.entries.get(key) {
            Some(OpAttrValue::F64(v)) => Some(*v),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.entries.get(key) {
            Some(OpAttrValue::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_bytes(&self, key: &str) -> Option<&[u8]> {
        match self.entries.get(key) {
            Some(OpAttrValue::Bytes(b)) => Some(b.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_u64_list(&self, key: &str) -> Option<&[u64]> {
        match self.entries.get(key) {
            Some(OpAttrValue::U64List(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_digest(&self, key: &str) -> Option<Digest> {
        match self.entries.get(key) {
            Some(OpAttrValue::Digest(d)) => Some(*d),
            _ => None,
        }
    }
}

/// Complete call shape descriptor used for scratch-byte pre-checking and reference dispatch.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CallShape {
    pub inputs: Vec<QuantPortSpec>,
    pub outputs: Vec<QuantPortSpec>,
    pub attrs: OpAttrs,
    /// Optional hard scratch budget ceiling enforced before execution.
    pub max_scratch_bytes: Option<u64>,
}

/// Inferred output ports, required scratch footprint, and acceptance class (§4.2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantOutputSpec {
    pub outputs: Vec<QuantPortSpec>,
    pub scratch_bytes: u64,
    pub acceptance: AcceptanceKind,
}

/// Deterministic execution statistics returned by [`ReferenceOp::run_reference`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpRunStats {
    pub op_id: OpId,
    pub elements_processed: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub scratch_used_bytes: u64,
}

/// Borrowed host input/output/scratch buffers passed to [`ReferenceOp::run_reference`].
pub struct HostQuantCall<'a> {
    pub shape: CallShape,
    pub inputs_f32: Vec<&'a [f32]>,
    pub inputs_bytes: Vec<&'a [u8]>,
    pub outputs_f32: Vec<&'a mut [f32]>,
    pub outputs_bytes: Vec<&'a mut [u8]>,
    pub scratch: &'a mut [u8],
}

/// Pure-Rust deterministic scalar reference operator registered in `tensvode-quant-ops` (§4.2).
pub trait ReferenceOp: Send + Sync {
    fn id(&self) -> OpId;
    fn infer(&self, inputs: &[QuantPortSpec], attrs: &OpAttrs) -> CoreResult<QuantOutputSpec>;
    fn scratch_bytes(&self, call: &CallShape) -> CoreResult<u64>;
    fn run_reference(
        &self,
        call: &mut HostQuantCall<'_>,
        cancel: &CancelToken,
    ) -> CoreResult<OpRunStats>;
}

impl std::fmt::Debug for dyn ReferenceOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ReferenceOp({})", self.id().as_str())
    }
}

/// Canonical 64-entry `.v1` quantization operator catalog (`Q08`, §5.1).
#[derive(Clone, Default)]
pub struct OpCatalog {
    ops: BTreeMap<OpId, Arc<dyn ReferenceOp>>,
}

impl OpCatalog {
    /// Creates an empty [`OpCatalog`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Constructs the canonical built-in catalog registering ALL 64 `.v1` entries from [`ALL_OP_IDS`].
    #[must_use]
    pub fn builtin() -> Self {
        let mut catalog = Self::new();
        for op_id in ALL_OP_IDS {
            let _ = catalog.register(Arc::new(BuiltinReferenceOp::new(op_id)));
        }
        catalog
    }

    /// Registers a [`ReferenceOp`], strictly rejecting duplicate [`OpId`] entries with
    /// [`QuantErrorCode::UnknownFormat`] (exit 50).
    pub fn register(&mut self, op: Arc<dyn ReferenceOp>) -> CoreResult<()> {
        let id = op.id();
        if self.ops.contains_key(&id) {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "OpCatalog::register",
                format!("duplicate quant operator registration `{}`", id.as_str()),
            ));
        }
        self.ops.insert(id, op);
        Ok(())
    }

    /// Replaces or registers an operator handler, enabling higher-layer owner crates
    /// (`quant-planner`, `quant-lowering`, `quant-calibration`, `quant-recovery`, `quant-bench`,
    /// `engine-builder`) to bind concrete handlers for cross-crate `.v1` ops (`A1-C1`).
    pub fn register_or_replace(
        &mut self,
        op: Arc<dyn ReferenceOp>,
    ) -> Option<Arc<dyn ReferenceOp>> {
        self.ops.insert(op.id(), op)
    }

    /// Looks up a registered operator by [`OpId`].
    pub fn get(&self, id: OpId) -> CoreResult<&Arc<dyn ReferenceOp>> {
        self.ops.get(&id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "OpCatalog::get",
                format!("unregistered quant operator `{}`", id.as_str()),
            )
        })
    }

    /// Resolves a registered operator by canonical `.v1` wire name (e.g. `"linear.gemm.v1"`).
    pub fn resolve_by_name(&self, name: &str) -> CoreResult<&Arc<dyn ReferenceOp>> {
        let id = OpId::parse(name)?;
        self.get(id)
    }

    /// Returns static registry metadata for a registered [`OpId`].
    pub fn meta(&self, id: OpId) -> CoreResult<OpRegistryMeta> {
        let _ = self.get(id)?;
        Ok(id.meta())
    }

    /// Number of currently registered operators.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Returns `true` when zero operators are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Returns all registered [`OpId`]s in deterministic canonical order.
    #[must_use]
    pub fn registered_ids(&self) -> Vec<OpId> {
        self.ops.keys().copied().collect()
    }

    /// Verifies that every single one of the 64 [`ALL_OP_IDS`] entries is registered.
    pub fn validate_complete(&self) -> CoreResult<()> {
        for op_id in ALL_OP_IDS {
            let handler = self.get(op_id)?;
            if handler.id() != op_id {
                return Err(CoreError::quant(
                    QuantErrorCode::UnknownFormat,
                    "OpCatalog::validate_complete",
                    format!(
                        "operator identity mismatch: key {:?} bound to handler {:?}",
                        op_id,
                        handler.id()
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Runs shape/domain inference for a registered operator.
    pub fn infer(
        &self,
        id: OpId,
        inputs: &[QuantPortSpec],
        attrs: &OpAttrs,
    ) -> CoreResult<QuantOutputSpec> {
        self.get(id)?.infer(inputs, attrs)
    }

    /// Computes required scratch bytes for a registered operator call.
    pub fn scratch_bytes(&self, id: OpId, call: &CallShape) -> CoreResult<u64> {
        self.get(id)?.scratch_bytes(call)
    }

    /// Executes a registered reference operator after checking cancellation, shape inference,
    /// and scratch bounds strictly BEFORE mutating any output buffer.
    pub fn execute(
        &self,
        id: OpId,
        call: &mut HostQuantCall<'_>,
        cancel: &CancelToken,
    ) -> CoreResult<OpRunStats> {
        let op = self.get(id)?;
        cancel.check(id.as_str())?;
        let _ = op.infer(&call.shape.inputs, &call.shape.attrs)?;
        let req_scratch = op.scratch_bytes(&call.shape)?;
        if let Some(limit) = call.shape.max_scratch_bytes
            && req_scratch > limit
        {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                id.as_str(),
                format!("required scratch {req_scratch} B exceeds ceiling {limit} B"),
            ));
        }
        if (call.scratch.len() as u64) < req_scratch {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                id.as_str(),
                format!(
                    "provided scratch {} B < required {req_scratch} B",
                    call.scratch.len()
                ),
            ));
        }
        cancel.check(id.as_str())?;
        op.run_reference(call, cancel)
    }

    /// Resolves a versioned quantization op name strictly fail-closed: unknown names return `Err` (X01).
    pub fn resolve_op_name_strict(&self, op_name: &str) -> CoreResult<OpId> {
        for &op_id in &ALL_OP_IDS {
            if op_id.as_str() == op_name {
                let _ = self.get(op_id)?;
                return Ok(op_id);
            }
        }
        Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "OpCatalog::resolve_op_name_strict",
            format!("unknown quantization operator `{op_name}`"),
        ))
    }

    /// Exports the full 68-entry Quant-68 coverage report separating reference/compat entries from
    /// native hardware kernels (X01).
    #[must_use]
    pub fn export_quant68_coverage(&self) -> Vec<QuantCoverageRow> {
        ALL_OP_IDS
            .iter()
            .enumerate()
            .map(|(idx, &op_id)| {
                let meta = op_id.meta();
                let registered = self.ops.contains_key(&op_id);
                let compat_only = matches!(
                    op_id,
                    OpId::FormatResolveV1
                        | OpId::PackageSealV1
                        | OpId::PackageVerifyV1
                        | OpId::PackageStreamVerifyV1
                );
                QuantCoverageRow {
                    seq: idx + 1,
                    op_id_name: format!("{op_id:?}"),
                    versioned_op_name: meta.name.to_string(),
                    owner_crate: meta.owner_crate.to_string(),
                    acceptance: format!("{:?}", meta.acceptance),
                    primary_ticket: meta.primary_ticket.to_string(),
                    compat_only,
                    native_hardware_ready: registered && !compat_only,
                    registered_in_catalog: registered,
                }
            })
            .collect()
    }
}

/// One row of the 68-entry Quant-68 operator coverage table (X01).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantCoverageRow {
    pub seq: usize,
    pub op_id_name: String,
    pub versioned_op_name: String,
    pub owner_crate: String,
    pub acceptance: String,
    pub primary_ticket: String,
    pub compat_only: bool,
    pub native_hardware_ready: bool,
    pub registered_in_catalog: bool,
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod x01_tests {
    use super::*;

    #[test]
    fn x01_quant68_coverage_complete_and_unknown_op_rejected() {
        let catalog = OpCatalog::builtin();
        catalog.validate_complete().unwrap();
        let rows = catalog.export_quant68_coverage();
        assert_eq!(rows.len(), 68);
        assert!(rows.iter().all(|r| r.registered_in_catalog));
        assert!(rows.iter().any(|r| r.compat_only));
        assert!(rows.iter().any(|r| r.native_hardware_ready));
        assert_eq!(
            catalog.resolve_op_name_strict("format.resolve.v1").unwrap(),
            OpId::FormatResolveV1
        );
        assert!(
            catalog
                .resolve_op_name_strict("quant.nonexistent.v99")
                .is_err()
        );
    }
}

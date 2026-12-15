//! `tensvode-autodiff-tape` — Reverse-mode Wengert tape recording values, shapes, and VJP closures.

pub mod compose_tape;
pub mod param_alias;
pub use compose_tape::{
    ComposeTapeCheckpoint, SharedAliasGradAccumulator, gated_writeback_fwd_bwd,
    ranking_loss_and_grad, scaled_dot_attention_fwd_bwd,
};
pub use param_alias::{
    AliasAwareGradCollector, CanonicalGradUpdate, FrozenParamFingerprint, ParamAliasTable,
    ParamBindingEntry, ParamOwnership, linear_projection_fwd_bwd,
};

use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VarId(pub usize);

#[derive(Clone, Debug)]
pub enum TapeOp {
    Leaf,
    Add {
        a: VarId,
        b: VarId,
    },
    Mul {
        a: VarId,
        b: VarId,
    },
    Scale {
        a: VarId,
        factor: f64,
    },
    MatMul {
        a: VarId,
        b: VarId,
        m: usize,
        k: usize,
        n: usize,
    },
    RmsNorm {
        x: VarId,
        w: VarId,
        eps: f64,
        hidden: usize,
    },
    SwiGlu {
        gate: VarId,
        up: VarId,
    },
    LinearRecurrentScan {
        h0: VarId,
        u: VarId,
        decay: VarId,
        seq_len: usize,
        dim: usize,
    },
    MeanCrossEntropy {
        logits: VarId,
        targets: Vec<Option<usize>>,
        vocab: usize,
        inv_global_denom: f64,
    },
    SumAll {
        a: VarId,
    },
}

#[derive(Clone, Debug)]
pub struct TapeNode {
    pub values: Vec<f64>,
    pub requires_grad: bool,
    pub op: TapeOp,
}

#[derive(Clone, Debug, Default)]
pub struct AutodiffTape {
    nodes: Vec<TapeNode>,
}

impl AutodiffTape {
    #[must_use]
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn leaf(&mut self, values: Vec<f64>, requires_grad: bool) -> VarId {
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            values,
            requires_grad,
            op: TapeOp::Leaf,
        });
        id
    }

    pub fn push_node(&mut self, values: Vec<f64>, requires_grad: bool, op: TapeOp) -> VarId {
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            values,
            requires_grad,
            op,
        });
        id
    }

    pub fn node(&self, id: VarId) -> CoreResult<&TapeNode> {
        self.nodes.get(id.0).ok_or(CoreError::InvalidLayout(
            "VarId out of bounds in AutodiffTape",
        ))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[must_use]
    pub fn nodes(&self) -> &[TapeNode] {
        &self.nodes
    }
}

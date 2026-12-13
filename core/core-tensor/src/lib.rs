//! `tensvode-core-tensor` — Device-independent tensor metadata views, inplace version tracking,
//! and unified representation of dense, block-quantized, and ragged layouts.

use tensvode_core_dtype::{DType, QuantFormat};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_shape::{DenseViewSpec, RaggedBatchDesc, Shape, Strides};
use tensvode_core_types::AllocationId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessMode {
    ReadOnly,
    ExclusiveWrite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantBlockViewSpec {
    pub shape: Shape,
    pub format: QuantFormat,
    pub base_byte_offset: usize,
    pub byte_len: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorLayout {
    StridedDense(DenseViewSpec),
    BlockQuantized(QuantBlockViewSpec),
    RaggedPacked {
        ragged: RaggedBatchDesc,
        hidden_dim: usize,
    },
}

/// Device-agnostic tensor view tracking backing allocation identity, layout, and inplace version.
///
/// # Examples
/// ```
/// use tensvode_core_dtype::DType;
/// use tensvode_core_shape::{Shape, Strides};
/// use tensvode_core_tensor::{AccessMode, TensorView};
/// use tensvode_core_types::AllocationId;
///
/// let shape = Shape::new(&[2, 3]).unwrap();
/// let strides = shape.contiguous_strides().unwrap();
/// let mut view = TensorView::new_dense(
///     AllocationId(1),
///     DType::FP32,
///     shape,
///     strides,
///     0,
///     24,
///     AccessMode::ExclusiveWrite,
/// ).unwrap();
/// assert_eq!(view.version(), 0);
/// view.record_inplace_mutation().unwrap();
/// assert_eq!(view.version(), 1);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorView {
    allocation: AllocationId,
    dtype: DType,
    layout: TensorLayout,
    access: AccessMode,
    version: u64,
}

impl TensorView {
    pub fn new_dense(
        allocation: AllocationId,
        dtype: DType,
        shape: Shape,
        strides: Strides,
        base_byte_offset: usize,
        backing_bytes: usize,
        access: AccessMode,
    ) -> CoreResult<Self> {
        let writable = access == AccessMode::ExclusiveWrite;
        let spec = DenseViewSpec::validate(
            shape,
            strides,
            base_byte_offset,
            dtype.element_bytes(),
            dtype.natural_align(),
            backing_bytes,
            writable,
        )?;
        Ok(Self {
            allocation,
            dtype,
            layout: TensorLayout::StridedDense(spec),
            access,
            version: 0,
        })
    }

    pub fn new_quantized(
        allocation: AllocationId,
        shape: Shape,
        format: QuantFormat,
        base_byte_offset: usize,
        backing_bytes: usize,
    ) -> CoreResult<Self> {
        let numel = shape
            .checked_numel()
            .ok_or(CoreError::InvalidLayout("quantized shape numel overflow"))?;
        if base_byte_offset % 4 != 0 || base_byte_offset > backing_bytes {
            return Err(CoreError::InvalidLayout(
                "quantized base offset misaligned or out of bounds",
            ));
        }
        let avail = backing_bytes - base_byte_offset;
        if !format.validate_block_storage(numel, 0, avail) {
            return Err(CoreError::InvalidLayout(
                "quantized block storage validation failed",
            ));
        }
        let byte_len = (numel / format.elements_per_block()) * format.bytes_per_block();
        Ok(Self {
            allocation,
            dtype: DType::INT8,
            layout: TensorLayout::BlockQuantized(QuantBlockViewSpec {
                shape,
                format,
                base_byte_offset,
                byte_len,
            }),
            access: AccessMode::ReadOnly,
            version: 0,
        })
    }

    pub fn record_inplace_mutation(&mut self) -> CoreResult<u64> {
        if self.access != AccessMode::ExclusiveWrite {
            return Err(CoreError::InvalidLayout(
                "cannot mutate read-only tensor view in place",
            ));
        }
        self.version = self.version.saturating_add(1);
        Ok(self.version)
    }

    #[must_use]
    pub const fn allocation(&self) -> AllocationId {
        self.allocation
    }

    #[must_use]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    #[must_use]
    pub const fn layout(&self) -> &TensorLayout {
        &self.layout
    }

    #[must_use]
    pub const fn access(&self) -> AccessMode {
        self.access
    }

    #[must_use]
    pub const fn version(&self) -> u64 {
        self.version
    }
}

//! `tensvode-backend-buffer` — Aligned host/device buffer handles, sealed-immutable zero-copy guard, and borrow tracking.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{AllocationId, ByteSize, DeviceId, IsolationDomainId};

/// Origin mutability classification (`bytesNoCopy` / zero-copy strictly restricted to OS-sealed immutable objects).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackingMutability {
    MutableExternalOrManaged,
    OsSealedImmutable,
}

#[derive(Debug)]
struct BorrowTracker {
    readers: AtomicU32,
    writer: AtomicU32,
    graph_pins: AtomicU32,
}

/// Managed byte buffer tracking allocation identity, domain ownership, sealed immutability, and host/graph borrows.
#[derive(Debug)]
pub struct ManagedBuffer {
    id: AllocationId,
    device: DeviceId,
    generation: u32,
    domain: IsolationDomainId,
    immutable_sealed: bool,
    storage: Vec<u8>,
    borrows: Arc<BorrowTracker>,
}

impl ManagedBuffer {
    #[must_use]
    pub fn allocate_zeroed(
        id: AllocationId,
        device: DeviceId,
        generation: u32,
        domain: IsolationDomainId,
        size: ByteSize,
    ) -> Self {
        Self {
            id,
            device,
            generation,
            domain,
            immutable_sealed: false,
            storage: vec![0_u8; size.0],
            borrows: Arc::new(BorrowTracker {
                readers: AtomicU32::new(0),
                writer: AtomicU32::new(0),
                graph_pins: AtomicU32::new(0),
            }),
        }
    }

    /// Constructs a read-only zero-copy buffer ONLY when `mutability == BackingMutability::OsSealedImmutable`.
    pub fn from_immutable_sealed(
        id: AllocationId,
        device: DeviceId,
        generation: u32,
        domain: IsolationDomainId,
        sealed_bytes: Vec<u8>,
        mutability: BackingMutability,
    ) -> CoreResult<Self> {
        if mutability != BackingMutability::OsSealedImmutable {
            return Err(CoreError::InvalidLayout(
                "zero-copy immutable buffer requires proven OsSealedImmutable backing",
            ));
        }
        Ok(Self {
            id,
            device,
            generation,
            domain,
            immutable_sealed: true,
            storage: sealed_bytes,
            borrows: Arc::new(BorrowTracker {
                readers: AtomicU32::new(0),
                writer: AtomicU32::new(0),
                graph_pins: AtomicU32::new(0),
            }),
        })
    }

    #[must_use]
    pub const fn id(&self) -> AllocationId {
        self.id
    }

    #[must_use]
    pub const fn device(&self) -> DeviceId {
        self.device
    }

    #[must_use]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    #[must_use]
    pub const fn domain(&self) -> IsolationDomainId {
        self.domain
    }

    #[must_use]
    pub const fn is_immutable_sealed(&self) -> bool {
        self.immutable_sealed
    }

    pub fn set_domain(&mut self, domain: IsolationDomainId) {
        self.domain = domain;
    }

    #[must_use]
    pub fn byte_len(&self) -> ByteSize {
        ByteSize(self.storage.len())
    }

    pub fn zeroize_host_bytes(&mut self) {
        if !self.immutable_sealed {
            self.storage.fill(0);
        }
    }

    pub fn try_borrow_read(&self) -> CoreResult<BufferReadGuard<'_>> {
        if self.borrows.writer.load(Ordering::Acquire) != 0 {
            return Err(CoreError::InvalidLayout(
                "cannot acquire read borrow while writer active",
            ));
        }
        self.borrows.readers.fetch_add(1, Ordering::AcqRel);
        if self.borrows.writer.load(Ordering::Acquire) != 0 {
            self.borrows.readers.fetch_sub(1, Ordering::AcqRel);
            return Err(CoreError::InvalidLayout("concurrent writer race detected"));
        }
        Ok(BufferReadGuard { buf: self })
    }

    pub fn try_borrow_write(&mut self) -> CoreResult<BufferWriteGuard<'_>> {
        if self.immutable_sealed {
            return Err(CoreError::InvalidLayout(
                "cannot acquire mutable write borrow on OsSealedImmutable buffer",
            ));
        }
        if self
            .borrows
            .writer
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(CoreError::InvalidLayout(
                "buffer already exclusively borrowed for write",
            ));
        }
        if self.borrows.readers.load(Ordering::Acquire) != 0 {
            self.borrows.writer.store(0, Ordering::Release);
            return Err(CoreError::InvalidLayout(
                "cannot borrow for write while readers active",
            ));
        }
        Ok(BufferWriteGuard { buf: self })
    }

    pub fn add_graph_pin(&self) {
        self.borrows.graph_pins.fetch_add(1, Ordering::AcqRel);
    }

    pub fn remove_graph_pin(&self) {
        self.borrows.graph_pins.fetch_sub(1, Ordering::AcqRel);
    }

    #[must_use]
    pub fn has_active_host_or_graph_borrows(&self) -> bool {
        self.borrows.readers.load(Ordering::Acquire) != 0
            || self.borrows.writer.load(Ordering::Acquire) != 0
            || self.borrows.graph_pins.load(Ordering::Acquire) != 0
    }
}

pub struct BufferReadGuard<'a> {
    buf: &'a ManagedBuffer,
}

impl BufferReadGuard<'_> {
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf.storage
    }
}

impl Drop for BufferReadGuard<'_> {
    fn drop(&mut self) {
        self.buf.borrows.readers.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct BufferWriteGuard<'a> {
    buf: &'a mut ManagedBuffer,
}

impl BufferWriteGuard<'_> {
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.buf.storage
    }
}

impl Drop for BufferWriteGuard<'_> {
    fn drop(&mut self) {
        self.buf.borrows.writer.store(0, Ordering::Release);
    }
}

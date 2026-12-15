//! Demand-paged virtual sparse KV tile pool for `1M` (`1,048,576`) context baseline on Apple
//! Silicon (`Metal 4` sparse tile backing on M3+/macOS 26+ with demand-allocated shared-page
//! fallback on M1/M2 and non-Metal hosts).

use tensvode_core_error::{CoreError, CoreResult};

use crate::metal_apple_plan::{APPLE_PLAN_CONTEXT_BASELINE_1M, AppleHardwareCapabilities};

/// Backing mode selected for the virtual KV tile pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseKvBackingMode {
    /// Metal 4 demand-mapped virtual sparse tiles (`Apple9+` + `Metal 4`).
    Metal4SparseVirtual,
    /// Demand-allocated shared unified-memory pages (M1/M2 Metal fallback).
    DynamicSharedPages,
    /// Host memory tile pool (non-Metal builds / unit tests).
    HostPageFallback,
}

/// Configuration for [`MetalSparseVirtualKvPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseKvPoolConfig {
    /// Maximum virtual context length supported (defaults to `1,048,576` = 1M baseline).
    pub virtual_max_tokens: usize,
    /// Number of tokens per virtual KV tile (power of 2, e.g. 64 or 128).
    pub tile_tokens: usize,
    /// Bytes stored per token across K+V for one layer/group.
    pub bytes_per_token: usize,
    /// Hard physical memory cap for committed tiles (bytes).
    pub physical_budget_bytes: u64,
}

impl SparseKvPoolConfig {
    #[must_use]
    pub const fn for_1m_baseline(bytes_per_token: usize, physical_budget_bytes: u64) -> Self {
        Self {
            virtual_max_tokens: APPLE_PLAN_CONTEXT_BASELINE_1M,
            tile_tokens: 64,
            bytes_per_token,
            physical_budget_bytes,
        }
    }

    #[must_use]
    pub const fn tile_bytes(&self) -> usize {
        self.tile_tokens.saturating_mul(self.bytes_per_token)
    }

    #[must_use]
    pub const fn total_virtual_tiles(&self) -> usize {
        if self.tile_tokens == 0 {
            0
        } else {
            self.virtual_max_tokens.div_ceil(self.tile_tokens)
        }
    }
}

struct PhysicalKvTile {
    data: Vec<u8>,
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    metal_buf:
        Option<objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>>>,
}

impl Drop for PhysicalKvTile {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        self.data.fill(0);
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        if let Some(ref b) = self.metal_buf {
            use objc2_metal::MTLBuffer as _;
            let len = b.length();
            if len > 0 {
                // SAFETY: `metal_buf` is StorageModeShared and owned exclusively by this tile.
                unsafe {
                    core::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, len);
                }
            }
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Demand-paged virtual KV cache pool spanning up to `1M` virtual tokens while only committing
/// physical unified-memory pages for touched token ranges (with instant rollback eviction).
pub struct MetalSparseVirtualKvPool {
    config: SparseKvPoolConfig,
    backing_mode: SparseKvBackingMode,
    /// Maps `virtual_tile_idx -> Some(physical_tile_idx)` when committed.
    page_table: Vec<Option<usize>>,
    /// Free list of reusable zeroed physical tile indices.
    free_tiles: Vec<usize>,
    /// Committed physical tiles.
    tiles: Vec<PhysicalKvTile>,
    active_tokens: usize,
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    metal_device:
        Option<objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>>>,
}

impl MetalSparseVirtualKvPool {
    /// Creates a demand-paged virtual KV pool with zero upfront physical KV tile allocation.
    pub fn new(config: SparseKvPoolConfig, hw: &AppleHardwareCapabilities) -> CoreResult<Self> {
        if config.tile_tokens == 0 || config.bytes_per_token == 0 || config.virtual_max_tokens == 0
        {
            return Err(CoreError::InvalidLayout(
                "SparseKvPoolConfig dimensions must be non-zero",
            ));
        }
        let backing_mode = if hw.supports_sparse_virtual_kv {
            SparseKvBackingMode::Metal4SparseVirtual
        } else if hw.has_unified_memory {
            SparseKvBackingMode::DynamicSharedPages
        } else {
            SparseKvBackingMode::HostPageFallback
        };
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        let metal_device = if backing_mode != SparseKvBackingMode::HostPageFallback {
            objc2_metal::MTLCreateSystemDefaultDevice()
        } else {
            None
        };
        let total_tiles = config.total_virtual_tiles();
        Ok(Self {
            config,
            backing_mode,
            page_table: vec![None; total_tiles],
            free_tiles: Vec::new(),
            tiles: Vec::new(),
            active_tokens: 0,
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            metal_device,
        })
    }

    #[must_use]
    pub const fn backing_mode(&self) -> SparseKvBackingMode {
        self.backing_mode
    }

    #[must_use]
    pub const fn active_tokens(&self) -> usize {
        self.active_tokens
    }

    #[must_use]
    pub const fn virtual_capacity_bytes(&self) -> u64 {
        (self.config.virtual_max_tokens as u64).saturating_mul(self.config.bytes_per_token as u64)
    }

    #[must_use]
    pub fn physical_bytes_committed(&self) -> u64 {
        let live_tiles = self.tiles.len().saturating_sub(self.free_tiles.len());
        (live_tiles as u64).saturating_mul(self.config.tile_bytes() as u64)
    }

    #[must_use]
    pub fn committed_tile_count(&self) -> usize {
        self.tiles.len().saturating_sub(self.free_tiles.len())
    }

    /// Commits physical tiles covering `[start_token, end_token)` on demand, enforcing the
    /// configured unified-memory physical budget.
    pub fn ensure_committed_range(
        &mut self,
        start_token: usize,
        end_token: usize,
    ) -> CoreResult<usize> {
        if end_token > self.config.virtual_max_tokens {
            return Err(CoreError::InvalidLayout(
                "KV token range exceeds configured virtual_max_tokens ceiling",
            ));
        }
        if start_token >= end_token {
            return Ok(0);
        }
        let first_tile = start_token / self.config.tile_tokens;
        let last_tile = (end_token - 1) / self.config.tile_tokens;
        let tile_bytes = self.config.tile_bytes();
        let mut newly_committed = 0_usize;

        for vtile in first_tile..=last_tile {
            if self.page_table[vtile].is_some() {
                continue;
            }
            let next_phys_bytes = self
                .physical_bytes_committed()
                .saturating_add(tile_bytes as u64);
            if next_phys_bytes > self.config.physical_budget_bytes {
                return Err(CoreError::ResourceExhausted(
                    "MetalSparseVirtualKvPool exceeded physical_budget_bytes",
                ));
            }
            let phys_idx = if let Some(reused) = self.free_tiles.pop() {
                reused
            } else {
                let tile = self.alloc_physical_tile(tile_bytes)?;
                self.tiles.push(tile);
                self.tiles.len() - 1
            };
            self.page_table[vtile] = Some(phys_idx);
            newly_committed += 1;
        }
        if end_token > self.active_tokens {
            self.active_tokens = end_token;
        }
        Ok(newly_committed)
    }

    /// Rewinds active KV length (e.g., after lossless speculative rejection) and immediately
    /// zeroizes + recycles any tail virtual tiles strictly past `new_len`.
    pub fn rollback_to(&mut self, new_len: usize) -> usize {
        if new_len >= self.active_tokens {
            return 0;
        }
        let keep_tiles = if new_len == 0 {
            0
        } else {
            new_len.div_ceil(self.config.tile_tokens)
        };
        let old_tiles = self.active_tokens.div_ceil(self.config.tile_tokens);
        let mut released = 0_usize;
        for vtile in keep_tiles..old_tiles.min(self.page_table.len()) {
            if let Some(phys_idx) = self.page_table[vtile].take() {
                self.zero_physical_tile(phys_idx);
                self.free_tiles.push(phys_idx);
                released += 1;
            }
        }
        self.active_tokens = new_len;
        released
    }

    /// Writes `payload` for a single `token_pos` into its mapped physical tile.
    #[allow(unsafe_code)]
    pub fn write_token_bytes(&mut self, token_pos: usize, payload: &[u8]) -> CoreResult<()> {
        if payload.len() != self.config.bytes_per_token {
            return Err(CoreError::InvalidLayout(
                "write_token_bytes payload length mismatch",
            ));
        }
        self.ensure_committed_range(token_pos, token_pos + 1)?;
        let vtile = token_pos / self.config.tile_tokens;
        let offset = (token_pos % self.config.tile_tokens) * self.config.bytes_per_token;
        let phys_idx = self.page_table[vtile].ok_or(CoreError::InvalidLayout(
            "virtual KV tile unexpectedly unmapped",
        ))?;
        self.tiles[phys_idx].data[offset..offset + payload.len()].copy_from_slice(payload);
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        if let Some(ref b) = self.tiles[phys_idx].metal_buf {
            use objc2_metal::MTLBuffer as _;
            // SAFETY: `offset + payload.len() <= tile_bytes == b.length()`, StorageModeShared.
            unsafe {
                let dst = b.contents().as_ptr().cast::<u8>().add(offset);
                core::ptr::copy_nonoverlapping(payload.as_ptr(), dst, payload.len());
            }
        }
        Ok(())
    }

    /// Reads the stored KV bytes for `token_pos` if mapped.
    #[must_use]
    pub fn read_token_bytes(&self, token_pos: usize) -> Option<&[u8]> {
        if token_pos >= self.active_tokens {
            return None;
        }
        let vtile = token_pos / self.config.tile_tokens;
        let phys_idx = (*self.page_table.get(vtile)?)?;
        let offset = (token_pos % self.config.tile_tokens) * self.config.bytes_per_token;
        let end = offset + self.config.bytes_per_token;
        self.tiles.get(phys_idx)?.data.get(offset..end)
    }

    fn alloc_physical_tile(&self, tile_bytes: usize) -> CoreResult<PhysicalKvTile> {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        let metal_buf = if let Some(ref dev) = self.metal_device {
            use objc2_metal::{MTLDevice as _, MTLResourceOptions};
            let b = dev
                .newBufferWithLength_options(tile_bytes, MTLResourceOptions::StorageModeShared)
                .ok_or(CoreError::ResourceExhausted(
                    "Metal MTLDevice::newBufferWithLength failed for sparse KV tile",
                ))?;
            Some(b)
        } else {
            None
        };
        Ok(PhysicalKvTile {
            data: vec![0_u8; tile_bytes],
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            metal_buf,
        })
    }

    #[allow(unsafe_code)]
    fn zero_physical_tile(&mut self, phys_idx: usize) {
        if let Some(tile) = self.tiles.get_mut(phys_idx) {
            tile.data.fill(0);
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            if let Some(ref b) = tile.metal_buf {
                use objc2_metal::MTLBuffer as _;
                let len = b.length();
                if len > 0 {
                    // SAFETY: StorageModeShared buffer owned exclusively by this tile.
                    unsafe {
                        core::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, len);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::metal_apple_plan::AppleSiliconGpuTier;

    #[test]
    fn virtual_1m_sparse_pool_commits_on_demand_and_rolls_back_cleanly() {
        let hw = AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Apple10M5Plus, 64, true);
        let cfg = SparseKvPoolConfig::for_1m_baseline(1024, 64 * 1024 * 1024);
        let mut pool = MetalSparseVirtualKvPool::new(cfg, &hw).unwrap();
        assert_eq!(
            pool.backing_mode(),
            SparseKvBackingMode::Metal4SparseVirtual
        );
        assert_eq!(pool.physical_bytes_committed(), 0);
        assert_eq!(pool.virtual_capacity_bytes(), 1_048_576_u64 * 1024);

        // Commit 200 tokens -> ceil(200/64) = 4 tiles = 256 KiB physical instead of 1 GiB virtual!
        let added = pool.ensure_committed_range(0, 200).unwrap();
        assert_eq!(added, 4);
        assert_eq!(pool.committed_tile_count(), 4);
        assert_eq!(pool.physical_bytes_committed(), 4 * 64 * 1024);

        let payload = vec![0x5A_u8; 1024];
        pool.write_token_bytes(199, &payload).unwrap();
        assert_eq!(pool.read_token_bytes(199), Some(payload.as_slice()));

        // Speculative rollback to 64 tokens releases tiles 1, 2, 3 immediately
        let released = pool.rollback_to(64);
        assert_eq!(released, 3);
        assert_eq!(pool.committed_tile_count(), 1);
        assert!(pool.read_token_bytes(199).is_none());
    }
}

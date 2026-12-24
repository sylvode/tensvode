//! AMD ROCm `Inkling-2` TVQPACK v5 causal executor (`RocmInkling2CausalResident`) supporting:
//! - [`DeviceExecutionMode::Resident`]: all layers resident in VRAM (or coherent UMA host-mapped
//!   zero-copy on `StrixHaloGfx1151`), pre-rejecting oversized models fail-closed before OOM.
//! - [`DeviceExecutionMode::Streamed`]: host-pinned layer slabs + 2-slot double-buffered GPU
//!   staging ring for 16 GiB discrete GPUs (`RX 9070 XT`), recording `streamed_h2d_bytes` and
//!   `dma_event_completions`.
//! - [`DeviceExecutionMode::Hybrid`]: the 6 projection methods (`project_attn_inputs` returning
//!   `(q, k, v, sink, rel, gate)` in exact order, `project_wo`, `project_router`,
//!   `run_moe_v5_situ`, `run_loop_controller`, `project_lm_head`).
//! - Full device causal execution (`step_token_loop1_device`, `prefill_loop1_sequence_device`,
//!   `step_token_full_causal_device`) over [`RocmInkling2DeviceKvState`].

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;
use tensvode_backend_device::{DeviceExecutionMode, ExecutionChannel};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use crate::RocmBackendHandle;
use crate::hip_ffi::{DynamicHipDriver, HIP_HOST_MALLOC_DEFAULT};
use crate::hip_memory::{HipDeviceBuffer, HipHostPinnedBuffer};
use crate::hip_module::{HipKernelLaunchConfig, HipModule};
use crate::hip_queue::{HipEvent, HipStream};
pub use crate::rocm_inkling2_kernels::{
    ROCM_INKLING2_CONTEXT_BASELINE_1M, ROCM_INKLING2_KERNEL_NAMES, ROCM_INKLING2_MODULE_LABEL,
    RocmInkling2CausalStepResult, RocmInkling2GlobalWeightsRef, RocmInkling2LayerRef,
    RocmInkling2LoopCtrlRef, RocmInkling2ModelSpec, build_rocm_inkling2_kernels_source,
    validate_v5_expert_format_geometry,
};
pub use crate::rocm_inkling2_kv::{RocmInkling2DeviceKvState, RocmInkling2KvSnapshot};
use crate::rocm_inkling2_pack::{
    GpuGlobalBackbone, GpuLoopCtrlSlot, GpuLoopLayer, LayerBacking, LayerOffsets,
    VRAM_SAFETY_RESERVE_BYTES, f32_to_bf16_le_bytes, f32_to_le_bytes,
};
use crate::rocm_uma::{RocmUmaBuffer, RocmUmaMappedRange, RocmUmaPlacementMode};

/// GPU-resident, double-buffered layer-streamed, or hybrid projection executor for `Inkling-2`
/// TVQPACK v5 models on AMD ROCm GPUs and unified-memory APUs.
#[cfg(unix)]
#[derive(Debug)]
pub struct RocmInkling2CausalResident {
    pub(crate) backend: RocmBackendHandle,
    pub(crate) driver: Arc<DynamicHipDriver>,
    pub(crate) ordinal: u16,
    pub(crate) spec: RocmInkling2ModelSpec,
    pub(crate) attn_res_block_size: usize,
    pub(crate) router_use_softmax: bool,
    pub(crate) execution_mode: DeviceExecutionMode,
    pub(crate) uma_mode: RocmUmaPlacementMode,
    pub(crate) module: Arc<HipModule>,
    pub(crate) compute_stream: HipStream,
    pub(crate) layer_offsets: Vec<LayerOffsets>,
    pub(crate) layer_backing: LayerBacking,
    pub(crate) loop_layers: Vec<GpuLoopLayer>,
    pub(crate) globals: Option<GpuGlobalBackbone>,
    pub(crate) d_lm_head_bf16: RocmUmaBuffer,
    // Reusable device workspace buffers
    pub(crate) d_cur: HipDeviceBuffer,
    pub(crate) d_inp_sa: HipDeviceBuffer,
    pub(crate) d_prelude_cur: HipDeviceBuffer,
    pub(crate) d_bank_out: HipDeviceBuffer,
    pub(crate) d_blocks_norm: HipDeviceBuffer,
    pub(crate) d_prelude_blocks: HipDeviceBuffer,
    pub(crate) d_bank_norm: HipDeviceBuffer,
    pub(crate) d_mix_out: HipDeviceBuffer,
    pub(crate) d_msgs_4h: HipDeviceBuffer,
    pub(crate) d_gate_in_2h: HipDeviceBuffer,
    pub(crate) d_ctrl_h: HipDeviceBuffer,
    pub(crate) d_ctrl_gain: HipDeviceBuffer,
    pub(crate) d_ctrl_forget: HipDeviceBuffer,
    pub(crate) d_q_inp: HipDeviceBuffer,
    pub(crate) d_k_inp: HipDeviceBuffer,
    pub(crate) d_v_inp: HipDeviceBuffer,
    pub(crate) d_q_norm: HipDeviceBuffer,
    pub(crate) d_k_norm: HipDeviceBuffer,
    pub(crate) d_v_norm: HipDeviceBuffer,
    pub(crate) d_q: HipDeviceBuffer,
    pub(crate) d_k: HipDeviceBuffer,
    pub(crate) d_v: HipDeviceBuffer,
    pub(crate) d_sink: HipDeviceBuffer,
    pub(crate) d_rel: HipDeviceBuffer,
    pub(crate) d_gate: HipDeviceBuffer,
    pub(crate) d_k_dyn: HipDeviceBuffer,
    pub(crate) d_v_dyn: HipDeviceBuffer,
    pub(crate) d_k_conv_out: HipDeviceBuffer,
    pub(crate) d_v_conv_out: HipDeviceBuffer,
    pub(crate) d_attn_out: HipDeviceBuffer,
    pub(crate) d_wo_out: HipDeviceBuffer,
    pub(crate) d_cur_after_attn: HipDeviceBuffer,
    pub(crate) d_ffn_in: HipDeviceBuffer,
    pub(crate) d_ffn_norm: HipDeviceBuffer,
    pub(crate) d_router_logits: HipDeviceBuffer,
    pub(crate) d_exp_ids: HipDeviceBuffer,
    pub(crate) d_exp_weights: HipDeviceBuffer,
    pub(crate) d_moe_mid: HipDeviceBuffer,
    pub(crate) d_moe_out: HipDeviceBuffer,
    pub(crate) d_ffn_out: HipDeviceBuffer,
    pub(crate) d_wb_delta: HipDeviceBuffer,
    pub(crate) d_final_hidden: HipDeviceBuffer,
    pub(crate) d_logits: HipDeviceBuffer,
    // Provenance & telemetry
    pub(crate) resident_vram_bytes: u64,
    pub(crate) host_pinned_bytes: u64,
    pub(crate) streamed_h2d_bytes: u64,
    pub(crate) dma_event_completions: u64,
    pub(crate) local_queue_events: u64,
}

#[cfg(unix)]
impl RocmInkling2CausalResident {
    /// Builds a full `RocmInkling2CausalResident` supporting `Resident`, `Streamed`, or `Hybrid`
    /// execution with strict VRAM capacity admission before allocating layer weights.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn new(
        backend: RocmBackendHandle,
        spec: RocmInkling2ModelSpec,
        execution_mode: DeviceExecutionMode,
        uma_zero_copy: bool,
        globals: Option<RocmInkling2GlobalWeightsRef<'_>>,
        layers: &[RocmInkling2LayerRef<'_>],
        loop_ctrls: &[RocmInkling2LoopCtrlRef<'_>],
        lm_head: &[f32],
    ) -> CoreResult<Self> {
        spec.validate()?;
        if layers.len() != spec.num_hidden_layers {
            return Err(CoreError::InvalidLayout(
                "layers.len() must equal spec.num_hidden_layers",
            ));
        }
        let core_len = spec.loop_end.saturating_sub(spec.loop_start);
        if spec.num_passes > 1 && loop_ctrls.len() != core_len {
            return Err(CoreError::InvalidLayout(
                "loop_ctrls.len() must equal (loop_end - loop_start) when num_passes > 1",
            ));
        }
        if lm_head.len() != spec.vocab_size * spec.hidden_size {
            return Err(CoreError::InvalidLayout("lm_head dimension mismatch"));
        }
        if let Some(ref g) = globals
            && (g.embed_tokens.len() != spec.vocab_size * spec.hidden_size
                || g.embed_norm.len() != spec.hidden_size
                || g.output_res_query.len() != spec.hidden_size
                || g.final_norm.len() != spec.hidden_size
                || g.lm_head.len() != spec.vocab_size * spec.hidden_size)
        {
            return Err(CoreError::InvalidLayout(
                "RocmInkling2GlobalWeightsRef tensor dimension mismatch",
            ));
        }

        backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
        let driver = Arc::clone(backend.live_driver()?);
        let ordinal = backend.device_ordinal();
        let can_map = backend.can_map_host_memory();
        let is_apu = backend.is_integrated_apu();

        let uma_mode = if uma_zero_copy {
            if execution_mode == DeviceExecutionMode::Streamed {
                return Err(CoreError::Config(
                    "uma_zero_copy cannot be combined with DeviceExecutionMode::Streamed",
                ));
            }
            if !is_apu || !can_map || !driver.has_host_get_device_pointer() {
                return Err(CoreError::Unsupported(
                    "uma_zero_copy requested on non-UMA GPU or driver lacking hipHostGetDevicePointer",
                ));
            }
            RocmUmaPlacementMode::ZeroCopyHostMappedCoherent
        } else {
            RocmUmaPlacementMode::ExplicitDeviceCopy
        };

        let attn_res_block_size = layers
            .iter()
            .position(|l| !l.is_swa)
            .map_or(6, |idx| idx + 1)
            .max(1);

        let mut layer_offsets = Vec::with_capacity(layers.len());
        let mut packed_blobs = Vec::with_capacity(layers.len());
        let mut total_layer_bytes = 0_u64;
        let mut max_single_layer_bytes = 0_usize;
        for lr in layers {
            let (offs, blob) = LayerOffsets::pack_layer(&spec, lr)?;
            total_layer_bytes = total_layer_bytes.saturating_add(offs.total_bytes as u64);
            max_single_layer_bytes = max_single_layer_bytes.max(offs.total_bytes);
            layer_offsets.push(offs);
            packed_blobs.push(blob);
        }

        let lm_head_bytes = (lm_head.len() * 2) as u64;
        let globals_bytes = globals.as_ref().map_or(0_u64, |g| {
            (g.embed_tokens.len() * 2
                + (g.embed_norm.len() + g.output_res_query.len() + g.final_norm.len()) * 4)
                as u64
        });
        let workspace_est_bytes = ((spec.vocab_size + 64 * spec.hidden_size) * 4) as u64;

        // Fail-closed VRAM capacity admission check before allocating slabs on device.
        let (free_vram, _total_vram) = driver.mem_info(ordinal)?;
        let required_vram = match execution_mode {
            DeviceExecutionMode::Resident | DeviceExecutionMode::Hybrid => total_layer_bytes
                .saturating_add(lm_head_bytes)
                .saturating_add(globals_bytes)
                .saturating_add(workspace_est_bytes),
            DeviceExecutionMode::Streamed => (2 * max_single_layer_bytes as u64)
                .saturating_add(lm_head_bytes)
                .saturating_add(globals_bytes)
                .saturating_add(workspace_est_bytes),
        };
        let allocatable = free_vram.saturating_sub(VRAM_SAFETY_RESERVE_BYTES.min(free_vram / 8));
        if required_vram > allocatable {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "RocmInkling2CausalResident::new",
                format!(
                    "mode `{}` requires {} B VRAM, exceeding allocatable {} B (free={} B) on ordinal {}",
                    execution_mode.as_str(),
                    required_vram,
                    allocatable,
                    free_vram,
                    ordinal
                ),
            ));
        }

        let src = build_rocm_inkling2_kernels_source();
        let module = backend.get_or_load_module(
            ROCM_INKLING2_MODULE_LABEL,
            &src,
            ROCM_INKLING2_KERNEL_NAMES,
        )?;
        let compute_stream = HipStream::new(Arc::clone(&driver), ordinal)?;

        let mut resident_vram_bytes = 0_u64;
        let mut host_pinned_bytes = 0_u64;

        let layer_backing = match execution_mode {
            DeviceExecutionMode::Resident | DeviceExecutionMode::Hybrid => {
                let mut bufs = Vec::with_capacity(packed_blobs.len());
                for blob in &packed_blobs {
                    let b = RocmUmaBuffer::from_payload(
                        Arc::clone(&driver),
                        ordinal,
                        uma_mode,
                        can_map,
                        blob,
                    )?;
                    if uma_mode == RocmUmaPlacementMode::ZeroCopyHostMappedCoherent {
                        host_pinned_bytes += blob.len() as u64;
                    } else {
                        resident_vram_bytes += blob.len() as u64;
                    }
                    bufs.push(b);
                }
                LayerBacking::Resident(bufs)
            }
            DeviceExecutionMode::Streamed => {
                let mut host_slabs = Vec::with_capacity(packed_blobs.len());
                for blob in &packed_blobs {
                    let hb = HipHostPinnedBuffer::from_bytes(
                        Arc::clone(&driver),
                        ordinal,
                        blob,
                        HIP_HOST_MALLOC_DEFAULT,
                    )?;
                    host_pinned_bytes += blob.len() as u64;
                    host_slabs.push(hb);
                }
                let s0 = HipDeviceBuffer::alloc(
                    Arc::clone(&driver),
                    ordinal,
                    max_single_layer_bytes.max(256),
                )?;
                let s1 = HipDeviceBuffer::alloc(
                    Arc::clone(&driver),
                    ordinal,
                    max_single_layer_bytes.max(256),
                )?;
                resident_vram_bytes += 2 * (max_single_layer_bytes.max(256) as u64);
                let dma_stream = HipStream::new(Arc::clone(&driver), ordinal)?;
                LayerBacking::Streamed {
                    host_slabs,
                    staging_ring: [s0, s1],
                    dma_stream,
                    ring_parity: 0,
                    cached_ring_layer: [None, None],
                }
            }
        };
        drop(packed_blobs);

        let mut max_rank = spec.gate_rank.max(1);
        let mut loop_layers = Vec::with_capacity(loop_ctrls.len());
        for lc in loop_ctrls {
            if lc.msg_query.len() != 4 * spec.hidden_size {
                return Err(CoreError::InvalidLayout("loop msg_query length != 4*h"));
            }
            let d_msg_query = RocmUmaBuffer::from_payload(
                Arc::clone(&driver),
                ordinal,
                uma_mode,
                can_map,
                &f32_to_le_bytes(lc.msg_query),
            )?;
            let mut slots_vec = Vec::with_capacity(4);
            for &(rank, down, gain, forget) in &lc.ctrls {
                if rank == 0
                    || down.len() != rank * 2 * spec.hidden_size
                    || gain.len() != spec.hidden_size * rank
                    || forget.len() != spec.hidden_size * rank
                {
                    return Err(CoreError::InvalidLayout(
                        "loop controller weight length mismatch",
                    ));
                }
                max_rank = max_rank.max(rank);
                slots_vec.push(GpuLoopCtrlSlot {
                    rank,
                    d_down: RocmUmaBuffer::from_payload(
                        Arc::clone(&driver),
                        ordinal,
                        uma_mode,
                        can_map,
                        &f32_to_bf16_le_bytes(down),
                    )?,
                    d_gain: RocmUmaBuffer::from_payload(
                        Arc::clone(&driver),
                        ordinal,
                        uma_mode,
                        can_map,
                        &f32_to_bf16_le_bytes(gain),
                    )?,
                    d_forget: RocmUmaBuffer::from_payload(
                        Arc::clone(&driver),
                        ordinal,
                        uma_mode,
                        can_map,
                        &f32_to_bf16_le_bytes(forget),
                    )?,
                });
            }
            let ctrls_arr: [GpuLoopCtrlSlot; 4] = slots_vec
                .try_into()
                .map_err(|_| CoreError::InvalidLayout("expected 4 loop controller slots"))?;
            loop_layers.push(GpuLoopLayer {
                d_msg_query,
                ctrls: ctrls_arr,
            });
        }

        let gpu_globals = match globals {
            Some(g) => Some(GpuGlobalBackbone {
                d_embed_bf16: RocmUmaBuffer::from_payload(
                    Arc::clone(&driver),
                    ordinal,
                    uma_mode,
                    can_map,
                    &f32_to_bf16_le_bytes(g.embed_tokens),
                )?,
                d_embed_norm: RocmUmaBuffer::from_payload(
                    Arc::clone(&driver),
                    ordinal,
                    uma_mode,
                    can_map,
                    &f32_to_le_bytes(g.embed_norm),
                )?,
                d_output_res_query: RocmUmaBuffer::from_payload(
                    Arc::clone(&driver),
                    ordinal,
                    uma_mode,
                    can_map,
                    &f32_to_le_bytes(g.output_res_query),
                )?,
                d_final_norm: RocmUmaBuffer::from_payload(
                    Arc::clone(&driver),
                    ordinal,
                    uma_mode,
                    can_map,
                    &f32_to_le_bytes(g.final_norm),
                )?,
            }),
            None => None,
        };

        let d_lm_head_bf16 = RocmUmaBuffer::from_payload(
            Arc::clone(&driver),
            ordinal,
            uma_mode,
            can_map,
            &f32_to_bf16_le_bytes(lm_head),
        )?;
        resident_vram_bytes += d_lm_head_bf16.byte_len() as u64;

        let h = spec.hidden_size;
        let q_dim = spec.q_dim();
        let kv_dim = spec.kv_dim();
        let n_head = spec.num_attention_heads;
        let n_head_kv = spec.num_key_value_heads;
        let d_rel = spec.relative_length.max(1);
        let n_conv = spec.sconv_kernel_size.max(1);
        let n_exp = spec.n_routed_experts;
        let top_k = spec.num_experts_per_tok.min(n_exp).max(1);
        let inter = spec.intermediate_size;
        let alloc_f32 = |elems: usize| -> CoreResult<HipDeviceBuffer> {
            HipDeviceBuffer::alloc(Arc::clone(&driver), ordinal, elems.max(1) * 4)
        };

        Ok(Self {
            backend,
            driver: Arc::clone(&driver),
            ordinal,
            spec,
            attn_res_block_size,
            router_use_softmax: false,
            execution_mode,
            uma_mode,
            module,
            compute_stream,
            layer_offsets,
            layer_backing,
            loop_layers,
            globals: gpu_globals,
            d_lm_head_bf16,
            d_cur: alloc_f32(h)?,
            d_inp_sa: alloc_f32(h)?,
            d_prelude_cur: alloc_f32(h)?,
            d_bank_out: alloc_f32(h)?,
            d_blocks_norm: alloc_f32(64 * h)?,
            d_prelude_blocks: alloc_f32(32 * h)?,
            d_bank_norm: alloc_f32(32 * h)?,
            d_mix_out: alloc_f32(3 * h)?,
            d_msgs_4h: alloc_f32(4 * h)?,
            d_gate_in_2h: alloc_f32(2 * h)?,
            d_ctrl_h: alloc_f32(max_rank)?,
            d_ctrl_gain: alloc_f32(h)?,
            d_ctrl_forget: alloc_f32(h)?,
            d_q_inp: alloc_f32(h)?,
            d_k_inp: alloc_f32(h)?,
            d_v_inp: alloc_f32(h)?,
            d_q_norm: alloc_f32(h)?,
            d_k_norm: alloc_f32(h)?,
            d_v_norm: alloc_f32(h)?,
            d_q: alloc_f32(q_dim)?,
            d_k: alloc_f32(kv_dim)?,
            d_v: alloc_f32(kv_dim)?,
            d_sink: alloc_f32(n_head)?,
            d_rel: alloc_f32(n_head * d_rel)?,
            d_gate: alloc_f32(q_dim)?,
            d_k_dyn: alloc_f32(n_head_kv * n_conv)?,
            d_v_dyn: alloc_f32(n_head_kv * n_conv)?,
            d_k_conv_out: alloc_f32(kv_dim)?,
            d_v_conv_out: alloc_f32(kv_dim)?,
            d_attn_out: alloc_f32(q_dim)?,
            d_wo_out: alloc_f32(h)?,
            d_cur_after_attn: alloc_f32(h)?,
            d_ffn_in: alloc_f32(h)?,
            d_ffn_norm: alloc_f32(h)?,
            d_router_logits: alloc_f32(n_exp)?,
            d_exp_ids: alloc_f32(top_k)?,
            d_exp_weights: alloc_f32(top_k)?,
            d_moe_mid: alloc_f32(top_k * inter)?,
            d_moe_out: alloc_f32(h)?,
            d_ffn_out: alloc_f32(h)?,
            d_wb_delta: alloc_f32(h)?,
            d_final_hidden: alloc_f32(h)?,
            d_logits: alloc_f32(lm_head.len() / h)?,
            resident_vram_bytes,
            host_pinned_bytes,
            streamed_h2d_bytes: 0,
            dma_event_completions: 0,
            local_queue_events: 0,
        })
    }

    #[must_use]
    pub const fn execution_mode(&self) -> DeviceExecutionMode {
        self.execution_mode
    }

    #[must_use]
    pub const fn uma_placement_mode(&self) -> RocmUmaPlacementMode {
        self.uma_mode
    }

    #[must_use]
    pub const fn resident_vram_bytes(&self) -> u64 {
        self.resident_vram_bytes
    }

    #[must_use]
    pub const fn host_pinned_bytes(&self) -> u64 {
        self.host_pinned_bytes
    }

    #[must_use]
    pub const fn streamed_h2d_bytes(&self) -> u64 {
        self.streamed_h2d_bytes
    }

    #[must_use]
    pub const fn dma_event_completions(&self) -> u64 {
        self.dma_event_completions
    }

    #[must_use]
    pub const fn queue_event_completions(&self) -> u64 {
        self.local_queue_events
    }

    /// Returns verified coherent host-mapped byte ranges when `uma_zero_copy` is active.
    #[must_use]
    pub fn uma_mapped_ranges(&self) -> Vec<RocmUmaMappedRange> {
        let mut out = Vec::new();
        if let LayerBacking::Resident(ref bufs) = self.layer_backing {
            for b in bufs {
                if let Some(r) = b.mapped_range() {
                    out.push(r);
                }
            }
        }
        if let Some(r) = self.d_lm_head_bf16.mapped_range() {
            out.push(r);
        }
        out
    }

    /// Overrides the block-attention residual period (defaults to first global layer index + 1).
    pub fn set_attn_res_block_size(&mut self, block_size: usize) {
        self.attn_res_block_size = block_size.max(1);
    }

    /// Selects softmax (`true`) vs sigmoid (`false`, default for `Inkling-2`) Top-K MoE routing.
    pub fn set_router_use_softmax(&mut self, use_softmax: bool) {
        self.router_use_softmax = use_softmax;
    }

    /// Resolves the device base pointer for physical layer `layer_idx`, streaming from host pinned
    /// memory into the 2-slot double-buffered GPU staging ring via `HipEvent` when in `Streamed` mode.
    pub(crate) fn acquire_layer_base_ptr(
        &mut self,
        layer_idx: usize,
    ) -> CoreResult<(u64, LayerOffsets)> {
        let offs = *self
            .layer_offsets
            .get(layer_idx)
            .ok_or(CoreError::InvalidLayout(
                "Inkling-2 layer_idx out of bounds",
            ))?;
        match self.layer_backing {
            LayerBacking::Resident(ref bufs) => {
                let ptr = bufs[layer_idx].device_ptr_u64()?;
                Ok((ptr, offs))
            }
            LayerBacking::Streamed {
                ref host_slabs,
                ref mut staging_ring,
                ref dma_stream,
                ref mut ring_parity,
                ref mut cached_ring_layer,
            } => {
                // Ensure prior compute work on the target staging slot has retired before DMA overwrite.
                self.compute_stream.synchronize()?;
                let slot = *ring_parity % 2;
                *ring_parity = (*ring_parity + 1) % 2;
                let src_bytes = host_slabs[layer_idx].as_bytes();
                staging_ring[slot].copy_from_host_async(src_bytes, dma_stream)?;
                let mut dma_ev = HipEvent::new(Arc::clone(&self.driver), self.ordinal)?;
                dma_ev.record(dma_stream)?;
                dma_ev.synchronize()?;
                dma_ev.close()?;
                cached_ring_layer[slot] = Some(layer_idx);
                self.streamed_h2d_bytes = self
                    .streamed_h2d_bytes
                    .saturating_add(offs.total_bytes as u64);
                self.dma_event_completions = self.dma_event_completions.saturating_add(1);
                Ok((staging_ring[slot].device_ptr_u64(), offs))
            }
        }
    }

    pub(crate) fn sync_compute_with_event(&mut self, op_label: &'static str) -> CoreResult<()> {
        let mut ev_start = HipEvent::new(Arc::clone(&self.driver), self.ordinal)?;
        let mut ev_end = HipEvent::new(Arc::clone(&self.driver), self.ordinal)?;
        ev_start.record(&self.compute_stream)?;
        ev_end.record(&self.compute_stream)?;
        ev_end.synchronize()?;
        let elapsed_ms = ev_end.elapsed_ms_since(&ev_start).unwrap_or(0.0);
        let launch = crate::hip_module::HipTimedKernelLaunch {
            kernel_name: op_label.to_string(),
            code_sha256_hex: self.module.code_sha256().to_string(),
            stream_handle: self.compute_stream.raw_handle() as u64,
            start_event_handle: ev_start.raw_handle() as u64,
            end_event_handle: ev_end.raw_handle() as u64,
            elapsed_ms,
        };
        ev_end.close()?;
        ev_start.close()?;
        let _ = self.backend.record_timed_launch(op_label, &launch);
        self.local_queue_events = self.local_queue_events.saturating_add(1);
        Ok(())
    }

    pub(crate) fn enqueue_gemv_bf16(
        &self,
        w_ptr: u64,
        x_ptr: u64,
        out_ptr: u64,
        rows: usize,
        cols: usize,
    ) -> CoreResult<()> {
        let (mut pw, mut px, mut po) = (w_ptr, x_ptr, out_ptr);
        let (mut ru, mut cu) = (rows as u32, cols as u32);
        let mut params: [*mut c_void; 5] = [
            (&raw mut pw).cast(),
            (&raw mut px).cast(),
            (&raw mut po).cast(),
            (&raw mut ru).cast(),
            (&raw mut cu).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(ru, 256, 0)?;
        // SAFETY: `params` matches `tv_ink2_gemv_bf16`.
        unsafe {
            self.module.launch_on_stream(
                "tv_ink2_gemv_bf16",
                cfg,
                &self.compute_stream,
                &mut params,
            )
        }
    }

    pub(crate) fn enqueue_rmsnorm(
        &self,
        x_ptr: u64,
        w_ptr: u64,
        out_ptr: u64,
        hidden: usize,
        eps: f32,
    ) -> CoreResult<()> {
        let (mut px, mut pw, mut po) = (x_ptr, w_ptr, out_ptr);
        let (mut ru, mut hu, mut ep) = (1_u32, hidden as u32, eps);
        let mut params: [*mut c_void; 6] = [
            (&raw mut px).cast(),
            (&raw mut pw).cast(),
            (&raw mut po).cast(),
            (&raw mut ru).cast(),
            (&raw mut hu).cast(),
            (&raw mut ep).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(1, 256, 0)?;
        // SAFETY: `params` matches `tv_ink2_rmsnorm_f32`.
        unsafe {
            self.module.launch_on_stream(
                "tv_ink2_rmsnorm_f32",
                cfg,
                &self.compute_stream,
                &mut params,
            )
        }
    }

    pub(crate) fn enqueue_copy_or_add(
        &self,
        a_ptr: u64,
        b_ptr: u64,
        out_ptr: u64,
        count: usize,
        is_add: bool,
    ) -> CoreResult<()> {
        let (mut pa, mut pb, mut po) = (a_ptr, b_ptr, out_ptr);
        let (mut cnt, mut mode) = (count as u32, u32::from(is_add));
        let mut params: [*mut c_void; 5] = [
            (&raw mut pa).cast(),
            (&raw mut pb).cast(),
            (&raw mut po).cast(),
            (&raw mut cnt).cast(),
            (&raw mut mode).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(cnt.div_ceil(256), 256, 0)?;
        // SAFETY: `params` matches `tv_ink2_copy_or_add_f32`.
        unsafe {
            self.module.launch_on_stream(
                "tv_ink2_copy_or_add_f32",
                cfg,
                &self.compute_stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_mix_depth(
        &self,
        blocks_ptr: u64,
        cur_ptr: u64,
        query_ptr: u64,
        out_ptr: u64,
        n_blocks: usize,
        n_queries: usize,
        hidden: usize,
    ) -> CoreResult<()> {
        let (mut pb, mut pc, mut pq, mut po) = (blocks_ptr, cur_ptr, query_ptr, out_ptr);
        let (mut nb, mut nq, mut hu) = (n_blocks as u32, n_queries as u32, hidden as u32);
        let mut params: [*mut c_void; 7] = [
            (&raw mut pb).cast(),
            (&raw mut pc).cast(),
            (&raw mut pq).cast(),
            (&raw mut po).cast(),
            (&raw mut nb).cast(),
            (&raw mut nq).cast(),
            (&raw mut hu).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(nq.max(1), 256, 0)?;
        // SAFETY: `params` matches `tv_ink2_mix_depth_f32`.
        unsafe {
            self.module.launch_on_stream(
                "tv_ink2_mix_depth_f32",
                cfg,
                &self.compute_stream,
                &mut params,
            )
        }
    }

    pub(crate) fn enqueue_loop_control_slot(
        &self,
        core_idx: usize,
        slot: usize,
        cur_ptr: u64,
        msg_ptr: u64,
        out_ptr: u64,
    ) -> CoreResult<()> {
        let ctrl = &self
            .loop_layers
            .get(core_idx)
            .ok_or(CoreError::InvalidLayout("loop core_idx out of bounds"))?
            .ctrls[slot];
        let h = self.spec.hidden_size;
        let (mut pc, mut pm, mut pg_in, mut hu) = (
            cur_ptr,
            msg_ptr,
            self.d_gate_in_2h.device_ptr_u64(),
            h as u32,
        );
        let mut p_prep: [*mut c_void; 4] = [
            (&raw mut pc).cast(),
            (&raw mut pm).cast(),
            (&raw mut pg_in).cast(),
            (&raw mut hu).cast(),
        ];
        let cfg1 = HipKernelLaunchConfig::new_1d(1, 256, 0)?;
        // SAFETY: `p_prep` matches `tv_ink2_prepare_loop_gate_in_f32`.
        unsafe {
            self.module.launch_on_stream(
                "tv_ink2_prepare_loop_gate_in_f32",
                cfg1,
                &self.compute_stream,
                &mut p_prep,
            )?;
        }
        self.enqueue_gemv_bf16(
            ctrl.d_down.device_ptr_u64()?,
            self.d_gate_in_2h.device_ptr_u64(),
            self.d_ctrl_h.device_ptr_u64(),
            ctrl.rank,
            2 * h,
        )?;
        self.enqueue_gemv_bf16(
            ctrl.d_gain.device_ptr_u64()?,
            self.d_ctrl_h.device_ptr_u64(),
            self.d_ctrl_gain.device_ptr_u64(),
            h,
            ctrl.rank,
        )?;
        self.enqueue_gemv_bf16(
            ctrl.d_forget.device_ptr_u64()?,
            self.d_ctrl_h.device_ptr_u64(),
            self.d_ctrl_forget.device_ptr_u64(),
            h,
            ctrl.rank,
        )?;

        let (mut p_gain, mut p_fgt, mut p_out) = (
            self.d_ctrl_gain.device_ptr_u64(),
            self.d_ctrl_forget.device_ptr_u64(),
            out_ptr,
        );
        let mut p_app: [*mut c_void; 6] = [
            (&raw mut pc).cast(),
            (&raw mut pm).cast(),
            (&raw mut p_gain).cast(),
            (&raw mut p_fgt).cast(),
            (&raw mut p_out).cast(),
            (&raw mut hu).cast(),
        ];
        let cfg_app = HipKernelLaunchConfig::new_1d(hu.div_ceil(256), 256, 0)?;
        // SAFETY: `p_app` matches `tv_ink2_apply_loop_gate_f32`.
        unsafe {
            self.module.launch_on_stream(
                "tv_ink2_apply_loop_gate_f32",
                cfg_app,
                &self.compute_stream,
                &mut p_app,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_short_conv(
        &self,
        cur_ptr: u64,
        weight_ptr: u64,
        dyn_ptr: Option<u64>,
        hist_ptr: u64,
        out_ptr: u64,
        channels: usize,
        n_conv: usize,
        head_dim: usize,
    ) -> CoreResult<()> {
        let (mut pc, mut pw, mut pd, mut ph, mut po) =
            (cur_ptr, weight_ptr, dyn_ptr.unwrap_or(0), hist_ptr, out_ptr);
        let (mut ch, mut nc, mut hd, mut has_d) = (
            channels as u32,
            n_conv as u32,
            head_dim as u32,
            u32::from(dyn_ptr.is_some()),
        );
        let mut params: [*mut c_void; 9] = [
            (&raw mut pc).cast(),
            (&raw mut pw).cast(),
            (&raw mut pd).cast(),
            (&raw mut ph).cast(),
            (&raw mut po).cast(),
            (&raw mut ch).cast(),
            (&raw mut nc).cast(),
            (&raw mut hd).cast(),
            (&raw mut has_d).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(ch.div_ceil(256), 256, 0)?;
        // SAFETY: `params` matches `tv_ink2_short_conv_step_f32`.
        unsafe {
            self.module.launch_on_stream(
                "tv_ink2_short_conv_step_f32",
                cfg,
                &self.compute_stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_moe_situ_from_base(
        &self,
        base_ptr: u64,
        offs: &LayerOffsets,
        x_ptr: u64,
        ids_ptr: u64,
        weights_ptr: u64,
        out_ptr: u64,
        top_k: usize,
        situ_beta: f32,
        situ_linear_beta: f32,
    ) -> CoreResult<()> {
        let mut p_w13 = base_ptr + (offs.w13_packed as u64);
        let mut s_w13 = base_ptr + (offs.w13_scales as u64);
        let mut d_ids = ids_ptr;
        let mut d_x = x_ptr;
        let mut d_mid = self.d_moe_mid.device_ptr_u64();
        let mut tk_u = top_k as u32;
        let mut inter_u = self.spec.intermediate_size as u32;
        let mut h_u = self.spec.hidden_size as u32;
        let mut exp_b13 = offs.w13_exp_bytes;
        let mut exp_g13 = offs.w13_exp_groups;
        let mut tag13 = u32::from(offs.w13_format_tag);
        let mut beta = situ_beta;
        let mut inv_beta = 1.0_f32 / situ_beta.max(1e-6);
        let mut lb = situ_linear_beta;
        let mut inv_lb = if situ_linear_beta > 0.0 {
            1.0_f32 / situ_linear_beta
        } else {
            0.0
        };
        let mut p1: [*mut c_void; 15] = [
            (&raw mut p_w13).cast(),
            (&raw mut s_w13).cast(),
            (&raw mut d_ids).cast(),
            (&raw mut d_x).cast(),
            (&raw mut d_mid).cast(),
            (&raw mut tk_u).cast(),
            (&raw mut inter_u).cast(),
            (&raw mut h_u).cast(),
            (&raw mut exp_b13).cast(),
            (&raw mut exp_g13).cast(),
            (&raw mut tag13).cast(),
            (&raw mut beta).cast(),
            (&raw mut inv_beta).cast(),
            (&raw mut lb).cast(),
            (&raw mut inv_lb).cast(),
        ];
        let cfg1 = HipKernelLaunchConfig::new_2d(inter_u, tk_u, 256, 1, 0)?;
        // SAFETY: `p1` matches `tv_ink2_moe_g32_situ_w13`.
        unsafe {
            self.module.launch_on_stream(
                "tv_ink2_moe_g32_situ_w13",
                cfg1,
                &self.compute_stream,
                &mut p1,
            )?;
        }

        let mut p_w2 = base_ptr + (offs.w2_packed as u64);
        let mut s_w2 = base_ptr + (offs.w2_scales as u64);
        let mut d_wts = weights_ptr;
        let mut d_out = out_ptr;
        let mut exp_b2 = offs.w2_exp_bytes;
        let mut exp_g2 = offs.w2_exp_groups;
        let mut tag2 = u32::from(offs.w2_format_tag);
        let mut p2: [*mut c_void; 12] = [
            (&raw mut p_w2).cast(),
            (&raw mut s_w2).cast(),
            (&raw mut d_ids).cast(),
            (&raw mut d_wts).cast(),
            (&raw mut d_mid).cast(),
            (&raw mut d_out).cast(),
            (&raw mut tk_u).cast(),
            (&raw mut h_u).cast(),
            (&raw mut inter_u).cast(),
            (&raw mut exp_b2).cast(),
            (&raw mut exp_g2).cast(),
            (&raw mut tag2).cast(),
        ];
        let cfg2 = HipKernelLaunchConfig::new_1d(h_u, 256, 0)?;
        // SAFETY: `p2` matches `tv_ink2_moe_g32_w2_accum`.
        unsafe {
            self.module.launch_on_stream(
                "tv_ink2_moe_g32_w2_accum",
                cfg2,
                &self.compute_stream,
                &mut p2,
            )
        }
    }
}

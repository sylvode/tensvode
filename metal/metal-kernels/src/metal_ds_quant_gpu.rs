//! Live Apple Silicon Metal GPU compilation and `MTLCommandBuffer` + `MTLSharedEvent`
//! execution for DeepSeek / unified-quant MSL shaders (`Q28`, `Q50`, `Q75`).
//!
//! When compiled on macOS/iOS with `feature = "metal"`, compiles all five kernels from
//! [`crate::metal_ds_quant_msl`] via `MTLDevice::newLibraryWithSource` and dispatches them
//! on the default Apple GPU with genuine `MTLSharedEvent` completion attestation.
//! Without `feature = "metal"`, all entry points fail closed with
//! `QuantErrorCode::KernelUnsupported` (exit 60) and zero Apple frameworks are linked.

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_codec::Ih4SwarTensor;

use crate::metal_quant_provider::{MetalMatrixDispatchMode, classify_metal_pair_tier};

/// Result of a real Apple Silicon Metal GPU quantized kernel dispatch with `MTLSharedEvent` proof.
#[derive(Clone, Debug, PartialEq)]
pub struct MetalLiveQuantDispatchReceipt {
    pub device_name: String,
    pub kernel_entry: &'static str,
    pub command_buffer_id: u64,
    pub target_event_value: u64,
    pub completed_event_value: u64,
    pub dispatch_mode: MetalMatrixDispatchMode,
    pub output: Vec<f32>,
}

/// Validates and flattens row-wise [`Ih4SwarTensor`] payloads for GPU upload.
#[cfg_attr(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    allow(dead_code)
)]
pub(crate) struct PreparedIh4Batch {
    pub rows: u32,
    pub cols: u32,
    pub group_size: u32,
    pub bits_per_4: u32,
    pub words_per_row: u32,
    pub groups_per_row: u32,
    pub swar_bytes: Vec<u8>,
    pub scale_u16s: Vec<u16>,
}

pub(crate) fn prepare_ih4_batch(
    rows_encoded: &[Ih4SwarTensor],
    x_f16: &[u16],
) -> CoreResult<PreparedIh4Batch> {
    if rows_encoded.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "dispatch_metal_ih4_swar_gemv_live",
            "rows_encoded must be non-empty",
        ));
    }
    let first = &rows_encoded[0];
    let rate = first.rate;
    let group_size = first.group_size;
    let cols = first.num_elements;
    let expected_words = Ih4SwarTensor::expected_swar_words(cols, rate)?;
    if group_size == 0 || !group_size.is_multiple_of(4) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "dispatch_metal_ih4_swar_gemv_live",
            "IH-4 group_size must be a positive multiple of 4",
        ));
    }
    if x_f16.len() != cols {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "dispatch_metal_ih4_swar_gemv_live",
            format!("x_f16 length {} != cols {cols}", x_f16.len()),
        ));
    }
    let groups_per_row = cols.div_ceil(group_size);
    let mut swar_bytes = Vec::with_capacity(rows_encoded.len() * expected_words * 4);
    let mut scale_u16s = Vec::with_capacity(rows_encoded.len() * groups_per_row);

    for (r_idx, row) in rows_encoded.iter().enumerate() {
        if row.rate != rate || row.group_size != group_size || row.num_elements != cols {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "dispatch_metal_ih4_swar_gemv_live",
                format!("row {r_idx} IH-4 metadata mismatch against row 0"),
            ));
        }
        if row.swar_words.len() != expected_words || row.scales_f16_le.len() != groups_per_row * 2 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dispatch_metal_ih4_swar_gemv_live",
                format!("row {r_idx} IH-4 word or scale length mismatch"),
            ));
        }
        for &w in &row.swar_words {
            swar_bytes.extend_from_slice(&w.to_le_bytes());
        }
        for chunk in row.scales_f16_le.as_chunks::<2>().0 {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            if (bits & 0x8000) != 0 || (bits & 0x7C00) == 0x7C00 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "dispatch_metal_ih4_swar_gemv_live",
                    format!("invalid FP16 IH-4 scale 0x{bits:04x} in row {r_idx}"),
                ));
            }
            scale_u16s.push(bits);
        }
    }

    Ok(PreparedIh4Batch {
        rows: u32::try_from(rows_encoded.len()).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dispatch_metal_ih4_swar_gemv_live",
                "rows exceeds u32::MAX",
            )
        })?,
        cols: u32::try_from(cols).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dispatch_metal_ih4_swar_gemv_live",
                "cols exceeds u32::MAX",
            )
        })?,
        group_size: u32::try_from(group_size).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dispatch_metal_ih4_swar_gemv_live",
                "group_size exceeds u32::MAX",
            )
        })?,
        bits_per_4: u32::from(rate.bits_per_4()),
        words_per_row: u32::try_from(expected_words).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dispatch_metal_ih4_swar_gemv_live",
                "words_per_row exceeds u32::MAX",
            )
        })?,
        groups_per_row: u32::try_from(groups_per_row).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dispatch_metal_ih4_swar_gemv_live",
                "groups_per_row exceeds u32::MAX",
            )
        })?,
        swar_bytes,
        scale_u16s,
    })
}

/// Validates MXFP4 tile buffers and rejects `UE8M0 0xFF` (`NaN`) before GPU dispatch.
pub(crate) fn validate_mxfp4_inputs(
    w_packed: &[u8],
    w_scales: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<(usize, usize)> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(2) || x.len() != cols {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "dispatch_metal_mxfp4_ue8m0_gemv_live",
            format!(
                "invalid MXFP4 shape rows={rows}, cols={cols}, x_len={}",
                x.len()
            ),
        ));
    }
    let packed_cols = cols / 2;
    let scale_cols = cols.div_ceil(32);
    if w_packed.len() != rows.saturating_mul(packed_cols)
        || w_scales.len() != rows.saturating_mul(scale_cols)
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "dispatch_metal_mxfp4_ue8m0_gemv_live",
            "MXFP4 weight or UE8M0 scale buffer length mismatch",
        ));
    }
    if w_scales.contains(&0xFF) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "dispatch_metal_mxfp4_ue8m0_gemv_live",
            "UE8M0 NaN scale byte 0xFF forbidden",
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "dispatch_metal_mxfp4_ue8m0_gemv_live",
            "non-finite activation rejected",
        ));
    }
    Ok((packed_cols, scale_cols))
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::c_void;
    use std::sync::atomic::{AtomicU64, Ordering};

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice, MTLEvent, MTLSharedEvent,
    };
    use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
    use tensvode_core_types::DeviceId;
    use tensvode_quant_codec::Ih4SwarTensor;

    use super::{
        MetalLiveQuantDispatchReceipt, classify_metal_pair_tier, prepare_ih4_batch,
        validate_mxfp4_inputs,
    };
    use crate::metal_ds_quant_msl::{
        MSL_A8_HADAMARD_W4_GEMV_SOURCE, MSL_DS_IH4_SWAR_GEMV_SOURCE, MSL_DS_PAIR_GEMV_SOURCE,
        MSL_IQ2_S_GEMV_SOURCE, MSL_MXFP4_UE8M0_GEMV_SOURCE, ds_quant_msl_catalog,
    };
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, create_shared_u16_buffer,
        pipeline_from_library, read_shared_output_buffer,
    };
    use crate::metal_quant_provider::{
        METAL_BYTES_NO_COPY_PAGE_ALIGN, MetalBufferKind, MetalBufferLeaseGuard,
        MetalMatrixDispatchMode, MetalPairExecutionTier,
    };

    static NEXT_CMD_BUFFER_ID: AtomicU64 = AtomicU64::new(1);
    static NEXT_SHARED_EVENT_VALUE: AtomicU64 = AtomicU64::new(1);

    struct ThreadMetalContext {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        shared_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    }

    thread_local! {
        static THREAD_METAL_CTX: std::cell::RefCell<Option<ThreadMetalContext>> =
            const { std::cell::RefCell::new(None) };
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DsIh4SwarParams {
        rows: u32,
        cols: u32,
        group_size: u32,
        bits_per_4: u32,
        words_per_row: u32,
        groups_per_row: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DsPairGemvParams {
        rows: u32,
        cols: u32,
        bits_per_pair: u32,
        tier_mode: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DsA8HadamardW4Params {
        rows: u32,
        cols: u32,
        act_mode: u32,
        use_signs: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DsMxfp4Params {
        rows: u32,
        cols: u32,
        packed_cols: u32,
        scale_cols: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DsIq2SParams {
        rows: u32,
        cols: u32,
        blocks_per_row: u32,
        _pad: u32,
    }

    type MetalDeviceAndQueue = (
        Retained<ProtocolObject<dyn MTLDevice>>,
        Retained<ProtocolObject<dyn MTLCommandQueue>>,
        Retained<ProtocolObject<dyn MTLSharedEvent>>,
    );

    fn default_device_and_queue() -> CoreResult<MetalDeviceAndQueue> {
        THREAD_METAL_CTX.with(|slot| {
            let mut borrow = slot.borrow_mut();
            if let Some(ref ctx) = *borrow {
                return Ok((
                    ctx.device.clone(),
                    ctx.queue.clone(),
                    ctx.shared_event.clone(),
                ));
            }
            let device = MTLCreateSystemDefaultDevice().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "metal_ds_quant_gpu",
                    "MTLCreateSystemDefaultDevice returned nil",
                )
            })?;
            let queue = device.newCommandQueue().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLDevice::newCommandQueue returned nil",
            })?;
            let shared_event = device.newSharedEvent().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLDevice::newSharedEvent returned nil",
            })?;
            let out = (device.clone(), queue.clone(), shared_event.clone());
            *borrow = Some(ThreadMetalContext {
                device,
                queue,
                shared_event,
            });
            Ok(out)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_with_shared_event(
        device: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        shared_event: &ProtocolObject<dyn MTLSharedEvent>,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[&ProtocolObject<dyn MTLBuffer>],
        params_ptr: *const c_void,
        params_len: usize,
        params_index: usize,
        threadgroups: MtlSize,
        threads_per_tg: MtlSize,
        min_target_event_value: u64,
        out_buf: &ProtocolObject<dyn MTLBuffer>,
        out_elems: usize,
        kernel_entry: &'static str,
    ) -> CoreResult<MetalLiveQuantDispatchReceipt> {
        // Ensure monotonic progression across the reused thread-local MTLSharedEvent.
        let prev_signaled = shared_event.signaledValue();
        let next_global = NEXT_SHARED_EVENT_VALUE.fetch_add(1, Ordering::Relaxed);
        let target_event_value = min_target_event_value
            .max(prev_signaled.saturating_add(1))
            .max(next_global);
        let cmd_buf = queue.commandBuffer().ok_or(CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "MTLCommandQueue::commandBuffer returned nil",
        })?;
        // SAFETY: `cmd_buf` is a live `MTLCommandBuffer`; `computeCommandEncoder` returns an
        // autoreleased compute command encoder or nil.
        let encoder: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
        let encoder = encoder.ok_or(CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "MTLCommandBuffer::computeCommandEncoder returned nil",
        })?;

        // SAFETY: Encoder, PSO, all `buffers`, and `params_ptr` live past `waitUntilCompleted()`.
        unsafe {
            let _: () = msg_send![&*encoder, setComputePipelineState: pso];
            for (idx, buf) in buffers.iter().enumerate() {
                let _: () = msg_send![&*encoder, setBuffer: *buf, offset: 0_usize, atIndex: idx];
            }
            let _: () = msg_send![
                &*encoder,
                setBytes: params_ptr,
                length: params_len,
                atIndex: params_index
            ];
            let _: () = msg_send![
                &*encoder,
                dispatchThreadgroups: threadgroups,
                threadsPerThreadgroup: threads_per_tg
            ];
            let _: () = msg_send![&*encoder, endEncoding];
        }

        let event_ref: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(shared_event);
        cmd_buf.encodeSignalEvent_value(event_ref, target_event_value);
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;

        let completed_event_value = shared_event.signaledValue();
        if completed_event_value < target_event_value || completed_event_value == 0 {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLSharedEvent did not reach target_event_value after command completion",
            });
        }
        let output = read_shared_output_buffer(out_buf, out_elems)?;
        let command_buffer_id = NEXT_CMD_BUFFER_ID.fetch_add(1, Ordering::Relaxed);
        // The 5 standalone DS/unified-quant MSL kernels execute standard Metal simdgroup/scalar
        // compute (not Metal 4 NAX tensor_ops), so report SimdgroupMatrix honestly.
        Ok(MetalLiveQuantDispatchReceipt {
            device_name: device.name().to_string(),
            kernel_entry,
            command_buffer_id,
            target_event_value,
            completed_event_value,
            dispatch_mode: MetalMatrixDispatchMode::SimdgroupMatrix,
            output,
        })
    }

    /// Compiles all 5 DeepSeek / unified-quant MSL kernels via `MTLDevice::newLibraryWithSource`
    /// and verifies every `MTLComputePipelineState` on the live Apple Silicon GPU.
    pub fn compile_all_ds_quant_msl_pipelines() -> CoreResult<Vec<(&'static str, u32)>> {
        let (device, _, _) = default_device_and_queue()?;
        let mut results = Vec::with_capacity(ds_quant_msl_catalog().len());
        for spec in ds_quant_msl_catalog() {
            let lib = compile_library(&device, spec.msl_source)?;
            let pso = pipeline_from_library(&device, &lib, spec.entry_point)?;
            results.push((spec.entry_point, pso.maxTotalThreadsPerThreadgroup() as u32));
        }
        Ok(results)
    }

    struct ScopedMetalBufferPin<'a> {
        guard: &'a mut MetalBufferLeaseGuard,
        buffer_id: u64,
        target_event_value: u64,
        completed_event_value: Option<u64>,
    }

    impl Drop for ScopedMetalBufferPin<'_> {
        fn drop(&mut self) {
            let release_val = self
                .completed_event_value
                .unwrap_or(self.target_event_value);
            let _ = self.guard.advance_shared_event(release_val);
            let _ = self.guard.try_evict_buffer(self.buffer_id);
        }
    }

    /// Compiles and executes `tv_ds_ih4_swar_gemv_f16_f32` on the live Apple Silicon GPU with
    /// real `MTLCommandBuffer` + `MTLSharedEvent` completion attestation and optional lease guard.
    pub fn dispatch_metal_ih4_swar_gemv_live(
        rows_encoded: &[Ih4SwarTensor],
        x_f16: &[u16],
        lease_guard: Option<&mut MetalBufferLeaseGuard>,
    ) -> CoreResult<MetalLiveQuantDispatchReceipt> {
        let prep = prepare_ih4_batch(rows_encoded, x_f16)?;
        let (device, queue, shared_event) = default_device_and_queue()?;
        let lib = compile_library(&device, MSL_DS_IH4_SWAR_GEMV_SOURCE)?;
        let pso = pipeline_from_library(&device, &lib, "tv_ds_ih4_swar_gemv_f16_f32")?;

        let aligned_len = prep
            .swar_bytes
            .len()
            .max(METAL_BYTES_NO_COPY_PAGE_ALIGN)
            .div_ceil(METAL_BYTES_NO_COPY_PAGE_ALIGN)
            * METAL_BYTES_NO_COPY_PAGE_ALIGN;
        let mut padded_swar = prep.swar_bytes.clone();
        padded_swar.resize(aligned_len, 0);
        let buf_words = create_shared_u8_buffer(&device, &padded_swar)?;
        let buf_scales = create_shared_u16_buffer(&device, &prep.scale_u16s)?;
        let buf_x = create_shared_u16_buffer(&device, x_f16)?;
        let rows_usize = prep.rows as usize;
        let buf_y = alloc_shared_buffer(&device, rows_usize * core::mem::size_of::<f32>())?;

        let raw_ptr = buf_words.contents().as_ptr() as usize;
        let aligned_base = raw_ptr & !(METAL_BYTES_NO_COPY_PAGE_ALIGN - 1);
        let min_target_val = match lease_guard {
            Some(ref g) => g
                .signaled_event_value()
                .max(shared_event.signaledValue())
                .saturating_add(1),
            None => shared_event.signaledValue().saturating_add(1),
        };
        let mut scoped_pin = if let Some(guard) = lease_guard {
            let buf_id = 0x4948_0000_u64.saturating_add(min_target_val);
            guard.register_bytes_no_copy_buffer(
                buf_id,
                aligned_base,
                aligned_len,
                METAL_BYTES_NO_COPY_PAGE_ALIGN,
                MetalBufferKind::SharedScratch,
            )?;
            let _lease = guard.pin_until_shared_event(buf_id, min_target_val, None)?;
            Some(ScopedMetalBufferPin {
                guard,
                buffer_id: buf_id,
                target_event_value: min_target_val,
                completed_event_value: None,
            })
        } else {
            None
        };

        let params = DsIh4SwarParams {
            rows: prep.rows,
            cols: prep.cols,
            group_size: prep.group_size,
            bits_per_4: prep.bits_per_4,
            words_per_row: prep.words_per_row,
            groups_per_row: prep.groups_per_row,
            _pad0: 0,
            _pad1: 0,
        };
        let receipt = dispatch_with_shared_event(
            &device,
            &queue,
            &shared_event,
            &pso,
            &[&*buf_words, &*buf_scales, &*buf_x, &*buf_y],
            core::ptr::from_ref(&params).cast::<c_void>(),
            core::mem::size_of::<DsIh4SwarParams>(),
            4,
            MtlSize {
                width: rows_usize.div_ceil(4),
                height: 1,
                depth: 1,
            },
            MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            },
            min_target_val,
            &buf_y,
            rows_usize,
            "tv_ds_ih4_swar_gemv_f16_f32",
        )?;

        if let Some(ref mut pin) = scoped_pin {
            pin.completed_event_value = Some(receipt.completed_event_value);
        }
        drop(scoped_pin);
        Ok(receipt)
    }

    /// Compiles and executes `tv_mxfp4_ue8m0_gemv` on the live Apple Silicon GPU with real
    /// `MTLCommandBuffer` + `MTLSharedEvent` completion attestation.
    pub fn dispatch_metal_mxfp4_ue8m0_gemv_live(
        w_packed: &[u8],
        w_scales: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> CoreResult<MetalLiveQuantDispatchReceipt> {
        let (packed_cols, scale_cols) = validate_mxfp4_inputs(w_packed, w_scales, x, rows, cols)?;
        let (device, queue, shared_event) = default_device_and_queue()?;
        let lib = compile_library(&device, MSL_MXFP4_UE8M0_GEMV_SOURCE)?;
        let pso = pipeline_from_library(&device, &lib, "tv_mxfp4_ue8m0_gemv")?;

        let buf_w = create_shared_u8_buffer(&device, w_packed)?;
        let buf_s = create_shared_u8_buffer(&device, w_scales)?;
        let buf_x = create_shared_f32_buffer(&device, x)?;
        let buf_y = alloc_shared_buffer(&device, rows * core::mem::size_of::<f32>())?;

        let params = DsMxfp4Params {
            rows: rows as u32,
            cols: cols as u32,
            packed_cols: packed_cols as u32,
            scale_cols: scale_cols as u32,
        };
        dispatch_with_shared_event(
            &device,
            &queue,
            &shared_event,
            &pso,
            &[&*buf_w, &*buf_s, &*buf_x, &*buf_y],
            core::ptr::from_ref(&params).cast::<c_void>(),
            core::mem::size_of::<DsMxfp4Params>(),
            4,
            MtlSize {
                width: rows.div_ceil(4),
                height: 1,
                depth: 1,
            },
            MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            },
            1,
            &buf_y,
            rows,
            "tv_mxfp4_ue8m0_gemv",
        )
    }

    /// Compiles and executes `tv_ds_pair_gemv_f16_f32` (`b in 1..=9`, `ushort` index) on live GPU.
    pub fn dispatch_metal_pair_gemv_live(
        packed_idx: &[u8],
        codebook_f16: &[[u16; 2]],
        row_scales_f16: &[u16],
        x_f16: &[u16],
        rows: usize,
        cols: usize,
        bits_per_pair: u8,
    ) -> CoreResult<MetalLiveQuantDispatchReceipt> {
        let tier_info = classify_metal_pair_tier(bits_per_pair, 16)?;
        if rows == 0 || cols == 0 || row_scales_f16.len() != rows || x_f16.len() != cols {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dispatch_metal_pair_gemv_live",
                "OutPair rows/cols/scales/x mismatch",
            ));
        }
        if codebook_f16.len() != tier_info.codebook_entries {
            return Err(CoreError::quant(
                QuantErrorCode::CodebookInvalid,
                "dispatch_metal_pair_gemv_live",
                "OutPair codebook entry count mismatch",
            ));
        }
        let pair_rows = rows.div_ceil(2);
        let total_bits = pair_rows * cols * usize::from(bits_per_pair);
        let expected_bytes = total_bits.div_ceil(8);
        if packed_idx.len() != expected_bytes {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dispatch_metal_pair_gemv_live",
                "OutPair packed_idx length mismatch",
            ));
        }
        let rem_bits = total_bits % 8;
        if rem_bits != 0
            && let Some(&last_b) = packed_idx.last()
        {
            let tail_mask = !((1_u8 << rem_bits) - 1);
            if (last_b & tail_mask) != 0 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "dispatch_metal_pair_gemv_live",
                    "non-zero dirty tail bits in OutPair packed_idx",
                ));
            }
        }
        if x_f16.iter().any(|&b| (b & 0x7C00) == 0x7C00)
            || row_scales_f16.iter().any(|&b| (b & 0x7C00) == 0x7C00)
            || codebook_f16
                .iter()
                .any(|&[a, b]| (a & 0x7C00) == 0x7C00 || (b & 0x7C00) == 0x7C00)
        {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "dispatch_metal_pair_gemv_live",
                "non-finite FP16 input/scale/codebook rejected",
            ));
        }

        let (device, queue, shared_event) = default_device_and_queue()?;
        let lib = compile_library(&device, MSL_DS_PAIR_GEMV_SOURCE)?;
        let pso = pipeline_from_library(&device, &lib, "tv_ds_pair_gemv_f16_f32")?;

        let mut cb_flat = Vec::with_capacity(codebook_f16.len() * 2);
        for &[c0, c1] in codebook_f16 {
            cb_flat.push(c0);
            cb_flat.push(c1);
        }
        let buf_idx = create_shared_u8_buffer(&device, packed_idx)?;
        let buf_cb = create_shared_u16_buffer(&device, &cb_flat)?;
        let buf_sc = create_shared_u16_buffer(&device, row_scales_f16)?;
        let buf_x = create_shared_u16_buffer(&device, x_f16)?;
        let buf_y = alloc_shared_buffer(&device, rows * core::mem::size_of::<f32>())?;

        let params = DsPairGemvParams {
            rows: rows as u32,
            cols: cols as u32,
            bits_per_pair: u32::from(bits_per_pair),
            tier_mode: match tier_info.tier {
                MetalPairExecutionTier::Fused => 0,
                MetalPairExecutionTier::DeviceTile => 1,
            },
        };
        dispatch_with_shared_event(
            &device,
            &queue,
            &shared_event,
            &pso,
            &[&*buf_idx, &*buf_cb, &*buf_sc, &*buf_x, &*buf_y],
            core::ptr::from_ref(&params).cast::<c_void>(),
            core::mem::size_of::<DsPairGemvParams>(),
            5,
            MtlSize {
                width: pair_rows.div_ceil(4),
                height: 1,
                depth: 1,
            },
            MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            },
            1,
            &buf_y,
            rows,
            "tv_ds_pair_gemv_f16_f32",
        )
    }

    /// Compiles and executes `tv_iq2_s_gemv` (`256 elems / 82 B`) on the live Apple Silicon GPU.
    pub fn dispatch_metal_iq2_s_gemv_live(
        w_iq2s: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> CoreResult<MetalLiveQuantDispatchReceipt> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(256) || x.len() != cols {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dispatch_metal_iq2_s_gemv_live",
                "IQ2_S requires rows > 0, cols divisible by 256, and matching x length",
            ));
        }
        let blocks_per_row = cols / 256;
        if w_iq2s.len() != rows.saturating_mul(blocks_per_row * 82) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dispatch_metal_iq2_s_gemv_live",
                "IQ2_S weight byte length mismatch",
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "dispatch_metal_iq2_s_gemv_live",
                "non-finite activation rejected",
            ));
        }
        for blk in w_iq2s.chunks_exact(82) {
            let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
            if (d_bits & 0x7C00) == 0x7C00 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "dispatch_metal_iq2_s_gemv_live",
                    "non-finite FP16 block scale in IQ2_S rejected",
                ));
            }
        }
        let (device, queue, shared_event) = default_device_and_queue()?;
        let lib = compile_library(&device, MSL_IQ2_S_GEMV_SOURCE)?;
        let pso = pipeline_from_library(&device, &lib, "tv_iq2_s_gemv")?;

        let buf_w = create_shared_u8_buffer(&device, w_iq2s)?;
        let buf_x = create_shared_f32_buffer(&device, x)?;
        let buf_y = alloc_shared_buffer(&device, rows * core::mem::size_of::<f32>())?;
        let params = DsIq2SParams {
            rows: rows as u32,
            cols: cols as u32,
            blocks_per_row: blocks_per_row as u32,
            _pad: 0,
        };
        dispatch_with_shared_event(
            &device,
            &queue,
            &shared_event,
            &pso,
            &[&*buf_w, &*buf_x, &*buf_y],
            core::ptr::from_ref(&params).cast::<c_void>(),
            core::mem::size_of::<DsIq2SParams>(),
            3,
            MtlSize {
                width: rows.div_ceil(4),
                height: 1,
                depth: 1,
            },
            MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            },
            1,
            &buf_y,
            rows,
            "tv_iq2_s_gemv",
        )
    }

    /// Compiles and executes `tv_a8_hadamard_w4_gemv` (`act_mode: 0 = FP8+UE8M0, 1 = INT8`) on GPU.
    pub fn dispatch_metal_a8_hadamard_w4_gemv_live(
        w4: &[u8],
        x: &[f32],
        sign_bits: &[u8],
        rows: usize,
        cols: usize,
        act_mode: u32,
        use_signs: bool,
    ) -> CoreResult<MetalLiveQuantDispatchReceipt> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(32) || x.len() != cols {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dispatch_metal_a8_hadamard_w4_gemv_live",
                "A8 Hadamard W4 requires rows > 0 and cols divisible by 32",
            ));
        }
        let blocks = cols / 32;
        if w4.len() != rows.saturating_mul(blocks * 18) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dispatch_metal_a8_hadamard_w4_gemv_live",
                "A8 Hadamard W4 weight buffer size mismatch",
            ));
        }
        if use_signs && sign_bits.len() < cols.div_ceil(8) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dispatch_metal_a8_hadamard_w4_gemv_live",
                "sign_bits buffer shorter than ceil(cols / 8)",
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "dispatch_metal_a8_hadamard_w4_gemv_live",
                "non-finite activation rejected",
            ));
        }
        for blk in w4.chunks_exact(18) {
            let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
            if (d_bits & 0x7C00) == 0x7C00 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "dispatch_metal_a8_hadamard_w4_gemv_live",
                    "non-finite FP16 block scale in W4 rejected",
                ));
            }
        }
        let (device, queue, shared_event) = default_device_and_queue()?;
        let lib = compile_library(&device, MSL_A8_HADAMARD_W4_GEMV_SOURCE)?;
        let pso = pipeline_from_library(&device, &lib, "tv_a8_hadamard_w4_gemv")?;

        let buf_w = create_shared_u8_buffer(&device, w4)?;
        let buf_x = create_shared_f32_buffer(&device, x)?;
        let dummy_signs = [0_u8; 4];
        let buf_signs =
            create_shared_u8_buffer(&device, if use_signs { sign_bits } else { &dummy_signs })?;
        let buf_y = alloc_shared_buffer(&device, rows * core::mem::size_of::<f32>())?;
        let params = DsA8HadamardW4Params {
            rows: rows as u32,
            cols: cols as u32,
            act_mode,
            use_signs: u32::from(use_signs),
        };
        dispatch_with_shared_event(
            &device,
            &queue,
            &shared_event,
            &pso,
            &[&*buf_w, &*buf_x, &*buf_signs, &*buf_y],
            core::ptr::from_ref(&params).cast::<c_void>(),
            core::mem::size_of::<DsA8HadamardW4Params>(),
            4,
            MtlSize {
                width: rows.div_ceil(4),
                height: 1,
                depth: 1,
            },
            MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            },
            1,
            &buf_y,
            rows,
            "tv_a8_hadamard_w4_gemv",
        )
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
    use tensvode_quant_codec::Ih4SwarTensor;

    use super::{
        MetalLiveQuantDispatchReceipt, classify_metal_pair_tier, prepare_ih4_batch,
        validate_mxfp4_inputs,
    };
    use crate::metal_quant_provider::MetalBufferLeaseGuard;

    fn unsupported(ctx: &'static str) -> CoreError {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            ctx,
            "live Metal GPU quant execution requires macOS/iOS with feature = \"metal\"",
        )
    }

    pub fn compile_all_ds_quant_msl_pipelines() -> CoreResult<Vec<(&'static str, u32)>> {
        Err(unsupported("compile_all_ds_quant_msl_pipelines"))
    }

    pub fn dispatch_metal_ih4_swar_gemv_live(
        rows_encoded: &[Ih4SwarTensor],
        x_f16: &[u16],
        _lease_guard: Option<&mut MetalBufferLeaseGuard>,
    ) -> CoreResult<MetalLiveQuantDispatchReceipt> {
        let _ = prepare_ih4_batch(rows_encoded, x_f16)?;
        Err(unsupported("dispatch_metal_ih4_swar_gemv_live"))
    }

    pub fn dispatch_metal_mxfp4_ue8m0_gemv_live(
        w_packed: &[u8],
        w_scales: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> CoreResult<MetalLiveQuantDispatchReceipt> {
        let _ = validate_mxfp4_inputs(w_packed, w_scales, x, rows, cols)?;
        Err(unsupported("dispatch_metal_mxfp4_ue8m0_gemv_live"))
    }

    pub fn dispatch_metal_pair_gemv_live(
        _packed_idx: &[u8],
        _codebook_f16: &[[u16; 2]],
        _row_scales_f16: &[u16],
        _x_f16: &[u16],
        _rows: usize,
        _cols: usize,
        bits_per_pair: u8,
    ) -> CoreResult<MetalLiveQuantDispatchReceipt> {
        let _ = classify_metal_pair_tier(bits_per_pair, 16)?;
        Err(unsupported("dispatch_metal_pair_gemv_live"))
    }

    pub fn dispatch_metal_iq2_s_gemv_live(
        _w_iq2s: &[u8],
        _x: &[f32],
        _rows: usize,
        _cols: usize,
    ) -> CoreResult<MetalLiveQuantDispatchReceipt> {
        Err(unsupported("dispatch_metal_iq2_s_gemv_live"))
    }

    pub fn dispatch_metal_a8_hadamard_w4_gemv_live(
        _w4: &[u8],
        _x: &[f32],
        _sign_bits: &[u8],
        _rows: usize,
        _cols: usize,
        _act_mode: u32,
        _use_signs: bool,
    ) -> CoreResult<MetalLiveQuantDispatchReceipt> {
        Err(unsupported("dispatch_metal_a8_hadamard_w4_gemv_live"))
    }
}

pub use imp::{
    compile_all_ds_quant_msl_pipelines, dispatch_metal_a8_hadamard_w4_gemv_live,
    dispatch_metal_ih4_swar_gemv_live, dispatch_metal_iq2_s_gemv_live,
    dispatch_metal_mxfp4_ue8m0_gemv_live, dispatch_metal_pair_gemv_live,
};

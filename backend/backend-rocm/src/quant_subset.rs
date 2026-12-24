//! Native AMD ROCm / HIP operators & hardware gate for `tv.sym_int4_v1` (`G=32`).
//!
//! Compiles and launches header-free HIP C++ kernels (`tv_rocm_sym_int4_g32_gemv_w4a16`,
//! `tv_rocm_sym_int4_g32_gemm_w4a16`, `tv_rocm_sym_int4_g32_table_gather`), binds every completion
//! receipt to a genuine monotonic kernel/event nonce recorded by the live [`RocmBackendHandle`],
//! requires [`VerifiedHardwareToken`] for [`HardwareGateStatus::Pass`], rejects forged, zero,
//! cross-device, or simulated receipts fail-closed, and keeps driverless hosts honestly `Blocked`.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;
use tensvode_backend_core::ComputeBackend;
use tensvode_backend_device::{
    BackendKind, COMMON_SUBSET_FORMAT_ID, COMMON_SUBSET_GROUP_SIZE, CapabilityMaturityTier,
    ExecutionChannel, HardwareGateStatus, QuantKernelRegistration, QuantKernelTier, QuantMathKind,
    QuantPhase, QuantSubsetOp, SymInt4G32SubsetMatrix, VerifiedHardwareToken,
    detect_software_adapter, require_native_hardware_pass,
};
use tensvode_core_dtype::{DType, f16_to_f32};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{OpId, builtin_format_registry};

use crate::RocmBackendHandle;
use crate::hip_ffi::HIP_SUCCESS;
use crate::hip_memory::{HipDeviceBuffer, validate_positive_dim_u32};
use crate::hip_module::HipKernelLaunchConfig;
use crate::hip_probe::{RocmArchProfile, probe_rocm_host};
use crate::hip_queue::{HipStream, combine_primary_and_cleanup};
use crate::rocm_kernels::ROCM_DEVICE_PRELUDE_CPP;

pub const ROCM_SYM_INT4_MODULE_LABEL: &str = "tv_rocm_sym_int4_g32_v1";

pub const ROCM_SYM_INT4_KERNEL_NAMES: &[&str] = &[
    "tv_rocm_sym_int4_g32_gemv_w4a16",
    "tv_rocm_sym_int4_g32_gemm_w4a16",
    "tv_rocm_sym_int4_g32_table_gather",
];

const ROCM_SYM_INT4_BODY_CPP: &str = r#"
extern "C" __global__ void tv_rocm_sym_int4_g32_gemv_w4a16(
    const unsigned char* __restrict__ packed_codes,
    const unsigned short* __restrict__ scales_f16,
    const unsigned short* __restrict__ x_f16,
    const float* __restrict__ bias_f32,
    float* __restrict__ y_f32,
    unsigned int out_rows,
    unsigned int in_cols,
    unsigned int groups_per_row,
    unsigned int has_bias
) {
    unsigned int row = blockIdx.x;
    if (row >= out_rows) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ double s_acc[256];
    double acc = 0.0;
    for (unsigned int g = tid; g < groups_per_row; g += blockDim.x) {
        unsigned long long g_idx = (unsigned long long)row * groups_per_row + g;
        double scale = (double)tv_f16_to_f32(scales_f16[g_idx]);
        const unsigned char* raw = packed_codes + g_idx * 16ull;
        unsigned int base_col = g * 32u;
        unsigned int rem = in_cols - base_col;
        unsigned int valid_len = (rem < 32u) ? rem : 32u;
        double g_sum = 0.0;
        for (unsigned int pos = 0u; pos < valid_len; ++pos) {
            unsigned char byte = raw[pos >> 1];
            unsigned int nib = ((pos & 1u) == 0u) ? (byte & 0x0fu) : ((byte >> 4) & 0x0fu);
            int q = ((nib & 0x08u) != 0u) ? ((int)nib - 16) : (int)nib;
            g_sum += (double)q * (double)tv_f16_to_f32(x_f16[base_col + pos]);
        }
        acc += g_sum * scale;
    }
    s_acc[tid] = acc;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            s_acc[tid] += s_acc[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        double tot = s_acc[0];
        if (has_bias != 0u && bias_f32 != 0) {
            tot += (double)bias_f32[row];
        }
        y_f32[row] = (float)tot;
    }
}

extern "C" __global__ void tv_rocm_sym_int4_g32_gemm_w4a16(
    const unsigned char* __restrict__ packed_codes,
    const unsigned short* __restrict__ scales_f16,
    const unsigned short* __restrict__ x_f16,
    const float* __restrict__ bias_f32,
    float* __restrict__ y_f32,
    unsigned int batch_m,
    unsigned int out_rows,
    unsigned int in_cols,
    unsigned int groups_per_row,
    unsigned int has_bias
) {
    unsigned int col = blockIdx.x;
    unsigned int row_m = blockIdx.y;
    if (col >= out_rows || row_m >= batch_m) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ double s_acc[256];
    const unsigned short* x_row = x_f16 + (unsigned long long)row_m * in_cols;
    double acc = 0.0;
    for (unsigned int g = tid; g < groups_per_row; g += blockDim.x) {
        unsigned long long g_idx = (unsigned long long)col * groups_per_row + g;
        double scale = (double)tv_f16_to_f32(scales_f16[g_idx]);
        const unsigned char* raw = packed_codes + g_idx * 16ull;
        unsigned int base_col = g * 32u;
        unsigned int rem = in_cols - base_col;
        unsigned int valid_len = (rem < 32u) ? rem : 32u;
        double g_sum = 0.0;
        for (unsigned int pos = 0u; pos < valid_len; ++pos) {
            unsigned char byte = raw[pos >> 1];
            unsigned int nib = ((pos & 1u) == 0u) ? (byte & 0x0fu) : ((byte >> 4) & 0x0fu);
            int q = ((nib & 0x08u) != 0u) ? ((int)nib - 16) : (int)nib;
            g_sum += (double)q * (double)tv_f16_to_f32(x_row[base_col + pos]);
        }
        acc += g_sum * scale;
    }
    s_acc[tid] = acc;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            s_acc[tid] += s_acc[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        double tot = s_acc[0];
        if (has_bias != 0u && bias_f32 != 0) {
            tot += (double)bias_f32[col];
        }
        y_f32[(unsigned long long)row_m * out_rows + col] = (float)tot;
    }
}

extern "C" __global__ void tv_rocm_sym_int4_g32_table_gather(
    const unsigned char* __restrict__ packed_codes,
    const unsigned short* __restrict__ scales_f16,
    const unsigned int* __restrict__ indices,
    float* __restrict__ out_f32,
    unsigned int* __restrict__ oob_flag,
    unsigned int gather_count,
    unsigned int table_rows,
    unsigned int in_cols,
    unsigned int groups_per_row
) {
    unsigned int g_row = blockIdx.x;
    if (g_row >= gather_count) { return; }
    unsigned int table_idx = indices[g_row];
    if (table_idx >= table_rows) {
        if (threadIdx.x == 0u && oob_flag != 0) {
            *oob_flag = 1u;
        }
        return;
    }
    float* dst_row = out_f32 + (unsigned long long)g_row * in_cols;
    for (unsigned int c = threadIdx.x; c < in_cols; c += blockDim.x) {
        unsigned int g = c >> 5;
        unsigned int pos = c & 31u;
        unsigned long long g_idx = (unsigned long long)table_idx * groups_per_row + g;
        float scale = tv_f16_to_f32(scales_f16[g_idx]);
        unsigned char byte = packed_codes[g_idx * 16ull + (pos >> 1)];
        unsigned int nib = ((pos & 1u) == 0u) ? (byte & 0x0fu) : ((byte >> 4) & 0x0fu);
        int q = ((nib & 0x08u) != 0u) ? ((int)nib - 16) : (int)nib;
        dst_row[c] = (float)q * scale;
    }
}
"#;

#[must_use]
pub fn build_rocm_sym_int4_kernels_source() -> String {
    let mut s =
        String::with_capacity(ROCM_DEVICE_PRELUDE_CPP.len() + ROCM_SYM_INT4_BODY_CPP.len() + 8);
    s.push_str(ROCM_DEVICE_PRELUDE_CPP);
    s.push('\n');
    s.push_str(ROCM_SYM_INT4_BODY_CPP);
    s
}

/// Hardware queue completion receipt backed by `hipEvent_t` synchronization and bound to a
/// monotonic kernel/event nonce issued by a live [`RocmBackendHandle`].
///
/// Private fields prevent external callers from forging receipts via struct literals.
#[derive(Clone, Debug, PartialEq)]
pub struct RocmQueueCompletionReceipt {
    backend_instance_id: u64,
    completion_nonce: u64,
    device_ordinal: u16,
    is_simulated: bool,
    op_label: String,
    kernel_name: String,
    code_sha256_hex: String,
    stream_handle: u64,
    start_event: u64,
    end_event: u64,
    hip_event_synchronized: bool,
    elapsed_ms: f32,
    hip_status: i32,
    arch_profile: RocmArchProfile,
    adapter_name: String,
}

/// Backwards-compatible alias for [`RocmQueueCompletionReceipt`].
pub type HipEventReceipt = RocmQueueCompletionReceipt;

impl RocmQueueCompletionReceipt {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_live(
        backend_instance_id: u64,
        completion_nonce: u64,
        device_ordinal: u16,
        is_simulated: bool,
        op_label: impl Into<String>,
        kernel_name: impl Into<String>,
        code_sha256_hex: impl Into<String>,
        stream_handle: u64,
        start_event: u64,
        end_event: u64,
        hip_event_synchronized: bool,
        elapsed_ms: f32,
        hip_status: i32,
        arch_profile: RocmArchProfile,
        adapter_name: impl Into<String>,
    ) -> Self {
        Self {
            backend_instance_id,
            completion_nonce,
            device_ordinal,
            is_simulated,
            op_label: op_label.into(),
            kernel_name: kernel_name.into(),
            code_sha256_hex: code_sha256_hex.into(),
            stream_handle,
            start_event,
            end_event,
            hip_event_synchronized,
            elapsed_ms,
            hip_status,
            arch_profile,
            adapter_name: adapter_name.into(),
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_forged_fields_for_test(
        backend_instance_id: u64,
        completion_nonce: u64,
        device_ordinal: u16,
        is_simulated: bool,
        stream_handle: u64,
        start_event: u64,
        end_event: u64,
        hip_event_synchronized: bool,
        elapsed_ms: f32,
        hip_status: i32,
        arch_profile: RocmArchProfile,
        adapter_name: impl Into<String>,
        code_sha256_hex: impl Into<String>,
    ) -> Self {
        Self {
            backend_instance_id,
            completion_nonce,
            device_ordinal,
            is_simulated,
            op_label: "forged".to_string(),
            kernel_name: "forged".to_string(),
            code_sha256_hex: code_sha256_hex.into(),
            stream_handle,
            start_event,
            end_event,
            hip_event_synchronized,
            elapsed_ms,
            hip_status,
            arch_profile,
            adapter_name: adapter_name.into(),
        }
    }

    #[must_use]
    pub const fn backend_instance_id(&self) -> u64 {
        self.backend_instance_id
    }

    #[must_use]
    pub const fn completion_nonce(&self) -> u64 {
        self.completion_nonce
    }

    #[must_use]
    pub const fn device_ordinal(&self) -> u16 {
        self.device_ordinal
    }

    #[must_use]
    pub const fn is_simulated(&self) -> bool {
        self.is_simulated
    }

    #[must_use]
    pub fn op_label(&self) -> &str {
        &self.op_label
    }

    #[must_use]
    pub fn kernel_name(&self) -> &str {
        &self.kernel_name
    }

    #[must_use]
    pub fn code_sha256_hex(&self) -> &str {
        &self.code_sha256_hex
    }

    #[must_use]
    pub const fn stream_handle(&self) -> u64 {
        self.stream_handle
    }

    #[must_use]
    pub const fn elapsed_ms(&self) -> f32 {
        self.elapsed_ms
    }

    #[must_use]
    pub const fn arch_profile(&self) -> RocmArchProfile {
        self.arch_profile
    }

    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Structural non-simulated check (call [`RocmBackendHandle::verify_native_receipt`] to also
    /// verify authentic monotonic nonce provenance against the live backend ledger).
    #[must_use]
    pub fn is_verified_hardware_completion(&self) -> bool {
        !self.is_simulated
            && self.backend_instance_id != 0
            && self.completion_nonce != 0
            && !self.code_sha256_hex.is_empty()
            && self.hip_status == HIP_SUCCESS
            && self.hip_event_synchronized
            && self.stream_handle != 0
            && self.start_event != 0
            && self.end_event != 0
            && self.elapsed_ms.is_finite()
            && self.elapsed_ms >= 0.0
            && self.arch_profile != RocmArchProfile::UnknownGfx
            && detect_software_adapter(&self.adapter_name).is_none()
    }
}

/// Honest gate evaluation summary for ROCm quantized subset execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmQuantGateReport {
    pub status: HardwareGateStatus,
    pub adapter_name: String,
    pub arch_profile: RocmArchProfile,
    pub software_adapter_marker: Option<&'static str>,
    pub format_id: &'static str,
    pub group_size: usize,
    pub detail: String,
}

/// Output paired with honest status classification, verified receipt, and optional hardware token.
#[derive(Clone, Debug, PartialEq)]
pub struct RocmQuantSubsetOutcome {
    pub status: HardwareGateStatus,
    pub op: QuantSubsetOp,
    pub values: Vec<f32>,
    pub event_receipt: Option<RocmQueueCompletionReceipt>,
    pub verified_hardware_token: Option<VerifiedHardwareToken>,
}

/// Live HIP GPU executor for `tv.sym_int4_v1` (`G=32`) W4A16 GEMV, GEMM, and `table.gather`.
#[derive(Clone, Debug)]
pub struct RocmSymInt4SubsetExecutor {
    backend: RocmBackendHandle,
}

impl RocmSymInt4SubsetExecutor {
    #[must_use]
    pub const fn new(backend: RocmBackendHandle) -> Self {
        Self { backend }
    }

    #[must_use]
    pub const fn backend(&self) -> &RocmBackendHandle {
        &self.backend
    }

    fn classify_outcome(
        &self,
        op: QuantSubsetOp,
        values: Vec<f32>,
        receipt: RocmQueueCompletionReceipt,
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        if self.backend.is_simulated() || receipt.is_simulated() {
            return Ok(RocmQuantSubsetOutcome {
                status: HardwareGateStatus::Simulated,
                op,
                values,
                event_receipt: Some(receipt),
                verified_hardware_token: None,
            });
        }
        let token = self.backend.verify_native_receipt(&receipt)?;
        Ok(RocmQuantSubsetOutcome {
            status: HardwareGateStatus::Pass,
            op,
            values,
            event_receipt: Some(receipt),
            verified_hardware_token: Some(token),
        })
    }

    /// Strict native verification requiring `HardwareGateStatus::Pass` + [`VerifiedHardwareToken`].
    /// Fails closed on simulated/mock drivers, driverless hosts, or forged receipts.
    pub fn verify_native_pass_outcome(
        &self,
        outcome: &RocmQuantSubsetOutcome,
    ) -> CoreResult<VerifiedHardwareToken> {
        require_native_hardware_pass(
            "backend-rocm::sym_int4_v1",
            &self.backend.descriptor().name,
            outcome.status,
            "strict native Q30 hardware gate requires non-simulated AMD GPU execution",
        )?;
        let receipt = outcome.event_receipt.as_ref().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "RocmSymInt4SubsetExecutor::verify_native_pass_outcome",
                "missing RocmQueueCompletionReceipt on claimed native PASS outcome",
            )
        })?;
        self.backend.verify_native_receipt(receipt)
    }

    /// Executes `tv_rocm_sym_int4_g32_gemv_w4a16` (`W[N, K] * x_f16[K] + bias -> y_f32[N]`) on HIP.
    #[cfg(unix)]
    pub fn execute_gemv_w4a16(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        bias: Option<&[f32]>,
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        weights.validate()?;
        if x_f16.len() != weights.in_cols {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv_rocm_sym_int4_g32_gemv_w4a16",
                format!("x_f16 len {} != in_cols {}", x_f16.len(), weights.in_cols),
            ));
        }
        if x_f16.iter().any(|&b| !f16_to_f32(b).is_finite()) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "tv_rocm_sym_int4_g32_gemv_w4a16",
                "non-finite FP16 activation rejected",
            ));
        }
        if let Some(b) = bias {
            if b.len() != weights.out_rows {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "tv_rocm_sym_int4_g32_gemv_w4a16",
                    "bias length mismatch",
                ));
            }
            if b.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "tv_rocm_sym_int4_g32_gemv_w4a16",
                    "non-finite FP32 bias rejected",
                ));
            }
        }
        let n_u32 = validate_positive_dim_u32(weights.out_rows, "Q30 out_rows exceeds u32")?;
        let k_u32 = validate_positive_dim_u32(weights.in_cols, "Q30 in_cols exceeds u32")?;
        let gpr_u32 =
            validate_positive_dim_u32(weights.groups_per_row, "Q30 groups_per_row exceeds u32")?;

        self.backend
            .ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
        let drv = self.backend.live_driver()?;
        let ordinal = self.backend.device_ordinal();
        let src = build_rocm_sym_int4_kernels_source();
        let module = self.backend.get_or_load_module(
            ROCM_SYM_INT4_MODULE_LABEL,
            &src,
            ROCM_SYM_INT4_KERNEL_NAMES,
        )?;

        let stream = HipStream::new(Arc::clone(drv), ordinal)?;
        let d_codes =
            HipDeviceBuffer::from_host_bytes(Arc::clone(drv), ordinal, &weights.packed_codes)?;
        let d_scales =
            HipDeviceBuffer::from_host_bytes(Arc::clone(drv), ordinal, &weights.scales_f16_le)?;
        let d_x = HipDeviceBuffer::from_u16_slice(Arc::clone(drv), ordinal, x_f16)?;
        let d_bias = match bias {
            Some(b) => Some(HipDeviceBuffer::from_f32_slice(
                Arc::clone(drv),
                ordinal,
                b,
            )?),
            None => None,
        };
        let d_y = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, weights.out_rows * 4)?;

        let op_res = (|| -> CoreResult<(Vec<f32>, RocmQueueCompletionReceipt)> {
            let mut p_c = d_codes.device_ptr_u64();
            let mut p_s = d_scales.device_ptr_u64();
            let mut p_x = d_x.device_ptr_u64();
            let mut p_b = d_bias
                .as_ref()
                .map_or(0_u64, HipDeviceBuffer::device_ptr_u64);
            let mut p_y = d_y.device_ptr_u64();
            let (mut nr, mut kc, mut gpr) = (n_u32, k_u32, gpr_u32);
            let mut has_b = u32::from(d_bias.is_some());
            let mut params: [*mut c_void; 9] = [
                (&raw mut p_c).cast(),
                (&raw mut p_s).cast(),
                (&raw mut p_x).cast(),
                (&raw mut p_b).cast(),
                (&raw mut p_y).cast(),
                (&raw mut nr).cast(),
                (&raw mut kc).cast(),
                (&raw mut gpr).cast(),
                (&raw mut has_b).cast(),
            ];
            let cfg = HipKernelLaunchConfig::new_1d(n_u32, 256, 0)?;
            // SAFETY: `params` matches `tv_rocm_sym_int4_g32_gemv_w4a16`.
            let launch = unsafe {
                module.launch_timed("tv_rocm_sym_int4_g32_gemv_w4a16", cfg, &stream, &mut params)?
            };
            let receipt = self
                .backend
                .record_timed_launch("q30.sym_int4_g32.gemv_w4a16", &launch);
            let values = d_y.read_f32_vec(weights.out_rows)?;
            Ok((values, receipt))
        })();

        let mut cleanup = Vec::new();
        if let Err(e) = d_y.close() {
            cleanup.push(e);
        }
        if let Some(db) = d_bias
            && let Err(e) = db.close()
        {
            cleanup.push(e);
        }
        if let Err(e) = d_x.close() {
            cleanup.push(e);
        }
        if let Err(e) = d_scales.close() {
            cleanup.push(e);
        }
        if let Err(e) = d_codes.close() {
            cleanup.push(e);
        }
        if let Err(e) = stream.close() {
            cleanup.push(e);
        }
        let (values, receipt) = combine_primary_and_cleanup(op_res, cleanup)?;
        self.classify_outcome(QuantSubsetOp::SymInt4G32Gemv, values, receipt)
    }

    /// Executes `tv_rocm_sym_int4_g32_gemm_w4a16` (`X_f16[M, K] * W[N, K]^T + bias -> Y_f32[M, N]`)
    /// using a 2D `(col = 0..N, row = 0..M)` HIP grid.
    #[cfg(unix)]
    pub fn execute_gemm_w4a16(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        batch_m: usize,
        bias: Option<&[f32]>,
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        weights.validate()?;
        if batch_m == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv_rocm_sym_int4_g32_gemm_w4a16",
                "batch_m must be non-zero",
            ));
        }
        let exp_x = batch_m.checked_mul(weights.in_cols).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv_rocm_sym_int4_g32_gemm_w4a16",
                "batch_m * in_cols overflow",
            )
        })?;
        let out_elems = batch_m.checked_mul(weights.out_rows).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv_rocm_sym_int4_g32_gemm_w4a16",
                "batch_m * out_rows overflow",
            )
        })?;
        if x_f16.len() != exp_x {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv_rocm_sym_int4_g32_gemm_w4a16",
                "x_f16 batch length mismatch",
            ));
        }
        if x_f16.iter().any(|&b| !f16_to_f32(b).is_finite()) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "tv_rocm_sym_int4_g32_gemm_w4a16",
                "non-finite FP16 batch activation rejected",
            ));
        }
        if let Some(b) = bias {
            if b.len() != weights.out_rows {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "tv_rocm_sym_int4_g32_gemm_w4a16",
                    "bias length mismatch",
                ));
            }
            if b.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "tv_rocm_sym_int4_g32_gemm_w4a16",
                    "non-finite FP32 bias rejected",
                ));
            }
        }
        let m_u32 = validate_positive_dim_u32(batch_m, "Q30 batch_m exceeds u32")?;
        let n_u32 = validate_positive_dim_u32(weights.out_rows, "Q30 out_rows exceeds u32")?;
        let k_u32 = validate_positive_dim_u32(weights.in_cols, "Q30 in_cols exceeds u32")?;
        let gpr_u32 =
            validate_positive_dim_u32(weights.groups_per_row, "Q30 groups_per_row exceeds u32")?;

        self.backend
            .ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
        let drv = self.backend.live_driver()?;
        let ordinal = self.backend.device_ordinal();
        let src = build_rocm_sym_int4_kernels_source();
        let module = self.backend.get_or_load_module(
            ROCM_SYM_INT4_MODULE_LABEL,
            &src,
            ROCM_SYM_INT4_KERNEL_NAMES,
        )?;

        let stream = HipStream::new(Arc::clone(drv), ordinal)?;
        let d_codes =
            HipDeviceBuffer::from_host_bytes(Arc::clone(drv), ordinal, &weights.packed_codes)?;
        let d_scales =
            HipDeviceBuffer::from_host_bytes(Arc::clone(drv), ordinal, &weights.scales_f16_le)?;
        let d_x = HipDeviceBuffer::from_u16_slice(Arc::clone(drv), ordinal, x_f16)?;
        let d_bias = match bias {
            Some(b) => Some(HipDeviceBuffer::from_f32_slice(
                Arc::clone(drv),
                ordinal,
                b,
            )?),
            None => None,
        };
        let d_y = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, out_elems * 4)?;

        let op_res = (|| -> CoreResult<(Vec<f32>, RocmQueueCompletionReceipt)> {
            let mut p_c = d_codes.device_ptr_u64();
            let mut p_s = d_scales.device_ptr_u64();
            let mut p_x = d_x.device_ptr_u64();
            let mut p_b = d_bias
                .as_ref()
                .map_or(0_u64, HipDeviceBuffer::device_ptr_u64);
            let mut p_y = d_y.device_ptr_u64();
            let (mut bm, mut nr, mut kc, mut gpr) = (m_u32, n_u32, k_u32, gpr_u32);
            let mut has_b = u32::from(d_bias.is_some());
            let mut params: [*mut c_void; 10] = [
                (&raw mut p_c).cast(),
                (&raw mut p_s).cast(),
                (&raw mut p_x).cast(),
                (&raw mut p_b).cast(),
                (&raw mut p_y).cast(),
                (&raw mut bm).cast(),
                (&raw mut nr).cast(),
                (&raw mut kc).cast(),
                (&raw mut gpr).cast(),
                (&raw mut has_b).cast(),
            ];
            let cfg = HipKernelLaunchConfig::new_2d(n_u32, m_u32, 256, 1, 0)?;
            // SAFETY: `params` matches `tv_rocm_sym_int4_g32_gemm_w4a16`.
            let launch = unsafe {
                module.launch_timed("tv_rocm_sym_int4_g32_gemm_w4a16", cfg, &stream, &mut params)?
            };
            let receipt = self
                .backend
                .record_timed_launch("q30.sym_int4_g32.gemm_w4a16", &launch);
            let values = d_y.read_f32_vec(out_elems)?;
            Ok((values, receipt))
        })();

        let mut cleanup = Vec::new();
        if let Err(e) = d_y.close() {
            cleanup.push(e);
        }
        if let Some(db) = d_bias
            && let Err(e) = db.close()
        {
            cleanup.push(e);
        }
        if let Err(e) = d_x.close() {
            cleanup.push(e);
        }
        if let Err(e) = d_scales.close() {
            cleanup.push(e);
        }
        if let Err(e) = d_codes.close() {
            cleanup.push(e);
        }
        if let Err(e) = stream.close() {
            cleanup.push(e);
        }
        let (values, receipt) = combine_primary_and_cleanup(op_res, cleanup)?;
        self.classify_outcome(QuantSubsetOp::SymInt4G32Gemm, values, receipt)
    }

    /// Executes `tv_rocm_sym_int4_g32_table_gather` (`indices[0..B] -> [B, K]`) with fail-closed
    /// host & device OOB bounds checking.
    #[cfg(unix)]
    pub fn execute_table_gather(
        &self,
        table: &SymInt4G32SubsetMatrix,
        indices: &[u32],
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        table.validate()?;
        if indices.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv_rocm_sym_int4_g32_table_gather",
                "gather indices slice must be non-empty",
            ));
        }
        for &idx in indices {
            if (idx as usize) >= table.out_rows {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "tv_rocm_sym_int4_g32_table_gather",
                    format!(
                        "gather index {idx} out of bounds for table with {} rows",
                        table.out_rows
                    ),
                ));
            }
        }
        let b_u32 = validate_positive_dim_u32(indices.len(), "Q30 gather_count exceeds u32")?;
        let rows_u32 = validate_positive_dim_u32(table.out_rows, "Q30 table_rows exceeds u32")?;
        let cols_u32 = validate_positive_dim_u32(table.in_cols, "Q30 in_cols exceeds u32")?;
        let gpr_u32 =
            validate_positive_dim_u32(table.groups_per_row, "Q30 groups_per_row exceeds u32")?;
        let out_elems = indices.len().checked_mul(table.in_cols).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv_rocm_sym_int4_g32_table_gather",
                "gather output element overflow",
            )
        })?;

        self.backend
            .ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
        let drv = self.backend.live_driver()?;
        let ordinal = self.backend.device_ordinal();
        let src = build_rocm_sym_int4_kernels_source();
        let module = self.backend.get_or_load_module(
            ROCM_SYM_INT4_MODULE_LABEL,
            &src,
            ROCM_SYM_INT4_KERNEL_NAMES,
        )?;

        let stream = HipStream::new(Arc::clone(drv), ordinal)?;
        let d_codes =
            HipDeviceBuffer::from_host_bytes(Arc::clone(drv), ordinal, &table.packed_codes)?;
        let d_scales =
            HipDeviceBuffer::from_host_bytes(Arc::clone(drv), ordinal, &table.scales_f16_le)?;
        let d_idx = HipDeviceBuffer::from_u32_slice(Arc::clone(drv), ordinal, indices)?;
        let d_out = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, out_elems * 4)?;
        let d_oob = HipDeviceBuffer::from_u32_slice(Arc::clone(drv), ordinal, &[0_u32])?;

        let op_res = (|| -> CoreResult<(Vec<f32>, RocmQueueCompletionReceipt)> {
            let mut p_c = d_codes.device_ptr_u64();
            let mut p_s = d_scales.device_ptr_u64();
            let mut p_i = d_idx.device_ptr_u64();
            let mut p_o = d_out.device_ptr_u64();
            let mut p_oob = d_oob.device_ptr_u64();
            let (mut gc, mut tr, mut kc, mut gpr) = (b_u32, rows_u32, cols_u32, gpr_u32);
            let mut params: [*mut c_void; 9] = [
                (&raw mut p_c).cast(),
                (&raw mut p_s).cast(),
                (&raw mut p_i).cast(),
                (&raw mut p_o).cast(),
                (&raw mut p_oob).cast(),
                (&raw mut gc).cast(),
                (&raw mut tr).cast(),
                (&raw mut kc).cast(),
                (&raw mut gpr).cast(),
            ];
            let cfg = HipKernelLaunchConfig::new_1d(b_u32, 256, 0)?;
            // SAFETY: `params` matches `tv_rocm_sym_int4_g32_table_gather`.
            let launch = unsafe {
                module.launch_timed(
                    "tv_rocm_sym_int4_g32_table_gather",
                    cfg,
                    &stream,
                    &mut params,
                )?
            };
            let receipt = self
                .backend
                .record_timed_launch("q30.sym_int4_g32.table_gather", &launch);
            let oob = d_oob.read_u32_vec(1)?;
            if oob.first().copied().unwrap_or(1) != 0 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "tv_rocm_sym_int4_g32_table_gather",
                    "device gather kernel flagged out-of-bounds row index",
                ));
            }
            let values = d_out.read_f32_vec(out_elems)?;
            Ok((values, receipt))
        })();

        let mut cleanup = Vec::new();
        if let Err(e) = d_oob.close() {
            cleanup.push(e);
        }
        if let Err(e) = d_out.close() {
            cleanup.push(e);
        }
        if let Err(e) = d_idx.close() {
            cleanup.push(e);
        }
        if let Err(e) = d_scales.close() {
            cleanup.push(e);
        }
        if let Err(e) = d_codes.close() {
            cleanup.push(e);
        }
        if let Err(e) = stream.close() {
            cleanup.push(e);
        }
        let (values, receipt) = combine_primary_and_cleanup(op_res, cleanup)?;
        self.classify_outcome(QuantSubsetOp::SymInt4G32TableGather, values, receipt)
    }
}

/// Minimum common quantized subset dispatcher for AMD ROCm / HIP (`tv.sym_int4_v1`), binding live
/// execution when a verified [`RocmBackendHandle`] is attached and reporting honest `Blocked` or
/// `Simulated` status otherwise.
#[derive(Clone, Debug)]
pub struct RocmQuantSubsetDispatcher {
    adapter_name: String,
    arch_profile: RocmArchProfile,
    live_backend: Option<RocmBackendHandle>,
    status: HardwareGateStatus,
    software_marker: Option<&'static str>,
    reason: String,
}

impl RocmQuantSubsetDispatcher {
    /// Probes the current host truthfully via [`probe_rocm_host`] and attempts a strict live
    /// bootstrap self-test only when non-simulated AMD hardware is present.
    #[must_use]
    pub fn probe_host() -> Self {
        let host = probe_rocm_host();
        if host.is_simulated {
            let name = host
                .devices
                .first()
                .map_or_else(|| "simulated-rocm-driver".to_string(), |d| d.name.clone());
            let prof = host
                .devices
                .first()
                .map_or(RocmArchProfile::UnknownGfx, |d| d.arch_profile);
            return Self {
                adapter_name: name,
                arch_profile: prof,
                live_backend: None,
                status: HardwareGateStatus::Simulated,
                software_marker: Some("mock_hip_driver"),
                reason: "mock or software HIP driver detected; blocked from native PASS"
                    .to_string(),
            };
        }
        #[cfg(unix)]
        if !host.devices.is_empty()
            && let Ok(handle) = RocmBackendHandle::open_strict(0)
        {
            return Self::from_backend(handle);
        }
        Self::from_adapter(
            "unprobed-driverless-host",
            RocmArchProfile::UnknownGfx,
            false,
        )
    }

    /// Binds a dispatcher directly to a [`RocmBackendHandle`].
    #[must_use]
    pub fn from_backend(backend: RocmBackendHandle) -> Self {
        let adapter_name = backend.descriptor().name.clone();
        let arch_profile = backend.arch_profile();
        let software_marker = detect_software_adapter(&adapter_name);
        if backend.is_simulated() || software_marker.is_some() {
            return Self {
                adapter_name,
                arch_profile,
                live_backend: Some(backend),
                status: HardwareGateStatus::Simulated,
                software_marker: software_marker.or(Some("simulated_driver")),
                reason: "simulated or mock HIP handle".to_string(),
            };
        }
        if backend.verified_hardware_token().is_ok() {
            Self {
                adapter_name: adapter_name.clone(),
                arch_profile,
                live_backend: Some(backend),
                status: HardwareGateStatus::Pass,
                software_marker: None,
                reason: format!("verified AMD ROCm GPU `{adapter_name}` ({arch_profile:?})"),
            }
        } else {
            Self {
                adapter_name,
                arch_profile,
                live_backend: None,
                status: HardwareGateStatus::Blocked,
                software_marker: None,
                reason: "ROCm handle has not passed live hardware self-test".to_string(),
            }
        }
    }

    /// Constructs a metadata-only dispatcher without a live verified handle.
    ///
    /// Note: Without a live [`RocmBackendHandle`] carrying a [`VerifiedHardwareToken`],
    /// `live_driver_bound == true` without an attached backend remains `Blocked` for native
    /// execution so a raw boolean can never mint `HardwareGateStatus::Pass`.
    #[must_use]
    pub fn from_adapter(
        adapter_name: impl Into<String>,
        arch_profile: RocmArchProfile,
        _live_driver_bound: bool,
    ) -> Self {
        let adapter_name = adapter_name.into();
        let software_marker = detect_software_adapter(&adapter_name);
        let (status, reason) = if let Some(marker) = software_marker {
            (
                HardwareGateStatus::Simulated,
                format!("software adapter `{marker}` detected"),
            )
        } else {
            (
                HardwareGateStatus::Blocked,
                "no verified live RocmBackendHandle bound; refusing boolean-only PASS".to_string(),
            )
        };
        Self {
            adapter_name,
            arch_profile,
            live_backend: None,
            status,
            software_marker,
            reason,
        }
    }

    #[must_use]
    pub fn gate_report(&self) -> RocmQuantGateReport {
        RocmQuantGateReport {
            status: self.status,
            adapter_name: self.adapter_name.clone(),
            arch_profile: self.arch_profile,
            software_adapter_marker: self.software_marker,
            format_id: COMMON_SUBSET_FORMAT_ID,
            group_size: COMMON_SUBSET_GROUP_SIZE,
            detail: self.reason.clone(),
        }
    }

    /// Emits truthful 4-axis `QuantKernelRegistration` entries (reporting `NativeSubgroupAlu`
    /// scalar/LDS dequant kernels rather than unverified `NativeTensorCore`, and `CorrectnessVerified`
    /// rather than `HardwareMeasured`).
    pub fn kernel_registrations(&self) -> CoreResult<Vec<QuantKernelRegistration>> {
        let reg = builtin_format_registry();
        let _ = reg.resolve(COMMON_SUBSET_FORMAT_ID)?;
        let is_sim = self.status == HardwareGateStatus::Simulated;
        let is_live = self.status == HardwareGateStatus::Pass && self.live_backend.is_some();
        let arch_tag = self.arch_profile.arch_tag().to_string();
        let maturity = if is_live {
            CapabilityMaturityTier::CorrectnessVerified
        } else {
            CapabilityMaturityTier::Compilable
        };
        let actual_math = if is_sim {
            QuantMathKind::HostSimulation
        } else {
            QuantMathKind::NativeSubgroupAlu
        };

        Ok([
            (
                OpId::LinearGemvV1,
                QuantPhase::Decode,
                "rocm.sym_int4_g32.gemv_w4a16",
            ),
            (
                OpId::LinearGemmV1,
                QuantPhase::Prefill,
                "rocm.sym_int4_g32.gemm_w4a16",
            ),
            (
                OpId::TableGatherV1,
                QuantPhase::Prefill,
                "rocm.sym_int4_g32.table_gather",
            ),
        ]
        .into_iter()
        .map(|(op, phase, id)| QuantKernelRegistration {
            kernel_id: id.to_string(),
            backend: BackendKind::Rocm,
            op,
            phase,
            arch_tag: arch_tag.clone(),
            format_id: COMMON_SUBSET_FORMAT_ID.to_string(),
            group_size: COMMON_SUBSET_GROUP_SIZE as u32,
            accum_dtype: DType::FP32,
            actual_math,
            tier: QuantKernelTier::Tier0HardwareNative,
            supports_device_event: is_live,
            is_host_simulation: is_sim,
            maturity,
        })
        .collect())
    }

    /// Verifies that `receipt` is an authentic non-simulated completion nonce recorded in the
    /// attached live [`RocmBackendHandle`].
    pub fn verify_native_submission(
        &self,
        _op: QuantSubsetOp,
        receipt: &RocmQueueCompletionReceipt,
    ) -> CoreResult<RocmQuantGateReport> {
        require_native_hardware_pass(
            "backend-rocm",
            &self.adapter_name,
            self.status,
            &self.reason,
        )?;
        let backend = self.live_backend.as_ref().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "RocmQuantSubsetDispatcher::verify_native_submission",
                "no live RocmBackendHandle attached to verify receipt nonce",
            )
        })?;
        let _ = backend.verify_native_receipt(receipt)?;
        Ok(self.gate_report())
    }

    #[cfg(unix)]
    pub fn execute_native_gemv(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        bias: Option<&[f32]>,
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        require_native_hardware_pass(
            "backend-rocm",
            &self.adapter_name,
            self.status,
            &self.reason,
        )?;
        let backend = self.live_backend.as_ref().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "RocmQuantSubsetDispatcher::execute_native_gemv",
                "no live RocmBackendHandle attached",
            )
        })?;
        let exec = RocmSymInt4SubsetExecutor::new(backend.clone());
        let out = exec.execute_gemv_w4a16(weights, x_f16, bias)?;
        let _ = exec.verify_native_pass_outcome(&out)?;
        Ok(out)
    }

    #[cfg(unix)]
    pub fn execute_native_gemm(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        batch_m: usize,
        bias: Option<&[f32]>,
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        require_native_hardware_pass(
            "backend-rocm",
            &self.adapter_name,
            self.status,
            &self.reason,
        )?;
        let backend = self.live_backend.as_ref().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "RocmQuantSubsetDispatcher::execute_native_gemm",
                "no live RocmBackendHandle attached",
            )
        })?;
        let exec = RocmSymInt4SubsetExecutor::new(backend.clone());
        let out = exec.execute_gemm_w4a16(weights, x_f16, batch_m, bias)?;
        let _ = exec.verify_native_pass_outcome(&out)?;
        Ok(out)
    }

    #[cfg(unix)]
    pub fn execute_native_table_gather(
        &self,
        table: &SymInt4G32SubsetMatrix,
        indices: &[u32],
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        require_native_hardware_pass(
            "backend-rocm",
            &self.adapter_name,
            self.status,
            &self.reason,
        )?;
        let backend = self.live_backend.as_ref().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "RocmQuantSubsetDispatcher::execute_native_table_gather",
                "no live RocmBackendHandle attached",
            )
        })?;
        let exec = RocmSymInt4SubsetExecutor::new(backend.clone());
        let out = exec.execute_table_gather(table, indices)?;
        let _ = exec.verify_native_pass_outcome(&out)?;
        Ok(out)
    }

    pub fn execute_simulated_gemv(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        bias: Option<&[f32]>,
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        let values = weights.gemv_w4a16_reference(x_f16, bias)?;
        Ok(RocmQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32Gemv,
            values,
            event_receipt: None,
            verified_hardware_token: None,
        })
    }

    pub fn execute_simulated_gemm(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        batch_m: usize,
        bias: Option<&[f32]>,
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        let values = weights.gemm_w4a16_reference(x_f16, batch_m, bias)?;
        Ok(RocmQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32Gemm,
            values,
            event_receipt: None,
            verified_hardware_token: None,
        })
    }

    pub fn execute_simulated_table_gather(
        &self,
        table: &SymInt4G32SubsetMatrix,
        indices: &[u32],
    ) -> CoreResult<RocmQuantSubsetOutcome> {
        let values = table.table_gather_reference(indices)?;
        Ok(RocmQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32TableGather,
            values,
            event_receipt: None,
            verified_hardware_token: None,
        })
    }
}

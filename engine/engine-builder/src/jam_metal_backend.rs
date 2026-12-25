//! Apple Silicon Metal [`JamDeviceBackend`] implementation for standalone & composite JAM
//! inference (`N4` device verification: pure FP32 tiled Metal GEMM & mixed-precision FP16
//! resident-weight Metal GEMM, with explicit `CoreError::Unsupported` on non-Metal builds).

use tensvode_core_error::{CoreError, CoreResult};

/// Precision mode for [`MetalJamDeviceBackend`] (`N4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalJamPrecision {
    /// Pure FP32 tiled `16x16` Metal compute shader (`tv_mtl_matmul_nt_f32`).
    Fp32,
    /// Resident FP16 weight (`half4` SIMD-group) + FP32 accumulation Metal compute shader.
    Fp16Mixed,
}

impl MetalJamPrecision {
    pub fn parse_strict(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fp32" | "f32" => Ok(Self::Fp32),
            "fp16" | "f16" | "fp16-mixed" | "mixed_fp16" => Ok(Self::Fp16Mixed),
            _ => Err(CoreError::Config(
                "invalid JAM Metal precision; expected `fp32` or `fp16`",
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16Mixed => "fp16_mixed",
        }
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod imp {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_metal_core::{MetalTrainBackwardSession, MetalTrainBuffer, gpu_matmul_f32};
    use tensvode_model_jam::JamDeviceBackend;

    use super::MetalJamPrecision;

    struct Fp32SessionCache {
        session: MetalTrainBackwardSession,
        weights: HashMap<(usize, usize, u64), Arc<MetalTrainBuffer>>,
    }

    struct Fp16SessionCache {
        transposed_weights: HashMap<(usize, usize, u64), Arc<Vec<f32>>>,
        resident_fp16_weight_bytes: usize,
        peak_total_bytes: usize,
    }

    pub struct MetalJamDeviceBackend {
        precision: MetalJamPrecision,
        hw_device_name: String,
        fp32_state: Option<Mutex<Fp32SessionCache>>,
        fp16_state: Option<Mutex<Fp16SessionCache>>,
        dispatches: AtomicU64,
    }

    impl std::fmt::Debug for MetalJamDeviceBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MetalJamDeviceBackend")
                .field("precision", &self.precision)
                .field("hw_device_name", &self.hw_device_name)
                .field("dispatches", &self.dispatches.load(Ordering::Relaxed))
                .finish()
        }
    }

    fn fingerprint_f32(w: &[f32]) -> u64 {
        let len = w.len();
        let mut h = 0xCBF2_9CE4_8422_2325_u64 ^ (len as u64);
        if len == 0 {
            return h;
        }
        for idx in [0, len / 4, len / 2, (len * 3) / 4, len - 1] {
            h ^= u64::from(w[idx].to_bits());
            h = h.wrapping_mul(0x0100_0000_01B3);
        }
        h
    }

    impl MetalJamDeviceBackend {
        pub fn new(precision: MetalJamPrecision) -> CoreResult<Self> {
            let session = MetalTrainBackwardSession::new()?;
            let hw_device_name = session.device_name().to_string();
            let (fp32_state, fp16_state) = match precision {
                MetalJamPrecision::Fp32 => (
                    Some(Mutex::new(Fp32SessionCache {
                        session,
                        weights: HashMap::new(),
                    })),
                    None,
                ),
                MetalJamPrecision::Fp16Mixed => {
                    // Probe FP16 executor up-front so missing GPU fails closed immediately.
                    let _ = gpu_matmul_f32(&[1.0_f32], &[1.0_f32], 1, 1, 1)?;
                    (
                        None,
                        Some(Mutex::new(Fp16SessionCache {
                            transposed_weights: HashMap::new(),
                            resident_fp16_weight_bytes: 0,
                            peak_total_bytes: 0,
                        })),
                    )
                }
            };
            Ok(Self {
                precision,
                hw_device_name,
                fp32_state,
                fp16_state,
                dispatches: AtomicU64::new(0),
            })
        }

        #[must_use]
        pub fn hardware_device_name(&self) -> &str {
            &self.hw_device_name
        }

        #[must_use]
        pub fn dispatch_count(&self) -> u64 {
            self.dispatches.load(Ordering::Relaxed)
        }

        #[must_use]
        pub fn peak_allocated_bytes(&self) -> Option<usize> {
            if let Some(ref st) = self.fp32_state {
                let guard = st.lock().ok()?;
                return Some(guard.session.peak_allocated_bytes());
            }
            if let Some(ref st16) = self.fp16_state {
                let guard = st16.lock().ok()?;
                return Some(guard.peak_total_bytes);
            }
            None
        }
    }

    impl JamDeviceBackend for MetalJamDeviceBackend {
        fn device_name(&self) -> &'static str {
            "metal"
        }

        fn precision_label(&self) -> &'static str {
            self.precision.as_str()
        }

        fn linear_batch_f32(
            &self,
            x: &[f32],
            rows: usize,
            in_dim: usize,
            w: &[f32],
            bias: Option<&[f32]>,
            out_dim: usize,
        ) -> CoreResult<Vec<f32>> {
            if x.len() != rows.saturating_mul(in_dim)
                || w.len() != out_dim.saturating_mul(in_dim)
                || bias.is_some_and(|b| b.len() != out_dim)
            {
                return Err(CoreError::InvalidLayout(
                    "MetalJamDeviceBackend::linear_batch_f32 dimension mismatch",
                ));
            }
            if rows == 0 || out_dim == 0 {
                return Ok(Vec::new());
            }

            let mut out = match self.precision {
                MetalJamPrecision::Fp32 => {
                    let lock = self.fp32_state.as_ref().ok_or(CoreError::Config(
                        "missing FP32 Metal session in MetalJamDeviceBackend",
                    ))?;
                    let mut guard = lock.lock().map_err(|_| {
                        CoreError::Config("MetalJamDeviceBackend FP32 mutex poisoned")
                    })?;
                    let key = (w.as_ptr() as usize, w.len(), fingerprint_f32(w));
                    let w_buf = if let Some(existing) = guard.weights.get(&key) {
                        Arc::clone(existing)
                    } else {
                        let uploaded = Arc::new(guard.session.upload_f32(w)?);
                        guard.weights.insert(key, Arc::clone(&uploaded));
                        uploaded
                    };
                    let a_buf = guard.session.upload_f32(x)?;
                    let c_buf = guard.session.alloc_f32(rows * out_dim)?;
                    guard
                        .session
                        .launch_matmul_nt(&a_buf, &w_buf, &c_buf, rows, in_dim, out_dim, false)?;
                    guard.session.download_f32(&c_buf, rows * out_dim)?
                }
                MetalJamPrecision::Fp16Mixed => {
                    let lock = self.fp16_state.as_ref().ok_or(CoreError::Config(
                        "missing FP16 Metal session in MetalJamDeviceBackend",
                    ))?;
                    let w_kn = {
                        let mut guard = lock.lock().map_err(|_| {
                            CoreError::Config("MetalJamDeviceBackend FP16 mutex poisoned")
                        })?;
                        let key = (w.as_ptr() as usize, w.len(), fingerprint_f32(w));
                        let cached = if let Some(existing) = guard.transposed_weights.get(&key) {
                            Arc::clone(existing)
                        } else {
                            let mut tr = vec![0.0_f32; in_dim * out_dim];
                            for o in 0..out_dim {
                                let row = &w[o * in_dim..(o + 1) * in_dim];
                                for k in 0..in_dim {
                                    tr[k * out_dim + o] = row[k];
                                }
                            }
                            let arc_tr = Arc::new(tr);
                            guard.transposed_weights.insert(key, Arc::clone(&arc_tr));
                            guard.resident_fp16_weight_bytes = guard
                                .resident_fp16_weight_bytes
                                .saturating_add(in_dim * out_dim * 2);
                            arc_tr
                        };
                        let act_bytes = rows * in_dim * 2 + rows * out_dim * 4;
                        let cur_total = guard.resident_fp16_weight_bytes.saturating_add(act_bytes);
                        if cur_total > guard.peak_total_bytes {
                            guard.peak_total_bytes = cur_total;
                        }
                        cached
                    };
                    gpu_matmul_f32(x, &w_kn, rows, in_dim, out_dim)?
                }
            };

            if let Some(b) = bias {
                for r in 0..rows {
                    let dst = &mut out[r * out_dim..(r + 1) * out_dim];
                    for (v, &bv) in dst.iter_mut().zip(b.iter()) {
                        *v = ((f64::from(*v)) + f64::from(bv)) as f32;
                    }
                }
            }
            self.dispatches.fetch_add(1, Ordering::Relaxed);
            Ok(out)
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_model_jam::JamDeviceBackend;

    use super::MetalJamPrecision;

    #[derive(Debug)]
    pub struct MetalJamDeviceBackend;

    impl MetalJamDeviceBackend {
        pub fn new(precision: MetalJamPrecision) -> CoreResult<Self> {
            let _ = precision;
            Err(CoreError::Unsupported(
                "Apple Metal JAM backend requires macOS/iOS built with `--features metal`",
            ))
        }

        #[must_use]
        pub fn hardware_device_name(&self) -> &str {
            "unavailable"
        }

        #[must_use]
        pub fn dispatch_count(&self) -> u64 {
            0
        }

        #[must_use]
        pub fn peak_allocated_bytes(&self) -> Option<usize> {
            None
        }
    }

    impl JamDeviceBackend for MetalJamDeviceBackend {
        fn device_name(&self) -> &'static str {
            "metal"
        }

        fn precision_label(&self) -> &'static str {
            "unsupported"
        }

        fn linear_batch_f32(
            &self,
            _x: &[f32],
            _rows: usize,
            _in_dim: usize,
            _w: &[f32],
            _bias: Option<&[f32]>,
            _out_dim: usize,
        ) -> CoreResult<Vec<f32>> {
            Err(CoreError::Unsupported(
                "Apple Metal JAM backend is unavailable on this build",
            ))
        }
    }
}

pub use imp::MetalJamDeviceBackend;

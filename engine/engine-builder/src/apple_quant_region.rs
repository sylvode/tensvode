//! Safe Apple public-framework Neural Engine (ANE) quantized region boundary (`Q59`, §9.1).
//!
//! Enforces:
//! - Strict public Apple framework boundary (zero private Apple SPIs, zero non-Apple SDK coupling).
//! - Deterministic hardware/OS/framework fingerprint cache key (`TVQ1:apple_ane_region_cache`)
//!   invalidating compiled regions on SoC, OS, framework, graph, or binding changes.
//! - Async one-shot completion barrier (`AneOneShotCompletionBarrier`) guaranteeing exact-once
//!   result delivery and cooperative cancellation.
//! - Honest [`AneAttributionKind`] gating via `tensvode_quant_lowering::select_best_kernel`:
//!   absent hardware attribution evidence is reported honestly as
//!   [`AneAttributionKind::FrameworkUnattributed`] and rejects forced native ANE claims
//!   (`require_attributed_ane = true`) with `QuantErrorCode::KernelUnsupported` (exit 60).

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_lowering::{
    AneAttributionKind, CancelToken, Digest, ExecutionTier, FallbackPolicy, KernelKey, KernelPhase,
    ProviderKind, QuantCapabilitySnapshot, select_best_kernel,
};

/// Domain tag for Apple ANE compiled region cache keys (`TVQ1:apple_ane_region_cache`).
pub const APPLE_ANE_CACHE_KEY_DOMAIN: &str = "apple_ane_region_cache";

/// Public Apple frameworks permitted on the ANE region boundary (zero private SPI / non-Apple SDK).
pub const ALLOWED_APPLE_PUBLIC_FRAMEWORKS: &[&str] =
    &["CoreML", "Accelerate.BNNS", "MetalPerformanceShadersGraph"];

/// Hardware, OS, and public Apple framework fingerprint anchoring compiled ANE region caches.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ApplePlatformFingerprint {
    pub soc_model: String,
    pub os_version: String,
    pub framework_surface: String,
    pub framework_version: String,
    pub arch_tag: String,
}

impl ApplePlatformFingerprint {
    /// Validates non-empty fields, zero host-path leakage, and strict Apple public-framework
    /// membership (rejects private Apple SPIs or non-Apple SDKs with `KernelUnsupported` exit 60).
    pub fn validate(&self) -> CoreResult<()> {
        for (name, val) in [
            ("soc_model", &self.soc_model),
            ("os_version", &self.os_version),
            ("framework_surface", &self.framework_surface),
            ("framework_version", &self.framework_version),
            ("arch_tag", &self.arch_tag),
        ] {
            if val.trim().is_empty() || val.contains('/') || val.contains('\\') || val.contains('~')
            {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "ApplePlatformFingerprint::validate",
                    format!("invalid or host-path-leaking fingerprint field `{name}`"),
                ));
            }
        }
        if !ALLOWED_APPLE_PUBLIC_FRAMEWORKS.contains(&self.framework_surface.as_str()) {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "ApplePlatformFingerprint::validate",
                format!(
                    "disallowed or non-Apple framework surface `{}` (permitted: {:?})",
                    self.framework_surface, ALLOWED_APPLE_PUBLIC_FRAMEWORKS
                ),
            ));
        }
        Ok(())
    }

    /// Computes the deterministic cache key digest binding hardware/OS/framework fingerprint to
    /// `(region_graph_digest, binding_id, format_id, group_size, input_shape)`.
    pub fn region_cache_key(
        &self,
        region_graph_digest: Digest,
        binding_id: Digest,
        format_id: &str,
        group_size: u32,
        input_shape: &[usize],
    ) -> CoreResult<Digest> {
        self.validate()?;
        if format_id.is_empty() || group_size == 0 || input_shape.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ApplePlatformFingerprint::region_cache_key",
                "format_id, group_size, and input_shape must be non-empty/positive",
            ));
        }
        let mut buf = Vec::with_capacity(256);
        for s in [
            self.soc_model.as_str(),
            self.os_version.as_str(),
            self.framework_surface.as_str(),
            self.framework_version.as_str(),
            self.arch_tag.as_str(),
            format_id,
        ] {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        buf.extend_from_slice(region_graph_digest.as_bytes());
        buf.extend_from_slice(binding_id.as_bytes());
        buf.extend_from_slice(&group_size.to_le_bytes());
        buf.extend_from_slice(&(input_shape.len() as u64).to_le_bytes());
        for &d in input_shape {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        Ok(Digest::hash_domain(APPLE_ANE_CACHE_KEY_DOMAIN, &buf))
    }
}

/// Hardware placement attribution evidence observed from the Apple public framework (`Q59`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnePlacementEvidence {
    /// No hardware placement telemetry available — MUST be reported honestly as `FrameworkUnattributed`.
    None,
    /// Verified hardware placement counter proof confirming execution on the Apple Neural Engine.
    VerifiedHardwareCounter { counter_digest: Digest },
    /// Public framework reported GPU/CPU fallback away from ANE.
    NonAneFallbackObserved { reason: String },
}

impl AnePlacementEvidence {
    /// Maps raw placement evidence honestly to [`AneAttributionKind`].
    #[must_use]
    pub const fn to_attribution_kind(&self) -> AneAttributionKind {
        match self {
            Self::None => AneAttributionKind::FrameworkUnattributed,
            Self::VerifiedHardwareCounter { .. } => AneAttributionKind::ConfirmedAne,
            Self::NonAneFallbackObserved { .. } => AneAttributionKind::NonAneFallback,
        }
    }
}

/// Descriptor for one lowered quantized region submitted to [`AppleQuantRegionExecutor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppleQuantRegionSpec {
    pub region_id: String,
    pub region_graph_digest: Digest,
    pub binding_id: Digest,
    pub phase: KernelPhase,
    pub format_id: String,
    pub group_size: u32,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub placement_evidence: AnePlacementEvidence,
}

/// Compiled Apple region handle cached strictly under hardware/OS fingerprint key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledAneRegion {
    pub cache_key: Digest,
    pub region_id: String,
    pub kernel_id: String,
    pub attribution: AneAttributionKind,
    pub compile_epoch: u64,
}

/// Output and honest attribution receipt from executing an Apple quantized region.
#[derive(Clone, Debug, PartialEq)]
pub struct AneRegionExecutionReceipt {
    pub cache_key: Digest,
    pub cache_hit: bool,
    pub kernel_id: String,
    pub attribution: AneAttributionKind,
    pub output_values: Vec<f32>,
}

/// Bounded LRU compiled-region cache keyed strictly by hardware/OS fingerprint [`Digest`].
pub struct AneCompileCache {
    max_entries: usize,
    next_epoch: u64,
    entries: BTreeMap<Digest, CompiledAneRegion>,
    lru: VecDeque<Digest>,
}

impl AneCompileCache {
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            next_epoch: 1,
            entries: BTreeMap::new(),
            lru: VecDeque::new(),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&mut self, key: &Digest) -> Option<CompiledAneRegion> {
        let hit = self.entries.get(key).cloned()?;
        self.lru.retain(|k| k != key);
        self.lru.push_back(*key);
        Some(hit)
    }

    pub fn insert(&mut self, key: Digest, mut region: CompiledAneRegion) -> CompiledAneRegion {
        region.compile_epoch = self.next_epoch;
        self.next_epoch += 1;
        if !self.entries.contains_key(&key)
            && self.entries.len() >= self.max_entries
            && let Some(evict) = self.lru.pop_front()
        {
            self.entries.remove(&evict);
        }
        self.lru.retain(|k| k != &key);
        self.lru.push_back(key);
        self.entries.insert(key, region.clone());
        region
    }
}

/// Safe async one-shot completion barrier (`Q59`) guaranteeing exact-once result delivery,
/// duplicate-completion rejection, timeout handling, and cooperative cancellation.
pub struct AneOneShotCompletionBarrier<T> {
    state: Mutex<OneShotState<T>>,
    cv: Condvar,
}

struct OneShotState<T> {
    completed: bool,
    payload: Option<CoreResult<T>>,
    duplicate_attempts: usize,
}

impl<T> AneOneShotCompletionBarrier<T> {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(OneShotState {
                completed: false,
                payload: None,
                duplicate_attempts: 0,
            }),
            cv: Condvar::new(),
        })
    }

    /// Delivers the completion value AT MOST ONCE; any second call returns `SnapshotLeaseConflict`
    /// without overwriting the first result!
    pub fn complete_once(&self, value: CoreResult<T>) -> CoreResult<()> {
        let mut g = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if g.completed {
            g.duplicate_attempts += 1;
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "AneOneShotCompletionBarrier::complete_once",
                "one-shot completion barrier already completed; duplicate callback rejected",
            ));
        }
        g.completed = true;
        g.payload = Some(value);
        self.cv.notify_all();
        Ok(())
    }

    /// Waits until the one-shot barrier completes, `timeout` elapses, or `cancel` triggers.
    pub fn wait(&self, timeout: Duration, cancel: &CancelToken) -> CoreResult<T> {
        let deadline = Instant::now() + timeout;
        let mut g = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        loop {
            if cancel.is_cancelled() {
                return Err(CoreError::Cancelled("AneOneShotCompletionBarrier::wait"));
            }
            if g.completed {
                return g.payload.take().unwrap_or_else(|| {
                    Err(CoreError::quant(
                        QuantErrorCode::SnapshotLeaseConflict,
                        "AneOneShotCompletionBarrier::wait",
                        "one-shot completion payload already consumed",
                    ))
                });
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(CoreError::quant(
                    QuantErrorCode::IoAlignmentOrShortRead,
                    "AneOneShotCompletionBarrier::wait",
                    "timed out waiting on Apple ANE one-shot completion barrier",
                ));
            }
            let slice = (deadline - now).min(Duration::from_millis(2));
            let (next_g, _) = match self.cv.wait_timeout(g, slice) {
                Ok(res) => res,
                Err(p) => p.into_inner(),
            };
            g = next_g;
        }
    }

    #[must_use]
    pub fn duplicate_completion_attempts(&self) -> usize {
        match self.state.lock() {
            Ok(g) => g.duplicate_attempts,
            Err(p) => p.into_inner().duplicate_attempts,
        }
    }
}

/// Safe Apple public-framework ANE region executor with fingerprint cache and honest attribution.
pub struct AppleQuantRegionExecutor {
    fingerprint: ApplePlatformFingerprint,
    cache: Mutex<AneCompileCache>,
    completion_timeout: Duration,
}

impl AppleQuantRegionExecutor {
    pub fn new(
        fingerprint: ApplePlatformFingerprint,
        max_cache_entries: usize,
        completion_timeout: Duration,
    ) -> CoreResult<Self> {
        fingerprint.validate()?;
        Ok(Self {
            fingerprint,
            cache: Mutex::new(AneCompileCache::new(max_cache_entries)),
            completion_timeout: completion_timeout.max(Duration::from_millis(10)),
        })
    }

    #[must_use]
    pub fn fingerprint(&self) -> &ApplePlatformFingerprint {
        &self.fingerprint
    }

    #[must_use]
    pub fn cached_region_count(&self) -> usize {
        match self.cache.lock() {
            Ok(g) => g.len(),
            Err(p) => p.into_inner().len(),
        }
    }

    /// Compiles (or retrieves from hardware/OS-fingerprint cache) and executes `spec` through an
    /// async one-shot completion barrier, gating attribution strictly via `select_best_kernel`.
    ///
    /// When `spec.placement_evidence` is [`AnePlacementEvidence::None`], attribution is reported
    /// honestly as [`AneAttributionKind::FrameworkUnattributed`]; requesting
    /// `require_attributed_ane = true` MUST fail with `QuantErrorCode::KernelUnsupported` (exit 60).
    pub fn execute_region<F>(
        &self,
        spec: &AppleQuantRegionSpec,
        inputs: &[f32],
        fallback: FallbackPolicy,
        require_attributed_ane: bool,
        cancel: &CancelToken,
        compute_fn: F,
    ) -> CoreResult<AneRegionExecutionReceipt>
    where
        F: FnOnce(&[f32]) -> CoreResult<Vec<f32>> + Send + 'static,
    {
        cancel.check("AppleQuantRegionExecutor::execute_region")?;
        let attribution = spec.placement_evidence.to_attribution_kind();
        let cache_key = self.fingerprint.region_cache_key(
            spec.region_graph_digest,
            spec.binding_id,
            &spec.format_id,
            spec.group_size,
            &spec.input_shape,
        )?;

        // Gate via canonical `tensvode_quant_lowering::select_best_kernel` so unattributed forced
        // native ANE claims fail closed with `KernelUnsupported` (exit 60)!
        let kernel_id = format!(
            "apple_ane.{}.{}.g{}",
            self.fingerprint.framework_surface.to_ascii_lowercase(),
            spec.format_id,
            spec.group_size
        );
        let snapshot = QuantCapabilitySnapshot {
            device_fingerprint: format!(
                "{}:{}",
                self.fingerprint.soc_model, self.fingerprint.os_version
            ),
            provider: ProviderKind::AppleNeuralRegion,
            arch_tag: self.fingerprint.arch_tag.clone(),
            driver_version: format!(
                "{}-{}",
                self.fingerprint.framework_surface, self.fingerprint.framework_version
            ),
            kernels: vec![KernelKey {
                kernel_id: kernel_id.clone(),
                provider: ProviderKind::AppleNeuralRegion,
                phase: spec.phase,
                arch_tag: self.fingerprint.arch_tag.clone(),
                format_id: spec.format_id.clone(),
                group_size: spec.group_size,
                accum_dtype: "fp16_or_fp32".to_string(),
                actual_math: "apple_public_framework_region".to_string(),
                tier: ExecutionTier::Fused,
                tile_workspace_bytes: 0,
                supports_device_event: true,
                ane_attribution: Some(attribution),
            }],
            alignment_bytes: 16_384,
            is_simulated_adapter: false,
        };
        let selected = select_best_kernel(
            &snapshot,
            spec.phase,
            &spec.format_id,
            spec.group_size,
            fallback,
            require_attributed_ane,
        )?;

        // Check/populate hardware/OS-fingerprint cache.
        let (compiled, cache_hit) = {
            let mut cache = match self.cache.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if let Some(hit) = cache.get(&cache_key) {
                (hit, true)
            } else {
                let inserted = cache.insert(
                    cache_key,
                    CompiledAneRegion {
                        cache_key,
                        region_id: spec.region_id.clone(),
                        kernel_id: selected.kernel_id.clone(),
                        attribution,
                        compile_epoch: 0,
                    },
                );
                (inserted, false)
            }
        };

        // Dispatch through safe async one-shot completion barrier.
        let barrier = AneOneShotCompletionBarrier::<Vec<f32>>::new();
        let barrier_tx = Arc::clone(&barrier);
        let input_owned = inputs.to_vec();
        let handle = std::thread::spawn(move || {
            let res = compute_fn(&input_owned);
            let _ = barrier_tx.complete_once(res);
        });
        let output_values = barrier.wait(self.completion_timeout, cancel)?;
        let _ = handle.join();

        let expected_out_elems: usize = spec.output_shape.iter().copied().product();
        if expected_out_elems > 0 && output_values.len() != expected_out_elems {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "AppleQuantRegionExecutor::execute_region",
                format!(
                    "region output len {} != declared output_shape product {expected_out_elems}",
                    output_values.len()
                ),
            ));
        }

        Ok(AneRegionExecutionReceipt {
            cache_key,
            cache_hit,
            kernel_id: compiled.kernel_id,
            attribution,
            output_values,
        })
    }
}

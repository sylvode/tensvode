//! AMD ROCm / HIP accelerator integration for `Inkling2FusedRuntime` (`D10`, `D11`, `D16`, `D17`).
//!
//! Supports three explicit non-aliasing [`DeviceExecutionMode`] contracts:
//! - `Resident` (`"rocm-resident"`): all 24 physical layers' packed per-group-32 (`Group32Q4` /
//!   `Group32Q2`) MoE slabs, BF16 dense projections, loop controllers, LM-head, and `48` KV/conv
//!   slots reside on the target AMD GPU/APU (`MI300X` 192 GiB, `R9700` 32 GiB, `Strix Halo` UMA).
//! - `Streamed` (`"rocm-streamed"`): shared embeddings/LM-head + 2-layer double-buffered GPU DMA
//!   staging ring (`< 4 GiB` VRAM on `RX 9070 XT` 16 GiB) with non-zero H2D byte & DMA event
//!   accounting and zero silent CPU compute fallback.
//! - `Hybrid` (`"rocm-hybrid"`): dispatches the 6 heavy GEMV/MoE/controller/LM-head operators via
//!   [`Inkling2CausalComputeAccel`] while disclosing host CPU attention/short-conv stages.

use serde::{Deserialize, Serialize};
#[cfg(not(feature = "rocm"))]
use tensvode_backend_core::BackendKind;
use tensvode_backend_core::{
    BackendSelectionPolicy, DeviceExecutionMode, RequestedExecutionConfig,
};
use tensvode_core_error::{CoreError, CoreResult};

use crate::rocm_budget::RocmMemoryBudgetBreakdown;

/// Canonical runtime `causal_decode_device` label for a mounted ROCm engine (`D11`).
///
/// Never aliases `Streamed` or `Hybrid` as `"rocm-resident"`.
#[must_use]
pub const fn rocm_causal_device_label(mode: DeviceExecutionMode) -> &'static str {
    match mode {
        DeviceExecutionMode::Resident => "rocm-resident",
        DeviceExecutionMode::Streamed => "rocm-streamed",
        DeviceExecutionMode::Hybrid => "rocm-hybrid",
    }
}

/// Canonical `device_layout_tag` bound into the 8-axis [`crate::inkling2_rocm_kv::FusedCacheEpochKey`].
#[must_use]
pub fn rocm_device_layout_tag(
    arch_tag: &str,
    mode: DeviceExecutionMode,
    uma_zero_copy: bool,
) -> String {
    let mem_kind = if uma_zero_copy { "uma_zc" } else { "hbm_gddr" };
    format!(
        "rocm:{}:{}:{mem_kind}:ring1024_paged256",
        arch_tag.trim(),
        mode.as_str()
    )
}

/// Resolves [`RequestedExecutionConfig`] from `TV_BACKEND`, `TV_DEVICE_ORDINAL`, and
/// `TV_EXECUTION_MODE` when set in the process environment, failing closed on invalid values.
pub fn resolve_requested_execution_from_env() -> CoreResult<RequestedExecutionConfig> {
    let mut cfg = RequestedExecutionConfig::default();
    if let Ok(raw_backend) = std::env::var("TV_BACKEND") {
        let trimmed = raw_backend.trim();
        if !trimmed.is_empty() {
            cfg.backend = BackendSelectionPolicy::parse_strict(trimmed)?;
        }
    }
    if let Ok(raw_ord) = std::env::var("TV_DEVICE_ORDINAL") {
        let trimmed = raw_ord.trim();
        if !trimmed.is_empty() {
            cfg.device_ordinal = trimmed
                .parse::<u16>()
                .map_err(|_| CoreError::Config("invalid TV_DEVICE_ORDINAL; expected u16"))?;
        }
    }
    if let Ok(raw_mode) = std::env::var("TV_EXECUTION_MODE") {
        let trimmed = raw_mode.trim();
        if !trimmed.is_empty() {
            cfg.execution_mode = DeviceExecutionMode::parse_strict(trimmed)?;
            cfg.execution_mode_explicit = true;
        }
    }
    Ok(cfg)
}

/// Live telemetry & hardware provenance snapshot for a mounted ROCm `Inkling-2` engine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmRuntimeTelemetry {
    pub device_ordinal: u16,
    pub arch_tag: String,
    pub device_name: String,
    pub wavefront_width: u32,
    pub is_unified_memory_apu: bool,
    pub uma_zero_copy_active: bool,
    pub execution_mode_label: &'static str,
    pub layout_tag: String,
    pub budget: RocmMemoryBudgetBreakdown,
    pub queue_event_completions: u64,
    pub streamed_h2d_bytes: u64,
    pub dma_event_completions: u64,
    pub hybrid_cpu_stages: Vec<&'static str>,
}

/// Fails closed when `--backend rocm` is explicitly requested on a build without `feature = "rocm"`.
#[cfg(not(feature = "rocm"))]
pub fn reject_explicit_rocm_without_feature(exec_cfg: RequestedExecutionConfig) -> CoreResult<()> {
    if exec_cfg.backend == BackendSelectionPolicy::Explicit(BackendKind::Rocm) {
        return Err(CoreError::Unsupported(
            "explicit --backend rocm requested, but tensvode-engine-builder was compiled without `rocm` feature (silent CPU fallback forbidden)",
        ));
    }
    Ok(())
}

#[cfg(feature = "rocm")]
mod rocm_glue {
    use std::collections::VecDeque;

    use tensvode_backend_core::{
        BackendKind, BackendSelectionPolicy, DeviceExecutionMode, ExecutionChannel,
        RequestedExecutionConfig,
    };
    use tensvode_backend_rocm::{
        AmdRocmArchProfile, RocmBackendHandle, RocmDeviceProbeInfo, RocmHostProbeReport,
        RocmInkling2CausalResident, RocmInkling2DeviceKvState, RocmInkling2GlobalWeightsRef,
        RocmInkling2KvSnapshot, RocmInkling2LayerRef, RocmInkling2LoopCtrlRef,
        RocmInkling2ModelSpec, probe_rocm_host,
    };
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_engine_core::realtime::CancellationToken;
    use tensvode_model_head::{JevMoRDecisionHead, ZeroInitGatedWritebackModule};

    use super::{RocmRuntimeTelemetry, rocm_causal_device_label, rocm_device_layout_tag};
    use crate::inkling2_fused_decode::{
        Inkling2CausalComputeAccel, Inkling2CausalDecodeSession, Inkling2CausalStepOutput,
    };
    use crate::inkling2_fused_tvqpack::Inkling2WritebackEvalMode;
    use crate::inkling2_group_quant::{Inkling2ExpertQuantFormat, Inkling2PackedExpertSlab};
    use crate::inkling2_native_bridge::{
        INKLING2_CONTEXT_BASELINE_1M, Inkling2WorkingLayer, Inkling2WorkingWeights,
    };
    use crate::rocm_budget::{
        DEFAULT_HOST_SYSTEM_RESERVE_BYTES, DEFAULT_ROCM_DISCRETE_DRIVER_RESERVE_BYTES,
        DEFAULT_ROCM_WORKSPACE_AND_JIT_BYTES, DEFAULT_STRIX_HALO_OS_CPU_RESERVE_BYTES, ROCM_GIB,
        RocmExecutionBudgetInput, RocmHardwareBudgetProfile, RocmWeightFootprintSpec,
        enforce_rocm_inkling2_budget,
    };

    const MAX_SAVED_DEVICE_KV_SNAPSHOTS: usize = 16;

    // --- Modular `tensvode_backend_rocm` adapter boundary ---

    fn probe_linux_host_ram_bytes() -> Option<(u64, u64)> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut total_kib = None;
        let mut avail_kib = None;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total_kib = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok());
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kib = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok());
            }
        }
        let total = total_kib?.checked_mul(1024)?;
        let avail = avail_kib?.checked_mul(1024)?;
        Some((total, avail.min(total)))
    }

    fn select_verified_device(
        report: &RocmHostProbeReport,
        ordinal: u16,
    ) -> CoreResult<&RocmDeviceProbeInfo> {
        let dev =
            report
                .devices
                .iter()
                .find(|d| d.ordinal == ordinal)
                .ok_or(CoreError::Unsupported(
                    "requested AMD ROCm HIP device ordinal not found in host probe",
                ))?;
        ExecutionChannel::ControlledSelfTest.verify_stage_permitted(
            dev.readiness_stage,
            dev.is_simulated || report.is_simulated,
            false,
        )?;
        Ok(dev)
    }

    fn budget_profile_from_probe(dev: &RocmDeviceProbeInfo) -> RocmHardwareBudgetProfile {
        let is_apu = dev.is_integrated_apu
            || matches!(dev.arch_profile, AmdRocmArchProfile::StrixHaloGfx1151);
        let host_mem = probe_linux_host_ram_bytes();
        let host_total = host_mem.map_or_else(
            || {
                if is_apu {
                    dev.total_vram_bytes.max(64 * ROCM_GIB)
                } else {
                    64 * ROCM_GIB
                }
            },
            |(tot, _)| tot,
        );
        let host_avail = host_mem.map(|(_, av)| av);
        let dev_free = (dev.free_vram_bytes > 0).then_some(dev.free_vram_bytes);
        RocmHardwareBudgetProfile {
            sku_label: dev.name.clone(),
            arch_tag: dev.arch_tag.clone(),
            device_ordinal: dev.ordinal,
            wavefront_width: dev.wavefront_size,
            is_unified_memory_apu: is_apu,
            device_total_vram_bytes: dev.total_vram_bytes,
            measured_device_free_bytes: dev_free,
            host_total_ram_bytes: host_total,
            measured_host_avail_bytes: host_avail,
            uma_gpu_allocatable_ceiling_bytes: is_apu.then_some(dev.total_vram_bytes),
            driver_reserve_bytes: DEFAULT_ROCM_DISCRETE_DRIVER_RESERVE_BYTES,
            host_os_reserve_bytes: if is_apu {
                DEFAULT_STRIX_HALO_OS_CPU_RESERVE_BYTES
            } else {
                DEFAULT_HOST_SYSTEM_RESERVE_BYTES
            },
        }
    }

    fn build_rocm_model_spec(weights: &Inkling2WorkingWeights) -> RocmInkling2ModelSpec {
        let spec = &weights.spec;
        let g = &weights.causal_global;
        RocmInkling2ModelSpec {
            hidden_size: spec.hidden_size,
            num_hidden_layers: weights.layers.len(),
            loop_start: spec.loop_start.min(weights.layers.len()),
            loop_end: spec.loop_end.min(weights.layers.len()),
            num_passes: spec.num_passes.max(1),
            gate_rank: spec.gate_rank.max(1),
            num_attention_heads: spec.num_attention_heads,
            num_key_value_heads: spec.num_key_value_heads.max(1),
            head_dim: spec.head_dim,
            n_routed_experts: spec.n_routed_experts,
            num_experts_per_tok: spec.num_experts_per_tok.min(spec.n_routed_experts).max(1),
            intermediate_size: spec.intermediate_size,
            route_scale: spec.route_scale,
            vocab_size: spec.vocab_size,
            unpadded_vocab_size: spec.effective_unpadded_vocab(),
            rms_norm_eps: spec.rms_norm_eps,
            sliding_window_size: spec.sliding_window_size.max(1),
            sconv_kernel_size: spec.sconv_kernel_size.max(1),
            qk_clip: g.qk_clip,
            relative_length: g.relative_length.max(1),
            relative_clip: g.relative_clip,
            log_scale_floor: g.log_scale_floor.max(1),
            log_scale_alpha: g.log_scale_alpha,
            situ_beta: g.situ_beta,
            situ_linear_beta: g.situ_linear_beta,
            final_logit_softcapping: g.final_logit_softcapping,
        }
    }

    fn build_rocm_layer_ref<'a>(
        l: &'a Inkling2WorkingLayer,
        s13: &'a Inkling2PackedExpertSlab,
        s2: &'a Inkling2PackedExpertSlab,
    ) -> RocmInkling2LayerRef<'a> {
        let cp = &l.causal;
        RocmInkling2LayerRef {
            w13_format_tag: s13.format as u8,
            w13_packed: s13.packed_bytes(),
            w13_scales_f16: s13.scales_u16(),
            w2_format_tag: s2.format as u8,
            w2_packed: s2.packed_bytes(),
            w2_scales_f16: s2.scales_u16(),
            is_swa: cp.is_swa,
            rel_extent: cp.rel_extent,
            attn_norm: &l.attn_norm,
            mlp_norm: &l.mlp_norm,
            wq_du: &l.wq_du,
            wk_dv: &l.wk_dv,
            wv_dv: &l.wv_dv,
            wo_ud: &l.wo_ud,
            router_weight: &l.router_weight,
            router_bias: &l.router_bias,
            attn_res_query: cp.attn_res_query.as_deref(),
            ffn_res_query: &cp.ffn_res_query,
            attn_q_inp_norm: cp.attn_q_inp_norm.as_deref(),
            attn_k_inp_norm: cp.attn_k_inp_norm.as_deref(),
            attn_v_inp_norm: cp.attn_v_inp_norm.as_deref(),
            attn_k_conv: &cp.attn_k_conv,
            attn_v_conv: &cp.attn_v_conv,
            attn_k_conv_proj: cp.attn_k_conv_proj.as_deref(),
            attn_v_conv_proj: cp.attn_v_conv_proj.as_deref(),
            attn_post_conv: &cp.attn_post_conv,
            ffn_post_conv: &cp.ffn_post_conv,
            attn_sink_proj: &cp.attn_sink_proj,
            attn_gate_proj: cp.attn_gate_proj.as_deref(),
            attn_rel_proj: cp.attn_rel_proj.as_deref(),
            attn_q_clip: &cp.attn_q_clip,
            attn_rel_clip: &cp.attn_rel_clip,
            attn_rel_bias: &cp.attn_rel_bias,
        }
    }

    fn build_rocm_loop_ctrl_refs(
        weights: &Inkling2WorkingWeights,
    ) -> Vec<RocmInkling2LoopCtrlRef<'_>> {
        weights
            .causal_global
            .loop_layers
            .iter()
            .map(|lw| RocmInkling2LoopCtrlRef {
                msg_query: lw.msg_query.as_slice(),
                ctrls: std::array::from_fn(|slot| {
                    let c = &lw.ctrls[slot];
                    (
                        c.rank,
                        c.ctrl_down.as_slice(),
                        c.ctrl_gain.as_slice(),
                        c.ctrl_forget.as_slice(),
                    )
                }),
            })
            .collect()
    }

    /// Mounted ROCm engine owning `RocmInkling2CausalResident` + `RocmInkling2DeviceKvState`.
    pub struct RocmMountedCausalEngine {
        resident: RocmInkling2CausalResident,
        kv_state: RocmInkling2DeviceKvState,
        mode: DeviceExecutionMode,
        telemetry: RocmRuntimeTelemetry,
        loaded_session_uid: u64,
        loaded_pos: usize,
        saved_snapshots: VecDeque<((u64, usize), RocmInkling2KvSnapshot)>,
    }

    impl RocmMountedCausalEngine {
        #[cfg(not(unix))]
        pub(crate) fn try_build(
            _weights: &Inkling2WorkingWeights,
            exec_cfg: RequestedExecutionConfig,
            _observed_payload_bytes: u64,
            _active_context_tokens: usize,
        ) -> CoreResult<Option<Self>> {
            if exec_cfg.backend == BackendSelectionPolicy::Explicit(BackendKind::Rocm) {
                return Err(CoreError::Unsupported(
                    "AMD ROCm HIP runtime requires a Unix host",
                ));
            }
            Ok(None)
        }

        #[cfg(unix)]
        #[allow(clippy::too_many_lines)]
        pub(crate) fn try_build(
            weights: &Inkling2WorkingWeights,
            exec_cfg: RequestedExecutionConfig,
            observed_payload_bytes: u64,
            active_context_tokens: usize,
        ) -> CoreResult<Option<Self>> {
            let explicit_rocm =
                exec_cfg.backend == BackendSelectionPolicy::Explicit(BackendKind::Rocm);
            match exec_cfg.backend {
                BackendSelectionPolicy::Auto
                | BackendSelectionPolicy::Explicit(BackendKind::Rocm) => {}
                BackendSelectionPolicy::Explicit(_) => return Ok(None),
            }
            if !explicit_rocm
                && std::env::var("TV_INKLING2_CAUSAL_FORCE_CPU")
                    .ok()
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            {
                return Ok(None);
            }

            let probe_report = probe_rocm_host();
            let dev = match select_verified_device(&probe_report, exec_cfg.device_ordinal) {
                Ok(d) => d,
                Err(e) => {
                    if explicit_rocm {
                        return Err(e);
                    }
                    return Ok(None);
                }
            };

            // Pre-upload dual device + host budget gate (`D09` / `D16` / `D17`).
            let hw_profile = budget_profile_from_probe(dev);
            let mut footprint = RocmWeightFootprintSpec::from_working_weights(weights, 2)?;
            if observed_payload_bytes > footprint.host_package_working_set_bytes {
                footprint.host_package_working_set_bytes = observed_payload_bytes;
            }
            let layer_is_swa: Vec<bool> = weights.layers.iter().map(|l| l.causal.is_swa).collect();
            let budget_tokens =
                (active_context_tokens as u64).clamp(4_096, INKLING2_CONTEXT_BASELINE_1M);
            let uma_zc = hw_profile.is_unified_memory_apu
                && dev.can_map_host_memory
                && exec_cfg.execution_mode != DeviceExecutionMode::Streamed;
            let budget_in = RocmExecutionBudgetInput {
                hardware: hw_profile.clone(),
                topology: weights.spec.clone(),
                layer_is_swa: Some(layer_is_swa.clone()),
                weights: footprint,
                execution_mode: exec_cfg.execution_mode,
                max_context_tokens: budget_tokens,
                concurrent_sequences: 1,
                kv_elem_bytes: 4,
                workspace_and_jit_bytes: DEFAULT_ROCM_WORKSPACE_AND_JIT_BYTES,
                prefix_cache_reserve_bytes: 0,
                streamed_staging_layers: 2,
                uma_zero_copy_mapped: uma_zc,
                require_hotswap_dual_resident: false,
                require_measured_free_memory: explicit_rocm,
            };
            let budget = match enforce_rocm_inkling2_budget(&budget_in) {
                Ok(b) => b,
                Err(e) => {
                    if explicit_rocm || exec_cfg.execution_mode_explicit {
                        return Err(e);
                    }
                    return Ok(None);
                }
            };

            let backend = match RocmBackendHandle::open_strict(exec_cfg.device_ordinal) {
                Ok(b) => b,
                Err(e) => {
                    if explicit_rocm {
                        return Err(e);
                    }
                    return Ok(None);
                }
            };

            let n_threads = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(4);
            let fallback_fmt = Inkling2ExpertQuantFormat::default_from_env();
            let mut temp_slabs: Vec<Option<(Inkling2PackedExpertSlab, Inkling2PackedExpertSlab)>> =
                Vec::with_capacity(weights.layers.len());
            for l in &weights.layers {
                if l.packed_w13.is_some() && l.packed_w2.is_some() {
                    temp_slabs.push(None);
                } else {
                    let s13 = Inkling2PackedExpertSlab::pack_from_f32_experts(
                        &l.experts_w13,
                        2 * weights.spec.intermediate_size,
                        weights.spec.hidden_size,
                        fallback_fmt,
                        n_threads,
                    )?;
                    let s2 = Inkling2PackedExpertSlab::pack_from_f32_experts(
                        &l.experts_w2,
                        weights.spec.hidden_size,
                        weights.spec.intermediate_size,
                        fallback_fmt,
                        n_threads,
                    )?;
                    temp_slabs.push(Some((s13, s2)));
                }
            }

            let mut layer_refs = Vec::with_capacity(weights.layers.len());
            for (l, tmp) in weights.layers.iter().zip(temp_slabs.iter()) {
                let (s13, s2) = match (l.packed_w13.as_ref(), l.packed_w2.as_ref(), tmp.as_ref()) {
                    (Some(a), Some(b), _) => (a, b),
                    (_, _, Some((a, b))) => (a, b),
                    _ => {
                        return Err(CoreError::InvalidLayout(
                            "missing packed expert slabs during ROCm resident construction",
                        ));
                    }
                };
                layer_refs.push(build_rocm_layer_ref(l, s13, s2));
            }
            let loop_refs = build_rocm_loop_ctrl_refs(weights);
            let model_spec = build_rocm_model_spec(weights);
            let globals_ref = RocmInkling2GlobalWeightsRef {
                embed_tokens: &weights.embed_tokens,
                embed_norm: &weights.causal_global.embed_norm,
                output_res_query: &weights.causal_global.output_res_query,
                final_norm: &weights.final_norm,
                lm_head: &weights.lm_head,
            };

            let mut resident = RocmInkling2CausalResident::new(
                backend.clone(),
                model_spec.clone(),
                exec_cfg.execution_mode,
                uma_zc,
                Some(globals_ref),
                &layer_refs,
                &loop_refs,
                &weights.lm_head,
            )?;
            resident.set_attn_res_block_size(weights.spec.attn_res_block_size.max(1));
            let kv_state = RocmInkling2DeviceKvState::new_with_limits(
                &backend,
                &model_spec,
                &layer_is_swa,
                128,
                active_context_tokens.max(16),
            )?;

            let hybrid_cpu_stages = if exec_cfg.execution_mode == DeviceExecutionMode::Hybrid {
                vec![
                    "short_conv",
                    "gqa_attention",
                    "router_topk",
                    "varloop_depth_mix",
                    "jev_decision_head",
                ]
            } else {
                vec!["jev_decision_head"]
            };
            let layout_tag =
                rocm_device_layout_tag(&hw_profile.arch_tag, exec_cfg.execution_mode, uma_zc);
            let telemetry = RocmRuntimeTelemetry {
                device_ordinal: exec_cfg.device_ordinal,
                arch_tag: hw_profile.arch_tag,
                device_name: hw_profile.sku_label,
                wavefront_width: hw_profile.wavefront_width,
                is_unified_memory_apu: hw_profile.is_unified_memory_apu,
                uma_zero_copy_active: uma_zc,
                execution_mode_label: rocm_causal_device_label(exec_cfg.execution_mode),
                layout_tag,
                budget,
                queue_event_completions: resident.queue_event_completions(),
                streamed_h2d_bytes: resident.streamed_h2d_bytes(),
                dma_event_completions: resident.dma_event_completions(),
                hybrid_cpu_stages,
            };

            Ok(Some(Self {
                resident,
                kv_state,
                mode: exec_cfg.execution_mode,
                telemetry,
                loaded_session_uid: 0,
                loaded_pos: 0,
                saved_snapshots: VecDeque::with_capacity(MAX_SAVED_DEVICE_KV_SNAPSHOTS),
            }))
        }

        #[must_use]
        pub const fn mode(&self) -> DeviceExecutionMode {
            self.mode
        }

        #[must_use]
        pub const fn device_ordinal(&self) -> u16 {
            self.telemetry.device_ordinal
        }

        #[must_use]
        pub const fn device_label(&self) -> &'static str {
            rocm_causal_device_label(self.mode)
        }

        #[must_use]
        pub fn layout_tag(&self) -> &str {
            &self.telemetry.layout_tag
        }

        #[must_use]
        pub fn telemetry(&self) -> RocmRuntimeTelemetry {
            let mut snap = self.telemetry.clone();
            snap.queue_event_completions = self.resident.queue_event_completions();
            snap.streamed_h2d_bytes = self.resident.streamed_h2d_bytes();
            snap.dma_event_completions = self.resident.dma_event_completions();
            snap
        }

        /// Marks the active device KV binding dirty after a mid-slice cancellation/error so the
        /// next call restores from the clean pre-slice [`RocmInkling2KvSnapshot`] (`D13`).
        pub fn invalidate_on_rollback(&mut self) {
            self.loaded_session_uid = 0;
            self.loaded_pos = 0;
        }

        fn refresh_telemetry_counters(&mut self) {
            self.telemetry.queue_event_completions = self.resident.queue_event_completions();
            self.telemetry.streamed_h2d_bytes = self.resident.streamed_h2d_bytes();
            self.telemetry.dma_event_completions = self.resident.dma_event_completions();
        }

        fn record_snapshot(&mut self, uid: u64, pos: usize, snap: RocmInkling2KvSnapshot) {
            if let Some((_, slot)) = self
                .saved_snapshots
                .iter_mut()
                .find(|((u, p), _)| *u == uid && *p == pos)
            {
                *slot = snap;
                return;
            }
            if self.saved_snapshots.len() >= MAX_SAVED_DEVICE_KV_SNAPSHOTS {
                let _ = self.saved_snapshots.pop_front();
            }
            self.saved_snapshots.push_back(((uid, pos), snap));
        }

        fn sync_kv_to_session(&mut self, session: &Inkling2CausalDecodeSession) -> CoreResult<()> {
            if self.loaded_session_uid == session.uid
                && self.loaded_pos == session.pos
                && self.kv_state.pos() == session.pos
            {
                return Ok(());
            }
            if session.pos == 0 {
                self.kv_state.reset()?;
                self.loaded_session_uid = session.uid;
                self.loaded_pos = 0;
                return Ok(());
            }
            if let Some((_, snap)) = self
                .saved_snapshots
                .iter()
                .find(|((u, p), _)| *u == session.uid && *p == session.pos)
            {
                self.kv_state.restore_state(snap)?;
                self.loaded_session_uid = session.uid;
                self.loaded_pos = session.pos;
                return Ok(());
            }
            Err(CoreError::InvalidLayout(
                "ROCm device KV snapshot missing for non-zero restored session position",
            ))
        }

        /// Steps a Loop-1 token batch on ROCm (`Resident` / `Streamed` device graph, or `Hybrid`).
        pub(crate) fn step_loop1_batch(
            &mut self,
            session: &mut Inkling2CausalDecodeSession,
            weights: &Inkling2WorkingWeights,
            tokens: &[u32],
        ) -> CoreResult<Vec<f32>> {
            if tokens.is_empty() {
                return Err(CoreError::InvalidLayout(
                    "empty token slice in RocmMountedCausalEngine::step_loop1_batch",
                ));
            }
            if self.mode == DeviceExecutionMode::Hybrid {
                let mut last = Vec::new();
                for &tok in tokens {
                    last = session.step_token_loop1_only_with_accel(
                        weights,
                        tok,
                        Some(self as &mut dyn Inkling2CausalComputeAccel),
                    )?;
                }
                self.refresh_telemetry_counters();
                return Ok(last);
            }
            self.sync_kv_to_session(session)?;
            let pre_pos = session.pos;
            let pre_snap = self.kv_state.clone_state()?;
            self.record_snapshot(session.uid, pre_pos, pre_snap.clone());

            let mut last = Vec::new();
            for &tok in tokens {
                match self
                    .resident
                    .step_token_loop1_device(&mut self.kv_state, tok)
                {
                    Ok(h) => {
                        session.pos = self.kv_state.pos();
                        last = h;
                    }
                    Err(e) => {
                        let _ = self.kv_state.restore_state(&pre_snap);
                        self.invalidate_on_rollback();
                        return Err(e);
                    }
                }
            }
            let post_snap = self.kv_state.clone_state()?;
            self.record_snapshot(session.uid, session.pos, post_snap);
            self.loaded_session_uid = session.uid;
            self.loaded_pos = session.pos;
            self.refresh_telemetry_counters();
            Ok(last)
        }

        /// Executes a scratch Loop-1 window sequence from `pos = 0`, returning `[tokens.len(), h]`
        /// without disturbing any committed causal decode session snapshot.
        pub(crate) fn extract_loop1_window_sequence(
            &mut self,
            weights: &Inkling2WorkingWeights,
            tokens: &[u32],
        ) -> CoreResult<Vec<f32>> {
            if tokens.is_empty() {
                return Err(CoreError::InvalidLayout(
                    "empty token slice in RocmMountedCausalEngine::extract_loop1_window_sequence",
                ));
            }
            let h = weights.spec.hidden_size;
            if self.mode == DeviceExecutionMode::Hybrid {
                let mut sess =
                    Inkling2CausalDecodeSession::new_with_limit(weights, tokens.len().max(16));
                let mut out = Vec::with_capacity(tokens.len() * h);
                for &tok in tokens {
                    let step_h = sess.step_token_loop1_only_with_accel(
                        weights,
                        tok,
                        Some(self as &mut dyn Inkling2CausalComputeAccel),
                    )?;
                    out.extend_from_slice(&step_h);
                }
                self.refresh_telemetry_counters();
                return Ok(out);
            }
            let prev_uid = self.loaded_session_uid;
            let prev_pos = self.loaded_pos;
            let saved_active = if prev_pos > 0 {
                Some(self.kv_state.clone_state()?)
            } else {
                None
            };
            self.kv_state.reset()?;
            let res = self
                .resident
                .prefill_loop1_sequence_device(&mut self.kv_state, tokens);
            match saved_active {
                Some(ref snap) => {
                    let _ = self.kv_state.restore_state(snap);
                    self.loaded_session_uid = prev_uid;
                    self.loaded_pos = prev_pos;
                }
                None => {
                    let _ = self.kv_state.reset();
                    self.loaded_session_uid = 0;
                    self.loaded_pos = 0;
                }
            }
            self.refresh_telemetry_counters();
            res
        }

        /// Executes causal prefill/decode over `tokens` on ROCm (`Resident`, `Streamed`, or `Hybrid`).
        #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
        pub(crate) fn prefill_or_step_causal_slice(
            &mut self,
            session: &mut Inkling2CausalDecodeSession,
            weights: &Inkling2WorkingWeights,
            tokens: &[u32],
            mode: Inkling2WritebackEvalMode,
            embedded_head: Option<&JevMoRDecisionHead>,
            embedded_writeback: Option<&ZeroInitGatedWritebackModule>,
            compute_last_logits: bool,
            cancel: Option<&CancellationToken>,
        ) -> CoreResult<Inkling2CausalStepOutput> {
            if tokens.is_empty() {
                return Err(CoreError::InvalidLayout(
                    "empty token slice in RocmMountedCausalEngine::prefill_or_step_causal_slice",
                ));
            }
            if self.mode == DeviceExecutionMode::Hybrid {
                let last_idx = tokens.len() - 1;
                let mut last_out = None;
                for (idx, &tok) in tokens.iter().enumerate() {
                    if cancel.is_some_and(CancellationToken::is_cancelled) {
                        return Err(CoreError::Cancelled(
                            "ROCm hybrid Inkling2 TVQPACK prefill cancelled",
                        ));
                    }
                    let out = session.step_token_with_accel(
                        weights,
                        tok,
                        mode,
                        embedded_head,
                        embedded_writeback,
                        compute_last_logits && idx == last_idx,
                        Some(self as &mut dyn Inkling2CausalComputeAccel),
                    )?;
                    if idx == last_idx {
                        last_out = Some(out);
                    }
                }
                self.refresh_telemetry_counters();
                return last_out.ok_or(CoreError::InvalidLayout(
                    "ROCm hybrid prefill produced no terminal step",
                ));
            }

            self.sync_kv_to_session(session)?;
            let pre_pos = session.pos;
            let pre_snap = self.kv_state.clone_state()?;
            self.record_snapshot(session.uid, pre_pos, pre_snap.clone());

            let h = weights.spec.hidden_size;
            let last_idx = tokens.len() - 1;
            let wb_site_opt = embedded_writeback.map(|w| w.site_id.clone());
            let need_pre_pass1_wb = mode != Inkling2WritebackEvalMode::AblateAlphaZero
                && embedded_head.is_some()
                && embedded_writeback.is_some();
            let mut last_out = None;
            let mut head_calls = 0_usize;
            let mut head_clones = 0_usize;

            for (idx, &tok) in tokens.iter().enumerate() {
                if cancel.is_some_and(CancellationToken::is_cancelled) {
                    let _ = self.kv_state.restore_state(&pre_snap);
                    self.invalidate_on_rollback();
                    return Err(CoreError::Cancelled(
                        "ROCm resident/streamed Inkling2 TVQPACK prefill cancelled",
                    ));
                }
                let want_logits = compute_last_logits && idx == last_idx;

                type StepAttemptOut = (Vec<f32>, Vec<f32>, Vec<f32>, [f32; 16], bool, f32);
                let step_attempt: CoreResult<StepAttemptOut> = (|| {
                    if need_pre_pass1_wb {
                        let tok_snap = self.kv_state.clone_state()?;
                        let p1_h = self
                            .resident
                            .step_token_loop1_device(&mut self.kv_state, tok)?;
                        let (site_pair, deltas_opt, dec, _app, alpha, hc, hcl) =
                            crate::inkling2_fused_decode::compute_batch_jev_and_writeback(
                                &p1_h,
                                1,
                                h,
                                mode,
                                embedded_head,
                                embedded_writeback,
                            )?;
                        head_calls += hc;
                        head_clones += hcl;
                        self.kv_state.restore_state(&tok_snap)?;
                        let wb_owned = match (site_pair, deltas_opt) {
                            (Some((wl, wp)), Some(dv)) => Some((wl, wp, dv)),
                            _ => None,
                        };
                        let res = self.resident.step_token_full_causal_device(
                            &mut self.kv_state,
                            tok,
                            wb_owned.as_ref().map(|(l, p, v)| (*l, *p, v.as_slice())),
                            want_logits,
                        )?;
                        Ok((
                            res.loop1_hidden,
                            res.final_hidden,
                            res.logits,
                            dec,
                            res.writeback_applied,
                            alpha,
                        ))
                    } else {
                        let res = self.resident.step_token_full_causal_device(
                            &mut self.kv_state,
                            tok,
                            None,
                            want_logits,
                        )?;
                        let (_, _, dec, _, alpha, hc, hcl) =
                            crate::inkling2_fused_decode::compute_batch_jev_and_writeback(
                                &res.loop1_hidden,
                                1,
                                h,
                                Inkling2WritebackEvalMode::AblateAlphaZero,
                                embedded_head,
                                None,
                            )?;
                        head_calls += hc;
                        head_clones += hcl;
                        Ok((
                            res.loop1_hidden,
                            res.final_hidden,
                            res.logits,
                            dec,
                            false,
                            alpha,
                        ))
                    }
                })();

                match step_attempt {
                    Ok((l1_h, fin_h, logits, dec, wb_app, alpha)) => {
                        session.pos = self.kv_state.pos();
                        if idx == last_idx {
                            last_out = Some(Inkling2CausalStepOutput {
                                loop1_hidden: l1_h,
                                final_hidden: fin_h,
                                logits,
                                decision_16d: dec,
                                writeback_applied: wb_app,
                                writeback_site: wb_site_opt.clone(),
                                writeback_gate_alpha: alpha,
                                head_eval_calls: head_calls,
                                head_weight_clones: head_clones,
                            });
                        }
                    }
                    Err(e) => {
                        let _ = self.kv_state.restore_state(&pre_snap);
                        self.invalidate_on_rollback();
                        return Err(e);
                    }
                }
            }

            let post_snap = self.kv_state.clone_state()?;
            self.record_snapshot(session.uid, session.pos, post_snap);
            self.loaded_session_uid = session.uid;
            self.loaded_pos = session.pos;
            self.refresh_telemetry_counters();

            last_out.ok_or(CoreError::InvalidLayout(
                "ROCm causal prefill produced no terminal output",
            ))
        }
    }

    impl Inkling2CausalComputeAccel for RocmMountedCausalEngine {
        fn device_label(&self) -> &'static str {
            rocm_causal_device_label(self.mode)
        }

        fn project_attn_inputs(
            &mut self,
            layer_idx: usize,
            q_in: &[f32],
            k_in: &[f32],
            v_in: &[f32],
        ) -> CoreResult<(
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Option<Vec<f32>>,
            Option<Vec<f32>>,
        )> {
            self.resident
                .project_attn_inputs(layer_idx, q_in, k_in, v_in)
        }

        fn project_wo(&mut self, layer_idx: usize, attn_out: &[f32]) -> CoreResult<Vec<f32>> {
            self.resident.project_wo(layer_idx, attn_out)
        }

        fn project_router(&mut self, layer_idx: usize, ffn_normed: &[f32]) -> CoreResult<Vec<f32>> {
            self.resident.project_router(layer_idx, ffn_normed)
        }

        fn run_moe_2bit_situ(
            &mut self,
            layer_idx: usize,
            x: &[f32],
            exp_ids: &[usize],
            exp_weights: &[f32],
            situ_beta: f32,
            situ_linear_beta: f32,
        ) -> CoreResult<Vec<f32>> {
            self.resident.run_moe_v5_situ(
                layer_idx,
                x,
                exp_ids,
                exp_weights,
                situ_beta,
                situ_linear_beta,
            )
        }

        fn run_loop_controller(
            &mut self,
            core_idx: usize,
            slot: usize,
            gate_in_2h: &[f32],
        ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
            self.resident
                .run_loop_controller(core_idx, slot, gate_in_2h)
        }

        fn project_lm_head(&mut self, final_hidden: &[f32]) -> CoreResult<Vec<f32>> {
            self.resident.project_lm_head(final_hidden)
        }
    }
}

#[cfg(feature = "rocm")]
pub use rocm_glue::RocmMountedCausalEngine;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn d11_rocm_causal_device_labels_and_layout_tags_never_alias_execution_modes() {
        assert_eq!(
            rocm_causal_device_label(DeviceExecutionMode::Resident),
            "rocm-resident"
        );
        assert_eq!(
            rocm_causal_device_label(DeviceExecutionMode::Streamed),
            "rocm-streamed"
        );
        assert_eq!(
            rocm_causal_device_label(DeviceExecutionMode::Hybrid),
            "rocm-hybrid"
        );

        let t_res = rocm_device_layout_tag("gfx942", DeviceExecutionMode::Resident, false);
        let t_str = rocm_device_layout_tag("gfx1201", DeviceExecutionMode::Streamed, false);
        let t_uma = rocm_device_layout_tag("gfx1151", DeviceExecutionMode::Resident, true);
        assert_ne!(t_res, t_str);
        assert_ne!(t_res, t_uma);
        assert!(t_uma.contains("uma_zc"));
    }

    #[cfg(not(feature = "rocm"))]
    #[test]
    fn d10_explicit_rocm_without_feature_fails_closed() {
        let cfg =
            RequestedExecutionConfig::explicit(BackendKind::Rocm, 0, DeviceExecutionMode::Resident);
        assert!(matches!(
            reject_explicit_rocm_without_feature(cfg),
            Err(CoreError::Unsupported(_))
        ));
    }
}

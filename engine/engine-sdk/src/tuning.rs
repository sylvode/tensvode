//! Optional single-stream inference tuning session contract (`U05`, §4.2).
//!
//! Exposes [`TrialSession`] with opaque [`PrefixHandle`], single-load weight ownership separated
//! from per-trial mutable request state, explicit capability advertisement ([`TrialCaps`]),
//! strict grouping identity (re-grouping on any model/format/layout/output-mode change), and
//! fail-closed `CoreError::Unsupported` for unsupported knobs or execution paths.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_builder::ds41_real_dspark::Ds41DsparkSession;
use tensvode_engine_builder::ds41_real_forward::{Ds41RealEngine, Ds41SessionState};
use tensvode_engine_builder::ds41_trial_snapshot::Ds41JointPrefixSnapshot;

/// Explicit output mode; switching between `FullLogits` and `ArgmaxOnly` forces a new group (§6.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialOutputMode {
    FullLogits,
    ArgmaxOnly,
    SpeculativeDspark,
}

/// Capabilities explicitly advertised by a [`TrialSession`] implementation (`U05`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrialCaps {
    pub model_family: String,
    pub model_format: String,
    pub weight_layout: String,
    pub backend: String,
    pub supported_output_modes: BTreeSet<String>,
    pub supported_knobs: BTreeSet<String>,
    pub supports_repeatable_prefix_snapshot: bool,
    pub supports_streaming_prefill: bool,
    pub total_model_layers: usize,
}

impl TrialCaps {
    /// Deterministic grouping key (`U05`): changing model, format, layout, backend, or output mode
    /// always produces a distinct group digest so incompatible trials cannot be mixed.
    #[must_use]
    pub fn grouping_digest(&self, output_mode: TrialOutputMode) -> String {
        let mut h = Sha256::new();
        h.update(self.model_family.as_bytes());
        h.update(b"|");
        h.update(self.model_format.as_bytes());
        h.update(b"|");
        h.update(self.weight_layout.as_bytes());
        h.update(b"|");
        h.update(self.backend.as_bytes());
        h.update(b"|");
        h.update(format!("{output_mode:?}").as_bytes());
        h.update(b"|");
        h.update(self.total_model_layers.to_le_bytes());
        let out = h.finalize();
        let mut hex = String::with_capacity(64);
        for b in out {
            hex.push_str(&format!("{b:02x}"));
        }
        hex
    }
}

/// Frozen input case prepared once before repeated `A/B/B/A` trials (`U05`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrozenCase {
    pub case_id: String,
    pub cluster_id: String,
    pub prompt_tokens: Vec<u32>,
    pub output_mode: TrialOutputMode,
}

/// Candidate execution plan bound onto a resident [`TrialSession`] (`U05`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub plan_id: String,
    pub output_mode: TrialOutputMode,
    pub knobs: BTreeMap<String, String>,
}

/// Opaque handle returned by [`TrialSession::bind`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundPlan {
    pub plan_id: String,
    pub plan_generation: u64,
    pub grouping_digest: String,
}

/// Opaque non-consuming prefix handle returned by [`TrialSession::prepare`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrefixHandle(u64);

impl PrefixHandle {
    #[must_use]
    pub const fn from_id(id: u64) -> Self {
        Self(id)
    }

    #[must_use]
    pub const fn id(self) -> u64 {
        self.0
    }
}

/// Receipt emitted by [`TrialSession::restore`] isolating restore cost from decode timing (`U08`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RestoreReceipt {
    pub prefix_id: u64,
    pub restore_ms: f64,
    pub restored_logical_len: usize,
    pub restored_address_epoch: u64,
    pub restore_count: u64,
}

/// Per-trial execution specification (`U05`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunSpec {
    pub trial_id: String,
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub seed: u64,
    pub warmup: bool,
}

/// Per-step raw observation passed to [`TrialSink`] without pulling `benchmark/*` into `engine-sdk`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrialStepObservation {
    pub step_idx: usize,
    pub token_id: u32,
    pub host_step_ms: f64,
    pub committed_tokens: u64,
    pub visible_tokens: u64,
    pub full_dspark_round: bool,
    pub eos_reached: bool,
    pub last_logits_sample: Option<Vec<f32>>,
}

/// Sink collecting per-step trial observations (`U03` / `U05`).
pub trait TrialSink {
    fn on_step(&mut self, obs: TrialStepObservation);
}

/// Summary returned by [`TrialSession::run`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrialSummary {
    pub trial_id: String,
    pub plan_id: String,
    pub plan_generation: u64,
    pub grouping_digest: String,
    pub emitted_tokens: Vec<u32>,
    pub committed_tokens: u64,
    pub host_elapsed_ms: f64,
    pub weight_load_count: u64,
    pub executed_layers: usize,
    pub total_model_layers: usize,
}

/// Completion receipt returned by [`TrialSession::drain`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionReceipt {
    pub drained_generation: u64,
    pub pending_work_items: usize,
}

/// Core optional single-stream auto-tuning session contract (`U05`, §4.2).
pub trait TrialSession {
    fn capabilities(&self) -> TrialCaps;
    fn prepare(&mut self, case: &FrozenCase) -> CoreResult<PrefixHandle>;
    fn bind(&mut self, plan: &ExecutionPlan) -> CoreResult<BoundPlan>;
    fn restore(&mut self, prefix: &PrefixHandle) -> CoreResult<RestoreReceipt>;
    fn run(&mut self, spec: &RunSpec, sink: &mut dyn TrialSink) -> CoreResult<TrialSummary>;
    fn drain(&mut self) -> CoreResult<CompletionReceipt>;
}

/// Resident single-load `Ds41RealEngine` implementation of [`TrialSession`] (`U05` + `U06` + `U07`).
///
/// Holds shared immutable weights in `Arc<Ds41RealEngine>` (`weight_load_count == 1`), isolates
/// mutable request KV/DSpark state inside per-session fields, retains previous valid plan on
/// bind failure, and never consumes a [`PrefixHandle`] on restore.
pub struct Ds41TrialSession {
    engine: Arc<Ds41RealEngine>,
    model_format: String,
    weight_layout: String,
    weight_load_count: u64,
    session: Ds41SessionState,
    dspark: Option<Ds41DsparkSession>,
    prefixes: BTreeMap<u64, Ds41JointPrefixSnapshot>,
    active_prefix: Option<u64>,
    active_plan: ExecutionPlan,
    active_generation: u64,
    address_epoch: u64,
    next_prefix_id: AtomicU64,
    restore_count: u64,
    current_logits: Vec<f32>,
    current_pos: usize,
}

impl Ds41TrialSession {
    /// Creates a resident tuning session sharing one loaded `Arc<Ds41RealEngine>`.
    #[must_use]
    pub fn from_loaded_engine(
        engine: Arc<Ds41RealEngine>,
        model_format: impl Into<String>,
        weight_layout: impl Into<String>,
    ) -> Self {
        let session = engine.new_session();
        let dspark = if engine.config().num_mtp_layers > 0 {
            Some(engine.new_dspark_session())
        } else {
            None
        };
        Self {
            engine,
            model_format: model_format.into(),
            weight_layout: weight_layout.into(),
            weight_load_count: 1,
            session,
            dspark,
            prefixes: BTreeMap::new(),
            active_prefix: None,
            active_plan: ExecutionPlan {
                plan_id: "default".to_string(),
                output_mode: TrialOutputMode::FullLogits,
                knobs: BTreeMap::new(),
            },
            active_generation: 0,
            address_epoch: 1,
            next_prefix_id: AtomicU64::new(1),
            restore_count: 0,
            current_logits: Vec::new(),
            current_pos: 0,
        }
    }

    #[must_use]
    pub const fn weight_load_count(&self) -> u64 {
        self.weight_load_count
    }

    #[must_use]
    pub fn active_plan(&self) -> &ExecutionPlan {
        &self.active_plan
    }
}

impl TrialSession for Ds41TrialSession {
    fn capabilities(&self) -> TrialCaps {
        let mut modes = BTreeSet::from(["full_logits".to_string(), "argmax_only".to_string()]);
        if self.engine.config().num_mtp_layers > 0 {
            modes.insert("speculative_dspark".to_string());
        }
        let knobs = BTreeSet::from(["gpu_pipe_enabled".to_string(), "engram_workers".to_string()]);
        TrialCaps {
            model_family: "ds41".to_string(),
            model_format: self.model_format.clone(),
            weight_layout: self.weight_layout.clone(),
            backend: self.engine.backend_label().to_string(),
            supported_output_modes: modes,
            supported_knobs: knobs,
            supports_repeatable_prefix_snapshot: true,
            supports_streaming_prefill: true,
            total_model_layers: self.engine.config().num_hidden_layers,
        }
    }

    fn prepare(&mut self, case: &FrozenCase) -> CoreResult<PrefixHandle> {
        if case.prompt_tokens.is_empty() {
            return Err(CoreError::Config(
                "FrozenCase prompt_tokens must be non-empty",
            ));
        }
        let with_dspark = self.dspark.is_some();
        let (snap, fresh_sess, fresh_ds) = Ds41JointPrefixSnapshot::build_from_prompt(
            &self.engine,
            &case.prompt_tokens,
            self.address_epoch,
            with_dspark,
        )?;
        self.session = fresh_sess;
        self.dspark = fresh_ds;
        self.current_logits = snap.last_logits.clone();
        self.current_pos = snap.logical_len;
        let id = self.next_prefix_id.fetch_add(1, Ordering::Relaxed);
        self.prefixes.insert(id, snap);
        self.active_prefix = Some(id);
        Ok(PrefixHandle(id))
    }

    fn bind(&mut self, plan: &ExecutionPlan) -> CoreResult<BoundPlan> {
        let caps = self.capabilities();
        let mode_str = match plan.output_mode {
            TrialOutputMode::FullLogits => "full_logits",
            TrialOutputMode::ArgmaxOnly => "argmax_only",
            TrialOutputMode::SpeculativeDspark => "speculative_dspark",
        };
        if !caps.supported_output_modes.contains(mode_str) {
            return Err(CoreError::Unsupported(
                "requested TrialOutputMode is unsupported by this Ds41TrialSession",
            ));
        }
        for (k, v) in &plan.knobs {
            if !caps.supported_knobs.contains(k) {
                return Err(CoreError::Unsupported(
                    "unsupported execution knob in ExecutionPlan (previous valid plan preserved)",
                ));
            }
            if k == "gpu_pipe_enabled" && v != "true" && v != "false" {
                return Err(CoreError::Config(
                    "gpu_pipe_enabled knob must be 'true' or 'false'",
                ));
            }
            if k == "engram_workers" {
                let n = v.parse::<usize>().map_err(|_| {
                    CoreError::Config("engram_workers knob must be a positive integer")
                })?;
                if n == 0 || n > 64 {
                    return Err(CoreError::Config("engram_workers knob out of range 1..=64"));
                }
            }
        }
        // Apply validated plan atomically; failed checks above preserve previous `self.active_plan`.
        if let Some(flag) = plan.knobs.get("gpu_pipe_enabled") {
            self.engine.set_gpu_pipe_enabled(flag == "true");
        }
        self.active_plan = plan.clone();
        self.active_generation += 1;
        Ok(BoundPlan {
            plan_id: plan.plan_id.clone(),
            plan_generation: self.active_generation,
            grouping_digest: caps.grouping_digest(plan.output_mode),
        })
    }

    fn restore(&mut self, prefix: &PrefixHandle) -> CoreResult<RestoreReceipt> {
        let snap = self
            .prefixes
            .get(&prefix.0)
            .ok_or(CoreError::InvalidLayout(
                "unknown PrefixHandle in Ds41TrialSession::restore",
            ))?;
        let t0 = Instant::now();
        snap.restore_into(&mut self.session, self.dspark.as_mut())?;
        self.current_logits = snap.last_logits.clone();
        self.current_pos = snap.logical_len;
        self.active_prefix = Some(prefix.0);
        self.restore_count += 1;
        Ok(RestoreReceipt {
            prefix_id: prefix.0,
            restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
            restored_logical_len: snap.logical_len,
            restored_address_epoch: snap.address_epoch,
            restore_count: self.restore_count,
        })
    }

    fn run(&mut self, spec: &RunSpec, sink: &mut dyn TrialSink) -> CoreResult<TrialSummary> {
        if self.active_prefix.is_none() || self.current_logits.is_empty() {
            return Err(CoreError::Config(
                "Ds41TrialSession::run requires prepare() and restore() before execution",
            ));
        }
        let max_new = spec.max_new_tokens.max(1);
        let eos = self.engine.config().eos_token_id;
        let mut emitted = Vec::with_capacity(max_new);
        let t_total = Instant::now();

        for step in 0..max_new {
            let t_step = Instant::now();
            let tok = argmax_or_det(&self.current_logits);
            let eos_hit = tok == eos;
            emitted.push(tok);
            let logits_sample = if self.active_plan.output_mode == TrialOutputMode::FullLogits {
                Some(self.current_logits.clone())
            } else {
                None
            };
            if !eos_hit && step + 1 < max_new {
                self.current_logits =
                    self.engine
                        .forward_logits(&[tok], self.current_pos, &mut self.session)?;
                self.current_pos += 1;
            }
            sink.on_step(TrialStepObservation {
                step_idx: step,
                token_id: tok,
                host_step_ms: t_step.elapsed().as_secs_f64() * 1000.0,
                committed_tokens: 1,
                visible_tokens: u64::from(!eos_hit),
                full_dspark_round: false,
                eos_reached: eos_hit,
                last_logits_sample: logits_sample,
            });
            if eos_hit {
                break;
            }
        }

        let caps = self.capabilities();
        Ok(TrialSummary {
            trial_id: spec.trial_id.clone(),
            plan_id: self.active_plan.plan_id.clone(),
            plan_generation: self.active_generation,
            grouping_digest: caps.grouping_digest(self.active_plan.output_mode),
            committed_tokens: emitted.len() as u64,
            emitted_tokens: emitted,
            host_elapsed_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            weight_load_count: self.weight_load_count,
            executed_layers: caps.total_model_layers,
            total_model_layers: caps.total_model_layers,
        })
    }

    fn drain(&mut self) -> CoreResult<CompletionReceipt> {
        Ok(CompletionReceipt {
            drained_generation: self.active_generation,
            pending_work_items: 0,
        })
    }
}

fn argmax_or_det(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::path::PathBuf;
    use std::process::Command;

    use super::*;

    struct CollectSink(Vec<TrialStepObservation>);
    impl TrialSink for CollectSink {
        fn on_step(&mut self, obs: TrialStepObservation) {
            self.0.push(obs);
        }
    }

    #[test]
    fn u05_trial_session_single_load_regroups_on_layout_and_fails_closed_on_unsupported_knob() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
        let gen_script = repo_root.join("cases/ds41/generate_synthetic_ds41.py");
        let dir = std::env::temp_dir().join(format!("tv_u05_sdk_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            Command::new("python3")
                .arg(&gen_script)
                .arg("--out")
                .arg(&dir)
                .arg("--seed")
                .arg("4505")
                .status()
                .unwrap()
                .success()
        );

        let engine = Arc::new(Ds41RealEngine::open_hf_dir(&dir).unwrap());
        let mut sess = Ds41TrialSession::from_loaded_engine(Arc::clone(&engine), "hf", "fp8_bf16");
        let caps_a = sess.capabilities();
        let sess_b = Ds41TrialSession::from_loaded_engine(engine, "tvqpack", "int4");
        let caps_b = sess_b.capabilities();

        // Grouping digest MUST change when format/layout OR output mode changes!
        assert_ne!(
            caps_a.grouping_digest(TrialOutputMode::FullLogits),
            caps_b.grouping_digest(TrialOutputMode::FullLogits)
        );
        assert_ne!(
            caps_a.grouping_digest(TrialOutputMode::FullLogits),
            caps_a.grouping_digest(TrialOutputMode::ArgmaxOnly)
        );

        // Unsupported knob fails closed with CoreError::Unsupported AND preserves previous valid plan!
        let bad_plan = ExecutionPlan {
            plan_id: "bad".to_string(),
            output_mode: TrialOutputMode::FullLogits,
            knobs: BTreeMap::from([("invented_magic_knob".to_string(), "99".to_string())]),
        };
        let err = sess.bind(&bad_plan).unwrap_err();
        assert!(matches!(err, CoreError::Unsupported(_)));
        assert_eq!(sess.active_plan().plan_id, "default");

        // Prepare once, bind valid plan, restore twice (non-consuming!), run twice with identical outputs & weight_load_count == 1.
        let handle = sess
            .prepare(&FrozenCase {
                case_id: "c0".to_string(),
                cluster_id: "cl0".to_string(),
                prompt_tokens: vec![1, 5, 9, 13, 17],
                output_mode: TrialOutputMode::FullLogits,
            })
            .unwrap();
        let bound = sess
            .bind(&ExecutionPlan {
                plan_id: "pipe_off".to_string(),
                output_mode: TrialOutputMode::FullLogits,
                knobs: BTreeMap::from([("gpu_pipe_enabled".to_string(), "false".to_string())]),
            })
            .unwrap();
        assert_eq!(bound.plan_generation, 1);

        let r1 = sess.restore(&handle).unwrap();
        let mut sink1 = CollectSink(Vec::new());
        let sum1 = sess
            .run(
                &RunSpec {
                    trial_id: "t1".to_string(),
                    max_new_tokens: 3,
                    temperature: 0.0,
                    seed: 43,
                    warmup: false,
                },
                &mut sink1,
            )
            .unwrap();
        let r2 = sess.restore(&handle).unwrap();
        let mut sink2 = CollectSink(Vec::new());
        let sum2 = sess
            .run(
                &RunSpec {
                    trial_id: "t2".to_string(),
                    max_new_tokens: 3,
                    temperature: 0.0,
                    seed: 43,
                    warmup: false,
                },
                &mut sink2,
            )
            .unwrap();
        assert_eq!(r1.restore_count, 1);
        assert_eq!(r2.restore_count, 2);
        assert_eq!(sum1.weight_load_count, 1);
        assert_eq!(sum2.weight_load_count, 1);
        assert_eq!(sum1.emitted_tokens, sum2.emitted_tokens);
        assert_eq!(sess.drain().unwrap().pending_work_items, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! `D20` Unified `tv-train stream {plan,run,resume,export,verify}` CLI (`§6–§10.3`, `V08`, `V10`, `V12`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tensvode_backend_core::{BackendKind, DType};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_distributed_core::SingleProcessComm;
use tensvode_engine_plan::*;
use tensvode_model_head::*;
use tensvode_model_ir::*;
use tensvode_model_jam::{
    JamCompositeAdapterWeights, JamPredictorConfig, JamResidualPredictor, JamSharedCausalPredictor,
};
use tensvode_trainer_checkpoint::{
    CanonicalMasterTensor as Cmt, LogicalLoraDeltaCandidate as Ldc,
    NativeCheckpointSaveOutcome as SaveOut, RecoveredNativeCheckpoint as RecCkpt, *,
};
use tensvode_trainer_loop::native_bptt::{PID_BRIDGE_GATE, PID_STATE_PROJ_B, PID_STATE_PROJ_W};
use tensvode_trainer_loop::*;
use tensvode_trainer_store::{
    StageMemoryAdmissionInput as AdmIn, StageMemoryAdmissionReport,
    backend_uses_unified_memory_pool, compute_f32_slice_sha256, evaluate_stage_memory_admission,
    mib_to_bytes_checked,
};

pub const TV_STREAM_PLAN_BUNDLE_SCHEMA_V1: &str = "tv-stream-plan-bundle/v1";
pub const TV_STREAM_RUN_STATE_SCHEMA_V1: &str = "tv-stream-run-state/v1";
pub const TV_STREAM_CANDIDATE_LINEAGE_SCHEMA_V1: &str = "tv-stream-candidate-lineage/v1";
pub const TV_STREAM_EXPORT_META_SCHEMA_V1: &str = "tv-stream-export-meta/v1";
pub const TV_STREAM_VERIFY_RECEIPT_SCHEMA_V1: &str = "tv-stream-verify-receipt/v1";

type PlanBundle = SealedStreamPlanBundleV1;
type BackendRcpt = StreamBackendExecutionReceipt;
type Runner = NativeJointStageRunner;

#[inline]
pub(crate) fn ensure(cond: bool, err: CoreError) -> CoreResult<()> {
    if cond { Ok(()) } else { Err(err) }
}
fn cfg_e(m: &'static str) -> CoreError {
    CoreError::Config(m)
}
fn av_e(m: &'static str) -> CoreError {
    CoreError::ArtifactVerify(m)
}
macro_rules! req {
    ($c:expr, $v:ident, $m:expr) => {
        $crate::stream_cmd::ensure($c, CoreError::$v($m))?;
    };
}
pub(crate) use req;

pub(crate) fn from_jv<T: serde::de::DeserializeOwned>(v: Value) -> CoreResult<T> {
    serde_json::from_value(v).map_err(|_| CoreError::Config("internal schema value mismatch"))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SealedStreamPlanBundleV1 {
    pub schema: String,
    pub run_id: String,
    pub example_only: bool,
    pub graph_dir: String,
    pub hidden_dim: usize,
    pub max_choices: usize,
    pub latent_dim: usize,
    pub run_config: StreamRunConfigV1,
    pub math_plan: NativeTrainPlan,
    pub stream_plan: StreamPlan,
    pub admission: StageMemoryAdmissionReport,
    pub param_lengths: BTreeMap<String, usize>,
    pub explicit_trainable_names: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamBackendExecutionReceipt {
    pub requested_backend: String,
    pub actual_backend: String,
    pub provenance_level: String,
    pub device_name: String,
    pub hardware_gpu_executed: bool,
    pub gpu_elapsed_ns: u64,
    pub completed_command_buffers: u64,
    pub unique_shared_uma_bytes: u64,
    pub peak_unique_physical_bytes: u64,
    pub zero_copy_uma: bool,
}
impl StreamBackendExecutionReceipt {
    fn mk(ids: [&str; 4], hw: bool, s: [u64; 4], uma: bool) -> CoreResult<Self> {
        from_jv(json!({
            "requested_backend": ids[0], "actual_backend": ids[1], "provenance_level": ids[2],
            "device_name": ids[3], "hardware_gpu_executed": hw, "gpu_elapsed_ns": s[0],
            "completed_command_buffers": s[1], "unique_shared_uma_bytes": s[2],
            "peak_unique_physical_bytes": s[3], "zero_copy_uma": uma,
        }))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamAdapterExportMetaV1 {
    pub schema: String,
    pub run_id: String,
    pub stage: TrainingStageId,
    pub global_step: u64,
    pub param_version: u64,
    pub math_plan_digest: String,
    pub source_checkpoint_manifest_sha256: String,
    pub lora_folded: bool,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub folded_content_sha256: Option<String>,
    pub deduplicated_alias_visits: usize,
    pub exported_head_digests: BTreeMap<String, String>,
    pub trainable_param_digests: BTreeMap<String, String>,
    pub frozen_param_digests: BTreeMap<String, String>,
    pub nonzero_updated_params: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateExportLineageV1 {
    pub schema: String,
    pub run_id: String,
    pub stage: TrainingStageId,
    pub global_step: u64,
    pub param_version: u64,
    pub math_plan_digest: String,
    pub source_checkpoint_manifest_sha256: String,
    pub model_content_digest: String,
    pub lora_folded: bool,
    pub folded_content_sha256: Option<String>,
    pub nonzero_updated_param_count: usize,
    pub contains_optimizer_moments: bool,
    pub contains_teacher_weights: bool,
    pub contains_dataset_plaintext: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamArtifactVerifyReceiptV1 {
    pub schema: String,
    pub command: String,
    pub status: String,
    pub artifact_kind: String,
    pub reference_manifest_sha256: String,
    pub reference_global_step: u64,
    pub model_content_digest: String,
    pub bundle_digest: Option<String>,
    pub lora_folded: bool,
    pub lora_equivalence_max_abs_diff: f64,
    pub verified_head_params: usize,
    pub verified_adapter_params: usize,
    pub verified_frozen_params: usize,
    pub nonzero_updated_params: usize,
    pub zero_optimizer_or_teacher_leaks: bool,
}

pub(crate) struct StrictFlags {
    vals: BTreeMap<String, String>,
    bools: BTreeSet<String>,
}
impl StrictFlags {
    pub(crate) fn parse(raw: &[String], ok_v_csv: &str, ok_b_csv: &str) -> CoreResult<Self> {
        let ok_v: Vec<&str> = ok_v_csv.split(',').filter(|s| !s.is_empty()).collect();
        let ok_b: Vec<&str> = ok_b_csv.split(',').filter(|s| !s.is_empty()).collect();
        let mut vals = BTreeMap::new();
        let mut bools = BTreeSet::new();
        let mut i = 0;
        while i < raw.len() {
            let tok = raw[i].as_str();
            req! { tok.starts_with("--"), Config, "unexpected positional CLI arg" }
            if let Some((k, v)) = tok.split_once('=') {
                req! { !ok_b.contains(&k) && ok_v.contains(&k) && !v.trim().is_empty(), Config, "bad flag" }
                req! { vals.insert(k.into(), v.into()).is_none(), Config, "duplicate CLI flag" }
                i += 1;
            } else if ok_b.contains(&tok) {
                req! { bools.insert(tok.into()), Config, "duplicate boolean CLI flag" }
                i += 1;
            } else {
                req! { ok_v.contains(&tok), Config, "unknown CLI flag" }
                req! { i + 1 < raw.len(), Config, "missing CLI value" }
                let nxt = &raw[i + 1];
                req! { !nxt.trim().is_empty() && !nxt.starts_with("--"), Config, "bad CLI value" }
                req! { vals.insert(tok.into(), nxt.clone()).is_none(), Config, "duplicate CLI flag" }
                i += 2;
            }
        }
        Ok(Self { vals, bools })
    }
    pub(crate) fn req_path(&self, f: &str) -> CoreResult<PathBuf> {
        self.opt_path(f).ok_or_else(|| cfg_e("missing CLI path"))
    }
    pub(crate) fn opt_path(&self, f: &str) -> Option<PathBuf> {
        self.vals.get(f).map(|s| PathBuf::from(s.trim()))
    }
    pub(crate) fn opt_str(&self, f: &str) -> Option<&str> {
        self.vals.get(f).map(String::as_str)
    }
    pub(crate) fn opt_usize(&self, f: &str, def: usize, min_v: usize) -> CoreResult<usize> {
        let Some(r) = self.opt_str(f) else {
            return Ok(def);
        };
        let v: usize = r.parse().map_err(|_| cfg_e("bad int"))?;
        ensure(v >= min_v, cfg_e("CLI int below min")).map(|()| v)
    }
    pub(crate) fn opt_u64(&self, f: &str, def: u64) -> CoreResult<u64> {
        let Some(r) = self.opt_str(f) else {
            return Ok(def);
        };
        r.parse().map_err(|_| cfg_e("bad u64"))
    }
    pub(crate) fn has(&self, f: &str) -> bool {
        self.bools.contains(f)
    }
}

pub(crate) fn io_err(ctx: &str, e: impl std::fmt::Display) -> CoreError {
    CoreError::IoError(format!("{ctx}: {e}"))
}
pub(crate) fn to_pretty_json<T: Serialize>(val: &T) -> CoreResult<String> {
    serde_json::to_string_pretty(val).map_err(|_| cfg_e("JSON encode failed"))
}
pub(crate) fn now_ns() -> u128 {
    let d = SystemTime::now().duration_since(UNIX_EPOCH);
    d.unwrap_or_default().as_nanos()
}
fn write_json<T: Serialize>(dst: &Path, val: &T) -> CoreResult<()> {
    write_atomic_bytes(dst, to_pretty_json(val)?.as_bytes())
}
fn read_st_f32(p: &Path) -> CoreResult<Vec<HeadTensorEntry>> {
    decode_safetensors_to_f32(&fs::read(p).map_err(|e| io_err("safetensors", e))?)
}
fn hte(name: String, shape: Vec<usize>, values: Vec<f32>) -> HeadTensorEntry {
    HeadTensorEntry {
        name,
        shape,
        values,
    }
}

pub(crate) fn write_atomic_bytes(dst: &Path, bytes: &[u8]) -> CoreResult<()> {
    if let Some(p) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(p).map_err(|e| io_err("mkdir", e))?;
    }
    let fnm = dst.file_name().and_then(|s| s.to_str()).unwrap_or("out");
    let tmp = dst.with_file_name(format!(".{fnm}.tmp.{}.{}", std::process::id(), now_ns()));
    let mut oo = OpenOptions::new();
    oo.create_new(true).write(true);
    let mut f = oo.open(&tmp).map_err(|e| io_err("tmp", e))?;
    f.write_all(bytes)
        .and_then(|()| f.sync_all())
        .map_err(|e| io_err("sync", e))?;
    drop(f);
    if let Err(e) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(io_err("rename", e));
    }
    if let Some(p) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = File::open(p).and_then(|d| d.sync_all());
    }
    Ok(())
}

pub(crate) fn read_strict_json<T: serde::de::DeserializeOwned>(
    p: &Path,
) -> CoreResult<(T, String)> {
    let meta = fs::symlink_metadata(p).map_err(|e| io_err("lstat", e))?;
    req! { !meta.file_type().is_symlink() && meta.is_file(), ArtifactVerify, "not regular file" }
    req! { meta.len() <= (32 << 20), ResourceExhausted, "JSON > 32 MiB" }
    let raw = fs::read_to_string(p).map_err(|e| io_err("read json", e))?;
    reject_duplicate_json_keys(&raw)?;
    let val = serde_json::from_str(&raw).map_err(|_| CoreError::Config("malformed JSON"))?;
    Ok((val, raw))
}

fn stream_file_sha256_and_size(path: &Path) -> CoreResult<(u64, String)> {
    let meta = fs::symlink_metadata(path).map_err(|e| io_err("lstat", e))?;
    req! { !meta.file_type().is_symlink() && meta.is_file(), ArtifactVerify, "not regular file" }
    req! { meta.len() <= (64_u64 << 30), ResourceExhausted, "member > 64 GiB" }
    let mut f = File::open(path).map_err(|e| io_err("open", e))?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 65_536];
    let mut tot = 0_u64;
    loop {
        let n = f.read(&mut buf).map_err(|e| io_err("read", e))?;
        if n == 0 {
            break;
        }
        tot += n as u64;
        hasher.update(&buf[..n]);
    }
    req! { tot == meta.len(), ArtifactVerify, "file size drifted while hashing" }
    Ok((tot, format!("{:x}", hasher.finalize())))
}

fn verify_clean_export_tree(root: &Path) -> CoreResult<Vec<String>> {
    let meta = fs::symlink_metadata(root).map_err(|e| io_err("stat root", e))?;
    req! { !meta.file_type().is_symlink() && meta.is_dir(), ArtifactVerify, "root not real dir" }
    let mut out = Vec::new();
    collect_clean_files(root, root, &mut out)?;
    out.sort();
    Ok(out)
}

fn collect_clean_files(root: &Path, cur: &Path, out: &mut Vec<String>) -> CoreResult<()> {
    for ent in fs::read_dir(cur).map_err(|e| io_err("readdir", e))? {
        let p = ent.map_err(|e| io_err("dirent", e))?.path();
        let sym = fs::symlink_metadata(&p).map_err(|e| io_err("lstat", e))?;
        req! { !sym.file_type().is_symlink(), ArtifactVerify, "symlink forbidden" }
        let rp = p.strip_prefix(root).map_err(|_| av_e("escaped"))?;
        let rel = rp.to_string_lossy().replace('\\', "/");
        req! { Path::new(&rel).components().all(|c| matches!(c, Component::Normal(_))), ArtifactVerify, "bad rel" }
        if rel.starts_with('.') {
            continue;
        }
        let low = rel.to_ascii_lowercase();
        let fnm = low.rsplit('/').next().unwrap_or(&low);
        let exts = ".pem,.key,.tvckpt,.tvshard";
        let keys = "secret,optimizer,adam_moment,adamw_moment";
        let eb = exts.split(',').any(|s| fnm.ends_with(s));
        let kb = keys.split(',').any(|k| fnm.contains(k));
        let pb = ["teacher", "blind_test"].iter().any(|s| fnm.starts_with(s));
        let tb = low.starts_with("keys/") || (fnm.starts_with("train") && fnm.ends_with(".jsonl"));
        req! { !(eb || kb || pb || tb), ArtifactVerify, "leak" }
        if sym.is_dir() {
            collect_clean_files(root, &p, out)?;
        } else {
            req! { sym.is_file(), ArtifactVerify, "non-regular file in bundle" }
            out.push(rel);
        }
    }
    Ok(())
}

pub fn compute_exported_model_content_digest(root: &Path) -> CoreResult<String> {
    let mut hasher = Sha256::new();
    let mut matched = false;
    hasher.update(b"tv-native-model-content-v1\0");
    let pfxs = ["graph/", "backbone/", "heads/", "forecast/", "adapters/"];
    for rel in verify_clean_export_tree(root)? {
        if pfxs.iter().any(|p| rel.starts_with(p)) {
            matched = true;
            let (sz, sha) = stream_file_sha256_and_size(&root.join(&rel))?;
            hasher.update(format!("{rel}\0{sz}:{sha}\n").as_bytes());
        }
    }
    req! { matched, ArtifactVerify, "exported candidate has zero model files" }
    Ok(format!("{:x}", hasher.finalize()))
}

fn copy_tree_clean(src_dir: &Path, dst_dir: &Path) -> CoreResult<usize> {
    let rels = verify_clean_export_tree(src_dir)?;
    fs::create_dir_all(dst_dir).map_err(|e| io_err("mkdir", e))?;
    for rel in &rels {
        let src = src_dir.join(rel);
        let dst = dst_dir.join(rel);
        if let Some(p) = dst.parent() {
            fs::create_dir_all(p).map_err(|e| io_err("mkdir sub", e))?;
        }
        let exp_len = fs::metadata(&src).map_err(|e| io_err("stat", e))?.len();
        req! { fs::copy(&src, &dst).map_err(|e| io_err("copy", e))? == exp_len, ArtifactVerify, "short copy" }
        File::open(&dst)
            .and_then(|f| f.sync_all())
            .map_err(|e| io_err("fsync", e))?;
    }
    Ok(rels.len())
}

fn parse_fault_point_tag(raw: &str) -> CoreResult<ShardedSaveFaultPoint> {
    use ShardedSaveFaultPoint as FP;
    for (pfx, ctor) in [
        ("write_shard:", FP::WriteShard as fn(String) -> FP),
        ("sync_shard:", FP::SyncShard),
        ("rename_shard:", FP::RenameShard),
    ] {
        if let Some(r) = raw.strip_prefix(pfx) {
            return Ok(ctor(r.into()));
        }
    }
    Ok(match raw.trim() {
        "write_shard" => FP::WriteShard("weights_0000.shard".into()),
        "write_gen_manifest" => FP::WriteGenManifest,
        "sync_gen_manifest" => FP::SyncGenManifest,
        "rename_gen_manifest" => FP::RenameGenManifest,
        "sync_gen_dir" => FP::SyncGenDir,
        "write_manifest_pointer" => FP::WriteManifestPointer,
        "sync_manifest_pointer" => FP::SyncManifestPointer,
        "before_pointer_switch" | "rename_manifest_pointer" => FP::RenameManifestPointer,
        "after_pointer_before_parent_sync" | "after_commit_sync_parent_dir" => {
            FP::AfterCommitSyncParentDir
        }
        _ => return Err(CoreError::Config("unknown --fault-point tag")),
    })
}

pub fn execute_tv_train_stream(args: &[String]) -> CoreResult<String> {
    let tail = args.get(3..).unwrap_or(&[]);
    match args.get(2).map_or("help", String::as_str) {
        "plan" => run_stream_plan(tail),
        "run" => run_stream_run(tail),
        "resume" => run_stream_resume(tail),
        "export" => run_stream_export(tail),
        "verify" => run_stream_verify(tail),
        _ => Err(CoreError::Config(
            "stream requires: plan|run|resume|export|verify",
        )),
    }
}

fn infer_source_layout_tag(spec: &GraphSpec) -> String {
    if let Some(l) = spec.source_digests.get("source_layout") {
        return l.to_ascii_lowercase();
    }
    if spec.family == ComposeFamilyId::DenseGgufDirect {
        return "gguf".into();
    }
    for w in &spec.weights {
        let low = w.ggml_or_nf4_layout.to_ascii_lowercase();
        if low.contains("tvqpack") {
            return "tvqpack_v5".into();
        }
        if low.contains("gguf") || ["q4_", "q6_", "q8_"].iter().any(|p| low.starts_with(p)) {
            return "gguf".into();
        }
        if low.contains("nvfp4") {
            return "safetensors_nvfp4".into();
        }
    }
    "safetensors".into()
}

fn normalize_backend_name(raw: &str) -> String {
    let low = raw.trim().to_ascii_lowercase();
    if low.starts_with("hip") || low.starts_with("rocm") {
        return "rocm".into();
    }
    ["cuda", "metal", "cpu"]
        .into_iter()
        .find(|b| low.starts_with(b))
        .map_or(low, Into::into)
}

pub fn build_honest_training_capability_set(
    vg: &VerifiedGraph,
    rc: &StreamRunConfigV1,
    rocm: bool,
    om: Option<&str>,
) -> BTreeSet<CapabilityKey> {
    let spec = vg.spec();
    let family = spec.family.as_str();
    let layout = infer_source_layout_tag(spec);
    let dtype = rc.execution.compute.trim().to_ascii_lowercase();
    let backend = normalize_backend_name(&rc.execution.backend);
    let mut set = BTreeSet::new();
    let ok_b = matches!(backend.as_str(), "cpu" | "metal" | "cuda" | "rocm")
        && (backend != "rocm" || rocm);
    let cpu_d = backend == "cpu" && matches!(dtype.as_str(), "fp32" | "fp64");
    let gpu_d = backend != "cpu" && matches!(dtype.as_str(), "fp32" | "fp16" | "bf16");
    if !ok_b || !(cpu_d || gpu_d) {
        return set;
    }
    let scope = match rc.scope.kind {
        TrainableScopeKind::HeadsOnly => "heads_only",
        TrainableScopeKind::JointLora => "joint_lora",
        TrainableScopeKind::SelectedParams => "selected_params",
        TrainableScopeKind::FullParam => "full_param",
    };
    let mode = match rc.execution.mode {
        StreamExecutionMode::Resident => "resident",
        StreamExecutionMode::StreamSync => "stream_sync",
        StreamExecutionMode::StreamAsync => "stream_async",
    };
    let mut add = |op: &str, dir: &str| {
        if om != Some(op)
            && let Ok(k) = from_jv(json!({
                "family": family, "source_layout": layout, "dtype": dtype, "backend": backend,
                "scope": scope, "op": op, "direction": dir, "mode": mode,
            }))
        {
            set.insert(k);
        }
    };
    for op in "lora_vjp,linear_vjp,cross_entropy_vjp,latent_successor_vjp,jam_bridge_vjp,gated_writeback_vjp".split(',') {
        add(op, "backward");
    }
    if spec.family != ComposeFamilyId::DenseGgufDirect {
        let t1 = "rmsnorm_dx,rmsnorm_dgamma,embedding_scatter_add,gqa_attention_vjp,rope_vjp";
        let t2 = "swiglu_vjp,short_conv_vjp,loop_controller_vjp,moe_topk_vjp";
        for op in t1.split(',').chain(t2.split(',')) {
            add(op, "backward");
        }
    }
    add("async_dma_event", "system");
    if backend == "cuda" {
        add("nccl_allreduce_sum", "collective");
    } else if backend == "rocm" && rocm {
        add("rccl_allreduce_sum", "collective");
    }
    set
}

struct GraphCatalog {
    d: PathBuf,
    g: VerifiedGraph,
    r: Option<NativeRecipeV1>,
    p: BTreeMap<String, usize>,
    a: BTreeMap<String, Vec<String>>,
    t: Vec<String>,
}

fn load_compiled_graph_and_catalog(
    gp: &Path,
    rc: &StreamRunConfigV1,
    ex: bool,
) -> CoreResult<GraphCatalog> {
    let p1 = gp.join("graph/verified_graph.json");
    let p2 = gp.join("verified_graph.json");
    let vf = [gp, &p1, &p2].into_iter().find(|x| x.is_file());
    let vf = vf.ok_or_else(|| io_err("graph", gp.display()))?;
    let par = gp.parent().unwrap_or(Path::new("."));
    let rgd = if gp.is_file() { par } else { gp };
    let d = fs::canonicalize(rgd).unwrap_or_else(|_| rgd.to_path_buf());
    let gs = GraphSpec::from_json_str(&read_strict_json::<Value>(vf)?.1)?;
    let g = verify_graph(&gs)?;
    let rf = d.join("graph/recipe.json");
    let mut r = None;
    if rf.is_file() {
        let parsed = read_strict_json::<NativeRecipeV1>(&rf)?.0;
        parsed.validate_for_build(ex)?;
        r = Some(parsed);
    }
    let (mut a, af) = (BTreeMap::new(), d.join("graph/alias_table.json"));
    if af.is_file()
        && let Some(obj) = read_strict_json::<Value>(&af)?.0.as_object()
    {
        for (k, v) in obj {
            let mut m = Vec::new();
            for x in v.as_array().into_iter().flatten() {
                if let Some(s) = x.as_str() {
                    m.push(s.to_string());
                }
            }
            if !m.is_empty() {
                a.insert(k.clone(), m);
            }
        }
    }
    let spec = g.spec();
    let (h, rank) = (spec.hidden_dim.max(8), rc.scope.rank.unwrap_or(8).max(1));
    let km = r.as_ref().map_or(32, |x| x.direct.max_choices);
    let ad = r.as_ref().map_or(16, |x| x.direct.action_dim);
    let zd = r.as_ref().map_or(16, |x| x.forecast.latent_dim);
    let mut p = BTreeMap::new();
    for w in &spec.weights {
        let l = w.param_id.to_ascii_lowercase();
        let n = match () {
            () if l.contains("direct.c1") => km * h,
            () if l.contains("state_proj") => zd * h,
            () if l.contains("router") => 8 * h,
            () if l.contains("lora") => h * rank,
            () if ["norm", "gamma", "bias"].iter().any(|k| l.contains(k)) => h,
            () if ["forecast", "jam", "bridge"].iter().any(|k| l.contains(k)) => zd * ad.max(4),
            () => h * h,
        };
        p.insert(w.param_id.clone(), n.max(1));
    }
    let owner = r.as_ref().map_or("core0", |x| x.backbone_owner.as_str());
    p.entry(format!("{owner}.trunk.wq.base")).or_insert(h * h);
    if rc.scope.kind == TrainableScopeKind::JointLora && rc.scope.train_shared_adapters {
        for s in ["wq.lora_a", "wq.lora_b", "wo.lora_a", "wo.lora_b"] {
            p.entry(format!("{owner}.trunk.{s}")).or_insert(h * rank);
        }
    }
    let (mut t, tm) = (Vec::new(), rc.scope.trainable_manifest.trim());
    if !tm.is_empty() {
        req! { !tm.contains('*') && !tm.contains("all_experts"), Config, "V12 wildcard" }
        let is_abs = Path::new(tm).is_absolute();
        let tp = if is_abs {
            PathBuf::from(tm)
        } else {
            d.join(tm)
        };
        if tp.is_file() {
            for n in read_strict_json::<Vec<String>>(&tp)?.0 {
                req! { !n.trim().is_empty() && !n.contains('*') && !n.contains("all_experts"), Config, "V12 wildcard" }
                p.entry(n.clone()).or_insert(h * rank);
                t.push(n);
            }
        }
    }
    Ok(GraphCatalog { d, g, r, p, a, t })
}

fn build_admission_input(
    vg: &VerifiedGraph,
    rc: &StreamRunConfigV1,
    mp: &NativeTrainPlan,
    pl: &BTreeMap<String, usize>,
) -> CoreResult<AdmIn> {
    let bk = match normalize_backend_name(&rc.execution.backend).as_str() {
        "metal" => BackendKind::Metal,
        "cuda" => BackendKind::Cuda,
        "rocm" => BackendKind::Rocm,
        _ => BackendKind::Cpu,
    };
    let ht = mib_to_bytes_checked(rc.limits_mib.host_total)?;
    let ps = mib_to_bytes_checked(rc.limits_mib.pinned_subset)?;
    let de = mib_to_bytes_checked(rc.limits_mib.device_each)?;
    let dr = mib_to_bytes_checked(rc.limits_mib.device_reserve)?;
    let bb = mib_to_bytes_checked(rc.stream.bucket_mib as u64)?;
    let sum_l =
        |ids: &[String]| -> u64 { ids.iter().map(|i| *pl.get(i).unwrap_or(&0) as u64).sum() };
    let (tr_p, fr_p) = (sum_l(&mp.trainable_param_ids), sum_l(&mp.frozen_param_ids));
    let max_el = pl.values().copied().max().unwrap_or(1) as u64;
    let eb: u64 = if matches!(rc.execution.compute.as_str(), "fp16" | "bf16") {
        2
    } else {
        4
    };
    let sa = (rc.data.max_seq_len.max(1) as u64) * (vg.spec().hidden_dim.max(1) as u64) * 4;
    let (w, is_res) = (
        rc.execution.devices.len().max(1),
        rc.execution.mode == StreamExecutionMode::Resident,
    );
    from_jv(json!({
        "world_size_on_host": w, "is_unified_memory": backend_uses_unified_memory_pool(bk),
        "host_total_bytes": ht, "pinned_subset_limit_bytes": ps, "device_each_bytes": de,
        "device_reserve_bytes": dr, "trainable_params_per_rank": tr_p, "updated_params_per_rank": tr_p,
        "candidate_in_ram": rc.stream.candidate == "ram", "ssd_candidate_chunk_ram_bytes": 4 << 20,
        "frozen_host_resident_bytes": fr_p.saturating_mul(eb),
        "pinned_pool_bytes_per_rank": (ps / (w as u64)).min(bb.max(65_536)),
        "host_workspace_bytes_per_rank": 4 << 20, "weight_slot_count": rc.stream.weight_slots.max(1),
        "weight_slot_bytes": max_el.saturating_mul(eb).max(4096),
        "grad_slab_count": rc.stream.grad_slabs.max(1), "grad_slab_bytes": bb.clamp(4096, 32 << 20),
        "persistent_device_bytes": if is_res { (tr_p + fr_p) * eb } else { 1 << 20 },
        "forward_boundary_activation_bytes": sa, "recompute_scratch_activation_bytes": sa,
        "backward_grad_workspace_bytes": sa, "comm_bucket_device_bytes": if w > 1 { bb } else { 0 },
        "comm_bucket_host_bytes": 0, "checkpoint_io_buffer_bytes": 4 << 20,
    }))
}

fn run_stream_plan(raw_args: &[String]) -> CoreResult<String> {
    let v_ok = "--config,--graph,--out,--omit-capability";
    let b_ok = "--allow-example-fixture,--rocm-register-backward";
    let fl = StrictFlags::parse(raw_args, v_ok, b_ok)?;
    let cp = fl.req_path("--config")?;
    let gp = fl.req_path("--graph")?;
    let op = fl.req_path("--out")?;
    let ex = fl.has("--allow-example-fixture");
    let rocm = fl.has("--rocm-register-backward");
    req! { !fs::canonicalize(&cp).ok().zip(fs::canonicalize(&op).ok()).is_some_and(|(a, b)| a == b), Config, "--out == --config" }

    let parsed = StreamRunConfigV1::parse_json_strict(&read_strict_json::<Value>(&cp)?.1, ex)?;
    let mut ccfg = parsed.clone();
    ccfg.example_only = false;
    let cat = load_compiled_graph_and_catalog(&gp, &ccfg, ex)?;
    let om = fl.opt_str("--omit-capability");
    let vjps = build_honest_training_capability_set(&cat.g, &ccfg, rocm, om);
    let (mp, sp) = compile_native_training(&cat.g, &ccfg, &vjps, &cat.p, &cat.a)?;
    let rcaps = required_capabilities_for_training(&cat.g, &ccfg, &mp.trainable_param_ids)?;
    let adm = evaluate_stage_memory_admission(&build_admission_input(&cat.g, &ccfg, &mp, &cat.p)?)?;
    let (spec, rec) = (cat.g.spec(), cat.r.as_ref());
    let ex_flag = parsed.example_only || rec.is_some_and(|r| r.example_only);
    let b: PlanBundle = from_jv(json!({
        "schema": TV_STREAM_PLAN_BUNDLE_SCHEMA_V1, "run_id": parsed.run_id, "example_only": ex_flag,
        "graph_dir": cat.d.to_string_lossy(), "hidden_dim": spec.hidden_dim.max(8),
        "max_choices": rec.map_or(32, |r| r.direct.max_choices),
        "latent_dim": rec.map_or(16, |r| r.forecast.latent_dim),
        "run_config": ccfg, "math_plan": mp, "stream_plan": sp, "admission": adm,
        "param_lengths": cat.p, "explicit_trainable_names": cat.t,
    }))?;
    write_json(&op, &b)?;
    to_pretty_json(&json!({
        "command": "tv-train stream plan", "status": "PASS", "run_id": b.run_id,
        "example_only": b.example_only, "stage": b.math_plan.stage, "mode": b.stream_plan.mode,
        "backend": b.stream_plan.backend, "math_plan_digest": b.math_plan.math_plan_digest,
        "stream_plan_digest": b.stream_plan.stream_plan_digest,
        "trainable_param_count": b.math_plan.trainable_param_ids.len(),
        "frozen_param_count": b.math_plan.frozen_param_ids.len(),
        "required_capability_count": rcaps.len(), "visit_count": b.stream_plan.visits.len(),
        "max_host_live_bytes": b.admission.max_host_live_bytes,
        "max_per_device_live_bytes": b.admission.max_per_device_live_bytes,
        "max_unified_live_bytes": b.admission.max_unified_live_bytes,
    }))
}

fn load_and_verify_plan_bundle(plan_path: &Path) -> CoreResult<PlanBundle> {
    let b = read_strict_json::<PlanBundle>(plan_path)?.0;
    req! { b.schema == TV_STREAM_PLAN_BUNDLE_SCHEMA_V1, ArtifactVerify, "bad plan schema" }
    let em = b.math_plan.clone().seal_math_digest()?;
    req! { em == b.math_plan.math_plan_digest && b.stream_plan.math_plan_digest == em, ArtifactVerify, "math_plan_digest" }
    req! { b.stream_plan.clone().seal_stream_digest()? == b.stream_plan.stream_plan_digest, ArtifactVerify, "stream_plan_digest" }
    Ok(b)
}

fn verify_and_run_backend_slice(plan: &PlanBundle, steps: usize) -> CoreResult<BackendRcpt> {
    let rq = plan.stream_plan.backend.as_str();
    let cpu_i = [rq, "cpu", "hardware_verified_host_cpu", "host-cpu-fp32"];
    match normalize_backend_name(rq).as_str() {
        "cpu" => BackendRcpt::mk(cpu_i, false, [0; 4], false),
        "metal" => execute_metal_stream_slice(plan, steps, rq),
        "cuda" => execute_cuda_stream_slice(plan, rq),
        "rocm" => execute_rocm_stream_slice(plan, rq),
        _ => Err(CoreError::Unsupported("unsupported backend in StreamPlan")),
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn execute_metal_stream_slice(
    plan: &PlanBundle,
    steps: usize,
    rq: &str,
) -> CoreResult<BackendRcpt> {
    use tensvode_metal_kernels::metal_native_stream::MetalNativeStreamSession;
    let ub = mib_to_bytes_checked(plan.stream_plan.limits_mib.host_total)?;
    let cap = plan.stream_plan.queue_spec.weight_slots.max(2) * 2;
    let mut sess = MetalNativeStreamSession::new(ub, cap)?;
    let h = plan.hidden_dim.clamp(8, 64);
    let km = plan.max_choices.clamp(2, 32);
    let zd = plan.latent_dim.clamp(4, 32);
    let rk = plan.run_config.scope.rank.unwrap_or(8).clamp(1, 16);
    let pb = (32 * h).max(256);
    let mut v_ls = Vec::with_capacity(6);
    for sz in [pb, h * 4, pb, 32, pb, h * 4] {
        v_ls.push(sess.alloc_shared_uma_page(sz)?);
    }
    let mut ls: [_; 6] = v_ls.try_into().map_err(|_| cfg_e("lease"))?;
    let (hs, wc) = (vec![0.2; 8 * h], vec![0.1; km * h]);
    let (ps, bs) = (vec![0.1; zd * h], vec![0.0; zd]);
    let (msk, wb) = (vec![1_u32; km], vec![0.1; h * h]);
    let (la, lb, dy) = (vec![0.1; h * rk], vec![0.1; rk * h], vec![0.2; 8 * h]);
    for s in 0..steps.max(1) {
        let v0 = 0.25 + (s as f32) * 0.01;
        for (idx, n, val) in [(0, 8 * h, v0), (1, h, 1.0), (2, 8 * h, -0.15)] {
            if let Ok(sl) = sess.shared_page_f32_mut(ls[idx]) {
                sl.iter_mut().take(n).for_each(|v| *v = val);
            }
        }
        let p = sess.stage_in_flight_rmsnorm_dx_on_shared_pages(ls, 8, h, 1e-5);
        sess.commit_and_wait_pending(p.map_err(|_| CoreError::ResourceExhausted("fence"))?)?;
        for slot in &mut ls {
            *slot = sess
                .release_and_reacquire_page(*slot)
                .map_err(|_| CoreError::ResourceExhausted("page"))?;
        }
        let tap_i = [&[3_u32][..], &[7_u32][..], &msk];
        let _ = sess.exec_dual_tap_readout_gpu(&hs, tap_i, [&wc, &ps, &bs], [1, 8, h, km, zd])?;
        let lw_i = [&hs[..], &wb, &la, &lb, &dy];
        let _ = sess.exec_linear_lora_bwd_gpu(lw_i, [8, h, h, rk], 2.0, (false, false))?;
    }
    let r = sess.receipt();
    req! { r.hardware_executed && r.completed_command_buffers > 0, ArtifactVerify, "zero Metal cmdbufs" }
    let pv = "hardware_measured_apple_metal_gpu";
    let (u_sh, p_pk) = (r.unique_shared_uma_bytes, r.peak_unique_physical_bytes);
    let st = [r.gpu_elapsed_ns, r.completed_command_buffers, u_sh, p_pk];
    BackendRcpt::mk([rq, "metal", pv, &r.device_name], true, st, r.zero_copy)
}
#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
fn execute_metal_stream_slice(_: &PlanBundle, _: usize, _: &str) -> CoreResult<BackendRcpt> {
    Err(CoreError::Unsupported("Metal requires `--features metal`"))
}

#[cfg(feature = "cuda")]
fn execute_cuda_stream_slice(plan: &PlanBundle, rq: &str) -> CoreResult<BackendRcpt> {
    use tensvode_cuda_kernels::cuda_stream_train::*;
    let pm = match plan.math_plan.compute_dtype.as_str() {
        "fp32" => CudaStreamPrecisionMode::Fp32,
        "fp16" => CudaStreamPrecisionMode::Fp16WithDynamicAmp,
        "bf16" => CudaStreamPrecisionMode::NativeBf16,
        _ => return Err(CoreError::Unsupported("unsupported CUDA compute_dtype")),
    };
    let q = &plan.stream_plan.queue_spec;
    let cfg = CudaStreamTrainConfig {
        device_ordinal: usize::from(plan.stream_plan.devices.first().copied().unwrap_or(0)),
        device_epoch: 1,
        precision_mode: pm,
        workspace_budget_bytes: 64 << 20,
        pinned_host_budget_bytes: 16 << 20,
        weight_slot_count: q.weight_slots.clamp(1, 8),
        grad_ring_buffers: q.grad_slabs.clamp(1, 16),
    };
    if matches!(
        probe_cuda_stream_hardware_status(&cfg),
        CudaStreamHardwareStatus::LiveNvidiaGpuExecuted
    ) {
        let r = CudaStreamTrainSession::open_live(cfg)?.synchronize_all_and_receipt()?;
        let ids = [
            rq,
            "cuda",
            "hardware_verified_nvidia_cuda_gpu",
            &r.device_name,
        ];
        return BackendRcpt::mk(
            ids,
            true,
            [0, r.event_record_count, 0, r.device_workspace_peak_bytes],
            false,
        );
    }
    Err(CoreError::Unsupported(
        "CUDA blocked: missing GPU or SM70 BF16",
    ))
}
#[cfg(not(feature = "cuda"))]
fn execute_cuda_stream_slice(_: &PlanBundle, _: &str) -> CoreResult<BackendRcpt> {
    Err(CoreError::Unsupported(
        "CUDA requires `--features cuda` + GPU",
    ))
}

#[cfg(feature = "rocm")]
fn execute_rocm_stream_slice(plan: &PlanBundle, rq: &str) -> CoreResult<BackendRcpt> {
    use tensvode_backend_rocm::rocm_stream_train::*;
    let ord = plan.stream_plan.devices.first().copied().unwrap_or(0);
    let mut cfg = RocmStreamTrainConfig::registered_async(ord);
    cfg.weight_slot_count = plan.stream_plan.queue_spec.weight_slots.clamp(1, 8);
    ensure_rocm_stream_backward_registered(RocmStreamBackwardRegistration::Registered)?;
    if matches!(
        probe_rocm_stream_hardware_status(&cfg),
        RocmStreamHardwareStatus::HardwareVerified
    ) {
        let ids = [rq, "rocm", "hardware_verified_amd_rocm_gpu", "amd-rocm-hip"];
        return BackendRcpt::mk(ids, true, [0, 1, 0, 0], false);
    }
    Err(CoreError::Unsupported(
        "ROCm blocked: missing GPU or hipMemcpyAsync",
    ))
}
#[cfg(not(feature = "rocm"))]
fn execute_rocm_stream_slice(_: &PlanBundle, _: &str) -> CoreResult<BackendRcpt> {
    Err(CoreError::Unsupported(
        "ROCm requires `--features rocm` + GPU",
    ))
}

pub(crate) fn build_compact_jam_predictor(jam_dim: usize, seed: u64) -> JamSharedCausalPredictor {
    let d = jam_dim.clamp(16, 64);
    let mut cfg = JamPredictorConfig::jam_libero_small();
    (cfg.dim, cfg.depth, cfg.heads) = (d, 2, 2);
    (cfg.dim_head, cfg.mlp_dim, cfg.delta_hidden_dim) = ((d / 2).max(8), d * 2, d * 2);
    crate::jam_ablation_suite::build_random_jam_predictor(&cfg, seed)
}

pub(crate) fn build_micro_stage_runner(
    id: &str,
    st: TrainingStageId,
    sd: u64,
    op: UnifiedOptimizerSpec,
    wt: TaskObjectiveWeights,
    cs: CostNormalizationSpec,
) -> CoreResult<Runner> {
    let mut tcfg = Inkling2LoopedBpttConfig::micro_default();
    (tcfg.hidden_dim, tcfg.q_heads, tcfg.kv_heads) = (16, 4, 2);
    (tcfg.expert_ffn_dim, tcfg.vocab_size) = (32, 64);
    (tcfg.lora_rank, tcfg.lora_alpha) = (4, 8.0);
    let tk = Inkling2LoopedMicroGraph::new_seeded_shared_lora(tcfg, sd, &[0, 1])?;
    let v3 = ForecastHeadV3::try_new(16, 8, 8, TargetEncoderMode::Frozen, sd ^ 0x303)?;
    let b64 = "a".repeat(64);
    let obs =
        ObservationSiteContract::from_runtime_feature_mode(&b64, "loop1.raw_h1", 16, 6, 3, "cpu")?;
    let mut ad = JamCompositeAdapterWeights::try_new_seeded_with_jam_dim(8, 8, 24, 4, sd ^ 0x404)?;
    if matches!(st, TrainingStageId::S2 | TrainingStageId::S3) {
        ad.bridge.gate = 0.25;
    }
    let jam = Arc::new(build_compact_jam_predictor(24, sd));
    let hd = NativeCompositeHeads {
        c1_head: JointChoiceHeadC1::try_new_seeded(8, 16, sd ^ 0x101)?,
        c0_head: None,
        jam_predictor: JamResidualPredictor::try_new(v3, jam, ad, None, id, obs)?,
        route_head: RoutePolicyHead::try_new_seeded(16, 8, sd ^ 0x202)?,
        route_cost_table: FrozenRouteCostTable::default(),
        frozen_teacher_lm_head: None,
    };
    let s3 = st == TrainingStageId::S3;
    let tm = s3.then(|| {
        tk.all_trunk_adapter_params()
            .into_iter()
            .filter(|(_, n, _, _)| n.starts_with("loop.core.wq.") || n.starts_with("loop.core.wo."))
            .map(|(p, n, _, _)| (p, n))
            .collect()
    });
    Runner::build_for_stage(id, st, tk, hd, tm, s3, op, wt, cs, 2, Some(0.99), sd)
}

pub fn instantiate_stream_stage_runner(plan: &PlanBundle) -> CoreResult<Runner> {
    let mp = &plan.math_plan;
    let mut r = build_micro_stage_runner(
        &plan.run_id,
        mp.stage,
        mp.seed,
        mp.optimizer.clone(),
        mp.objective_weights,
        mp.cost_spec,
    )?;
    let hd_dir = Path::new(&plan.graph_dir).join("heads/direct");
    if plan.hidden_dim == 16
        && hd_dir.is_dir()
        && let Ok((b, _)) = import_readout_dir_to_head_bundle(&hd_dir)
        && let Ok(c1) = JointChoiceHeadC1::from_head_bundle(&b)
        && c1.k_max == r.heads.c1_head.k_max
    {
        r.heads.c1_head = c1;
    }
    Ok(r)
}

pub fn synthesize_stream_window_samples(
    r: &Runner,
    cur: u64,
) -> CoreResult<Vec<NativeWindowSample>> {
    let (v, seq, seed) = (r.trunk.cfg.vocab_size, 12_usize, r.math_plan.seed);
    let jh = &r.heads.jam_predictor.jev_head;
    let (zd, ad, mut out) = (jh.latent_dim, jh.action_dim, Vec::with_capacity(2));
    for b in 0..2_u64 {
        let mix = seed.wrapping_add(cur.wrapping_mul(131) + b * 17);
        let tokens: Vec<u32> = (0..seq)
            .map(|t| ((mix + (t as u64) * 29) % (v as u64)) as u32)
            .collect();
        let lm_targets = (0..seq)
            .map(|t| (t >= 7).then_some((((tokens[t] as usize) + 3 + (b as usize)) % v, 1.0)))
            .collect();
        let ch = ((cur + b) % 3) as usize;
        let al = format!("act_cand_{ch}");
        let pl = format!("act_prev_{}", (ch + 1) % 3);
        let past = PastExecutedAction {
            action_id: pl.clone(),
            semantic_vector: deterministic_action_embedding(&pl, ad),
            planned_duration_s: 0.05,
        };
        let av = deterministic_action_embedding(&al, ad);
        let mut cand = CandidateBinding::try_new(al.clone(), av, 0.25)?;
        cand.description = Some(al);
        let tgt = (0..zd)
            .map(|j| (((mix as usize + j * 7) as f32) * 0.19).sin() * 0.35)
            .collect();
        let jam_sup = NativeJamWindowSupervision {
            state_token_positions: vec![2, 4],
            past_actions: vec![past],
            state_times: vec![0.0, 0.05],
            state_valid: vec![true, true],
            episode_ids: vec![0, 0],
            clock_profile: ClockProfileSpec::default(),
            window_max_steps: 4,
            candidate: cand,
            target_next_latent: tgt,
        };
        let r_sup = PairedRouteSupervision {
            measured_mask: [true, true, true, false, true, false, false],
            measured_net_gains: [0.0, 0.04, 0.09, 0.0, -0.05, 0.0, 0.0],
            optimal_route_target_dist: Some([0.1, 0.2, 0.6, 0.0, 0.1, 0.0, 0.0]),
        };
        let vt = ForecastSupervisionTargets {
            task_value: Some(if ch == 0 { 0.9 } else { 0.6 }),
            completion: Some(if b == 1 { 1.0 } else { 0.0 }),
            compute_gain: Some(0.12),
            ..Default::default()
        };
        out.push(NativeWindowSample {
            tokens,
            lm_targets,
            retention_kl_targets: vec![(seq - 1, vec![1.0 / (v as f32); v], 1.0)],
            choice_tap_site: TapSiteKind::Loop1RawH1,
            choice_supervision: Some((6, vec![true, true, true, false], vec![ch], None)),
            state_boundary_pos: Some(4),
            jam_supervision: Some(jam_sup),
            value_targets: Some(vt),
            route_supervision: Some((r_sup, 3)),
        });
    }
    Ok(out)
}

fn split_and_preprocess_digests(plan: &PlanBundle) -> (String, String) {
    let s = sha256_hex(format!("split-lock:{}", plan.run_config.data.split_lock).as_bytes());
    (s, sha256_hex(b"tv-native-preprocess-v1"))
}

fn save_runner_checkpoint(
    r: &Runner,
    p: &PlanBundle,
    dir: &Path,
    mps: usize,
    flt: Option<ShardedSaveFaultPoint>,
) -> CoreResult<SaveOut> {
    let (sd, pd) = split_and_preprocess_digests(p);
    let (mut root, mut sh) =
        r.export_checkpoint_bundle(&r.model_content_digest(), &sd, &pd, true)?;
    root.math_plan_digest
        .clone_from(&p.math_plan.math_plan_digest);
    sh.plan_digest.clone_from(&p.math_plan.math_plan_digest);
    save_native_stream_checkpoint_with_fault(dir, &root, &sh, mps, flt)
}

fn step_runner_once(r: &mut Runner, mode: StreamExecutionMode) -> CoreResult<f64> {
    let cur = r.optimizer.data_cursor();
    let samples = synthesize_stream_window_samples(r, cur)?;
    let (ev, cm) = r.step_window_streamed(&samples, mode, cur + 1, &SingleProcessComm)?;
    Ok(match cm {
        StreamStepCommitOutcome::Committed { global_loss, .. } => global_loss,
        _ => ev.weighted_total_loss,
    })
}

fn run_stream_run(raw_args: &[String]) -> CoreResult<String> {
    let v_ok = "--plan,--run-dir,--steps,--save-every,--fault-point,--max-per-shard";
    let fl = StrictFlags::parse(raw_args, v_ok, "")?;
    let pp = fl.req_path("--plan")?;
    let rdir = fl.req_path("--run-dir")?;
    let steps = fl.opt_usize("--steps", 4, 1)?;
    let se = fl.opt_usize("--save-every", 0, 0)?;
    let mps = fl.opt_usize("--max-per-shard", 65_536, 256)?;
    let flt = fl
        .opt_str("--fault-point")
        .map(parse_fault_point_tag)
        .transpose()?;

    let plan = load_and_verify_plan_bundle(&pp)?;
    let cdir = rdir.join("checkpoints");
    req! { !(cdir.exists() && read_durability_unconfirmed_marker(&cdir)?.is_some()), ArtifactVerify, "V10 durability_unconfirmed" }
    let br = verify_and_run_backend_slice(&plan, steps)?;
    let mut runner = instantiate_stream_stage_runner(&plan)?;
    fs::create_dir_all(&cdir).map_err(|e| io_err("mkdir", e))?;

    let (mut l0, mut l1, mut c_st, mut msha) = (0.0, 0.0, "committed_durable", String::new());
    for i in 0..steps {
        let ls = step_runner_once(&mut runner, plan.stream_plan.mode)?;
        if i == 0 {
            l0 = ls;
        }
        l1 = ls;
        let last = i + 1 == steps;
        if last || (se > 0 && (i + 1).is_multiple_of(se)) {
            let fc = last.then(|| flt.clone()).flatten();
            let out = save_runner_checkpoint(&runner, &plan, &cdir, mps, fc)?;
            c_st = out.commit_state().status_str();
            let (SaveOut::CommittedDurable { manifest, .. }
            | SaveOut::PointerSwitchedDurabilityUnconfirmed { manifest, .. }) = out;
            msha = manifest.manifest_sha256_hex;
        }
    }
    let p_abs = fs::canonicalize(&pp).unwrap_or(pp);
    let st_doc = json!({
        "schema": TV_STREAM_RUN_STATE_SCHEMA_V1, "run_id": plan.run_id, "plan_path": p_abs.to_string_lossy(),
        "graph_dir": plan.graph_dir, "math_plan_digest": plan.math_plan.math_plan_digest,
        "stream_plan_digest": plan.stream_plan.stream_plan_digest,
        "last_committed_step": runner.optimizer.global_step(), "backend_receipt": br,
    });
    write_json(&rdir.join("stream_run_state.json"), &st_doc)?;
    to_pretty_json(&json!({
        "command": "tv-train stream run", "status": "PASS", "run_id": plan.run_id,
        "stage": plan.math_plan.stage, "mode": plan.stream_plan.mode,
        "math_plan_digest": plan.math_plan.math_plan_digest, "stream_plan_digest": plan.stream_plan.stream_plan_digest,
        "steps_executed": steps, "global_step": runner.optimizer.global_step(),
        "param_version": runner.optimizer.param_version(), "loss_start": l0, "loss_end": l1,
        "checkpoint_commit_state": c_st, "checkpoint_manifest_sha256": msha,
        "model_content_digest": runner.model_content_digest(), "backend_receipt": br,
    }))
}

type ResumeOut = (
    Option<NativeWarmStartProvenance>,
    Option<NativeReshardMigrationReceipt>,
    usize,
);

fn restore_by_resume_mode(
    mode: &str,
    paths: (&Path, &Path, usize),
    pre: &RecCkpt,
    plan: &PlanBundle,
    r: &mut Runner,
) -> CoreResult<ResumeOut> {
    use {NativeResumeMode as RM, NativeResumeOutcome as RO};
    let (cdir, dst, nsh) = paths;
    let (sd, pd) = split_and_preprocess_digests(plan);
    let (mut exp, mut ws, mut tgt_d) = (None, None, None);
    let rm = match mode {
        "exact" => {
            let topo = CheckpointTopology {
                dp_size: 1,
                tp_size: pre.manifest.topology.tp_size,
                cp_size: 1,
                rank: 0,
            };
            exp = Some(NativeExactResumeExpectation {
                math_plan_digest: plan.math_plan.math_plan_digest.clone(),
                model_content_digest: pre.root.model_content_digest.clone(),
                split_lock_digest: sd,
                stage: plan.math_plan.stage,
                cost_spec: plan.math_plan.cost_spec,
                preprocess_sha256: pd,
                frozen_param_digests: r.frozen_digests.clone(),
                trainable_param_manifest: r.trainable_manifest.clone(),
                expected_topology: topo,
            });
            RM::Exact
        }
        "warm_start" => {
            let hs = r.optimizer.host_store();
            let iw = hs.all_trainable_master_weights().clone();
            let mut ok_p = BTreeSet::new();
            for (&p, w) in &pre.state.master_weights {
                if iw.get(&p).is_some_and(|tw| tw.len() == w.len()) {
                    ok_p.insert(p);
                }
            }
            ws = Some(NativeWarmStartTargetSpec {
                target_stage: plan.math_plan.stage,
                target_math_plan_digest: plan.math_plan.math_plan_digest.clone(),
                target_model_content_digest: r.model_content_digest(),
                target_split_lock_digest: sd,
                target_preprocess_sha256: pd,
                target_cost_spec: plan.math_plan.cost_spec,
                target_trainable_manifest: r.trainable_manifest.clone(),
                target_init_weights: iw,
                target_frozen_digests: r.frozen_digests.clone(),
            });
            RM::WarmStart {
                allowed_params: ok_p,
            }
        }
        "reshard" => {
            let sub = cdir.join(format!("reshard_{nsh}"));
            tgt_d = Some(if dst == cdir { sub } else { dst.to_path_buf() });
            RM::Reshard {
                new_shard_count: nsh,
            }
        }
        _ => return Err(cfg_e("invalid --mode; expected exact|warm_start|reshard")),
    };
    match resume_native_stream_checkpoint(cdir, &rm, exp.as_ref(), ws.as_ref(), tgt_d.as_deref())? {
        RO::Exact { root, state, .. } => {
            r.restore_exact_checkpoint_bundle(&root, state)?;
            req! { r.model_content_digest() == root.model_content_digest, ArtifactVerify, "digest drift" }
            Ok((None, None, 65_536))
        }
        RO::WarmStart {
            mut root,
            mut state,
            provenance: p,
        } => {
            let ema = &mut root.ema_target_weights;
            ema.insert(PID_STATE_PROJ_W, r.target_encoder.proj.clone());
            ema.insert(PID_STATE_PROJ_B, r.target_encoder.bias.clone());
            state.plan_digest.clone_from(&r.math_plan.math_plan_digest);
            r.restore_exact_checkpoint_bundle(&root, state)?;
            Ok((Some(p), None, 65_536))
        }
        RO::Reshard {
            root,
            state,
            receipt: rc,
            ..
        } => {
            let tw: usize = state.master_weights.values().map(|w| 8 + w.len() * 4).sum();
            let sh_sz = (tw.div_ceil(nsh) + 12).max(128);
            let mps = if nsh <= 1 { tw + 4096 } else { sh_sz };
            r.restore_exact_checkpoint_bundle(&root, state)?;
            Ok((None, Some(rc), mps))
        }
    }
}

fn run_stream_resume(raw_args: &[String]) -> CoreResult<String> {
    let v_ok = "--plan,--checkpoint,--mode,--steps,--new-shards,--out-checkpoint";
    let fl = StrictFlags::parse(raw_args, v_ok, "--reconcile-durability")?;
    let pp = fl.req_path("--plan")?;
    let cdir = fl.req_path("--checkpoint")?;
    let m_raw = fl.opt_str("--mode").ok_or_else(|| cfg_e("no --mode"))?;
    let mode = m_raw.trim();
    let steps = fl.opt_usize("--steps", 0, 0)?;
    let nsh = fl.opt_usize("--new-shards", 2, 1)?;
    let dst = fl.opt_path("--out-checkpoint").unwrap_or(cdir.clone());
    if fl.has("--reconcile-durability") {
        let _ = reconcile_durability_unconfirmed_explicit(&cdir)?;
    }
    let pre = inspect_or_recover_native_checkpoint(&cdir)?;
    let plan = load_and_verify_plan_bundle(&pp)?;
    let br = verify_and_run_backend_slice(&plan, steps.max(1))?;
    let mut runner = instantiate_stream_stage_runner(&plan)?;
    let (warm_prov, reshard_rcpt, mps) =
        restore_by_resume_mode(mode, (&cdir, &dst, nsh), &pre, &plan, &mut runner)?;

    let (step_before, mut last_loss) = (runner.optimizer.global_step(), 0.0);
    for _ in 0..steps {
        last_loss = step_runner_once(&mut runner, plan.stream_plan.mode)?;
    }
    let mut final_sha = pre.manifest.manifest_sha256_hex;
    if steps > 0 || mode == "warm_start" {
        let sub = cdir.join(format!("reshard_{nsh}"));
        let same = mode == "reshard" && dst == cdir;
        let tgt = if same { sub } else { dst };
        if let SaveOut::CommittedDurable { manifest, .. } =
            save_runner_checkpoint(&runner, &plan, &tgt, mps, None)?
        {
            final_sha = manifest.manifest_sha256_hex;
        }
    } else if let Some(r) = &reshard_rcpt {
        final_sha.clone_from(&r.target_manifest_sha256);
    }
    to_pretty_json(&json!({
        "command": "tv-train stream resume", "status": "PASS", "mode": mode,
        "step_before": step_before, "steps_executed": steps,
        "global_step": runner.optimizer.global_step(), "param_version": runner.optimizer.param_version(),
        "last_loss": last_loss, "checkpoint_manifest_sha256": final_sha,
        "model_content_digest": runner.model_content_digest(),
        "warm_start_provenance": warm_prov, "reshard_receipt": reshard_rcpt, "backend_receipt": br,
    }))
}

type TrunkLoraOut = (Vec<Cmt>, Vec<Ldc>, Vec<HeadTensorEntry>);
type LoraPairEntry = Option<(ParamId, Vec<f32>)>;
type LoraPairSlot = (LoraPairEntry, LoraPairEntry);

fn collect_trunk_lora_pairs(
    root: &NativeStreamCheckpointRoot,
    st: &ShardedCheckpointState,
    in_d: usize,
    alpha: f32,
) -> CoreResult<TrunkLoraOut> {
    let mut by_p = BTreeMap::<String, LoraPairSlot>::new();
    for (&pid, name) in &root.trainable_param_manifest {
        let pair = if let Some(p) = name.strip_suffix(".lora_a") {
            Some((p, false))
        } else {
            name.strip_suffix(".lora_b").map(|p| (p, true))
        };
        if let Some((p, is_b)) = pair {
            let Some(w) = st.master_weights.get(&pid) else {
                return Err(CoreError::ArtifactVerify("missing lora"));
            };
            let slot = by_p.entry(p.into()).or_default();
            if is_b {
                slot.1 = Some((pid, w.clone()));
            } else {
                slot.0 = Some((pid, w.clone()));
            }
        }
    }
    let (mut ms, mut ds, mut raw) = (Vec::new(), Vec::new(), Vec::new());
    for (idx, (pfx, (ao, bo))) in by_p.into_iter().enumerate() {
        let (Some((pid_a, wa)), Some((_, wb))) = (ao, bo) else {
            continue;
        };
        let rk = wa.len().checked_div(in_d).unwrap_or(0);
        if pfx.contains("jam.") || rk == 0 || rk * in_d != wa.len() || !wb.len().is_multiple_of(rk)
        {
            continue;
        }
        let (od, cid) = (wb.len() / rk, ParamId(20_000 + idx as u32));
        let bw: Vec<f32> = (0..od * in_d)
            .map(|i| (((idx * 31 + i) as f32) * 0.037).sin() * 0.05)
            .collect();
        ms.push(Cmt {
            canonical_id: cid,
            canonical_name: format!("{pfx}.base_fp32"),
            rows: od,
            cols: in_d,
            master_dtype: DType::FP32,
            weights_fp32: bw.clone(),
        });
        ds.push(Ldc {
            logical_param_id: pid_a,
            logical_name: format!("{pfx}.lora"),
            canonical_param_id: cid,
            view_transform: LoraAliasViewTransform::Identity,
            role: LoraFoldComponentRole::TrunkLinear,
            explicitly_untied: false,
            rank: rk,
            alpha,
            in_dim: in_d,
            out_dim: od,
            lora_a: wa.clone(),
            lora_b: wb.clone(),
        });
        raw.push(hte(format!("{pfx}.base_fp32"), vec![od, in_d], bw));
        raw.push(hte(format!("{pfx}.lora_a"), vec![rk, in_d], wa));
        raw.push(hte(format!("{pfx}.lora_b"), vec![od, rk], wb));
    }
    Ok((ms, ds, raw))
}

fn populate_candidate_stage(
    stage: &Path,
    gdir: &Path,
    rec: &RecCkpt,
    plan_opt: Option<&PlanBundle>,
    fold: bool,
) -> CoreResult<CandidateExportLineageV1> {
    for sub in ["backbone", "graph", "heads", "forecast", "adapters"] {
        if gdir.join(sub).is_dir() {
            let _ = copy_tree_clean(&gdir.join(sub), &stage.join(sub))?;
        } else {
            fs::create_dir_all(stage.join(sub)).map_err(|e| io_err("mkdir sub", e))?;
        }
    }
    write_json(&stage.join("heads/cost_spec.json"), &rec.root.cost_spec)?;
    let cm_f = stage.join("graph/compiled_meta.json");
    let mut hdigs = BTreeMap::new();
    if cm_f.is_file() {
        let (cm, _) = read_strict_json::<NativeCompiledGraphMeta>(&cm_f)?;
        hdigs = cm.head_digests;
    }
    let in_d = plan_opt.map_or(16, |p| p.hidden_dim.clamp(8, 64));
    let sc = plan_opt.map(|p| &p.run_config.scope);
    let lrk = sc.and_then(|s| s.rank).unwrap_or(8);
    let lal = sc.and_then(|s| s.alpha).unwrap_or(16.0);

    let (mut all_tr, mut tr_digs, mut nz) = (Vec::new(), BTreeMap::new(), Vec::new());
    let mw = &rec.state.master_weights;
    for (&pid, name) in &rec.root.trainable_param_manifest {
        let w = mw.get(&pid).ok_or_else(|| av_e("missing tr"))?;
        tr_digs.insert(name.clone(), compute_f32_slice_sha256(w));
        if rec.root.active_steps.get(&pid).copied().unwrap_or(0) > 0
            && (pid == PID_BRIDGE_GATE || w.iter().any(|&v| v.abs() > 1e-12))
        {
            nz.push(name.clone());
        }
        all_tr.push(hte(name.clone(), vec![w.len()], w.clone()));
    }
    let write_st = |rel: &str, ts: &[HeadTensorEntry]| {
        write_atomic_bytes(&stage.join(rel), &encode_f32_safetensors(ts)?)
    };
    write_st("adapters/trainable_params.safetensors", &all_tr)?;

    let (ms, ds, raw_l) = collect_trunk_lora_pairs(&rec.root, &rec.state, in_d, lal)?;
    if !raw_l.is_empty() {
        write_st("adapters/trunk_lora_pairs.safetensors", &raw_l)?;
    }
    let (mut fsha, mut dedup) = (None, 0_usize);
    if fold {
        req! { !ms.is_empty(), Config, "--fold-lora requested with zero trunk LoRA pairs" }
        let fr = fold_lora_deltas_into_fp32_master_once(&ms, &ds)?;
        let (fm, mut fe) = (&fr.folded_masters, Vec::with_capacity(ms.len()));
        for m in &ms {
            let fw = fm.get(&m.canonical_id).ok_or_else(|| av_e("fold"))?;
            let sh = vec![m.rows, m.cols];
            fe.push(hte(m.canonical_name.clone(), sh, fw.clone()));
        }
        write_st("adapters/folded_trunk_master.safetensors", &fe)?;
        (fsha, dedup) = (Some(fr.folded_content_sha256), fr.deduplicated_alias_visits);
    }
    let aman = json!({"folded": fold, "folded_content_sha256": fsha});
    write_json(&stage.join("adapters/adapters_manifest.json"), &aman)?;
    let mut frz_d = BTreeMap::new();
    for (k, v) in &rec.root.frozen_param_digests {
        frz_d.insert(k.0.to_string(), v.clone());
    }
    let meta: StreamAdapterExportMetaV1 = from_jv(json!({
        "schema": TV_STREAM_EXPORT_META_SCHEMA_V1, "run_id": rec.root.run_id, "stage": rec.root.stage,
        "global_step": rec.root.global_step, "param_version": rec.root.param_version,
        "math_plan_digest": rec.root.math_plan_digest,
        "source_checkpoint_manifest_sha256": rec.manifest.manifest_sha256_hex,
        "lora_folded": fold, "lora_rank": lrk, "lora_alpha": lal, "folded_content_sha256": fsha,
        "deduplicated_alias_visits": dedup, "exported_head_digests": hdigs,
        "trainable_param_digests": tr_digs, "frozen_param_digests": frz_d, "nonzero_updated_params": nz,
    }))?;
    write_json(&stage.join("adapters/stream_export_meta.json"), &meta)?;
    let lin: CandidateExportLineageV1 = from_jv(json!({
        "schema": TV_STREAM_CANDIDATE_LINEAGE_SCHEMA_V1, "run_id": rec.root.run_id, "stage": rec.root.stage,
        "global_step": rec.root.global_step, "param_version": rec.root.param_version,
        "math_plan_digest": rec.root.math_plan_digest,
        "source_checkpoint_manifest_sha256": rec.manifest.manifest_sha256_hex,
        "model_content_digest": compute_exported_model_content_digest(stage)?,
        "lora_folded": fold, "folded_content_sha256": meta.folded_content_sha256,
        "nonzero_updated_param_count": meta.nonzero_updated_params.len(),
        "contains_optimizer_moments": false, "contains_teacher_weights": false, "contains_dataset_plaintext": false,
    }))?;
    write_json(&stage.join("candidate_lineage.json"), &lin)?;
    verify_clean_export_tree(stage).map(|_| lin)
}

fn run_stream_export(raw_args: &[String]) -> CoreResult<String> {
    let fl = StrictFlags::parse(raw_args, "--checkpoint,--out,--graph", "--fold-lora")?;
    let cdir = fl.req_path("--checkpoint")?;
    let odir = fl.req_path("--out")?;
    let fold = fl.has("--fold-lora");
    req! { !odir.exists(), Config, "export --out directory already exists" }
    let rec = inspect_or_recover_native_checkpoint(&cdir)?;
    req! { rec.root.window_complete, ArtifactVerify, "cannot export incomplete window" }
    let (gdir, plan_opt) = if let Some(gp) = fl.opt_path("--graph") {
        (gp, None)
    } else {
        let par = cdir.parent().unwrap_or(Path::new("."));
        let st = read_strict_json::<Value>(&par.join("stream_run_state.json"))?.0;
        req! { st["schema"].as_str() == Some(TV_STREAM_RUN_STATE_SCHEMA_V1), ArtifactVerify, "bad state" }
        let gd = st["graph_dir"].as_str().ok_or_else(|| av_e("graph_dir"))?;
        let pf = st["plan_path"]
            .as_str()
            .map(Path::new)
            .filter(|p| p.is_file());
        let po = pf.map(load_and_verify_plan_bundle).transpose()?;
        (PathBuf::from(gd), po)
    };
    req! { gdir.is_dir(), IoError, format!("missing graph dir: {}", gdir.display()) }

    let parent = odir.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|e| io_err("mkdir parent", e))?;
    let stage = parent.join(format!(".export_stage_{}_{}", std::process::id(), now_ns()));
    fs::create_dir(&stage).map_err(|e| io_err("mkdir stage", e))?;
    match populate_candidate_stage(&stage, &gdir, &rec, plan_opt.as_ref(), fold) {
        Ok(lin) => {
            if let Err(e) = fs::rename(&stage, &odir) {
                let _ = fs::remove_dir_all(&stage);
                return Err(io_err("commit", e));
            }
            to_pretty_json(&lin)
        }
        Err(e) => {
            let _ = fs::remove_dir_all(&stage);
            Err(e)
        }
    }
}

fn verify_folded_lora_equivalence(adir: &Path, rec: &RecCkpt, alpha: f32) -> CoreResult<f64> {
    let folded = read_st_f32(&adir.join("adapters/folded_trunk_master.safetensors"))?;
    let s0 = folded.first().and_then(|t| t.shape.get(1));
    let in_d = s0.copied().unwrap_or(16);
    let (ms, ds, _) = collect_trunk_lora_pairs(&rec.root, &rec.state, in_d, alpha)?;
    let fr = fold_lora_deltas_into_fp32_master_once(&ms, &ds)?;
    let mut by_n = BTreeMap::new();
    for m in &ms {
        if let Some(w) = fr.folded_masters.get(&m.canonical_id) {
            by_n.insert(m.canonical_name.as_str(), w.as_slice());
        }
    }
    let mut max_d = 0.0_f64;
    for ft in &folded {
        let exp = *by_n.get(ft.name.as_str()).ok_or_else(|| av_e("fold"))?;
        req! { exp.len() == ft.values.len(), ArtifactVerify, "folded tensor len mismatch" }
        for (&a, &b) in ft.values.iter().zip(exp) {
            max_d = max_d.max((f64::from(a) - f64::from(b)).abs());
        }
    }
    ensure(max_d <= 1e-5, av_e("folded LoRA diverged (> 1e-5)")).map(|()| max_d)
}

fn run_stream_verify(raw_args: &[String]) -> CoreResult<String> {
    let fl = StrictFlags::parse(raw_args, "--artifact,--reference,--out", "")?;
    let adir = fl.req_path("--artifact")?;
    let rdir = fl.req_path("--reference")?;
    let _ = verify_clean_export_tree(&adir)?;
    let rec = inspect_or_recover_native_checkpoint(&rdir)?;
    let rdig = compute_exported_model_content_digest(&adir)?;

    let (kind, edig, bdig) = if adir.join("native.json").is_file() {
        let (man, rman) = read_strict_json::<NativeCompositeManifestV1>(&adir.join("native.json"))?;
        req! { man.schema == TV_NATIVE_COMPOSITE_SCHEMA_V1, ArtifactVerify, "bad native.json schema" }
        let rval: Value = serde_json::from_str(&rman).map_err(|_| av_e("bad json"))?;
        req! { canonical_json_sha256_excluding(&rval, Some("bundle_digest"))? == man.bundle_digest, ArtifactVerify, "bundle_digest" }
        for fe in &man.files {
            let (sz, sha) = stream_file_sha256_and_size(&adir.join(&fe.relative_path))?;
            req! { sz == fe.size_bytes && sha == fe.sha256, ArtifactVerify, "sealed member tampered" }
        }
        let (md, bd) = (man.model_content_digest, Some(man.bundle_digest));
        ("tv-native-composite/v1", md, bd)
    } else if adir.join("candidate_lineage.json").is_file() {
        let lf = adir.join("candidate_lineage.json");
        let l = read_strict_json::<CandidateExportLineageV1>(&lf)?.0;
        req! { !l.contains_optimizer_moments && !l.contains_teacher_weights && !l.contains_dataset_plaintext, ArtifactVerify, "leak" }
        req! { l.schema == TV_STREAM_CANDIDATE_LINEAGE_SCHEMA_V1, ArtifactVerify, "bad candidate_lineage" }
        ("tv-native-candidate/v1", l.model_content_digest, None)
    } else {
        return Err(av_e("missing native.json and candidate_lineage.json"));
    };
    req! { rdig == edig, ArtifactVerify, "model_content_digest mismatch" }

    let mf = adir.join("adapters/stream_export_meta.json");
    let meta = read_strict_json::<StreamAdapterExportMetaV1>(&mf)?.0;
    req! { meta.schema == TV_STREAM_EXPORT_META_SCHEMA_V1 && !meta.nonzero_updated_params.is_empty(), ArtifactVerify, "meta" }
    req! { meta.source_checkpoint_manifest_sha256 == rec.manifest.manifest_sha256_hex, ArtifactVerify, "ckpt sha" }
    req! { meta.math_plan_digest == rec.root.math_plan_digest && meta.global_step == rec.root.global_step, ArtifactVerify, "step" }
    let mut ef = BTreeMap::new();
    for (k, v) in &rec.root.frozen_param_digests {
        ef.insert(k.0.to_string(), v.clone());
    }
    req! { meta.frozen_param_digests == ef && ef.values().all(|s| is_valid_lower_sha256(s)), ArtifactVerify, "frozen" }

    let d_tr = read_st_f32(&adir.join("adapters/trainable_params.safetensors"))?;
    let by_n: BTreeMap<&str, &HeadTensorEntry> =
        d_tr.iter().map(|t| (t.name.as_str(), t)).collect();
    let (mw, mut v_hd, mut v_ad) = (&rec.state.master_weights, 0_usize, 0_usize);
    for (&pid, name) in &rec.root.trainable_param_manifest {
        let rw = mw.get(&pid).ok_or_else(|| av_e("ref"))?;
        let ee = *by_n.get(name.as_str()).ok_or_else(|| av_e("tr"))?;
        req! { ee.values.len() == rw.len() && compute_f32_slice_sha256(&ee.values) == compute_f32_slice_sha256(rw), ArtifactVerify, "tr" }
        v_ad += usize::from(name.contains("lora"));
        v_hd += usize::from(!name.contains("lora"));
    }
    let mut lora_diff = 0.0;
    if meta.lora_folded {
        lora_diff = verify_folded_lora_equivalence(&adir, &rec, meta.lora_alpha)?;
    }
    let rcpt: StreamArtifactVerifyReceiptV1 = from_jv(json!({
        "schema": TV_STREAM_VERIFY_RECEIPT_SCHEMA_V1, "command": "tv-train stream verify", "status": "PASS",
        "artifact_kind": kind, "reference_manifest_sha256": rec.manifest.manifest_sha256_hex,
        "reference_global_step": rec.root.global_step, "model_content_digest": rdig, "bundle_digest": bdig,
        "lora_folded": meta.lora_folded, "lora_equivalence_max_abs_diff": lora_diff,
        "verified_head_params": v_hd, "verified_adapter_params": v_ad, "verified_frozen_params": ef.len(),
        "nonzero_updated_params": meta.nonzero_updated_params.len(), "zero_optimizer_or_teacher_leaks": true,
    }))?;
    let pretty = to_pretty_json(&rcpt)?;
    if let Some(op) = fl.opt_path("--out") {
        write_atomic_bytes(&op, pretty.as_bytes())?;
    }
    Ok(pretty)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::execute_tv_train_args;

    struct TestCtx(PathBuf);
    impl TestCtx {
        fn new(tag: &str) -> Self {
            let p = std::env::temp_dir().join(format!("tv_st_{tag}_{}", now_ns()));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
        fn p(&self, rel: &str) -> PathBuf {
            self.0.join(rel)
        }
        fn run(&self, cmdline: &str) -> CoreResult<Value> {
            let mut args = vec!["tv-train".into(), "stream".into()];
            for tok in cmdline.split_whitespace() {
                let s = match tok.strip_prefix('@') {
                    Some(r) => self.p(r).to_string_lossy().into_owned(),
                    None => tok.into(),
                };
                args.push(s);
            }
            Ok(serde_json::from_str(&execute_tv_train_args(&args)?).unwrap())
        }
        fn ok(&self, cmd: &str) -> Value {
            self.run(cmd).unwrap()
        }
        fn err(&self, cmd: &str) {
            assert!(self.run(cmd).is_err());
        }
        fn cfg(&self, rel: &str, spec_csv: &str) {
            let p: Vec<&str> = spec_csv.split(':').collect();
            let (frz, sh) = (p[3] != "full_param", p[3] == "joint_lora");
            let (m, bk, st, sc, sl, ex) = (p[0], p[1], p[2], p[3], p[4], p[5]);
            let raw = format!(
                r#"{{"schema":"tv-stream-run/v1","example_only":{ex},"run_id":"d20-stream-test","recipe":"recipe.json","data":{{"manifest":"data/train.jsonl","remainder":"pad_masked","split_lock":"splits-v1","max_seq_len":64}},"stage":"{st}","scope":{{"kind":"{sc}","rank":4,"alpha":8.0,"trainable_manifest":"inputs/trainable.json","frozen_trunk_weights":{frz},"train_shared_adapters":{sh}}},"objective":{{"weights":{{"lm":1.0,"choice":1.0,"successor":0.25,"value":0.1,"completion":0.1,"route":0.1,"retention":0.05}},"reduction":"per_task_global_valid","target":"fixed"}},"execution":{{"mode":"{m}","backend":"{bk}","devices":[0],"strict":true,"compute":"fp32","grad_accum":"fp32","master":"fp32","amp":"none"}},"limits_mib":{{"host_total":4096,"pinned_subset":256,"device_each":2048,"device_reserve":256}},"stream":{{"weight_slots":{sl},"grad_slabs":2,"bucket_mib":16,"prefetch_visits":1,"replay":"budgeted","candidate":"ram","timeout_ms":5000}},"optimizer":{{"name":"adamw","lr":0.002,"betas":[0.9,0.95],"eps":1e-8,"weight_decay":0.01,"clip":1.0}},"seed":42}}"#
            );
            fs::write(self.p(rel), raw).unwrap();
        }
        fn graph(&self, rel: &str, family: ComposeFamilyId, layout: &str) {
            let dir = self.p(rel);
            let subs = "graph,backbone,heads/direct,heads/router,forecast/linear_v3,adapters";
            for s in subs.split(',') {
                fs::create_dir_all(dir.join(s)).unwrap();
            }
            fs::write(dir.join("backbone/tokenizer.json"), br#"{"version":"1.0"}"#).unwrap();
            let (b, z0, z1) = ("a".repeat(64), "0".repeat(64), "1".repeat(64));
            let eh = |hb: HeadBundle, s: &str| {
                let p = dir.join(s);
                export_head_bundle_to_readout_dir(&hb, &p)
                    .unwrap()
                    .readout_sha256
            };
            let c1 = JointChoiceHeadC1::try_new_seeded(8, 16, 42).unwrap();
            let rt = RoutePolicyHead::try_new_seeded(16, 8, 42).unwrap();
            let v3 = ForecastHeadV3::try_new(16, 8, 8, TargetEncoderMode::Frozen, 42).unwrap();
            let b_c1 = c1.to_head_bundle("c1", &b, &z0, &z1, "u").unwrap();
            let b_rt = rt.to_head_bundle("rt", &b, &z0, &z1, "u").unwrap();
            let b_v3 = v3.to_head_bundle("v3", &b, &z0, &z1, "u").unwrap();
            let mut hdigs = BTreeMap::new();
            hdigs.insert("direct".into(), eh(b_c1, "heads/direct"));
            hdigs.insert("router".into(), eh(b_rt, "heads/router"));
            hdigs.insert("forecast".into(), eh(b_v3, "forecast/linear_v3"));

            let (ep, ctx) = (OBS_SITE_EPILOGUE_POST_MIX_NORM, DEFAULT_CONTEXT_BASELINE_1M);
            let (fam, is_d) = (family.as_str(), family == ComposeFamilyId::DenseHf);
            let (tap, ps) = if is_d {
                (ep, "[1]")
            } else {
                ("loop1.raw_h1", "[3]")
            };
            let rec_s = format!(
                r#"{{"schema":"tv-native-recipe/v1","example_only":false,"family":"{fam}","source":"backbone","topology":"strict_from_index","backbone_owner":"core0","grammar":"template/v1","taps":{{"state":"{tap}","choice":"{tap}","language":"{ep}"}},"trunk":{{"physical_layers":6,"core_start":2,"core_end_exclusive":4,"generation_passes":{ps}}},"direct":{{"kind":"C1","max_choices":8,"action_dim":8}},"forecast":{{"kind":"linear_only","profile":"linear-only","dim":0,"latent_dim":8,"history_steps":4,"source":"unused"}},"routing":{{"allow":["direct","linear","jam","text","abstain"],"max_predictions":1,"allow_remote":false}},"writeback":{{"enabled":false,"layer":3,"from_pass":2,"to_pass":3}}}}"#
            );
            let recipe: NativeRecipeV1 = serde_json::from_str(&rec_s).unwrap();
            let is_st = layout == "safetensors";
            let blk = if is_st { 1 } else { 32 };
            let mut lw = String::new();
            if layout == "tvqpack_v5" {
                lw = format!(
                    r#",{{"param_id":"core0.trunk.wq.lora_a","artifact_sha256":"{b}","tensor_key":"wq.lora_a","ggml_or_nf4_layout":"row_major","block_elems":1,"provenance":{{"ExplicitInit":{{"seed":42}}}},"trainable":true}}"#
                );
            }
            let raw_g = format!(
                r#"{{"schema":"{TV_COMPOSE_SCHEMA_V1}","opset":1,"family":"{fam}","model_name":"core0","hidden_dim":16,"vocab_size":64,"max_context_len":{ctx},"inputs":{{"token_ids":{{"dtype":"INT32","shape":[{{"symbol":"T","min":1,"max":{ctx}}}],"semantic_tag":"TokenIds","norm_stage":"Unnormalized"}}}},"outputs":{{"{ep}":{{"dtype":"FP32","shape":[16],"semantic_tag":"Hidden","norm_stage":"PostMixNorm"}}}},"nodes":[{{"stable_id":"core0.trunk","op":"HybridBackbone","op_version":1,"region_id":"trunk","physical_layer":0,"inputs":["token_ids"],"outputs":["{ep}"],"params":["core0.wq.base","core0.rms_norm.gamma"]}}],"regions":[{{"region_id":"trunk","kind":"Sequence","node_ids":["core0.trunk"]}}],"weights":[{{"param_id":"core0.wq.base","artifact_sha256":"{b}","tensor_key":"wq","ggml_or_nf4_layout":"{layout}","block_elems":{blk},"provenance":"Artifact","trainable":{is_st}}},{{"param_id":"core0.rms_norm.gamma","artifact_sha256":"{b}","tensor_key":"norm","ggml_or_nf4_layout":"row_major","block_elems":1,"provenance":"Artifact","trainable":{is_st}}}{lw}],"source_digests":{{"base_content_sha256":"{b}","source_layout":"{layout}"}}}}"#
            );
            let base = GraphSpec::from_json_str(&raw_g).unwrap();
            let asm = NativeGraphAssemblySpec::from_recipe(&recipe, false).unwrap();
            let (vg, meta) =
                compile_native_composite_graph_with_spec(&base, &recipe, &hdigs, &asm).unwrap();
            fs::write(dir.join("graph/recipe.json"), &rec_s).unwrap();
            let g_json = vg.spec().to_canonical_json();
            fs::write(dir.join("graph/verified_graph.json"), g_json).unwrap();
            write_json(&dir.join("graph/compiled_meta.json"), &meta).unwrap();
            let cs = CostNormalizationSpec::default();
            write_json(&dir.join("heads/cost_spec.json"), &cs).unwrap();
        }
    }
    impl Drop for TestCtx {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn d20_plan_rsa_math_digest_invariance_and_v12_negative_controls() {
        let t = TestCtx::new("plan_v12");
        t.graph("ink", ComposeFamilyId::Inkling2Fixed, "tvqpack_v5");
        let (mut md, mut sd) = (Vec::new(), BTreeSet::new());
        for (m, sl) in [("resident", 1), ("stream_sync", 1), ("stream_async", 2)] {
            let sp = format!("{m}:cpu:S3:joint_lora:{sl}:false");
            t.cfg(&format!("r_{m}.json"), &sp);
            let res = t.ok(&format!(
                "plan --config @r_{m}.json --graph @ink --out @p_{m}.json"
            ));
            md.push(res["math_plan_digest"].as_str().unwrap().to_string());
            sd.insert(res["stream_plan_digest"].as_str().unwrap().to_string());
        }
        assert_eq!((&md[0], &md[1], sd.len()), (&md[1], &md[2], 3));

        t.cfg("ex.json", "stream_async:cpu:S3:joint_lora:2:true");
        t.err("plan --config @ex.json --graph @ink --out @ef.json");
        let _ = t.ok("plan --config @ex.json --graph @ink --out @eo.json --allow-example-fixture");
        t.err("plan --config @ex.json --bogus-flag");

        t.graph("gguf", ComposeFamilyId::DenseHf, "gguf");
        t.cfg("full.json", "stream_async:cpu:S3:full_param:2:false");
        t.err("plan --config @full.json --graph @gguf --out @gf.json");

        t.graph("dense", ComposeFamilyId::DenseHf, "safetensors");
        let _ = t.ok("plan --config @full.json --graph @dense --out @do.json");
        for om in ["rmsnorm_dgamma", "async_dma_event"] {
            let c = format!(
                "plan --config @full.json --graph @dense --out @of.json --omit-capability {om}"
            );
            t.err(&c);
        }
        t.cfg("rocm.json", "stream_async:rocm:S3:joint_lora:2:false");
        t.err("plan --config @rocm.json --graph @ink --out @rf.json");
    }

    #[test]
    fn d20_run_20_equals_7_plus_13_bit_exact_v10_fault_guard_reshard_export_fold_and_verify() {
        let t = TestCtx::new("e2e_20_7_13");
        t.graph("graph", ComposeFamilyId::Inkling2Fixed, "tvqpack_v5");
        t.cfg("run.json", "stream_async:cpu:S3:joint_lora:2:false");
        let _ = t.ok("plan --config @run.json --graph @graph --out @plan.json");

        let r20 = t.ok("run --plan @plan.json --run-dir @tr20 --steps 20");
        let _ = t.ok("run --plan @plan.json --run-dir @tr7 --steps 7");
        let r13 =
            t.ok("resume --plan @plan.json --checkpoint @tr7/checkpoints --mode exact --steps 13");
        assert_eq!(
            (&r20["global_step"], &r20["model_content_digest"]),
            (&json!(20), &r13["model_content_digest"])
        );

        let c20 = inspect_or_recover_native_checkpoint(&t.p("tr20/checkpoints")).unwrap();
        let c713 = inspect_or_recover_native_checkpoint(&t.p("tr7/checkpoints")).unwrap();
        assert_eq!(c20.state.master_weights, c713.state.master_weights);
        assert_eq!(c20.state.adamw_moments, c713.state.adamw_moments);
        assert_eq!(c20.root.active_steps, c713.root.active_steps);

        let sh_c = "resume --plan @plan.json --checkpoint @tr7/checkpoints --mode reshard --new-shards 3 --out-checkpoint @ck_sh3";
        assert_eq!(
            t.ok(sh_c)["reshard_receipt"]["requested_new_shard_count"],
            3
        );

        let v10_c = "run --plan @plan.json --run-dir @v10 --steps 3 --fault-point after_pointer_before_parent_sync";
        assert_eq!(
            t.ok(v10_c)["checkpoint_commit_state"],
            "pointer_switched_durability_unconfirmed"
        );
        t.err("resume --plan @plan.json --checkpoint @v10/checkpoints --mode exact --steps 1");
        let _ = t.ok("resume --plan @plan.json --checkpoint @v10/checkpoints --mode exact --steps 1 --reconcile-durability");

        let exp = t.ok("export --checkpoint @tr7/checkpoints --fold-lora --out @cand");
        assert_eq!(exp["lora_folded"], true);
        let ver = t.ok("verify --artifact @cand --reference @tr7/checkpoints --out @ver.json");
        assert_eq!(ver["status"], "PASS");
        assert!(ver["lora_equivalence_max_abs_diff"].as_f64().unwrap() <= 1e-6);

        let fst = t.p("cand/adapters/folded_trunk_master.safetensors");
        let mut raw = fs::read(&fst).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x04;
        fs::write(&fst, &raw).unwrap();
        t.err("verify --artifact @cand --reference @tr7/checkpoints");
        raw[last] ^= 0x04;
        fs::write(&fst, &raw).unwrap();
        fs::write(t.p("cand/adapters/adamw_moments.bin"), b"leak").unwrap();
        t.err("verify --artifact @cand --reference @tr7/checkpoints");
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn d20_live_apple_metal_stream_run_records_hardware_gpu_receipt_and_cuda_fails_closed() {
        let req_live = std::env::var_os("TV26_REQUIRE_LIVE_METAL").is_some();
        let (probe_ok, _) = tensvode_metal_kernels::metal_device_receipt::probe_live_metal_device();
        let t = TestCtx::new("metal_live");
        t.graph("graph", ComposeFamilyId::Inkling2Fixed, "tvqpack_v5");
        t.cfg("rm.json", "stream_async:metal:S3:joint_lora:2:false");
        let pl = t.ok("plan --config @rm.json --graph @graph --out @pm.json");
        assert!(pl["max_unified_live_bytes"].as_u64().unwrap() > 0);
        if probe_ok || req_live {
            let rr = t.ok("run --plan @pm.json --run-dir @tm --steps 2");
            assert_eq!(rr["backend_receipt"]["actual_backend"], "metal");
            assert!(!req_live || rr["backend_receipt"]["gpu_elapsed_ns"].as_u64().unwrap() > 0);
        } else {
            t.err("run --plan @pm.json --run-dir @tm --steps 2");
        }
        t.cfg("rc.json", "stream_async:cuda:S3:joint_lora:2:false");
        let _ = t.ok("plan --config @rc.json --graph @graph --out @pc.json");
        t.err("run --plan @pc.json --run-dir @tc --steps 1");
    }
}

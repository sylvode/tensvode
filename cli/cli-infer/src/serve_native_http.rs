//! Single-load `tv-native-composite/v1` release bundle loader, concurrent open coalescing (`C09`),
//! whole-bundle integrity & offline probe verifier (`C10`), durable CAS generation & monotonic
//! `activation_epoch` hot-swap/rollback manager (`C13`), and `POST /v1/native/*` HTTP handlers (`D21`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::TcpStream;
use std::ops::Deref;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_builder::inkling2_fused_tvqpack::{
    Inkling2FusedRuntime, is_inkling2_fused_tvqpack_dir,
};
use tensvode_engine_builder::inkling2_native_bridge::Inkling2WorkingWeights;
use tensvode_engine_builder::native_model::*;
use tensvode_engine_plan::{
    NativeCompiledGraphMeta, NativeGraphAssemblySpec, compile_native_composite_graph_with_spec,
};
use tensvode_engine_sdk::RequestedExecutionConfig;
use tensvode_model_head::*;
use tensvode_model_ir::*;
use tensvode_model_jam::{
    JamResidualPredictor, load_composite_release_strict, run_fixed_composite_candidate_probe,
};

pub use crate::native_bundle_seal::*;
pub use crate::openai_serve::identity::{
    NativeBundleLimits, NativeOfflineVerifyReport, NativeReleaseJournal, PreparedReleaseSwitch,
    compute_native_profile_digest,
};
pub(crate) use crate::openai_serve::identity::{
    lookup_server_native_runtime, register_server_native_runtime, unregister_server_native_runtime,
};
use crate::openai_serve::{ServerState, write_http_response, write_json_error};
pub use crate::serve_action_decisions_http::{
    CalSampleRow, NativeCalibrationFileDoc, mk_s1_cal_key, write_file_atomic_synced,
    write_json_synced,
};

pub const TV_NATIVE_PROBES_SCHEMA_V1: &str = "tv-native-probes/v1";
pub const TV_NATIVE_STREAM_SCHEMA_V1: &str = "tv-native-stream/v1";
pub const TV_NATIVE_RELEASE_JOURNAL_SCHEMA_V1: &str = "tv-native-release-journal/v1";

static TRUNK_LOADS: OnceLock<Mutex<HashMap<String, usize>>> = OnceLock::new();

fn io_err(ctx: &str, e: impl std::fmt::Display) -> CoreError {
    CoreError::IoError(format!("{ctx}: {e}"))
}
fn verify_that(ok: bool, msg: &'static str) -> CoreResult<()> {
    ok.then_some(()).ok_or(CoreError::ArtifactVerify(msg))
}
fn layout_that(ok: bool, msg: &'static str) -> CoreResult<()> {
    ok.then_some(()).ok_or(CoreError::InvalidLayout(msg))
}
fn record_physical_trunk_load(dig: &str) {
    if let Ok(mut g) = TRUNK_LOADS.get_or_init(Default::default).lock() {
        *g.entry(dig.into()).or_insert(0) += 1;
    }
}
#[must_use]
pub fn physical_trunk_loads_for_digest(dig: &str) -> usize {
    TRUNK_LOADS
        .get_or_init(Default::default)
        .lock()
        .ok()
        .and_then(|g| g.get(dig).copied())
        .unwrap_or(0)
}

pub fn compile_single_trunk_graph(
    rec: &NativeRecipeV1,
    h: usize,
    vocab: usize,
    bsha: &str,
    hdigs: &BTreeMap<String, String>,
    allow_ex: bool,
) -> CoreResult<(VerifiedGraph, NativeCompiledGraphMeta)> {
    verify_that(
        h > 0 && vocab >= 16 && is_valid_lower_sha256(bsha),
        "bad graph dims",
    )?;
    let (ow, ctx, ep) = (
        &rec.backbone_owner,
        DEFAULT_CONTEXT_BASELINE_1M,
        OBS_SITE_EPILOGUE_POST_MIX_NORM,
    );
    let raw = format!(
        r#"{{"schema":"{TV_COMPOSE_SCHEMA_V1}","opset":1,"family":"{}","model_name":"{ow}","hidden_dim":{h},"vocab_size":{vocab},"max_context_len":{ctx},"inputs":{{"token_ids":{{"dtype":"INT32","shape":[{{"symbol":"T","min":1,"max":{ctx}}}],"semantic_tag":"TokenIds","norm_stage":"Unnormalized"}}}},"outputs":{{"{ep}":{{"dtype":"FP32","shape":[{h}],"semantic_tag":"Hidden","norm_stage":"PostMixNorm"}}}},"nodes":[{{"stable_id":"{ow}.trunk","op":"HybridBackbone","op_version":1,"region_id":"trunk","physical_layer":0,"inputs":["token_ids"],"outputs":["{ep}"]}}],"regions":[{{"region_id":"trunk","kind":"Sequence","node_ids":["{ow}.trunk"]}}],"source_digests":{{"base_content_sha256":"{bsha}"}}}}"#,
        rec.family
    );
    let (g, s) = (
        GraphSpec::from_json_str(&raw)?,
        NativeGraphAssemblySpec::from_recipe(rec, allow_ex)?,
    );
    compile_native_composite_graph_with_spec(&g, rec, hdigs, &s)
}

pub fn validate_alias_map(aliases: &BTreeMap<String, String>, owner: &str) -> CoreResult<()> {
    let valid = ["embed_tokens", "loop_core", "lm_head"].map(|s| format!("{owner}.{s}"));
    let ok = !aliases.is_empty()
        && aliases
            .iter()
            .all(|(a, t)| !a.trim().is_empty() && valid.contains(t));
    verify_that(ok, "invalid alias")
}

pub fn stream_file_sha256_and_len(file: &mut File, max_bytes: u64) -> CoreResult<(u64, String)> {
    let meta = file.metadata().map_err(|e| io_err("fstat", e))?;
    verify_that(meta.is_file(), "member is not a regular file")?;
    let expected = meta.len();
    if expected > max_bytes {
        return Err(CoreError::ResourceExhausted(
            "member > max_member_file_bytes",
        ));
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|e| io_err("seek", e))?;
    let (mut hasher, mut buf, mut total) = (Sha256::new(), [0_u8; 64 * 1024], 0_u64);
    loop {
        let n = file.read(&mut buf).map_err(|e| io_err("read", e))?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        hasher.update(&buf[..n]);
    }
    verify_that(total == expected, "size drift while hashing")?;
    file.seek(SeekFrom::Start(0))
        .map_err(|e| io_err("rewind", e))?;
    let hex: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok((total, hex))
}

pub fn open_verified_regular_member(root: &Path, rel: &str) -> CoreResult<(PathBuf, File)> {
    verify_that(
        !rel.is_empty() && !rel.starts_with('/') && !rel.contains('\\'),
        "bad rel path",
    )?;
    let mut cur = root.to_path_buf();
    for comp in Path::new(rel).components() {
        let Component::Normal(part) = comp else {
            return Err(CoreError::ArtifactVerify("`..` forbidden"));
        };
        cur.push(part);
        let sym = fs::symlink_metadata(&cur).map_err(|e| io_err("lstat", e))?;
        verify_that(!sym.file_type().is_symlink(), "symlinks forbidden")?;
    }
    let f = File::open(&cur).map_err(|e| io_err("open", e))?;
    Ok((cur, f))
}

fn hash_member(root: &Path, rel: &str, max_b: u64) -> CoreResult<(u64, String)> {
    stream_file_sha256_and_len(&mut open_verified_regular_member(root, rel)?.1, max_b)
}

pub fn verify_dir_no_symlinks_or_training_leaks(root: &Path) -> CoreResult<Vec<String>> {
    let m = fs::symlink_metadata(root).map_err(|e| io_err("stat", e))?;
    verify_that(
        !m.file_type().is_symlink() && m.is_dir(),
        "root must be real dir",
    )?;
    let mut files = Vec::new();
    collect_regular_files(root, root, &mut files)?;
    files.sort();
    Ok(files)
}

fn collect_regular_files(root: &Path, cur: &Path, out: &mut Vec<String>) -> CoreResult<()> {
    for ent in fs::read_dir(cur).map_err(|e| io_err("readdir", e))? {
        let p = ent.map_err(|e| io_err("dirent", e))?.path();
        let sym = fs::symlink_metadata(&p).map_err(|e| io_err("lstat", e))?;
        verify_that(!sym.file_type().is_symlink(), "symlink rejected")?;
        let rel = p
            .strip_prefix(root)
            .map_err(|_| CoreError::ArtifactVerify("escaped"))?
            .to_string_lossy()
            .replace('\\', "/");
        if rel.starts_with('.') {
            continue;
        }
        let low = rel.to_ascii_lowercase();
        let f = low.rsplit('/').next().unwrap_or(&low);
        let bad_ext = low.starts_with("keys/")
            || f.ends_with(".pem")
            || f.ends_with(".key")
            || (f.starts_with("train") && f.ends_with(".jsonl"));
        let bad_kw = ["secret", "optimizer", "adam_moment"]
            .iter()
            .any(|s| f.contains(s))
            || f.starts_with("teacher")
            || f.starts_with("blind_test");
        verify_that(
            !bad_ext && !bad_kw,
            "forbidden training/optimizer/teacher/secret file",
        )?;
        if sym.is_dir() {
            collect_regular_files(root, &p, out)?;
        } else {
            verify_that(sym.is_file(), "non-regular file")?;
            out.push(rel);
        }
    }
    Ok(())
}

pub fn compute_candidate_model_content_digest(root: &Path) -> CoreResult<String> {
    let (mut hasher, mut matched) = (Sha256::new(), false);
    hasher.update(b"tv-native-model-content-v1\0");
    let pfx = ["graph/", "backbone/", "heads/", "forecast/", "adapters/"];
    for rel in verify_dir_no_symlinks_or_training_leaks(root)? {
        if pfx.iter().any(|p| rel.starts_with(p)) {
            matched = true;
            let (sz, sha) = hash_member(root, &rel, 64 << 30)?;
            hasher.update(format!("{rel}\0{sz}:{sha}\n").as_bytes());
        }
    }
    verify_that(matched, "zero model content files in candidate")?;
    let hex: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok(hex)
}

pub fn compute_native_manifest_bundle_digest(m: &NativeCompositeManifestV1) -> CoreResult<String> {
    let v = serde_json::to_value(m).map_err(|_| CoreError::Config("manifest"))?;
    canonical_json_sha256_excluding(&v, Some("bundle_digest"))
}

fn open_verified_for_cas(
    dir: &Path,
    lim: &NativeBundleLimits,
    ep: u64,
) -> CoreResult<Arc<LoadedNativeBundle>> {
    let b = LoadedNativeBundle::open_from_release_dir(
        dir,
        RequestedExecutionConfig::default(),
        lim,
        ep,
        ep,
    )?;
    if lim.run_probes_on_open {
        let _ = b.verify_offline_probes()?;
    }
    Ok(b)
}

pub fn load_and_recover_release_journal(
    root: &Path,
    lim: &NativeBundleLimits,
) -> CoreResult<NativeReleaseJournal> {
    let raw =
        fs::read_to_string(root.join("native_generations.json")).map_err(|e| io_err("read", e))?;
    reject_duplicate_json_keys(&raw)?;
    let mut j: NativeReleaseJournal =
        serde_json::from_str(&raw).map_err(|_| CoreError::ArtifactCorrupted("journal"))?;
    verify_that(
        j.schema == TV_NATIVE_RELEASE_JOURNAL_SCHEMA_V1 && j.activation_epoch > 0,
        "bad journal",
    )?;
    if let Some(prep) = j.prepared.take() {
        let cf = root.join("current");
        let cur_s = cf
            .is_file()
            .then(|| fs::read_to_string(&cf))
            .transpose()
            .map_err(|e| io_err("cur", e))?;
        let ok = !prep.pointer_switched_unconfirmed
            && !cur_s.is_some_and(|s| s.trim() != j.current_release_id);
        verify_that(ok, "PointerSwitchedDurabilityUnconfirmed")?;
        write_json_synced(root, "native_generations.json", &j)?;
    }
    let _ = open_verified_for_cas(&root.join(&j.current_release_id), lim, j.activation_epoch)?;
    Ok(j)
}

pub fn publish_or_switch_native_release_cas(
    root: &Path,
    exp_cur: Option<&str>,
    tid: &str,
    lim: &NativeBundleLimits,
) -> CoreResult<NativeReleaseJournal> {
    if !is_valid_wire_id_token(tid) {
        return Err(CoreError::Config("invalid target_release_id token"));
    }
    fs::create_dir_all(root).map_err(|e| io_err("mkdir", e))?;
    let has_j = root.join("native_generations.json").is_file();
    let existing = has_j
        .then(|| load_and_recover_release_journal(root, lim))
        .transpose()?;
    verify_that(
        exp_cur.is_none_or(|e| existing.as_ref().map(|j| j.current_release_id.as_str()) == Some(e)),
        "CAS current mismatch",
    )?;
    let next_ep = existing.as_ref().map_or(1, |j| j.activation_epoch + 1);
    let mut lim_p = lim.clone();
    lim_p.run_probes_on_open = true;
    verify_that(
        open_verified_for_cas(&root.join(tid), &lim_p, next_ep)?
            .manifest
            .release_id
            == tid,
        "dir != release_id",
    )?;

    let old_id = existing.as_ref().map(|j| j.current_release_id.clone());
    let mut history = existing
        .as_ref()
        .map_or_else(Vec::new, |j| j.activation_history.clone());
    if let Some(mut sj) = existing.clone() {
        let pv = json!({"old_release_id": old_id, "new_release_id": tid, "target_epoch": next_ep, "pointer_switched_unconfirmed": false});
        sj.prepared = serde_json::from_value(pv).ok();
        write_json_synced(root, "native_generations.json", &sj)?;
    }
    write_file_atomic_synced(
        &root.join("prepared"),
        format!("{tid}@{next_ep}\n").as_bytes(),
    )?;
    let prev = old_id
        .filter(|p| p != tid)
        .or_else(|| existing.and_then(|j| j.previous_active_release_id));
    write_file_atomic_synced(&root.join("current"), format!("{tid}\n").as_bytes())?;
    if let Some(ref pa) = prev {
        write_file_atomic_synced(&root.join("previous_active"), format!("{pa}\n").as_bytes())?;
    }
    history.push((next_ep, tid.into()));
    let cv = json!({"schema": TV_NATIVE_RELEASE_JOURNAL_SCHEMA_V1, "current_release_id": tid, "previous_active_release_id": prev, "activation_epoch": next_ep, "activation_history": history, "prepared": null});
    let committed: NativeReleaseJournal =
        serde_json::from_value(cv).map_err(|_| CoreError::Config("journal"))?;
    write_json_synced(root, "native_generations.json", &committed)?;
    let _ = fs::remove_file(root.join("prepared"));
    Ok(committed)
}

type FlightKey = (PathBuf, String, String);
#[derive(Default)]
struct NativeFlightTable {
    settled: HashMap<FlightKey, Weak<LoadedNativeBundle>>,
    locks: HashMap<FlightKey, Arc<Mutex<()>>>,
}
static NATIVE_FLIGHT_TABLE: OnceLock<Mutex<NativeFlightTable>> = OnceLock::new();

#[derive(Debug)]
pub struct NativeBundleShared {
    pub release_dir: PathBuf,
    pub manifest: NativeCompositeManifestV1,
    pub recipe: NativeRecipeV1,
    pub tokenizer_sha256: String,
    pub profile_digest: String,
    pub executed_backend_label: String,
    pub quant_label: String,
    pub direct_c1: JointChoiceHeadC1,
    pub jam_predictor: Option<Arc<JamResidualPredictor>>,
    pub calibrator: CascadeChoiceCalibrator,
    pub estimated_resident_bytes: u64,
}

#[derive(Debug)]
pub struct LoadedNativeBundle {
    pub shared: Arc<NativeBundleShared>,
    pub generation: Arc<NativeGeneration>,
    pub cache_namespace: String,
    active_request_leases: AtomicUsize,
    observed_surface_handles: Mutex<BTreeMap<String, usize>>,
}
impl Deref for LoadedNativeBundle {
    type Target = NativeBundleShared;
    fn deref(&self) -> &Self::Target {
        &self.shared
    }
}

impl LoadedNativeBundle {
    fn make_instance(
        shared: Arc<NativeBundleShared>,
        generation: Arc<NativeGeneration>,
    ) -> Arc<Self> {
        let d12 = &shared.manifest.bundle_digest[..12];
        let cache_namespace = format!(
            "native-g{}-e{}:{d12}",
            generation.generation_id, generation.activation_epoch
        );
        Arc::new(Self {
            shared,
            generation,
            cache_namespace,
            active_request_leases: AtomicUsize::new(0),
            observed_surface_handles: Mutex::new(BTreeMap::new()),
        })
    }

    pub fn open_coalesced(
        dir: &Path,
        cfg: RequestedExecutionConfig,
        lim: &NativeBundleLimits,
        gid: u64,
        ep: u64,
    ) -> CoreResult<(Arc<Self>, bool)> {
        crate::validate_requested_execution_config(&cfg)?;
        let canon = fs::canonicalize(dir).map_err(|e| io_err("canonicalize", e))?;
        let pol = format!(
            "{:?}:{}:{:?}",
            cfg.backend, cfg.device_ordinal, cfg.execution_mode
        );
        let key = (
            canon.clone(),
            read_and_validate_native_manifest(&canon)?.bundle_digest,
            pol,
        );
        let mtx = NATIVE_FLIGHT_TABLE.get_or_init(Default::default);
        let key_lock = {
            let mut tbl = mtx
                .lock()
                .map_err(|_| CoreError::IoError("flight".into()))?;
            if let Some(ex) = tbl.settled.get(&key).and_then(Weak::upgrade) {
                return ex.with_epoch(gid, ep).map(|b| (b, true));
            }
            Arc::clone(tbl.locks.entry(key.clone()).or_default())
        };
        let _guard = key_lock
            .lock()
            .map_err(|_| CoreError::IoError("key lock".into()))?;
        if let Ok(tbl) = mtx.lock()
            && let Some(ex) = tbl.settled.get(&key).and_then(Weak::upgrade)
        {
            return ex.with_epoch(gid, ep).map(|b| (b, true));
        }
        let arc = Self::open_from_release_dir(&canon, cfg, lim, gid, ep)?;
        if let Ok(mut tbl) = mtx.lock() {
            tbl.settled.insert(key, Arc::downgrade(&arc));
        }
        Ok((arc, false))
    }

    fn with_epoch(self: &Arc<Self>, gid: u64, ep: u64) -> CoreResult<Arc<Self>> {
        if self.generation.activation_epoch == ep && self.generation.generation_id == gid {
            return Ok(Arc::clone(self));
        }
        let g = &self.generation;
        let ng = NativeGeneration::try_new(
            gid,
            ep,
            self.manifest.release_id.clone(),
            g.graph.clone(),
            g.graph_meta.clone(),
            g.trunk.clone(),
            g.direct_c1.clone(),
            g.direct_c0.clone(),
            g.forecast_v3.clone(),
            g.jam_bridge.clone(),
            g.router.clone(),
            g.writeback.clone(),
            g.cost_spec,
        )?;
        Ok(Self::make_instance(Arc::clone(&self.shared), Arc::new(ng)))
    }

    pub fn open_from_release_dir(
        dir: &Path,
        cfg: RequestedExecutionConfig,
        lim: &NativeBundleLimits,
        gid: u64,
        ep: u64,
    ) -> CoreResult<Arc<Self>> {
        let (all_disk, manifest) = (
            verify_dir_no_symlinks_or_training_leaks(dir)?,
            read_and_validate_native_manifest(dir)?,
        );
        let (mut declared, mut total_bytes) = (BTreeSet::new(), 0_u64);
        for rec in &manifest.files {
            let (len, sha) = hash_member(dir, &rec.relative_path, lim.max_member_file_bytes)?;
            verify_that(
                len == rec.size_bytes && sha == rec.sha256,
                "member size/SHA-256 mismatch",
            )?;
            declared.insert(rec.relative_path.clone());
            total_bytes = total_bytes.saturating_add(len);
        }
        verify_that(
            all_disk
                .iter()
                .all(|r| r == "native.json" || declared.contains(r)),
            "extra file",
        )?;

        let recomp = compute_candidate_model_content_digest(dir)?;
        let cm = manifest.calibrator_for_model_digest.as_deref() == Some(recomp.as_str());
        verify_that(
            recomp == manifest.model_content_digest && cm,
            "model_content_digest mismatch",
        )?;
        let calibrator = read_member_json::<NativeCalibrationFileDoc>(
            dir,
            "calibration/cascade_calibrator.json",
        )?
        .into_calibrator()?;
        calibrator.verify_model_digest(&recomp)?;

        let recipe: NativeRecipeV1 = read_member_json(dir, "graph/recipe.json")?;
        let meta_d: NativeCompiledGraphMeta = read_member_json(dir, "graph/compiled_meta.json")?;
        let r_ok = recipe.backbone_owner == manifest.backbone_owner
            && recipe.family == manifest.family
            && recipe.forecast.profile == manifest.predictor
            && recipe.trunk.generation_passes == manifest.generation_passes;
        verify_that(r_ok, "recipe.json != native.json")?;
        validate_alias_map(
            &read_member_json(dir, "graph/alias_table.json")?,
            &manifest.backbone_owner,
        )?;

        let (trunk, backend_lbl, quant_lbl, tok_sha, base_sha) =
            load_single_native_trunk(dir, cfg)?;
        let h_dim = trunk.hidden_dim();
        let (vg, meta) = compile_single_trunk_graph(
            &recipe,
            h_dim,
            trunk.vocab_size(),
            &base_sha,
            &meta_d.head_digests,
            lim.allow_example_recipe,
        )?;
        verify_that(meta == meta_d, "compiled_meta.json mismatch")?;
        record_physical_trunk_load(&manifest.bundle_digest);

        let direct_c1 = JointChoiceHeadC1::from_head_bundle(&import_verified_head(
            dir,
            "heads/direct",
            &meta.head_digests["direct"],
        )?)?;
        let rt_head = RoutePolicyHead::from_head_bundle(&import_verified_head(
            dir,
            "heads/router",
            &meta.head_digests["router"],
        )?)?;
        let h_ok = direct_c1.hidden_dim == h_dim
            && direct_c1.k_max == recipe.direct.max_choices
            && rt_head.hidden_dim == h_dim;
        layout_that(h_ok, "head dim")?;

        let cost_spec: CostNormalizationSpec = read_member_json(dir, "heads/cost_spec.json")?;
        cost_spec.validate()?;
        let cost_dig = compute_cost_spec_digest(&cost_spec, false)?;
        let (mut fv3, jb, jam_predictor) =
            load_native_forecast_component(dir, &recipe, h_dim, &meta.head_digests)?;
        fv3.calibration_temp = None;
        let (prov, prb): (Value, Value) = (
            read_member_json(dir, "provenance/lineage.json")?,
            read_member_json(dir, "probes/offline_probes.json")?,
        );
        let p_ok = prov["contains_training_plaintext"].as_bool() == Some(false)
            && prov["contains_secrets"].as_bool() == Some(false)
            && prov["model_content_digest"].as_str() == Some(recomp.as_str())
            && prb["schema"].as_str() == Some(TV_NATIVE_PROBES_SCHEMA_V1);
        verify_that(p_ok, "lineage/probes failed")?;
        let cal_dig = prov["calibrator_digest"]
            .as_str()
            .filter(|s| is_valid_lower_sha256(s))
            .ok_or(CoreError::ArtifactVerify("calibrator_digest"))?
            .to_string();

        let gc1 = NativeDirectC1Head {
            max_choices: direct_c1.k_max,
            hidden_dim: h_dim,
            weights: direct_c1.w_choice.clone(),
            temperature: 1.0,
            calibrator_digest: Some(cal_dig),
        };
        let generation = Arc::new(NativeGeneration::try_new(
            gid,
            ep,
            manifest.release_id.clone(),
            vg,
            meta,
            trunk,
            gc1,
            None,
            fv3,
            jb,
            NativeRouterHead::try_new_seeded(h_dim, 505)?,
            None,
            cost_spec,
        )?);
        let obs_raws: [String; 3] = read_member_json(dir, "graph/observation_contracts.json")?;
        let obs: Vec<_> = obs_raws
            .iter()
            .map(|r| ObservationSiteContract::from_json_strict(r))
            .collect::<CoreResult<_>>()?;
        let tsha = &generation.template.template_sha256;
        let o_ok = obs
            .iter()
            .all(|c| c.hidden_dim == h_dim && &c.template_sha256 == tsha)
            && obs[0].token_selection == OBS_TOKEN_STATE_BOUNDARY
            && obs[1].token_selection == OBS_TOKEN_CHOICE_BOUNDARY;
        verify_that(o_ok, "obs mismatch")?;

        let profile_digest = compute_native_profile_digest(
            &manifest.family,
            &manifest.predictor,
            direct_c1.k_max,
            &manifest.readouts,
            &cost_dig,
        );
        let shared = Arc::new(NativeBundleShared {
            release_dir: dir.to_path_buf(),
            manifest,
            recipe,
            tokenizer_sha256: tok_sha,
            profile_digest,
            executed_backend_label: backend_lbl,
            quant_label: quant_lbl,
            direct_c1,
            jam_predictor,
            calibrator,
            estimated_resident_bytes: total_bytes.max(1_048_576),
        });
        let bundle = Self::make_instance(shared, generation);
        if lim.run_probes_on_open {
            let _ = bundle.verify_offline_probes()?;
        }
        Ok(bundle)
    }

    #[must_use]
    pub fn trunk_handle_id(&self) -> usize {
        self.generation.trunk.trunk_handle_id()
    }
    pub fn record_surface_access(&self, surface: &str) -> usize {
        let h = self.trunk_handle_id();
        if let Ok(mut g) = self.observed_surface_handles.lock() {
            g.insert(surface.into(), h);
        }
        h
    }
    #[must_use]
    pub fn observed_surface_handles(&self) -> BTreeMap<String, usize> {
        self.observed_surface_handles
            .lock()
            .map_or_else(|_| BTreeMap::new(), |g| g.clone())
    }
    #[must_use]
    pub fn active_lease_count(&self) -> usize {
        self.active_request_leases.load(Ordering::Acquire)
    }

    pub fn verify_offline_probes(&self) -> CoreResult<NativeOfflineVerifyReport> {
        let h0 = self.record_surface_access("verify.entry");
        let (txt, tr) = self.generate_text_on_single_trunk("p-txt", "diagnose", 2, None, None)?;
        let ht = self.record_surface_access("probe.text");
        let mut act = build_probe_action_req(self, "p-ch", 900, probe_candidates())?;
        let (ar, arcpt) = self.evaluate_action_request(&act)?;
        ar.validate_against_request(&act, Some(self.generation.generation_id))?;
        let hd = self.record_surface_access("probe.direct");
        if let Some(ref jam) = self.jam_predictor {
            run_fixed_composite_candidate_probe(jam)?;
        }
        let n_fc = mk_native_action_req(
            &self.manifest.release_id,
            "p-ch",
            NativeRequestMode::Forecast,
            act.clone(),
        );
        let fc = NativeModel::new(Arc::clone(&self.generation))
            .forward(&n_fc, &self.default_route_caps(1_000, true))?;
        let hf = self.record_surface_access("probe.forecast");
        (act.request_id, act.budget_ms) = ("p-bgt".into(), 1);
        act.request_digest = act.compute_digest()?;
        let (tight, _) = self.evaluate_action_request(&act)?;
        let same_h = [ht, hd, hf].into_iter().all(|h| h == h0) && h0 != 0;
        let p_ok = !txt.is_empty()
            && tr.lm_head_calls >= 1
            && ar.scores.len() == 2
            && arcpt.lm_head_calls == 0;
        let f_ok = fc.kind == NativeOutputKind::Forecast && fc.route_receipt.predictor_batches == 1;
        let b_ok =
            tight.status == ActionDecisionStatus::BudgetExhausted && tight.selected_id.is_none();
        verify_that(
            p_ok && f_ok
                && b_ok
                && ActionRequestV1::parse_json_strict(r#"{"a":1,"a":2}"#, 32).is_err()
                && same_h,
            "offline probe failed",
        )?;
        let g = &self.generation;
        let rv = json!({"release_id": self.manifest.release_id, "bundle_digest": self.manifest.bundle_digest, "model_content_digest": self.manifest.model_content_digest, "logical_trunks": g.logical_trunks(), "parent_reads": g.parent_reads(), "external_model_calls": g.external_model_calls(), "trunk_handle_id": h0, "same_trunk_handle_across_surfaces": same_h});
        serde_json::from_value(rv).map_err(|_| CoreError::Config("report"))
    }

    #[must_use]
    pub fn default_route_caps(&self, budget_ms: u64, allow_text: bool) -> RouteCaps {
        RouteCaps {
            allowed_routes: self.recipe.routing.allow.clone(),
            allowed_depths: self.manifest.generation_passes.clone(),
            budget_ms,
            reserve_ms: 10,
            allow_text,
            allow_writeback: self.recipe.writeback.enabled,
            allow_remote: false,
            max_predictions: self.recipe.routing.max_predictions,
            strict_mode: true,
        }
    }

    pub fn evaluate_action_request(
        &self,
        req: &ActionRequestV1,
    ) -> CoreResult<(ActionResponseV1, RouteReceipt)> {
        let _ = self.record_surface_access("http.action_decisions");
        let mut sess = CausalNativeSession::try_new(Arc::clone(&self.generation), 0, 16_384)?;
        let staged = sess.stage(
            &NativeSessionInput::from_action_request(req),
            &self.default_route_caps(req.budget_ms, false),
        )?;
        let gid = self.generation.generation_id;
        let (mut sel, mut probs_opt, mut p_corr, mut cal_dig, mut fb, mut reason_ov) =
            (None, None, None, None, None, None);
        let mut custom_scores: Option<Vec<ActionScoreRowV1>> = None;

        if !req.candidates.is_empty() && req.budget_ms > 10 {
            let mask: Vec<bool> = req
                .candidates
                .iter()
                .map(|c| c.kind != ActionCandidateKind::NeedsArgs)
                .collect();
            let de = self
                .direct_c1
                .evaluate(&staged.h_choice, &req.candidates, &mask, 1e-12)?;
            if req.candidates.len() >= 2 && mask.iter().filter(|&&b| b).count() >= 2 {
                let eff_c = compute_cost_spec_digest(
                    &self.generation.cost_spec,
                    req.candidates.iter().any(|c| c.cost_estimate_ms.is_none()),
                )?;
                let dqt = (
                    self.executed_backend_label.as_str(),
                    self.quant_label.as_str(),
                    self.recipe.taps.choice.as_str(),
                );
                let kb = canonical_k_bucket(req.candidates.len())?;
                let s1_k = mk_s1_cal_key(
                    &self.manifest.model_content_digest,
                    dqt,
                    (&req.domain, kb.as_str()),
                    &eff_c,
                );
                let uncal = UncalibratedStageScores::try_new(
                    de.raw_unmasked_logits
                        .iter()
                        .map(|&v| f64::from(v))
                        .collect(),
                    mask,
                )?;
                match self.calibrator.apply_stage1_direct(
                    &self.manifest.model_content_digest,
                    &s1_k,
                    &uncal,
                ) {
                    CalibrationApplyOutcome::Calibrated {
                        choice_probs,
                        p_correct,
                        calibrator_digest,
                        ..
                    } => {
                        sel = (de.status == ActionDecisionStatus::Selected)
                            .then(|| de.selected_id.clone())
                            .flatten();
                        (probs_opt, p_corr, cal_dig) =
                            (Some(choice_probs), Some(p_correct), Some(calibrator_digest));
                    }
                    CalibrationApplyOutcome::ForceAbstainOrShadow { reason } => {
                        fb = Some(sanitize_wire_reason(&reason))
                    }
                }
            }
            reason_ov = Some(sanitize_wire_reason(&de.reason));
            custom_scores = Some(
                req.candidates
                    .iter()
                    .enumerate()
                    .map(|(i, c)| {
                        let rank_score = de.scores.get(i).map_or(-1.0e6, |r| r.rank_score);
                        let choice_prob = probs_opt
                            .as_ref()
                            .and_then(|ps| ps.get(i).copied())
                            .or_else(|| de.scores.get(i).and_then(|r| r.choice_prob));
                        ActionScoreRowV1 {
                            action_id: c.action_id.clone(),
                            rank_score,
                            choice_prob,
                        }
                    })
                    .collect(),
            );
        }

        let p = sess.finish_choice(staged, sel.clone())?;
        let mut out = sess.commit(p)?;
        if let Some(sc) = custom_scores {
            out.scores = sc;
        }
        if sel.is_some() {
            out.receipt.executed_route = ComputeRoute::Direct;
        }
        let mut resp = build_action_response_from_step(req, &self.generation, &out)?;
        if !req.candidates.is_empty() && req.budget_ms <= 10 {
            (resp.status, resp.reason) = (
                ActionDecisionStatus::BudgetExhausted,
                "budget_below_reserve_ms".into(),
            );
        } else if let Some(rsn) = reason_ov {
            resp.backend = ActionBackendUsed::Direct;
            if resp.status == ActionDecisionStatus::Selected {
                (resp.p_correct, resp.calibrator_digest) = (p_corr, cal_dig);
            } else {
                (
                    resp.status,
                    resp.reason,
                    resp.selected_id,
                    resp.fallback_reason,
                ) = (ActionDecisionStatus::Abstain, rsn, None, fb);
                resp.scores.clone_from(&out.scores);
            }
        }
        resp.validate_against_request(req, Some(gid))?;
        Ok((resp, out.receipt))
    }

    pub fn generate_text_on_single_trunk(
        &self,
        req_id: &str,
        prompt: &str,
        max_toks: usize,
        cancel: Option<&AtomicBool>,
        mut on_chunk: Option<&mut NativeStreamChunkCb<'_>>,
    ) -> CoreResult<(String, RouteReceipt)> {
        let _ = self.record_surface_access("trunk.text_generation");
        if cancel.is_some_and(|f| f.load(Ordering::Acquire)) {
            return Err(CoreError::Cancelled("cancelled"));
        }
        let nreq = mk_native_text_req(&self.manifest.release_id, req_id, prompt, max_toks);
        let nresp = NativeModel::new(Arc::clone(&self.generation))
            .forward(&nreq, &self.default_route_caps(5_000, true))?;
        let mut text = String::new();
        for (idx, tv) in nresp.payload["generated_tokens"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            if cancel.is_some_and(|f| f.load(Ordering::Acquire)) {
                return Err(CoreError::Cancelled("SSE cancelled"));
            }
            let sep = if idx == 0 { "" } else { " " };
            let piece = format!("{sep}tok_{}", tv.as_u64().unwrap_or(0));
            if let Some(cb) = on_chunk.as_deref_mut() {
                cb(&piece)?;
            }
            text.push_str(&piece);
        }
        Ok((text, nresp.route_receipt))
    }
}

pub type NativeStreamChunkCb<'a> = dyn FnMut(&str) -> CoreResult<()> + 'a;

#[derive(Debug)]
pub struct PinnedNativeGenerationLease {
    pub bundle: Arc<LoadedNativeBundle>,
    drain_notify: Arc<(Mutex<()>, Condvar)>,
}
impl Drop for PinnedNativeGenerationLease {
    fn drop(&mut self) {
        if self
            .bundle
            .active_request_leases
            .fetch_sub(1, Ordering::AcqRel)
            == 1
        {
            self.drain_notify.1.notify_all();
        }
    }
}

struct NativeRuntimeInner {
    active: Arc<LoadedNativeBundle>,
    previous_active_dir: Option<PathBuf>,
    releases_root: Option<PathBuf>,
    exec_cfg: RequestedExecutionConfig,
    limits: NativeBundleLimits,
    generation_counter: u64,
    activation_epoch: u64,
}

pub struct NativeBundleRuntime {
    inner: RwLock<NativeRuntimeInner>,
    accepting_requests: AtomicBool,
    drain_cv: Arc<(Mutex<()>, Condvar)>,
    swap_serial: Mutex<()>,
    late_callback_rejections: AtomicU64,
}
impl std::fmt::Debug for NativeBundleRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "NativeBundleRuntime(epoch={})",
            self.current_activation_epoch()
        )
    }
}

impl NativeBundleRuntime {
    pub fn open(root: &Path, cfg: RequestedExecutionConfig) -> CoreResult<Arc<Self>> {
        Self::open_with_limits(root, cfg, NativeBundleLimits::default())
    }
    pub fn open_with_limits(
        root: &Path,
        exec_cfg: RequestedExecutionConfig,
        limits: NativeBundleLimits,
    ) -> CoreResult<Arc<Self>> {
        let (rel_dir, rel_root, prev_dir, ep) = if root.join("native_generations.json").is_file() {
            let j = load_and_recover_release_journal(root, &limits)?;
            let prev = j.previous_active_release_id.map(|p| root.join(p));
            (
                root.join(&j.current_release_id),
                Some(root.to_path_buf()),
                prev,
                j.activation_epoch,
            )
        } else if root.join("native.json").is_file() {
            (root.to_path_buf(), None, None, 1)
        } else {
            return Err(CoreError::Config(
                "missing native.json or native_generations.json",
            ));
        };
        let (active, _) = LoadedNativeBundle::open_coalesced(&rel_dir, exec_cfg, &limits, ep, ep)?;
        if active.estimated_resident_bytes > limits.peak_dual_gen_memory_bytes {
            return Err(CoreError::ResourceExhausted(
                "exceeds peak_dual_gen_memory_bytes",
            ));
        }
        let inner = NativeRuntimeInner {
            active,
            previous_active_dir: prev_dir,
            releases_root: rel_root,
            exec_cfg,
            limits,
            generation_counter: ep,
            activation_epoch: ep,
        };
        let cv = Arc::new((Mutex::new(()), Condvar::new()));
        Ok(Arc::new(Self {
            inner: RwLock::new(inner),
            accepting_requests: AtomicBool::new(true),
            drain_cv: cv,
            swap_serial: Mutex::new(()),
            late_callback_rejections: AtomicU64::new(0),
        }))
    }

    pub fn acquire_lease(&self) -> CoreResult<PinnedNativeGenerationLease> {
        if !self.accepting_requests.load(Ordering::Acquire) {
            return Err(CoreError::ResourceExhausted("draining old generation"));
        }
        let g = self
            .inner
            .read()
            .map_err(|_| CoreError::IoError("lock".into()))?;
        g.active
            .active_request_leases
            .fetch_add(1, Ordering::AcqRel);
        Ok(PinnedNativeGenerationLease {
            bundle: Arc::clone(&g.active),
            drain_notify: Arc::clone(&self.drain_cv),
        })
    }
    #[must_use]
    pub fn active_snapshot(&self) -> Option<Arc<LoadedNativeBundle>> {
        self.inner.read().ok().map(|g| Arc::clone(&g.active))
    }
    #[must_use]
    pub fn current_activation_epoch(&self) -> u64 {
        self.inner.read().map_or(0, |g| g.activation_epoch)
    }
    pub fn verify_async_callback_epoch(&self, callback_epoch: u64) -> CoreResult<()> {
        if callback_epoch != self.current_activation_epoch() {
            self.late_callback_rejections
                .fetch_add(1, Ordering::Relaxed);
            return Err(CoreError::ArtifactVerify(
                "stale async callback epoch (C13)",
            ));
        }
        Ok(())
    }
    #[must_use]
    pub fn late_callback_rejections(&self) -> u64 {
        self.late_callback_rejections.load(Ordering::Relaxed)
    }

    pub fn forward(&self, req: &NativeRequestV1) -> CoreResult<NativeResponseV1> {
        let lease = self.acquire_lease()?;
        let b = &lease.bundle;
        let _ = b.record_surface_access("rust.native_forward");
        verify_that(
            req.expected_release == b.manifest.release_id,
            "expected_release mismatch",
        )?;
        if let NativeRequestInput::Action { ref action } = req.input
            && matches!(
                req.mode,
                NativeRequestMode::Choose | NativeRequestMode::Auto | NativeRequestMode::Shadow
            )
        {
            let mut act = (**action).clone();
            if req.mode == NativeRequestMode::Shadow {
                act.mode = ActionRequestMode::Shadow;
            }
            act.budget_ms = act.budget_ms.min(req.deadline_ms);
            act.request_digest = act.compute_digest()?;
            let (ar, mut rcpt) = b.evaluate_action_request(&act)?;
            if req.mode == NativeRequestMode::Shadow {
                rcpt.shadow_overhead_ms = Some(rcpt.elapsed_ms);
            }
            let kind = if ar.status == ActionDecisionStatus::Selected {
                NativeOutputKind::Choice
            } else {
                NativeOutputKind::Abstain
            };
            let rv = json!({
                "schema": TV_NATIVE_RESPONSE_SCHEMA_V1, "request_id": req.request_id,
                "executed_release": b.manifest.release_id, "generation_id": b.generation.generation_id,
                "activation_epoch": b.generation.activation_epoch, "kind": kind,
                "payload": ar, "receipt_id": rcpt.receipt_id, "route_receipt": rcpt,
            });
            return serde_json::from_value(rv).map_err(|_| CoreError::Config("NativeResponseV1"));
        }
        NativeModel::new(Arc::clone(&b.generation))
            .forward(req, &b.default_route_caps(req.deadline_ms, req.allow_text))
    }

    fn drain_active_leases(&self, cur: &LoadedNativeBundle, timeout_ms: u64) -> CoreResult<()> {
        self.accepting_requests.store(false, Ordering::Release);
        let dl = Instant::now() + Duration::from_millis(timeout_ms);
        let res = (|| -> CoreResult<()> {
            let mut g = self
                .drain_cv
                .0
                .lock()
                .map_err(|_| CoreError::IoError("lock".into()))?;
            while cur.active_lease_count() > 0 {
                let rem = dl.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    return Err(CoreError::ResourceExhausted("drain timeout"));
                }
                g = self
                    .drain_cv
                    .1
                    .wait_timeout(g, rem)
                    .map_err(|_| CoreError::IoError("wait".into()))?
                    .0;
            }
            Ok(())
        })();
        self.accepting_requests.store(true, Ordering::Release);
        res
    }

    pub fn activate_bundle_dir(
        &self,
        cand_dir: &Path,
        exp_rel: Option<&str>,
    ) -> CoreResult<(u64, String, bool)> {
        let _s = self
            .swap_serial
            .lock()
            .map_err(|_| CoreError::IoError("lock".into()))?;
        let (cur, cfg, lim, rel_root, ngen, nep) = {
            let g = self
                .inner
                .read()
                .map_err(|_| CoreError::IoError("lock".into()))?;
            let ok = exp_rel.is_none_or(|e| g.active.manifest.release_id == e);
            verify_that(ok, "CAS conflict")?;
            let st = (Arc::clone(&g.active), g.exec_cfg, g.limits.clone());
            (
                st.0,
                st.1,
                st.2,
                g.releases_root.clone(),
                g.generation_counter + 1,
                g.activation_epoch + 1,
            )
        };
        let cm = read_and_validate_native_manifest(cand_dir)?;
        let raw_sz: u64 = cm.files.iter().map(|f| f.size_bytes).sum();
        let cand_est = raw_sz.max(1_048_576);
        if cand_est > lim.peak_dual_gen_memory_bytes {
            return Err(CoreError::ResourceExhausted(
                "candidate > peak_dual_gen_memory_bytes",
            ));
        }
        let drained =
            cur.estimated_resident_bytes.saturating_add(cand_est) > lim.peak_dual_gen_memory_bytes;
        if drained {
            self.drain_active_leases(&cur, lim.drain_timeout_ms)?;
        }
        let (next_b, _) = LoadedNativeBundle::open_coalesced(cand_dir, cfg, &lim, ngen, nep)?;
        let final_ep = if let Some(ref root) = rel_root
            && cand_dir.parent() == Some(root.as_path())
        {
            let cur_id = Some(cur.manifest.release_id.as_str());
            let j = publish_or_switch_native_release_cas(
                root,
                cur_id,
                &next_b.manifest.release_id,
                &lim,
            )?;
            j.activation_epoch.max(nep)
        } else {
            nep
        };
        let committed = next_b.with_epoch(ngen, final_ep)?;
        let rel_id = committed.manifest.release_id.clone();
        let mut w = self
            .inner
            .write()
            .map_err(|_| CoreError::IoError("lock".into()))?;
        if w.active.release_dir != committed.release_dir {
            w.previous_active_dir = Some(w.active.release_dir.clone());
        }
        (w.active, w.generation_counter, w.activation_epoch) = (committed, ngen, final_ep);
        Ok((final_ep, rel_id, drained))
    }

    pub fn rollback(&self, exp_rel: &str, target: Option<&str>) -> CoreResult<(u64, String)> {
        let spec = target.unwrap_or("previous-active");
        let (rel_root, prev_dir) = {
            let g = self
                .inner
                .read()
                .map_err(|_| CoreError::IoError("lock".into()))?;
            let ok = g.active.manifest.release_id == exp_rel;
            verify_that(ok, "rollback CAS conflict")?;
            (g.releases_root.clone(), g.previous_active_dir.clone())
        };
        let tdir = if matches!(spec, "previous-active" | "previous_active") {
            if let Some(ref root) = rel_root {
                let j = load_and_recover_release_journal(root, &NativeBundleLimits::default())?;
                root.join(
                    j.previous_active_release_id
                        .ok_or(CoreError::Config("no previous_active"))?,
                )
            } else {
                prev_dir.ok_or(CoreError::Config("no previous_active"))?
            }
        } else if Path::new(spec).is_dir() {
            PathBuf::from(spec)
        } else {
            rel_root
                .or_else(|| prev_dir.and_then(|p| p.parent().map(Path::to_path_buf)))
                .map_or_else(|| PathBuf::from(spec), |r| r.join(spec))
        };
        let (ep, rel, _) = self.activate_bundle_dir(&tdir, Some(exp_rel))?;
        Ok((ep, rel))
    }
}

pub fn read_member_json<T: serde::de::DeserializeOwned>(root: &Path, rel: &str) -> CoreResult<T> {
    let (_, mut f) = open_verified_regular_member(root, rel)?;
    let _ = stream_file_sha256_and_len(&mut f, 64 << 20)?;
    let mut raw = String::new();
    f.read_to_string(&mut raw).map_err(|e| io_err("UTF-8", e))?;
    reject_duplicate_json_keys(&raw)?;
    serde_json::from_str(&raw).map_err(|_| CoreError::ArtifactCorrupted("malformed bundle JSON"))
}

fn import_verified_head(dir: &Path, rel: &str, exp_sha: &str) -> CoreResult<HeadBundle> {
    let (b, _) = import_readout_dir_to_head_bundle(&dir.join(rel))?;
    let ok = b.content_sha256() == exp_sha;
    verify_that(ok, "head readout SHA-256 mismatch")?;
    Ok(b)
}

pub fn read_and_validate_native_manifest(dir: &Path) -> CoreResult<NativeCompositeManifestV1> {
    let m: NativeCompositeManifestV1 = read_member_json(dir, "native.json")?;
    m.validate_strict()?;
    let ok = m.bundle_digest == compute_native_manifest_bundle_digest(&m)?;
    verify_that(ok, "bundle_digest mismatch")?;
    Ok(m)
}

pub fn load_single_native_trunk(
    dir: &Path,
    cfg: RequestedExecutionConfig,
) -> CoreResult<(NativeTrunkBackend, String, String, String, String)> {
    let bdir = dir.join("backbone");
    let tok_sha = hash_member(dir, "backbone/tokenizer.json", 64 << 20)?.1;
    if is_inkling2_fused_tvqpack_dir(&bdir) {
        let fused = Inkling2FusedRuntime::open_tvqpack_dir_with_execution(&bdir, cfg)?;
        let tok_ok = fused.tokenizer_sha256() == tok_sha;
        verify_that(tok_ok, "swapped tokenizer.json (C10)")?;
        let backend = format!("{:?}", fused.actual_backend_kind()).to_ascii_lowercase();
        crate::verify_loaded_backend_matches_policy(&backend, &cfg)?;
        let bsha = fused.weights().base_sha256.clone();
        let codec = fused.block_summary().actual_block_codec.clone();
        let tb = NativeTrunkBackend::Inkling2(Arc::new(fused.weights().clone()));
        return Ok((tb, backend, codec, tok_sha, bsha));
    }
    if bdir.join("config.json").is_file() {
        let w = Inkling2WorkingWeights::open_auto(&bdir, None)?;
        crate::verify_loaded_backend_matches_policy("cpu", &cfg)?;
        let (bsha, tb) = (
            w.base_sha256.clone(),
            NativeTrunkBackend::Inkling2(Arc::new(w)),
        );
        return Ok((tb, "cpu".into(), "fp32_hf".into(), tok_sha, bsha));
    }
    Err(CoreError::ArtifactVerify(
        "missing valid backbone/ container",
    ))
}

fn load_native_forecast_component(
    dir: &Path,
    rec: &NativeRecipeV1,
    h_dim: usize,
    hdigs: &BTreeMap<String, String>,
) -> CoreResult<(
    ForecastHeadV3,
    Option<GatedLowRankBridgeKernel>,
    Option<Arc<JamResidualPredictor>>,
)> {
    let exp_dim = match rec.forecast.profile.as_str() {
        "jam-libero-small" => 384,
        "jam-robotwin-base" => 768,
        "linear-only" => 0,
        _ => return Err(CoreError::ArtifactVerify("unknown predictor profile")),
    };
    layout_that(
        rec.forecast.dim == exp_dim,
        "recipe forecast.dim mismatch (C10)",
    )?;
    let fc_dir = dir.join("forecast");
    if fc_dir.join("composite.json").is_file() {
        let (jam_rt, _, _) = load_composite_release_strict(&fc_dir)?;
        let jh = &jam_rt.jev_head;
        let ok = jam_rt.adapters.jam_dim == exp_dim
            && jam_rt.jam.config.dim == exp_dim
            && jh.hidden_dim == h_dim
            && jh.latent_dim == rec.forecast.latent_dim
            && jh.action_dim == rec.direct.action_dim;
        layout_that(ok, "forecast JAM bridge_dim mismatch (C10)")?;
        let v3 = jh.clone();
        let rk = jam_rt.adapters.bridge.rank.min(v3.latent_dim).max(1);
        let mut br =
            GatedLowRankBridgeKernel::try_new_zero_gate(v3.latent_dim, v3.latent_dim, rk, 404)?;
        br.gate = jam_rt.adapters.bridge.gate;
        return Ok((v3, Some(br), Some(Arc::new(jam_rt))));
    }
    if fc_dir.join("linear_v3").is_dir() && exp_dim == 0 {
        let hb = import_verified_head(dir, "forecast/linear_v3", &hdigs["forecast"])?;
        let v3 = ForecastHeadV3::from_head_bundle(&hb)?;
        let ok = v3.hidden_dim == h_dim
            && v3.latent_dim == rec.forecast.latent_dim
            && v3.action_dim == rec.direct.action_dim;
        layout_that(ok, "linear_v3 dim")?;
        return Ok((v3, None, None));
    }
    Err(CoreError::ArtifactVerify("missing/mismatched forecast/"))
}

pub(crate) fn mk_native_text_req(
    rel: &str,
    req_id: &str,
    content: &str,
    max_toks: usize,
) -> NativeRequestV1 {
    let input = NativeRequestInput::Messages {
        messages: vec![NativeChatMessage {
            role: "user".into(),
            content: content.into(),
        }],
    };
    NativeRequestV1 {
        schema: TV_NATIVE_REQUEST_SCHEMA_V1.into(),
        model: rel.into(),
        request_id: req_id.into(),
        expected_release: rel.into(),
        mode: NativeRequestMode::Text,
        input,
        deadline_ms: 900,
        max_new_tokens: max_toks.max(1),
        allow_text: true,
    }
}
pub(crate) fn mk_native_action_req(
    rel: &str,
    req_id: &str,
    mode: NativeRequestMode,
    act: ActionRequestV1,
) -> NativeRequestV1 {
    let mut r = mk_native_text_req(rel, req_id, "", 1);
    (r.mode, r.max_new_tokens, r.allow_text, r.input) = (
        mode,
        0,
        false,
        NativeRequestInput::Action {
            action: Box::new(act),
        },
    );
    r
}

pub fn probe_candidates() -> Vec<ActionCandidateV1> {
    [("inspect_job_9", "job-9:rev3", b"job=9&rev=3" as &[u8]), ("inspect_job_7", "job-7:rev3", b"job=7&rev=3")]
        .into_iter()
        .filter_map(|(id, obj, tag)| {
            let cv = json!({"action_id": id, "operation": "ci.read_job_log", "description": format!("Read build log for {obj}"), "object_ref": obj, "args_digest": sha256_hex(tag), "kind": "bound", "cost_estimate_ms": 40});
            serde_json::from_value(cv).ok()
        })
        .collect()
}

pub(crate) fn build_probe_action_req(
    b: &LoadedNativeBundle,
    req_id: &str,
    budget_ms: u64,
    cands: Vec<ActionCandidateV1>,
) -> CoreResult<ActionRequestV1> {
    let av = json!({
        "schema": TV_ACTION_REQUEST_SCHEMA_V1, "request_id": req_id, "question_id": "next_action",
        "step_id": "s1", "revision": 1, "catalog_generation": "cat-1", "policy_version": "r2",
        "profile_digest": b.profile_digest, "expected_release": b.manifest.release_id,
        "mode": "propose", "domain": "ci", "goal": "inspect failing CI build log",
        "observation": "job 9 failed with exit code 1; job 7 passed", "history": [],
        "budget_ms": budget_ms, "candidates": cands, "request_digest": "0".repeat(64),
    });
    let mut r: ActionRequestV1 =
        serde_json::from_value(av).map_err(|_| CoreError::Config("probe ActionRequestV1"))?;
    r.request_digest = r.compute_digest()?;
    Ok(r)
}

fn sanitize_wire_reason(raw: &str) -> String {
    let ok = |c: char| c.is_ascii_alphanumeric() || "_.:/-".contains(c);
    let s: String = raw
        .chars()
        .map(|c| if ok(c) { c } else { '_' })
        .take(160)
        .collect();
    if s.is_empty() { "abstain".into() } else { s }
}

fn parse_body_strict<T: serde::de::DeserializeOwned>(
    body: &[u8],
) -> Result<T, (u16, &'static str, String)> {
    let raw = std::str::from_utf8(body).map_err(|_| (400_u16, "Bad Request", "UTF-8".into()))?;
    reject_duplicate_json_keys(raw).map_err(|e| (400, "Bad Request", e.to_string()))?;
    serde_json::from_str(raw).map_err(|e| (400, "Bad Request", e.to_string()))
}

fn j_err(s: &mut TcpStream, c: u16, r: &str, m: &str) {
    write_json_error(s, c, r, m, "native_error");
}

pub(crate) fn try_handle_native_route(
    method: &str,
    path: &str,
    query: Option<&str>,
    headers: &HashMap<String, String>,
    body: &[u8],
    stream: &mut TcpStream,
    state: &ServerState,
) -> bool {
    if method != "POST" || !path.starts_with("/v1/native/") {
        return false;
    }
    let Some(nrt) = state.native_runtime() else {
        j_err(stream, 503, "Service Unavailable", "unmounted");
        return true;
    };
    let res = match path {
        "/v1/native/forward" => {
            handle_native_forward_http(stream, &nrt, query, headers, body);
            return true;
        }
        "/v1/native/activate" => parse_body_strict::<Value>(body).and_then(|v| {
            let dir = v["bundle_dir"].as_str().ok_or((400, "Bad Request", "bundle_dir".into()))?;
            nrt.activate_bundle_dir(Path::new(dir), v["expected_release"].as_str())
                .map(|(ep, rel, dr)| format!(r#"{{"status":"activated","active_release":"{rel}","activation_epoch":{ep},"drained_old_generation":{dr}}}"#))
                .map_err(|e| {
                    let (c, r) = if matches!(e, CoreError::ResourceExhausted(_)) { (503, "Service Unavailable") } else { (422, "Unprocessable Entity") };
                    (c, r, e.to_string())
                })
        }),
        "/v1/native/rollback" => parse_body_strict::<Value>(body).and_then(|v| {
            let exp = v["expected_release"].as_str().ok_or((400, "Bad Request", "expected_release".into()))?;
            nrt.rollback(exp, v["target_release"].as_str())
                .map(|(ep, rel)| format!(r#"{{"status":"rolled_back","active_release":"{rel}","activation_epoch":{ep}}}"#))
                .map_err(|e| (409, "Conflict", e.to_string()))
        }),
        _ => return false,
    };
    match res {
        Ok(s) => write_http_response(stream, 200, "OK", "application/json", s.as_bytes()),
        Err((c, r, m)) => j_err(stream, c, r, &m),
    }
    true
}

fn handle_native_forward_http(
    stream: &mut TcpStream,
    nrt: &NativeBundleRuntime,
    query: Option<&str>,
    headers: &HashMap<String, String>,
    body: &[u8],
) {
    let req = match parse_body_strict::<NativeRequestV1>(body) {
        Ok(r) => r,
        Err((c, r, m)) => return j_err(stream, c, r, &m),
    };
    let Ok(lease) = nrt.acquire_lease() else {
        return j_err(stream, 503, "Service Unavailable", "draining");
    };
    let b = &lease.bundle;
    let _ = b.record_surface_access("http.native_forward");
    if let NativeRequestInput::Action { ref action } = req.input
        && action.candidates.len() > b.direct_c1.k_max.min(MAX_ACTION_CANDIDATES_WIRE)
    {
        return j_err(stream, 422, "Unprocessable Entity", "candidates > Kmax");
    }
    if let Err(e) = req.validate_strict(b.direct_c1.k_max) {
        let (c, r) = if matches!(e, CoreError::InvalidLayout(_)) {
            (422, "Unprocessable Entity")
        } else {
            (400, "Bad Request")
        };
        return j_err(stream, c, r, &e.to_string());
    }
    if req.expected_release != b.manifest.release_id {
        return j_err(stream, 409, "Conflict", "expected_release");
    }
    let is_sse = query.is_some_and(|q| q.split('&').any(|kv| kv == "stream=true"))
        || headers
            .get("accept")
            .is_some_and(|a| a.contains("text/event-stream"));
    if is_sse
        && req.mode == NativeRequestMode::Text
        && req.allow_text
        && let NativeRequestInput::Messages { ref messages } = req.input
    {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        let g = &b.generation;
        let st = json!({"schema": TV_NATIVE_STREAM_SCHEMA_V1, "event": "start", "request_id": req.request_id, "executed_release": b.manifest.release_id, "generation_id": g.generation_id, "activation_epoch": g.activation_epoch});
        if stream
            .write_all(format!("{hdr}data: {st}\n\n").as_bytes())
            .and_then(|()| stream.flush())
            .is_err()
        {
            return;
        }
        let (cancel, mut failed) = (AtomicBool::new(false), false);
        let prompt = messages
            .iter()
            .map(|m| format!("{}: {}", m.role, m.content))
            .collect::<Vec<_>>()
            .join("\n");
        let mut send_delta = |piece: &str| -> CoreResult<()> {
            let d = json!({"schema": TV_NATIVE_STREAM_SCHEMA_V1, "event": "delta", "delta": piece});
            if stream
                .write_all(format!("data: {d}\n\n").as_bytes())
                .and_then(|()| stream.flush())
                .is_err()
            {
                failed = true;
                cancel.store(true, Ordering::Release);
                return Err(CoreError::Cancelled("SSE disconnected"));
            }
            Ok(())
        };
        if let Ok((_, rcpt)) = b.generate_text_on_single_trunk(
            &req.request_id,
            &prompt,
            req.max_new_tokens.max(1),
            Some(&cancel),
            Some(&mut send_delta),
        ) && !failed
        {
            let dn = json!({"schema": TV_NATIVE_STREAM_SCHEMA_V1, "event": "done", "status": "completed", "receipt_id": rcpt.receipt_id, "route_receipt": rcpt});
            let _ = stream
                .write_all(format!("data: {dn}\n\ndata: [DONE]\n\n").as_bytes())
                .and_then(|()| stream.flush());
        }
        return;
    }
    drop(lease);
    match nrt.forward(&req) {
        Ok(r) => write_http_response(
            stream,
            200,
            "OK",
            "application/json",
            &serde_json::to_vec(&r).unwrap_or_default(),
        ),
        Err(CoreError::ArtifactVerify(m)) => j_err(stream, 409, "Conflict", m),
        Err(CoreError::InvalidLayout(m)) => j_err(stream, 422, "Unprocessable Entity", m),
        Err(e) => j_err(stream, 400, "Bad Request", &e.to_string()),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::openai_serve::serve_native_bundle_on_listener_bounded;
    use crate::serve_decisions_multiquery::materialize_test_native_release_bundle;
    use std::net::{SocketAddr, TcpListener};
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!("tv_native_{tag}_{}_{ns}", std::process::id()))
    }
    fn mk_rel(src: Option<&Path>, dir: &Path, id: &str, seed: u64) -> NativeCompositeManifestV1 {
        materialize_test_native_release_bundle(src, dir, id, seed).unwrap()
    }
    fn http_call(addr: SocketAddr, m: &str, p: &str, hdr: &str, body: &str) -> (u16, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!(
            "{m} {p} HTTP/1.1\r\nHost: 127.0.0.1\r\n{hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut r = String::new();
        s.read_to_string(&mut r).unwrap();
        let st = r
            .split_whitespace()
            .nth(1)
            .and_then(|x| x.parse().ok())
            .unwrap_or(0);
        (
            st,
            r.split_once("\r\n\r\n")
                .map_or_else(String::new, |(_, b)| b.into()),
        )
    }

    #[test]
    fn c09_concurrent_open_coalesces_single_trunk_zero_parent_reads_after_parent_deleted_and_http_parity()
     {
        let root = tmp_dir("c09");
        let (psrc, bdir) = (
            root.join("parent_src"),
            root.join("releases/mini-small-c09"),
        );
        let manifest = mk_rel(Some(&psrc), &bdir, "mini-small-c09", 0xC09_2026);
        fs::remove_dir_all(&psrc).unwrap();
        assert!(!psrc.exists());

        let bar = Arc::new(std::sync::Barrier::new(6));
        let mut ths = Vec::new();
        for _ in 0..6 {
            let (b, d) = (Arc::clone(&bar), bdir.clone());
            ths.push(thread::spawn(move || {
                b.wait();
                let (mut lim, cfg) = (
                    NativeBundleLimits::default(),
                    RequestedExecutionConfig::default(),
                );
                lim.run_probes_on_open = false;
                LoadedNativeBundle::open_coalesced(&d, cfg, &lim, 1, 1)
                    .unwrap()
                    .0
            }));
        }
        let opened: Vec<_> = ths.into_iter().map(|h| h.join().unwrap()).collect();
        let ptr0 = opened[0].trunk_handle_id();
        assert_eq!(physical_trunk_loads_for_digest(&manifest.bundle_digest), 1);
        assert!(
            opened[0]
                .verify_offline_probes()
                .unwrap()
                .same_trunk_handle_across_surfaces
        );
        for b in &opened {
            let g = &b.generation;
            assert!(
                b.trunk_handle_id() == ptr0
                    && g.logical_trunks() == 1
                    && g.parent_reads() == 0
                    && g.external_model_calls() == 0
            );
        }

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (addr, ds, opts) = (
            listener.local_addr().unwrap(),
            bdir.clone(),
            crate::ServeRuntimeOptions::default(),
        );
        let srv = thread::spawn(move || {
            serve_native_bundle_on_listener_bounded(&listener, &ds, opts, 5).unwrap()
        });
        let pj =
            |p: &str, b: &str| http_call(addr, "POST", p, "Content-Type: application/json\r\n", b);
        let (sm, bm) = http_call(addr, "GET", "/v1/models", "", "");
        let vm: Value = serde_json::from_str(&bm).unwrap();
        assert!(
            sm == 200
                && vm["data"][0]["native_schema"] == "tv-native-composite/v1"
                && vm["data"][0]["max_choices"] == 32
        );

        let n_json =
            serde_json::to_string(&mk_native_text_req("mini-small-c09", "sse-1", "hi", 2)).unwrap();
        let (sse_h, sse_p) = (
            "Accept: text/event-stream\r\nContent-Type: application/json\r\n",
            "/v1/native/forward?stream=true",
        );
        let (ss, bs) = http_call(addr, "POST", sse_p, sse_h, &n_json);
        let chat_b = r#"{"model":"mini-small-c09","messages":[{"role":"user","content":"ping"}],"max_tokens":2}"#;
        let fc_b = r#"{"prompt":"check ci","candidates":["job-9","job-7"]}"#;
        let ((sc, bc), (sf, bf), (sr, br)) = (
            pj("/v1/chat/completions", chat_b),
            pj("/v1/forecasts", fc_b),
            pj("/v1/forecasts/rollback", "{}"),
        );
        assert!(ss == 200 && bs.contains("\"tv-native-stream/v1\"") && bs.contains("\"done\""));
        assert!(
            sc == 200
                && bc.contains("\"chat.completion\"")
                && sf == 200
                && bf.contains("\"tv-jev-forecast/v3\"")
        );
        assert!(sr == 409 && br.contains("tv-native-composite/v1") && srv.join().unwrap() == 5);
        assert!(
            opened[0]
                .observed_surface_handles()
                .values()
                .all(|&h| h == ptr0)
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn c10_corrupted_bundles_rejected_whole_while_active_generation_keeps_serving() {
        let root = tmp_dir("c10");
        let good = root.join("good");
        mk_rel(None, &good, "rel-good", 0xC10_1111);
        let rt = NativeBundleRuntime::open(&good, RequestedExecutionConfig::default()).unwrap();
        let assert_bad = |name: &str, tamper: &dyn Fn(&Path)| {
            let dst = root.join(name);
            for rel in verify_dir_no_symlinks_or_training_leaks(&good).unwrap() {
                let tgt = dst.join(&rel);
                fs::create_dir_all(tgt.parent().unwrap()).unwrap();
                fs::copy(good.join(&rel), tgt).unwrap();
            }
            tamper(&dst);
            assert!(rt.activate_bundle_dir(&dst, None).is_err(), "{name}");
        };
        assert_bad("bad_shard", &|d| {
            let mut b = fs::read(d.join("backbone/payload.tvq")).unwrap();
            *b.last_mut().unwrap() ^= 0x5A;
            fs::write(d.join("backbone/payload.tvq"), b).unwrap();
        });
        assert_bad("bad_tok", &|d| {
            fs::write(d.join("backbone/tokenizer.json"), br#"{"swapped":true}"#).unwrap()
        });
        assert_bad("bad_bridge", &|d| {
            let p = d.join("graph/recipe.json");
            let s = fs::read_to_string(&p)
                .unwrap()
                .replace("\"dim\": 0", "\"dim\": 768");
            fs::write(&p, s).unwrap();
        });
        assert_bad("bad_stale_cal", &|d| {
            let mut cs: CostNormalizationSpec =
                read_member_json(d, "heads/cost_spec.json").unwrap();
            cs.lambda_action = 0.25;
            write_json_synced(d, "heads/cost_spec.json", &cs).unwrap();
        });
        assert_bad("bad_orphan_alias", &|d| {
            let mut al: BTreeMap<String, String> =
                read_member_json(d, "graph/alias_table.json").unwrap();
            al.insert("orphan.head".into(), "missing.param".into());
            write_json_synced(d, "graph/alias_table.json", &al).unwrap();
        });
        let ok_r = rt
            .forward(&mk_native_text_req("rel-good", "ok", "hi", 1))
            .unwrap();
        assert!(
            rt.active_snapshot().unwrap().manifest.release_id == "rel-good"
                && ok_r.executed_release == "rel-good"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn c08_and_c13_mixed_batch_cancellation_scrambled_dirs_crash_recovery_a_b_a_epoch_and_dual_gen_drain()
     {
        let root = tmp_dir("c08_c13");
        let rels = root.join("releases");
        for (id, s) in [("zzz-rel-a", 11), ("aaa-rel-b", 22), ("mmm-unused", 33)] {
            mk_rel(None, &rels.join(id), id, s);
        }
        let lim = NativeBundleLimits::default();
        let j1 = publish_or_switch_native_release_cas(&rels, None, "zzz-rel-a", &lim).unwrap();
        let j2 = publish_or_switch_native_release_cas(&rels, Some("zzz-rel-a"), "aaa-rel-b", &lim)
            .unwrap();
        assert!(
            j1.activation_epoch == 1
                && j2.activation_epoch == 2
                && j2.previous_active_release_id.as_deref() == Some("zzz-rel-a")
        );

        let write_prep = |base: &NativeReleaseJournal, nid: &str, unconf: bool| {
            let mut j = base.clone();
            j.prepared = serde_json::from_value(json!({"old_release_id": "aaa-rel-b", "new_release_id": nid, "target_epoch": 3, "pointer_switched_unconfirmed": unconf})).ok();
            write_json_synced(&rels, "native_generations.json", &j).unwrap();
        };
        write_prep(&j2, "mmm-unused", false);
        let rec = load_and_recover_release_journal(&rels, &lim).unwrap();
        assert!(rec.prepared.is_none() && rec.current_release_id == "aaa-rel-b");
        write_prep(&rec, "zzz-rel-a", true);
        assert!(load_and_recover_release_journal(&rels, &lim).is_err());
        write_json_synced(&rels, "native_generations.json", &rec).unwrap();

        let est = open_verified_for_cas(&rels.join("aaa-rel-b"), &lim, 2)
            .unwrap()
            .estimated_resident_bytes;
        let (mut rt_lim, cfg0) = (lim, RequestedExecutionConfig::default());
        (rt_lim.peak_dual_gen_memory_bytes, rt_lim.drain_timeout_ms) = (est + est / 2, 1_500);
        let rt = NativeBundleRuntime::open_with_limits(&rels, cfg0, rt_lim).unwrap();
        let lease = rt.acquire_lease().unwrap();
        let (rt_bg, da_bg) = (Arc::clone(&rt), rels.join("zzz-rel-a"));
        let sw = thread::spawn(move || {
            rt_bg
                .activate_bundle_dir(&da_bg, Some("aaa-rel-b"))
                .unwrap()
        });
        thread::sleep(Duration::from_millis(40));
        assert_eq!(lease.bundle.manifest.release_id, "aaa-rel-b");
        drop(lease);
        let (ep3, rel, drained) = sw.join().unwrap();
        assert!(drained && rel == "zzz-rel-a" && ep3 > 2);
        assert!(
            rt.verify_async_callback_epoch(1).is_err()
                && rt.verify_async_callback_epoch(2).is_err()
        );
        assert!(rt.verify_async_callback_epoch(ep3).is_ok() && rt.late_callback_rejections() == 2);

        let snap = rt.active_snapshot().unwrap();
        let gid = snap.generation.generation_id;
        let bk = RouteBatchBucketKey::for_request(gid, "inkling2_fixed", 3, "cpu", "fp32", 2, 32)
            .unwrap();
        let mut batcher = RouteBucketBatcher::new();
        let c_ids = vec!["inspect_job_9".into(), "inspect_job_7".into()];
        let r0 = batcher
            .enqueue_request("b-text-cancel", bk.clone(), 0, 1, Vec::new())
            .unwrap();
        let r1 = batcher.enqueue_request("b-k2", bk, 0, 2, c_ids).unwrap();
        batcher.cancel_request("b-text-cancel", 1).unwrap();
        assert!(batcher.verify_device_callback_lease(r1, gid, 9999).is_err());
        let p_req = build_probe_action_req(&snap, "b-k2", 900, probe_candidates()).unwrap();
        let (mut resp, _) = snap.evaluate_action_request(&p_req).unwrap();
        resp.scores.reverse();
        let o0 = BranchExecutionOutput {
            request_id: "b-text-cancel".into(),
            executed_route: ComputeRoute::Text,
            scores: Vec::new(),
            generated_tokens: vec![1, 2],
        };
        let o1 = BranchExecutionOutput {
            request_id: "b-k2".into(),
            executed_route: ComputeRoute::Direct,
            scores: resp.scores,
            generated_tokens: Vec::new(),
        };
        let _ = batcher
            .split_by_route(&[(r0, ComputeRoute::Text), (r1, ComputeRoute::Direct)])
            .unwrap();
        let rj = batcher.rejoin_and_align(vec![o0, o1]).unwrap();
        assert!(rj[0].cancelled && rj[0].committed_stream_tokens == 1);
        assert!(
            rj[1].aligned_scores[0].action_id == "inspect_job_9"
                && rj[1].aligned_scores[1].action_id == "inspect_job_7"
        );
        let _ = fs::remove_dir_all(&root);
    }
}

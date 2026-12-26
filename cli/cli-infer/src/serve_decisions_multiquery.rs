//! System-One multi-question decision protocol (`POST /v1/systemone` & `POST /v1/decisions`)
//! wire-compatible with unmodified `sylvode/prx@d2565f57e020a2a4ad9399acc984efada347860f`
//! (`SystemOneCodec` + `DecisionResponseValidator`, `D04`/`D21`, `§10.2`, `A-N1-01`, `A-N1-02`, `A-N1-04`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_builder::native_model::*;
use tensvode_model_ir::*;

use crate::openai_serve::{ServerState, write_http_response, write_json_error};
use crate::serve_native_http::LoadedNativeBundle;

pub const MIN_SYSTEM_ONE_CHOICE_OPTIONS: usize = 2;
pub const MAX_SYSTEM_ONE_CHOICE_OPTIONS: usize = 255;
pub const MIN_SYSTEM_ONE_SCORE_LEVELS: usize = 2;
pub const MAX_SYSTEM_ONE_SCORE_LEVELS: usize = 10;
pub const MAX_SYSTEM_ONE_CLAIM_CHARS: usize = 128;
pub const MIN_RETRY_ROOM_MS: u64 = 20;

fn j400(s: &mut TcpStream, msg: &str) {
    write_json_error(s, 400, "Bad Request", msg, "invalid_request");
}
fn j408(s: &mut TcpStream) {
    write_json_error(s, 408, "Request Timeout", "deadline exceeded", "timeout");
}
fn j422(s: &mut TcpStream, msg: &str) {
    write_json_error(s, 422, "Unprocessable Entity", msg, "shape_mismatch_error");
}
fn j503(s: &mut TcpStream, msg: &str) {
    write_json_error(s, 503, "Service Unavailable", msg, "native_draining");
}
fn ensure_cfg(ok: bool, msg: &'static str) -> CoreResult<()> {
    ok.then_some(()).ok_or(CoreError::Config(msg))
}
fn ensure_art(ok: bool, msg: &'static str) -> CoreResult<()> {
    ok.then_some(()).ok_or(CoreError::ArtifactVerify(msg))
}

fn is_forbidden_format_char(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch as u32,
            0x00AD | 0x0600..=0x0605 | 0x061C | 0x06DD | 0x070F | 0x0890..=0x0891
                | 0x08E2 | 0x180E | 0x200B..=0x200F | 0x2028..=0x202E | 0x2060..=0x206F
                | 0xFEFF | 0xFFF9..=0xFFFB
        )
}

#[must_use]
pub fn is_valid_system_one_identity(text: &str) -> bool {
    let n = text.chars().count();
    !text.trim().is_empty()
        && n <= MAX_SYSTEM_ONE_CLAIM_CHARS
        && !text.chars().any(is_forbidden_format_char)
}

#[must_use]
pub fn is_valid_salted_wire_question_id(qid: &str) -> bool {
    qid.len() == 18
        && qid.starts_with("q-")
        && qid.as_bytes()[2..]
            .iter()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
}

#[must_use]
pub fn is_valid_system_one_option_key(key: &str) -> bool {
    let mut b = key.bytes();
    b.next()
        .is_some_and(|f| f.is_ascii_lowercase() || f.is_ascii_digit())
        && key.len() <= 47
        && b.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_' || c == b'-')
}

fn check_structured_string(s: &str) -> CoreResult<()> {
    let bad = s.len() > 8 * 1024
        || s.chars()
            .any(|c| (c < ' ' && !matches!(c, '\t' | '\n' | '\r')) || c == '\u{FFFD}');
    ensure_cfg(!bad, "invalid System-One structured string")
}

fn canonical_text_of(val: &Value) -> CoreResult<String> {
    ensure_cfg(
        matches!(val, Value::String(_) | Value::Object(_) | Value::Array(_)),
        "structured value must be string/object/array",
    )?;
    let (mut nodes, mut stack) = (0_usize, vec![(val, 1_usize)]);
    while let Some((node, depth)) = stack.pop() {
        nodes += 1;
        ensure_cfg(
            nodes <= 4096 && depth <= 16,
            "structured value exceeds bounds",
        )?;
        match node {
            Value::Null | Value::Bool(_) => {}
            Value::Number(n) => ensure_cfg(
                n.as_f64().is_some_and(f64::is_finite),
                "non-finite structured number",
            )?,
            Value::String(s) => check_structured_string(s)?,
            Value::Array(arr) => stack.extend(arr.iter().map(|i| (i, depth + 1))),
            Value::Object(map) => {
                for (k, item) in map {
                    check_structured_string(k)?;
                    stack.push((item, depth + 1));
                }
            }
        }
    }
    if let Some(s) = val.as_str() {
        return Ok(s.to_string());
    }
    let mut out = String::new();
    write_canonical_compact_json(val, &mut out)?;
    Ok(out)
}

#[derive(Clone, Debug)]
pub enum ParsedSystemOneQuestion {
    Choice {
        instructions_text: String,
        options: BTreeMap<String, String>,
    },
    Score {
        instructions_text: String,
        levels: Vec<Value>,
        level_texts: Vec<String>,
    },
    Noul {
        instructions_text: String,
        when_false_text: String,
        when_true_text: String,
    },
}

#[derive(Clone, Debug)]
pub struct ParsedSystemOneRequest {
    pub model: String,
    pub state_canonical: String,
    pub questions: BTreeMap<String, ParsedSystemOneQuestion>,
}

pub fn parse_system_one_request_strict(raw_bytes: &[u8]) -> CoreResult<ParsedSystemOneRequest> {
    ensure_cfg(
        raw_bytes.len() <= 64 * 1024,
        "System-One request exceeds 64 KiB",
    )?;
    let raw_str = std::str::from_utf8(raw_bytes).map_err(|_| CoreError::Config("invalid UTF-8"))?;
    reject_duplicate_json_keys(raw_str)?;
    let root: Value =
        serde_json::from_str(raw_str).map_err(|_| CoreError::Config("malformed JSON"))?;
    let obj = root
        .as_object()
        .ok_or(CoreError::Config("System-One root must be object"))?;
    ensure_cfg(
        obj.keys()
            .all(|k| matches!(k.as_str(), "model" | "questions" | "state")),
        "unexpected top-level field",
    )?;
    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|m| is_valid_system_one_identity(m))
        .ok_or(CoreError::Config("invalid `model`"))?;
    let state_val = obj
        .get("state")
        .filter(|v| v.is_object())
        .ok_or(CoreError::Config("invalid `state`"))?;
    if let Some(cands) = state_val.get("candidates").and_then(Value::as_array) {
        let mut seen = BTreeSet::new();
        let dup = cands
            .iter()
            .filter_map(|c| c.get("id").and_then(Value::as_str))
            .any(|id| !seen.insert(id));
        ensure_cfg(!dup, "duplicate candidate id")?;
    }
    let state_canonical = canonical_text_of(state_val)?;
    let q_map = obj
        .get("questions")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty())
        .ok_or(CoreError::Config("invalid `questions`"))?;

    let mut questions = BTreeMap::new();
    for (qid, q_val) in q_map {
        ensure_cfg(
            is_valid_salted_wire_question_id(qid),
            "question ID must match `^q-[0-9a-f]{16}$`",
        )?;
        let q_obj = q_val
            .as_object()
            .ok_or(CoreError::Config("question must be object"))?;
        let kind = q_obj
            .get("type")
            .and_then(Value::as_str)
            .ok_or(CoreError::Config("missing `type`"))?;
        let instr = q_obj
            .get("instructions")
            .or_else(|| q_obj.get("question"))
            .ok_or(CoreError::Config("missing `instructions`"))?;
        let instructions_text = canonical_text_of(instr)?;
        ensure_cfg(
            !instructions_text.trim().is_empty(),
            "empty question instructions",
        )?;
        let parsed_q = match kind {
            "choice" => {
                let crit = q_obj
                    .get("criteria")
                    .or_else(|| q_obj.get("options"))
                    .and_then(Value::as_object)
                    .ok_or(CoreError::Config("missing choice `criteria`"))?;
                ensure_cfg(
                    (MIN_SYSTEM_ONE_CHOICE_OPTIONS..=MAX_SYSTEM_ONE_CHOICE_OPTIONS)
                        .contains(&crit.len()),
                    "choice option count out of 2..=255",
                )?;
                let mut options = BTreeMap::new();
                for (k, d) in crit {
                    ensure_cfg(
                        is_valid_system_one_option_key(k),
                        "invalid choice option key",
                    )?;
                    options.insert(k.clone(), canonical_text_of(d)?);
                }
                ParsedSystemOneQuestion::Choice {
                    instructions_text,
                    options,
                }
            }
            "score" => {
                let levels = parse_score_levels(q_obj)?;
                ensure_cfg(
                    (MIN_SYSTEM_ONE_SCORE_LEVELS..=MAX_SYSTEM_ONE_SCORE_LEVELS)
                        .contains(&levels.len()),
                    "score level count out of 2..=10",
                )?;
                let level_texts = levels
                    .iter()
                    .map(canonical_text_of)
                    .collect::<CoreResult<Vec<_>>>()?;
                ParsedSystemOneQuestion::Score {
                    instructions_text,
                    levels,
                    level_texts,
                }
            }
            "noul" => {
                let (when_false_text, when_true_text) = parse_noul_criteria(q_obj)?;
                ParsedSystemOneQuestion::Noul {
                    instructions_text,
                    when_false_text,
                    when_true_text,
                }
            }
            _ => return Err(CoreError::Config("unknown System-One question `type`")),
        };
        questions.insert(qid.clone(), parsed_q);
    }
    Ok(ParsedSystemOneRequest {
        model: model.to_string(),
        state_canonical,
        questions,
    })
}

fn parse_score_levels(q_obj: &Map<String, Value>) -> CoreResult<Vec<Value>> {
    if let Some(arr) = q_obj.get("criteria").and_then(Value::as_array) {
        return Ok(arr.clone());
    }
    let leg = q_obj
        .get("legend")
        .or_else(|| q_obj.get("criteria"))
        .and_then(Value::as_object)
        .ok_or(CoreError::Config("missing score `criteria`"))?;
    let mut indexed = BTreeMap::new();
    for (k, v) in leg {
        let idx = k
            .parse::<usize>()
            .ok()
            .filter(|n| n.to_string() == *k)
            .ok_or(CoreError::Config("score legend keys must be `0..k-1`"))?;
        indexed.insert(idx, v.clone());
    }
    ensure_cfg(
        indexed.keys().copied().eq(0..indexed.len()),
        "score legend keys must cover `0..k-1`",
    )?;
    Ok(indexed.into_values().collect())
}

fn parse_noul_criteria(q_obj: &Map<String, Value>) -> CoreResult<(String, String)> {
    let Some(crit) = q_obj.get("criteria") else {
        return Ok(("proposition is false".into(), "proposition is true".into()));
    };
    let c_obj = crit
        .as_object()
        .ok_or(CoreError::Config("noul `criteria` must be object"))?;
    let ok = c_obj.keys().all(|k| matches!(k.as_str(), "false" | "true"))
        && (c_obj.contains_key("false") || c_obj.contains_key("true"));
    ensure_cfg(ok, "noul `criteria` requires `false` and/or `true`")?;
    let dec = |v: Option<&Value>, def: &str| v.map_or_else(|| Ok(def.into()), canonical_text_of);
    Ok((
        dec(c_obj.get("false"), "proposition is false")?,
        dec(c_obj.get("true"), "proposition is true")?,
    ))
}

pub(crate) fn handle_system_one_http(
    stream: &mut TcpStream,
    state: &ServerState,
    body: &[u8],
    headers: &HashMap<String, String>,
) {
    let dl = headers
        .get("x-tv-deadline-ms")
        .and_then(|v| v.trim().parse::<u64>().ok());
    let delay = headers
        .get("x-tv-test-per-question-delay-ms")
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0);
    match parse_system_one_request_strict(body) {
        Ok(parsed) => respond_system_one(stream, state, &parsed, dl, delay),
        Err(e) => j400(stream, &e.to_string()),
    }
}

pub(crate) fn handle_decisions_or_system_one_http(
    stream: &mut TcpStream,
    state: &ServerState,
    raw_body: &[u8],
    root: &Value,
) {
    if root.get("questions").is_some() {
        match parse_system_one_request_strict(raw_body) {
            Ok(parsed) => respond_system_one(stream, state, &parsed, None, 0),
            Err(e) => j400(stream, &e.to_string()),
        }
        return;
    }
    let Some(native_rt) = state.native_runtime() else {
        return j400(stream, "missing `questions`");
    };
    let Ok(s) = std::str::from_utf8(raw_body) else {
        return j400(stream, "invalid UTF-8");
    };
    if let Err(e) = reject_duplicate_json_keys(s) {
        return j400(stream, &e.to_string());
    }
    let Ok(lease) = native_rt.acquire_lease() else {
        return j503(stream, "draining");
    };
    let _ = lease.bundle.record_surface_access("http.decisions_legacy");
    let prompt = root["prompt"].as_str().unwrap_or("decision");
    let opts: Vec<String> = root["options"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_str).map(Into::into).collect())
        .filter(|v: &Vec<String>| v.len() >= 2)
        .unwrap_or_else(|| vec!["act".into(), "abstain".into()]);
    let t0 = Instant::now();
    match score_descriptions_on_native_bundle(&lease.bundle, prompt, "legacy_decision", &opts) {
        Ok(probs) => {
            let (bi, &bp) = probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap_or((0, &0.5));
            let ent: f64 = probs
                .iter()
                .filter(|&&p| p > 1e-15)
                .map(|&p| -p * p.ln())
                .sum();
            let abs = bp < root["act_min_confidence"].as_f64().unwrap_or(0.65);
            let b = &lease.bundle;
            let out = json!({"model":b.manifest.release_id,"probs":probs,"best_index":bi,"best_option":opts[bi],"confidence":bp,"entropy_nats":ent,"should_abstain":abs,"escalate_loops":abs,"generation_id":b.generation.generation_id,"activation_epoch":b.generation.activation_epoch,"decision_ms":t0.elapsed().as_secs_f64()*1000.0});
            write_http_response(
                stream,
                200,
                "OK",
                "application/json",
                out.to_string().as_bytes(),
            );
        }
        Err(e) => j422(stream, &e.to_string()),
    }
}

fn respond_system_one(
    stream: &mut TcpStream,
    state: &ServerState,
    parsed: &ParsedSystemOneRequest,
    deadline_ms: Option<u64>,
    delay_ms: u64,
) {
    let deadline = deadline_ms.map(|ms| Instant::now() + Duration::from_millis(ms));
    let native_lease = match state.native_runtime() {
        Some(rt) => match rt.acquire_lease() {
            Ok(l) => {
                let _ = l.bundle.record_surface_access("http.systemone");
                Some(l)
            }
            Err(e) => return j503(stream, &e.to_string()),
        },
        None => None,
    };
    let mut answers = Map::new();
    let (mut in_acc, mut out_acc) = (((parsed.state_canonical.len() / 4).max(1)) as u32, 0_u32);
    for (qid, q) in &parsed.questions {
        if delay_ms > 0 {
            std::thread::sleep(Duration::from_millis(delay_ms));
        }
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return j408(stream);
        }
        let nb = native_lease.as_ref().map(|l| l.bundle.as_ref());
        match evaluate_single_question_independently(state, nb, &parsed.state_canonical, q) {
            Ok((ans, qi, qo)) => {
                in_acc = in_acc.saturating_add(qi);
                out_acc = out_acc.saturating_add(qo);
                answers.insert(qid.clone(), ans);
            }
            Err(CoreError::Unsupported(m)) => {
                return write_json_error(stream, 501, "Not Implemented", m, "unsupported_error");
            }
            Err(CoreError::InvalidLayout(m)) => return j422(stream, m),
            Err(e) => return j400(stream, &e.to_string()),
        }
    }
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return j408(stream);
    }
    let resp = json!({"model":parsed.model,"answers":Value::Object(answers),"usage":{"input_tokens":in_acc,"output_tokens":out_acc,"input":in_acc,"output":out_acc}});
    write_http_response(
        stream,
        200,
        "OK",
        "application/json",
        &serde_json::to_vec(&resp).unwrap_or_default(),
    );
}

fn evaluate_single_question_independently(
    state: &ServerState,
    native_bundle: Option<&LoadedNativeBundle>,
    state_canonical: &str,
    question: &ParsedSystemOneQuestion,
) -> CoreResult<(Value, u32, u32)> {
    match question {
        ParsedSystemOneQuestion::Choice {
            instructions_text,
            options,
        } => {
            let (keys, descs): (Vec<_>, Vec<_>) =
                options.iter().map(|(k, v)| (k.clone(), v.clone())).unzip();
            let probs = score_option_descriptions(
                state,
                native_bundle,
                state_canonical,
                instructions_text,
                &descs,
            )?;
            let (mut pmap, mut bk, mut bp) = (Map::new(), keys[0].clone(), -1.0_f64);
            for (k, &p) in keys.iter().zip(&probs) {
                if p > bp {
                    (bp, bk) = (p, k.clone());
                }
                pmap.insert(k.clone(), json!(p));
            }
            let in_t = ((instructions_text.len() + descs.iter().map(String::len).sum::<usize>())
                / 4)
            .max(1) as u32;
            Ok((
                json!({"type":"choice","choice":bk,"probabilities":Value::Object(pmap),"confidence":bp.clamp(0.0,1.0)}),
                in_t,
                (keys.len() as u32).max(1),
            ))
        }
        ParsedSystemOneQuestion::Score {
            instructions_text,
            levels,
            level_texts,
        } => {
            let probs = score_option_descriptions(
                state,
                native_bundle,
                state_canonical,
                instructions_text,
                level_texts,
            )?;
            let (mut pmap, mut lmap, mut exp, mut mp) = (Map::new(), Map::new(), 0.0_f64, 0.0_f64);
            for (idx, (&p, lv)) in probs.iter().zip(levels).enumerate() {
                exp = (idx as f64).mul_add(p, exp);
                mp = mp.max(p);
                pmap.insert(idx.to_string(), json!(p));
                lmap.insert(idx.to_string(), lv.clone());
            }
            let in_t = ((instructions_text.len()
                + level_texts.iter().map(String::len).sum::<usize>())
                / 4)
            .max(1) as u32;
            let sc = exp.clamp(0.0, levels.len().saturating_sub(1) as f64);
            Ok((
                json!({"type":"score","score":sc,"probabilities":Value::Object(pmap),"legend":Value::Object(lmap),"confidence":mp.clamp(0.0,1.0)}),
                in_t,
                (levels.len() as u32).max(1),
            ))
        }
        ParsedSystemOneQuestion::Noul {
            instructions_text,
            when_false_text,
            when_true_text,
        } => {
            let pair = [when_false_text.clone(), when_true_text.clone()];
            let probs = score_option_descriptions(
                state,
                native_bundle,
                state_canonical,
                instructions_text,
                &pair,
            )?;
            let in_t = ((instructions_text.len() + when_false_text.len() + when_true_text.len())
                / 4)
            .max(1) as u32;
            Ok((
                json!({"type":"noul","noul":probs[1].clamp(0.0,1.0)}),
                in_t,
                1,
            ))
        }
    }
}

fn score_option_descriptions(
    state: &ServerState,
    native_bundle: Option<&LoadedNativeBundle>,
    state_canonical: &str,
    instructions_text: &str,
    descs: &[String],
) -> CoreResult<Vec<f64>> {
    ensure_cfg(descs.len() >= 2, "requires >= 2 options")?;
    if let Some(b) = native_bundle {
        return score_descriptions_on_native_bundle(b, state_canonical, instructions_text, descs);
    }
    let prompt = format!("[STATE]\n{state_canonical}\n[QUESTION]\n{instructions_text}");
    let probs = state.score_mounted_jev_options(&prompt, instructions_text, descs)?;
    normalize_f64_distribution(&probs.into_iter().map(f64::from).collect::<Vec<_>>())
}

fn score_descriptions_on_native_bundle(
    bundle: &LoadedNativeBundle,
    state_canonical: &str,
    instructions_text: &str,
    descs: &[String],
) -> CoreResult<Vec<f64>> {
    let mut sess = CausalNativeSession::try_new(Arc::clone(&bundle.generation), 0, 16_384)?;
    let input = NativeSessionInput {
        request_id: "sys1-q".into(),
        goal: instructions_text.into(),
        observation: state_canonical.into(),
        candidates: Vec::new(),
        max_new_tokens: 0,
        prefix_mode: NativePrefixDepthMode::FullDepthPrefixChoiceLoop1Probe,
        deadline_timeout: None,
        shadow_mode: false,
    };
    let staged = sess.stage(&input, &bundle.default_route_caps(1_000, false))?;
    let h_state = staged.h_state.clone();
    let p = sess.finish_choice(staged, None)?;
    let _ = sess.commit(p)?;
    let z_t = bundle
        .generation
        .forecast_v3
        .encode_online_state(&h_state)?;
    let mut raw_logits = Vec::with_capacity(descs.len());
    for desc in descs {
        let cand = [ActionCandidateV1 {
            action_id: "opt".into(),
            operation: "option".into(),
            description: desc.clone(),
            object_ref: "state".into(),
            args_digest: sha256_hex(desc.as_bytes()),
            kind: ActionCandidateKind::Bound,
            cost_estimate_ms: Some(0),
        }];
        let rendered = bundle.generation.template.render_structured(
            instructions_text,
            &[],
            state_canonical,
            &cand,
            None,
            16_384,
        )?;
        let e_vec = &bundle
            .generation
            .encode_candidate_bindings(&rendered, &cand)?[0]
            .semantic_vector;
        let dim = z_t.len().min(e_vec.len());
        let dot: f64 = z_t[..dim]
            .iter()
            .zip(&e_vec[..dim])
            .map(|(&z, &e)| f64::from(z) * f64::from(e))
            .sum();
        raw_logits.push(dot * 4.0);
    }
    let max_l = raw_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    normalize_f64_distribution(
        &raw_logits
            .iter()
            .map(|&l| (l - max_l).exp())
            .collect::<Vec<_>>(),
    )
}

fn normalize_f64_distribution(weights: &[f64]) -> CoreResult<Vec<f64>> {
    let sum: f64 = weights.iter().sum();
    let bad = weights.is_empty()
        || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
        || !sum.is_finite()
        || sum <= 0.0;
    if bad {
        return Err(CoreError::NumericalFault(
            "invalid System-One option weights",
        ));
    }
    Ok(weights.iter().map(|&w| (w / sum).clamp(0.0, 1.0)).collect())
}

#[derive(Debug)]
pub struct ParentDecisionBudget {
    pub started_at: Instant,
    pub total_budget: Duration,
    pub max_attempts: usize,
    pub remote_enabled: bool,
    attempts_started: AtomicUsize,
    physical_sends: AtomicUsize,
    records: Mutex<Vec<SystemOneAttemptReceipt>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemOneAttemptReceipt {
    pub attempt_index: usize,
    pub endpoint: String,
    pub request_sha256: String,
    pub http_status: Option<u16>,
    pub elapsed_ms: u64,
    pub input_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
    pub outcome: String,
}

impl ParentDecisionBudget {
    #[must_use]
    pub fn new(total_budget: Duration, max_attempts: usize, remote_enabled: bool) -> Self {
        Self {
            started_at: Instant::now(),
            total_budget,
            max_attempts,
            remote_enabled,
            attempts_started: AtomicUsize::new(0),
            physical_sends: AtomicUsize::new(0),
            records: Mutex::new(Vec::new()),
        }
    }
    #[must_use]
    pub fn remaining(&self) -> Duration {
        self.total_budget.saturating_sub(self.started_at.elapsed())
    }
    #[must_use]
    pub fn physical_sends(&self) -> usize {
        self.physical_sends.load(Ordering::Acquire)
    }
    #[must_use]
    pub fn receipts(&self) -> Vec<SystemOneAttemptReceipt> {
        self.records
            .lock()
            .map_or_else(|_| Vec::new(), |g| g.clone())
    }
    fn push(&self, rcpt: SystemOneAttemptReceipt) {
        if let Ok(mut g) = self.records.lock() {
            g.push(rcpt);
        }
    }
}

pub fn send_system_one_accounted(
    addr: SocketAddr,
    is_remote_endpoint: bool,
    route: &str,
    wire_body: &[u8],
    forbidden_secret: Option<&str>,
    per_question_delay_header_ms: Option<u64>,
    budget: &ParentDecisionBudget,
) -> CoreResult<Value> {
    if is_remote_endpoint && !budget.remote_enabled {
        return Err(CoreError::Unsupported("remote System-One backend disabled"));
    }
    if let Some(s) = forbidden_secret
        && !s.is_empty()
        && std::str::from_utf8(wire_body).is_ok_and(|b| b.contains(s))
    {
        return Err(CoreError::Config("outbound secret guard refused payload"));
    }
    let parsed_req = parse_system_one_request_strict(wire_body)?;
    let (req_sha, ep, mut retried) = (sha256_hex(wire_body), format!("{addr}{route}"), false);
    let mk_rcpt = |idx, st, ms, it, ot, out: &str| SystemOneAttemptReceipt {
        attempt_index: idx,
        endpoint: ep.clone(),
        request_sha256: req_sha.clone(),
        http_status: st,
        elapsed_ms: ms,
        input_tokens: it,
        output_tokens: ot,
        outcome: out.into(),
    };

    loop {
        let rem = budget.remaining();
        if rem < Duration::from_millis(MIN_RETRY_ROOM_MS) {
            return Err(CoreError::ResourceExhausted("parent budget exhausted"));
        }
        let attempt_no = budget.attempts_started.fetch_add(1, Ordering::AcqRel) + 1;
        if attempt_no > budget.max_attempts {
            return Err(CoreError::ResourceExhausted("max_attempts limit reached"));
        }
        let t0 = Instant::now();
        budget.physical_sends.fetch_add(1, Ordering::AcqRel);
        let res =
            perform_single_http_post(addr, route, wire_body, rem, per_question_delay_header_ms);
        let ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        match res {
            Ok((200, resp_bytes)) => {
                match validate_system_one_wire_response(&parsed_req, &resp_bytes) {
                    Ok((val, in_t, out_t)) => {
                        budget.push(mk_rcpt(attempt_no, Some(200), ms, in_t, out_t, "served"));
                        return Ok(val);
                    }
                    Err(err) => {
                        budget.push(mk_rcpt(attempt_no, Some(200), ms, None, None, "bad_resp"));
                        return Err(err);
                    }
                }
            }
            other => {
                let (st_opt, tag, retry_ok, err_out) = match other {
                    Ok((st, _)) => (
                        Some(st),
                        format!("http_{st}"),
                        st == 503,
                        CoreError::IoError(format!("HTTP {st}")),
                    ),
                    Err(e) => (None, "transport_error".into(), true, e),
                };
                budget.push(mk_rcpt(attempt_no, st_opt, ms, None, None, &tag));
                let can_retry = !is_remote_endpoint
                    && !retried
                    && retry_ok
                    && budget.remaining() >= Duration::from_millis(MIN_RETRY_ROOM_MS);
                if can_retry {
                    retried = true;
                    continue;
                }
                return Err(err_out);
            }
        }
    }
}

fn perform_single_http_post(
    addr: SocketAddr,
    route: &str,
    wire_body: &[u8],
    timeout: Duration,
    per_q_delay_ms: Option<u64>,
) -> CoreResult<(u16, Vec<u8>)> {
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| CoreError::IoError(format!("connect {addr}: {e}")))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let dl_ms = u64::try_from(timeout.as_millis()).unwrap_or(1_000).max(1);
    let extra = per_q_delay_ms
        .map(|d| format!("x-tv-test-per-question-delay-ms: {d}\r\n"))
        .unwrap_or_default();
    let hdr = format!(
        "POST {route} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nx-tv-deadline-ms: {dl_ms}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n",
        wire_body.len()
    );
    stream
        .write_all(hdr.as_bytes())
        .and_then(|()| stream.write_all(wire_body))
        .and_then(|()| stream.flush())
        .map_err(|e| CoreError::IoError(format!("write HTTP: {e}")))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| CoreError::IoError(format!("read HTTP: {e}")))?;
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| CoreError::IoError("malformed HTTP response".into()))?;
    let head = std::str::from_utf8(&raw[..split])
        .ok()
        .and_then(|h| h.lines().next());
    let status = head
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .ok_or_else(|| CoreError::IoError("missing status".into()))?;
    Ok((status, raw[split + 4..].to_vec()))
}

fn unit_prob(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64)
        .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
}

pub fn validate_system_one_wire_response(
    req: &ParsedSystemOneRequest,
    body: &[u8],
) -> CoreResult<(Value, Option<u32>, Option<u32>)> {
    let raw_str =
        std::str::from_utf8(body).map_err(|_| CoreError::ArtifactVerify("response not UTF-8"))?;
    reject_duplicate_json_keys(raw_str)?;
    let val: Value = serde_json::from_str(raw_str)
        .map_err(|_| CoreError::ArtifactVerify("response not JSON"))?;
    let obj = val
        .as_object()
        .ok_or(CoreError::ArtifactVerify("response must be object"))?;
    ensure_art(
        obj.get("model")
            .and_then(Value::as_str)
            .is_some_and(is_valid_system_one_identity),
        "invalid response `model`",
    )?;
    let answers = obj
        .get("answers")
        .and_then(Value::as_object)
        .ok_or(CoreError::ArtifactVerify("missing `answers`"))?;
    ensure_art(
        answers.len() == req.questions.len(),
        "response question count mismatch",
    )?;

    for (qid, q) in &req.questions {
        let a = answers
            .get(qid)
            .and_then(Value::as_object)
            .ok_or(CoreError::ArtifactVerify("missing requested answer"))?;
        let kind = a
            .get("type")
            .and_then(Value::as_str)
            .ok_or(CoreError::ArtifactVerify("missing `type`"))?;
        match q {
            ParsedSystemOneQuestion::Choice { options, .. } => {
                let chosen = a
                    .get("choice")
                    .and_then(Value::as_str)
                    .filter(|_| kind == "choice")
                    .ok_or(CoreError::ArtifactVerify("bad choice"))?;
                let probs = a
                    .get("probabilities")
                    .and_then(Value::as_object)
                    .ok_or(CoreError::ArtifactVerify("missing probabilities"))?;
                let ok_hdr = unit_prob(a.get("confidence")).is_some()
                    && options.contains_key(chosen)
                    && probs.len() == options.len();
                ensure_art(ok_hdr, "choice option/confidence mismatch")?;
                let mut vals = Vec::with_capacity(options.len());
                for k in options.keys() {
                    vals.push((
                        k == chosen,
                        unit_prob(probs.get(k))
                            .ok_or(CoreError::ArtifactVerify("invalid choice prob"))?,
                    ));
                }
                let sum: f64 = vals.iter().map(|(_, p)| *p).sum();
                let max_p = vals.iter().map(|(_, p)| *p).fold(0.0_f64, f64::max);
                let chosen_p = vals.iter().find(|(c, _)| *c).map_or(0.0, |(_, p)| *p);
                ensure_art(
                    (sum - 1.0).abs() <= 1e-3 && chosen_p >= max_p - 1e-6,
                    "choice distribution invariant",
                )?;
            }
            ParsedSystemOneQuestion::Score { levels, .. } => {
                let expected = a
                    .get("score")
                    .and_then(Value::as_f64)
                    .filter(|v| kind == "score" && v.is_finite())
                    .ok_or(CoreError::ArtifactVerify("bad score"))?;
                let probs = a
                    .get("probabilities")
                    .and_then(Value::as_object)
                    .ok_or(CoreError::ArtifactVerify("missing score probs"))?;
                let legend = a
                    .get("legend")
                    .and_then(Value::as_object)
                    .ok_or(CoreError::ArtifactVerify("missing legend"))?;
                let ok_hdr = unit_prob(a.get("confidence")).is_some()
                    && probs.len() == levels.len()
                    && legend.len() == levels.len();
                ensure_art(ok_hdr, "score level/confidence mismatch")?;
                let (mut sum, mut mean) = (0.0_f64, 0.0_f64);
                for (i, lv) in levels.iter().enumerate() {
                    let key = i.to_string();
                    let p = unit_prob(probs.get(&key))
                        .ok_or(CoreError::ArtifactVerify("invalid score prob"))?;
                    ensure_art(legend.get(&key) == Some(lv), "score legend mismatch")?;
                    sum += p;
                    mean = (i as f64).mul_add(p, mean);
                }
                ensure_art(
                    (sum - 1.0).abs() <= 1e-3 && (expected - (mean / sum)).abs() <= 0.005,
                    "score expected mean mismatch",
                )?;
            }
            ParsedSystemOneQuestion::Noul { .. } => ensure_art(
                kind == "noul" && unit_prob(a.get("noul")).is_some(),
                "invalid noul answer",
            )?,
        }
    }
    let u = obj.get("usage").and_then(Value::as_object);
    let tok = |k1, k2| {
        u.and_then(|m| m.get(k1).or_else(|| m.get(k2)))
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
    };
    let (in_t, out_t) = (tok("input_tokens", "input"), tok("output_tokens", "output"));
    Ok((val, in_t, out_t))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(crate) fn materialize_test_native_release_bundle(
    src_dir: Option<&std::path::Path>,
    out_dir: &std::path::Path,
    rel_id: &str,
    seed: u64,
) -> CoreResult<NativeCompositeManifestV1> {
    use crate::native_bundle_seal::*;
    use crate::serve_native_http::*;
    use tensvode_engine_builder::inkling2_fused_decode::Inkling2CausalDecodeSession;
    use tensvode_engine_builder::inkling2_fused_tvqpack::Inkling2FusionLineage;
    use tensvode_engine_builder::inkling2_native_bridge::Inkling2WorkingWeights;
    use tensvode_model_head::*;
    let _ = std::fs::remove_dir_all(out_dir);
    for sub in "graph,backbone,heads/direct,heads/router,forecast/linear_v3,adapters,calibration,provenance,probes".split(',') {
        std::fs::create_dir_all(out_dir.join(sub)).unwrap();
    }
    if let Some(src) = src_dir {
        write_file_atomic_synced(&src.join("parent.json"), br#"{"p":1}"#)?;
    }
    let (h, vocab, z64) = (16_usize, 64_usize, "0".repeat(64));
    let mut w = Inkling2WorkingWeights::build_compact_native(h, 6, 2, 4, 3, 4, 2, 8, vocab)?;
    w.base_sha256 = sha256_hex(format!("compact-native-base-{seed}").as_bytes());
    let lin: Inkling2FusionLineage =
        serde_json::from_value(json!({"quant_codec": "tvq.inkling2.mixed_q4g32_ste_v1"})).unwrap();
    let bdir = out_dir.join("backbone");
    let tvq = w.export_to_tvqpack_with_lineage(&bdir, &lin, None)?;
    let _ = ensure_tvqpack_tokenizer_64hex(&bdir)?;
    let rend = NativeTemplateRenderer::try_new(w.spec.effective_unpadded_vocab(), 32)?;
    let (obs, obs_raws) = build_native_obs_triplet_json(&w.base_sha256, h, &rend.template_sha256)?;
    let mut c1 = JointChoiceHeadC1::try_new_seeded(32, h, seed ^ 101)?;
    let obs_txt = "job 9 failed with exit code 1; job 7 passed";
    let pr = rend.render_structured(
        "inspect failing CI build log",
        &[],
        obs_txt,
        &probe_candidates(),
        None,
        512,
    )?;
    let (mut dec, mut h1) = (
        Inkling2CausalDecodeSession::new_with_limit(&w, 1024),
        vec![0.0; h],
    );
    for &tid in &pr.token_ids {
        h1 = dec.step_token_loop1_only(&w, tid)?;
    }
    for (j, &hv) in h1.iter().enumerate() {
        (c1.w_choice[j], c1.w_choice[h + j]) = (hv * 3.0, -hv * 3.0);
    }
    let (bs, fc0, fc1) = (
        &w.base_sha256,
        obs[0].feature_contract_digest(),
        obs[1].feature_contract_digest(),
    );
    let rt_h = RoutePolicyHead::try_new_seeded(h, 8, seed ^ 202)?;
    let v3_h = ForecastHeadV3::try_new(h, 16, 16, TargetEncoderMode::Frozen, seed ^ 303)?;
    let d1 = export_verified_readout_sha(
        &c1.to_head_bundle("c1", bs, z64.clone(), fc1, "c1")?,
        &out_dir.join("heads/direct"),
    )?;
    let d2 = export_verified_readout_sha(
        &rt_h.to_head_bundle("rt", bs, z64.clone(), fc0.clone(), "rt")?,
        &out_dir.join("heads/router"),
    )?;
    let d3 = export_verified_readout_sha(
        &v3_h.to_head_bundle("v3", bs, z64, fc0, "v3")?,
        &out_dir.join("forecast/linear_v3"),
    )?;
    let hdigs = BTreeMap::from([
        ("direct".into(), d1),
        ("router".into(), d2),
        ("forecast".into(), d3),
    ]);
    let rec = parse_native_recipe_strict(
        r#"{"schema":"tv-native-recipe/v1","example_only":false,"family":"inkling2_fixed","source":"backbone","topology":"strict_from_index","backbone_owner":"core0","grammar":"template/v1","taps":{"state":"loop1.raw_h1","choice":"loop1.raw_h1","language":"epilogue.post_mix_norm"},"trunk":{"physical_layers":6,"core_start":2,"core_end_exclusive":4,"generation_passes":[3]},"direct":{"kind":"C1","max_choices":32,"action_dim":16},"forecast":{"kind":"linear_only","profile":"linear-only","dim":0,"latent_dim":16,"history_steps":8,"source":"forecast"},"routing":{"allow":["direct","linear","jam","continue_trunk","text","abstain"],"max_predictions":1,"allow_remote":false},"writeback":{"enabled":false,"layer":3,"from_pass":2,"to_pass":3}}"#,
    )?;
    let cs = CostNormalizationSpec::default();
    write_json_synced(out_dir, "heads/cost_spec.json", &cs)?;
    let (_, meta) = compile_single_trunk_graph(&rec, h, vocab, bs, &hdigs, false)?;
    write_json_synced(out_dir, "graph/recipe.json", &rec)?;
    write_json_synced(out_dir, "graph/compiled_meta.json", &meta)?;
    write_json_synced(
        out_dir,
        "graph/alias_table.json",
        &BTreeMap::from([("language.output_proj", "core0.lm_head")]),
    )?;
    write_json_synced(out_dir, "graph/observation_contracts.json", &obs_raws)?;
    let (mdig, cdig) = (
        compute_candidate_model_content_digest(out_dir)?,
        compute_cost_spec_digest(&cs, false)?,
    );
    let mut cal = NativeCalibrationFileDoc::new(&mdig, 3, false);
    for dom in ["ci", "tools", "sv_form"] {
        let dqt = ("cpu", tvq.quant_codec.as_str(), "loop1.raw_h1");
        let rows = (0..4)
            .map(|i| {
                (
                    format!("s1_{dom}_{i}"),
                    vec![0.8 + (i as f64) * 0.04, -0.25],
                    vec![true, true],
                    vec![0],
                )
            })
            .collect();
        cal.stage1_fits
            .push((mk_s1_cal_key(&mdig, dqt, (dom, "k2_4"), &cdig), rows));
    }
    let _ = cal.into_calibrator()?;
    let cb = serde_json::to_vec_pretty(&cal).unwrap();
    write_file_atomic_synced(&out_dir.join("calibration/cascade_calibrator.json"), &cb)?;
    write_json_synced(
        out_dir,
        "provenance/lineage.json",
        &json!({"release_id": rel_id, "model_content_digest": mdig, "calibrator_digest": sha256_hex(&cb), "contains_training_plaintext": false, "contains_secrets": false}),
    )?;
    write_json_synced(
        out_dir,
        "probes/offline_probes.json",
        &json!({"schema": TV_NATIVE_PROBES_SCHEMA_V1, "release_id": rel_id}),
    )?;
    seal_native_manifest_in_place(
        out_dir,
        rel_id,
        &rec,
        "forecast/linear_v3/decision_config.json",
        &mdig,
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::fs;
    use std::net::TcpListener;
    use std::path::{Path, PathBuf};
    use std::thread;

    fn tmp_dir(tag: &str) -> PathBuf {
        let ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!("tv_sys1_mq_{tag}_{}_{ns}", std::process::id()))
    }
    fn spawn_test_srv(bdir: &Path, max_r: usize) -> (SocketAddr, thread::JoinHandle<usize>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let (addr, d, opts) = (
            l.local_addr().unwrap(),
            bdir.to_path_buf(),
            crate::ServeRuntimeOptions::default(),
        );
        (
            addr,
            thread::spawn(move || {
                crate::openai_serve::serve_native_bundle_on_listener_bounded(&l, &d, opts, max_r)
                    .unwrap()
            }),
        )
    }

    #[test]
    fn a_n1_01_system_one_mixed_choice_score_noul_and_reversed_same_dim_choice_have_zero_broadcasting()
     {
        let root = tmp_dir("an1_01");
        let bdir = root.join("rel-sys1");
        materialize_test_native_release_bundle(None, &bdir, "rel-sys1", 0xA101_2026).unwrap();
        let (addr, srv) = spawn_test_srv(&bdir, 3);
        let wire = br#"{"model":"rel-sys1","state":{"goal":"Diagnose failing CI pipeline job-9","candidates":[{"id":"c1"},{"id":"c2"}]},"questions":{"q-0000000000000001":{"type":"choice","instructions":"Select diagnostic action","criteria":{"opt_a":"Read failing compiler error log from job-9","opt_b":"Delete workspace cache blindly"}},"q-0000000000000002":{"type":"choice","instructions":"Select diagnostic action","criteria":{"opt_a":"Delete workspace cache blindly","opt_b":"Read failing compiler error log from job-9"}},"q-0000000000000003":{"type":"score","instructions":"Rate expected task-success gain","criteria":["none","moderate","high"]},"q-0000000000000004":{"type":"noul","instructions":"Is log evidence sufficient?","criteria":{"false":"No log inspected yet","true":"Stacktrace already verified"}},"q-0000000000000005":{"type":"noul","instructions":"Is log evidence sufficient?","criteria":{"false":"Stacktrace already verified","true":"No log inspected yet"}}}}"#;
        let bgt = ParentDecisionBudget::new(Duration::from_secs(5), 4, false);
        let post = |rt| send_system_one_accounted(addr, false, rt, wire, None, None, &bgt).unwrap();
        let resp = post("/v1/systemone");
        let prob = |q: &str, k: &str| resp["answers"][q]["probabilities"][k].as_f64().unwrap();
        let (q1_a, q1_b) = (
            prob("q-0000000000000001", "opt_a"),
            prob("q-0000000000000001", "opt_b"),
        );
        let (q2_a, q2_b) = (
            prob("q-0000000000000002", "opt_a"),
            prob("q-0000000000000002", "opt_b"),
        );
        assert!(
            (q1_a - 0.5).abs() > 1e-4
                && (q1_a - q2_b).abs() < 1e-12
                && (q1_b - q2_a).abs() < 1e-12
                && (q1_a - q2_a).abs() > 1e-4
        );
        let (n4, n5) = (
            resp["answers"]["q-0000000000000004"]["noul"]
                .as_f64()
                .unwrap(),
            resp["answers"]["q-0000000000000005"]["noul"]
                .as_f64()
                .unwrap(),
        );
        assert!((n4 + n5 - 1.0).abs() < 1e-12 && (n4 - 0.5).abs() > 1e-4);
        assert_eq!(post("/v1/decisions")["answers"], resp["answers"]);
        let leg = br#"{"model":"rel-sys1","prompt":"check ci","options":["inspect","skip"]}"#;
        let (st_leg, body_leg) =
            perform_single_http_post(addr, "/v1/decisions", leg, Duration::from_secs(2), None)
                .unwrap();
        assert!(
            st_leg == 200
                && serde_json::from_slice::<Value>(&body_leg).unwrap()["probs"]
                    .as_array()
                    .unwrap()
                    .len()
                    == 2
                && srv.join().unwrap() == 3
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_n1_02_pre_send_zero_send_remote_disabled_question3_timeout_and_single_loopback_retry_accounting()
     {
        let root = tmp_dir("an1_02");
        let bdir = root.join("rel-acc");
        materialize_test_native_release_bundle(None, &bdir, "rel-acc", 0xA102_2026).unwrap();
        let dead: SocketAddr = "127.0.0.1:9".parse().unwrap();
        let b0 = ParentDecisionBudget::new(Duration::from_secs(2), 3, false);
        let bad_id = br#"{"model":"m","questions":{"bad":{"type":"noul","instructions":"ok"}},"state":{"a":1}}"#;
        let secret = br#"{"model":"m","questions":{"q-0123456789abcdef":{"type":"noul","instructions":"sk-live-9999"}},"state":{"a":1}}"#;
        let valid_q = br#"{"model":"rel-acc","questions":{"q-0123456789abcdef":{"type":"noul","instructions":"ok"}},"state":{"a":1}}"#;
        let send_d = |rem, body: &[u8], sec, bgt| {
            send_system_one_accounted(dead, rem, "/v1/systemone", body, sec, None, bgt)
        };
        assert!(
            send_d(false, bad_id, None, &b0).is_err()
                && send_d(false, secret, Some("sk-live-9999"), &b0).is_err()
                && send_d(true, valid_q, None, &b0).is_err()
                && b0.physical_sends() == 0
        );
        let b_retry = ParentDecisionBudget::new(Duration::from_millis(500), 5, false);
        assert!(
            send_d(false, valid_q, None, &b_retry).is_err()
                && b_retry.physical_sends() == 2
                && b_retry.receipts().len() == 2
        );
        let b_rem = ParentDecisionBudget::new(Duration::from_millis(500), 5, true);
        assert!(send_d(true, valid_q, None, &b_rem).is_err() && b_rem.physical_sends() == 1);
        let (addr, srv) = spawn_test_srv(&bdir, 1);
        let q3 = br#"{"model":"rel-acc","state":{"turn":1},"questions":{"q-0000000000000001":{"type":"noul","instructions":"q1"},"q-0000000000000002":{"type":"noul","instructions":"q2"},"q-0000000000000003":{"type":"noul","instructions":"q3"}}}"#;
        let b_q3 = ParentDecisionBudget::new(Duration::from_millis(95), 3, false);
        assert!(
            send_system_one_accounted(addr, false, "/v1/systemone", q3, None, Some(40), &b_q3)
                .is_err()
                && b_q3.physical_sends() == 1
                && srv.join().unwrap() == 1
        );
        let _ = fs::remove_dir_all(&root);
    }
}

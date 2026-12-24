//! Single-FD TOCTOU-free TVQPACK v5 physical package verifier, constant-memory (`< 16 MiB` RAM)
//! streaming 18.81 GiB package auditor (`V05`), and strict `quant.manifest.json`-vs-physical
//! summary cross-checker (`D08`, `F09`, `F10`).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_loader_manifest::sha2::{Sha256Stream, hex_lower};
use tensvode_model_head::{JevMoRDecisionHead, ZeroInitGatedWritebackModule};
use tensvode_model_ir::{HeadBundle, sha256_hex};

use crate::inkling2_fused_decode::{
    Inkling2CausalGlobalParams, Inkling2CausalLayerParams, Inkling2LoopControllerParams,
    Inkling2LoopLayerParams,
};
use crate::inkling2_fused_tvqpack::{INKLING2_FUSED_PAYLOAD_MAGIC, INKLING2_FUSED_TVQPACK_SCHEMA};
pub use crate::inkling2_gguf_to_tvqpack::{
    Inkling2PayloadBlockSummary, encode_inkling2_fused_payload, is_inkling2_fused_tvqpack_dir,
};
use crate::inkling2_gguf_to_tvqpack::{MAX_V5_INLINE_META_BYTES, V5BoundedReader};
pub(crate) use crate::inkling2_gguf_to_tvqpack::{
    build_inkling2_manifest_json, decode_inkling2_fused_payload,
};
use crate::inkling2_group_quant::Inkling2ExpertQuantFormat;
use crate::inkling2_native_bridge::{
    INKLING2_CONTEXT_BASELINE_1M, Inkling2SourceFormat, Inkling2TopologySpec, Inkling2WorkingLayer,
    Inkling2WorkingWeights,
};

pub const INKLING2_V5_MERKLE_PAGE_BYTES: usize = 16 * 1024;
pub const MAX_V5_PAYLOAD_FILE_BYTES: u64 = 128 * (1_u64 << 30);
pub const MAX_V5_SIDECAR_FILE_BYTES: u64 = 512 * (1_u64 << 20);
pub const DEFAULT_MAX_V5_HOST_DECODE_BUDGET_BYTES: u64 = 64 * (1_u64 << 30);

/// Complete audit receipt produced by [`inspect_and_verify_tvqpack_v5_package`] in `< 16 MiB` RAM (`D08`, `V05`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Inkling2V5PackageAudit {
    pub manifest_sha256: String,
    pub payload_sha256: String,
    pub merkle_root_sha256: String,
    pub tokenizer_sha256: Option<String>,
    pub embedded_jev_head_sha256: Option<String>,
    pub payload_version: u32,
    pub actual_payload_bytes: u64,
    pub merkle_pages_16kib: usize,
    pub physical_layers: usize,
    pub effective_layers_3pass: usize,
    pub active_experts: usize,
    pub moe_expert_layers_4bpw: usize,
    pub moe_expert_layers_2bpw: usize,
    pub global_physical_layers: Vec<usize>,
    pub effective_global_slots: usize,
    pub effective_swa_slots: usize,
    pub context_spec_tokens: u64,
    pub context_manifest_tokens: u64,
    pub block_summary: Inkling2PayloadBlockSummary,
    pub kv_f32_bytes_b1_excluding_overheads: BTreeMap<u64, u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileFingerprint {
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    mtime_sec: i64,
    #[cfg(unix)]
    mtime_nsec: i64,
}

fn stat_regular_file(
    path: &Path,
    max_bytes: u64,
    label: &'static str,
) -> CoreResult<FileFingerprint> {
    let sym = std::fs::symlink_metadata(path).map_err(|e| {
        CoreError::IoError(format!("failed stat on {label} ({}): {e}", path.display()))
    })?;
    if sym.file_type().is_symlink() || !sym.file_type().is_file() {
        return Err(CoreError::ArtifactVerify(
            "TVQPACK package component must be a regular file (symlinks forbidden)",
        ));
    }
    if sym.len() == 0 || sym.len() > max_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "TVQPACK package component file size is zero or exceeds safety cap",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(FileFingerprint {
            len: sym.len(),
            dev: sym.dev(),
            ino: sym.ino(),
            mtime_sec: sym.mtime(),
            mtime_nsec: sym.mtime_nsec(),
        })
    }
    #[cfg(not(unix))]
    {
        Ok(FileFingerprint { len: sym.len() })
    }
}

fn stat_open_file(file: &File) -> CoreResult<FileFingerprint> {
    let meta = file
        .metadata()
        .map_err(|e| CoreError::IoError(format!("failed fstat on open payload.tvq: {e}")))?;
    if !meta.is_file() {
        return Err(CoreError::ArtifactVerify(
            "open payload.tvq descriptor is not a regular file",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(FileFingerprint {
            len: meta.len(),
            dev: meta.dev(),
            ino: meta.ino(),
            mtime_sec: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
        })
    }
    #[cfg(not(unix))]
    {
        Ok(FileFingerprint { len: meta.len() })
    }
}

struct StreamingMerkleReader {
    reader: BufReader<File>,
    hasher: Sha256Stream,
    started: bool,
    finished: bool,
    peeked: Option<u8>,
}

impl StreamingMerkleReader {
    fn open(path: &Path) -> CoreResult<Self> {
        let _ = stat_regular_file(path, MAX_V5_SIDECAR_FILE_BYTES, "merkle.mrkl")?;
        let f = File::open(path)
            .map_err(|e| CoreError::IoError(format!("failed opening {}: {e}", path.display())))?;
        Ok(Self {
            reader: BufReader::with_capacity(64 * 1024, f),
            hasher: Sha256Stream::new(),
            started: false,
            finished: false,
            peeked: None,
        })
    }

    fn next_raw_byte(&mut self) -> CoreResult<Option<u8>> {
        if let Some(b) = self.peeked.take() {
            return Ok(Some(b));
        }
        let mut buf = [0_u8; 1];
        let n = self
            .reader
            .read(&mut buf)
            .map_err(|e| CoreError::IoError(format!("failed reading merkle.mrkl: {e}")))?;
        if n == 0 {
            return Ok(None);
        }
        self.hasher.update(&buf);
        Ok(Some(buf[0]))
    }

    fn next_non_ws(&mut self) -> CoreResult<Option<u8>> {
        while let Some(b) = self.next_raw_byte()? {
            if !matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                return Ok(Some(b));
            }
        }
        Ok(None)
    }

    fn next_page_digest(&mut self) -> CoreResult<Option<[u8; 32]>> {
        if self.finished {
            return Ok(None);
        }
        if !self.started {
            if self.next_non_ws()? != Some(b'[') {
                return Err(CoreError::ArtifactCorrupted(
                    "merkle.mrkl must be a JSON array",
                ));
            }
            self.started = true;
            let after_open = self
                .next_non_ws()?
                .ok_or(CoreError::ArtifactCorrupted("truncated merkle.mrkl"))?;
            if after_open == b']' {
                self.finished = true;
                return Ok(None);
            }
            self.peeked = Some(after_open);
        } else {
            match self
                .next_non_ws()?
                .ok_or(CoreError::ArtifactCorrupted("truncated merkle.mrkl array"))?
            {
                b',' => {}
                b']' => {
                    self.finished = true;
                    return Ok(None);
                }
                _ => {
                    return Err(CoreError::ArtifactCorrupted(
                        "invalid merkle.mrkl delimiter",
                    ));
                }
            }
        }
        if self.next_non_ws()? != Some(b'"') {
            return Err(CoreError::ArtifactCorrupted(
                "merkle.mrkl entry must be quoted hex",
            ));
        }
        let mut hex_buf = [0_u8; 64];
        for slot in &mut hex_buf {
            *slot = self.next_raw_byte()?.ok_or(CoreError::ArtifactCorrupted(
                "truncated 64-hex digest in merkle.mrkl",
            ))?;
        }
        if self.next_raw_byte()? != Some(b'"') {
            return Err(CoreError::ArtifactCorrupted(
                "merkle.mrkl digest length != 64 hex chars",
            ));
        }
        decode_hex_32(&hex_buf)
            .map(Some)
            .ok_or(CoreError::ArtifactCorrupted(
                "invalid hex char in merkle.mrkl",
            ))
    }

    fn finish_and_verify_root(mut self, expected_merkle_root: &str) -> CoreResult<String> {
        if self.next_page_digest()?.is_some() {
            return Err(CoreError::ArtifactVerify(
                "merkle.mrkl has more pages than payload.tvq",
            ));
        }
        if self.next_non_ws()?.is_some() {
            return Err(CoreError::ArtifactCorrupted(
                "trailing bytes after merkle.mrkl array",
            ));
        }
        let actual_root = hex_lower(&self.hasher.finalize());
        if !actual_root.eq_ignore_ascii_case(expected_merkle_root) {
            return Err(CoreError::ArtifactVerify(
                "Inkling2 TVQPACK merkle_root_sha256 mismatch",
            ));
        }
        Ok(actual_root)
    }
}

fn decode_hex_32(raw: &[u8; 64]) -> Option<[u8; 32]> {
    let nib = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out = [0_u8; 32];
    for i in 0..32 {
        out[i] = (nib(raw[2 * i])? << 4) | nib(raw[2 * i + 1])?;
    }
    Some(out)
}

fn verify_open_payload_fd_and_rewind(
    payload_file: &mut File,
    expected_len: u64,
    expected_payload_sha: &str,
    merkle_path: &Path,
    expected_merkle_root: &str,
) -> CoreResult<(String, String, usize)> {
    payload_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| CoreError::IoError(format!("seek payload.tvq: {e}")))?;
    let mut merkle = StreamingMerkleReader::open(merkle_path)?;
    let mut full_sha = Sha256Stream::new();
    let mut io_buf = vec![0_u8; 64 * INKLING2_V5_MERKLE_PAGE_BYTES];
    let mut total_read = 0_u64;
    let mut pages = 0_usize;

    loop {
        let mut filled = 0_usize;
        while filled < io_buf.len() {
            let n = payload_file
                .read(&mut io_buf[filled..])
                .map_err(|e| CoreError::IoError(format!("read payload.tvq: {e}")))?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled == 0 {
            break;
        }
        full_sha.update(&io_buf[..filled]);
        total_read = total_read
            .checked_add(filled as u64)
            .ok_or(CoreError::ArtifactCorrupted("payload.tvq length overflow"))?;
        for page in io_buf[..filled].chunks(INKLING2_V5_MERKLE_PAGE_BYTES) {
            let expected_page = merkle.next_page_digest()?.ok_or(CoreError::ArtifactVerify(
                "merkle.mrkl has fewer 16 KiB pages than payload.tvq",
            ))?;
            let mut page_sha = Sha256Stream::new();
            page_sha.update(page);
            if page_sha.finalize() != expected_page {
                return Err(CoreError::ArtifactVerify(
                    "Inkling2 TVQPACK Merkle 16 KiB page digest mismatch",
                ));
            }
            pages += 1;
        }
    }

    let merkle_root = merkle.finish_and_verify_root(expected_merkle_root)?;
    if total_read != expected_len {
        return Err(CoreError::ArtifactVerify(
            "payload.tvq size mutated during verification",
        ));
    }
    let actual_payload_sha = hex_lower(&full_sha.finalize());
    if !actual_payload_sha.eq_ignore_ascii_case(expected_payload_sha) {
        return Err(CoreError::ArtifactVerify(
            "Inkling2 TVQPACK payload_sha256 mismatch",
        ));
    }
    payload_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| CoreError::IoError(format!("rewind verified payload.tvq: {e}")))?;
    Ok((actual_payload_sha, merkle_root, pages))
}

struct ParsedV5Stream {
    spec: Inkling2TopologySpec,
    weights: Option<Inkling2WorkingWeights>,
    bundle: Option<HeadBundle>,
    layer_is_swa: Vec<bool>,
    q4_layers: usize,
    q2_layers: usize,
    block_summary: Inkling2PayloadBlockSummary,
}

#[allow(clippy::too_many_lines)]
fn parse_v5_stream_inner<R: Read + Seek>(
    reader: R,
    file_len: u64,
    base_sha256: &str,
    host_budget_cap: u64,
    load: bool,
) -> CoreResult<ParsedV5Stream> {
    let buf_cap = if load { 4 * 1024 * 1024 } else { 256 * 1024 };
    let mut r = V5BoundedReader::new(
        BufReader::with_capacity(buf_cap, reader),
        file_len,
        host_budget_cap,
    );
    let mut magic = [0_u8; 8];
    r.read_exact_checked(&mut magic)?;
    if &magic != INKLING2_FUSED_PAYLOAD_MAGIC || r.read_u32()? != 5 {
        return Err(CoreError::Unsupported("expected TVQINK2F v5 payload"));
    }
    let spec: Inkling2TopologySpec =
        serde_json::from_slice(&r.read_bytes_capped(MAX_V5_INLINE_META_BYTES)?)
            .map_err(|_| CoreError::ArtifactCorrupted("corrupted Inkling2TopologySpec"))?;
    spec.validate()?;

    let (h, q_dim, kv_dim, inter, n_exp, n_conv) = (
        spec.hidden_size,
        spec.q_dim(),
        spec.kv_dim(),
        spec.intermediate_size,
        spec.n_routed_experts,
        spec.sconv_kernel_size.max(1),
    );
    let vocab_h = spec
        .vocab_size
        .checked_mul(h)
        .ok_or(CoreError::InvalidLayout("vocab*hidden overflow"))?;
    let embed_tokens = r.f32_vec_checked(Some(vocab_h), load)?;
    let final_norm = r.f32_vec_checked(Some(h), load)?;
    let lm_head = r.f32_vec_checked(Some(vocab_h), load)?;
    let embed_norm = r.f32_vec_checked(Some(h), load)?;
    let output_res_query = r.f32_vec_checked(Some(h), load)?;
    let qk_clip = r.read_f32()?;
    let relative_length = r.read_u32()? as usize;
    let d_rel = relative_length.max(1);
    let relative_clip = r.read_f32()?;
    let log_scale_floor = r.read_u32()? as usize;
    let log_scale_alpha = r.read_f32()?;
    let situ_beta = r.read_f32()?;
    let situ_linear_beta = r.read_f32()?;
    let final_logit_softcapping = r.read_f32()?;
    let n_loop = r.read_u32()? as usize;
    if n_loop != spec.loop_end.saturating_sub(spec.loop_start) {
        return Err(CoreError::ArtifactCorrupted(
            "v5 loop controller count mismatch",
        ));
    }
    let mut loop_layers = Vec::with_capacity(if load { n_loop } else { 0 });
    for _ in 0..n_loop {
        let msg_query = r.f32_vec_checked(Some(4 * h), load)?;
        let mut ctrls_v = Vec::with_capacity(4);
        for _ in 0..4 {
            let rank = r.read_u32()? as usize;
            let ctrl_down = r.f32_vec_checked(Some(rank * 2 * h), load)?;
            let ctrl_gain = r.f32_vec_checked(Some(h * rank), load)?;
            let ctrl_forget = r.f32_vec_checked(Some(h * rank), load)?;
            if load {
                ctrls_v.push(Inkling2LoopControllerParams {
                    rank,
                    ctrl_down,
                    ctrl_gain,
                    ctrl_forget,
                });
            }
        }
        if load {
            let ctrls: [Inkling2LoopControllerParams; 4] = ctrls_v
                .try_into()
                .map_err(|_| CoreError::ArtifactCorrupted("expected 4 loop controllers"))?;
            loop_layers.push(Inkling2LoopLayerParams { msg_query, ctrls });
        }
    }

    let num_layers = r.read_u32()? as usize;
    if num_layers != spec.num_hidden_layers {
        return Err(CoreError::ArtifactCorrupted(
            "v5 layer count mismatches spec",
        ));
    }
    let mut layers = Vec::with_capacity(if load { num_layers } else { 0 });
    let mut layer_is_swa = Vec::with_capacity(num_layers);
    let (mut q4_slabs, mut q2_slabs, mut q4_layers, mut q2_layers) = (0, 0, 0, 0);
    let (mut packed_bytes, mut scale_bytes, mut total_elems) = (0, 0, 0);

    for expected_idx in 0..num_layers {
        let layer_idx = r.read_u32()? as usize;
        let in_loop_core = r.read_bool_u8()?;
        if layer_idx != expected_idx || in_loop_core != spec.is_loop_core_layer(expected_idx) {
            return Err(CoreError::ArtifactCorrupted(
                "v5 layer index or loop flag corrupted",
            ));
        }
        let attn_norm = r.f32_vec_checked(Some(h), load)?;
        let mlp_norm = r.f32_vec_checked(Some(h), load)?;
        let wq_du = r.f32_vec_checked(Some(q_dim * h), load)?;
        let wk_dv = r.f32_vec_checked(Some(kv_dim * h), load)?;
        let wv_dv = r.f32_vec_checked(Some(kv_dim * h), load)?;
        let wo_ud = r.f32_vec_checked(Some(h * q_dim), load)?;
        let router_weight = r.f32_vec_checked(Some(n_exp * h), load)?;
        let router_bias = r.f32_vec_checked(Some(n_exp), load)?;
        let (s13, fmt13, pk13, sc13, el13) = r.slab_v5_checked(n_exp, 2 * inter, h, load)?;
        let (s2, fmt2, pk2, sc2, el2) = r.slab_v5_checked(n_exp, h, inter, load)?;
        for fmt in [fmt13, fmt2] {
            match fmt {
                Inkling2ExpertQuantFormat::Group32Q4 => q4_slabs += 1,
                Inkling2ExpertQuantFormat::Group32Q2 => q2_slabs += 1,
            }
        }
        if fmt13 == Inkling2ExpertQuantFormat::Group32Q4 && fmt2 == fmt13 {
            q4_layers += 1;
        }
        if fmt13 == Inkling2ExpertQuantFormat::Group32Q2 && fmt2 == fmt13 {
            q2_layers += 1;
        }
        packed_bytes += pk13 + pk2;
        scale_bytes += sc13 + sc2;
        total_elems += el13 + el2;

        let is_swa = r.read_bool_u8()?;
        layer_is_swa.push(is_swa);
        let rel_extent = r.read_u32()? as usize;
        let attn_res_query = r.opt_f32_vec_checked(None, load)?;
        let ffn_res_query = r.f32_vec_checked(Some(h), load)?;
        let attn_q_inp_norm = r.opt_f32_vec_checked(Some(h), load)?;
        let attn_k_inp_norm = r.opt_f32_vec_checked(Some(h), load)?;
        let attn_v_inp_norm = r.opt_f32_vec_checked(Some(h), load)?;
        let attn_k_conv = r.f32_vec_checked(Some(kv_dim * n_conv), load)?;
        let attn_v_conv = r.f32_vec_checked(Some(kv_dim * n_conv), load)?;
        let attn_post_conv = r.f32_vec_checked(Some(h * n_conv), load)?;
        let ffn_post_conv = r.f32_vec_checked(Some(h * n_conv), load)?;
        let attn_sink_proj = r.f32_vec_checked(Some(spec.num_attention_heads * h), load)?;
        let attn_gate_proj = r.opt_f32_vec_checked(Some(q_dim * h), load)?;
        let attn_rel_proj =
            r.opt_f32_vec_checked(Some(spec.num_attention_heads * d_rel * h), load)?;
        let attn_q_clip = r.f32_vec_checked(Some(q_dim), load)?;
        let attn_rel_clip = r.f32_vec_checked(Some(spec.num_attention_heads * d_rel), load)?;
        let attn_rel_bias = r.f32_vec_checked(Some(rel_extent * d_rel), load)?;
        let attn_k_conv_proj =
            r.opt_f32_vec_checked(Some(spec.num_key_value_heads * n_conv * h), load)?;
        let attn_v_conv_proj =
            r.opt_f32_vec_checked(Some(spec.num_key_value_heads * n_conv * h), load)?;
        if load {
            layers.push(Inkling2WorkingLayer {
                layer_idx,
                in_loop_core,
                attn_norm,
                mlp_norm,
                wq_du,
                wk_dv,
                wv_dv,
                wo_ud,
                router_weight,
                router_bias,
                experts_w13: Vec::new(),
                experts_w2: Vec::new(),
                packed_w13: s13,
                packed_w2: s2,
                causal: Inkling2CausalLayerParams {
                    is_swa,
                    rel_extent,
                    attn_res_query,
                    ffn_res_query,
                    attn_q_inp_norm,
                    attn_k_inp_norm,
                    attn_v_inp_norm,
                    attn_k_conv,
                    attn_v_conv,
                    attn_k_conv_proj,
                    attn_v_conv_proj,
                    attn_post_conv,
                    ffn_post_conv,
                    attn_sink_proj,
                    attn_gate_proj,
                    attn_rel_proj,
                    attn_q_clip,
                    attn_rel_clip,
                    attn_rel_bias,
                },
            });
        }
    }

    let bundle = if r.read_bool_u8()? {
        Some(r.read_head_bundle_checked()?)
    } else {
        None
    };
    r.finish_at_exact_eof()?;

    let block_summary = Inkling2PayloadBlockSummary::from_counts(
        q4_slabs,
        q2_slabs,
        packed_bytes,
        scale_bytes,
        total_elems,
    );
    let weights = load.then(|| Inkling2WorkingWeights {
        spec: spec.clone(),
        source_format: Inkling2SourceFormat::CompactNativeTopology,
        base_sha256: base_sha256.to_string(),
        tokenizer_json_bytes: None,
        embed_tokens,
        final_norm,
        lm_head,
        layers,
        causal_global: Inkling2CausalGlobalParams {
            embed_norm,
            output_res_query,
            loop_layers,
            qk_clip,
            relative_length,
            relative_clip,
            log_scale_floor,
            log_scale_alpha,
            situ_beta,
            situ_linear_beta,
            final_logit_softcapping,
        },
    });
    Ok(ParsedV5Stream {
        spec,
        weights,
        bundle,
        layer_is_swa,
        q4_layers,
        q2_layers,
        block_summary,
    })
}

/// Strictly cross-checks every present summary field in `quant.manifest.json` against observed
/// physical payload geometry & slab counts (`D08`, `F10` — catches Package B `moe_expert_layers_2bpw: 24`
/// vs `actual_q2_slabs == 0` fail-closed!).
#[allow(clippy::too_many_arguments)]
pub fn verify_manifest_against_physical_summary(
    manifest: &serde_json::Value,
    spec: &Inkling2TopologySpec,
    payload_version: u32,
    verified_payload_bytes: u64,
    num_physical_layers: usize,
    observed_q4_layers: usize,
    observed_q2_layers: usize,
    block_summary: &Inkling2PayloadBlockSummary,
) -> CoreResult<()> {
    let ctx_manifest = manifest["context_baseline_tokens"].as_u64().unwrap_or(0);
    if ctx_manifest < INKLING2_CONTEXT_BASELINE_1M
        || spec.context_baseline_tokens < INKLING2_CONTEXT_BASELINE_1M
        || ctx_manifest != spec.context_baseline_tokens
    {
        return Err(CoreError::ArtifactVerify(
            "Inkling2 TVQPACK context_baseline_tokens below 1M or mismatches payload spec",
        ));
    }
    let check_u64 = |key: &str, expected: u64, msg: &'static str| -> CoreResult<()> {
        if let Some(decl) = manifest.get(key).and_then(serde_json::Value::as_u64)
            && decl != expected
        {
            return Err(CoreError::ArtifactVerify(msg));
        }
        Ok(())
    };
    check_u64(
        "actual_payload_bytes",
        verified_payload_bytes,
        "quant.manifest.json actual_payload_bytes mismatches verified payload.tvq size",
    )?;
    check_u64(
        "physical_layers",
        num_physical_layers as u64,
        "quant.manifest.json physical_layers mismatches decoded layer count",
    )?;
    check_u64(
        "effective_layers_3pass",
        spec.effective_layer_count(spec.num_passes) as u64,
        "quant.manifest.json effective_layers_3pass mismatches topology loop schedule",
    )?;
    check_u64(
        "active_experts",
        spec.n_routed_experts as u64,
        "quant.manifest.json active_experts mismatches topology n_routed_experts",
    )?;

    if payload_version >= 5 {
        check_u64(
            "actual_q4_slabs",
            block_summary.actual_q4_slabs as u64,
            "quant.manifest.json actual_q4_slabs mismatches physical v5 Q4 slab count",
        )?;
        check_u64(
            "actual_q2_slabs",
            block_summary.actual_q2_slabs as u64,
            "quant.manifest.json actual_q2_slabs mismatches physical v5 Q2 slab count",
        )?;
        check_u64(
            "actual_packed_bytes",
            block_summary.actual_packed_bytes as u64,
            "quant.manifest.json actual_packed_bytes mismatches physical v5 packed code bytes",
        )?;
        check_u64(
            "actual_scale_bytes",
            block_summary.actual_scale_bytes as u64,
            "quant.manifest.json actual_scale_bytes mismatches physical v5 FP16 scale bytes",
        )?;
        if let Some(decl_2b) = manifest
            .get("moe_expert_layers_2bpw")
            .and_then(serde_json::Value::as_u64)
            && (decl_2b != observed_q2_layers as u64
                || decl_2b.saturating_mul(2) != block_summary.actual_q2_slabs as u64)
        {
            return Err(CoreError::ArtifactVerify(
                "quant.manifest.json moe_expert_layers_2bpw conflicts with physical v5 Q2 slabs",
            ));
        }
        if let Some(decl_4b) = manifest
            .get("moe_expert_layers_4bpw")
            .and_then(serde_json::Value::as_u64)
            && (decl_4b != observed_q4_layers as u64
                || decl_4b.saturating_mul(2) != block_summary.actual_q4_slabs as u64)
        {
            return Err(CoreError::ArtifactVerify(
                "quant.manifest.json moe_expert_layers_4bpw conflicts with physical v5 Q4 slabs",
            ));
        }
        if let Some(decl_codec) = manifest
            .get("quant_codec")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && decl_codec != block_summary.actual_block_codec
        {
            return Err(CoreError::ArtifactVerify(
                "quant.manifest.json quant_codec mismatches physical v5 slab tags",
            ));
        }
    }
    if let Some(declared_codec) = manifest
        .get("actual_block_codec")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && declared_codec != block_summary.actual_block_codec
    {
        return Err(CoreError::ArtifactVerify(
            "quant.manifest.json actual_block_codec mismatches decoded payload block tags",
        ));
    }
    if let Some(declared_bits) = manifest
        .get("actual_avg_bits")
        .and_then(serde_json::Value::as_f64)
        && (!declared_bits.is_finite()
            || (declared_bits - block_summary.actual_avg_bits).abs() > 0.05)
    {
        return Err(CoreError::ArtifactVerify(
            "quant.manifest.json actual_avg_bits mismatches decoded payload blocks",
        ));
    }
    Ok(())
}

/// Constant-memory (`< 16 MiB` RAM) physical auditor for standalone `tv-tvqpack-inkling2/v1`
/// TVQPACK v5 packages (`18.81 GiB` Package A / Package B conflict detection, `D08`, `V05`).
pub fn inspect_and_verify_tvqpack_v5_package(
    dir: &Path,
    external_expected_manifest_sha256: Option<&str>,
    external_expected_payload_sha256: Option<&str>,
) -> CoreResult<Inkling2V5PackageAudit> {
    let manifest_path = dir.join("quant.manifest.json");
    let merkle_path = dir.join("merkle.mrkl");
    let payload_path = dir.join("payload.tvq");
    let tok_path = dir.join("tokenizer.json");

    let fp_manifest_before = stat_regular_file(
        &manifest_path,
        MAX_V5_SIDECAR_FILE_BYTES,
        "quant.manifest.json",
    )?;
    let fp_merkle_before =
        stat_regular_file(&merkle_path, MAX_V5_SIDECAR_FILE_BYTES, "merkle.mrkl")?;
    let fp_payload_path_before =
        stat_regular_file(&payload_path, MAX_V5_PAYLOAD_FILE_BYTES, "payload.tvq")?;

    let manifest_bytes = std::fs::read(&manifest_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", manifest_path.display())))?;
    let manifest_sha256 = sha256_hex(&manifest_bytes);
    if let Some(ext_m) = external_expected_manifest_sha256
        && (ext_m.trim().is_empty() || !manifest_sha256.eq_ignore_ascii_case(ext_m.trim()))
    {
        return Err(CoreError::ArtifactVerify(
            "quant.manifest.json SHA-256 mismatch vs external approved manifest digest",
        ));
    }
    let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("corrupted quant.manifest.json"))?;
    if manifest["schema"].as_str() != Some(INKLING2_FUSED_TVQPACK_SCHEMA) {
        return Err(CoreError::ArtifactCorrupted(
            "quant.manifest.json schema is not tv-tvqpack-inkling2/v1",
        ));
    }
    let expected_payload_sha = manifest["payload_sha256"]
        .as_str()
        .ok_or(CoreError::ArtifactCorrupted("missing payload_sha256"))?;
    if let Some(ext_p) = external_expected_payload_sha256
        && (ext_p.trim().is_empty() || !expected_payload_sha.eq_ignore_ascii_case(ext_p.trim()))
    {
        return Err(CoreError::ArtifactVerify(
            "payload_sha256 mismatch vs external approved payload digest",
        ));
    }
    let expected_merkle_root = manifest["merkle_root_sha256"]
        .as_str()
        .ok_or(CoreError::ArtifactCorrupted("missing merkle_root_sha256"))?;

    let expected_tok_sha = manifest
        .get("tokenizer_sha256")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"));
    let tokenizer_sha256 = if tok_path.exists() {
        let _ = stat_regular_file(&tok_path, MAX_V5_SIDECAR_FILE_BYTES, "tokenizer.json")?;
        let tb = std::fs::read(&tok_path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", tok_path.display())))?;
        let actual_tok_sha = sha256_hex(&tb);
        if let Some(exp_tok) = expected_tok_sha
            && !actual_tok_sha.eq_ignore_ascii_case(exp_tok)
        {
            return Err(CoreError::ArtifactVerify("tokenizer_sha256 mismatch"));
        }
        Some(actual_tok_sha)
    } else if expected_tok_sha.is_some() {
        return Err(CoreError::ArtifactVerify(
            "declared tokenizer.json is missing",
        ));
    } else {
        None
    };

    let mut payload_file = File::open(&payload_path)
        .map_err(|e| CoreError::IoError(format!("open {}: {e}", payload_path.display())))?;
    let fp_fd = stat_open_file(&payload_file)?;
    if fp_fd != fp_payload_path_before {
        return Err(CoreError::ArtifactVerify(
            "payload.tvq identity changed on open",
        ));
    }
    let file_len = fp_fd.len;
    let (actual_payload_sha, merkle_root_sha256, merkle_pages_16kib) =
        verify_open_payload_fd_and_rewind(
            &mut payload_file,
            file_len,
            expected_payload_sha,
            &merkle_path,
            expected_merkle_root,
        )?;

    let parsed = parse_v5_stream_inner(&mut payload_file, file_len, "", 256 * 1024 * 1024, false)?;
    let manifest_jev_sha = manifest
        .get("jev_head_sha256")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"));
    let embedded_jev_head_sha256 = if let Some(bundle) = parsed.bundle {
        let sha = bundle.content_sha256();
        if let Some(exp_head) = manifest_jev_sha
            && !exp_head.eq_ignore_ascii_case(&sha)
        {
            return Err(CoreError::ArtifactVerify(
                "embedded jev_head_sha256 mismatch",
            ));
        }
        JevMoRDecisionHead::from_head_bundle(&bundle)?.validate()?;
        if let Some(wb) = ZeroInitGatedWritebackModule::from_head_bundle(&bundle)? {
            wb.validate()?;
        }
        Some(sha)
    } else if manifest_jev_sha.is_some() || manifest["writeback_enabled"].as_bool() == Some(true) {
        return Err(CoreError::ArtifactVerify(
            "manifest claims JEV/writeback without HeadBundle",
        ));
    } else {
        None
    };

    if stat_open_file(&payload_file)? != fp_fd
        || stat_regular_file(
            &manifest_path,
            MAX_V5_SIDECAR_FILE_BYTES,
            "quant.manifest.json",
        )? != fp_manifest_before
        || stat_regular_file(&merkle_path, MAX_V5_SIDECAR_FILE_BYTES, "merkle.mrkl")?
            != fp_merkle_before
    {
        return Err(CoreError::ArtifactVerify(
            "TVQPACK files mutated concurrently",
        ));
    }

    let num_layers = parsed.layer_is_swa.len();
    verify_manifest_against_physical_summary(
        &manifest,
        &parsed.spec,
        5,
        file_len,
        num_layers,
        parsed.q4_layers,
        parsed.q2_layers,
        &parsed.block_summary,
    )?;

    let (eff_global, eff_swa) =
        crate::rocm_budget::count_effective_kv_slots(&parsed.spec, Some(&parsed.layer_is_swa))?;
    let global_physical_layers: Vec<usize> = parsed
        .layer_is_swa
        .iter()
        .enumerate()
        .filter_map(|(i, &swa)| (!swa).then_some(i))
        .collect();
    let bytes_per_slot_tok =
        (2 * parsed.spec.num_key_value_heads * parsed.spec.head_dim * 4) as u64;
    let kv_table = [4_096_u64, 32_768, 131_072, 524_288, 1_048_576]
        .into_iter()
        .map(|t| {
            (
                t,
                bytes_per_slot_tok
                    * (eff_swa * t.min(parsed.spec.sliding_window_size as u64) + eff_global * t),
            )
        })
        .collect();

    Ok(Inkling2V5PackageAudit {
        manifest_sha256,
        payload_sha256: actual_payload_sha,
        merkle_root_sha256,
        tokenizer_sha256,
        embedded_jev_head_sha256,
        payload_version: 5,
        actual_payload_bytes: file_len,
        merkle_pages_16kib,
        physical_layers: num_layers,
        effective_layers_3pass: parsed.spec.effective_layer_count(parsed.spec.num_passes),
        active_experts: parsed.spec.n_routed_experts,
        moe_expert_layers_4bpw: parsed.q4_layers,
        moe_expert_layers_2bpw: parsed.q2_layers,
        global_physical_layers,
        effective_global_slots: eff_global as usize,
        effective_swa_slots: eff_swa as usize,
        context_spec_tokens: parsed.spec.context_baseline_tokens,
        context_manifest_tokens: manifest["context_baseline_tokens"].as_u64().unwrap_or(0),
        block_summary: parsed.block_summary,
        kv_f32_bytes_b1_excluding_overheads: kv_table,
    })
}

#[allow(clippy::type_complexity)]
pub(crate) fn open_verify_and_decode_payload_single_fd(
    dir: &Path,
    manifest: &serde_json::Value,
    expected_payload_sha: &str,
    expected_merkle_root: &str,
    base_sha256: &str,
    host_budget_cap: u64,
) -> CoreResult<(
    Inkling2WorkingWeights,
    Option<HeadBundle>,
    String,
    usize,
    u32,
    usize,
    usize,
)> {
    let payload_path = dir.join("payload.tvq");
    let merkle_path = dir.join("merkle.mrkl");
    let fp_path = stat_regular_file(&payload_path, MAX_V5_PAYLOAD_FILE_BYTES, "payload.tvq")?;
    let mut payload_file = File::open(&payload_path)
        .map_err(|e| CoreError::IoError(format!("open {}: {e}", payload_path.display())))?;
    let fp_fd = stat_open_file(&payload_file)?;
    if fp_fd != fp_path {
        return Err(CoreError::ArtifactVerify(
            "payload.tvq identity changed on open",
        ));
    }
    let file_len = fp_fd.len;
    let (actual_sha, _, _) = verify_open_payload_fd_and_rewind(
        &mut payload_file,
        file_len,
        expected_payload_sha,
        &merkle_path,
        expected_merkle_root,
    )?;

    let mut hdr = [0_u8; 12];
    payload_file
        .read_exact(&mut hdr)
        .map_err(|_| CoreError::ArtifactCorrupted("truncated payload.tvq header"))?;
    if &hdr[..8] != INKLING2_FUSED_PAYLOAD_MAGIC {
        return Err(CoreError::ArtifactCorrupted(
            "invalid Inkling2 TVQPACK payload magic",
        ));
    }
    let ver = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    payload_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| CoreError::IoError(format!("rewind payload.tvq: {e}")))?;

    if ver != 5 {
        if file_len > host_budget_cap {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "open_verify_and_decode_payload_single_fd",
                "legacy payload.tvq exceeds host decode budget",
            ));
        }
        let mut raw = vec![0_u8; file_len as usize];
        payload_file
            .read_exact(&mut raw)
            .map_err(|e| CoreError::IoError(format!("read legacy payload.tvq: {e}")))?;
        let (w, b) = decode_inkling2_fused_payload(&raw, base_sha256)?;
        let summary = Inkling2PayloadBlockSummary::from_weights(&w);
        verify_manifest_against_physical_summary(
            manifest,
            &w.spec,
            ver,
            file_len,
            w.layers.len(),
            0,
            0,
            &summary,
        )?;
        return Ok((w, b, actual_sha, file_len as usize, ver, 0, 0));
    }

    let (weights, bundle, q4_layers, q2_layers) =
        decode_v5_from_open_reader(&mut payload_file, file_len, base_sha256, host_budget_cap)?;
    if stat_open_file(&payload_file)? != fp_fd {
        return Err(CoreError::ArtifactVerify(
            "payload.tvq mutated during decode",
        ));
    }
    let summary = Inkling2PayloadBlockSummary::from_weights(&weights);
    verify_manifest_against_physical_summary(
        manifest,
        &weights.spec,
        5,
        file_len,
        weights.layers.len(),
        q4_layers,
        q2_layers,
        &summary,
    )?;
    Ok((
        weights,
        bundle,
        actual_sha,
        file_len as usize,
        5,
        q4_layers,
        q2_layers,
    ))
}

pub(crate) fn decode_v5_from_open_reader<R: Read + Seek>(
    reader: R,
    file_len: u64,
    base_sha256: &str,
    host_budget_cap: u64,
) -> CoreResult<(Inkling2WorkingWeights, Option<HeadBundle>, usize, usize)> {
    let parsed = parse_v5_stream_inner(reader, file_len, base_sha256, host_budget_cap, true)?;
    let weights = parsed
        .weights
        .ok_or(CoreError::ArtifactCorrupted("missing decoded v5 weights"))?;
    Ok((weights, parsed.bundle, parsed.q4_layers, parsed.q2_layers))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::inkling2_fused_tvqpack::{Inkling2FusedRuntime, Inkling2FusionLineage};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let p = std::env::temp_dir().join(format!(
            "tv_v5_verify_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn export_compact_v5_fixture(dir: &Path) {
        let weights =
            Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 4, 2, 8, 32).unwrap();
        let lineage = Inkling2FusionLineage::with_abliteration(None);
        weights
            .export_to_tvqpack(dir, lineage.abliteration_patch_sha256.as_deref(), None)
            .unwrap();
    }

    fn clone_dir_files(src: &Path, dst: &Path) {
        std::fs::create_dir_all(dst).unwrap();
        for name in ["quant.manifest.json", "payload.tvq", "merkle.mrkl"] {
            std::fs::copy(src.join(name), dst.join(name)).unwrap();
        }
    }

    #[test]
    fn d08_single_fd_v5_verify_catches_1byte_corruption_merkle_tamper_trailing_garbage_and_pkg_b_conflict()
     {
        let root = tmp_dir("d08_matrix");
        let clean_dir = root.join("clean");
        export_compact_v5_fixture(&clean_dir);

        let audit = inspect_and_verify_tvqpack_v5_package(&clean_dir, None, None).unwrap();
        assert_eq!(audit.payload_version, 5);
        assert_eq!(audit.physical_layers, 6);
        assert_eq!(audit.effective_layers_3pass, 10);
        assert_eq!(audit.context_spec_tokens, 1_048_576);
        let audit_ext = inspect_and_verify_tvqpack_v5_package(
            &clean_dir,
            Some(&audit.manifest_sha256),
            Some(&audit.payload_sha256),
        )
        .unwrap();
        assert_eq!(audit_ext, audit);
        assert!(
            inspect_and_verify_tvqpack_v5_package(&clean_dir, Some(&"0".repeat(64)), None).is_err()
        );
        assert!(
            inspect_and_verify_tvqpack_v5_package(&clean_dir, None, Some(&"f".repeat(64))).is_err()
        );

        // 1-byte corruption inside payload.tvq -> fails closed.
        let corrupt_dir = root.join("corrupt_payload");
        clone_dir_files(&clean_dir, &corrupt_dir);
        let mut p_bytes = std::fs::read(corrupt_dir.join("payload.tvq")).unwrap();
        let mid_idx = p_bytes.len() / 2;
        p_bytes[mid_idx] ^= 0x5A;
        std::fs::write(corrupt_dir.join("payload.tvq"), &p_bytes).unwrap();
        assert!(inspect_and_verify_tvqpack_v5_package(&corrupt_dir, None, None).is_err());
        assert!(Inkling2FusedRuntime::open_tvqpack_dir(&corrupt_dir).is_err());

        // Tampered & missing merkle.mrkl -> fails closed.
        let bad_merkle_dir = root.join("bad_merkle");
        clone_dir_files(&clean_dir, &bad_merkle_dir);
        std::fs::write(
            bad_merkle_dir.join("merkle.mrkl"),
            format!("[\"{}\"]", "a".repeat(64)),
        )
        .unwrap();
        assert!(inspect_and_verify_tvqpack_v5_package(&bad_merkle_dir, None, None).is_err());
        assert!(Inkling2FusedRuntime::open_tvqpack_dir(&bad_merkle_dir).is_err());
        std::fs::remove_file(bad_merkle_dir.join("merkle.mrkl")).unwrap();
        assert!(inspect_and_verify_tvqpack_v5_package(&bad_merkle_dir, None, None).is_err());
        assert!(Inkling2FusedRuntime::open_tvqpack_dir(&bad_merkle_dir).is_err());

        // Trailing 1 garbage byte at EOF (even with updated hashes!) -> fails closed.
        let trailing_dir = root.join("trailing_byte");
        clone_dir_files(&clean_dir, &trailing_dir);
        let mut ext_payload = std::fs::read(trailing_dir.join("payload.tvq")).unwrap();
        ext_payload.push(0x99);
        std::fs::write(trailing_dir.join("payload.tvq"), &ext_payload).unwrap();
        let new_pages: Vec<String> = ext_payload
            .chunks(INKLING2_V5_MERKLE_PAGE_BYTES)
            .map(sha256_hex)
            .collect();
        let new_merkle_raw = serde_json::to_vec(&new_pages).unwrap();
        std::fs::write(trailing_dir.join("merkle.mrkl"), &new_merkle_raw).unwrap();
        let mut m_doc: serde_json::Value = serde_json::from_slice(
            &std::fs::read(trailing_dir.join("quant.manifest.json")).unwrap(),
        )
        .unwrap();
        m_doc["payload_sha256"] = serde_json::json!(sha256_hex(&ext_payload));
        m_doc["merkle_root_sha256"] = serde_json::json!(sha256_hex(&new_merkle_raw));
        m_doc["actual_payload_bytes"] = serde_json::json!(ext_payload.len());
        std::fs::write(
            trailing_dir.join("quant.manifest.json"),
            serde_json::to_vec_pretty(&m_doc).unwrap(),
        )
        .unwrap();
        assert!(inspect_and_verify_tvqpack_v5_package(&trailing_dir, None, None).is_err());
        assert!(Inkling2FusedRuntime::open_tvqpack_dir(&trailing_dir).is_err());

        // Package B (`local-m5max-v060`) metadata conflict: `moe_expert_layers_2bpw: 24` vs `actual_q2_slabs == 0`.
        let pkg_b_dir = root.join("pkg_b_conflict");
        clone_dir_files(&clean_dir, &pkg_b_dir);
        let mut b_doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(pkg_b_dir.join("quant.manifest.json")).unwrap())
                .unwrap();
        if let Some(obj) = b_doc.as_object_mut() {
            for k in [
                "actual_payload_bytes",
                "actual_q4_slabs",
                "actual_q2_slabs",
                "actual_packed_bytes",
                "actual_scale_bytes",
                "actual_block_codec",
                "moe_expert_layers_4bpw",
            ] {
                obj.remove(k);
            }
            obj.insert("moe_expert_layers_2bpw".to_string(), serde_json::json!(24));
        }
        std::fs::write(
            pkg_b_dir.join("quant.manifest.json"),
            serde_json::to_vec_pretty(&b_doc).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            inspect_and_verify_tvqpack_v5_package(&pkg_b_dir, None, None),
            Err(CoreError::ArtifactVerify(_))
        ));
        assert!(matches!(
            Inkling2FusedRuntime::open_tvqpack_dir(&pkg_b_dir),
            Err(CoreError::ArtifactVerify(_))
        ));

        let _ = std::fs::remove_dir_all(&root);
    }
}

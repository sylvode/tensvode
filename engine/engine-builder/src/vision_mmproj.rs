//! Multimodal VLM vision encoder and `mmproj` projector supporting OpenAI `image_url`
//! multipart messages, `Inkling 2 Mini / VarLoop` (`inkling2_vision`), and
//! `SenseNova-Loop-9B` (`qwen3_5_vision`).

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult};

pub const DEFAULT_MAX_IMAGE_PAYLOAD_BYTES: usize = 8 * 1024 * 1024;
pub const DEFAULT_MAX_IMAGE_DIM: usize = 2048;
const MAX_JSON_DEPTH: usize = 32;

/// Supported multimodal vision encoder architecture presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionEncoderPreset {
    Inkling2Vision,
    SenseNovaQwen35Vision,
}

/// Architecture hyperparameters for a vision encoder and `mmproj` projector.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionEncoderConfig {
    pub preset: VisionEncoderPreset,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub projection_hidden_dim: usize,
    pub text_hidden_size: usize,
    pub posemb_grid_size: usize,
    pub layer_norm_eps: f32,
    pub max_image_dim: usize,
}

impl VisionEncoderPreset {
    /// Returns the official hyperparameter configuration for this vision encoder preset.
    #[must_use]
    pub fn config(self) -> VisionEncoderConfig {
        match self {
            Self::Inkling2Vision => VisionEncoderConfig {
                preset: self,
                patch_size: 20,
                spatial_merge_size: 2,
                hidden_size: 1024,
                num_layers: 23,
                num_heads: 16,
                intermediate_size: 4096,
                projection_hidden_dim: 4096,
                text_hidden_size: 2304,
                posemb_grid_size: 32,
                layer_norm_eps: 1e-6,
                max_image_dim: DEFAULT_MAX_IMAGE_DIM,
            },
            Self::SenseNovaQwen35Vision => VisionEncoderConfig {
                preset: self,
                patch_size: 16,
                spatial_merge_size: 2,
                hidden_size: 1152,
                num_layers: 27,
                num_heads: 16,
                intermediate_size: 4304,
                projection_hidden_dim: 4608,
                text_hidden_size: 4096,
                posemb_grid_size: 24,
                layer_norm_eps: 1e-6,
                max_image_dim: DEFAULT_MAX_IMAGE_DIM,
            },
        }
    }
}

impl VisionEncoderConfig {
    #[must_use]
    pub const fn adapter_merge_size(&self) -> usize {
        self.spatial_merge_size
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.patch_size == 0
            || self.spatial_merge_size == 0
            || self.hidden_size == 0
            || self.num_layers == 0
            || self.num_heads == 0
            || self.intermediate_size == 0
            || self.projection_hidden_dim == 0
            || self.text_hidden_size == 0
            || self.posemb_grid_size == 0
            || self.max_image_dim == 0
        {
            return Err(CoreError::Config(
                "vision encoder dimensions must be non-zero",
            ));
        }
        if self.hidden_size % self.num_heads != 0 {
            return Err(CoreError::Config(
                "vision hidden_size must be divisible by num_heads",
            ));
        }
        Ok(())
    }
}

/// Decodes standard Base64 (ignoring ASCII whitespace) with a strict upper bound on output size.
pub fn decode_base64_bounded(input: &str, max_decoded_bytes: usize) -> CoreResult<Vec<u8>> {
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'))
        .collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if clean.len() % 4 != 0 {
        return Err(CoreError::InvalidLayout(
            "base64 length must be a multiple of 4",
        ));
    }
    let pad = if clean.ends_with(b"==") {
        2
    } else if clean.ends_with(b"=") {
        1
    } else {
        0
    };
    let expected = (clean.len() / 4) * 3 - pad;
    if expected > max_decoded_bytes {
        return Err(CoreError::ResourceExhausted(
            "decoded base64 payload exceeds maximum size",
        ));
    }
    let mut out = Vec::with_capacity(expected);
    for (idx, c) in clean.chunks_exact(4).enumerate() {
        let is_last = (idx + 1) * 4 == clean.len();
        let (v0, v1, p2, p3) = (b64_val(c[0])?, b64_val(c[1])?, c[2] == b'=', c[3] == b'=');
        if (p2 && !p3) || (p3 && !is_last) {
            return Err(CoreError::InvalidLayout("invalid base64 padding sequence"));
        }
        out.push((v0 << 2) | (v1 >> 4));
        if !p2 {
            let v2 = b64_val(c[2])?;
            out.push((v1 << 4) | (v2 >> 2));
            if !p3 {
                out.push((v2 << 6) | b64_val(c[3])?);
            }
        }
    }
    Ok(out)
}

fn b64_val(b: u8) -> CoreResult<u8> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'+' | b'-' => Ok(62),
        b'/' | b'_' => Ok(63),
        _ => Err(CoreError::InvalidLayout("invalid base64 character")),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImagePayloadFormat {
    DataUri { mime_type: String },
    RawRgbFrame,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedImagePart {
    pub format: ImagePayloadFormat,
    pub bytes: Vec<u8>,
    pub detail: Option<String>,
    pub width: Option<usize>,
    pub height: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MultimodalPart {
    Text(String),
    Image(ParsedImagePart),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedMultimodalMessage {
    pub parts: Vec<MultimodalPart>,
    pub text_segments: Vec<String>,
    pub images: Vec<ParsedImagePart>,
}

/// Parses an OpenAI Chat Completions multipart `content` JSON payload with default byte cap.
pub fn parse_openai_multipart_content(raw_json: &str) -> CoreResult<ParsedMultimodalMessage> {
    parse_openai_multipart_content_with_limit(raw_json, DEFAULT_MAX_IMAGE_PAYLOAD_BYTES)
}

/// Parses an OpenAI multipart `content` JSON string with an explicit decoded image byte limit.
pub fn parse_openai_multipart_content_with_limit(
    raw_json: &str,
    max_bytes: usize,
) -> CoreResult<ParsedMultimodalMessage> {
    let mut parser = MiniJsonParser {
        src: raw_json.as_bytes(),
        pos: 0,
    };
    let root = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.src.len() {
        return Err(CoreError::InvalidLayout("trailing bytes after JSON"));
    }
    let content = match root {
        JsonVal::Obj(mut m) => m
            .remove("content")
            .ok_or(CoreError::InvalidLayout("missing 'content'"))?,
        other => other,
    };
    let (mut parts, mut text_segments, mut images) = (Vec::new(), Vec::new(), Vec::new());
    match content {
        JsonVal::Str(s) => {
            text_segments.push(s.clone());
            parts.push(MultimodalPart::Text(s));
        }
        JsonVal::Arr(items) => {
            for item in items {
                let JsonVal::Obj(mut obj) = item else {
                    return Err(CoreError::InvalidLayout("item must be object"));
                };
                let Some(JsonVal::Str(kind)) = obj.remove("type") else {
                    return Err(CoreError::InvalidLayout("missing 'type'"));
                };
                match kind.as_str() {
                    "text" => {
                        let Some(JsonVal::Str(t)) = obj.remove("text") else {
                            return Err(CoreError::InvalidLayout("missing 'text'"));
                        };
                        text_segments.push(t.clone());
                        parts.push(MultimodalPart::Text(t));
                    }
                    "image_url" => {
                        let raw_img = obj
                            .remove("image_url")
                            .ok_or(CoreError::InvalidLayout("missing 'image_url'"))?;
                        let parsed = parse_image_url_value(raw_img, max_bytes)?;
                        images.push(parsed.clone());
                        parts.push(MultimodalPart::Image(parsed));
                    }
                    _ => return Err(CoreError::Unsupported("unsupported OpenAI multipart type")),
                }
            }
        }
        _ => return Err(CoreError::InvalidLayout("content must be string or array")),
    }
    Ok(ParsedMultimodalMessage {
        parts,
        text_segments,
        images,
    })
}

fn parse_image_url_value(val: JsonVal, max_bytes: usize) -> CoreResult<ParsedImagePart> {
    let (url, detail) = match val {
        JsonVal::Str(u) => (u, None),
        JsonVal::Obj(mut m) => {
            let Some(JsonVal::Str(u)) = m.remove("url") else {
                return Err(CoreError::InvalidLayout("missing 'url'"));
            };
            let d = match m.remove("detail") {
                Some(JsonVal::Str(s)) => Some(s),
                None | Some(JsonVal::Null) => None,
                _ => return Err(CoreError::InvalidLayout("'detail' must be string")),
            };
            (u, d)
        }
        _ => {
            return Err(CoreError::InvalidLayout(
                "image_url must be string or object",
            ));
        }
    };
    if let Some(rest) = url.strip_prefix("data:") {
        let (hdr, b64) = rest
            .split_once(',')
            .ok_or(CoreError::InvalidLayout("data URI missing comma"))?;
        let mime = hdr
            .strip_suffix(";base64")
            .ok_or(CoreError::InvalidLayout("data URI requires ;base64"))?;
        if !mime.starts_with("image/") {
            return Err(CoreError::InvalidLayout("data URI must be image/*"));
        }
        let bytes = decode_base64_bounded(b64, max_bytes)?;
        if bytes.is_empty() {
            return Err(CoreError::InvalidLayout("decoded image payload is empty"));
        }
        return Ok(ParsedImagePart {
            format: ImagePayloadFormat::DataUri {
                mime_type: mime.to_string(),
            },
            bytes,
            detail,
            width: None,
            height: None,
        });
    }
    if let Some(rest) = url.strip_prefix("raw:rgb;") {
        let (hdr, b64) = rest
            .split_once(',')
            .ok_or(CoreError::InvalidLayout("raw RGB URI missing comma"))?;
        let dims = hdr
            .strip_suffix(";base64")
            .ok_or(CoreError::InvalidLayout("raw RGB URI requires ;base64"))?;
        let (ws, hs) = dims
            .split_once('x')
            .ok_or(CoreError::InvalidLayout("raw RGB dims must be WxH"))?;
        let (w, h): (usize, usize) = (
            ws.parse()
                .map_err(|_| CoreError::InvalidLayout("bad width"))?,
            hs.parse()
                .map_err(|_| CoreError::InvalidLayout("bad height"))?,
        );
        if w == 0 || h == 0 || w > DEFAULT_MAX_IMAGE_DIM || h > DEFAULT_MAX_IMAGE_DIM {
            return Err(CoreError::ResourceExhausted(
                "raw RGB dimensions out of bounds",
            ));
        }
        let bytes = decode_base64_bounded(b64, max_bytes)?;
        let expected = w
            .checked_mul(h)
            .and_then(|v| v.checked_mul(3))
            .ok_or(CoreError::ResourceExhausted("size overflow"))?;
        if bytes.len() != expected {
            return Err(CoreError::InvalidLayout("raw RGB length != W*H*3"));
        }
        return Ok(ParsedImagePart {
            format: ImagePayloadFormat::RawRgbFrame,
            bytes,
            detail,
            width: Some(w),
            height: Some(h),
        });
    }
    Err(CoreError::Unsupported(
        "image_url must use data:image/...;base64, or raw:rgb;WxH;base64,",
    ))
}

enum JsonVal {
    Null,
    Bool,
    Num,
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}
struct MiniJsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl MiniJsonParser<'_> {
    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> CoreResult<JsonVal> {
        if depth > MAX_JSON_DEPTH {
            return Err(CoreError::ResourceExhausted("JSON nesting depth exceeded"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'{') => self.parse_object(depth + 1),
            Some(b't') if self.src[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(JsonVal::Bool)
            }
            Some(b'f') if self.src[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(JsonVal::Bool)
            }
            Some(b'n') if self.src[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(JsonVal::Null)
            }
            Some(b'-' | b'0'..=b'9') => {
                self.pos += 1;
                while matches!(
                    self.peek(),
                    Some(b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
                ) {
                    self.pos += 1;
                }
                Ok(JsonVal::Num)
            }
            _ => Err(CoreError::InvalidLayout("unexpected JSON token")),
        }
    }

    fn parse_string(&mut self) -> CoreResult<String> {
        if self.peek() != Some(b'"') {
            return Err(CoreError::InvalidLayout("expected JSON string"));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .src
                        .get(self.pos)
                        .copied()
                        .ok_or(CoreError::InvalidLayout("unterminated escape"))?;
                    self.pos += 1;
                    out.push(match esc {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        _ => return Err(CoreError::InvalidLayout("bad escape")),
                    });
                }
                _ if b < 0x80 => out.push(char::from(b)),
                _ => {
                    let start = self.pos - 1;
                    while self.pos < self.src.len() && (self.src[self.pos] & 0xC0) == 0x80 {
                        self.pos += 1;
                    }
                    out.push_str(
                        std::str::from_utf8(&self.src[start..self.pos])
                            .map_err(|_| CoreError::InvalidLayout("bad UTF-8"))?,
                    );
                }
            }
        }
        Err(CoreError::InvalidLayout("unterminated JSON string"))
    }

    fn parse_array(&mut self, depth: usize) -> CoreResult<JsonVal> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(CoreError::InvalidLayout("expected ',' or ']'")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> CoreResult<JsonVal> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(CoreError::InvalidLayout("expected ':'"));
            }
            self.pos += 1;
            map.insert(key, self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(CoreError::InvalidLayout("expected ',' or '}'")),
            }
        }
    }
}

/// RGB image buffer in interleaved `[H, W, 3]` layout.
#[derive(Clone, Debug, PartialEq)]
pub struct RgbImage {
    pub height: usize,
    pub width: usize,
    pub pixels: Vec<f32>,
}

impl RgbImage {
    pub fn from_f32(height: usize, width: usize, pixels: Vec<f32>) -> CoreResult<Self> {
        let expected = height
            .checked_mul(width)
            .and_then(|v| v.checked_mul(3))
            .ok_or(CoreError::ResourceExhausted("overflow"))?;
        if height == 0 || width == 0 || pixels.len() != expected {
            return Err(CoreError::InvalidLayout(
                "RGB image shape does not match H * W * 3",
            ));
        }
        if !pixels.iter().all(|v| v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "RGB image contains non-finite pixel values",
            ));
        }
        Ok(Self {
            height,
            width,
            pixels,
        })
    }

    pub fn from_rgb_u8(height: usize, width: usize, bytes: &[u8]) -> CoreResult<Self> {
        Self::from_f32(
            height,
            width,
            bytes.iter().map(|&b| f32::from(b) / 255.0).collect(),
        )
    }
}

/// Projected vision token embeddings ready for multimodal text-decoder splicing.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionEmbeddings {
    pub num_tokens: usize,
    pub hidden_size: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub data: Vec<f32>,
}

/// Linear projection supporting both full dense weights and compact factored weights.
#[derive(Clone, Debug)]
pub enum LinearOp {
    Dense {
        out_dim: usize,
        in_dim: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    },
    Factored {
        out_dim: usize,
        in_dim: usize,
        rank: usize,
        v: Vec<f32>,
        u: Vec<f32>,
        bias: Vec<f32>,
    },
}

impl LinearOp {
    fn deterministic_factored(out_dim: usize, in_dim: usize, rank: usize, seed: u64) -> Self {
        let r = rank.max(1);
        Self::Factored {
            out_dim,
            in_dim,
            rank: r,
            v: det_vec(r * in_dim, seed, 0.25 / (in_dim as f32).sqrt()),
            u: det_vec(
                out_dim * r,
                seed ^ 0x9e37_79b9_7f4a_7c15,
                0.25 / (r as f32).sqrt(),
            ),
            bias: det_vec(out_dim, seed ^ 0xbf58_476d_1ce4_e5b9, 0.01),
        }
    }

    fn apply(&self, x: &[f32], seq_len: usize) -> CoreResult<Vec<f32>> {
        match self {
            Self::Dense {
                out_dim,
                in_dim,
                weight,
                bias,
            } => {
                if x.len() != seq_len * in_dim
                    || weight.len() != out_dim * in_dim
                    || bias.len() != *out_dim
                {
                    return Err(CoreError::InvalidLayout("dense linear shape mismatch"));
                }
                Ok(matmul_t(x, weight, Some(bias), seq_len, *in_dim, *out_dim))
            }
            Self::Factored {
                out_dim,
                in_dim,
                rank,
                v,
                u,
                bias,
            } => {
                if x.len() != seq_len * in_dim {
                    return Err(CoreError::InvalidLayout("linear input shape mismatch"));
                }
                let mid = matmul_t(x, v, None, seq_len, *in_dim, *rank);
                Ok(matmul_t(&mid, u, Some(bias), seq_len, *rank, *out_dim))
            }
        }
    }
}

fn matmul_t(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    seq: usize,
    in_d: usize,
    out_d: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; seq * out_d];
    for t in 0..seq {
        let xr = &x[t * in_d..(t + 1) * in_d];
        let or = &mut out[t * out_d..(t + 1) * out_d];
        for o in 0..out_d {
            let wr = &w[o * in_d..(o + 1) * in_d];
            or[o] =
                bias.map_or(0.0, |bs| bs[o]) + xr.iter().zip(wr).map(|(a, c)| a * c).sum::<f32>();
        }
    }
    out
}

#[derive(Clone, Debug)]
struct VitBlock {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv: LinearOp,
    o_proj: LinearOp,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1: LinearOp,
    fc2: LinearOp,
}

/// Vision transformer + 2x2 spatial merger + 2-layer `mmproj` projector runtime.
#[derive(Clone, Debug)]
pub struct VisionMmprojRuntime {
    config: VisionEncoderConfig,
    patch_embed: LinearOp,
    pos_embed: Vec<f32>,
    blocks: Vec<VitBlock>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    proj_fc1: LinearOp,
    proj_fc2: LinearOp,
}

impl VisionMmprojRuntime {
    /// Builds a deterministic runtime executing the full preset depth and tensor dimensions.
    pub fn deterministic(preset: VisionEncoderPreset) -> CoreResult<Self> {
        let config = preset.config();
        config.validate()?;
        let (h, p, mg) = (
            config.hidden_size,
            config.patch_size,
            config.spatial_merge_size,
        );
        let seed = match preset {
            VisionEncoderPreset::Inkling2Vision => 0x1A2B_3C4D_5E6F_0001_u64,
            VisionEncoderPreset::SenseNovaQwen35Vision => 0x1A2B_3C4D_5E6F_0002_u64,
        };
        let blocks = (0..config.num_layers)
            .map(|l| {
                let ls = seed.wrapping_add((l as u64 + 1) * 0x9E37_79B9);
                VitBlock {
                    ln1_w: vec![1.0; h],
                    ln1_b: vec![0.0; h],
                    qkv: LinearOp::deterministic_factored(3 * h, h, 4, ls ^ 1),
                    o_proj: LinearOp::deterministic_factored(h, h, 4, ls ^ 2),
                    ln2_w: vec![1.0; h],
                    ln2_b: vec![0.0; h],
                    fc1: LinearOp::deterministic_factored(config.intermediate_size, h, 4, ls ^ 3),
                    fc2: LinearOp::deterministic_factored(h, config.intermediate_size, 4, ls ^ 4),
                }
            })
            .collect();
        Ok(Self {
            patch_embed: LinearOp::deterministic_factored(h, p * p * 3, 4, seed),
            pos_embed: det_vec(
                config.posemb_grid_size * config.posemb_grid_size * h,
                seed ^ 0x1111_2222,
                0.02,
            ),
            blocks,
            post_ln_w: vec![1.0; h],
            post_ln_b: vec![0.0; h],
            proj_fc1: LinearOp::deterministic_factored(
                config.projection_hidden_dim,
                mg * mg * h,
                4,
                seed ^ 0x5555_6666,
            ),
            proj_fc2: LinearOp::deterministic_factored(
                config.text_hidden_size,
                config.projection_hidden_dim,
                4,
                seed ^ 0x7777_8888,
            ),
            config,
        })
    }

    #[must_use]
    pub fn config(&self) -> &VisionEncoderConfig {
        &self.config
    }

    /// Encodes an `[H, W, 3]` RGB image into `[num_vision_tokens, text_hidden_size]` embeddings.
    pub fn encode_image(&self, image: &RgbImage) -> CoreResult<VisionEmbeddings> {
        let cfg = &self.config;
        if image.height == 0 || image.width == 0 {
            return Err(CoreError::InvalidLayout("image dims must be > 0"));
        }
        if image.height > cfg.max_image_dim || image.width > cfg.max_image_dim {
            return Err(CoreError::ResourceExhausted(
                "image dimensions exceed max_image_dim",
            ));
        }
        if image.height % cfg.patch_size != 0 || image.width % cfg.patch_size != 0 {
            return Err(CoreError::InvalidLayout(
                "image dims must be divisible by patch_size",
            ));
        }
        let (gh, gw, mg) = (
            image.height / cfg.patch_size,
            image.width / cfg.patch_size,
            cfg.spatial_merge_size,
        );
        if gh % mg != 0 || gw % mg != 0 {
            return Err(CoreError::InvalidLayout(
                "patch grid must be divisible by spatial_merge_size",
            ));
        }

        // 1. 2D patching: [H, W, 3] -> [gh * gw, patch_size * patch_size * 3]
        let (p, n_patches, pdim) = (cfg.patch_size, gh * gw, cfg.patch_size * cfg.patch_size * 3);
        let mut patches = vec![0.0_f32; n_patches * pdim];
        for py in 0..gh {
            for px in 0..gw {
                let dst = &mut patches[(py * gw + px) * pdim..(py * gw + px + 1) * pdim];
                let mut idx = 0_usize;
                for dy in 0..p {
                    let row = (py * p + dy) * image.width;
                    for dx in 0..p {
                        let base = (row + px * p + dx) * 3;
                        dst[idx..idx + 3].copy_from_slice(&image.pixels[base..base + 3]);
                        idx += 3;
                    }
                }
            }
        }

        // 2. Patch linear embedding + 2D bilinear position embedding interpolation
        let mut hidden = self.patch_embed.apply(&patches, n_patches)?;
        self.add_bilinear_posemb(&mut hidden, gh, gw);

        // 3. ViT transformer blocks (Pre-LN MHSA + Pre-LN GELU MLP)
        for blk in &self.blocks {
            let n1 = layer_norm(
                &hidden,
                n_patches,
                cfg.hidden_size,
                &blk.ln1_w,
                &blk.ln1_b,
                cfg.layer_norm_eps,
            );
            let qkv = blk.qkv.apply(&n1, n_patches)?;
            let attn_out = blk.o_proj.apply(
                &multi_head_self_attention(&qkv, n_patches, cfg.hidden_size, cfg.num_heads),
                n_patches,
            )?;
            for (h_val, a_val) in hidden.iter_mut().zip(&attn_out) {
                *h_val += *a_val;
            }
            let n2 = layer_norm(
                &hidden,
                n_patches,
                cfg.hidden_size,
                &blk.ln2_w,
                &blk.ln2_b,
                cfg.layer_norm_eps,
            );
            let mut ff = blk.fc1.apply(&n2, n_patches)?;
            for v in &mut ff {
                *v = gelu_tanh(*v);
            }
            let mlp_out = blk.fc2.apply(&ff, n_patches)?;
            for (h_val, m_val) in hidden.iter_mut().zip(&mlp_out) {
                *h_val += *m_val;
            }
        }
        let post = layer_norm(
            &hidden,
            n_patches,
            cfg.hidden_size,
            &self.post_ln_w,
            &self.post_ln_b,
            cfg.layer_norm_eps,
        );

        // 4. 2x2 spatial adapter_merge / spatial_merge concatenation -> [out_gh * out_gw, 4 * H]
        let (out_gh, out_gw) = (gh / mg, gw / mg);
        let (num_tokens, merge_dim) = (out_gh * out_gw, mg * mg * cfg.hidden_size);
        let mut merged = vec![0.0_f32; num_tokens * merge_dim];
        for oy in 0..out_gh {
            for ox in 0..out_gw {
                let dst =
                    &mut merged[(oy * out_gw + ox) * merge_dim..(oy * out_gw + ox + 1) * merge_dim];
                let mut off = 0_usize;
                for dy in 0..mg {
                    for dx in 0..mg {
                        let pi = (oy * mg + dy) * gw + (ox * mg + dx);
                        dst[off..off + cfg.hidden_size].copy_from_slice(
                            &post[pi * cfg.hidden_size..(pi + 1) * cfg.hidden_size],
                        );
                        off += cfg.hidden_size;
                    }
                }
            }
        }

        // 5. 2-layer MLP projector -> [num_tokens, text_hidden_size]
        let mut proj_h = self.proj_fc1.apply(&merged, num_tokens)?;
        for v in &mut proj_h {
            *v = gelu_tanh(*v);
        }
        let data = self.proj_fc2.apply(&proj_h, num_tokens)?;
        if !data.iter().all(|v| v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "vision projector produced non-finite output",
            ));
        }
        Ok(VisionEmbeddings {
            num_tokens,
            hidden_size: cfg.text_hidden_size,
            grid_h: out_gh,
            grid_w: out_gw,
            data,
        })
    }

    fn add_bilinear_posemb(&self, hidden: &mut [f32], gh: usize, gw: usize) {
        let (g, h) = (self.config.posemb_grid_size, self.config.hidden_size);
        for py in 0..gh {
            let sy = if gh <= 1 {
                0.0
            } else {
                (py as f32) * ((g - 1) as f32) / ((gh - 1) as f32)
            };
            let (y0, y1, wy) = (
                (sy.floor() as usize).min(g - 1),
                (sy.floor() as usize + 1).min(g - 1),
                sy - sy.floor(),
            );
            for px in 0..gw {
                let sx = if gw <= 1 {
                    0.0
                } else {
                    (px as f32) * ((g - 1) as f32) / ((gw - 1) as f32)
                };
                let (x0, x1, wx) = (
                    (sx.floor() as usize).min(g - 1),
                    (sx.floor() as usize + 1).min(g - 1),
                    sx - sx.floor(),
                );
                let (w00, w01, w10, w11) = (
                    (1.0 - wy) * (1.0 - wx),
                    (1.0 - wy) * wx,
                    wy * (1.0 - wx),
                    wy * wx,
                );
                let (p00, p01) = (
                    &self.pos_embed[(y0 * g + x0) * h..],
                    &self.pos_embed[(y0 * g + x1) * h..],
                );
                let (p10, p11) = (
                    &self.pos_embed[(y1 * g + x0) * h..],
                    &self.pos_embed[(y1 * g + x1) * h..],
                );
                let dst = &mut hidden[(py * gw + px) * h..(py * gw + px + 1) * h];
                for d in 0..h {
                    dst[d] += w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
                }
            }
        }
    }
}

/// Replaces the image placeholder token at `image_token_pos` inside `text_embeds` with `vision_embeds`.
pub fn splice_vision_embeddings(
    text_embeds: &[f32],
    vision_embeds: &VisionEmbeddings,
    image_token_pos: usize,
) -> CoreResult<Vec<f32>> {
    let h = vision_embeds.hidden_size;
    if h == 0 || text_embeds.len() % h != 0 {
        return Err(CoreError::InvalidLayout("text_embeds length mismatch"));
    }
    if vision_embeds.data.len() != vision_embeds.num_tokens * h {
        return Err(CoreError::InvalidLayout("vision_embeds mismatch"));
    }
    if image_token_pos >= text_embeds.len() / h {
        return Err(CoreError::InvalidLayout("image_token_pos out of range"));
    }
    let mut out = Vec::with_capacity(text_embeds.len() - h + vision_embeds.data.len());
    out.extend_from_slice(&text_embeds[..image_token_pos * h]);
    out.extend_from_slice(&vision_embeds.data);
    out.extend_from_slice(&text_embeds[(image_token_pos + 1) * h..]);
    Ok(out)
}

fn layer_norm(
    x: &[f32],
    seq_len: usize,
    hidden: usize,
    w: &[f32],
    b: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; seq_len * hidden];
    for t in 0..seq_len {
        let row = &x[t * hidden..(t + 1) * hidden];
        let mean = row.iter().copied().sum::<f32>() / hidden as f32;
        let inv = 1.0
            / (row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / hidden as f32 + eps)
                .sqrt();
        let dst = &mut out[t * hidden..(t + 1) * hidden];
        for d in 0..hidden {
            dst[d] = (row[d] - mean) * inv * w[d] + b[d];
        }
    }
    out
}

fn multi_head_self_attention(
    qkv: &[f32],
    seq_len: usize,
    hidden: usize,
    num_heads: usize,
) -> Vec<f32> {
    let (hd, scale) = (
        hidden / num_heads,
        1.0 / ((hidden / num_heads) as f32).sqrt(),
    );
    let (mut out, mut scores) = (vec![0.0_f32; seq_len * hidden], vec![0.0_f32; seq_len]);
    for h in 0..num_heads {
        let ho = h * hd;
        for i in 0..seq_len {
            let q = &qkv[i * 3 * hidden + ho..i * 3 * hidden + ho + hd];
            let mut max_s = f32::NEG_INFINITY;
            for (j, slot) in scores.iter_mut().enumerate() {
                let k = &qkv[j * 3 * hidden + hidden + ho..j * 3 * hidden + hidden + ho + hd];
                let s = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                *slot = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0_f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_exp += *s;
            }
            let inv_sum = 1.0 / sum_exp.max(1e-30);
            let dst = &mut out[i * hidden + ho..i * hidden + ho + hd];
            for (j, &w) in scores.iter().enumerate() {
                let prob = w * inv_sum;
                let v =
                    &qkv[j * 3 * hidden + 2 * hidden + ho..j * 3 * hidden + 2 * hidden + ho + hd];
                for d in 0..hd {
                    dst[d] += prob * v[d];
                }
            }
        }
    }
    out
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((((state >> 32) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0) * scale
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn encode_b64(data: &[u8]) -> String {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for c in data.chunks(3) {
            let (b0, b1, b2) = (c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0));
            out.push(char::from(T[(b0 >> 2) as usize]));
            out.push(char::from(T[(((b0 & 3) << 4) | (b1 >> 4)) as usize]));
            out.push(if c.len() > 1 {
                char::from(T[(((b1 & 15) << 2) | (b2 >> 6)) as usize])
            } else {
                '='
            });
            out.push(if c.len() > 2 {
                char::from(T[(b2 & 63) as usize])
            } else {
                '='
            });
        }
        out
    }

    fn gradient_rgb(h: usize, w: usize) -> RgbImage {
        let mut px = Vec::with_capacity(h * w * 3);
        for y in 0..h {
            for x in 0..w {
                px.extend_from_slice(&[
                    (y as f32 + 0.5) / h as f32,
                    (x as f32 + 0.5) / w as f32,
                    ((y + x) % 16) as f32 / 15.0,
                ]);
            }
        }
        RgbImage::from_f32(h, w, px).unwrap()
    }

    #[test]
    fn base64_and_openai_multipart_text_and_image_url_parsing() {
        let png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3, 4];
        let rgb = vec![10_u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let payload = format!(
            r#"{{"role":"user","content":[{{"type":"text","text":"Describe:"}},{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{}","detail":"high"}}}},{{"type":"image_url","image_url":{{"url":"raw:rgb;2x2;base64,{}"}}}},{{"type":"text","text":"Done."}}]}}"#,
            encode_b64(&png),
            encode_b64(&rgb)
        );
        let parsed = parse_openai_multipart_content(&payload).unwrap();
        assert_eq!((parsed.parts.len(), parsed.images.len()), (4, 2));
        assert_eq!(parsed.text_segments, vec!["Describe:", "Done."]);
        assert_eq!(
            parsed.images[0].format,
            ImagePayloadFormat::DataUri {
                mime_type: "image/png".to_string()
            }
        );
        assert_eq!(
            (
                parsed.images[0].bytes.as_slice(),
                parsed.images[0].detail.as_deref()
            ),
            (png.as_slice(), Some("high"))
        );
        assert_eq!(parsed.images[1].format, ImagePayloadFormat::RawRgbFrame);
        assert_eq!(
            (
                parsed.images[1].width,
                parsed.images[1].height,
                parsed.images[1].bytes.as_slice()
            ),
            (Some(2), Some(2), rgb.as_slice())
        );
    }

    #[test]
    fn inkling2_vision_40x40_and_80x80_patch_merge_and_projection() {
        let rt = VisionMmprojRuntime::deterministic(VisionEncoderPreset::Inkling2Vision).unwrap();
        let cfg = rt.config();
        assert_eq!(
            (
                cfg.patch_size,
                cfg.adapter_merge_size(),
                cfg.hidden_size,
                cfg.num_layers
            ),
            (20, 2, 1024, 23)
        );
        assert_eq!(
            (
                cfg.num_heads,
                cfg.projection_hidden_dim,
                cfg.text_hidden_size,
                cfg.posemb_grid_size
            ),
            (16, 4096, 2304, 32)
        );
        let emb40 = rt.encode_image(&gradient_rgb(40, 40)).unwrap();
        assert_eq!(
            (emb40.num_tokens, emb40.hidden_size, emb40.data.len()),
            (1, 2304, 2304)
        );
        assert!(
            emb40.data.iter().all(|v| v.is_finite()) && emb40.data.iter().any(|&v| v.abs() > 1e-6)
        );
        let emb80 = rt.encode_image(&gradient_rgb(80, 80)).unwrap();
        assert_eq!(
            (emb80.num_tokens, emb80.hidden_size, emb80.data.len()),
            (4, 2304, 4 * 2304)
        );
        assert!(emb80.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn sensenova_qwen35_vision_32x32_and_64x64_patch_merge_and_projection() {
        let rt =
            VisionMmprojRuntime::deterministic(VisionEncoderPreset::SenseNovaQwen35Vision).unwrap();
        let cfg = rt.config();
        assert_eq!(
            (
                cfg.patch_size,
                cfg.spatial_merge_size,
                cfg.hidden_size,
                cfg.num_layers
            ),
            (16, 2, 1152, 27)
        );
        assert_eq!(
            (cfg.num_heads, cfg.intermediate_size, cfg.text_hidden_size),
            (16, 4304, 4096)
        );
        let emb32 = rt.encode_image(&gradient_rgb(32, 32)).unwrap();
        assert_eq!(
            (emb32.num_tokens, emb32.hidden_size, emb32.data.len()),
            (1, 4096, 4096)
        );
        assert!(emb32.data.iter().all(|v| v.is_finite()));
        let emb64 = rt.encode_image(&gradient_rgb(64, 64)).unwrap();
        assert_eq!(
            (emb64.num_tokens, emb64.hidden_size, emb64.data.len()),
            (4, 4096, 4 * 4096)
        );
        assert!(emb64.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn multimodal_embedding_splicing_replaces_image_placeholder() {
        let h = 4_usize;
        let text: Vec<f32> = (0..5 * h).map(|i| i as f32).collect();
        let vision = VisionEmbeddings {
            num_tokens: 2,
            hidden_size: h,
            grid_h: 1,
            grid_w: 2,
            data: vec![100.0, 101.0, 102.0, 103.0, 200.0, 201.0, 202.0, 203.0],
        };
        let spliced = splice_vision_embeddings(&text, &vision, 2).unwrap();
        assert_eq!(spliced.len(), (5 - 1 + 2) * h);
        assert_eq!(
            (
                &spliced[0..2 * h],
                &spliced[2 * h..4 * h],
                &spliced[4 * h..6 * h]
            ),
            (&text[0..2 * h], &vision.data[..], &text[3 * h..5 * h])
        );
        assert!(splice_vision_embeddings(&text, &vision, 5).is_err());
    }

    #[test]
    fn invalid_and_oversized_images_are_rejected() {
        let over_json = format!(
            r#"[{{"type":"image_url","image_url":{{"url":"data:image/jpeg;base64,{}"}}}}]"#,
            encode_b64(&[0xAB_u8; 64])
        );
        assert!(matches!(
            parse_openai_multipart_content_with_limit(&over_json, 32),
            Err(CoreError::ResourceExhausted(_))
        ));
        assert!(decode_base64_bounded("!!!!", 64).is_err());
        assert!(
            parse_openai_multipart_content(
                r#"[{"type":"image_url","image_url":{"url":"data:text/plain;base64,SGVsbG8="}}]"#
            )
            .is_err()
        );
        let rt = VisionMmprojRuntime::deterministic(VisionEncoderPreset::Inkling2Vision).unwrap();
        assert!(rt.encode_image(&gradient_rgb(30, 40)).is_err());
        assert!(rt.encode_image(&gradient_rgb(20, 20)).is_err());
        assert!(RgbImage::from_f32(2, 2, vec![f32::NAN; 12]).is_err());
    }
}

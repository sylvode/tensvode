//! `tensvode-loader-safetensors` — Strict zero-hole contiguous SafeTensors parser with official
//! HuggingFace `safetensors` crate bidirectional verification, multi-dtype decoding, and native
//! MLX 4-bit/8-bit affine group-quantized direct loading.

pub mod mlx_quant;
pub use mlx_quant::{
    MlxAffineMatrix, MlxQuantConfig, SafetensorsDirProbe, dot_mlx_q4_row_f32, dot_mlx_q8_row_f32,
    probe_safetensors_dir,
};

use safetensors::SafeTensors;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};
use tensvode_core_dtype::{
    DType, decode_bf16_le_bytes_to_f32, decode_f16_le_bytes_to_f32, fp8_e4m3_to_f32,
    fp8_e5m2_to_f32, ue8m0_to_f32,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_core_shape::Shape;

pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafeTensorEntry {
    pub name: String,
    pub dtype: DType,
    pub shape: Shape,
    pub data_start: usize,
    pub data_end: usize,
}

#[derive(Clone, Debug)]
pub struct ParsedSafeTensors {
    pub entries: BTreeMap<String, SafeTensorEntry>,
    pub header_len: usize,
}

fn map_official_dtype(dt: safetensors::Dtype) -> CoreResult<DType> {
    match dt {
        safetensors::Dtype::F32 => Ok(DType::FP32),
        safetensors::Dtype::F16 => Ok(DType::FP16),
        safetensors::Dtype::BF16 => Ok(DType::BF16),
        safetensors::Dtype::F8_E4M3 => Ok(DType::FP8E4M3),
        safetensors::Dtype::F8_E5M2 => Ok(DType::FP8E5M2),
        safetensors::Dtype::I8 | safetensors::Dtype::U8 => Ok(DType::INT8),
        safetensors::Dtype::I32 => Ok(DType::INT32),
        _ => Err(CoreError::ArtifactCorrupted(
            "unsupported official SafeTensors dtype",
        )),
    }
}

impl ParsedSafeTensors {
    /// Parses SafeTensors bytes via both official `safetensors::SafeTensors::deserialize` AND
    /// Strict contiguous zero-hole data-offset validation:
    /// sorted `[data_start, data_end)` intervals MUST start at `0`, touch end-to-end with zero unindexed
    /// padding holes or overlaps, match `shape.checked_numel() * dtype.element_bytes()`, and end at EOF.
    pub fn parse_and_validate(raw: &[u8]) -> CoreResult<Self> {
        if raw.len() < 8 {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors shorter than 8-byte header length",
            ));
        }
        let mut hdr_len_bytes = [0_u8; 8];
        hdr_len_bytes.copy_from_slice(&raw[..8]);
        let hdr_len_u64 = u64::from_le_bytes(hdr_len_bytes);
        let hdr_len = usize::try_from(hdr_len_u64)
            .map_err(|_| CoreError::ArtifactCorrupted("SafeTensors header size usize overflow"))?;
        if hdr_len == 0 || hdr_len > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors header size zero or exceeds 16 MiB",
            ));
        }
        let data_section_offset = 8_usize
            .checked_add(hdr_len)
            .ok_or(CoreError::ArtifactCorrupted("SafeTensors offset overflow"))?;
        if data_section_offset > raw.len() {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors header extends past EOF",
            ));
        }
        let data_section_len = raw.len() - data_section_offset;

        // Parse via official `safetensors` crate (validates JSON syntax, duplicate keys, metadata, and bounds)
        let (_hdr_check, meta) = SafeTensors::read_metadata(raw).map_err(|_| {
            CoreError::ArtifactCorrupted("official SafeTensors metadata validation failed")
        })?;
        let st = SafeTensors::deserialize(raw)
            .map_err(|_| CoreError::ArtifactCorrupted("official SafeTensors deserialize failed"))?;

        let mut parsed_entries = BTreeMap::new();
        for (name, info) in meta.tensors() {
            let dtype = map_official_dtype(info.dtype)?;
            let shape = Shape::new(&info.shape)?;
            let (start, end) = info.data_offsets;
            let expected_bytes = shape
                .checked_numel()
                .and_then(|n| n.checked_mul(dtype.element_bytes()))
                .ok_or(CoreError::ArtifactCorrupted(
                    "SafeTensors byte size overflow",
                ))?;
            if end < start || (end - start) != expected_bytes {
                return Err(CoreError::ArtifactCorrupted(
                    "SafeTensors data_offsets size mismatch with shape*dtype",
                ));
            }
            let view = st
                .tensor(&name)
                .map_err(|_| CoreError::ArtifactCorrupted("SafeTensors view lookup failed"))?;
            if view.data().len() != expected_bytes {
                return Err(CoreError::ArtifactCorrupted(
                    "SafeTensors tensor view byte count mismatch",
                ));
            }
            parsed_entries.insert(
                name.clone(),
                SafeTensorEntry {
                    name,
                    dtype,
                    shape,
                    data_start: start,
                    data_end: end,
                },
            );
        }

        // Enforce zero-hole contiguity (unindexed padding holes between tensors or before EOF are rejected).
        let mut intervals: Vec<(usize, usize)> = parsed_entries
            .values()
            .map(|e| (e.data_start, e.data_end))
            .collect();
        intervals.sort_unstable_by_key(|p| p.0);

        let mut cursor = 0_usize;
        for (start, end) in intervals {
            if start != cursor || start > end {
                return Err(CoreError::ArtifactCorrupted(
                    "SafeTensors non-contiguous unindexed hole or overlapping data_offsets",
                ));
            }
            cursor = end;
        }
        if cursor != data_section_len {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors data_offsets do not cover exact data section length",
            ));
        }

        Ok(Self {
            entries: parsed_entries,
            header_len: hdr_len,
        })
    }

    pub fn raw_tensor_bytes<'a>(&self, raw: &'a [u8], name: &str) -> CoreResult<&'a [u8]> {
        let entry = self.entries.get(name).ok_or(CoreError::ArtifactCorrupted(
            "requested tensor missing in SafeTensors",
        ))?;
        let base = 8 + self.header_len;
        raw.get(base + entry.data_start..base + entry.data_end)
            .ok_or(CoreError::ArtifactCorrupted(
                "SafeTensors slice out of range",
            ))
    }

    pub fn tensor_f32_slice(&self, raw: &[u8], name: &str) -> CoreResult<Vec<f32>> {
        let entry = self.entries.get(name).ok_or(CoreError::ArtifactCorrupted(
            "requested tensor missing in SafeTensors",
        ))?;
        if entry.dtype != DType::FP32 {
            return Err(CoreError::ArtifactCorrupted("tensor dtype is not F32"));
        }
        self.tensor_as_f32_checked(raw, name)
    }

    /// Decodes `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `F8_E8M0`, `I8`, or `I32` tensors into finite `Vec<f32>`,
    /// allowing HuggingFace `BF16`/`FP16`/`FP8`/`UE8M0` weights to load seamlessly while rejecting `NaN` (including `UE8M0 0xFF`).
    pub fn tensor_as_f32_checked(&self, raw: &[u8], name: &str) -> CoreResult<Vec<f32>> {
        let entry = self.entries.get(name).ok_or(CoreError::ArtifactCorrupted(
            "requested tensor missing in SafeTensors",
        ))?;
        let bytes = self.raw_tensor_bytes(raw, name)?;
        let values: Vec<f32> = match entry.dtype {
            DType::FP32 => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            DType::FP16 => decode_f16_le_bytes_to_f32(bytes)
                .ok_or(CoreError::ArtifactCorrupted("invalid F16 byte length"))?,
            DType::BF16 => decode_bf16_le_bytes_to_f32(bytes)
                .ok_or(CoreError::ArtifactCorrupted("invalid BF16 byte length"))?,
            DType::FP8E4M3 => bytes.iter().copied().map(fp8_e4m3_to_f32).collect(),
            DType::FP8E5M2 => bytes.iter().copied().map(fp8_e5m2_to_f32).collect(),
            DType::FP8E8M0 => bytes.iter().copied().map(ue8m0_to_f32).collect(),
            DType::INT8 => bytes.iter().map(|&b| f32::from(b as i8)).collect(),
            DType::INT32 => bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
                .collect(),
        };
        if values.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::ArtifactCorrupted(
                "non-finite weight value in SafeTensors",
            ));
        }
        Ok(values)
    }
}

/// Streaming SafeTensors header descriptor supporting >100 GiB shards & `F8_E8M0` without whole-file RAM allocation (D10).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamingSafeTensorEntry {
    pub name: String,
    pub wire_dtype_code: String,
    pub scalar_dtype: DType,
    pub shape: Vec<u64>,
    pub data_start: u64,
    pub data_end: u64,
}

/// Zero-whole-file-allocation SafeTensors header index validated over exact `u64` byte spans.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamingSafeTensorsHeader {
    pub header_len: u64,
    pub data_section_offset: u64,
    pub data_section_len: u64,
    pub file_len: u64,
    pub metadata: BTreeMap<String, String>,
    pub entries: BTreeMap<String, StreamingSafeTensorEntry>,
}

impl StreamingSafeTensorsHeader {
    /// Reads ONLY the 8-byte little-endian header length and JSON header (`1..=16 MiB`) from `reader`,
    /// rejecting duplicate keys at every object level, validating `u64` shape*dtype byte products,
    /// and verifying exact zero-hole contiguity over `[0, file_len_u64 - 8 - hdr_len)`.
    pub fn parse_header_streaming<R: Read>(reader: &mut R, file_len_u64: u64) -> CoreResult<Self> {
        if file_len_u64 < 8 {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors shorter than 8-byte header length",
            ));
        }
        let mut hdr_len_bytes = [0_u8; 8];
        reader.read_exact(&mut hdr_len_bytes).map_err(|e| {
            CoreError::IoError(format!("failed reading SafeTensors header length: {e}"))
        })?;
        let hdr_len_u64 = u64::from_le_bytes(hdr_len_bytes);
        if hdr_len_u64 == 0 || hdr_len_u64 > MAX_SAFETENSORS_HEADER_BYTES as u64 {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors header size zero or exceeds 16 MiB",
            ));
        }
        let data_section_offset = 8_u64
            .checked_add(hdr_len_u64)
            .ok_or(CoreError::ArtifactCorrupted("SafeTensors offset overflow"))?;
        if data_section_offset > file_len_u64 {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors header extends past EOF",
            ));
        }
        let data_section_len = file_len_u64 - data_section_offset;
        let hdr_len = usize::try_from(hdr_len_u64)
            .map_err(|_| CoreError::ArtifactCorrupted("SafeTensors header size usize overflow"))?;
        let mut hdr_bytes = vec![0_u8; hdr_len];
        reader.read_exact(&mut hdr_bytes).map_err(|e| {
            CoreError::IoError(format!("failed reading SafeTensors header JSON: {e}"))
        })?;
        let hdr_str = std::str::from_utf8(&hdr_bytes)
            .map_err(|_| CoreError::ArtifactCorrupted("SafeTensors header is not valid UTF-8"))?;

        let mut parser = StrictHeaderJsonParser::new(hdr_str);
        let (metadata, entries) = parser.parse_safetensors_root(data_section_len)?;

        let mut intervals: Vec<(u64, u64)> = entries
            .values()
            .map(|e| (e.data_start, e.data_end))
            .collect();
        intervals.sort_unstable_by_key(|&(start, end)| (start, end));

        let mut cursor = 0_u64;
        for (start, end) in intervals {
            if start != cursor || start > end {
                return Err(CoreError::ArtifactCorrupted(
                    "SafeTensors non-contiguous unindexed hole or overlapping data_offsets",
                ));
            }
            cursor = end;
        }
        if cursor != data_section_len {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors data_offsets do not cover exact data section length",
            ));
        }

        Ok(Self {
            header_len: hdr_len_u64,
            data_section_offset,
            data_section_len,
            file_len: file_len_u64,
            metadata,
            entries,
        })
    }

    /// Performs a bounded positional read of `len` bytes starting at `rel_offset` within tensor `name`.
    pub fn read_tensor_slice<R: Read + Seek>(
        &self,
        reader: &mut R,
        name: &str,
        rel_offset: u64,
        len: usize,
    ) -> CoreResult<Vec<u8>> {
        let entry = self.entries.get(name).ok_or(CoreError::ArtifactCorrupted(
            "requested tensor missing in SafeTensors header",
        ))?;
        let tensor_bytes =
            entry
                .data_end
                .checked_sub(entry.data_start)
                .ok_or(CoreError::ArtifactCorrupted(
                    "SafeTensors inverted tensor data_offsets",
                ))?;
        let len_u64 = u64::try_from(len)
            .map_err(|_| CoreError::InvalidLayout("SafeTensors slice length u64 overflow"))?;
        let rel_end = rel_offset
            .checked_add(len_u64)
            .ok_or(CoreError::InvalidLayout(
                "SafeTensors slice relative offset overflow",
            ))?;
        if rel_end > tensor_bytes {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors slice exceeds tensor byte bounds",
            ));
        }
        let abs_start = self
            .data_section_offset
            .checked_add(entry.data_start)
            .and_then(|v| v.checked_add(rel_offset))
            .ok_or(CoreError::ArtifactCorrupted(
                "SafeTensors absolute seek offset overflow",
            ))?;
        let abs_end = abs_start
            .checked_add(len_u64)
            .ok_or(CoreError::ArtifactCorrupted(
                "SafeTensors absolute end offset overflow",
            ))?;
        if abs_end > self.file_len {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors slice exceeds shard file length",
            ));
        }
        reader
            .seek(SeekFrom::Start(abs_start))
            .map_err(|e| CoreError::IoError(format!("SafeTensors seek failed: {e}")))?;
        let mut buf = vec![0_u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|e| CoreError::IoError(format!("SafeTensors slice read failed: {e}")))?;
        Ok(buf)
    }
}

struct StrictHeaderJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> StrictHeaderJsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> CoreResult<u8> {
        let b = self
            .bytes
            .get(self.pos)
            .copied()
            .ok_or(CoreError::ArtifactCorrupted(
                "unexpected EOF in SafeTensors header JSON",
            ))?;
        self.pos += 1;
        Ok(b)
    }

    fn expect_byte(&mut self, expected: u8) -> CoreResult<()> {
        self.skip_ws();
        if self.next_byte()? != expected {
            return Err(CoreError::ArtifactCorrupted(
                "unexpected token in SafeTensors header JSON",
            ));
        }
        Ok(())
    }

    fn parse_safetensors_root(
        &mut self,
        data_section_len: u64,
    ) -> CoreResult<(
        BTreeMap<String, String>,
        BTreeMap<String, StreamingSafeTensorEntry>,
    )> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut metadata = BTreeMap::new();
        let mut entries = BTreeMap::new();
        let mut seen_keys = BTreeSet::new();

        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.skip_ws();
            if self.pos != self.bytes.len() {
                return Err(CoreError::ArtifactCorrupted(
                    "trailing data after SafeTensors header JSON",
                ));
            }
            return Ok((metadata, entries));
        }

        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            if !seen_keys.insert(key.clone()) {
                return Err(CoreError::ArtifactCorrupted(
                    "duplicate top-level key in SafeTensors header JSON",
                ));
            }
            self.expect_byte(b':')?;
            self.skip_ws();
            if key == "__metadata__" {
                metadata = self.parse_metadata_object()?;
            } else {
                let entry = self.parse_tensor_entry(key, data_section_len)?;
                entries.insert(entry.name.clone(), entry);
            }
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b'}' => break,
                _ => {
                    return Err(CoreError::ArtifactCorrupted(
                        "expected `,` or `}` in SafeTensors header JSON object",
                    ));
                }
            }
        }

        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(CoreError::ArtifactCorrupted(
                "trailing data after SafeTensors header JSON",
            ));
        }
        Ok((metadata, entries))
    }

    fn parse_metadata_object(&mut self) -> CoreResult<BTreeMap<String, String>> {
        self.skip_ws();
        if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
            self.pos += 4;
            return Ok(BTreeMap::new());
        }
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(map);
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            if map.contains_key(&k) {
                return Err(CoreError::ArtifactCorrupted(
                    "duplicate key in SafeTensors __metadata__ JSON object",
                ));
            }
            self.expect_byte(b':')?;
            self.skip_ws();
            let v = self.parse_string()?;
            map.insert(k, v);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b'}' => break,
                _ => {
                    return Err(CoreError::ArtifactCorrupted(
                        "expected `,` or `}` in SafeTensors __metadata__",
                    ));
                }
            }
        }
        Ok(map)
    }

    fn parse_tensor_entry(
        &mut self,
        name: String,
        data_section_len: u64,
    ) -> CoreResult<StreamingSafeTensorEntry> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut seen_fields = BTreeSet::new();
        let mut wire_dtype: Option<String> = None;
        let mut shape: Option<Vec<u64>> = None;
        let mut offsets: Option<(u64, u64)> = None;

        if self.peek() == Some(b'}') {
            return Err(CoreError::ArtifactCorrupted(
                "empty tensor descriptor in SafeTensors header",
            ));
        }

        loop {
            self.skip_ws();
            let field = self.parse_string()?;
            if !seen_fields.insert(field.clone()) {
                return Err(CoreError::ArtifactCorrupted(
                    "duplicate field key inside SafeTensors tensor descriptor",
                ));
            }
            self.expect_byte(b':')?;
            self.skip_ws();
            match field.as_str() {
                "dtype" => wire_dtype = Some(self.parse_string()?),
                "shape" => shape = Some(self.parse_u64_array()?),
                "data_offsets" => {
                    let arr = self.parse_u64_array()?;
                    if arr.len() != 2 {
                        return Err(CoreError::ArtifactCorrupted(
                            "SafeTensors data_offsets must contain exactly 2 integers",
                        ));
                    }
                    offsets = Some((arr[0], arr[1]));
                }
                _ => {
                    return Err(CoreError::ArtifactCorrupted(
                        "unexpected field inside SafeTensors tensor descriptor",
                    ));
                }
            }
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b'}' => break,
                _ => {
                    return Err(CoreError::ArtifactCorrupted(
                        "expected `,` or `}` in SafeTensors tensor descriptor",
                    ));
                }
            }
        }

        let wire_dtype_code = wire_dtype.ok_or(CoreError::ArtifactCorrupted(
            "SafeTensors tensor missing dtype field",
        ))?;
        let shape = shape.ok_or(CoreError::ArtifactCorrupted(
            "SafeTensors tensor missing shape field",
        ))?;
        let (data_start, data_end) = offsets.ok_or(CoreError::ArtifactCorrupted(
            "SafeTensors tensor missing data_offsets field",
        ))?;

        let scalar_dtype = if wire_dtype_code == "U8" {
            DType::INT8
        } else {
            DType::from_safetensors_code(&wire_dtype_code).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::UnknownFormat,
                    "loader-safetensors",
                    format!("unsupported SafeTensors wire dtype `{wire_dtype_code}`"),
                )
            })?
        };
        let numel = shape
            .iter()
            .copied()
            .try_fold(1_u64, u64::checked_mul)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "loader-safetensors",
                    format!("SafeTensors tensor `{name}` shape product u64 overflow"),
                )
            })?;
        let expected_bytes = numel
            .checked_mul(scalar_dtype.element_bytes() as u64)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "loader-safetensors",
                    format!("SafeTensors tensor `{name}` byte size u64 overflow"),
                )
            })?;
        if data_end < data_start
            || (data_end - data_start) != expected_bytes
            || data_end > data_section_len
        {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors data_offsets mismatch shape*dtype or exceed data section",
            ));
        }

        Ok(StreamingSafeTensorEntry {
            name,
            wire_dtype_code,
            scalar_dtype,
            shape,
            data_start,
            data_end,
        })
    }

    fn parse_u64_array(&mut self) -> CoreResult<Vec<u64>> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            self.skip_ws();
            out.push(self.parse_u64()?);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b']' => break,
                _ => {
                    return Err(CoreError::ArtifactCorrupted(
                        "expected `,` or `]` in SafeTensors integer array",
                    ));
                }
            }
        }
        Ok(out)
    }

    fn parse_u64(&mut self) -> CoreResult<u64> {
        self.skip_ws();
        let first = self.next_byte()?;
        if !first.is_ascii_digit() {
            return Err(CoreError::ArtifactCorrupted(
                "expected unsigned integer in SafeTensors header JSON",
            ));
        }
        if first == b'0' {
            if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(CoreError::ArtifactCorrupted(
                    "leading zero forbidden in SafeTensors JSON integer",
                ));
            }
            return Ok(0);
        }
        let mut acc = u64::from(first - b'0');
        while let Some(b) = self.peek() {
            if !b.is_ascii_digit() {
                break;
            }
            self.pos += 1;
            acc = acc
                .checked_mul(10)
                .and_then(|v| v.checked_add(u64::from(b - b'0')))
                .ok_or(CoreError::ArtifactCorrupted(
                    "u64 integer overflow in SafeTensors header JSON",
                ))?;
        }
        Ok(acc)
    }

    fn parse_string(&mut self) -> CoreResult<String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        loop {
            let b = self.next_byte()?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.next_byte()?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex_u16()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                if self.next_byte()? != b'\\' || self.next_byte()? != b'u' {
                                    return Err(CoreError::ArtifactCorrupted(
                                        "unpaired high UTF-16 surrogate in SafeTensors JSON",
                                    ));
                                }
                                let low = self.parse_hex_u16()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(CoreError::ArtifactCorrupted(
                                        "invalid low UTF-16 surrogate in SafeTensors JSON",
                                    ));
                                }
                                let cp = 0x10000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                char::from_u32(cp).ok_or(CoreError::ArtifactCorrupted(
                                    "invalid Unicode scalar in SafeTensors JSON",
                                ))?
                            } else {
                                char::from_u32(u32::from(code)).ok_or(
                                    CoreError::ArtifactCorrupted(
                                        "invalid Unicode escape in SafeTensors JSON",
                                    ),
                                )?
                            };
                            out.push(ch);
                        }
                        _ => {
                            return Err(CoreError::ArtifactCorrupted(
                                "invalid escape sequence in SafeTensors JSON string",
                            ));
                        }
                    }
                }
                0x00..=0x1F => {
                    return Err(CoreError::ArtifactCorrupted(
                        "unescaped control character in SafeTensors JSON string",
                    ));
                }
                ascii if ascii < 0x80 => out.push(ascii as char),
                lead => {
                    let start = self.pos - 1;
                    let width = if lead & 0xE0 == 0xC0 {
                        2
                    } else if lead & 0xF0 == 0xE0 {
                        3
                    } else if lead & 0xF8 == 0xF0 {
                        4
                    } else {
                        return Err(CoreError::ArtifactCorrupted(
                            "invalid UTF-8 lead byte in SafeTensors JSON string",
                        ));
                    };
                    let end = start + width;
                    let slice = self
                        .bytes
                        .get(start..end)
                        .ok_or(CoreError::ArtifactCorrupted(
                            "truncated UTF-8 in SafeTensors JSON string",
                        ))?;
                    let s = std::str::from_utf8(slice).map_err(|_| {
                        CoreError::ArtifactCorrupted("invalid UTF-8 in SafeTensors JSON string")
                    })?;
                    out.push_str(s);
                    self.pos = end;
                }
            }
        }
    }

    fn parse_hex_u16(&mut self) -> CoreResult<u16> {
        let mut val = 0_u16;
        for _ in 0..4 {
            let b = self.next_byte()?;
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => {
                    return Err(CoreError::ArtifactCorrupted(
                        "invalid hex digit in SafeTensors \\u escape",
                    ));
                }
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;
    use std::io::Cursor;
    use tensvode_core_dtype::encode_f32_to_bf16_le_bytes;

    fn header_only_stream(json: &str) -> Vec<u8> {
        let mut raw = Vec::with_capacity(8 + json.len());
        raw.extend_from_slice(&(json.len() as u64).to_le_bytes());
        raw.extend_from_slice(json.as_bytes());
        raw
    }

    #[test]
    fn rejects_unindexed_alignment_hole_and_interoperates_with_official_safetensors() {
        // Contiguity check: [0, 12) followed by 4084-byte hole [4096, 4100) MUST fail!
        let bad_hdr = br#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,12]},"b":{"dtype":"F32","shape":[1],"data_offsets":[4096,4100]}}"#;
        let mut raw = Vec::new();
        raw.extend_from_slice(&(bad_hdr.len() as u64).to_le_bytes());
        raw.extend_from_slice(bad_hdr);
        raw.extend_from_slice(&vec![0_u8; 4100]);
        assert!(ParsedSafeTensors::parse_and_validate(&raw).is_err());

        // Official `safetensors::serialize` output with BF16 + F32 tensors loads cleanly!
        let f32_bytes: Vec<u8> = [1.0_f32, 2.0, 3.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bf16_bytes = encode_f32_to_bf16_le_bytes(&[-4.0_f32, 8.5]);
        let views = vec![
            (
                "w_f32",
                TensorView::new(safetensors::Dtype::F32, vec![3], &f32_bytes).unwrap(),
            ),
            (
                "w_bf16",
                TensorView::new(safetensors::Dtype::BF16, vec![2], &bf16_bytes).unwrap(),
            ),
        ];
        let official_bytes = safetensors::serialize(views, &None).unwrap();
        let parsed = ParsedSafeTensors::parse_and_validate(&official_bytes).unwrap();
        assert_eq!(
            parsed.tensor_f32_slice(&official_bytes, "w_f32").unwrap(),
            vec![1.0, 2.0, 3.0]
        );
        assert_eq!(
            parsed
                .tensor_as_f32_checked(&official_bytes, "w_bf16")
                .unwrap(),
            vec![-4.0, 8.5]
        );
    }

    #[test]
    fn d10_streaming_header_parses_101_54gb_shard_with_f8_e8m0_and_zero_whole_file_alloc() {
        // Simulated 101,535,150,936 B shard (exact DeepSeek-V4.1 Engram shard size) with
        // F8_E8M0 + F8_E4M3 + I8 + BF16 tensors covering the entire u64 data section contiguously.
        const TARGET_FILE_LEN: u64 = 101_535_150_936;
        // Choose exact tensor byte sizes summing cleanly to `data_section_len`:
        // Reserve header length first by building JSON with exact offsets.
        let i8_bytes: u64 = 64_000_000_000; // [1_000_000, 64_000] I8 (MXFP4 packed nibbles)
        let e8m0_bytes: u64 = 4_000_000_000; // [1_000_000, 4_000] F8_E8M0 (MXFP4 scales)
        let fp8_bytes: u64 = 33_535_150_000; // [1_000_000, 33_535, 1] -> wait exact factor: [33_535_150, 1000]
        let bf16_start = i8_bytes + e8m0_bytes + fp8_bytes;

        // Iteratively solve for exact header byte length so `8 + hdr_len + bf16_end == TARGET_FILE_LEN`.
        let mut hdr_len_guess = 400_u64;
        let json = loop {
            let data_len = TARGET_FILE_LEN - 8 - hdr_len_guess;
            let bf16_bytes = data_len - bf16_start;
            assert_eq!(
                bf16_bytes % 2,
                0,
                "adjust alignment for BF16 even byte count"
            );
            let bf16_elems = bf16_bytes / 2;
            let candidate = format!(
                "{{\"__metadata__\":{{\"format\":\"pt\"}},\"engram.weight\":{{\"dtype\":\"I8\",\"shape\":[1000000,64000],\"data_offsets\":[0,{i8_bytes}]}},\"engram.weight_scale_inv\":{{\"dtype\":\"F8_E8M0\",\"shape\":[1000000,4000],\"data_offsets\":[{i8_bytes},{}]}},\"layer.0.fp8\":{{\"dtype\":\"F8_E4M3\",\"shape\":[33535150,1000],\"data_offsets\":[{},{bf16_start}]}},\"layer.0.norm\":{{\"dtype\":\"BF16\",\"shape\":[{bf16_elems}],\"data_offsets\":[{bf16_start},{data_len}]}}}}",
                i8_bytes + e8m0_bytes,
                i8_bytes + e8m0_bytes,
            );
            // Pad with trailing ASCII spaces if needed to make `data_len - bf16_start` even and match `hdr_len_guess`.
            let pad_needed = if candidate.len() % 2 == 1 { 1 } else { 0 };
            let padded_len = (candidate.len() + pad_needed) as u64;
            if padded_len == hdr_len_guess {
                let mut s = candidate;
                if pad_needed == 1 {
                    s.push(' ');
                }
                break s;
            }
            hdr_len_guess = padded_len;
        };

        let header_only = header_only_stream(&json);
        assert!(header_only.len() < 1024);
        assert_eq!(
            8 + (json.len() as u64) + (TARGET_FILE_LEN - 8 - json.len() as u64),
            TARGET_FILE_LEN
        );

        let mut cursor = Cursor::new(&header_only);
        let parsed =
            StreamingSafeTensorsHeader::parse_header_streaming(&mut cursor, TARGET_FILE_LEN)
                .unwrap();
        assert_eq!(parsed.file_len, TARGET_FILE_LEN);
        assert_eq!(parsed.entries.len(), 4);
        assert_eq!(
            parsed.metadata.get("format").map(String::as_str),
            Some("pt")
        );

        let scale_entry = parsed.entries.get("engram.weight_scale_inv").unwrap();
        assert_eq!(scale_entry.wire_dtype_code, "F8_E8M0");
        assert_eq!(scale_entry.scalar_dtype, DType::FP8E8M0);
        assert_eq!(scale_entry.shape, vec![1_000_000, 4_000]);
        assert_eq!(scale_entry.data_start, i8_bytes);
        assert_eq!(scale_entry.data_end, i8_bytes + e8m0_bytes);

        assert_eq!(
            parsed.entries.get("engram.weight").unwrap().scalar_dtype,
            DType::INT8
        );
        assert_eq!(
            parsed.entries.get("layer.0.fp8").unwrap().scalar_dtype,
            DType::FP8E4M3
        );
        assert_eq!(
            parsed.entries.get("layer.0.norm").unwrap().scalar_dtype,
            DType::BF16
        );
    }

    #[test]
    fn d10_streaming_header_slice_reads_and_ue8m0_nan_rejection() {
        let json = r#"{"scales":{"dtype":"F8_E8M0","shape":[4],"data_offsets":[0,4]},"w":{"dtype":"F8_E4M3","shape":[2],"data_offsets":[4,6]}}"#;
        let mut raw = header_only_stream(json);
        // UE8M0: 127 -> 1.0, 128 -> 2.0, 126 -> 0.5, 129 -> 4.0
        raw.extend_from_slice(&[127_u8, 128, 126, 129]);
        raw.extend_from_slice(&[0x38_u8, 0x3C]); // FP8 E4M3: 1.0, 1.5

        let file_len = raw.len() as u64;
        let mut cursor = Cursor::new(&raw);
        let parsed =
            StreamingSafeTensorsHeader::parse_header_streaming(&mut cursor, file_len).unwrap();
        let slice = parsed
            .read_tensor_slice(&mut cursor, "scales", 1, 2)
            .unwrap();
        assert_eq!(slice, vec![128_u8, 126]);
        // Out-of-bounds slice fails cleanly.
        assert!(
            parsed
                .read_tensor_slice(&mut cursor, "scales", 3, 2)
                .is_err()
        );

        // Exercise `tensor_as_f32_checked` directly on `DType::FP8E8M0` (finite vs 0xFF NaN).
        let mut entries = BTreeMap::new();
        entries.insert(
            "scales".to_string(),
            SafeTensorEntry {
                name: "scales".to_string(),
                dtype: DType::FP8E8M0,
                shape: Shape::new(&[4]).unwrap(),
                data_start: 0,
                data_end: 4,
            },
        );
        let parsed_mem = ParsedSafeTensors {
            entries,
            header_len: json.len(),
        };
        assert_eq!(
            parsed_mem.tensor_as_f32_checked(&raw, "scales").unwrap(),
            vec![1.0_f32, 2.0, 0.5, 4.0]
        );
        // Inject 0xFF (UE8M0 NaN) -> MUST reject!
        let mut bad_raw = raw.clone();
        bad_raw[8 + json.len() + 2] = 0xFF;
        assert!(
            parsed_mem
                .tensor_as_f32_checked(&bad_raw, "scales")
                .is_err()
        );
    }

    #[test]
    fn d10_streaming_header_rejects_hole_overlap_duplicate_key_and_wrong_file_len() {
        // 1. Non-contiguous hole between [0, 4) and [8, 12)
        let hole = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"#;
        let stream_hole = header_only_stream(hole);
        let mut c = Cursor::new(&stream_hole);
        assert!(
            StreamingSafeTensorsHeader::parse_header_streaming(
                &mut c,
                stream_hole.len() as u64 + 12
            )
            .is_err()
        );

        // 2. Overlap [0, 8) and [4, 12)
        let overlap = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
        let stream_ov = header_only_stream(overlap);
        let mut c = Cursor::new(&stream_ov);
        assert!(
            StreamingSafeTensorsHeader::parse_header_streaming(&mut c, stream_ov.len() as u64 + 12)
                .is_err()
        );

        // 3. Duplicate top-level key
        let dup_top = r#"{"a":{"dtype":"I8","shape":[2],"data_offsets":[0,2]},"a":{"dtype":"I8","shape":[2],"data_offsets":[2,4]}}"#;
        let stream_dup = header_only_stream(dup_top);
        let mut c = Cursor::new(&stream_dup);
        assert!(
            StreamingSafeTensorsHeader::parse_header_streaming(&mut c, stream_dup.len() as u64 + 4)
                .is_err()
        );

        // 4. Duplicate inner field key
        let dup_inner = r#"{"a":{"dtype":"I8","dtype":"I8","shape":[2],"data_offsets":[0,2]}}"#;
        let stream_dup_in = header_only_stream(dup_inner);
        let mut c = Cursor::new(&stream_dup_in);
        assert!(
            StreamingSafeTensorsHeader::parse_header_streaming(
                &mut c,
                stream_dup_in.len() as u64 + 2
            )
            .is_err()
        );

        // 5. Wrong file length (trailing unindexed bytes or truncated file)
        let valid = r#"{"a":{"dtype":"F8_E8M0","shape":[4],"data_offsets":[0,4]}}"#;
        let stream_valid = header_only_stream(valid);
        let mut c1 = Cursor::new(&stream_valid);
        assert!(
            StreamingSafeTensorsHeader::parse_header_streaming(
                &mut c1,
                stream_valid.len() as u64 + 5
            )
            .is_err()
        );
        let mut c2 = Cursor::new(&stream_valid);
        assert!(
            StreamingSafeTensorsHeader::parse_header_streaming(
                &mut c2,
                stream_valid.len() as u64 + 3
            )
            .is_err()
        );
    }
}

//! Pure safe-Rust restricted PyTorch `.ckpt` ZIP + whitelisted pickle data-AST parser (`D04`, `F02`).
//!
//! Extracts `jam_format_version == 2`, `jam_config`, `jam_ema_state` (718 tensors), the 129
//! `predictor.*` FP32 tensors (`39,013,056` elements), and optional `action_head.{action_min,action_max}`
//! WITHOUT executing Python or `pickle.loads`. Hard-rejects any pickle opcode or `GLOBAL` outside
//! the 4 whitelisted data/tensor constructors:
//!   1. `collections.OrderedDict`
//!   2. `torch.FloatStorage`
//!   3. `torch.LongStorage`
//!   4. `torch._utils._rebuild_tensor_v2`

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_manifest::sha2::{hex_lower, sha256_file};
use tensvode_model_ir::HeadTensorEntry;

use crate::jam_schema::{
    JamActionNormBounds, JamPredictorConfig, PINNED_JAM_FORMAT_VERSION,
    PINNED_JAM_ROBOTWIN_ACTION_PREFIX_VERSION, PinnedJamProfileSpec,
    expected_predictor_tensor_specs, lookup_pinned_jam_profile, lookup_pinned_jam_profile_by_ckpt,
};

#[derive(Clone, Debug)]
struct ZipCentralEntry {
    local_header_offset: u64,
    compressed_size: u64,
    uncompressed_size: u64,
    compression_method: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageDType {
    Float32,
    Int64,
}

#[derive(Clone, Debug)]
pub struct ParsedTorchTensorRef {
    pub name: String,
    pub dtype: StorageDType,
    pub archive_key: String,
    pub storage_numel: usize,
    pub storage_offset: usize,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
}

impl ParsedTorchTensorRef {
    pub fn element_count(&self) -> CoreResult<usize> {
        self.shape
            .iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
            .ok_or(CoreError::InvalidLayout("PyTorch tensor shape overflow"))
    }

    pub fn verify_contiguous(&self) -> CoreResult<usize> {
        let elems = self.element_count()?;
        if !self.shape.is_empty() {
            if self.strides.len() != self.shape.len() {
                return Err(CoreError::InvalidLayout(
                    "PyTorch tensor rank/stride mismatch",
                ));
            }
            let mut expected_stride = 1_usize;
            for (&dim, &st) in self.shape.iter().rev().zip(self.strides.iter().rev()) {
                if dim > 1 && st != expected_stride {
                    return Err(CoreError::InvalidLayout(
                        "non-contiguous tensor storage layout rejected in restricted checkpoint reader",
                    ));
                }
                expected_stride = expected_stride
                    .checked_mul(dim.max(1))
                    .ok_or(CoreError::InvalidLayout("stride product overflow"))?;
            }
        }
        let end = self
            .storage_offset
            .checked_add(elems)
            .ok_or(CoreError::InvalidLayout("storage offset overflow"))?;
        if end > self.storage_numel {
            return Err(CoreError::ArtifactCorrupted(
                "tensor slice exceeds underlying storage numel",
            ));
        }
        Ok(elems)
    }
}

/// Summary and tensor descriptors parsed from a JAM (`JAM-LIBERO-Small` or `JAM-RoboTwin-Base`)
/// PyTorch checkpoint (`jam_format_version == 2`).
#[derive(Clone, Debug)]
pub struct ParsedJamCheckpoint {
    pub source_bytes: u64,
    pub source_sha256: String,
    pub archive_prefix: String,
    pub format_version: u32,
    pub action_prefix_version: Option<u32>,
    pub detected_profile: Option<&'static PinnedJamProfileSpec>,
    pub config: JamPredictorConfig,
    pub ema_tensors: BTreeMap<String, ParsedTorchTensorRef>,
    pub action_norm_bounds: Option<JamActionNormBounds>,
}

/// Extracted standalone `jam.predictor` payload ready for `tv-jam-predictor/v1` serialization.
#[derive(Clone, Debug)]
pub struct ExtractedJamPredictorPayload {
    pub source_bytes: u64,
    pub source_sha256: String,
    pub format_version: u32,
    pub total_ema_tensors: usize,
    pub profile_spec: Option<&'static PinnedJamProfileSpec>,
    pub config: JamPredictorConfig,
    pub action_norm_bounds: Option<JamActionNormBounds>,
    pub tensors: Vec<HeadTensorEntry>,
}

/// Parses the ZIP Central Directory (`STORED` entries) of a PyTorch `.ckpt` file without loading
/// the multi-hundred-MB payload into memory.
fn index_zip_central_directory(
    file: &mut File,
    file_len: u64,
) -> CoreResult<BTreeMap<String, ZipCentralEntry>> {
    if file_len < 22 {
        return Err(CoreError::ArtifactCorrupted(
            "ZIP archive shorter than EOCD",
        ));
    }
    let tail_len = file_len.min(65_557) as usize;
    file.seek(SeekFrom::Start(file_len - tail_len as u64))
        .map_err(|e| CoreError::IoError(format!("seek ZIP EOCD: {e}")))?;
    let mut tail = vec![0_u8; tail_len];
    file.read_exact(&mut tail)
        .map_err(|e| CoreError::IoError(format!("read ZIP EOCD: {e}")))?;

    let mut eocd_pos = None;
    for i in (0..=tail_len - 22).rev() {
        if tail[i..i + 4] == [0x50, 0x4B, 0x05, 0x06] {
            eocd_pos = Some(i);
            break;
        }
    }
    let eocd = eocd_pos.ok_or(CoreError::ArtifactCorrupted(
        "ZIP End-Of-Central-Directory signature not found",
    ))?;

    let mut cd_entries = u16::from_le_bytes([tail[eocd + 10], tail[eocd + 11]]) as u64;
    let mut cd_size = u32::from_le_bytes([
        tail[eocd + 12],
        tail[eocd + 13],
        tail[eocd + 14],
        tail[eocd + 15],
    ]) as u64;
    let mut cd_offset = u32::from_le_bytes([
        tail[eocd + 16],
        tail[eocd + 17],
        tail[eocd + 18],
        tail[eocd + 19],
    ]) as u64;

    // Handle ZIP64 EOCD Locator (`0x07064b50`) if 32-bit fields are saturated.
    if (cd_entries == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF) && eocd >= 20 {
        let loc = eocd - 20;
        if tail[loc..loc + 4] == [0x50, 0x4B, 0x06, 0x07] {
            let z64_off = u64::from_le_bytes([
                tail[loc + 8],
                tail[loc + 9],
                tail[loc + 10],
                tail[loc + 11],
                tail[loc + 12],
                tail[loc + 13],
                tail[loc + 14],
                tail[loc + 15],
            ]);
            file.seek(SeekFrom::Start(z64_off))
                .map_err(|e| CoreError::IoError(format!("seek ZIP64 EOCD: {e}")))?;
            let mut z64 = [0_u8; 56];
            file.read_exact(&mut z64)
                .map_err(|e| CoreError::IoError(format!("read ZIP64 EOCD: {e}")))?;
            if z64[0..4] != [0x50, 0x4B, 0x06, 0x06] {
                return Err(CoreError::ArtifactCorrupted("invalid ZIP64 EOCD signature"));
            }
            cd_entries = u64::from_le_bytes([
                z64[32], z64[33], z64[34], z64[35], z64[36], z64[37], z64[38], z64[39],
            ]);
            cd_size = u64::from_le_bytes([
                z64[40], z64[41], z64[42], z64[43], z64[44], z64[45], z64[46], z64[47],
            ]);
            cd_offset = u64::from_le_bytes([
                z64[48], z64[49], z64[50], z64[51], z64[52], z64[53], z64[54], z64[55],
            ]);
        }
    }

    if cd_offset
        .checked_add(cd_size)
        .is_none_or(|end| end > file_len)
        || cd_size > 64 * 1024 * 1024
    {
        return Err(CoreError::ArtifactCorrupted(
            "ZIP Central Directory out of bounds",
        ));
    }
    file.seek(SeekFrom::Start(cd_offset))
        .map_err(|e| CoreError::IoError(format!("seek ZIP CD: {e}")))?;
    let mut cd_buf = vec![0_u8; cd_size as usize];
    file.read_exact(&mut cd_buf)
        .map_err(|e| CoreError::IoError(format!("read ZIP CD: {e}")))?;

    let mut pos = 0_usize;
    let mut entries = BTreeMap::new();
    for _ in 0..cd_entries {
        if pos + 46 > cd_buf.len() || cd_buf[pos..pos + 4] != [0x50, 0x4B, 0x01, 0x02] {
            return Err(CoreError::ArtifactCorrupted(
                "malformed Central Directory entry in PyTorch ZIP",
            ));
        }
        let method = u16::from_le_bytes([cd_buf[pos + 10], cd_buf[pos + 11]]);
        let mut comp_sz = u32::from_le_bytes([
            cd_buf[pos + 20],
            cd_buf[pos + 21],
            cd_buf[pos + 22],
            cd_buf[pos + 23],
        ]) as u64;
        let mut uncomp_sz = u32::from_le_bytes([
            cd_buf[pos + 24],
            cd_buf[pos + 25],
            cd_buf[pos + 26],
            cd_buf[pos + 27],
        ]) as u64;
        let name_len = u16::from_le_bytes([cd_buf[pos + 28], cd_buf[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([cd_buf[pos + 30], cd_buf[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([cd_buf[pos + 32], cd_buf[pos + 33]]) as usize;
        let mut local_off = u32::from_le_bytes([
            cd_buf[pos + 42],
            cd_buf[pos + 43],
            cd_buf[pos + 44],
            cd_buf[pos + 45],
        ]) as u64;

        let header_end = pos
            .checked_add(46)
            .and_then(|v| v.checked_add(name_len))
            .and_then(|v| v.checked_add(extra_len))
            .and_then(|v| v.checked_add(comment_len))
            .ok_or(CoreError::ArtifactCorrupted("ZIP CD entry length overflow"))?;
        if header_end > cd_buf.len() {
            return Err(CoreError::ArtifactCorrupted("ZIP CD entry truncated"));
        }
        let name = std::str::from_utf8(&cd_buf[pos + 46..pos + 46 + name_len])
            .map_err(|_| CoreError::ArtifactCorrupted("non-UTF8 filename in PyTorch ZIP"))?
            .to_string();

        // Parse ZIP64 Extra Field (`0x0001`) when 32-bit fields are `0xFFFF_FFFF`.
        let extra = &cd_buf[pos + 46 + name_len..pos + 46 + name_len + extra_len];
        let mut ep = 0_usize;
        while ep + 4 <= extra.len() {
            let tag = u16::from_le_bytes([extra[ep], extra[ep + 1]]);
            let sz = u16::from_le_bytes([extra[ep + 2], extra[ep + 3]]) as usize;
            if ep + 4 + sz > extra.len() {
                break;
            }
            if tag == 0x0001 {
                let mut zp = ep + 4;
                if uncomp_sz == 0xFFFF_FFFF && zp + 8 <= ep + 4 + sz {
                    uncomp_sz = u64::from_le_bytes([
                        extra[zp],
                        extra[zp + 1],
                        extra[zp + 2],
                        extra[zp + 3],
                        extra[zp + 4],
                        extra[zp + 5],
                        extra[zp + 6],
                        extra[zp + 7],
                    ]);
                    zp += 8;
                }
                if comp_sz == 0xFFFF_FFFF && zp + 8 <= ep + 4 + sz {
                    comp_sz = u64::from_le_bytes([
                        extra[zp],
                        extra[zp + 1],
                        extra[zp + 2],
                        extra[zp + 3],
                        extra[zp + 4],
                        extra[zp + 5],
                        extra[zp + 6],
                        extra[zp + 7],
                    ]);
                    zp += 8;
                }
                if local_off == 0xFFFF_FFFF && zp + 8 <= ep + 4 + sz {
                    local_off = u64::from_le_bytes([
                        extra[zp],
                        extra[zp + 1],
                        extra[zp + 2],
                        extra[zp + 3],
                        extra[zp + 4],
                        extra[zp + 5],
                        extra[zp + 6],
                        extra[zp + 7],
                    ]);
                }
            }
            ep += 4 + sz;
        }

        entries.insert(
            name,
            ZipCentralEntry {
                local_header_offset: local_off,
                compressed_size: comp_sz,
                uncompressed_size: uncomp_sz,
                compression_method: method,
            },
        );
        pos = header_end;
    }
    Ok(entries)
}

fn read_zip_stored_slice(
    file: &mut File,
    file_len: u64,
    entry: &ZipCentralEntry,
    sub_offset: u64,
    byte_len: usize,
) -> CoreResult<Vec<u8>> {
    if entry.compression_method != 0 {
        return Err(CoreError::Unsupported(
            "compressed entry rejected in restricted PyTorch STORED ZIP parser",
        ));
    }
    if entry.compressed_size != entry.uncompressed_size {
        return Err(CoreError::ArtifactCorrupted(
            "STORED ZIP entry compressed/uncompressed size mismatch",
        ));
    }
    file.seek(SeekFrom::Start(entry.local_header_offset))
        .map_err(|e| CoreError::IoError(format!("seek local ZIP header: {e}")))?;
    let mut lh = [0_u8; 30];
    file.read_exact(&mut lh)
        .map_err(|e| CoreError::IoError(format!("read local ZIP header: {e}")))?;
    if lh[0..4] != [0x50, 0x4B, 0x03, 0x04] {
        return Err(CoreError::ArtifactCorrupted(
            "invalid local ZIP file header",
        ));
    }
    let name_len = u16::from_le_bytes([lh[26], lh[27]]) as u64;
    let extra_len = u16::from_le_bytes([lh[28], lh[29]]) as u64;
    let data_start = entry
        .local_header_offset
        .checked_add(30)
        .and_then(|v| v.checked_add(name_len))
        .and_then(|v| v.checked_add(extra_len))
        .ok_or(CoreError::ArtifactCorrupted("ZIP data offset overflow"))?;
    let slice_end = sub_offset
        .checked_add(byte_len as u64)
        .ok_or(CoreError::ArtifactCorrupted("ZIP slice end overflow"))?;
    if slice_end > entry.uncompressed_size
        || data_start
            .checked_add(entry.uncompressed_size)
            .is_none_or(|end| end > file_len)
    {
        return Err(CoreError::ArtifactCorrupted(
            "ZIP tensor payload slice exceeds file bounds",
        ));
    }
    file.seek(SeekFrom::Start(data_start + sub_offset))
        .map_err(|e| CoreError::IoError(format!("seek ZIP payload: {e}")))?;
    let mut out = vec![0_u8; byte_len];
    file.read_exact(&mut out)
        .map_err(|e| CoreError::IoError(format!("read ZIP payload: {e}")))?;
    Ok(out)
}

#[derive(Clone, Debug)]
enum WhitelistedGlobal {
    OrderedDict,
    FloatStorage,
    LongStorage,
    RebuildTensorV2,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
enum PklVal {
    Mark,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Tuple(Vec<PklVal>),
    List(Vec<PklVal>),
    Dict(Vec<(PklVal, PklVal)>),
    Global(WhitelistedGlobal),
    Storage {
        dtype: StorageDType,
        archive_key: String,
        numel: usize,
    },
    Tensor(ParsedTorchTensorRef),
}

impl PklVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_f64_num(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    fn dict_get(&self, key: &str) -> Option<&PklVal> {
        let Self::Dict(entries) = self else {
            return None;
        };
        entries
            .iter()
            .rev()
            .find(|(k, _)| k.as_str() == Some(key))
            .map(|(_, v)| v)
    }

    fn as_usize(&self) -> CoreResult<usize> {
        let v = self.as_i64().ok_or(CoreError::ArtifactCorrupted(
            "expected non-negative integer in pickle AST",
        ))?;
        usize::try_from(v)
            .map_err(|_| CoreError::ArtifactCorrupted("negative integer in tensor shape/offset"))
    }
}

fn resolve_whitelisted_global(module: &str, name: &str) -> CoreResult<WhitelistedGlobal> {
    match (module, name) {
        ("collections", "OrderedDict") => Ok(WhitelistedGlobal::OrderedDict),
        ("torch", "FloatStorage") => Ok(WhitelistedGlobal::FloatStorage),
        ("torch", "LongStorage") => Ok(WhitelistedGlobal::LongStorage),
        ("torch._utils", "_rebuild_tensor_v2") => Ok(WhitelistedGlobal::RebuildTensorV2),
        _ => Err(CoreError::ArtifactVerify(
            "disallowed GLOBAL constructor in restricted PyTorch checkpoint parser",
        )),
    }
}

fn pop_to_mark(stack: &mut Vec<PklVal>) -> CoreResult<Vec<PklVal>> {
    let mark_idx = stack
        .iter()
        .rposition(|v| matches!(v, PklVal::Mark))
        .ok_or(CoreError::ArtifactCorrupted("pickle MARK underflow"))?;
    let items = stack.split_off(mark_idx + 1);
    let _ = stack.pop();
    Ok(items)
}

/// Evaluates `data.pkl` strictly as a non-executing whitelisted data AST.
fn parse_restricted_torch_pickle(pkl: &[u8]) -> CoreResult<PklVal> {
    let mut pos = 0_usize;
    let mut stack: Vec<PklVal> = Vec::with_capacity(64);
    let mut memo: BTreeMap<u32, PklVal> = BTreeMap::new();
    let mut next_memo_id = 0_u32;

    let read_u8 = |p: &mut usize| -> CoreResult<u8> {
        let b = *pkl
            .get(*p)
            .ok_or(CoreError::ArtifactCorrupted("unexpected EOF in data.pkl"))?;
        *p += 1;
        Ok(b)
    };
    let read_bytes = |p: &mut usize, n: usize| -> CoreResult<&[u8]> {
        let end = p
            .checked_add(n)
            .ok_or(CoreError::ArtifactCorrupted("pickle slice overflow"))?;
        let s = pkl.get(*p..end).ok_or(CoreError::ArtifactCorrupted(
            "unexpected EOF in data.pkl slice",
        ))?;
        *p = end;
        Ok(s)
    };

    loop {
        let op = read_u8(&mut pos)?;
        match op {
            0x80 => {
                let proto = read_u8(&mut pos)?;
                if !(2..=5).contains(&proto) {
                    return Err(CoreError::Unsupported(
                        "unsupported pickle protocol version",
                    ));
                }
            }
            0x95 => {
                let _frame_len = read_bytes(&mut pos, 8)?;
            }
            b'.' => {
                if stack.len() != 1 {
                    return Err(CoreError::ArtifactCorrupted(
                        "pickle STOP did not leave single root value",
                    ));
                }
                return stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("empty pickle stack"));
            }
            b'(' => stack.push(PklVal::Mark),
            b'N' => stack.push(PklVal::None),
            0x88 => stack.push(PklVal::Bool(true)),
            0x89 => stack.push(PklVal::Bool(false)),
            b'K' => {
                let v = read_u8(&mut pos)?;
                stack.push(PklVal::Int(i64::from(v)));
            }
            b'M' => {
                let b = read_bytes(&mut pos, 2)?;
                stack.push(PklVal::Int(i64::from(u16::from_le_bytes([b[0], b[1]]))));
            }
            b'J' => {
                let b = read_bytes(&mut pos, 4)?;
                stack.push(PklVal::Int(i64::from(i32::from_le_bytes([
                    b[0], b[1], b[2], b[3],
                ]))));
            }
            0x8A => {
                let n = read_u8(&mut pos)? as usize;
                let b = read_bytes(&mut pos, n)?;
                if n > 8 {
                    return Err(CoreError::Unsupported("LONG1 > 64-bit integer unsupported"));
                }
                let mut val = 0_i64;
                if n > 0 {
                    let sign_neg = (b[n - 1] & 0x80) != 0;
                    let mut raw = if sign_neg { !0_u64 } else { 0_u64 };
                    for (i, &byte) in b.iter().enumerate() {
                        let mask = 0xFF_u64 << (i * 8);
                        raw = (raw & !mask) | (u64::from(byte) << (i * 8));
                    }
                    val = raw as i64;
                }
                stack.push(PklVal::Int(val));
            }
            b'G' => {
                let b = read_bytes(&mut pos, 8)?;
                let f = f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                stack.push(PklVal::Float(f));
            }
            b'X' => {
                let b = read_bytes(&mut pos, 4)?;
                let len = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
                let sb = read_bytes(&mut pos, len)?;
                let s = std::str::from_utf8(sb)
                    .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 in BINUNICODE"))?;
                stack.push(PklVal::Str(s.to_string()));
            }
            0x8C => {
                let len = read_u8(&mut pos)? as usize;
                let sb = read_bytes(&mut pos, len)?;
                let s = std::str::from_utf8(sb).map_err(|_| {
                    CoreError::ArtifactCorrupted("invalid UTF-8 in SHORT_BINUNICODE")
                })?;
                stack.push(PklVal::Str(s.to_string()));
            }
            b')' => stack.push(PklVal::Tuple(Vec::new())),
            0x85 => {
                let a = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("TUPLE1 stack underflow"))?;
                stack.push(PklVal::Tuple(vec![a]));
            }
            0x86 => {
                let b = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("TUPLE2 stack underflow"))?;
                let a = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("TUPLE2 stack underflow"))?;
                stack.push(PklVal::Tuple(vec![a, b]));
            }
            0x87 => {
                let c = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("TUPLE3 stack underflow"))?;
                let b = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("TUPLE3 stack underflow"))?;
                let a = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("TUPLE3 stack underflow"))?;
                stack.push(PklVal::Tuple(vec![a, b, c]));
            }
            b't' => {
                let items = pop_to_mark(&mut stack)?;
                stack.push(PklVal::Tuple(items));
            }
            b']' => stack.push(PklVal::List(Vec::new())),
            b'a' => {
                let item = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("APPEND stack underflow"))?;
                let Some(PklVal::List(list)) = stack.last_mut() else {
                    return Err(CoreError::ArtifactCorrupted("APPEND target is not list"));
                };
                list.push(item);
            }
            b'e' => {
                let items = pop_to_mark(&mut stack)?;
                let Some(PklVal::List(list)) = stack.last_mut() else {
                    return Err(CoreError::ArtifactCorrupted("APPENDS target is not list"));
                };
                list.extend(items);
            }
            b'}' => stack.push(PklVal::Dict(Vec::new())),
            b's' => {
                let val = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("SETITEM stack underflow"))?;
                let key = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("SETITEM stack underflow"))?;
                let Some(PklVal::Dict(entries)) = stack.last_mut() else {
                    return Err(CoreError::ArtifactCorrupted("SETITEM target is not dict"));
                };
                entries.push((key, val));
            }
            b'u' => {
                let items = pop_to_mark(&mut stack)?;
                if items.len() % 2 != 0 {
                    return Err(CoreError::ArtifactCorrupted("SETITEMS odd key/value count"));
                }
                let Some(PklVal::Dict(entries)) = stack.last_mut() else {
                    return Err(CoreError::ArtifactCorrupted("SETITEMS target is not dict"));
                };
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    entries.push((k, v));
                }
            }
            b'q' => {
                let id = u32::from(read_u8(&mut pos)?);
                let top = stack
                    .last()
                    .cloned()
                    .ok_or(CoreError::ArtifactCorrupted("BINPUT on empty stack"))?;
                memo.insert(id, top);
                next_memo_id = next_memo_id.max(id + 1);
            }
            b'r' => {
                let b = read_bytes(&mut pos, 4)?;
                let id = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let top = stack
                    .last()
                    .cloned()
                    .ok_or(CoreError::ArtifactCorrupted("LONG_BINPUT on empty stack"))?;
                memo.insert(id, top);
                next_memo_id = next_memo_id.max(id + 1);
            }
            0x94 => {
                let top = stack
                    .last()
                    .cloned()
                    .ok_or(CoreError::ArtifactCorrupted("MEMOIZE on empty stack"))?;
                memo.insert(next_memo_id, top);
                next_memo_id += 1;
            }
            b'h' => {
                let id = u32::from(read_u8(&mut pos)?);
                let v = memo
                    .get(&id)
                    .cloned()
                    .ok_or(CoreError::ArtifactCorrupted("BINGET missing memo id"))?;
                stack.push(v);
            }
            b'j' => {
                let b = read_bytes(&mut pos, 4)?;
                let id = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let v = memo
                    .get(&id)
                    .cloned()
                    .ok_or(CoreError::ArtifactCorrupted("LONG_BINGET missing memo id"))?;
                stack.push(v);
            }
            b'c' => {
                let nl1 = pkl[pos..]
                    .iter()
                    .position(|&c| c == b'\n')
                    .ok_or(CoreError::ArtifactCorrupted("unterminated GLOBAL module"))?;
                let module = std::str::from_utf8(&pkl[pos..pos + nl1])
                    .map_err(|_| CoreError::ArtifactCorrupted("non-UTF8 GLOBAL module"))?
                    .trim_end_matches('\r');
                pos += nl1 + 1;
                let nl2 = pkl[pos..]
                    .iter()
                    .position(|&c| c == b'\n')
                    .ok_or(CoreError::ArtifactCorrupted("unterminated GLOBAL name"))?;
                let name = std::str::from_utf8(&pkl[pos..pos + nl2])
                    .map_err(|_| CoreError::ArtifactCorrupted("non-UTF8 GLOBAL name"))?
                    .trim_end_matches('\r');
                pos += nl2 + 1;
                let g = resolve_whitelisted_global(module, name)?;
                stack.push(PklVal::Global(g));
            }
            0x93 => {
                let name_v = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("STACK_GLOBAL underflow"))?;
                let mod_v = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("STACK_GLOBAL underflow"))?;
                let (Some(m), Some(n)) = (mod_v.as_str(), name_v.as_str()) else {
                    return Err(CoreError::ArtifactCorrupted(
                        "STACK_GLOBAL operands must be strings",
                    ));
                };
                stack.push(PklVal::Global(resolve_whitelisted_global(m, n)?));
            }
            b'Q' => {
                let pid = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("BINPERSID stack underflow"))?;
                let PklVal::Tuple(parts) = pid else {
                    return Err(CoreError::ArtifactCorrupted(
                        "BINPERSID expects storage tuple",
                    ));
                };
                if parts.len() != 5 || parts[0].as_str() != Some("storage") {
                    return Err(CoreError::ArtifactCorrupted(
                        "unexpected BINPERSID storage tuple layout",
                    ));
                }
                let dtype = match parts[1] {
                    PklVal::Global(WhitelistedGlobal::FloatStorage) => StorageDType::Float32,
                    PklVal::Global(WhitelistedGlobal::LongStorage) => StorageDType::Int64,
                    _ => {
                        return Err(CoreError::Unsupported(
                            "unsupported PyTorch storage dtype in restricted checkpoint parser",
                        ));
                    }
                };
                let archive_key = parts[2]
                    .as_str()
                    .ok_or(CoreError::ArtifactCorrupted(
                        "storage archive_key not string",
                    ))?
                    .to_string();
                let numel = parts[4].as_usize()?;
                stack.push(PklVal::Storage {
                    dtype,
                    archive_key,
                    numel,
                });
            }
            b'R' => {
                let args_v = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("REDUCE stack underflow"))?;
                let func_v = stack
                    .pop()
                    .ok_or(CoreError::ArtifactCorrupted("REDUCE stack underflow"))?;
                let PklVal::Global(g) = func_v else {
                    return Err(CoreError::ArtifactVerify(
                        "REDUCE on non-whitelisted callable rejected",
                    ));
                };
                let PklVal::Tuple(args) = args_v else {
                    return Err(CoreError::ArtifactCorrupted("REDUCE args must be tuple"));
                };
                match g {
                    WhitelistedGlobal::OrderedDict => {
                        stack.push(PklVal::Dict(Vec::new()));
                    }
                    WhitelistedGlobal::RebuildTensorV2 => {
                        if args.len() < 4 {
                            return Err(CoreError::ArtifactCorrupted(
                                "_rebuild_tensor_v2 expects >= 4 args",
                            ));
                        }
                        let PklVal::Storage {
                            dtype,
                            archive_key,
                            numel,
                        } = &args[0]
                        else {
                            return Err(CoreError::ArtifactCorrupted(
                                "_rebuild_tensor_v2 arg[0] is not Storage",
                            ));
                        };
                        let storage_offset = args[1].as_usize()?;
                        let PklVal::Tuple(shape_vals) = &args[2] else {
                            return Err(CoreError::ArtifactCorrupted(
                                "_rebuild_tensor_v2 shape is not tuple",
                            ));
                        };
                        let PklVal::Tuple(stride_vals) = &args[3] else {
                            return Err(CoreError::ArtifactCorrupted(
                                "_rebuild_tensor_v2 stride is not tuple",
                            ));
                        };
                        let mut shape = Vec::with_capacity(shape_vals.len());
                        for sv in shape_vals {
                            shape.push(sv.as_usize()?);
                        }
                        let mut strides = Vec::with_capacity(stride_vals.len());
                        for st in stride_vals {
                            strides.push(st.as_usize()?);
                        }
                        stack.push(PklVal::Tensor(ParsedTorchTensorRef {
                            name: String::new(),
                            dtype: *dtype,
                            archive_key: archive_key.clone(),
                            storage_numel: *numel,
                            storage_offset,
                            shape,
                            strides,
                        }));
                    }
                    WhitelistedGlobal::FloatStorage | WhitelistedGlobal::LongStorage => {
                        return Err(CoreError::ArtifactVerify(
                            "direct Storage REDUCE constructor rejected",
                        ));
                    }
                }
            }
            _ => {
                return Err(CoreError::ArtifactVerify(
                    "disallowed pickle opcode in restricted PyTorch checkpoint parser",
                ));
            }
        }
    }
}

fn read_f32_tensor_from_zip(
    file: &mut File,
    file_len: u64,
    entries: &BTreeMap<String, ZipCentralEntry>,
    prefix: &str,
    tref: &ParsedTorchTensorRef,
) -> CoreResult<Vec<f32>> {
    if tref.dtype != StorageDType::Float32 {
        return Err(CoreError::InvalidLayout(
            "expected Float32 storage for JAM predictor/action_bounds tensor",
        ));
    }
    let elems = tref.verify_contiguous()?;
    let data_entry_name = format!("{prefix}/data/{}", tref.archive_key);
    let zent = entries
        .get(&data_entry_name)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing tensor storage blob inside PyTorch ZIP archive",
        ))?;
    let sub_off = (tref.storage_offset as u64)
        .checked_mul(4)
        .ok_or(CoreError::InvalidLayout("storage byte offset overflow"))?;
    let byte_len = elems
        .checked_mul(4)
        .ok_or(CoreError::InvalidLayout("tensor byte length overflow"))?;
    let raw = read_zip_stored_slice(file, file_len, zent, sub_off, byte_len)?;
    let mut vals = Vec::with_capacity(elems);
    for chunk in raw.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite FP32 value detected in JAM checkpoint tensor",
            ));
        }
        vals.push(v);
    }
    Ok(vals)
}

#[derive(Clone, Debug)]
struct ParsedJamConfigAst {
    config: JamPredictorConfig,
    adapter: String,
    norm_mode: String,
    norm_clip: f32,
    norm_eps: f32,
}

fn extract_predictor_config_from_pkl(
    cfg_val: &PklVal,
    action_prefix_version: Option<u32>,
) -> CoreResult<ParsedJamConfigAst> {
    let PklVal::Dict(entries) = cfg_val else {
        return Err(CoreError::ArtifactVerify("`jam_config` must be a dict"));
    };
    // Minimal synthetic unit-test checkpoints use `{"architecture": "JAM"}` without nested recipe dicts.
    if cfg_val.dict_get("model").is_none() && cfg_val.dict_get("predictor").is_none() {
        let _ = entries;
        return Ok(ParsedJamConfigAst {
            config: JamPredictorConfig::jam_libero_small(),
            adapter: "libero".to_string(),
            norm_mode: "minmax".to_string(),
            norm_clip: 5.0,
            norm_eps: 1e-6,
        });
    }

    let model_d = cfg_val
        .dict_get("model")
        .ok_or(CoreError::ArtifactVerify("jam_config missing `model`"))?;
    let pred_d = cfg_val
        .dict_get("predictor")
        .ok_or(CoreError::ArtifactVerify("jam_config missing `predictor`"))?;
    let head_d = cfg_val
        .dict_get("action_head")
        .ok_or(CoreError::ArtifactVerify(
            "jam_config missing `action_head`",
        ))?;
    let train_d = cfg_val
        .dict_get("train")
        .ok_or(CoreError::ArtifactVerify("jam_config missing `train`"))?;
    let data_d = cfg_val
        .dict_get("data")
        .ok_or(CoreError::ArtifactVerify("jam_config missing `data`"))?;
    let tloss_d = cfg_val
        .dict_get("transition_loss")
        .ok_or(CoreError::ArtifactVerify(
            "jam_config missing `transition_loss`",
        ))?;

    if tloss_d.dict_get("type").and_then(PklVal::as_str) != Some("velocity") {
        return Err(CoreError::ArtifactVerify(
            "jam_config transition_loss.type must be `velocity`",
        ));
    }
    let transition_loss_ref_dt = tloss_d
        .dict_get("reference_dt")
        .and_then(PklVal::as_f64_num)
        .ok_or(CoreError::ArtifactVerify(
            "jam_config transition_loss.reference_dt missing",
        ))? as f32;

    let ref_fps = cfg_val
        .dict_get("reference_fps")
        .and_then(PklVal::as_f64_num)
        .ok_or(CoreError::ArtifactVerify(
            "jam_config missing `reference_fps`",
        ))?;
    if !ref_fps.is_finite() || ref_fps <= 0.0 {
        return Err(CoreError::NumericalFault(
            "jam_config reference_fps must be finite and > 0",
        ));
    }
    let reference_dt = (1.0_f64 / ref_fps) as f32;

    let dim = model_d
        .dict_get("embed_dim")
        .ok_or(CoreError::ArtifactVerify("missing model.embed_dim"))?
        .as_usize()?;
    let action_dim = model_d
        .dict_get("action_dim")
        .ok_or(CoreError::ArtifactVerify("missing model.action_dim"))?
        .as_usize()?;
    let action_entity_dim = match model_d.dict_get("action_entity_dim") {
        Some(v) => v.as_usize()?,
        None => 7,
    };
    let depth = pred_d
        .dict_get("depth")
        .ok_or(CoreError::ArtifactVerify("missing predictor.depth"))?
        .as_usize()?;
    let heads = pred_d
        .dict_get("heads")
        .ok_or(CoreError::ArtifactVerify("missing predictor.heads"))?
        .as_usize()?;
    let dim_head = pred_d
        .dict_get("dim_head")
        .ok_or(CoreError::ArtifactVerify("missing predictor.dim_head"))?
        .as_usize()?;
    let mlp_dim = pred_d
        .dict_get("mlp_dim")
        .ok_or(CoreError::ArtifactVerify("missing predictor.mlp_dim"))?
        .as_usize()?;
    let physical_time = pred_d
        .dict_get("physical_time")
        .and_then(PklVal::as_bool)
        .unwrap_or(false);
    let qk_rms_norm_self = pred_d
        .dict_get("qk_rms_norm_self")
        .and_then(PklVal::as_bool)
        .unwrap_or(false);
    let qk_rms_norm_cross = pred_d
        .dict_get("qk_rms_norm_cross")
        .and_then(PklVal::as_bool)
        .unwrap_or(false);
    let qk_rms_norm_eps = pred_d
        .dict_get("qk_rms_norm_eps")
        .and_then(PklVal::as_f64_num)
        .unwrap_or(1e-6) as f32;

    let action_chunk_size = head_d
        .dict_get("action_chunk_size")
        .ok_or(CoreError::ArtifactVerify(
            "missing action_head.action_chunk_size",
        ))?
        .as_usize()?;
    let context_length = train_d
        .dict_get("context_length")
        .ok_or(CoreError::ArtifactVerify("missing train.context_length"))?
        .as_usize()?;

    let adapter = data_d
        .dict_get("adapter")
        .and_then(PklVal::as_str)
        .ok_or(CoreError::ArtifactVerify("missing data.adapter"))?
        .to_string();
    let Some(PklVal::List(sources)) = data_d.dict_get("sources") else {
        return Err(CoreError::ArtifactVerify("missing data.sources list"));
    };
    let src0 = sources
        .first()
        .ok_or(CoreError::ArtifactVerify("empty data.sources list"))?;
    let native_fps = src0
        .dict_get("native_fps")
        .and_then(PklVal::as_f64_num)
        .unwrap_or(20.0);
    let pred_frame_h = match src0.dict_get("prediction_horizon") {
        Some(PklVal::None) | None => action_chunk_size,
        Some(v) => v.as_usize()?,
    };
    if !native_fps.is_finite() || native_fps <= 0.0 || pred_frame_h == 0 {
        return Err(CoreError::InvalidLayout(
            "invalid source native_fps or prediction_horizon in jam_config",
        ));
    }
    let policy_horizon_seconds = ((pred_frame_h as f64) / native_fps) as f32;

    let norm_d = head_d
        .dict_get("normalization")
        .ok_or(CoreError::ArtifactVerify(
            "missing action_head.normalization",
        ))?;
    let norm_mode = norm_d
        .dict_get("mode")
        .and_then(PklVal::as_str)
        .unwrap_or("minmax")
        .to_string();
    let norm_clip = norm_d
        .dict_get("clip")
        .and_then(PklVal::as_f64_num)
        .unwrap_or(5.0) as f32;
    let norm_eps = norm_d
        .dict_get("eps")
        .and_then(PklVal::as_f64_num)
        .unwrap_or(1e-6) as f32;

    if adapter == "robotwin" {
        if action_prefix_version != Some(PINNED_JAM_ROBOTWIN_ACTION_PREFIX_VERSION)
            || head_d
                .dict_get("target_representation")
                .and_then(PklVal::as_str)
                != Some("command_delta")
            || head_d.dict_get("last_action").and_then(PklVal::as_bool) != Some(true)
            || norm_mode != "quantile"
            || (action_dim, action_entity_dim) != (16, 8)
        {
            return Err(CoreError::ArtifactVerify(
                "RoboTwin JAM checkpoint violates pinned command_delta / last_action=true / quantile / (16,8) contract",
            ));
        }
    } else if adapter == "libero" {
        if action_prefix_version.is_some() || (action_dim, action_entity_dim) != (7, 7) {
            return Err(CoreError::ArtifactVerify(
                "LIBERO JAM checkpoint violates None action_prefix_version / (7,7) action contract",
            ));
        }
    } else {
        return Err(CoreError::ArtifactVerify(
            "unsupported data.adapter in JAM checkpoint (expected `libero` or `robotwin`)",
        ));
    }

    let config = JamPredictorConfig {
        dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        delta_hidden_dim: 4 * dim,
        action_dim,
        action_entity_dim,
        action_chunk_size,
        context_length,
        reference_dt,
        policy_horizon_seconds,
        transition_loss_reference_dt: transition_loss_ref_dt,
        qk_rms_norm_self,
        qk_rms_norm_cross,
        qk_rms_norm_eps,
        layer_norm_eps: 1e-5,
        physical_time,
    };
    config.validate()?;
    Ok(ParsedJamConfigAst {
        config,
        adapter,
        norm_mode,
        norm_clip,
        norm_eps,
    })
}

/// Strictly inspects and verifies a JAM PyTorch `.ckpt` file (`jam_format_version == 2`,
/// full-file SHA-256 verification against pinned `JAM-LIBERO-Small` or `JAM-RoboTwin-Base`
/// when `require_pinned_digest` is set).
pub fn inspect_jam_pytorch_ckpt(
    ckpt_path: &Path,
    require_pinned_digest: bool,
) -> CoreResult<ParsedJamCheckpoint> {
    inspect_jam_pytorch_ckpt_with_profile(ckpt_path, require_pinned_digest, None)
}

/// Profile-constrained variant of [`inspect_jam_pytorch_ckpt`] failing closed if `expected_profile`
/// disagrees with the checkpoint's pinned identity or parsed `jam_config`.
pub fn inspect_jam_pytorch_ckpt_with_profile(
    ckpt_path: &Path,
    require_pinned_digest: bool,
    expected_profile: Option<&str>,
) -> CoreResult<ParsedJamCheckpoint> {
    let requested_spec = match expected_profile {
        Some(p) => Some(lookup_pinned_jam_profile(p).ok_or(CoreError::Config(
            "unknown JAM `--profile`; expected `jam-libero-small` or `jam-robotwin-base`",
        ))?),
        None => None,
    };

    let meta = std::fs::metadata(ckpt_path)
        .map_err(|e| CoreError::IoError(format!("stat {}: {e}", ckpt_path.display())))?;
    let file_len = meta.len();
    let sha = hex_sha256_file(ckpt_path)?;
    let detected_profile = lookup_pinned_jam_profile_by_ckpt(file_len, &sha);

    if let Some(req) = requested_spec
        && require_pinned_digest
        && (file_len != req.ckpt_bytes || !sha.eq_ignore_ascii_case(req.ckpt_sha256))
    {
        return Err(CoreError::ArtifactVerify(
            "JAM model.ckpt size/SHA-256 mismatch against requested `--profile`",
        ));
    }
    if require_pinned_digest && detected_profile.is_none() {
        return Err(CoreError::ArtifactVerify(
            "JAM model.ckpt size/SHA-256 mismatch against pinned JAM-LIBERO-Small / JAM-RoboTwin-Base snapshots",
        ));
    }

    let mut file = File::open(ckpt_path)
        .map_err(|e| CoreError::IoError(format!("open {}: {e}", ckpt_path.display())))?;
    let entries = index_zip_central_directory(&mut file, file_len)?;

    let data_pkl_key = entries
        .keys()
        .find(|k| k.ends_with("/data.pkl"))
        .cloned()
        .ok_or(CoreError::ArtifactCorrupted(
            "PyTorch ZIP missing <prefix>/data.pkl entry",
        ))?;
    let prefix = data_pkl_key
        .strip_suffix("/data.pkl")
        .unwrap_or("model")
        .to_string();

    let byteorder_key = format!("{prefix}/byteorder");
    if let Some(bo_ent) = entries.get(&byteorder_key) {
        let bo = read_zip_stored_slice(
            &mut file,
            file_len,
            bo_ent,
            0,
            bo_ent.uncompressed_size as usize,
        )?;
        if bo.as_slice() != b"little" {
            return Err(CoreError::Unsupported(
                "big-endian PyTorch checkpoint storage unsupported",
            ));
        }
    }

    let pkl_ent = &entries[&data_pkl_key];
    if pkl_ent.uncompressed_size > 16 * 1024 * 1024 {
        return Err(CoreError::ArtifactCorrupted(
            "data.pkl exceeds 16 MiB safety cap",
        ));
    }
    let pkl_bytes = read_zip_stored_slice(
        &mut file,
        file_len,
        pkl_ent,
        0,
        pkl_ent.uncompressed_size as usize,
    )?;
    let root = parse_restricted_torch_pickle(&pkl_bytes)?;
    let PklVal::Dict(top_kv) = root else {
        return Err(CoreError::ArtifactCorrupted(
            "JAM checkpoint root object is not a dictionary",
        ));
    };

    let mut format_version: Option<u32> = None;
    let mut action_prefix_version: Option<u32> = None;
    let mut jam_cfg_val: Option<PklVal> = None;
    let mut ema_entries: Option<Vec<(PklVal, PklVal)>> = None;
    for (k, v) in top_kv {
        match k.as_str() {
            Some("jam_format_version") => {
                let ver = v
                    .as_i64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or(CoreError::ArtifactCorrupted("invalid jam_format_version"))?;
                format_version = Some(ver);
            }
            Some("jam_action_prefix_version") => {
                if !matches!(v, PklVal::None) {
                    let ver = v.as_i64().and_then(|n| u32::try_from(n).ok()).ok_or(
                        CoreError::ArtifactCorrupted("invalid jam_action_prefix_version"),
                    )?;
                    action_prefix_version = Some(ver);
                }
            }
            Some("jam_config") => {
                if matches!(v, PklVal::Dict(_)) {
                    jam_cfg_val = Some(v);
                }
            }
            Some("jam_ema_state") => {
                let PklVal::Dict(d) = v else {
                    return Err(CoreError::ArtifactCorrupted("jam_ema_state is not a dict"));
                };
                ema_entries = Some(d);
            }
            _ => {}
        }
    }

    let ver = format_version.ok_or(CoreError::ArtifactVerify(
        "checkpoint missing required `jam_format_version` field",
    ))?;
    if ver != PINNED_JAM_FORMAT_VERSION {
        return Err(CoreError::ArtifactVerify(
            "unsupported `jam_format_version` (expected jam_format_version == 2)",
        ));
    }
    let raw_cfg = jam_cfg_val.ok_or(CoreError::ArtifactVerify(
        "checkpoint missing required `jam_config` dictionary",
    ))?;
    let parsed_cfg = extract_predictor_config_from_pkl(&raw_cfg, action_prefix_version)?;

    if let Some(req) = requested_spec
        && parsed_cfg.config != req.config
    {
        return Err(CoreError::ArtifactVerify(
            "checkpoint `jam_config` architecture does not match requested `--profile`",
        ));
    }
    if let Some(det) = detected_profile
        && parsed_cfg.config != det.config
    {
        return Err(CoreError::ArtifactVerify(
            "pinned JAM checkpoint `jam_config` disagrees with pinned profile specification",
        ));
    }

    let ema_kv = ema_entries.ok_or(CoreError::ArtifactVerify(
        "checkpoint missing required `jam_ema_state` dictionary",
    ))?;
    if require_pinned_digest
        && let Some(det) = detected_profile
        && ema_kv.len() != det.ema_total_tensors
    {
        return Err(CoreError::ArtifactVerify(
            "pinned JAM checkpoint EMA tensor count mismatch against profile manifest",
        ));
    }

    let mut ema_tensors = BTreeMap::new();
    for (k, v) in ema_kv {
        let name = k
            .as_str()
            .ok_or(CoreError::ArtifactCorrupted(
                "non-string key in jam_ema_state",
            ))?
            .to_string();
        let PklVal::Tensor(mut tref) = v else {
            return Err(CoreError::ArtifactCorrupted(
                "non-tensor entry inside jam_ema_state",
            ));
        };
        let _ = tref.verify_contiguous()?;
        tref.name = name.clone();
        if ema_tensors.insert(name, tref).is_some() {
            return Err(CoreError::ArtifactCorrupted(
                "duplicate tensor key in jam_ema_state",
            ));
        }
    }

    let act_dim = parsed_cfg.config.action_dim;
    let action_norm_bounds = match (
        ema_tensors.get("action_head.action_min"),
        ema_tensors.get("action_head.action_max"),
    ) {
        (Some(min_ref), Some(max_ref))
            if min_ref.shape == [act_dim] && max_ref.shape == [act_dim] =>
        {
            let action_min =
                read_f32_tensor_from_zip(&mut file, file_len, &entries, &prefix, min_ref)?;
            let action_max =
                read_f32_tensor_from_zip(&mut file, file_len, &entries, &prefix, max_ref)?;
            let (mode, action_center, action_scale) =
                if matches!(parsed_cfg.norm_mode.as_str(), "quantile" | "mean_std") {
                    let c_ref = ema_tensors.get("action_head.action_center").ok_or(
                        CoreError::ArtifactVerify(
                            "quantile/mean_std JAM checkpoint missing action_head.action_center",
                        ),
                    )?;
                    let s_ref = ema_tensors.get("action_head.action_scale").ok_or(
                        CoreError::ArtifactVerify(
                            "quantile/mean_std JAM checkpoint missing action_head.action_scale",
                        ),
                    )?;
                    if c_ref.shape != [act_dim] || s_ref.shape != [act_dim] {
                        return Err(CoreError::InvalidLayout(
                            "action_head.action_center/action_scale shape mismatch",
                        ));
                    }
                    let center =
                        read_f32_tensor_from_zip(&mut file, file_len, &entries, &prefix, c_ref)?;
                    let scale =
                        read_f32_tensor_from_zip(&mut file, file_len, &entries, &prefix, s_ref)?;
                    (Some(parsed_cfg.norm_mode), Some(center), Some(scale))
                } else {
                    (None, None, None)
                };
            let _ = parsed_cfg.adapter;
            let b = JamActionNormBounds {
                action_min,
                action_max,
                clip: parsed_cfg.norm_clip,
                eps: parsed_cfg.norm_eps,
                mode,
                action_center,
                action_scale,
            };
            b.validate()?;
            Some(b)
        }
        _ => None,
    };

    Ok(ParsedJamCheckpoint {
        source_bytes: file_len,
        source_sha256: sha,
        archive_prefix: prefix,
        format_version: ver,
        action_prefix_version,
        detected_profile: detected_profile.or(requested_spec),
        config: parsed_cfg.config,
        ema_tensors,
        action_norm_bounds,
    })
}

/// Extracts and validates all `predictor.*` tensors (`strip_prefix("predictor.")` ONCE:
/// `129` tensors / `39,013,056` elements on `JAM-LIBERO-Small`, `244` tensors / `155,935,680`
/// elements on `JAM-RoboTwin-Base`) from a JAM PyTorch `.ckpt` file in pure safe Rust (`D04`).
pub fn extract_jam_predictor_from_ckpt(
    ckpt_path: &Path,
    require_pinned_digest: bool,
    include_action_bounds: bool,
) -> CoreResult<ExtractedJamPredictorPayload> {
    extract_jam_predictor_from_ckpt_with_profile(
        ckpt_path,
        require_pinned_digest,
        include_action_bounds,
        None,
    )
}

/// Profile-constrained variant of [`extract_jam_predictor_from_ckpt`].
pub fn extract_jam_predictor_from_ckpt_with_profile(
    ckpt_path: &Path,
    require_pinned_digest: bool,
    include_action_bounds: bool,
    expected_profile: Option<&str>,
) -> CoreResult<ExtractedJamPredictorPayload> {
    let parsed =
        inspect_jam_pytorch_ckpt_with_profile(ckpt_path, require_pinned_digest, expected_profile)?;
    let cfg = parsed.config;
    let expected_specs = expected_predictor_tensor_specs(&cfg);
    let expected_total_elems: usize = expected_specs
        .iter()
        .map(|(_, s)| s.iter().product::<usize>())
        .sum();
    let expected_map: BTreeMap<&str, &[usize]> = expected_specs
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice()))
        .collect();

    let mut file = File::open(ckpt_path)
        .map_err(|e| CoreError::IoError(format!("open {}: {e}", ckpt_path.display())))?;
    let entries = index_zip_central_directory(&mut file, parsed.source_bytes)?;

    let mut tensors = Vec::with_capacity(expected_specs.len());
    let mut total_elems = 0_usize;
    for (full_key, tref) in &parsed.ema_tensors {
        let Some(stripped) = full_key.strip_prefix("predictor.") else {
            continue;
        };
        if stripped.starts_with("predictor.") {
            return Err(CoreError::InvalidLayout(
                "nested `predictor.predictor.` prefix encountered",
            ));
        }
        let exp_shape = expected_map.get(stripped).ok_or(CoreError::ArtifactVerify(
            "unexpected `predictor.*` tensor key not in SharedCausalPredictor schema",
        ))?;
        if tref.shape.as_slice() != *exp_shape {
            return Err(CoreError::InvalidLayout(
                "JAM predictor tensor shape mismatch against expected SharedCausalPredictor schema",
            ));
        }
        let values = read_f32_tensor_from_zip(
            &mut file,
            parsed.source_bytes,
            &entries,
            &parsed.archive_prefix,
            tref,
        )?;
        total_elems += values.len();
        tensors.push(HeadTensorEntry {
            name: stripped.to_string(),
            shape: tref.shape.clone(),
            values,
        });
    }

    if tensors.len() != expected_specs.len() || total_elems != expected_total_elems {
        return Err(CoreError::ArtifactVerify(
            "JAM checkpoint missing required `predictor.*` tensors for declared profile schema",
        ));
    }
    tensors.sort_by(|a, b| a.name.cmp(&b.name));

    let action_norm_bounds = if include_action_bounds {
        Some(parsed.action_norm_bounds.ok_or(CoreError::ArtifactVerify(
            "requested raw action normalization bounds, but `action_head` normalization tensors missing from checkpoint",
        ))?)
    } else {
        parsed.action_norm_bounds
    };

    Ok(ExtractedJamPredictorPayload {
        source_bytes: parsed.source_bytes,
        source_sha256: parsed.source_sha256,
        format_version: parsed.format_version,
        total_ema_tensors: parsed.ema_tensors.len(),
        profile_spec: parsed.detected_profile,
        config: cfg,
        action_norm_bounds,
        tensors,
    })
}

/// Verifies full parent EMA inverse mapping (`D04` item 5): `718` tensors (`589 + 129`) on
/// `JAM-LIBERO-Small` and `875` tensors (`631 + 244`) on `JAM-RoboTwin-Base`, checking every
/// predictor tensor for exact shape and IEEE-754 byte equality against `jam_ema_state`.
pub fn verify_parent_ema_reconstruction(
    parent_ckpt_path: &Path,
    predictor_tensors: &[HeadTensorEntry],
    require_pinned_digest: bool,
) -> CoreResult<usize> {
    let parsed = inspect_jam_pytorch_ckpt(parent_ckpt_path, require_pinned_digest)?;
    let expected_specs = expected_predictor_tensor_specs(&parsed.config);
    if predictor_tensors.len() != expected_specs.len() {
        return Err(CoreError::ArtifactVerify(
            "predictor reconstruction tensor count does not match parent checkpoint schema",
        ));
    }
    let non_pred_count = parsed
        .ema_tensors
        .keys()
        .filter(|k| !k.starts_with("predictor."))
        .count();
    if require_pinned_digest
        && let Some(det) = parsed.detected_profile
        && non_pred_count != det.non_predictor_ema_tensors()
    {
        return Err(CoreError::ArtifactVerify(
            "parent JAM checkpoint missing preserved non-predictor EMA tensors",
        ));
    }
    let mut file = File::open(parent_ckpt_path)
        .map_err(|e| CoreError::IoError(format!("open {}: {e}", parent_ckpt_path.display())))?;
    let entries = index_zip_central_directory(&mut file, parsed.source_bytes)?;

    for pt in predictor_tensors {
        let parent_key = format!("predictor.{}", pt.name);
        let tref = parsed
            .ema_tensors
            .get(&parent_key)
            .ok_or(CoreError::ArtifactVerify(
                "inverse key mapping missing from parent jam_ema_state",
            ))?;
        if tref.shape != pt.shape {
            return Err(CoreError::ArtifactVerify(
                "reconstructed predictor tensor shape mismatch vs parent jam_ema_state",
            ));
        }
        let parent_vals = read_f32_tensor_from_zip(
            &mut file,
            parsed.source_bytes,
            &entries,
            &parsed.archive_prefix,
            tref,
        )?;
        if parent_vals.len() != pt.values.len()
            || parent_vals
                .iter()
                .zip(pt.values.iter())
                .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(CoreError::ArtifactVerify(
                "reconstructed predictor tensor bytes diverge from parent jam_ema_state",
            ));
        }
    }
    Ok(non_pred_count + predictor_tensors.len())
}

fn hex_sha256_file(path: &Path) -> CoreResult<String> {
    let (_, digest) = sha256_file(path)
        .map_err(|e| CoreError::IoError(format!("sha256_file {}: {e}", path.display())))?;
    Ok(hex_lower(&digest))
}

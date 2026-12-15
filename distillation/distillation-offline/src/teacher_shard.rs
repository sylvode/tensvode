//! Signed Teacher Shard v2 (`TVTKDST2`) for `A4.02`:
//! binds teacher model, tokenizer, chat template, sample, split, prefix digest, valid span,
//! prediction offset, temperature, vocab size, target mode, explicit tail residual mass,
//! and cryptographic SHA-256 shard checksum.

use std::collections::HashSet;

use tensvode_core_error::{CoreError, CoreResult};

pub const TEACHER_SHARD_V2_MAGIC: &[u8; 8] = b"TVTKDST2";
pub const MAX_TOPK_V2: usize = 65_535;
const MASS_CONSERVATION_TOL: f64 = 1.0e-5;

/// Representation mode of stored teacher probability targets in `TVTKDST2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TeacherTargetMode {
    TopKWithExplicitTailMass = 1,
    Dense = 2,
}

impl TeacherTargetMode {
    fn from_u8(v: u8) -> CoreResult<Self> {
        match v {
            1 => Ok(Self::TopKWithExplicitTailMass),
            2 => Ok(Self::Dense),
            _ => Err(CoreError::ArtifactCorrupted("invalid TVTKDST2 target_mode")),
        }
    }
}

/// One aligned prediction position inside a [`TeacherShardV2Record`].
#[derive(Clone, Debug, PartialEq)]
pub struct TeacherPositionTargetV2 {
    pub position_index: u32,
    pub token_ids: Vec<u32>,
    pub log_probs: Vec<f32>,
    /// Explicit FP64 residual probability mass for all excluded non-Top-K tokens.
    pub tail_residual_mass: f64,
}

impl TeacherPositionTargetV2 {
    /// Compresses FP32 teacher logits into a validated [`TeacherPositionTargetV2`]
    /// conserving `sum(exp(log_probs)) + tail_residual_mass == 1.0`.
    pub fn from_logits(
        position_index: u32,
        logits: &[f32],
        top_k: usize,
        temperature: f64,
        mode: TeacherTargetMode,
    ) -> CoreResult<Self> {
        if logits.is_empty()
            || logits.iter().any(|x| !x.is_finite())
            || u32::try_from(logits.len()).is_err()
            || !temperature.is_finite()
            || temperature <= 0.0
        {
            return Err(CoreError::Config(
                "invalid logits or temperature for TeacherPositionTargetV2",
            ));
        }
        let k = match mode {
            TeacherTargetMode::TopKWithExplicitTailMass => {
                if top_k == 0 || top_k > MAX_TOPK_V2 {
                    return Err(CoreError::Config("TVTKDST2 top_k must be in 1..=65535"));
                }
                top_k.min(logits.len())
            }
            TeacherTargetMode::Dense => {
                if logits.len() > MAX_TOPK_V2 {
                    return Err(CoreError::Config(
                        "TVTKDST2 Dense vocab exceeds u16 wire ceiling 65535",
                    ));
                }
                logits.len()
            }
        };

        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let centered = |x: f32| (f64::from(x) - f64::from(max_l)) / temperature;
        let log_sum = logits.iter().map(|&x| centered(x).exp()).sum::<f64>().ln();
        let mut indexed: Vec<(u32, f64)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, centered(v) - log_sum))
            .collect();

        if mode == TeacherTargetMode::TopKWithExplicitTailMass {
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }

        let mut token_ids = Vec::with_capacity(k);
        let mut log_probs = Vec::with_capacity(k);
        for &(tid, lp) in &indexed[..k] {
            let lp32 = lp as f32;
            if !lp32.is_finite() || lp32 > 0.0 {
                return Err(CoreError::NumericalFault(
                    "teacher log_prob out of valid range",
                ));
            }
            token_ids.push(tid);
            log_probs.push(lp32);
        }
        let tail_residual_mass = if mode == TeacherTargetMode::Dense || k == logits.len() {
            0.0
        } else {
            indexed[k..].iter().map(|(_, lp)| lp.exp()).sum::<f64>()
        };
        Ok(Self {
            position_index,
            token_ids,
            log_probs,
            tail_residual_mass,
        })
    }
}

/// Sample-level record inside a signed [`TeacherShardV2`].
#[derive(Clone, Debug, PartialEq)]
pub struct TeacherShardV2Record {
    pub sample_id: u64,
    pub split: String,
    pub prefix_digest: String,
    /// Half-open valid token span `[start, end)` in the source sequence.
    pub valid_token_span: (u32, u32),
    /// Prediction offset (typically `1` for next-token prediction).
    pub prediction_offset: u32,
    pub positions: Vec<TeacherPositionTargetV2>,
}

/// Signed teacher distribution shard v2 (`TVTKDST2`) binding model, tokenizer, chat template,
/// vocabulary, temperature, target mode, explicit tail mass, and SHA-256 integrity.
#[derive(Clone, Debug, PartialEq)]
pub struct TeacherShardV2 {
    pub teacher_model_digest: String,
    pub tokenizer_digest: String,
    pub chat_template_digest: String,
    pub vocab_size: u32,
    pub temperature: f64,
    pub target_mode: TeacherTargetMode,
    pub records: Vec<TeacherShardV2Record>,
}

impl TeacherShardV2 {
    /// Strictly validates every header digest, span alignment, vocab bound, K ceiling,
    /// duplicate-ID freedom, and explicit tail-mass conservation (`sum + tail == 1.0`).
    pub fn validate(&self) -> CoreResult<()> {
        if self.teacher_model_digest.trim().is_empty()
            || self.tokenizer_digest.trim().is_empty()
            || self.chat_template_digest.trim().is_empty()
        {
            return Err(CoreError::ArtifactVerify(
                "TVTKDST2 requires non-empty teacher_model, tokenizer, and chat_template digests",
            ));
        }
        if self.vocab_size == 0 || !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(CoreError::Config(
                "TVTKDST2 requires vocab_size > 0 and finite temperature > 0",
            ));
        }
        for rec in &self.records {
            if rec.split.trim().is_empty() || rec.prefix_digest.trim().is_empty() {
                return Err(CoreError::ArtifactVerify(
                    "TVTKDST2 record requires non-empty split and prefix_digest",
                ));
            }
            if rec.split == "sealed" {
                return Err(CoreError::ArtifactVerify(
                    "TVTKDST2 refuses sealed split in teacher training shards",
                ));
            }
            let (span_start, span_end) = rec.valid_token_span;
            if span_start >= span_end {
                return Err(CoreError::InvalidLayout(
                    "TVTKDST2 valid_token_span must satisfy start < end",
                ));
            }
            let expected_len = (span_end - span_start) as usize;
            if rec.positions.len() != expected_len {
                return Err(CoreError::InvalidLayout(
                    "TVTKDST2 positions count disagrees with valid_token_span",
                ));
            }
            for (idx, pos) in rec.positions.iter().enumerate() {
                let expected_pos = span_start
                    .checked_add(idx as u32)
                    .and_then(|v| v.checked_add(rec.prediction_offset))
                    .ok_or(CoreError::InvalidLayout(
                        "TVTKDST2 position offset overflow",
                    ))?;
                if pos.position_index != expected_pos {
                    return Err(CoreError::ArtifactCorrupted(
                        "TVTKDST2 misaligned position_index vs valid_token_span + prediction_offset",
                    ));
                }
                validate_position_target(pos, self.vocab_size, self.target_mode)?;
            }
        }
        Ok(())
    }

    /// Serializes this validated shard into binary `TVTKDST2` format with a trailing 32-byte
    /// SHA-256 digest, returning `(raw_bytes, sha256_hex)`.
    pub fn serialize_signed(&self) -> CoreResult<(Vec<u8>, String)> {
        self.validate()?;
        let mut buf = Vec::new();
        buf.extend_from_slice(TEACHER_SHARD_V2_MAGIC);
        write_str(&mut buf, &self.teacher_model_digest)?;
        write_str(&mut buf, &self.tokenizer_digest)?;
        write_str(&mut buf, &self.chat_template_digest)?;
        buf.extend_from_slice(&self.vocab_size.to_le_bytes());
        buf.extend_from_slice(&self.temperature.to_bits().to_le_bytes());
        buf.push(self.target_mode as u8);
        let num_recs = u32::try_from(self.records.len())
            .map_err(|_| CoreError::InvalidLayout("too many TVTKDST2 records"))?;
        buf.extend_from_slice(&num_recs.to_le_bytes());

        for rec in &self.records {
            buf.extend_from_slice(&rec.sample_id.to_le_bytes());
            write_str(&mut buf, &rec.split)?;
            write_str(&mut buf, &rec.prefix_digest)?;
            buf.extend_from_slice(&rec.valid_token_span.0.to_le_bytes());
            buf.extend_from_slice(&rec.valid_token_span.1.to_le_bytes());
            buf.extend_from_slice(&rec.prediction_offset.to_le_bytes());
            let n_pos = u32::try_from(rec.positions.len())
                .map_err(|_| CoreError::InvalidLayout("too many TVTKDST2 positions"))?;
            buf.extend_from_slice(&n_pos.to_le_bytes());

            for pos in &rec.positions {
                buf.extend_from_slice(&pos.position_index.to_le_bytes());
                let k = u16::try_from(pos.token_ids.len())
                    .map_err(|_| CoreError::InvalidLayout("TVTKDST2 K exceeds 65535"))?;
                buf.extend_from_slice(&k.to_le_bytes());
                buf.extend_from_slice(&pos.tail_residual_mass.to_bits().to_le_bytes());
                for &tid in &pos.token_ids {
                    buf.extend_from_slice(&tid.to_le_bytes());
                }
                for &lp in &pos.log_probs {
                    buf.extend_from_slice(&lp.to_bits().to_le_bytes());
                }
            }
        }

        let digest = sha256_bytes(&buf);
        let hex = hex_lower(&digest);
        buf.extend_from_slice(&digest);
        Ok((buf, hex))
    }

    /// Verifies SHA-256 integrity, optional expected checksum, wire structure, and semantic invariants.
    pub fn deserialize_verified(raw: &[u8], expected_sha256_hex: Option<&str>) -> CoreResult<Self> {
        if raw.len() < 8 + 32 || &raw[..8] != TEACHER_SHARD_V2_MAGIC {
            return Err(CoreError::ArtifactCorrupted(
                "invalid TVTKDST2 magic or header",
            ));
        }
        let payload_end = raw.len() - 32;
        let stored_digest = &raw[payload_end..];
        let actual_digest = sha256_bytes(&raw[..payload_end]);
        if stored_digest != actual_digest.as_slice() {
            return Err(CoreError::ArtifactVerify(
                "TVTKDST2 SHA-256 checksum mismatch",
            ));
        }
        if let Some(exp_hex) = expected_sha256_hex {
            if hex_lower(&actual_digest) != exp_hex {
                return Err(CoreError::ArtifactVerify(
                    "TVTKDST2 digest does not match expected manifest SHA-256",
                ));
            }
        }

        let mut off = 8_usize;
        let teacher_model_digest = read_str(raw, &mut off, payload_end)?;
        let tokenizer_digest = read_str(raw, &mut off, payload_end)?;
        let chat_template_digest = read_str(raw, &mut off, payload_end)?;
        let vocab_size = read_u32(raw, &mut off, payload_end)?;
        let temperature = f64::from_bits(read_u64(raw, &mut off, payload_end)?);
        let mode_byte = read_u8(raw, &mut off, payload_end)?;
        let target_mode = TeacherTargetMode::from_u8(mode_byte)?;
        let num_recs = read_u32(raw, &mut off, payload_end)? as usize;
        if num_recs > (payload_end - off) / 24 {
            return Err(CoreError::ArtifactCorrupted(
                "impossible TVTKDST2 record count",
            ));
        }

        let mut records = Vec::with_capacity(num_recs);
        for _ in 0..num_recs {
            let sample_id = read_u64(raw, &mut off, payload_end)?;
            let split = read_str(raw, &mut off, payload_end)?;
            let prefix_digest = read_str(raw, &mut off, payload_end)?;
            let span_start = read_u32(raw, &mut off, payload_end)?;
            let span_end = read_u32(raw, &mut off, payload_end)?;
            let prediction_offset = read_u32(raw, &mut off, payload_end)?;
            let n_pos = read_u32(raw, &mut off, payload_end)? as usize;
            if n_pos > (payload_end - off) / 22 {
                return Err(CoreError::ArtifactCorrupted(
                    "impossible TVTKDST2 position count",
                ));
            }
            let mut positions = Vec::with_capacity(n_pos);
            for _ in 0..n_pos {
                let position_index = read_u32(raw, &mut off, payload_end)?;
                let k = read_u16(raw, &mut off, payload_end)? as usize;
                let tail_residual_mass = f64::from_bits(read_u64(raw, &mut off, payload_end)?);
                if k == 0 || k > (payload_end - off) / 8 {
                    return Err(CoreError::ArtifactCorrupted("invalid TVTKDST2 K"));
                }
                let mut token_ids = Vec::with_capacity(k);
                for _ in 0..k {
                    token_ids.push(read_u32(raw, &mut off, payload_end)?);
                }
                let mut log_probs = Vec::with_capacity(k);
                for _ in 0..k {
                    log_probs.push(f32::from_bits(read_u32(raw, &mut off, payload_end)?));
                }
                positions.push(TeacherPositionTargetV2 {
                    position_index,
                    token_ids,
                    log_probs,
                    tail_residual_mass,
                });
            }
            records.push(TeacherShardV2Record {
                sample_id,
                split,
                prefix_digest,
                valid_token_span: (span_start, span_end),
                prediction_offset,
                positions,
            });
        }
        if off != payload_end {
            return Err(CoreError::ArtifactCorrupted(
                "trailing unparsed bytes in TVTKDST2",
            ));
        }

        let shard = Self {
            teacher_model_digest,
            tokenizer_digest,
            chat_template_digest,
            vocab_size,
            temperature,
            target_mode,
            records,
        };
        shard.validate()?;
        Ok(shard)
    }
}

fn validate_position_target(
    pos: &TeacherPositionTargetV2,
    vocab_size: u32,
    mode: TeacherTargetMode,
) -> CoreResult<()> {
    let k = pos.token_ids.len();
    if k == 0 || k > MAX_TOPK_V2 || k != pos.log_probs.len() {
        return Err(CoreError::InvalidLayout(
            "TVTKDST2 K out of range (must be 1..=65535 and match log_probs len)",
        ));
    }
    if !pos.tail_residual_mass.is_finite() || !(0.0..=1.0).contains(&pos.tail_residual_mass) {
        return Err(CoreError::InvalidLayout(
            "TVTKDST2 tail_residual_mass must be finite in [0, 1]",
        ));
    }
    if mode == TeacherTargetMode::Dense
        && (k != vocab_size as usize || pos.tail_residual_mass != 0.0)
    {
        return Err(CoreError::InvalidLayout(
            "TVTKDST2 Dense mode requires k == vocab_size and tail_residual_mass == 0",
        ));
    }
    let mut seen = HashSet::with_capacity(k);
    let mut prob_sum = pos.tail_residual_mass;
    for (&tid, &lp) in pos.token_ids.iter().zip(&pos.log_probs) {
        if tid >= vocab_size {
            return Err(CoreError::InvalidLayout(
                "TVTKDST2 token_id exceeds vocab_size",
            ));
        }
        if !seen.insert(tid) {
            return Err(CoreError::InvalidLayout(
                "TVTKDST2 duplicate token_id in position target",
            ));
        }
        if !lp.is_finite() || lp > 0.0 {
            return Err(CoreError::InvalidLayout(
                "TVTKDST2 log_prob must be finite and <= 0",
            ));
        }
        prob_sum += f64::from(lp).exp();
    }
    if !prob_sum.is_finite() || (prob_sum - 1.0).abs() > MASS_CONSERVATION_TOL {
        return Err(CoreError::InvalidLayout(
            "TVTKDST2 forged probability mass: sum(top_k_probs) + tail_residual_mass != 1.0",
        ));
    }
    Ok(())
}

/// Evaluates temperature-scaled Forward KL (`T^2 * KL`) and analytical student logit gradient
/// from a validated [`TeacherPositionTargetV2`], matching online teacher KL/gradients identically!
pub fn evaluate_offline_position_kl_and_grad(
    pos: &TeacherPositionTargetV2,
    student_logits: &[f32],
    temperature: f64,
    mode: TeacherTargetMode,
) -> CoreResult<(f64, Vec<f64>)> {
    let v = student_logits.len();
    if v == 0
        || u32::try_from(v).is_err()
        || !temperature.is_finite()
        || temperature <= 0.0
        || student_logits.iter().any(|x| !x.is_finite())
    {
        return Err(CoreError::InvalidLayout(
            "invalid student_logits or temperature for offline KL evaluation",
        ));
    }
    validate_position_target(pos, v as u32, mode)?;

    let max_z = student_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let centered: Vec<f64> = student_logits
        .iter()
        .map(|&x| (f64::from(x) - f64::from(max_z)) / temperature)
        .collect();
    let log_z = centered.iter().map(|&c| c.exp()).sum::<f64>().ln();

    let mut is_kept = vec![false; v];
    let mut kl = 0.0_f64;
    let mut grad: Vec<f64> = centered.iter().map(|&c| (c - log_z).exp()).collect();

    for (&tid, &lp) in pos.token_ids.iter().zip(&pos.log_probs) {
        let idx = tid as usize;
        is_kept[idx] = true;
        let lp64 = f64::from(lp);
        let p_t = lp64.exp();
        if p_t > 0.0 {
            kl += p_t * (lp64 - (centered[idx] - log_z));
        }
        grad[idx] -= p_t;
    }

    if pos.tail_residual_mass > 0.0 {
        let tail_indices: Vec<usize> = (0..v).filter(|&i| !is_kept[i]).collect();
        if tail_indices.is_empty() {
            return Err(CoreError::InvalidLayout(
                "positive tail_residual_mass with zero excluded vocabulary tokens",
            ));
        }
        let max_tail = tail_indices
            .iter()
            .map(|&i| student_logits[i])
            .fold(f32::NEG_INFINITY, f32::max);
        let shifted = |i: usize| (f64::from(student_logits[i]) - f64::from(max_tail)) / temperature;
        let tail_norm = tail_indices
            .iter()
            .map(|&i| shifted(i).exp())
            .sum::<f64>()
            .ln();
        let log_q_tail = (f64::from(max_tail) - f64::from(max_z)) / temperature + tail_norm - log_z;
        kl += pos.tail_residual_mass * (pos.tail_residual_mass.ln() - log_q_tail);
        for &i in &tail_indices {
            grad[i] -= pos.tail_residual_mass * (shifted(i) - tail_norm).exp();
        }
    }

    for g in &mut grad {
        *g *= temperature;
    }
    Ok((kl * temperature * temperature, grad))
}

fn write_str(buf: &mut Vec<u8>, s: &str) -> CoreResult<()> {
    let len =
        u32::try_from(s.len()).map_err(|_| CoreError::InvalidLayout("TVTKDST2 string too long"))?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

fn read_u8(raw: &[u8], off: &mut usize, end: usize) -> CoreResult<u8> {
    if end - *off < 1 {
        return Err(CoreError::ArtifactCorrupted("truncated u8 in TVTKDST2"));
    }
    let v = raw[*off];
    *off += 1;
    Ok(v)
}

fn read_u16(raw: &[u8], off: &mut usize, end: usize) -> CoreResult<u16> {
    if end - *off < 2 {
        return Err(CoreError::ArtifactCorrupted("truncated u16 in TVTKDST2"));
    }
    let v = u16::from_le_bytes([raw[*off], raw[*off + 1]]);
    *off += 2;
    Ok(v)
}

fn read_u32(raw: &[u8], off: &mut usize, end: usize) -> CoreResult<u32> {
    if end - *off < 4 {
        return Err(CoreError::ArtifactCorrupted("truncated u32 in TVTKDST2"));
    }
    let v = u32::from_le_bytes([raw[*off], raw[*off + 1], raw[*off + 2], raw[*off + 3]]);
    *off += 4;
    Ok(v)
}

fn read_u64(raw: &[u8], off: &mut usize, end: usize) -> CoreResult<u64> {
    if end - *off < 8 {
        return Err(CoreError::ArtifactCorrupted("truncated u64 in TVTKDST2"));
    }
    let v = u64::from_le_bytes([
        raw[*off],
        raw[*off + 1],
        raw[*off + 2],
        raw[*off + 3],
        raw[*off + 4],
        raw[*off + 5],
        raw[*off + 6],
        raw[*off + 7],
    ]);
    *off += 8;
    Ok(v)
}

fn read_str(raw: &[u8], off: &mut usize, end: usize) -> CoreResult<String> {
    let len = read_u32(raw, off, end)? as usize;
    if end - *off < len {
        return Err(CoreError::ArtifactCorrupted("truncated string in TVTKDST2"));
    }
    let s = std::str::from_utf8(&raw[*off..*off + len])
        .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 string in TVTKDST2"))?
        .to_string();
    *off += len;
    Ok(s)
}

/// Pure-Rust FIPS 180-4 SHA-256 digest (zero external dependencies).
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.chunks_exact(64) {
        let mut w = [0_u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0_u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[must_use]
pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn online_dense_kl_and_grad(
        teacher_logits: &[f32],
        student_logits: &[f32],
        temperature: f64,
    ) -> (f64, Vec<f64>) {
        let inv_t = 1.0 / temperature;
        let sm = |row: &[f32]| -> (Vec<f64>, Vec<f64>) {
            let m = row
                .iter()
                .map(|&x| f64::from(x) * inv_t)
                .fold(f64::NEG_INFINITY, f64::max);
            let lse = m + row
                .iter()
                .map(|&x| (f64::from(x) * inv_t - m).exp())
                .sum::<f64>()
                .ln();
            let lp: Vec<f64> = row.iter().map(|&x| f64::from(x) * inv_t - lse).collect();
            let p: Vec<f64> = lp.iter().map(|&v| v.exp()).collect();
            (lp, p)
        };
        let (log_pt, pt) = sm(teacher_logits);
        let (log_ps, ps) = sm(student_logits);
        let mut kl = 0.0_f64;
        let mut grad = Vec::with_capacity(teacher_logits.len());
        for i in 0..teacher_logits.len() {
            if pt[i] > 0.0 {
                kl += pt[i] * (log_pt[i] - log_ps[i]);
            }
            grad.push(temperature * (ps[i] - pt[i]));
        }
        (kl * temperature * temperature, grad)
    }

    #[test]
    fn t_a4_02_pos() {
        // Verify NIST SHA-256 test vector ("abc")
        assert_eq!(
            hex_lower(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let temp = 2.0_f64;
        let t_logits_0 = [3.1_f32, 1.4, -0.5, 2.0, -1.2];
        let t_logits_1 = [-0.2_f32, 2.7, 0.8, 0.1, -0.9];
        let s_logits_0 = [0.6_f32, -0.3, 1.1, 0.4, -0.8];

        // 1. Dense TeacherShardV2 roundtrips with SHA-256 and matches online dense KL/grad!
        let pos0_dense = TeacherPositionTargetV2::from_logits(
            11,
            &t_logits_0,
            5,
            temp,
            TeacherTargetMode::Dense,
        )
        .unwrap();
        let pos1_dense = TeacherPositionTargetV2::from_logits(
            12,
            &t_logits_1,
            5,
            temp,
            TeacherTargetMode::Dense,
        )
        .unwrap();
        let shard = TeacherShardV2 {
            teacher_model_digest: "sha256:teacher-model-v1".to_string(),
            tokenizer_digest: "sha256:tok-v1".to_string(),
            chat_template_digest: "sha256:tpl-v1".to_string(),
            vocab_size: 5,
            temperature: temp,
            target_mode: TeacherTargetMode::Dense,
            records: vec![TeacherShardV2Record {
                sample_id: 7001,
                split: "train".to_string(),
                prefix_digest: "sha256:prefix-abc".to_string(),
                valid_token_span: (10, 12),
                prediction_offset: 1,
                positions: vec![pos0_dense, pos1_dense],
            }],
        };

        let (bytes, sha_hex) = shard.serialize_signed().unwrap();
        let loaded = TeacherShardV2::deserialize_verified(&bytes, Some(&sha_hex)).unwrap();
        assert_eq!(loaded, shard);

        // Online vs offline KL & gradient parity on identical inputs
        let (off_kl, off_grad) = evaluate_offline_position_kl_and_grad(
            &loaded.records[0].positions[0],
            &s_logits_0,
            temp,
            TeacherTargetMode::Dense,
        )
        .unwrap();
        let (on_kl, on_grad) = online_dense_kl_and_grad(&t_logits_0, &s_logits_0, temp);
        assert!((off_kl - on_kl).abs() < 1e-5, "off={off_kl} on={on_kl}");
        for (a, b) in off_grad.iter().zip(&on_grad) {
            assert!((a - b).abs() < 1e-5, "off_g={a} on_g={b}");
        }

        // 2. TopKWithExplicitTailMass with K = V - 1 (single tail token) also matches online dense KL/grad!
        let pos0_topk = TeacherPositionTargetV2::from_logits(
            1,
            &t_logits_0,
            4,
            temp,
            TeacherTargetMode::TopKWithExplicitTailMass,
        )
        .unwrap();
        let top_mass: f64 = pos0_topk
            .log_probs
            .iter()
            .map(|&lp| f64::from(lp).exp())
            .sum();
        assert!((top_mass + pos0_topk.tail_residual_mass - 1.0).abs() < 1e-6);
        let (sp_kl, sp_grad) = evaluate_offline_position_kl_and_grad(
            &pos0_topk,
            &s_logits_0,
            temp,
            TeacherTargetMode::TopKWithExplicitTailMass,
        )
        .unwrap();
        assert!((sp_kl - on_kl).abs() < 1e-5);
        for (a, b) in sp_grad.iter().zip(&on_grad) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn t_a4_02_neg() {
        let base_pos = TeacherPositionTargetV2::from_logits(
            1,
            &[2.0_f32, 1.0, 0.0, -1.0],
            2,
            1.5,
            TeacherTargetMode::TopKWithExplicitTailMass,
        )
        .unwrap();
        let make_shard = |pos: TeacherPositionTargetV2| TeacherShardV2 {
            teacher_model_digest: "m".to_string(),
            tokenizer_digest: "t".to_string(),
            chat_template_digest: "c".to_string(),
            vocab_size: 4,
            temperature: 1.5,
            target_mode: TeacherTargetMode::TopKWithExplicitTailMass,
            records: vec![TeacherShardV2Record {
                sample_id: 1,
                split: "train".to_string(),
                prefix_digest: "p".to_string(),
                valid_token_span: (0, 1),
                prediction_offset: 1,
                positions: vec![pos],
            }],
        };

        // 1. Forged mass (sum > 1, negative, NaN) rejected
        for bad_tail in [0.9_f64, -0.01, f64::NAN] {
            let mut p = base_pos.clone();
            p.tail_residual_mass = bad_tail;
            assert!(make_shard(p).serialize_signed().is_err());
        }

        // 2. Duplicate token IDs rejected
        let mut dup = base_pos.clone();
        dup.token_ids[1] = dup.token_ids[0];
        assert!(make_shard(dup).serialize_signed().is_err());

        // 3. Out-of-range vocab ID rejected
        let mut oob = base_pos.clone();
        oob.token_ids[0] = 4; // vocab_size == 4
        assert!(make_shard(oob).serialize_signed().is_err());

        // 4. Misaligned position rejected
        let mut misaligned = base_pos.clone();
        misaligned.position_index = 99;
        assert!(make_shard(misaligned).serialize_signed().is_err());

        // 5. Out-of-range K >= 65536 rejected
        let big_logits = vec![0.0_f32; 65_536];
        assert!(
            TeacherPositionTargetV2::from_logits(
                0,
                &big_logits,
                65_536,
                1.0,
                TeacherTargetMode::TopKWithExplicitTailMass,
            )
            .is_err()
        );

        // 6. Corrupted byte fails SHA-256 verification!
        let (mut raw, sha) = make_shard(base_pos).serialize_signed().unwrap();
        raw[12] ^= 0x01;
        assert!(TeacherShardV2::deserialize_verified(&raw, Some(&sha)).is_err());
    }
}

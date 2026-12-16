//! Zero-copy read-only Ollama local model discovery.
//!
//! Inspects `$OLLAMA_MODELS` or `~/.ollama/models` strictly read-only, parses OCI
//! manifests under `manifests/<registry>/<namespace>/<model>/<tag>`, locates the
//! `application/vnd.ollama.image.model` layer, validates its `sha256:<hex>` digest
//! against path traversal, and resolves it directly to `blobs/sha256-<hex>` after
//! checking `GGUF` magic bytes -- without copying or modifying a single byte.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use tensvode_core_error::{CoreError, CoreResult};

/// OCI media type used by Ollama manifests for the GGUF model weight blob layer.
pub const OLLAMA_MODEL_LAYER_MEDIA_TYPE: &str = "application/vnd.ollama.image.model";

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
const MAX_WALK_DEPTH: usize = 8;
const MAX_JSON_DEPTH: usize = 32;

/// A locally discovered Ollama model whose GGUF weight blob was verified read-only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredOllamaModel {
    pub name: String,
    pub tag: String,
    pub manifest_path: PathBuf,
    pub gguf_blob_path: PathBuf,
    pub size_bytes: u64,
    pub digest: String,
    pub is_gguf: bool,
}

impl DiscoveredOllamaModel {
    /// Returns the canonical `<name>:<tag>` reference (e.g., `library/qwen4:35b-a3b`).
    #[must_use]
    pub fn display_ref(&self) -> String {
        format!("{}:{}", self.name, self.tag)
    }
}

/// Returns the default Ollama models root directory (`$OLLAMA_MODELS` or `~/.ollama/models`)
/// without creating or modifying any filesystem paths.
#[must_use]
pub fn default_ollama_models_dir() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("OLLAMA_MODELS") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    for env_key in ["HOME", "USERPROFILE"] {
        if let Ok(home) = std::env::var(env_key) {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed).join(".ollama").join("models"));
            }
        }
    }
    None
}

/// Discovers all valid local Ollama GGUF models in the default Ollama models directory
/// (`$OLLAMA_MODELS` or `~/.ollama/models`) strictly read-only.
#[must_use]
pub fn discover_default_ollama_models() -> Vec<DiscoveredOllamaModel> {
    default_ollama_models_dir()
        .map(|root| discover_ollama_models_in(&root))
        .unwrap_or_default()
}

/// Discovers all valid local Ollama GGUF models under `models_root` strictly read-only.
///
/// Manifests with malformed JSON, path-traversal digests, missing blobs, or non-GGUF blobs
/// are safely skipped.
#[must_use]
pub fn discover_ollama_models_in(models_root: &Path) -> Vec<DiscoveredOllamaModel> {
    let manifests_root = models_root.join("manifests");
    let blobs_root = models_root.join("blobs");
    if !manifests_root.is_dir() || !blobs_root.is_dir() {
        return Vec::new();
    }

    let mut manifest_files = Vec::new();
    collect_manifest_files_readonly(&manifests_root, 0, &mut manifest_files);

    let mut discovered = Vec::new();
    for manifest_path in manifest_files {
        let Some((name, tag)) = parse_manifest_name_and_tag(&manifests_root, &manifest_path) else {
            continue;
        };
        if let Ok((gguf_blob_path, digest, size_bytes)) =
            resolve_manifest_against_blobs(&manifest_path, &blobs_root)
        {
            discovered.push(DiscoveredOllamaModel {
                name,
                tag,
                manifest_path,
                gguf_blob_path,
                size_bytes,
                digest,
                is_gguf: true,
            });
        }
    }

    discovered.sort_by(|a, b| {
        (&a.name, &a.tag, &a.manifest_path).cmp(&(&b.name, &b.tag, &b.manifest_path))
    });
    discovered
}

/// Resolves an explicit Ollama manifest file path (or an Ollama model reference such as
/// `library/qwen4:35b-a3b`, `qwen4:35b-a3b`, or `ollama:qwen4:35b-a3b`) directly to its
/// underlying GGUF blob path without copying or modifying a single byte.
pub fn resolve_ollama_manifest_gguf(manifest_or_ref: &Path) -> CoreResult<PathBuf> {
    if manifest_or_ref.is_file() {
        let blobs_root = locate_blobs_dir_for_manifest(manifest_or_ref)?;
        let (blob_path, _, _) = resolve_manifest_against_blobs(manifest_or_ref, &blobs_root)?;
        return Ok(blob_path);
    }
    if manifest_or_ref.is_dir() {
        return Err(CoreError::Config(
            "expected an Ollama manifest file path or model reference, got directory",
        ));
    }
    let Some(ref_str) = manifest_or_ref.to_str() else {
        return Err(CoreError::Config(
            "Ollama manifest path or model reference is not valid UTF-8",
        ));
    };
    let Some(default_root) = default_ollama_models_dir() else {
        return Err(CoreError::Config(
            "Ollama manifest file does not exist and no default Ollama models directory is configured",
        ));
    };
    resolve_ollama_ref_in(&default_root, ref_str)
}

/// Resolves an Ollama model reference (e.g. `library/qwen4:35b-a3b`, `qwen4:35b-a3b`,
/// `ollama:qwen4:35b-a3b`, or `qwen4` implying `:latest`) inside an explicit `models_root`
/// strictly read-only.
pub fn resolve_ollama_ref_in(models_root: &Path, model_ref: &str) -> CoreResult<PathBuf> {
    let trimmed = model_ref.trim();
    let stripped = trimmed
        .strip_prefix("ollama://")
        .or_else(|| trimmed.strip_prefix("ollama:"))
        .unwrap_or(trimmed)
        .trim();
    if stripped.is_empty()
        || stripped.contains("..")
        || stripped.contains('\\')
        || stripped.starts_with('/')
    {
        return Err(CoreError::Config("invalid Ollama model reference"));
    }

    let (raw_name, raw_tag) = match stripped.rsplit_once(':') {
        Some((n, t)) if !n.is_empty() && !t.is_empty() && !t.contains('/') => (n, t),
        Some(_) => {
            return Err(CoreError::Config(
                "invalid Ollama model reference tag syntax",
            ));
        }
        None => (stripped, "latest"),
    };

    let models = discover_ollama_models_in(models_root);
    let lib_candidate = if raw_name.contains('/') {
        None
    } else {
        Some(format!("library/{raw_name}"))
    };
    for model in models {
        if model.tag != raw_tag {
            continue;
        }
        if model.name == raw_name
            || lib_candidate
                .as_deref()
                .is_some_and(|cand| model.name == cand)
        {
            return Ok(model.gguf_blob_path);
        }
    }
    Err(CoreError::Config(
        "Ollama model reference not found in local Ollama store",
    ))
}

fn collect_manifest_files_readonly(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > MAX_WALK_DEPTH {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let name = entry.file_name();
        if name.to_str().is_some_and(|s| s.starts_with('.')) {
            continue;
        }
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if ft.is_dir() {
            collect_manifest_files_readonly(&path, depth + 1, out);
        } else if ft.is_file() {
            out.push(path);
        }
    }
}

fn parse_manifest_name_and_tag(
    manifests_root: &Path,
    manifest_path: &Path,
) -> Option<(String, String)> {
    let rel = manifest_path.strip_prefix(manifests_root).ok()?;
    let mut parts: Vec<&str> = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(os) => {
                let s = os.to_str()?;
                if s.is_empty() || s.starts_with('.') {
                    return None;
                }
                parts.push(s);
            }
            _ => return None,
        }
    }
    // Standard Ollama layout: manifests/<registry>/<namespace>/<model>/<tag>.
    if parts.len() == 4 {
        Some((format!("{}/{}", parts[1], parts[2]), parts[3].to_string()))
    } else if parts.len() == 3 {
        Some((format!("{}/{}", parts[0], parts[1]), parts[2].to_string()))
    } else if parts.len() > 4 {
        let tag = (*parts.last()?).to_string();
        let name = parts[1..parts.len() - 1].join("/");
        Some((name, tag))
    } else {
        None
    }
}

fn locate_blobs_dir_for_manifest(manifest_path: &Path) -> CoreResult<PathBuf> {
    for ancestor in manifest_path.ancestors().skip(1) {
        if ancestor.file_name().and_then(|n| n.to_str()) == Some("manifests") {
            if let Some(root) = ancestor.parent() {
                let blobs = root.join("blobs");
                if blobs.is_dir() {
                    return Ok(blobs);
                }
                return Err(CoreError::IoError(format!(
                    "Ollama blobs directory not found at {}",
                    blobs.display()
                )));
            }
        }
    }
    if let Some(default_root) = default_ollama_models_dir() {
        let blobs = default_root.join("blobs");
        if blobs.is_dir() {
            return Ok(blobs);
        }
    }
    Err(CoreError::Config(
        "could not locate sibling Ollama blobs directory for manifest",
    ))
}

fn validate_sha256_digest_to_blob_name(digest: &str) -> CoreResult<String> {
    let Some(hex) = digest.strip_prefix("sha256:") else {
        return Err(CoreError::ArtifactVerify(
            "Ollama model layer digest must use sha256:<hex> format",
        ));
    };
    if hex.is_empty() || hex.len() > 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(CoreError::ArtifactVerify(
            "Ollama model layer digest contains invalid or unsafe characters",
        ));
    }
    let blob_name = format!("sha256-{hex}");
    let mut comps = Path::new(&blob_name).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(blob_name),
        _ => Err(CoreError::ArtifactVerify(
            "Ollama blob filename failed path-safety verification",
        )),
    }
}

fn resolve_manifest_against_blobs(
    manifest_path: &Path,
    blobs_root: &Path,
) -> CoreResult<(PathBuf, String, u64)> {
    let meta = fs::metadata(manifest_path).map_err(|e| CoreError::IoError(e.to_string()))?;
    if !meta.is_file() {
        return Err(CoreError::Config("Ollama manifest path is not a file"));
    }
    if meta.len() > MAX_MANIFEST_BYTES {
        return Err(CoreError::ArtifactCorrupted(
            "Ollama manifest exceeds maximum allowed size",
        ));
    }
    let raw = fs::read_to_string(manifest_path).map_err(|e| CoreError::IoError(e.to_string()))?;
    let digest = extract_ollama_model_digest(&raw)?;
    let blob_name = validate_sha256_digest_to_blob_name(&digest)?;
    let blob_path = blobs_root.join(&blob_name);

    let mut file = File::open(&blob_path).map_err(|e| {
        CoreError::IoError(format!(
            "Ollama model blob {} could not be opened: {e}",
            blob_path.display()
        ))
    })?;
    let blob_meta = file
        .metadata()
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    if !blob_meta.is_file() {
        return Err(CoreError::ArtifactCorrupted(
            "Ollama model blob path is not a regular file",
        ));
    }

    // Verify canonical path containment inside `blobs_root` to prevent symlink escapes.
    if let (Ok(canon_blobs), Ok(canon_blob)) =
        (fs::canonicalize(blobs_root), fs::canonicalize(&blob_path))
    {
        if !canon_blob.starts_with(&canon_blobs) {
            return Err(CoreError::ArtifactVerify(
                "Ollama model blob resolves outside blobs directory",
            ));
        }
    }

    let mut magic = [0_u8; 4];
    file.read_exact(&mut magic).map_err(|_| {
        CoreError::ArtifactCorrupted("Ollama model blob is smaller than 4-byte GGUF header")
    })?;
    if &magic != GGUF_MAGIC {
        return Err(CoreError::ArtifactCorrupted(
            "Ollama model blob does not start with GGUF magic bytes",
        ));
    }

    Ok((blob_path, digest, blob_meta.len()))
}

fn extract_ollama_model_digest(manifest_json: &str) -> CoreResult<String> {
    let mut parser = MiniJsonParser::new(manifest_json);
    let root = parser.parse_value(0).ok_or(CoreError::ArtifactCorrupted(
        "failed to parse Ollama OCI manifest JSON",
    ))?;
    parser.skip_ws();
    if parser.pos != parser.src.len() {
        return Err(CoreError::ArtifactCorrupted(
            "trailing characters after Ollama OCI manifest JSON",
        ));
    }

    let MiniJson::Object(fields) = root else {
        return Err(CoreError::ArtifactCorrupted(
            "Ollama OCI manifest root must be a JSON object",
        ));
    };
    let layers = fields
        .iter()
        .find_map(|(k, v)| {
            if k == "layers" {
                match v {
                    MiniJson::Array(items) => Some(items),
                    _ => None,
                }
            } else {
                None
            }
        })
        .ok_or(CoreError::ArtifactCorrupted(
            "Ollama OCI manifest missing layers array",
        ))?;

    for layer in layers {
        let MiniJson::Object(layer_fields) = layer else {
            continue;
        };
        let is_model_layer = layer_fields.iter().any(|(k, v)| {
            k == "mediaType"
                && matches!(v, MiniJson::String(mt) if mt == OLLAMA_MODEL_LAYER_MEDIA_TYPE)
        });
        if !is_model_layer {
            continue;
        }
        let digest = layer_fields.iter().find_map(|(k, v)| {
            if k == "digest" {
                match v {
                    MiniJson::String(d) => Some(d.clone()),
                    _ => None,
                }
            } else {
                None
            }
        });
        if let Some(d) = digest {
            return Ok(d);
        }
        return Err(CoreError::ArtifactCorrupted(
            "Ollama model layer missing digest field",
        ));
    }

    Err(CoreError::Config(
        "Ollama OCI manifest does not contain an application/vnd.ollama.image.model layer",
    ))
}

// ============================================================================
// Minimal Zero-Dependency Strict JSON Parser for OCI Manifests
// ============================================================================

enum MiniJson {
    Null,
    Bool,
    Number,
    String(String),
    Array(Vec<MiniJson>),
    Object(Vec<(String, MiniJson)>),
}

struct MiniJsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> MiniJsonParser<'a> {
    const fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self, depth: usize) -> Option<MiniJson> {
        if depth > MAX_JSON_DEPTH {
            return None;
        }
        self.skip_ws();
        let b = *self.src.get(self.pos)?;
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(MiniJson::String),
            b't' => self.consume_lit(b"true").map(|()| MiniJson::Bool),
            b'f' => self.consume_lit(b"false").map(|()| MiniJson::Bool),
            b'n' => self.consume_lit(b"null").map(|()| MiniJson::Null),
            b'-' | b'0'..=b'9' => self.parse_number().map(|()| MiniJson::Number),
            _ => None,
        }
    }

    fn consume_lit(&mut self, lit: &[u8]) -> Option<()> {
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Some(())
        } else {
            None
        }
    }

    fn parse_object(&mut self, depth: usize) -> Option<MiniJson> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut fields = Vec::new();
        if self.src.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Some(MiniJson::Object(fields));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.src.get(self.pos) != Some(&b':') {
                return None;
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            fields.push((key, val));
            self.skip_ws();
            match self.src.get(self.pos)? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(MiniJson::Object(fields));
                }
                _ => return None,
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Option<MiniJson> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.src.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Some(MiniJson::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.src.get(self.pos)? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(MiniJson::Array(items));
                }
                _ => return None,
            }
        }
    }

    fn parse_string(&mut self) -> Option<String> {
        if self.src.get(self.pos) != Some(&b'"') {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Some(out);
            }
            if b < 0x20 {
                return None;
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.src.get(self.pos)?;
                self.pos += 1;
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
                        let cp = self.parse_hex4()?;
                        let ch = char::from_u32(u32::from(cp))?;
                        out.push(ch);
                    }
                    _ => return None,
                }
            } else {
                let rest = std::str::from_utf8(&self.src[self.pos..]).ok()?;
                let ch = rest.chars().next()?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        None
    }

    fn parse_hex4(&mut self) -> Option<u16> {
        if self.pos + 4 > self.src.len() {
            return None;
        }
        let s = std::str::from_utf8(&self.src[self.pos..self.pos + 4]).ok()?;
        let v = u16::from_str_radix(s, 16).ok()?;
        self.pos += 4;
        Some(v)
    }

    fn parse_number(&mut self) -> Option<()> {
        if self.src.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        let start = self.pos;
        if self.src.get(self.pos) == Some(&b'0') {
            self.pos += 1;
        } else {
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if self.pos == start {
            return None;
        }
        if self.src.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return None;
            }
        }
        if matches!(self.src.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.src.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return None;
            }
        }
        Some(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn make_temp_ollama_root(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tv_ollama_discovery_{label}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("blobs")).unwrap();
        dir
    }

    fn write_manifest(root: &Path, rel_manifest: &str, digest: &str, media_type: &str) -> PathBuf {
        let p = root.join("manifests").join(rel_manifest);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        let body = format!(
            concat!(
                "{{\n",
                "  \"schemaVersion\": 2,\n",
                "  \"mediaType\": \"application/vnd.docker.distribution.manifest.v2+json\",\n",
                "  \"config\": {{ \"mediaType\": \"application/vnd.docker.container.image.v1+json\", \"digest\": \"sha256:0000\", \"size\": 64 }},\n",
                "  \"layers\": [\n",
                "    {{ \"mediaType\": \"application/vnd.ollama.image.license\", \"digest\": \"sha256:1111\", \"size\": 32 }},\n",
                "    {{ \"size\": 4096, \"digest\": \"{digest}\", \"mediaType\": \"{media_type}\" }}\n",
                "  ]\n",
                "}}\n"
            ),
            digest = digest,
            media_type = media_type
        );
        fs::write(&p, body).unwrap();
        p
    }

    #[test]
    fn discovers_gguf_zero_copy_and_rejects_traversal_non_gguf_and_missing_blobs() {
        let root = make_temp_ollama_root("synthetic");

        // 1. Valid GGUF model: library/qwen4:35b-a3b
        let valid_hex = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let valid_digest = format!("sha256:{valid_hex}");
        let valid_blob = root.join("blobs").join(format!("sha256-{valid_hex}"));
        let mut gguf_bytes = b"GGUF".to_vec();
        gguf_bytes.extend_from_slice(&[3_u8, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
        fs::write(&valid_blob, &gguf_bytes).unwrap();
        let valid_manifest = write_manifest(
            &root,
            "registry.ollama.ai/library/qwen4/35b-a3b",
            &valid_digest,
            OLLAMA_MODEL_LAYER_MEDIA_TYPE,
        );

        // 2. Path-traversal digest (`../`) pointing to an external file with GGUF magic.
        let escaped_gguf = root.join("escaped.gguf");
        fs::write(&escaped_gguf, &gguf_bytes).unwrap();
        let traversal_manifest = write_manifest(
            &root,
            "registry.ollama.ai/library/evil/traversal",
            "sha256:../escaped.gguf",
            OLLAMA_MODEL_LAYER_MEDIA_TYPE,
        );

        // 3. Non-GGUF blob (e.g. safetensors or random payload).
        let non_gguf_hex = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef";
        fs::write(
            root.join("blobs").join(format!("sha256-{non_gguf_hex}")),
            b"NOT_GGUF_PAYLOAD_BYTES",
        )
        .unwrap();
        let non_gguf_manifest = write_manifest(
            &root,
            "registry.ollama.ai/library/bad/nongguf",
            &format!("sha256:{non_gguf_hex}"),
            OLLAMA_MODEL_LAYER_MEDIA_TYPE,
        );

        // 4. Missing blob.
        let missing_hex = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        let missing_manifest = write_manifest(
            &root,
            "registry.ollama.ai/library/bad/missing",
            &format!("sha256:{missing_hex}"),
            OLLAMA_MODEL_LAYER_MEDIA_TYPE,
        );

        let found = discover_ollama_models_in(&root);
        assert_eq!(found.len(), 1);
        let item = &found[0];
        assert_eq!(item.name, "library/qwen4");
        assert_eq!(item.tag, "35b-a3b");
        assert_eq!(item.display_ref(), "library/qwen4:35b-a3b");
        assert_eq!(item.manifest_path, valid_manifest);
        assert_eq!(item.gguf_blob_path, valid_blob);
        assert_eq!(item.size_bytes, gguf_bytes.len() as u64);
        assert_eq!(item.digest, valid_digest);
        assert!(item.is_gguf);

        // Explicit zero-copy manifest resolution succeeds for valid GGUF and rejects all bad cases.
        assert_eq!(
            resolve_ollama_manifest_gguf(&valid_manifest).unwrap(),
            valid_blob
        );
        assert!(resolve_ollama_manifest_gguf(&traversal_manifest).is_err());
        assert!(resolve_ollama_manifest_gguf(&non_gguf_manifest).is_err());
        assert!(resolve_ollama_manifest_gguf(&missing_manifest).is_err());

        // Reference lookup inside explicit root works for full and short Ollama references.
        assert_eq!(
            resolve_ollama_ref_in(&root, "library/qwen4:35b-a3b").unwrap(),
            valid_blob
        );
        assert_eq!(
            resolve_ollama_ref_in(&root, "ollama:qwen4:35b-a3b").unwrap(),
            valid_blob
        );
        assert!(resolve_ollama_ref_in(&root, "../etc/passwd").is_err());

        // Confirm discovery was strictly read-only (valid blob bytes unchanged).
        assert_eq!(fs::read(&valid_blob).unwrap(), gguf_bytes);

        let _ = fs::remove_dir_all(&root);
    }
}

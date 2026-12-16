//! Coding agent & real-time voice client configuration generator (`tv connect`).
//!
//! Renders ready-to-paste environment variables, TOML/JSON provider configs, and
//! `tv serve` launch commands for `claude-code`, `codex`, `opencode`, `voice`, and `all`.

use tensvode_core_error::{CoreError, CoreResult};

/// Canonical client names accepted by [`format_connect_config`].
pub const SUPPORTED_CONNECT_CLIENTS: &[&str] =
    &["claude-code", "codex", "opencode", "voice", "all"];

const DEFAULT_API_KEY: &str = "tensvode-local";
const BASELINE_CONTEXT_TOKENS: usize = 1_048_576;

/// Formats a client connection configuration snippet for Tensvode `tv serve`.
///
/// Supported `client` names (case-insensitive):
/// - `"claude-code"`: Anthropic `/v1/messages` environment variables (`ANTHROPIC_BASE_URL`,
///   `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL`).
/// - `"codex"`: OpenAI `/v1/responses` and `/v1/chat/completions` provider snippet.
/// - `"opencode"`: OpenAI-compatible provider JSON snippet.
/// - `"voice"`: `tv serve --model <gguf> --alias <alias> --host 127.0.0.1 --port <port>`
///   plus dual-prefix voice translation config.
/// - `"all"`: Renders all 4 client sections cleanly.
pub fn format_connect_config(
    client: &str,
    base_url: &str,
    model_alias: &str,
    api_key: Option<&str>,
) -> CoreResult<String> {
    let client_key = client.trim().to_ascii_lowercase();
    if client_key.is_empty() {
        return Err(CoreError::Config(
            "connect client must not be empty; expected claude-code, codex, opencode, voice, or all",
        ));
    }

    let raw_url = base_url.trim().trim_end_matches('/');
    if raw_url.is_empty() || contains_control_chars(raw_url) {
        return Err(CoreError::Config(
            "base_url must be a non-empty single-line URL",
        ));
    }
    let model = model_alias.trim();
    if model.is_empty() || contains_control_chars(model) {
        return Err(CoreError::Config(
            "model_alias must be a non-empty single-line string",
        ));
    }
    let key = match api_key.map(str::trim).filter(|k| !k.is_empty()) {
        Some(k) if contains_control_chars(k) => {
            return Err(CoreError::Config(
                "api_key must not contain control characters",
            ));
        }
        Some(k) => k,
        None => DEFAULT_API_KEY,
    };

    let (root_url, v1_url) = normalize_base_urls(raw_url);

    match client_key.as_str() {
        "claude-code" => Ok(render_claude_code(&root_url, &v1_url, model, key)),
        "codex" => Ok(render_codex(&v1_url, model, key)),
        "opencode" => Ok(render_opencode(&v1_url, model, key)),
        "voice" => Ok(render_voice(&root_url, &v1_url, model, key)),
        "all" => Ok(format!(
            "=== claude-code ===\n{}\n\n=== codex ===\n{}\n\n=== opencode ===\n{}\n\n=== voice ===\n{}",
            render_claude_code(&root_url, &v1_url, model, key),
            render_codex(&v1_url, model, key),
            render_opencode(&v1_url, model, key),
            render_voice(&root_url, &v1_url, model, key),
        )),
        _ => Err(CoreError::Config(
            "unknown connect client; expected claude-code, codex, opencode, voice, or all",
        )),
    }
}

fn contains_control_chars(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn normalize_base_urls(raw_trimmed: &str) -> (String, String) {
    if let Some(root) = raw_trimmed.strip_suffix("/v1") {
        let root_clean = root.trim_end_matches('/');
        (root_clean.to_string(), format!("{root_clean}/v1"))
    } else {
        (raw_trimmed.to_string(), format!("{raw_trimmed}/v1"))
    }
}

fn extract_host_and_port(root_url: &str) -> (String, u16) {
    let (is_https, without_scheme) = if let Some(rest) = root_url.strip_prefix("https://") {
        (true, rest)
    } else if let Some(rest) = root_url.strip_prefix("http://") {
        (false, rest)
    } else {
        (false, root_url)
    };
    let authority = without_scheme.split('/').next().unwrap_or(without_scheme);
    let default_port = if is_https { 443 } else { 8080 };

    let (raw_host, port) = if let Some(rest) = authority.strip_prefix('[') {
        if let Some((v6_host, after_bracket)) = rest.split_once(']') {
            let parsed_port = after_bracket
                .strip_prefix(':')
                .and_then(|p| p.parse::<u16>().ok())
                .unwrap_or(default_port);
            (v6_host, parsed_port)
        } else {
            ("127.0.0.1", default_port)
        }
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        if let Ok(parsed_port) = p_str.parse::<u16>() {
            (h, parsed_port)
        } else {
            (authority, default_port)
        }
    } else {
        (authority, default_port)
    };

    let host = if raw_host.is_empty() || raw_host.eq_ignore_ascii_case("localhost") {
        "127.0.0.1".to_string()
    } else {
        raw_host.to_string()
    };
    (host, port)
}

fn escape_shell_double_quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' | '"' | '$' | '`' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

fn escape_toml_basic_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            _ => out.push(ch),
        }
    }
    out
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            _ => out.push(ch),
        }
    }
    out
}

fn render_claude_code(root_url: &str, v1_url: &str, model: &str, api_key: &str) -> String {
    let sh_root = escape_shell_double_quoted(root_url);
    let sh_key = escape_shell_double_quoted(api_key);
    let sh_model = escape_shell_double_quoted(model);
    format!(
        concat!(
            "# Claude Code (Anthropic /v1/messages endpoint: {v1_url}/messages)\n",
            "export ANTHROPIC_BASE_URL=\"{sh_root}\"\n",
            "export ANTHROPIC_AUTH_TOKEN=\"{sh_key}\"\n",
            "export ANTHROPIC_MODEL=\"{sh_model}\"\n",
            "export ANTHROPIC_DEFAULT_SONNET_MODEL=\"{sh_model}\"\n",
            "export ANTHROPIC_DEFAULT_HAIKU_MODEL=\"{sh_model}\"\n",
            "# Run:\n",
            "# claude --model \"{sh_model}\""
        ),
        v1_url = v1_url,
        sh_root = sh_root,
        sh_key = sh_key,
        sh_model = sh_model,
    )
}

fn render_codex(v1_url: &str, model: &str, api_key: &str) -> String {
    let toml_url = escape_toml_basic_str(v1_url);
    let toml_model = escape_toml_basic_str(model);
    let sh_url = escape_shell_double_quoted(v1_url);
    let sh_key = escape_shell_double_quoted(api_key);
    let sh_model = escape_shell_double_quoted(model);
    format!(
        concat!(
            "# Codex CLI (~/.codex/config.toml) -- OpenAI /v1/responses & /v1/chat/completions\n",
            "model_provider = \"tensvode\"\n",
            "model = \"{toml_model}\"\n",
            "\n",
            "[model_providers.tensvode]\n",
            "name = \"Tensvode Local\"\n",
            "base_url = \"{toml_url}\"\n",
            "env_key = \"TENSVODE_API_KEY\"\n",
            "wire_api = \"responses\" # supports /v1/responses and /v1/chat/completions\n",
            "\n",
            "# Shell environment:\n",
            "export TENSVODE_API_KEY=\"{sh_key}\"\n",
            "export OPENAI_BASE_URL=\"{sh_url}\"\n",
            "export OPENAI_API_KEY=\"{sh_key}\"\n",
            "# Run:\n",
            "# codex --model \"{sh_model}\""
        ),
        toml_model = toml_model,
        toml_url = toml_url,
        sh_key = sh_key,
        sh_url = sh_url,
        sh_model = sh_model,
    )
}

fn render_opencode(v1_url: &str, model: &str, api_key: &str) -> String {
    let json_url = escape_json_str(v1_url);
    let json_key = escape_json_str(api_key);
    let json_model = escape_json_str(model);
    format!(
        concat!(
            "{{\n",
            "  \"$schema\": \"https://opencode.ai/config.json\",\n",
            "  \"provider\": {{\n",
            "    \"tensvode\": {{\n",
            "      \"npm\": \"@ai-sdk/openai-compatible\",\n",
            "      \"name\": \"Tensvode Local\",\n",
            "      \"options\": {{\n",
            "        \"baseURL\": \"{json_url}\",\n",
            "        \"apiKey\": \"{json_key}\"\n",
            "      }},\n",
            "      \"models\": {{\n",
            "        \"{json_model}\": {{\n",
            "          \"name\": \"{json_model}\",\n",
            "          \"limit\": {{\n",
            "            \"context\": {ctx},\n",
            "            \"output\": 32768\n",
            "          }}\n",
            "        }}\n",
            "      }}\n",
            "    }}\n",
            "  }},\n",
            "  \"model\": \"tensvode/{json_model}\"\n",
            "}}"
        ),
        json_url = json_url,
        json_key = json_key,
        json_model = json_model,
        ctx = BASELINE_CONTEXT_TOKENS,
    )
}

fn render_voice(root_url: &str, v1_url: &str, model: &str, api_key: &str) -> String {
    let (host, port) = extract_host_and_port(root_url);
    let sh_model = escape_shell_double_quoted(model);
    let json_v1 = escape_json_str(v1_url);
    let json_key = escape_json_str(api_key);
    let json_model = escape_json_str(model);
    format!(
        concat!(
            "# Voice Translation Server (dual-prefix L1 pinned KV + immediate SSE barge-in cancel)\n",
            "tv serve --model <gguf> --alias {sh_model} --host {host} --port {port}\n",
            "\n",
            "# Optional bounded encrypted L2 KV cache:\n",
            "# TV_QWEN4_SSD_CACHE_DIR=\"$HOME/.cache/tensvode/kv\" TV_QWEN4_SSD_ENCRYPT=1 TV_QWEN4_SSD_CACHE_MAX_MIB=1024 \\\n",
            "#   tv serve --model <gguf> --alias {sh_model} --host {host} --port {port}\n",
            "\n",
            "# Dual-prefix voice translation client config (POST {v1_url}/chat/completions):\n",
            "{{\n",
            "  \"base_url\": \"{json_v1}\",\n",
            "  \"endpoint\": \"{json_v1}/chat/completions\",\n",
            "  \"api_key\": \"{json_key}\",\n",
            "  \"model\": \"{json_model}\",\n",
            "  \"stream\": true,\n",
            "  \"enable_thinking\": false,\n",
            "  \"dual_prefix_translation\": {{\n",
            "    \"outgoing\": {{\n",
            "      \"direction\": \"zh->en\",\n",
            "      \"system_prompt\": \"You are a simultaneous speech translator. Translate Chinese into natural spoken English only.\"\n",
            "    }},\n",
            "    \"incoming\": {{\n",
            "      \"direction\": \"en->zh\",\n",
            "      \"system_prompt\": \"You are a simultaneous speech translator. Translate English into natural spoken Chinese only.\"\n",
            "    }}\n",
            "  }}\n",
            "}}"
        ),
        sh_model = sh_model,
        host = host,
        port = port,
        v1_url = v1_url,
        json_v1 = json_v1,
        json_key = json_key,
        json_model = json_model,
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn formats_all_supported_clients_and_rejects_unknown_client() {
        let base = "http://127.0.0.1:18080";
        let alias = "qwen4-35b";
        let key = Some("tv_local_secret");

        let claude = format_connect_config("claude-code", base, alias, key).unwrap();
        assert!(claude.contains("/v1/messages"));
        assert!(claude.contains("ANTHROPIC_BASE_URL=\"http://127.0.0.1:18080\""));
        assert!(claude.contains("ANTHROPIC_AUTH_TOKEN=\"tv_local_secret\""));
        assert!(claude.contains("ANTHROPIC_MODEL=\"qwen4-35b\""));

        // Passing `/v1` suffix normalizes cleanly without duplicating `/v1/v1`.
        let claude_v1 =
            format_connect_config("CLAUDE-CODE", "http://127.0.0.1:18080/v1/", alias, None)
                .unwrap();
        assert!(claude_v1.contains("ANTHROPIC_BASE_URL=\"http://127.0.0.1:18080\""));
        assert!(claude_v1.contains("ANTHROPIC_AUTH_TOKEN=\"tensvode-local\""));

        let codex = format_connect_config("codex", base, alias, key).unwrap();
        assert!(codex.contains("/v1/responses"));
        assert!(codex.contains("/v1/chat/completions"));
        assert!(codex.contains("base_url = \"http://127.0.0.1:18080/v1\""));
        assert!(codex.contains("model = \"qwen4-35b\""));
        assert!(codex.contains("wire_api = \"responses\""));

        let opencode = format_connect_config("opencode", base, alias, key).unwrap();
        assert!(opencode.starts_with('{'));
        assert!(opencode.ends_with('}'));
        assert!(opencode.contains("\"@ai-sdk/openai-compatible\""));
        assert!(opencode.contains("\"baseURL\": \"http://127.0.0.1:18080/v1\""));
        assert!(opencode.contains("\"apiKey\": \"tv_local_secret\""));
        assert!(opencode.contains("\"context\": 1048576"));
        assert!(opencode.contains("\"model\": \"tensvode/qwen4-35b\""));

        let voice = format_connect_config("voice", base, alias, key).unwrap();
        assert!(
            voice.contains(
                "tv serve --model <gguf> --alias qwen4-35b --host 127.0.0.1 --port 18080"
            )
        );
        assert!(voice.contains("\"dual_prefix_translation\""));
        assert!(voice.contains("\"direction\": \"zh->en\""));
        assert!(voice.contains("\"direction\": \"en->zh\""));
        assert!(voice.contains("\"enable_thinking\": false"));

        let all = format_connect_config("all", base, alias, key).unwrap();
        assert!(all.contains("=== claude-code ==="));
        assert!(all.contains("=== codex ==="));
        assert!(all.contains("=== opencode ==="));
        assert!(all.contains("=== voice ==="));
        assert!(all.contains("ANTHROPIC_MODEL=\"qwen4-35b\""));
        assert!(all.contains("wire_api = \"responses\""));
        assert!(all.contains("\"npm\": \"@ai-sdk/openai-compatible\""));
        assert!(all.contains("\"dual_prefix_translation\""));

        // Invalid client and malformed inputs fail closed with CoreError::Config.
        let err = format_connect_config("unknown-client", base, alias, None).unwrap_err();
        assert!(matches!(err, CoreError::Config(_)));
        assert!(matches!(
            format_connect_config("codex", "", alias, None).unwrap_err(),
            CoreError::Config(_)
        ));
        assert!(matches!(
            format_connect_config("codex", base, "", None).unwrap_err(),
            CoreError::Config(_)
        ));
        assert!(matches!(
            format_connect_config("claude-code", base, "bad\nmodel", None).unwrap_err(),
            CoreError::Config(_)
        ));
    }
}

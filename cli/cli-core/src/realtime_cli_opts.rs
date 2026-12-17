//! CLI option parser for `tv serve` real-time streaming flags (Spec §2.2) and
//! `tv bench realtime` flags (Spec §10.1), kept modular to keep `cli-core/src/lib.rs` concise.

use std::path::PathBuf;

use tensvode_cli_bench::run_cli_bench_realtime;
use tensvode_cli_infer::{RealtimeServeConfig, TrajectoryTapConfig};
use tensvode_core_error::{CoreError, CoreResult};

/// Attempts to consume one real-time `tv serve` CLI flag at `raw_args[*idx]`.
/// Returns `Ok(true)` if consumed and `*idx` advanced, `Ok(false)` if not a realtime flag.
pub(crate) fn try_parse_realtime_serve_flag(
    raw_args: &[String],
    idx: &mut usize,
    cfg: &mut RealtimeServeConfig,
) -> CoreResult<bool> {
    let arg = &raw_args[*idx];
    match arg.as_str() {
        "--enable-ws" => {
            cfg.enable_ws = true;
            *idx += 1;
            return Ok(true);
        }
        "--no-ws" => {
            cfg.enable_ws = false;
            *idx += 1;
            return Ok(true);
        }
        "--enable-quic" => {
            cfg.enable_quic = true;
            *idx += 1;
            return Ok(true);
        }
        "--enable-webtransport" => {
            cfg.enable_webtransport = true;
            cfg.enable_quic = true;
            *idx += 1;
            return Ok(true);
        }
        "--record-media-debug" => {
            cfg.trajectory.record_media_debug = true;
            *idx += 1;
            return Ok(true);
        }
        _ => {}
    }

    if let Some(val) = take_opt_val(raw_args, idx, "--quic-port")? {
        let p = val
            .parse::<u16>()
            .map_err(|_| CoreError::Config("invalid --quic-port integer value (0..=65535)"))?;
        cfg.quic_port = Some(p);
        return Ok(true);
    }
    if let Some(val) = take_opt_val(raw_args, idx, "--quic-advertise-addr")? {
        cfg.quic_advertise_addr = Some(val);
        return Ok(true);
    }
    if let Some(val) = take_opt_val(raw_args, idx, "--ws-advertise-url")? {
        cfg.ws_advertise_url = Some(val);
        return Ok(true);
    }
    if let Some(val) = take_opt_val(raw_args, idx, "--tls-cert")? {
        cfg.tls_cert = Some(PathBuf::from(val));
        return Ok(true);
    }
    if let Some(val) = take_opt_val(raw_args, idx, "--tls-key")? {
        cfg.tls_key = Some(PathBuf::from(val));
        return Ok(true);
    }
    if let Some(val) = take_opt_val(raw_args, idx, "--max-realtime-sessions")? {
        let n = val
            .parse::<usize>()
            .map_err(|_| CoreError::Config("invalid --max-realtime-sessions integer value"))?;
        cfg.max_realtime_sessions = n;
        return Ok(true);
    }
    if let Some(val) = take_opt_val(raw_args, idx, "--max-checkpoint-ring-mib")? {
        let n = val
            .parse::<usize>()
            .map_err(|_| CoreError::Config("invalid --max-checkpoint-ring-mib integer value"))?;
        cfg.max_checkpoint_ring_mib = n;
        return Ok(true);
    }
    if let Some(val) = take_opt_val(raw_args, idx, "--prefill-chunk-tokens")? {
        let n = val
            .parse::<usize>()
            .map_err(|_| CoreError::Config("invalid --prefill-chunk-tokens integer value"))?;
        cfg.prefill_chunk_tokens = n;
        return Ok(true);
    }
    if let Some(val) = take_opt_val(raw_args, idx, "--max-frame-staleness-ms")? {
        let n = val
            .parse::<u64>()
            .map_err(|_| CoreError::Config("invalid --max-frame-staleness-ms integer value"))?;
        cfg.max_frame_staleness_ms = n;
        return Ok(true);
    }
    if let Some(val) = take_opt_val(raw_args, idx, "--trajectory-out")? {
        cfg.trajectory = TrajectoryTapConfig::with_path(
            PathBuf::from(val),
            cfg.trajectory.record_media_debug,
        );
        return Ok(true);
    }
    Ok(false)
}

/// Parses and executes `tv bench realtime [--url <...>] [--mode <...>] [--sessions <N>]`.
pub(crate) fn execute_tv_bench_realtime(raw_args: &[String]) -> CoreResult<String> {
    let mut url: Option<String> = None;
    let mut mode = String::from("truncate-parity");
    let mut sessions = 2_usize;
    let mut i = 0_usize;
    while i < raw_args.len() {
        if let Some(v) = take_opt_val(raw_args, &mut i, "--url")? {
            url = Some(v);
            continue;
        }
        if let Some(v) = take_opt_val(raw_args, &mut i, "--mode")? {
            mode = v;
            continue;
        }
        if let Some(v) = take_opt_val(raw_args, &mut i, "--sessions")? {
            sessions = v
                .parse::<usize>()
                .map_err(|_| CoreError::Config("invalid --sessions integer value"))?;
            continue;
        }
        return Err(CoreError::Config(
            "unknown option for `tv bench realtime`; expected --url, --mode, --sessions",
        ));
    }
    run_cli_bench_realtime(url.as_deref(), &mode, sessions)
}

fn take_opt_val(raw_args: &[String], idx: &mut usize, flag: &str) -> CoreResult<Option<String>> {
    let arg = &raw_args[*idx];
    if arg == flag {
        let val = raw_args
            .get(*idx + 1)
            .ok_or(CoreError::Config("missing option value"))?;
        if val.trim().is_empty() {
            return Err(CoreError::Config("expected non-empty option value"));
        }
        *idx += 2;
        return Ok(Some(val.trim().to_string()));
    }
    if let Some(rest) = arg.strip_prefix(flag).and_then(|s| s.strip_prefix('=')) {
        if rest.trim().is_empty() {
            return Err(CoreError::Config("expected non-empty option value"));
        }
        *idx += 1;
        return Ok(Some(rest.trim().to_string()));
    }
    Ok(None)
}

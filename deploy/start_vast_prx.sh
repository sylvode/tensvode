#!/usr/bin/env bash
# Production launcher for Tensvode (`tv serve`) on Vast.ai and PRX RSI nodes.
#
# Resolves independent TCP HTTP/WS and UDP QUIC ports, Vast.ai NAT-mapped advertise
# addresses (`PUBLIC_IPADDR` + `VAST_UDP_PORT_<port>` / `VAST_TCP_PORT_<port>`),
# 1M context baseline (`TV_MAX_SEQ_LEN=1048576`), and PRX RSI trajectory output.
#
# Pass `--print-cmd` as the first argument to print the resolved command and exit 0.
set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--print-cmd" ]]; then
  DRY_RUN=1
  shift
fi

TV_BIN="${TV_BIN:-tv}"
export TV_MAX_SEQ_LEN="${TV_MAX_SEQ_LEN:-1048576}"

TV_HOST="${TV_HOST:-0.0.0.0}"
TV_PORT="${TV_PORT:-8080}"
TV_ACCESS="${TV_ACCESS:-lan}"
TV_ENABLE_WS="${TV_ENABLE_WS:-1}"
TV_ENABLE_QUIC="${TV_ENABLE_QUIC:-1}"
TV_ENABLE_WEBTRANSPORT="${TV_ENABLE_WEBTRANSPORT:-0}"
TV_QUIC_PORT="${TV_QUIC_PORT:-8443}"
TV_QUIC_ADVERTISE_ADDR="${TV_QUIC_ADVERTISE_ADDR:-}"
TV_WS_ADVERTISE_URL="${TV_WS_ADVERTISE_URL:-}"
TV_MODEL_PATH="${TV_MODEL_PATH:-}"
TV_MODEL_ALIAS="${TV_MODEL_ALIAS:-}"
TV_REQUIRE_REAL_MODEL="${TV_REQUIRE_REAL_MODEL:-0}"
TV_API_KEY="${TV_API_KEY:-}"
TV_CORS_ORIGIN="${TV_CORS_ORIGIN:-}"
TV_KV_CACHE_DIR="${TV_KV_CACHE_DIR:-}"
TV_KV_CACHE_MAX_MIB="${TV_KV_CACHE_MAX_MIB:-}"
TV_TLS_CERT="${TV_TLS_CERT:-}"
TV_TLS_KEY="${TV_TLS_KEY:-}"
TV_MAX_REALTIME_SESSIONS="${TV_MAX_REALTIME_SESSIONS:-}"
TV_MAX_CHECKPOINT_RING_MIB="${TV_MAX_CHECKPOINT_RING_MIB:-}"
TV_PREFILL_CHUNK_TOKENS="${TV_PREFILL_CHUNK_TOKENS:-}"
TV_MAX_FRAME_STALENESS_MS="${TV_MAX_FRAME_STALENESS_MS:-}"
TV_PRX_TRAJECTORY_OUT="${TV_PRX_TRAJECTORY_OUT:-}"
TV_RECORD_MEDIA_DEBUG="${TV_RECORD_MEDIA_DEBUG:-0}"

# Auto-discover Vast.ai public IP and externally mapped UDP/TCP ports when present.
PUBLIC_IP="${PUBLIC_IPADDR:-${VAST_PUBLIC_IP:-}}"
if [[ -z "$TV_QUIC_ADVERTISE_ADDR" && -n "$PUBLIC_IP" ]]; then
  VAST_UDP_VAR="VAST_UDP_PORT_${TV_QUIC_PORT}"
  EXT_UDP_PORT="${!VAST_UDP_VAR:-}"
  if [[ -n "$EXT_UDP_PORT" ]]; then
    TV_QUIC_ADVERTISE_ADDR="${PUBLIC_IP}:${EXT_UDP_PORT}"
  fi
fi

if [[ -z "$TV_WS_ADVERTISE_URL" && -n "$PUBLIC_IP" ]]; then
  VAST_TCP_VAR="VAST_TCP_PORT_${TV_PORT}"
  EXT_TCP_PORT="${!VAST_TCP_VAR:-}"
  if [[ -n "$EXT_TCP_PORT" ]]; then
    TV_WS_ADVERTISE_URL="ws://${PUBLIC_IP}:${EXT_TCP_PORT}/v1/realtime/ws"
  fi
fi

CMD=(
  serve
  --host "$TV_HOST"
  --port "$TV_PORT"
  --access "$TV_ACCESS"
)

if [[ -n "$TV_MODEL_PATH" ]]; then
  CMD+=(--model "$TV_MODEL_PATH")
fi
if [[ -n "$TV_MODEL_ALIAS" ]]; then
  CMD+=(--alias "$TV_MODEL_ALIAS")
fi
if [[ "$TV_REQUIRE_REAL_MODEL" == "1" ]]; then
  CMD+=(--require-real-model)
fi
if [[ -n "$TV_API_KEY" ]]; then
  CMD+=(--api-key "$TV_API_KEY")
fi
if [[ -n "$TV_CORS_ORIGIN" ]]; then
  CMD+=(--cors-origin "$TV_CORS_ORIGIN")
fi
if [[ -n "$TV_KV_CACHE_DIR" ]]; then
  mkdir -p "$TV_KV_CACHE_DIR"
  CMD+=(--kv-cache-dir "$TV_KV_CACHE_DIR")
fi
if [[ -n "$TV_KV_CACHE_MAX_MIB" ]]; then
  CMD+=(--kv-cache-max-mib "$TV_KV_CACHE_MAX_MIB")
fi

if [[ "$TV_ENABLE_WS" == "1" ]]; then
  CMD+=(--enable-ws)
else
  CMD+=(--no-ws)
fi

if [[ "$TV_ENABLE_WEBTRANSPORT" == "1" ]]; then
  CMD+=(--enable-webtransport --quic-port "$TV_QUIC_PORT")
  if [[ -n "$TV_QUIC_ADVERTISE_ADDR" ]]; then
    CMD+=(--quic-advertise-addr "$TV_QUIC_ADVERTISE_ADDR")
  fi
elif [[ "$TV_ENABLE_QUIC" == "1" ]]; then
  CMD+=(--enable-quic --quic-port "$TV_QUIC_PORT")
  if [[ -n "$TV_QUIC_ADVERTISE_ADDR" ]]; then
    CMD+=(--quic-advertise-addr "$TV_QUIC_ADVERTISE_ADDR")
  fi
fi
if [[ -n "$TV_WS_ADVERTISE_URL" ]]; then
  CMD+=(--ws-advertise-url "$TV_WS_ADVERTISE_URL")
fi
if [[ -n "$TV_TLS_CERT" ]]; then
  CMD+=(--tls-cert "$TV_TLS_CERT")
fi
if [[ -n "$TV_TLS_KEY" ]]; then
  CMD+=(--tls-key "$TV_TLS_KEY")
fi
if [[ -n "$TV_MAX_REALTIME_SESSIONS" ]]; then
  CMD+=(--max-realtime-sessions "$TV_MAX_REALTIME_SESSIONS")
fi
if [[ -n "$TV_MAX_CHECKPOINT_RING_MIB" ]]; then
  CMD+=(--max-checkpoint-ring-mib "$TV_MAX_CHECKPOINT_RING_MIB")
fi
if [[ -n "$TV_PREFILL_CHUNK_TOKENS" ]]; then
  CMD+=(--prefill-chunk-tokens "$TV_PREFILL_CHUNK_TOKENS")
fi
if [[ -n "$TV_MAX_FRAME_STALENESS_MS" ]]; then
  CMD+=(--max-frame-staleness-ms "$TV_MAX_FRAME_STALENESS_MS")
fi

if [[ -n "$TV_PRX_TRAJECTORY_OUT" ]]; then
  if [[ "$DRY_RUN" != "1" ]]; then
    mkdir -p "$(dirname "$TV_PRX_TRAJECTORY_OUT")"
  fi
  CMD+=(--trajectory-out "$TV_PRX_TRAJECTORY_OUT")
  if [[ "$TV_RECORD_MEDIA_DEBUG" == "1" ]]; then
    CMD+=(--record-media-debug)
  fi
fi

if [[ "$DRY_RUN" == "1" ]]; then
  printf '%q ' "$TV_BIN" "${CMD[@]}" "$@"
  printf '\n'
  exit 0
fi

exec "$TV_BIN" "${CMD[@]}" "$@"

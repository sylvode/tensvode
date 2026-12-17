# syntax=docker/dockerfile:1.7
# Minimal production container image for Tensvode (`tv serve`) on Vast.ai and PRX RSI.
#
# Build examples:
#   CUDA + QUIC (default):
#     docker build -f deploy/Dockerfile -t tensvode:cuda-quic .
#   CPU + QUIC:
#     docker build -f deploy/Dockerfile \
#       --build-arg TV_FEATURES="cpu,quic" \
#       --build-arg RUNTIME_BASE="ubuntu:22.04" \
#       -t tensvode:cpu-quic .
#   Pure CPU:
#     docker build -f deploy/Dockerfile \
#       --build-arg TV_FEATURES="cpu" \
#       --build-arg RUNTIME_BASE="ubuntu:22.04" \
#       -t tensvode:cpu .

ARG RUST_TOOLCHAIN=1.100.1
ARG TV_FEATURES=cpu,cuda,quic
ARG RUNTIME_BASE=nvidia/cuda:12.8.1-runtime-ubuntu22.04

FROM ubuntu:22.04 AS builder

ARG RUST_TOOLCHAIN
ARG TV_FEATURES

ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH=/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs \
       | sh -s -- -y --profile minimal --default-toolchain "${RUST_TOOLCHAIN}"

WORKDIR /src
COPY . .

RUN cargo build --release --locked \
        -p tensvode-cli-core \
        --bin tv \
        --no-default-features \
        --features "${TV_FEATURES}" \
    && strip /src/target/release/tv

FROM ${RUNTIME_BASE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    TV_MAX_SEQ_LEN=1048576 \
    TV_HOST=0.0.0.0 \
    TV_PORT=8080 \
    TV_ACCESS=lan \
    TV_ENABLE_WS=1 \
    TV_ENABLE_QUIC=1 \
    TV_ENABLE_WEBTRANSPORT=0 \
    TV_QUIC_PORT=8443 \
    TV_QUIC_ADVERTISE_ADDR="" \
    TV_WS_ADVERTISE_URL="" \
    TV_PRX_TRAJECTORY_OUT=/var/log/tensvode/trajectories/prx_rsi.ndjson

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home --home-dir /home/tensvode --shell /usr/sbin/nologin tensvode \
    && mkdir -p /models /var/lib/tensvode/kv-cache /var/log/tensvode/trajectories \
    && chown -R tensvode:tensvode /models /var/lib/tensvode /var/log/tensvode

COPY --from=builder /src/target/release/tv /usr/local/bin/tv
COPY deploy/start_vast_prx.sh /usr/local/bin/start_vast_prx.sh
RUN chmod 0755 /usr/local/bin/tv /usr/local/bin/start_vast_prx.sh

USER tensvode
WORKDIR /home/tensvode

EXPOSE 8080/tcp
EXPOSE 8443/udp

HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${TV_PORT:-8080}/health" | grep -q '"status":"ok"'

ENTRYPOINT ["/usr/local/bin/start_vast_prx.sh"]

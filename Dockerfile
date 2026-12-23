# syntax=docker/dockerfile:1
#
# The `quack serve` container image, built from source: one static musl
# binary in a distroless image with only /quack and /data (design doc
# section 14). Releases build the same image from the prebuilt binaries
# with Dockerfile.release; this file is for local builds and the compose
# file.
#
# Alpine's default Rust target is musl, so a plain `cargo build --release`
# produces a fully static binary that runs on the glibc-free distroless
# image. cargo-chef caches dependency compilation (DuckDB, aws-lc) so only
# the workspace crates recompile when the source changes.

# CSS stage: the standalone tailwindcss CLI (checksum verified) rebuilds the
# minified stylesheet that rust-embed bakes into the binary at compile time.
FROM debian:trixie-slim AS css-builder

ARG TARGETARCH

WORKDIR /app

# Checksums for v4.3.5 (the release's sha256sums.txt, verified 2026-12-20):
#   tailwindcss-linux-x64:   e47695cee3f0d90623a91f3939b08bdee610eb5ad99340adff9d4145b284d6cc
#   tailwindcss-linux-arm64: ffcd0d21dbd7c605dc12743ff0c0b47debc963c86b399674084c1c8f2c96ecad
RUN apt-get update && apt-get install -y curl \
    && rm -rf /var/lib/apt/lists/* \
    && case "$TARGETARCH" in \
         amd64) \
           BINARY="tailwindcss-linux-x64" \
           CHECKSUM="e47695cee3f0d90623a91f3939b08bdee610eb5ad99340adff9d4145b284d6cc" \
           ;; \
         arm64) \
           BINARY="tailwindcss-linux-arm64" \
           CHECKSUM="ffcd0d21dbd7c605dc12743ff0c0b47debc963c86b399674084c1c8f2c96ecad" \
           ;; \
         *) \
           echo "Unsupported architecture: $TARGETARCH" && exit 1 \
           ;; \
       esac \
    && curl -sLO "https://github.com/tailwindlabs/tailwindcss/releases/download/v4.3.5/${BINARY}" \
    && echo "${CHECKSUM}  ${BINARY}" | sha256sum -c - \
    && chmod +x "${BINARY}" \
    && mv "${BINARY}" tailwindcss

# Everything Tailwind scans for class names, plus the stylesheet input.
COPY crates/quack-server/static crates/quack-server/static
COPY crates/quack-server/styles crates/quack-server/styles
COPY crates/quack-server/templates crates/quack-server/templates
COPY crates/quack-server/src crates/quack-server/src

RUN cd crates/quack-server \
    && /app/tailwindcss -i styles/input.css -o static/css/output.css --minify

# cargo-chef base stage, shared by the planner and the builder.
# Keep this Rust version in sync with rust-toolchain.toml.
FROM rust:1.100.1-alpine AS chef
RUN cargo install cargo-chef --locked
WORKDIR /app

# Planner: the dependency recipe from the workspace manifests.
FROM chef AS planner
COPY Cargo.toml Cargo.lock ./
COPY crates/quack-core/Cargo.toml crates/quack-core/
COPY crates/quack-cli/Cargo.toml crates/quack-cli/
COPY crates/quack-server/Cargo.toml crates/quack-server/
COPY crates/quack-terminal/Cargo.toml crates/quack-terminal/
COPY crates/quack-testkit/Cargo.toml crates/quack-testkit/
COPY crates/quack/Cargo.toml crates/quack/
RUN mkdir -p crates/quack-core/src crates/quack-cli/src crates/quack-server/src crates/quack-terminal/src crates/quack-testkit/src crates/quack/src \
    && touch crates/quack-core/src/lib.rs crates/quack-cli/src/lib.rs crates/quack-server/src/lib.rs crates/quack-terminal/src/lib.rs crates/quack-testkit/src/lib.rs crates/quack/src/main.rs
RUN cargo chef prepare --recipe-path recipe.json

# Builder: the musl static build.
FROM chef AS builder

ARG SOURCE_DATE_EPOCH=0

# Build dependencies for DuckDB (C++) and aws-lc-rs on musl:
#   cmake/make/clang/g++: build system, C and C++ compilers, libclang for bindgen
#   linux-headers/musl-dev: musl target headers
#   perl: aws-lc's assembly generation
#   go: AWS-LC's delocate pass over the FIPS module's generated assembly
#       (Linux uses the FIPS module: quack-core's target-gated "fips" feature)
# No openssl: aws-lc-rs is the only crypto provider (deny.toml bans openssl and ring).
RUN apk add --no-cache musl-dev pkgconfig cmake make perl clang linux-headers g++ go

# delocate cannot parse gcc's assembly output, so the FIPS module builds with
# clang while everything else keeps the default toolchain.
ENV AWS_LC_FIPS_SYS_CC=clang
ENV AWS_LC_FIPS_SYS_CXX=clang++

# Cook the dependencies (cached until Cargo.toml or Cargo.lock change).
COPY --from=planner /app/recipe.json recipe.json
RUN cargo chef cook --release --locked --package quack --recipe-path recipe.json

# Restore the real manifests (cook leaves stubs).
COPY Cargo.toml Cargo.lock ./
COPY crates/quack-core/Cargo.toml crates/quack-core/
COPY crates/quack-cli/Cargo.toml crates/quack-cli/
COPY crates/quack-server/Cargo.toml crates/quack-server/
COPY crates/quack-terminal/Cargo.toml crates/quack-terminal/
COPY crates/quack-testkit/Cargo.toml crates/quack-testkit/
COPY crates/quack/Cargo.toml crates/quack/

# The source and the compile-time assets.
COPY crates/quack-core/src crates/quack-core/src
COPY crates/quack-cli/src crates/quack-cli/src
COPY crates/quack-server/src crates/quack-server/src
COPY crates/quack-server/templates crates/quack-server/templates
COPY --from=css-builder /app/crates/quack-server/static crates/quack-server/static
COPY crates/quack-terminal/src crates/quack-terminal/src
COPY crates/quack-testkit/src crates/quack-testkit/src
COPY crates/quack/src crates/quack/src

# Deterministic timestamps on the entry points for reproducible builds.
RUN touch -d "@${SOURCE_DATE_EPOCH}" crates/quack-core/src/lib.rs crates/quack-cli/src/lib.rs crates/quack-server/src/lib.rs crates/quack-terminal/src/lib.rs crates/quack/src/main.rs

RUN cargo build --release --locked --package quack

# An empty data directory to copy into the distroless image.
RUN mkdir -p /data && touch /data/.keep

# Runtime: distroless static, nonroot, nothing but /quack and /data.
FROM gcr.io/distroless/static-debian13:nonroot

WORKDIR /

LABEL org.opencontainers.image.source=https://github.com/smoketurner/quack
LABEL org.opencontainers.image.description="quack: an air-gapped knowledge engine (documents, tables, graph) with a web UI, REST API, and MCP server"
LABEL org.opencontainers.image.licenses="Apache-2.0 OR MIT"

COPY --from=builder /app/target/release/quack /quack
COPY --from=builder --chown=nonroot:nonroot /data /data

# The workspace files and control.db live under /data; mount a volume there.
# Config is read from /config/config.toml when that volume is mounted.
ENV RUST_LOG=info
ENV QUACK_DATA_DIR=/data
ENV QUACK_CONFIG_DIR=/config
ENV QUACK_BIND=0.0.0.0:8080

EXPOSE 8080

ENTRYPOINT ["/quack"]
CMD ["serve"]

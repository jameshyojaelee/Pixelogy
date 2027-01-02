# syntax=docker/dockerfile:1.7
# Minimal multi-stage BioContainers OCI image for pixelogy-hpc:
#   ghcr.io/jameshyojaelee/pixelogy-hpc
#
# Build (repo root as build context):
#   docker build -f packaging/biocontainers/Dockerfile \
#     --build-arg VERSION=0.3.0 \
#     --build-arg VCS_REF=$(git rev-parse --short HEAD) \
#     --build-arg BUILD_DATE=$(date -u +%Y-%m-%dT%H:%M:%SZ) \
#     -t ghcr.io/jameshyojaelee/pixelogy-hpc:0.3.0 .
#
# Run (air-gapped by default; pass `--airgapped` explicitly or override via `-e PIXELOGY_AIRGAPPED=0`):
#   docker run --rm -v "$PWD:/data:ro" ghcr.io/jameshyojaelee/pixelogy-hpc:0.3.0 \
#     --airgapped quantify /data/nuclei_16bit.tif --mode segment --engine classical --json

ARG RUST_VERSION=1.85

FROM rust:${RUST_VERSION}-alpine AS builder

ARG TARGETARCH
ENV CARGO_INCREMENTAL=0

RUN apk add --no-cache \
      build-base \
      musl-dev \
      g++ \
      libstdc++-dev \
      binutils

WORKDIR /src

# Copy workspace manifests and crate sources
COPY Cargo.toml Cargo.lock LICENSE NOTICE ./
COPY crates/ crates/

# Build a fully static musl pixelogy-hpc binary for the target architecture
RUN set -eux; \
    case "${TARGETARCH:-amd64}" in \
      amd64) RUST_TARGET="x86_64-unknown-linux-musl" ;; \
      arm64) RUST_TARGET="aarch64-unknown-linux-musl" ;; \
      *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    rustup target add "${RUST_TARGET}"; \
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER=g++ \
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=g++ \
    RUSTFLAGS="-C target-feature=+crt-static -C relocation-model=static -C link-arg=-static" \
      cargo build --release --locked --target "${RUST_TARGET}" -p pixelogy-cli --bin pixelogy-hpc; \
    strip "target/${RUST_TARGET}/release/pixelogy-hpc"; \
    install -Dm755 "target/${RUST_TARGET}/release/pixelogy-hpc" /out/usr/local/bin/pixelogy-hpc; \
    install -Dm644 LICENSE /out/usr/share/licenses/pixelogy/LICENSE; \
    install -Dm644 NOTICE /out/usr/share/licenses/pixelogy/NOTICE; \
    mkdir -p /out/data /out/tmp; \
    chown -R 65532:65532 /out/data /out/tmp

# Minimal distroless runtime image (non-root UID/GID 65532, zero shell, zero package manager)
FROM gcr.io/distroless/static-debian12:nonroot AS runtime

ARG VERSION=0.3.0
ARG VCS_REF=unknown
ARG BUILD_DATE=unknown

# Standard OCI Image Spec metadata
LABEL org.opencontainers.image.title="pixelogy-hpc" \
      org.opencontainers.image.description="Zero-GUI deterministic pure-Rust bio-imaging HPC CLI for Slurm, Nextflow, and Snakemake" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.authors="James Hyojae Lee" \
      org.opencontainers.image.vendor="Open Science Infra" \
      org.opencontainers.image.source="https://github.com/jameshyojaelee/Pixelogy" \
      org.opencontainers.image.url="https://ghcr.io/jameshyojaelee/pixelogy-hpc" \
      org.opencontainers.image.documentation="https://jameshyojaelee.github.io/Pixelogy/guide/" \
      org.opencontainers.image.licenses="MIT"

# BioContainers metadata conventions
LABEL base_image="gcr.io/distroless/static-debian12:nonroot" \
      software="pixelogy-hpc" \
      software.version="${VERSION}" \
      about.summary="Zero-GUI deterministic pure-Rust bio-imaging HPC CLI" \
      about.home="https://github.com/jameshyojaelee/Pixelogy" \
      about.documentation="https://jameshyojaelee.github.io/Pixelogy/guide/" \
      about.license="SPDX:MIT" \
      about.license_file="/usr/share/licenses/pixelogy/LICENSE" \
      about.tags="Biology,Imaging,Microscopy,Spatial-Omics,Quantification" \
      maintainer="James Hyojae Lee <https://github.com/jameshyojaelee>"

COPY --from=builder /out/usr/local/bin/pixelogy-hpc /usr/local/bin/pixelogy-hpc
COPY --from=builder /out/usr/share/licenses/pixelogy /usr/share/licenses/pixelogy
COPY --from=builder --chown=65532:65532 /out/data /data
COPY --from=builder --chown=65532:65532 /out/tmp /tmp

# Strict air-gapped HPC default; supports explicit `--airgapped` CLI flag and
# can be overridden with `-e PIXELOGY_AIRGAPPED=0` when pulling verified ONNX packs.
ENV PIXELOGY_AIRGAPPED="1" \
    PIXELOGY_MODEL_CACHE="/data/.pixelogy/models" \
    TMPDIR="/tmp"

USER 65532:65532
WORKDIR /data

ENTRYPOINT ["/usr/local/bin/pixelogy-hpc"]
CMD ["--airgapped", "--help"]

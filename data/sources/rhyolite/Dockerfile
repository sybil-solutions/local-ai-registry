# Rhyolite — NVFP4 inference engine for NVIDIA Blackwell (sm_120): Qwen4-35B-A3B family
# (Cyber-Frost-35B and siblings). Engine source: github.com/Nilabh-code/rhyolite at the pinned
# commit below (MIT; a fork of Basalt, also MIT), compiled here from source for sm_120.
# Model weights are NOT in the image: mount the pack at /models (see the registry launch).
# Build: pushed by .github/workflows/release-image.yml with BuildKit provenance and a GitHub build attestation.

FROM nvidia/cuda:13.4.3-devel-ubuntu24.04@sha256:5626a7d0ecafe3e7c115a452f6b05f20f214f8509346196a7835b205dc5b7fd9 AS builder

ARG RHYOLITE_COMMIT=ee46b69aee5e61c9ad524df8baed8ccd4b69f4ce

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates cmake ninja-build git python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Engine source: github.com/Nilabh-code/rhyolite at a pinned commit.
RUN git init -q /opt/rhyolite \
    && cd /opt/rhyolite \
    && git fetch -q --depth 1 https://github.com/Nilabh-code/rhyolite.git ${RHYOLITE_COMMIT} \
    && git checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${RHYOLITE_COMMIT}" \
    && rm -rf .git \
    && ./kit/build.sh --sampler protected \
    && python3 -m venv .venv \
    && .venv/bin/pip install --no-cache-dir -r requirements.txt

FROM nvidia/cuda:13.4.3-runtime-ubuntu24.04@sha256:7ccd725ef67e01395d0c2223b7c8412dc69e9802ca9601b2f5278c964a8089cb

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates python3 util-linux \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/rhyolite

COPY --from=builder /opt/rhyolite/.venv /opt/rhyolite/.venv
COPY --from=builder /opt/rhyolite/bin /opt/rhyolite/bin
COPY --from=builder /opt/rhyolite/serve /opt/rhyolite/serve
COPY --from=builder /opt/rhyolite/tools /opt/rhyolite/tools
COPY --from=builder /opt/rhyolite/data /opt/rhyolite/data
COPY --from=builder /opt/rhyolite/kit /opt/rhyolite/kit
COPY --from=builder /opt/rhyolite/profiles /opt/rhyolite/profiles
COPY --from=builder /opt/rhyolite/LICENSE /opt/rhyolite/LICENSE

LABEL org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images"
LABEL org.opencontainers.image.title="Rhyolite NVFP4 server (sm_120)"
LABEL ai.omarchy.engine="rhyolite"
LABEL ai.omarchy.quant="nvfp4"
LABEL ai.omarchy.model.mount="/models"

ENV HOME=/root PYTHONUNBUFFERED=1
EXPOSE 8080
ENTRYPOINT ["/opt/rhyolite/kit/rhyolite-serve.sh"]

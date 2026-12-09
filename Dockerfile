# syntax=docker/dockerfile:1
#
# asm-llm images for linux/amd64 (x86-64 engine, AVX2/FMA/F16C) and
# linux/arm64 (AArch64 engine, dotprod + LSE) from one file. Every build step
# runs on the build platform (cross binutils, nasm, Go cross-compilation), so
# neither platform needs emulation to build. Commands and options:
# docker/README.md. Short form:
#
#   docker build --platform linux/amd64 --target server \
#       --build-context hf-weights=models/qwen3-0.6b-bf16 -t asm-llm:server .
#   docker buildx build --platform linux/amd64,linux/arm64 --target server \
#       --build-context hf-weights=models/qwen3-0.6b-bf16 -t REGISTRY/asm-llm:server --push .
#
# hf-weights: a directory with the Hugging Face files of a Qwen3 model with
# tied embeddings, Qwen3-0.6B (default), -1.7B or -4B (config.json,
# tokenizer.json, model.safetensors or model-0000N-of-0000M.safetensors shards),
# or with exactly one pre-exported .asmbin. Nothing is downloaded unless
# --build-arg HF_DOWNLOAD=1 (then HF_REPO, default Qwen/Qwen3-0.6B).
# MODEL_NAME (default qwen3-0.6b) is the model id the server image reports.
# Another model, e.g.:
#   docker build --target eval --build-context hf-weights=models/qwen3-1.7b-bf16 \
#       -t asm-llm:eval-qwen3-1.7b .
#   docker build --target server --build-arg HF_DOWNLOAD=1 --build-arg HF_REPO=Qwen/Qwen3-4B \
#       --build-arg MODEL_NAME=qwen3-4b -t asm-llm:server-qwen3-4b .

ARG GO_VERSION=1.24.7
ARG DEBIAN_IMAGE=debian:bookworm-slim

# Replaced by --build-context hf-weights=DIR. Empty by default.
FROM scratch AS hf-weights

# Replaced by --build-context licenses=DIR: the licence texts and the notice
# for this image's contents (scripts/dist/licenses.sh), copied to /licenses.
# Empty by default: an image built without it carries no notices and is not
# for redistribution (docs/DISTRIBUTION.md).
FROM scratch AS licenses

# ---- tools (build platform): nasm + binutils for both engines, python3 + numpy for the export ----
FROM --platform=$BUILDPLATFORM ${DEBIAN_IMAGE} AS tools
RUN apt-get update \
 && apt-get install -y --no-install-recommends make nasm binutils-x86-64-linux-gnu binutils-aarch64-linux-gnu \
      python3 python3-numpy ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src

# ---- (a) weights: Hugging Face files -> .asmbin (the same file for every platform) ----
FROM tools AS weights
ARG SCALE_DTYPE=fp16
ARG HF_DOWNLOAD=0
ARG HF_REPO=Qwen/Qwen3-0.6B
ARG HF_REVISION=main
COPY scripts/export_weights.py /src/scripts/export_weights.py
COPY docker/export_weights.sh /src/docker/export_weights.sh
COPY --from=hf-weights / /weights/
RUN SCALE_DTYPE="$SCALE_DTYPE" HF_DOWNLOAD="$HF_DOWNLOAD" HF_REPO="$HF_REPO" HF_REVISION="$HF_REVISION" \
    WEIGHTS_IN=/weights OUT=/out/model.asmbin EXTRA_OUT=/out/extra EXPORT_PY=/src/scripts/export_weights.py \
    sh /src/docker/export_weights.sh

# ---- (b) engine for TARGETARCH, built with the top-level Makefile ----
FROM tools AS engine
ARG TARGETARCH
ARG FAST_Q8=1
ARG A64_EXACT=
ARG Q8_VARIANT=rt
# x86-64 only: qwen3 (default build) or qwen35 (the Qwen3.5 build, which reads
# Qwen3.5 files only). The ARM engine is one binary for both.
ARG MODEL_ARCH=qwen3
COPY Makefile /src/Makefile
COPY shared/ /src/shared/
COPY 01-qwen3-inference/ /src/01-qwen3-inference/
COPY aarch64/ /src/aarch64/
RUN mkdir -p /out && case "$TARGETARCH" in \
      amd64) case "$MODEL_ARCH" in \
               qwen3)  make inference HOST_ARCH=x86_64 LD=x86_64-linux-gnu-ld FAST_Q8="$FAST_Q8" \
                       && cp build/asm-llm /out/asm-llm ;; \
               qwen35) make inference MODEL_ARCH=qwen35 HOST_ARCH=x86_64 LD=x86_64-linux-gnu-ld FAST_Q8="$FAST_Q8" \
                       && cp build/asm-llm-qwen35 /out/asm-llm ;; \
               *) echo "unsupported MODEL_ARCH '$MODEL_ARCH' (qwen3 or qwen35)" >&2; exit 1 ;; \
             esac ;; \
      arm64) make inference-a64 A64_PREFIX=aarch64-linux-gnu- A64_EXACT="$A64_EXACT" Q8_VARIANT="$Q8_VARIANT" \
             && cp build/a64/asm-llm /out/asm-llm ;; \
      *) echo "unsupported TARGETARCH '$TARGETARCH' (amd64 or arm64)" >&2; exit 1 ;; \
    esac

# The engine binary alone, for scripts/tie build: it runs the model once in
# exact mode to record the reference answer before the images are made
# (docker buildx build --target engine-bin --output type=local,dest=DIR).
FROM scratch AS engine-bin
COPY --from=engine /out/asm-llm /asm-llm

# ---- (c) front end: static Go binary, cross-compiled on the build platform ----
# ATTEST=1 builds it with -tags attest: attestation (vTPM, SEV-SNP;
# docs/ATTESTATION.md, scripts/tie build --attest). Default 0: standard
# library only, no attestation code in the image.
FROM --platform=$BUILDPLATFORM golang:${GO_VERSION}-bookworm AS frontend
ARG TARGETOS
ARG TARGETARCH
ARG ATTEST=0
ENV GOTOOLCHAIN=local CGO_ENABLED=0
WORKDIR /src/server
COPY server/ /src/server/
RUN case "$ATTEST" in 0) tags= ;; 1) tags=attest ;; *) echo "ATTEST is 0 or 1" >&2; exit 1 ;; esac \
 && GOOS="$TARGETOS" GOARCH="$TARGETARCH" go build -trimpath -tags "$tags" -ldflags="-s -w" -o /out/server .

# ---- test: worker and front-end tests on the target platform (make image-test) ----
FROM golang:${GO_VERSION}-bookworm AS gotoolchain
FROM ${DEBIAN_IMAGE} AS test
ARG TARGETARCH
RUN apt-get update \
 && apt-get install -y --no-install-recommends binutils make nasm python3 python3-numpy ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY --from=gotoolchain /usr/local/go /usr/local/go
ENV PATH=/usr/local/go/bin:$PATH GOTOOLCHAIN=local CGO_ENABLED=0
COPY Makefile /src/Makefile
COPY shared/ /src/shared/
COPY 01-qwen3-inference/ /src/01-qwen3-inference/
COPY aarch64/ /src/aarch64/
COPY server/ /src/server/
RUN case "$TARGETARCH" in \
      amd64) make inference test-worker-x86 test-server-x86 ;; \
      arm64) make inference-a64 test-worker-a64 test-server ;; \
      *) echo "unsupported TARGETARCH '$TARGETARCH'" >&2; exit 1 ;; \
    esac

# ---- (d) eval: engine + model; REPL by default, `-p "question"` answers once ----
FROM scratch AS eval
LABEL org.opencontainers.image.source="https://github.com/jpr5/llm.asm" \
      org.opencontainers.image.licenses="MIT"
COPY --from=engine /out/asm-llm /asm-llm
COPY --from=weights /out/model.asmbin /model/model.asmbin
COPY --from=licenses / /licenses/
USER 65532:65532
ENTRYPOINT ["/asm-llm", "-m", "/model/model.asmbin"]
CMD ["--chat"]

# ---- (e) server: engine + model + HTTP front end (PID 1), non-root ----
FROM scratch AS server
ARG MODEL_NAME=qwen3-0.6b
# /model/model.asmbin.kev for an image of a Kev decision model (the head file
# beside the pre-exported .asmbin in hf-weights); empty: no /v1/systemone
ARG KEV_HEAD=""
LABEL org.opencontainers.image.source="https://github.com/jpr5/llm.asm" \
      org.opencontainers.image.licenses="MIT"
COPY --from=engine /out/asm-llm /asm-llm
COPY --from=weights /out/model.asmbin /model/model.asmbin
COPY --from=weights /out/extra/ /model/
COPY --from=frontend /out/server /server
COPY --from=licenses / /licenses/
ENV LISTEN=:8080 ENGINE_PATH=/asm-llm MODEL_PATH=/model/model.asmbin MODEL_NAME=${MODEL_NAME} KEV_HEAD=${KEV_HEAD}
USER 65532:65532
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 CMD ["/server", "-healthcheck"]
ENTRYPOINT ["/server"]

# ---- (f) server-fetch: engine + HTTP front end, no model inside. The server
# downloads the pinned file (MODEL_URL, MODEL_SHA256, MODEL_SIZE) into
# /models on first start and checks it (server/fetch.go): for a model too
# large to carry in an image. Mount a volume on /models to keep it:
#   docker run --rm -p 8080:8080 -v tie-models:/models IMAGE
FROM tools AS fetchdir
RUN mkdir -p /models /fetch-licenses \
 && cp /usr/share/common-licenses/MPL-2.0 /fetch-licenses/MPL-2.0.TXT \
 && cp /usr/share/doc/ca-certificates/copyright /fetch-licenses/CA-CERTIFICATES.TXT

FROM scratch AS server-fetch
ARG MODEL_NAME=qwen3-0.6b
ARG MODEL_FILE=model.gguf
ARG MODEL_URL=""
ARG MODEL_SHA256=""
ARG MODEL_SIZE=""
LABEL org.opencontainers.image.source="https://github.com/jpr5/llm.asm" \
      org.opencontainers.image.licenses="MIT"
COPY --from=engine /out/asm-llm /asm-llm
COPY --from=frontend /out/server /server
COPY --from=tools /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=fetchdir /fetch-licenses/ /licenses/
COPY --from=licenses / /licenses/
COPY --from=fetchdir --chown=65532:65532 /models /models
ENV LISTEN=:8080 ENGINE_PATH=/asm-llm MODEL_PATH=/models/${MODEL_FILE} MODEL_NAME=${MODEL_NAME} \
    MODEL_URL=${MODEL_URL} MODEL_SHA256=${MODEL_SHA256} MODEL_SIZE=${MODEL_SIZE}
USER 65532:65532
VOLUME /models
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 CMD ["/server", "-healthcheck"]
ENTRYPOINT ["/server"]

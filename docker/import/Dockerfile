# The import image: makes an AMI of a released bare-metal image in the
# caller's own AWS account (docker/import/README.md). linux/amd64 and
# linux/arm64; everything it downloads at build time is pinned by version and
# sha256.
#
#   docker buildx build --platform linux/amd64,linux/arm64 \
#     --build-arg TIE_VERSION=0.6.0 -f docker/import/Dockerfile docker/import
ARG RUST_IMAGE=rust:1-slim-bookworm@sha256:e7e97f5b70b6b2ddad4aa07a235d2cf56863618ea254483aebf9e93fbac6f3bc
ARG DEBIAN_IMAGE=debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e

FROM ${RUST_IMAGE} AS coldsnap
ARG COLDSNAP_VERSION=0.12.0
# aws-sdk-ec2 at opt-level 3 needs more than 7 GB to compile (killed on an
# 8 GB c7i); at opt-level 1 it fits, and coldsnap only waits on it
ARG CARGO_BUILD_JOBS=2
ENV CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS}
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config libssl-dev ca-certificates \
 && cargo install --locked --root /out coldsnap --version "${COLDSNAP_VERSION}" \
      --config 'profile.release.package.aws-sdk-ec2.opt-level=1' \
 && /out/bin/coldsnap upload --help

FROM ${DEBIAN_IMAGE}
ARG TARGETARCH
ARG TIE_VERSION
ARG COSIGN_VERSION=3.1.6
ARG COSIGN_SHA256_AMD64=318a99ade4156a0c4113aa983b46c0a0830fa7896a096c63121ee47b610a94c6
ARG COSIGN_SHA256_ARM64=bbb2ebc765f483cf9fac42da8763dddc2b55b350ee12ea0c44a520a6d6d52334
ARG AWSCLI_VERSION=2.43.2
ARG AWSCLI_SHA256_AMD64=2202f3325020120d15bb607616addab35844abc415ed948a325aa8d6b634b705
ARG AWSCLI_SHA256_ARM64=52e04e8ca1543c04096cbea59e5cad719b7f3fbefe78745ada59eab35cee1a04
RUN test -n "${TIE_VERSION}" || { echo "build with --build-arg TIE_VERSION=MAJOR.MINOR.PATCH" >&2; exit 1; }
RUN set -eu; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates curl unzip gzip; \
    case "${TARGETARCH}" in \
      amd64) CS=${COSIGN_SHA256_AMD64}; AA=x86_64;  AS=${AWSCLI_SHA256_AMD64} ;; \
      arm64) CS=${COSIGN_SHA256_ARM64}; AA=aarch64; AS=${AWSCLI_SHA256_ARM64} ;; \
      *) echo "unsupported ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    curl -fsSLo /usr/local/bin/cosign "https://github.com/sigstore/cosign/releases/download/v${COSIGN_VERSION}/cosign-linux-${TARGETARCH}"; \
    echo "${CS}  /usr/local/bin/cosign" | sha256sum -c -; \
    chmod 755 /usr/local/bin/cosign; \
    curl -fsSLo /tmp/awscli.zip "https://awscli.amazonaws.com/awscli-exe-linux-${AA}-${AWSCLI_VERSION}.zip"; \
    echo "${AS}  /tmp/awscli.zip" | sha256sum -c -; \
    unzip -q /tmp/awscli.zip -d /tmp; /tmp/aws/install; \
    rm -rf /tmp/aws /tmp/awscli.zip; \
    apt-get purge -y unzip; apt-get autoremove -y; rm -rf /var/lib/apt/lists/*
COPY --from=coldsnap /out/bin/coldsnap /usr/local/bin/coldsnap
COPY tie-import /usr/local/bin/tie-import
ENV TIE_VERSION=${TIE_VERSION} \
    TIE_SOURCE=https://github.com/jpr5/llm.asm \
    TIE_PROJECT=tie \
    AWS_PAGER=""
LABEL org.opencontainers.image.title="tie import" \
      org.opencontainers.image.description="Makes an AMI of a released TIE bare-metal image in your own AWS account" \
      org.opencontainers.image.source="https://github.com/jpr5/llm.asm" \
      org.opencontainers.image.version="${TIE_VERSION}" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"
WORKDIR /work
ENTRYPOINT ["/usr/local/bin/tie-import"]

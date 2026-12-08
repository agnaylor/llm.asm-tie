# Container images (linux/amd64, linux/arm64)

One multi-stage `Dockerfile` at the repository root builds two images for
either platform, chosen by `TARGETARCH`:

| platform | engine | CPU |
|---|---|---|
| `linux/amd64` | x86-64 (`01-qwen3-inference`, `FAST_Q8`) | AVX2 + FMA + F16C (Intel Haswell, AMD Excavator / Zen or newer) |
| `linux/arm64` | AArch64 port (`aarch64/`, `Q8_VARIANT`) | ARMv8.2-A + dotprod + LSE (Graviton2+, Apple Silicon) |

Every build step runs on the build platform: both engines are assembled with
nasm or cross binutils, the front end is cross-compiled with Go, and the
weights are exported once and shared by both platforms. So a multi-arch
build needs no emulation. Only `make image-test`, which runs the tests on
the target platform, does on a foreign host.

| target | contents | entrypoint |
|---|---|---|
| `eval` | `/asm-llm`, `/model/model.asmbin` | `asm-llm -m /model/model.asmbin`, default argument `--chat` |
| `server` | the same plus `/server` (HTTP front end, `server/`) | `/server` as PID 1, port 8080, user 65532 |

Both are `FROM scratch`: no shell, no libc, nothing written to disk. They run
with a read-only root filesystem and all capabilities dropped.

Status. Built and run: the amd64 eval and server images on an AWS c7a
instance (AMD EPYC 9R14): both run as uid 65532 with a read-only root
filesystem, a chat completion returns, and the engine inside the image gives
the same output bytes as the native x86 binary. The arm64 eval and server
images ran on an Apple M5 (Linux VM under Docker Desktop). One multi-arch OCI
archive per target was built with `OCI_OUT`; its index lists linux/amd64 and
linux/arm64. The same build is published as
`ghcr.io/jpr5/llm.asm:eval-qwen3-0.6b` and `:server-qwen3-0.6b` (one tag per
target, both platforms), built from the merged code. The arm64 eval image
was pulled from the registry and run on the M5, the amd64 images on the
EPYC (same output hashes as the native binaries). Known not to
work: the amd64 image under Docker Desktop's x86 emulation on Apple silicon
(the engine dies with SIGSEGV); it runs on real x86.

Prebuilt, with the Qwen3-0.6B Q8_0 weights inside (about 615 MB per platform):

```bash
docker run --rm -it ghcr.io/jpr5/llm.asm:eval-qwen3-0.6b
docker run --rm ghcr.io/jpr5/llm.asm:eval-qwen3-0.6b -p "Hello" -n 64
docker run --rm -p 8080:8080 --read-only ghcr.io/jpr5/llm.asm:server-qwen3-0.6b
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":32}'
```

The amd64 image needs a CPU with AVX2, FMA and F16C. On a CPU without them
the engine prints one error line and exits with status 4 (checked only under
qemu CPU models, not on real pre-AVX2 hardware); in the server image the
worker exits on every restart and `/readyz` answers 503. The arm64 image
needs dotprod and LSE (Graviton2 or newer) and exits the same way without
them.

## Weights

The build never downloads weights unless asked. Give it a directory with the
Hugging Face files of a Qwen3 model with tied embeddings: Qwen3-0.6B (the
default everywhere), Qwen3-1.7B or Qwen3-4B, i.e. `config.json`,
`tokenizer.json` and either `model.safetensors` or the shards
`model-0000N-of-0000M.safetensors` (with or without
`model.safetensors.index.json`):

```bash
hf download Qwen/Qwen3-0.6B config.json model.safetensors tokenizer.json \
  --local-dir models/qwen3-0.6b-bf16
hf download Qwen/Qwen3-1.7B --include "*.json" "*.safetensors" --local-dir models/qwen3-1.7b-bf16
```

or a directory holding exactly one already exported `.asmbin`. The directory
is passed as a named build context (`--build-context hf-weights=DIR`), so it
is not part of the main build context. `--build-arg HF_DOWNLOAD=1` fetches
the files of `HF_REPO` (default `Qwen/Qwen3-0.6B`) from huggingface.co
inside the build instead: `config.json`, `tokenizer.json`, then the shards
listed in `model.safetensors.index.json` when the repository has one, else
`model.safetensors` (`HF_ENDPOINT` in `docker/export_weights.sh` selects a
mirror). Qwen3-8B and larger have an untied LM head and are refused by the
exporter.

### Images for another model

Tags follow the pattern `eval-<model>` / `server-<model>`, e.g.
`eval-qwen3-1.7b`. Set `MODEL_NAME` so the server reports the right model id
(`/v1/models`, the `model` field of responses):

```bash
make image-eval   WEIGHTS=models/qwen3-1.7b-bf16 TAG=qwen3-1.7b                        # -> asm-llm:qwen3-1.7b-eval
make image-server WEIGHTS=models/qwen3-1.7b-bf16 TAG=qwen3-1.7b MODEL_NAME=qwen3-1.7b
make image-server-multi WEIGHTS=models/qwen3-4b-bf16 MODEL_NAME=qwen3-4b IMAGE=registry.example.com/llm.asm:server-qwen3-4b
docker buildx build --platform linux/amd64,linux/arm64 --target eval \
  --build-arg HF_DOWNLOAD=1 --build-arg HF_REPO=Qwen/Qwen3-1.7B \
  -t registry.example.com/llm.asm:eval-qwen3-1.7b --push .
```

The images carry the weights: about 1.8 GB per platform for Qwen3-1.7B and
4.3 GB for Qwen3-4B. Both are published, for both platforms, as
`ghcr.io/jpr5/llm.asm:eval-qwen3-1.7b`, `:server-qwen3-1.7b`,
`:eval-qwen3-4b` and `:server-qwen3-4b`. The arm64 eval images were pulled
and run on the M5 (same output hash as the native build), and the arm64
1.7B server image answered a chat completion there; the amd64 images
for all three models were pulled and run on the EPYC (same output hashes;
the server images answered a chat completion).

Images for redistribution are built with `scripts/dist/build-push.sh`, which
adds the licence files (`/licenses`), labels and attestations to the targets
below: [docs/DISTRIBUTION.md](../docs/DISTRIBUTION.md). Further build
arguments it uses: `MODEL_ARCH` (`qwen3`, or `qwen35` for the x86 engine of
a Qwen3.5 model), `KEV_HEAD` (server image of a Kev model), and the build
context `licenses`. A directory with one stock `.gguf` file is accepted as
weights; both engines read it (`MODEL_ARCH=qwen35` for a Qwen3.5 file on
x86-64).

The `server-fetch` target is a server image without a model: build
arguments `MODEL_URL`, `MODEL_SHA256`, `MODEL_SIZE` and `MODEL_FILE` give
the file the server downloads into `/models` on first start and checks
([server/README.md](../server/README.md#model-file-downloaded-at-start)).
`make image-server SERVER_TARGET=server-fetch` builds it. Run it with a
volume, so the file is downloaded once:

```bash
docker run --rm -p 8080:8080 -v tie-models:/models ghcr.io/jpr5/tie:server-qwen3.6-35b-a3b-ud-q4_k_m
```

## Build

One platform, loaded into the local image store:

```bash
make image-eval   WEIGHTS=models/qwen3-0.6b-bf16      # -> asm-llm:latest-eval (host platform)
make image-server WEIGHTS=models/qwen3-0.6b-bf16 PLATFORM=linux/arm64
make image-test   PLATFORM=linux/amd64                # worker + server tests on that platform
```

One multi-arch tag (manifest list for linux/amd64 and linux/arm64). A
multi-platform build needs a buildx builder that can export one, for example
`docker buildx create --use` (docker-container driver), and goes to a
registry or to an OCI layout archive:

```bash
make image-server-multi WEIGHTS=models/qwen3-0.6b-bf16 IMAGE=registry.example.com/asm-llm:1.0   # push
make image-eval-multi   WEIGHTS=models/qwen3-0.6b-bf16 IMAGE=asm-llm:1.0-eval OCI_OUT=build/asm-llm-eval.oci.tar
```

Variables: `IMAGE` (default `asm-llm`; the full `registry/name:tag` for the
`-multi` targets), `TAG` (`latest`), `WEIGHTS`, `PLATFORM` (host platform),
`PLATFORMS` (`linux/amd64,linux/arm64`), `OCI_OUT`, `FAST_Q8` (x86: 1 INT8
kernel, 0 FP32 activations), `Q8_VARIANT` (ARM fast kernel, `rt`), `HF_DOWNLOAD` (0), `ATTEST`
(0; 1 builds the server with TPM attestation, [ATTESTATION.md](../docs/ATTESTATION.md)), `DOCKER_FLAGS`
(extra build flags). The same without make:

```bash
docker buildx build --platform linux/amd64,linux/arm64 --target server \
  --build-context hf-weights=models/qwen3-0.6b-bf16 \
  --build-arg Q8_VARIANT=rt \
  -t registry.example.com/asm-llm:1.0 --push .
```

Other build arguments: `SCALE_DTYPE` (`fp16` default, `fp32` for `.asmbin`
v1), `HF_REPO` (`Qwen/Qwen3-0.6B`), `HF_REVISION` (`main`), `MODEL_NAME`
(`qwen3-0.6b`, server image only). `make` passes `HF_REPO` and `MODEL_NAME`
when they are set.

## Run the eval image

```bash
docker run -it --rm asm-llm:latest-eval                     # chat REPL (/clear, /think, /quit)
docker run --rm asm-llm:latest-eval -p "Explain how a CPU cache works in 3 concise sentences." -n 64
docker run --rm asm-llm:latest-eval -p "Hello" -n 64 -t 8 --temp 0.7 --seed 1
docker run --rm --cpus=4 asm-llm:latest-eval -p "Hello" -n 64   # 3 threads
```

Arguments after the image name go to the engine (`-m /model/model.asmbin` is
already set). Its statistics go to stderr; on arm64 the decode line ends with
the kernel chosen at startup, and `--kernel <name>` forces one (see the
[docs/USAGE.md](../docs/USAGE.md#kernel-selection)).

## Threads and `--cpus`

Without `-t` both engines run one thread per usable CPU: the affinity
mask, capped by the cgroup CPU quota (`docker run --cpus=N` sets one,
rounded up); at most 64 threads. So `--cpus=4` gives 4 threads, and
`--cpuset-cpus` limits the count through the affinity mask. The server image
passes the same count as `-t` when `THREADS=0`. The amd64 eval image with
`--cpus=1` runs 1 thread ([docs/VERIFICATION.md](../docs/VERIFICATION.md#threads-cpu-quotas-numa)).

More threads than CPUs costs a lot, so do not set `-t` or `THREADS` above
the CPUs the container may use. With the engine confined to 8 cores
(Graviton2, decode tok/s): 16 threads 123.2, 32 threads 74.7.

## Memory

The figures in this section were measured with the ARM engine that mapped the
model file and, for some kernels, worked on a copy of the weights. The engine
now reads the weights into memory once, in the layout of the selected kernel
([docs/MODELS.md](../docs/MODELS.md#memory)): every case should be at the
"no weight copy" figure, the "with copy" columns are upper bounds, and the
load reads the whole file before the first token. None of that has been
measured on hardware yet.

Peak RSS of the ARM engine with Qwen3-0.6B at 8 threads, measured on
Graviton with a short prompt:

| case | peak RSS |
|---|---:|
| no weight copy | 631 MB |
| weight copy (kernels `il16sdot` / `il8mmla`, or the NUMA copy) | 849 MB (787 MB on Graviton5) |

Which case applies follows from the kernel table in the
[docs/USAGE.md](../docs/USAGE.md#kernel-selection): Graviton2 copies
up to 16 threads; Graviton3, Graviton4 and Apple always; Graviton5 up to 4
threads (`il16sdot`) and from 3 threads (NUMA copy). The x86 engine makes no
copy. The copy also adds load time: 0.18-0.37 s instead of 0.08-0.15 s for a
16-token run.

The KV cache is an anonymous mapping sized for the full context (`-c`,
`CTX_LEN`, default 2048: about 470 MB for Qwen3-0.6B); its pages become
resident as the context fills, so a long conversation adds up to that much
to the numbers above.

Larger models (estimates: the mapped file, plus the KV cache at the default
context of 2048, plus the embedding again when the weights are copied;
measured short-prompt figures are in [docs/MODELS.md](../docs/MODELS.md)):

| model | no copy, short prompt | no copy, full context | with copy, full context |
|---|---:|---:|---:|
| Qwen3-1.7B | 1.9 GB | 2.3 GB | 2.6 GB |
| Qwen3-4B | 4.3 GB | 4.9 GB | 5.3 GB |

Give the container that much memory (for example `--memory 3g` / `6g`, and
raise the ECS template's reservation). The ECS template in [deploy/aws](../deploy/aws/README.md)
reserves 2048 MiB.

## Run the server image

The server listens on port 8080 (`LISTEN`, default `:8080`). Every setting
is a flag or an environment variable; the ones most often changed are
`THREADS` (0 = automatic), `CTX_LEN` (2048), `QUEUE_SIZE` (4),
`REQUEST_TIMEOUT` (5m), `DEFAULT_MAX_TOKENS` (512), `MODEL_NAME`
(`qwen3-0.6b`), `LOG_FORMAT` (`text` or `json`), `ENGINE_ARGS` (extra engine flags) and `TIE_EXACT`. The engine's mode flags change only how prompt chunks read Q4_K weights; with the Q8_0 weights of the released images every mode gives exact output ([server/README.md](../server/README.md#engine-mode)). `TIE_EXACT=1` keeps exact mode for Q4_K weights. Keep `QUEUE_SIZE` short
behind a load balancer and make it long for a single instance:
[server/README.md](../server/README.md#queue-size-behind-a-load-balancer-or-on-its-own). The image sets
`ENGINE_PATH=/asm-llm` and `MODEL_PATH=/model/model.asmbin`. Full table:
[server/README.md](../server/README.md#configuration).

HTTPS is off by default. To let the server terminate TLS, mount a
certificate and key readable by user 65532 and set `TLS_CERT` and `TLS_KEY`
(optionally `TLS_CLIENT_CA` for client certificates); the port stays 8080
and the image's health check follows
([server/README.md](../server/README.md#tls)). `API_KEY`, or
`API_KEY_FILE` with a mounted file, requires a bearer token on everything
except `/healthz` and `/readyz`
([server/README.md](../server/README.md#bearer-token)). Neither was tested
in the images:

```bash
docker run --rm -p 8443:8080 --read-only --cap-drop ALL -v /etc/asm-llm/tls:/tls:ro \
    -e TLS_CERT=/tls/tls.crt -e TLS_KEY=/tls/tls.key -e API_KEY_FILE=/tls/api-key ghcr.io/jpr5/llm.asm:server-qwen3-0.6b
```

```bash
docker run --rm -p 8080:8080 --read-only --cap-drop ALL \
  --security-opt no-new-privileges --cpus=8 asm-llm:latest-server

curl -s localhost:8080/readyz
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain how a CPU cache works in 3 sentences."}],"max_tokens":128}'
curl -sN localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a haiku about assembly."}],"max_tokens":64,"stream":true}'
curl -s localhost:8080/v1/models
curl -s localhost:8080/metrics
```

Speculative decoding: set `DRAFT_MODEL_PATH` to a draft model of the same
tokenizer (`DRAFT_K`, `DRAFT_P_MIN` optional); greedy answers stay the
model's own, byte for byte
([server/README.md](../server/README.md#speculative-decoding)). The
`server-qwen3-0.6b-q8_0` image carries Qwen3-0.6B, the draft for Qwen3-8B
and larger, so it runs both: the big model from a mounted GGUF file, its own
`/model/model.asmbin` as the draft. Run on an Apple M5 Max (arm64, Docker
Desktop) with Qwen3-8B Q4_K_M; the answer was the same bytes as without the
draft:

```bash
mkdir -p models && curl -L -o models/Qwen3-8B-Q4_K_M.gguf \
  https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf
docker run --rm -p 8080:8080 -v $PWD/models:/models:ro \
  -e MODEL_PATH=/models/Qwen3-8B-Q4_K_M.gguf -e MODEL_NAME=qwen3-8b \
  -e DRAFT_MODEL_PATH=/model/model.asmbin ghcr.io/jpr5/tie:server-qwen3-0.6b-q8_0
```

The image's 0.6B model holds at most 4,096 tokens of context; for a longer
`CTX_LEN`, mount Qwen's `Qwen3-0.6B-Q8_0.gguf` as the draft instead.

API, configuration and limitations: [server/README.md](../server/README.md).
The image's `HEALTHCHECK` runs `/server -healthcheck` (GET `/readyz` on the
listen port), since there is no shell for a curl-style probe.

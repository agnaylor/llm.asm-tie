# TIE: Trusted Inference Engine

**An LLM server with almost nothing under it.** It serves an OpenAI-compatible API on AWS, Azure or Google Cloud, CPU only, inside your own network, in two forms:

- **A container:** the assembly engine behind a small Go server, one multi-arch image for ARM64 and x86-64. Runs anywhere containers run, with TLS and a bearer token built in.
- **A bare-metal image:** the same engine with no operating system at all. One UEFI image holding the engine, network drivers, TCP/IP and an HTTP server, all in assembly. ARM64 on AWS, Azure and Google Cloud; x86-64 on AWS, Azure and Google Cloud (N2 and the other virtio-net machine types).

Site: [trustedinference.ai](https://trustedinference.ai).

TIE grew out of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm): Qwen3 inference in x86-64 assembly, its `.asmbin` weight format and exporter, and an experimental bare-metal OS. TIE adds the ARM64 engine, stock GGUF loading, the OpenAI-compatible HTTP server, multi-arch container images, and the bootable cloud image with its own drivers and network stack. The server and the container images run the x86-64 engine as well as the ARM64 one (the x86-64 bare-metal image runs on AWS, Azure and Google Cloud), so both architectures ship from one project. The repository keeps its original name.

Either way the engine is one static binary of about 95 KB (ARM64) or 45 KB (x86-64) with no libc and no runtime dependencies, small enough to read end to end.

**For enterprises**

- **Almost nothing to audit.** The bare-metal image is about 38,000 lines of assembly, comments included, and that's everything between the cloud's firmware and the model. No kernel, no libc, no Python, no ML framework, no GPU stack, no shell, nothing to patch but the image.
- **Paid for out of compute you already have.** It runs on CPUs: nodes you've already provisioned, or an ordinary instance. No per-token bill.
- **Stays in your network.** No outside API, so no third-party outage, rate limit, price change or data-retention terms. Works air-gapped.

**For builders**

- **You can read all of it.** One codebase, one language, from firmware handoff to the last token on the wire.
- **Quick on cheap ARM.** Faster than llama.cpp at generating text on Graviton2 to 4 for every model measured ([Performance](#performance)).
- **Boots fast.** On a c7g.xlarge, launch to first completion took [15.5 to 22.5 s](docs/BAREMETAL.md#cold-start-against-linux) (medians of two sets of three launches), against 50.0 s for the same engine on Linux, at the same speed once running (98.4 tokens/s against 97.0).
- **llama.cpp's quality, and the same bytes everywhere in exact mode.** Perplexity within 0.5% of llama.cpp on the same GGUF file across nine Qwen3 and Qwen3.5 files. Exact mode gives the same bytes on ARM64 and x86-64 at any thread count, at full speed: every kernel sums each block in integer and does one float step per block ([docs/VERIFICATION.md](docs/VERIFICATION.md#what-exact-means)). The released images give exact output.

What's in the repo:

- The engine: Qwen3 and Qwen3.5 inference in pure A64 assembly, ported from [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm), plus the original x86-64 engine. Reads `.asmbin` and stock GGUF files, Llama 3.x, Qwen2.5 and Mistral v0.3 GGUF files included.
- The bare-metal image: UEFI boot, drivers for the AWS, Azure and Google network cards, its own TCP and HTTP ([docs/BAREMETAL.md](docs/BAREMETAL.md)).
- For when you do want Linux: an OpenAI-compatible Go server ([server/](server/README.md)) and multi-arch container images.

Status: early. Real models run on all three clouds and match the Linux engine's output. One security review has been done, not an outside audit: what is and is not defended is in [docs/SECURITY.md](docs/SECURITY.md). The bare-metal image speaks plain HTTP with a bearer token, so keep it on a private network behind a load balancer.

[Quick start](#quick-start) · [Performance](#performance) · [Models](#models) · [What's coming](#whats-coming) · [Benchmarks](docs/BENCHMARKS.md) · [Usage](docs/USAGE.md) · [Testing](docs/TESTING.md) · [Verification](docs/VERIFICATION.md) · [Design](aarch64/DESIGN.md) · [MIT License](LICENSE)

## Quick start

Run it on a Graviton instance, an Apple silicon Mac or an x86-64 machine with AVX2. The image picks the right engine; Qwen3-0.6B Q8_0 weights are inside:

```bash
docker run --rm -it ghcr.io/jpr5/tie:eval-qwen3-0.6b                 # chat
docker run --rm ghcr.io/jpr5/tie:eval-qwen3-0.6b -p "Hello" -n 64     # one-shot
docker run --rm -p 8080:8080 ghcr.io/jpr5/tie:server-qwen3-0.6b       # OpenAI-compatible server
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":32}'
```

Larger models: put `qwen3-1.7b` (1.8 GB of weights) or `qwen3-4b` (4.3 GB) in the tag in place of `qwen3-0.6b`.

On Kubernetes, the Helm chart in `deploy/helm/tie` runs any server image on arm64 or x86-64 nodes with a generated token: `helm install tie deploy/helm/tie --set model=qwen3-0.6b-q8_0` ([docs/kubernetes.md](docs/kubernetes.md)).

Every published image, with its `docker run` line: `curl https://trustedinference.ai/images`. The bare-metal image of each released model is on the [GitHub release](https://github.com/jpr5/llm.asm/releases) as `tie-<model>-v<version>-arm64.img.gz`, with its checksum and signature: how to check it and make a cloud image of it is in [docs/DISTRIBUTION.md](docs/DISTRIBUTION.md#the-raw-image).

<!-- public-amis:limited -->
On AWS recent releases are also public AMIs in us-west-2. Look up the newest one by owner and name rather than copying an id:

```bash
AMI=$(aws ec2 describe-images --region us-west-2 --owners 035136508051 \
  --filters 'Name=name,Values=tie-qwen3-0.6b-q8_0-v*-arm64' \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
aws ec2 run-instances --region us-west-2 --image-id "$AMI" --instance-type c7g.xlarge \
  --metadata-options HttpTokens=required --user-data 'TIE_TOKEN=<token>'
```

To run it in another region, copy it into your own account there first (the copy is private to you, and its snapshot is billed to you):

```bash
aws ec2 copy-image --source-region us-west-2 --source-image-id "$AMI" --region eu-central-1 --name tie-qwen3-0.6b-q8_0-arm64
```

Our AWS account is new, and AWS lets a new account make only 5 AMIs public per region until it raises the limit. We've asked for more; until then older releases aren't public. For any release in any region, make the AMI in your own account with our import image. It downloads the bare-metal image from the release, checks its signature and checksum, uploads it as a snapshot and prints the AMI id:

```bash
V=$(basename "$(curl -sLo /dev/null -w '%{url_effective}' https://github.com/jpr5/llm.asm/releases/latest)")
AMI=$(docker run --rm -v ~/.aws:/root/.aws:ro -e AWS_PROFILE \
  ghcr.io/jpr5/tie:import-$V qwen3-0.6b-q8_0 --region us-west-2)
```

The permissions it needs, checking the import image yourself, and the manual steps without Docker: [docs/DISTRIBUTION.md](docs/DISTRIBUTION.md#your-own-ami). Once AWS raises our limit, the AMIs of the two newest releases will all be public; older ones are removed.
<!-- /public-amis:limited -->
<!-- public-amis:open (switched off)
On AWS the two newest releases are also public AMIs in us-west-2. Look up the newest one by owner and name rather than copying an id:

```bash
AMI=$(aws ec2 describe-images --region us-west-2 --owners 035136508051 \
  --filters 'Name=name,Values=tie-qwen3-0.6b-q8_0-v*-arm64' \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
aws ec2 run-instances --region us-west-2 --image-id "$AMI" --instance-type c7g.xlarge \
  --metadata-options HttpTokens=required --user-data 'TIE_TOKEN=<token>'
```

To run it in another region, copy it into your own account there first (the copy is private to you, and its snapshot is billed to you):

```bash
aws ec2 copy-image --source-region us-west-2 --source-image-id "$AMI" --region eu-central-1 --name tie-qwen3-0.6b-q8_0-arm64
```

For an older release, or to build the AMI yourself in any region, use the import image: [docs/DISTRIBUTION.md](docs/DISTRIBUTION.md#your-own-ami).

Your own fine-tuned model: `scripts/tie build model.gguf --name NAME --base REPO@COMMIT --license FILE` checks the file, records an exact-mode reference answer and builds the same container, raw and AMI images we ship, in your own environment: [docs/build-your-own.md](docs/build-your-own.md).
/public-amis:open -->

Proof of which model is running: on an AMD SEV-SNP confidential VM (verified on Azure, AWS and Google Cloud) the server can measure its engine, model and TLS key at start and serve evidence rooted in AMD's signature chain (an image built with `scripts/tie build --attest`, run with `TIE_ATTEST=1`; `scripts/tie verify --attest URL`): [docs/ATTESTATION.md](docs/ATTESTATION.md).

Each engine in the server runs up to 4 requests side by side (`SLOTS`) where it can decode them together (Qwen3 with Q8_0 weights on an ARM CPU with i8mm, Graviton3 and later, or on x86 with AVX2), otherwise one at a time, and queues 4 more; past that it answers 503 at once. That suits several instances behind a load balancer. For a single instance, raise `QUEUE_SIZE` so clients wait instead: [which to pick](server/README.md#queue-size-behind-a-load-balancer-or-on-its-own). The bare-metal image does the same with `slots=` and `queue=` in its `LLM.CFG`, same defaults ([docs/BAREMETAL.md](docs/BAREMETAL.md#requests-at-once)).

Build it natively on an ARM64 Linux host (GNU `as` and `ld` only):

```bash
git clone https://github.com/jpr5/llm.asm.git && cd llm.asm
make inference-a64
python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin --scale-dtype fp16
./build/a64/asm-llm -m models/qwen3-0.6b-q8_0.asmbin --chat
```

On x86-64, `make inference` builds the original engine (`nasm` and `ld`). Qwen3-1.7B and Qwen3-4B use the same commands; the exporter reads the sharded checkpoints directly ([docs/MODELS.md](docs/MODELS.md#export)).

## Performance

Lead over llama.cpp in decode tok/s with 8-bit weights (Q8_0), each engine at its best thread count:

| | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B | Qwen3.5-2B |
|---|---:|---:|---:|---:|
| Graviton2 | 11% | 6% | 4% | 9% |
| Graviton3 | 15% | 10% | 6% | 20% |
| Graviton4 | 22% | 11% | 6% | 21% |
| Graviton5 | 14% | 7% | -7% | - |

Method: median of 3 interleaved rounds on `.16xlarge` instances, one instance per type. At one thread the two engines are level.

Graviton5 has two NUMA nodes. Its row is against llama.cpp under `numactl --interleave=all`, from a separate run; Qwen3.5-2B has no such run. Without interleaving llama.cpp is further behind on every model.

Time to first response: prompts are read 128 tokens at a time. On a c8g.4xlarge (Graviton4, 16 threads, Qwen3-0.6B) that is about 1,610 tok/s for a 512-token prompt and 910 for 2,048 tokens. Every Graviton generation: [TTFR](docs/BENCHMARKS.md#time-to-first-response-ttfr).

Decoding 16 sequences together: 1,221 tok/s against llama.cpp's 999 on a Graviton3, 1,355 against 1,035 on a Graviton4 ([docs/BENCHMARKS.md](docs/BENCHMARKS.md#graviton3-and-graviton4-several-sequences-long-contexts-and-prompts)). The server batches concurrent requests the same way: on 12 Graviton3 CPUs one engine serves 221 tok/s to one client and 540 tok/s to four, each answer byte-identical to what it would be alone ([server/README.md](server/README.md#slots)).

Instance size matters on Graviton5: on a 16-vCPU c9g.4xlarge one request's decode stops gaining at about 8 threads, and a c9g.16xlarge decodes twice as fast at 16 threads. A c8g.4xlarge (Graviton4) scales to all 16 vCPUs. [Which size to pick](docs/BENCHMARKS.md#thread-count-and-instance-size).

4-bit weights on Graviton2 to Graviton5, best thread counts: Q4_0 is 2% to 22% ahead of llama.cpp Q4_0 (the better of its builds with and without KleidiAI), Q4_K 3% to 29% ahead of Q4_K_M. At one thread Q4_0 is between 8% behind and 10% ahead. Full tables for every thread count, the Apple M5 and x86 numbers, the method and the caveats: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Models

| Model | Weight formats | Status |
|---|---|---|
| Qwen3-0.6B | `.asmbin` v2 (default), v1 | verified on hardware (Graviton2-5, Apple M5, EPYC) |
| Qwen3-1.7B | `.asmbin` v2 (default), v1 | verified on hardware with the real weights (Graviton2-5, Apple M5, EPYC) |
| Qwen3-4B | `.asmbin` v2 (default), v1 | verified on hardware with the real weights (Graviton2-5, Apple M5, EPYC) |
| Qwen3, 4-bit weights | `.asmbin` v4 with Q4_K or Q4_0 layer matrices (`--quant q4_k`, `--quant q4_0`) | real weights run on Graviton2-5 and an Apple M5; not on x86 hardware |
| Qwen3.5-2B | `.asmbin` v3 | real weights run on Graviton2-5, an Apple M5 and an EPYC; test suites on synthetic models only |
| Qwen3-8B, 14B, 32B | GGUF, `.asmbin` v2 / v1 with an untied LM head (both engines) | Qwen's Q8_0 GGUF files on Graviton4 (all three) and Sapphire Rapids (8B, 14B): perplexity within 0.5% of llama.cpp's, prompts 1.2–1.45× and decode 0.9–1.08× its speed on Graviton4; the `.asmbin` form on generated files only |
| Qwen3.5-4B | `.asmbin` v3 | runs as the base of Kev-4B on Graviton3 (0.840 accuracy on Kev's test suite, against Kev's 0.838); not run as a chat model |
| Llama 3.2-1B Instruct | GGUF (both engines) | stock Q8_0 file: prompt ids and logits match a numpy reference, coherent answers; on Graviton4 and on EPYC Genoa and Sapphire Rapids, also through the server |
| Qwen2.5 (and Qwen2.5-Coder, DeepSeek-R1-Distill-Qwen, same architecture) | GGUF (both engines) | stock Qwen2.5-0.5B-Instruct, Qwen2.5-Coder-1.5B-Instruct and DeepSeek-R1-Distill-Qwen-1.5B Q8_0 files, as above |
| Mistral-7B-Instruct v0.3 | GGUF (both engines) | real weights on Graviton4, EPYC Genoa and Sapphire Rapids: answers and logits match the numpy reference, also through the server; prompt ids match llama.cpp's tokenizer; on Graviton4 prompts 1.3–1.5× and decode up to 1.2× llama.cpp's speed; on x86 the 8-bit file decodes at about llama.cpp's speed and reads prompts more slowly |
| SmolLM2 | GGUF (ARM64 engine) | SmolLM2-1.7B-Instruct Q8_0 on Graviton4: answers and logits match the numpy reference, also through the server; prompt ids match llama.cpp's tokenizer but for one case; prompts 1.1–1.3× and decode 0.9–1.2× llama.cpp's speed |
| Granite 3.0 / 3.1 | GGUF (ARM64 engine) | granite-3.1-2b- and 8b-instruct Q8_0 on Graviton4: answers and logits match the numpy reference, also through the server; prompt ids match llama.cpp's tokenizer; prompts 1.3–1.7× and decode 1.05–1.3× llama.cpp's speed |
| Phi-4-mini-instruct | GGUF (both engines) | Phi-4-mini-instruct Q8_0 on Graviton4, EPYC Genoa and Sapphire Rapids: answers and logits match the numpy reference, also through the server; prompt ids match llama.cpp's tokenizer; on Graviton4 prompts 1.3–1.4× and decode 0.99–1.08× llama.cpp's speed, on x86 decode about level and prompts slower |
| Gemma 4 12B, 31B, E2B, E4B and 26B-A4B, text | GGUF (both engines) | 12B Q8_0 on an Apple M5 Max: prompt ids, chat ids and 8 of 8 greedy answers equal llama.cpp's, also after a 3,539-token prompt; 31B Q8_0 on Graviton4: 7 of 8; Q4_K_M runs its Q4_K matrices and LM head as Q4_K (6 of 8); E2B and E4B Q8_0 (per-layer embeddings, shared KV layers) on the M5 Max: 6 of 8 each; 26B-A4B Q8_0 (experts) on Graviton4 and Sapphire Rapids: 6 and 8 of 8; x86 (AVX2, AVX-512, AMX) and ARM64 the same bytes in exact mode for all six files |
| gpt-oss-20b, text | GGUF (both engines) | ggml-org's MXFP4 file on an Apple M5, Graviton4 and Sapphire Rapids: chat ids equal llama.cpp's, 5 of 8 greedy answers equal (llama.cpp with and without flash attention differs from itself as much); MXFP4 experts run as they are; ARM64 and x86 the same bytes in exact mode; prompts 1.09–1.30× and writing 1.04–1.20× llama.cpp's speed; reasoning shown as Qwen3's thinking; gpt-oss-120b takes the same path, not run |
| Nemotron 3 Nano 4B | GGUF (both engines) | NVIDIA's Q4_K_M file on an Apple M5 Max, Graviton4 and Sapphire Rapids: chat ids equal llama.cpp's, 8 of 10 greedy answers equal, about as close to a float64 reference as llama.cpp; ARM64 and x86 the same bytes in exact mode; prompts 3.0–4.0× and writing 1.07–1.6× llama.cpp's speed; the 30B-A3B (experts) refused for now |
| Llama 3.1-8B, Qwen2.5-7B | GGUF (both engines) | bartowski's Q8_0 files on Graviton4 and Sapphire Rapids: correct answers; Qwen2.5-7B within 0.3% of llama.cpp's perplexity; Llama 3.1-8B 1% lower, with logits further from llama.cpp's than the Qwen files' (cause not found). Qwen2.5-14B not run |

Both engines also load a stock GGUF file as it is (`-m model.gguf`): Qwen3 and Qwen3.5 files with Q8_0 weights, Qwen3 and Qwen3.5 Q4_K_M files (Q4_K tensors run as they are), and files of other K types or float weights (Q6_K, Q5_K, Q3_K, Q2_K, F32, F16, BF16: turned into 8-bit Q8_0 rows at load, where llama.cpp runs them as they are; Q5_K, Q6_K and BF16 were run on real files). The x86 engine runs a tensor group whose type changes from layer to layer (Q4_K_M, Q4_K_S) as Q8_0. Both engines also run Llama 3.x and Qwen2 / Qwen2.5 GGUF files, the ARM64 engine SmolLM2 and Granite 3.x GGUF files too ([docs/MODELS.md](docs/MODELS.md#llama-3x-and-qwen25-gguf)), and both run Phi-4-mini ([Phi-4-mini](docs/MODELS.md#phi-4-mini-gguf)) and gpt-oss ([gpt-oss](docs/MODELS.md#gpt-oss-gguf)). Shapes, file sizes, format versions, export commands, GGUF support, load-time limits and memory use: [docs/MODELS.md](docs/MODELS.md).

## What is in the repository

- **ARM64 engine** (`aarch64/`): Q8_0 inference for AArch64 Linux in pure A64 assembly, byte-identical to the x86 engine, with one of five int8 matmul kernels picked at startup. Design: [aarch64/DESIGN.md](aarch64/DESIGN.md).
- **x86-64 engine** (`01-qwen3-inference/`, `shared/`): upstream's engine, with a CPU feature check, a thread count that respects cgroup CPU quotas, load-time model checks and a Qwen3.5 build. See [docs/USAGE.md](docs/USAGE.md#x86-64-engine).
- **Server** (`server/`): a Go HTTP front end for either engine, driving it through `--worker` mode (on ARM several requests decoded together per engine): OpenAI-compatible chat completions with SSE streaming, `logprobs` and `logit_bias`; `/v1/decide`, which answers yes/no and multiple-choice questions from one forward pass over the prompt instead of generating text ([how, and what it is not](server/README.md#decisions-v1decide)); `/healthz`, `/readyz`, `/metrics`. See [server/README.md](server/README.md). With a [Kev](https://github.com/jaredpalmer/kev) decision model (Kev-0.8B: a LoRA and a trained pointer head on Qwen3.5-0.8B-Base, exported with `--kev`) it also serves `POST /v1/systemone` in the shape of Kev's own server: [server/README.md](server/README.md#kev-decision-models-v1systemone). Kev-0.8B ran on the development host (x86-64 natively, ARM64 under qemu), Kev-4B on Graviton3.
- **Images** (`Dockerfile`, `docker/`, `deploy/aws/`, `deploy/helm/`): one `Dockerfile` builds an `eval` image and a `server` image for linux/amd64 and linux/arm64, also as a single multi-arch tag; ECS task and service files are untested templates; a Helm chart runs the server images on Kubernetes. See [docker/README.md](docker/README.md), [deploy/aws/README.md](deploy/aws/README.md) and [docs/kubernetes.md](docs/kubernetes.md). Each tag `v*` builds, signs and publishes the container images and attaches the signed raw images to the GitHub release, and publishes them as public AMIs in three AWS regions; Azure and Google Cloud images are made from the raw images by hand: [docs/DISTRIBUTION.md](docs/DISTRIBUTION.md).
- **Bare-metal image** (`aarch64/baremetal/`, `scripts/baremetal/`): a UEFI application of about 100 KB that boots an ARM64 machine straight into the same engine and serves the same API with no operating system; runs on AWS Graviton (ENA), Azure (Hyper-V netvsc), Google Cloud C4A (gVNIC) and under QEMU. See [docs/BAREMETAL.md](docs/BAREMETAL.md).

The exporter (`scripts/export_weights.py`) is upstream's, extended for sharded checkpoints, streaming and Qwen3.5: [docs/MODELS.md](docs/MODELS.md#exporter).

## Build, run, test

```bash
make inference                     # x86-64 host: x86 engine; aarch64 host: A64 engine. -> build/asm-llm
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Hello" -n 64
make server                        # -> build/server/server
make test-a64-native GOLDEN=/path/to/golden-a64.tar.gz    # aarch64: every A64 suite
```

The ARM engine needs ARMv8.2-A with dotprod and LSE atomics (Graviton2 or newer, Apple silicon under Linux); the x86 engine needs AVX2, FMA and F16C (upstream's `AVX1=1` build runs Q8_0 files on Sandy Bridge and Ivy Bridge: [docs/USAGE.md](docs/USAGE.md#x86-64-engine)). Modes, kernel selection, thread counts, CPU quotas, NUMA and worker mode: [docs/USAGE.md](docs/USAGE.md). Every test target, natively and under `qemu-aarch64`: [docs/TESTING.md](docs/TESTING.md).

On ARMv8.0 boards without dotprod/LSE (Cortex-A72: Radxa ROCK 4D, Raspberry Pi 4), build with `A64_PORTABLE=1`: it reimplements `sdot` exactly with `SMULL`/`SADDLP`, replaces LSE atomics with LL/SC, and keeps the exact Q8 kernel byte-identical to x86 and each fast kernel byte-identical to the same kernel of the default build. Both builds run Q8_0, Q4_0 and Q4_K models; the exact build gives the default exact build's bytes on all of them, the fast build uses one fixed kernel. What it is and what it leaves out: [docs/USAGE.md](docs/USAGE.md#armv80-build); how it is tested under `qemu-aarch64 -cpu cortex-a72`: [docs/TESTING.md](docs/TESTING.md#armv80-build). Board setup, models, benchmarks and the supported test suites for the ROCK 4D, as its contributor measured them, are in [`rock-4d/`](rock-4d/).

## Verified and not verified

Exact mode on Graviton2 to Graviton5 and an Apple M5 gives the same output as the x86 engine on an EPYC 9R14 for the real Qwen3-0.6B, 1.7B and 4B weights, and all fast kernels give the same bytes as each other on each Graviton. The native test suites pass on Graviton2 to Graviton5, with the Q4 and Qwen3.5 suites. The real Qwen3.5-2B weights reproduce the golden token ids of the Hugging Face reference on the same machines. Not tested, among others: the ECS deployment, real pre-AVX2 x86 hardware, cgroup v1 hosts, machines with more than two NUMA nodes, and benchmark repeatability across days. The records and the full not-tested list: [docs/VERIFICATION.md](docs/VERIFICATION.md).

## What's coming

In rough order:

- **gVNIC for the x86-64 bare-metal image.** It boots AWS (c7i, c7a), Azure (the v7 sizes) and Google Cloud's N2 into the inference server today; Google's C3 and later machine types need a gVNIC driver ([docs/BAREMETAL-X86.md](docs/BAREMETAL-X86.md)).
- **More models.** The engine is moving to hand-tuned kernels driven by a per-model layer table, so a new family is a table plus at most one kernel. Wave 1: Llama 3.x, Qwen2.5 and Qwen2.5-Coder, DeepSeek-R1 distills (their GGUF files run on both engines and through the server, on Graviton4, EPYC Genoa and Sapphire Rapids; the architecture flags are a first step toward the table; SmolLM2 and Granite 3.x run on the ARM64 engine), Phi-4-mini, Mistral and Ministral, Qwen3 8B and up, Qwen3.5 0.8B/4B/9B. Gemma 4 12B and 31B (dense) run on both engines; next the E2B / E4B models (per-layer embeddings) and the 26B mixture of experts. On the decision side, Kev-4B runs, with a server image (as do Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B).
- **Hardening** (more connections, SYN-flood protection) and an outside security audit. TLS stays at a load balancer or proxy in front.
- **Prebuilt images** of the common models, for the container and the bare-metal image.

## Upstream and license

The x86-64 engine, the `.asmbin` format, the exporter, the bare-metal OS, the trainer and phases 04 to 06 are the work of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) (MIT). Their sources are in this repository unchanged apart from the x86 engine and exporter changes described in [docs/USAGE.md](docs/USAGE.md#x86-64-engine) and [docs/MODELS.md](docs/MODELS.md#exporter) (the model checks are in `shared/transformer.asm`, which the bare-metal OS shares), and this repository follows upstream's `main`. Upstream keeps its `main` to x86-64 and asks for ports and wrappers to live in their own repositories ([CONTRIBUTING.md](CONTRIBUTING.md)), which is why the ARM64 engine, the server and the images live here.

The Qwen3.5 format (`.asmbin` v3), its exporter support and the x86 Qwen3.5 kernel are the work of tcsenpai (upstream pull requests [#5](https://github.com/alesha-pro/llm.asm/pull/5) and [#6](https://github.com/alesha-pro/llm.asm/pull/6)).

Upstream's phases 02 to 06 (bare-metal OS, trainer, hypervisor, eBPF, zero-app OS) are documented in the [upstream README](https://github.com/alesha-pro/llm.asm#readme) and the per-phase READMEs in their directories.

Upstream's GPU engine (`00-engine/`, a bare-metal engine for NVIDIA Ampere cards) is left out of this repository for now. TIE runs on CPUs, and that engine doesn't yet support the GPUs or network cards of the clouds TIE targets. It lives on in upstream, and it can come back here as it grows.

**License:** [MIT](LICENSE). Copyright for the upstream code stays with its authors.

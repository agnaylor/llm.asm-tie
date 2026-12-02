# Verification

What was run, where, when, and with what result. The last section, [Not tested](#not-tested), is the single list of gaps for the whole repository.

The checks compare the engines with each other: the A64 exact mode and the x86 engine give byte-identical output, and fast mode is checked against exact mode. Comparisons against Python and PyTorch references are upstream's and are documented upstream. The test targets named here are described in [TESTING.md](TESTING.md).

Machines:

| Name | Machine |
|---|---|
| Graviton2, 3, 4, 5 | AWS c6g, c7g, c8g, c9g; instance size given per section |
| EPYC | AWS c7a.4xlarge, AMD EPYC 9R14 |
| M5 | Apple M5 MacBook, Linux arm64 VM under Docker Desktop |
| development host | x86-64, 2 cores, AVX2; A64 binaries under `qemu-aarch64 -cpu max` |

## Qwen3-0.6B, before merging upstream 47808f6

Code as it was before merging upstream 47808f6, when the default thread count was all usable CPUs.

| Check | Where | Date | Result |
|---|---|---|---|
| Same output across machines: exact mode against the x86 engine, real model, 1, 8 and 16 threads, greedy and with `--temp 0.8 --seed 7` | Graviton2, 3, 4, 5 (exact mode); EPYC (x86 engine, natively and inside the amd64 image) | 2026-11-29 | same bytes |
| Fast mode: all five kernels at 1, 8 and 64 threads, NUMA copy on and off | every chip tested | 2026-11-29 | identical bytes (30-36 combinations per chip) |
| x86 references recorded on the EPYC against those recorded on the development host | EPYC | 2026-11-29 | match: all 246 stdout files, all 65 logit dumps, all models |
| `make test-a64-native`, with `HOME` unset as under cloud-init | Graviton2, 3, 4, 5; M5 | 2026-11-29 | all twelve suites pass (`kernels`, `cpus`, `e2e`, `fast`, `rt`, `numa`, `tune`, `repack-e2e`, `tp-stress`, `worker`, `rss`, `server`). On Graviton2 the `il8mmla` kernel and the smmla builds are skipped (no i8mm). The checks that need qemu (`-strace`, hiding i8mm) skip natively |
| x86 targets `test-math`, `scripts/test_math.py`, `test-threads-x86`, `test-worker-x86`, `test-server-x86` | EPYC | 2026-11-29 | pass |
| Server with the real model | EPYC | 2026-11-29 | answers a chat completion, streams, returns 400 on bad JSON |
| CPU quota, engine under `systemd-run --scope -p CPUQuota=400%` | Graviton2, 3, 4, 5 | 2026-11-29 | picks 4 threads and runs at the `-t 4` speed (Graviton4: 128.6 vs 128.4 tok/s) |
| CPU quota, server under the same scope | Graviton2, 3, 4, 5 | 2026-11-29 | passes `-t 4` |
| CPU quota, x86 engine under the same scope | EPYC | 2026-11-29 | picks 4 threads |
| arm64 eval image with `--cpus=4` | M5 | 2026-11-29 | picks 4 threads |
| amd64 eval image with `--cpus=1` | EPYC | 2026-11-29 | picks 1 thread |
| amd64 server image with `--cpus=4` | EPYC | 2026-11-29 | passes `-t 4` |
| NUMA rule as shipped, `set_mempolicy` calls under strace | Graviton5 | 2026-11-29 | none at 1 and 2 threads, two from 3 threads up; 111 tok/s at 3 threads, 144 at 4, 242 at 8, 310 at 16 |
| Image build for both platforms with `docker buildx`, and as one multi-arch OCI archive | Apple silicon Mac | 2026-11-29 | built; the archive's index lists linux/amd64 and linux/arm64 |
| amd64 eval and server images loaded and run | EPYC | 2026-11-29 | uid 65532, read-only root filesystem, chat completion returns, health check healthy; eval output has the same sha256 as the native binaries |
| arm64 images run | M5 | 2026-11-29 | run |
| x86 engine on CPUs without AVX2/FMA/F16C | qemu CPU models Westmere, SandyBridge, IvyBridge | 2026-11-29 | exits with status 4 and one error line |

## Qwen3-0.6B, after merging upstream 47808f6

The same checks repeated on the same machine types the same day, with upstream's thread rule (one less than the usable CPUs, at most 32).

| Check | Where | Date | Result |
|---|---|---|---|
| Output hashes | Graviton2, 3, 4, 5; EPYC | 2026-11-29 | identical |
| Native A64 suites | Graviton2, 3, 4, 5; M5 | 2026-11-29 | pass, except one kernel-selection test case on the Gravitons: the case took `-t 0` to mean one thread, a fault in the test. The corrected suite passed natively on the M5 only |
| x86 targets | EPYC | 2026-11-29 | pass |
| CPU quota of 400% | Graviton2, 3, 4, 5 | 2026-11-29 | 3 threads (Graviton4: 100 tok/s); the server passes `-t 3` |
| No CPU limit, 64-vCPU instance | Graviton2 / 3 / 4 / 5 | 2026-11-29 | the engine picks 32 threads: 200 / 265 / 349 / 327 tok/s |

## Qwen3-1.7B and 4B, synthetic shapes

The synthetic models are random-weight models with the 1.7B and 4B structure at reduced width: 36 layers, 32 query / 8 KV heads with a query width larger than `dim`, head_dim 128 with 28 layers, row lengths that are not multiples of 128.

| Check | Where | Date | Result |
|---|---|---|---|
| Every suite of [TESTING.md](TESTING.md#a64-targets) with the 1.7B- and 4B-shaped synthetic models in the matrix | development host | not recorded | pass: byte-identical between the x86 engine and ARM exact mode and across all ARM fast kernels and thread counts |
| `test-bigfile`: a model file larger than 4 GiB with its tensors above the 2^32-byte mark | development host | not recorded | pass |
| `test-export` | development host only | not recorded | pass |
| Full-size random-weight Qwen3-4B checkpoint (three BF16 shards, 8 GB), export and run | development host | not recorded | exports in 34 s with a peak RSS of 148 MB to a 4,283,449,344-byte file (the real tokenizer makes it 4,284,422,336); the x86 engine and ARM exact mode run it to the same bytes, and the five fast kernels and the NUMA copy to the same bytes as each other |

## Qwen3-1.7B and 4B, real weights

`scripts/verify_real_model.sh` is the procedure. The real Qwen3-4B v2 file is under 2^32 bytes, so files over 4 GiB are covered by `test-bigfile` only.

| Check | Where | Date | Result |
|---|---|---|---|
| Exact mode against the x86 engine, Qwen3-0.6B, 1.7B and 4B, 48 tokens, 8 threads (exact mode also at 32 threads on the Gravitons) | Graviton2, 3, 4, 5; M5; EPYC | 2026-11-29 | same output |
| Fast mode: every kernel, NUMA copy on and off | each Graviton | 2026-11-29 | same bytes as every other |
| Published code: output hashes for all three models | Graviton2, 3, 4 (c6g, c7g, c8g `.4xlarge`), Graviton5 (c9g.16xlarge); EPYC | 2026-11-29 | the same hashes |
| Published code: `make test-a64-native` with the `bigfile` suite added | Graviton2, 3, 4 (`.4xlarge`), Graviton5 (`.16xlarge`) | 2026-11-29 | thirteen suites pass; `export` needs a git checkout and is skipped from a source tarball |
| Published code: x86 targets plus the over-4-GiB file test for the x86 engine | EPYC | 2026-11-29 | pass |
| Inline scales in the interleaved copy: for all three models every kernel at 1 and 32 threads, NUMA copy on and off, against the plain kernel | Graviton2, 3, 4, 5 (`.16xlarge`) | 2026-11-29 | the plain kernel's bytes (48-60 combinations per chip, none differing) |
| Inline scales: exact mode hashes | Graviton2, 3, 4, 5 (`.16xlarge`) | 2026-11-29 | the hashes recorded before |
| Inline scales: native suites | Graviton2, 3, 4, 5 (`.16xlarge`) | 2026-11-29 | the thirteen suites pass |
| Kernel table as shipped (changed after the inline-scale run, from its measurements): automatic choice at 1, 4, 5, 8, 9, 16, 17 and 32 threads, Qwen3-0.6B and 1.7B | Graviton2, 3, 4, 5 (`.8xlarge`) | 2026-11-29 | without `--kernel` the engine picks the table's kernel (the thresholds on each chip fall where the table puts them), runs at the forced kernel's speed, and gives the plain kernel's bytes |
| Kernel table as shipped: native suites | Graviton2, 3, 4, 5 (`.8xlarge`) | 2026-11-29 | the thirteen suites pass |
| Published arm64 eval images for the three models | M5 | 2026-11-29 | the native output hashes; the engine picks `il16sdot` |
| Published amd64 eval images for the three models, pulled | EPYC | 2026-11-29 | the native output hashes |
| Published amd64 server images for the three models, pulled | EPYC | 2026-11-29 | each answered a chat completion (uid 65532, read-only root) |

## Qwen3.5, test suites on synthetic models

Synthetic random-weight `.asmbin` v3 models of four shapes (among them the Qwen3.5-2B layer pattern at a quarter of its width), fp16 and fp32 scales. Shapes and per-suite details: [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Verified, and how".

| Check | Where | Date | Result |
|---|---|---|---|
| ARM exact mode against the x86 Qwen3.5 build: 164 invocations (stdout, stderr, exit codes, logit dumps; chat sessions, thread counts 1 to 64, 27 broken model files) | development host only | 2026-11-29 | byte for byte |
| Fast mode: each of the five kernels and the default choice, NUMA copy off and on, against the plain V19 kernel on all 164 invocations | development host only | 2026-11-29 | the same bytes; fast against exact is within the logit bound of the Qwen3 suites |
| x86 engine, ARM exact and ARM fast against a numpy implementation of the model (`scripts/qwen35/ref_asmbin.py`) | development host only | 2026-11-29 | agree to 1e-5 of the logit range on prompts of every model (6e-8 to 1e-7 observed), and within the rounding-flip level on the others |
| New math kernels (sigmoid gate, scaling, the causal conv step, the DeltaNet head update), x86 against ARM, 1,020 golden-vector cases with zeros, denormals and other edge values | development host only | 2026-11-29 | byte-identical |
| Exporter against the upstream exporter that defined the format, fabricated checkpoint, single file or shards | development host only | 2026-11-29 | the same v3 bytes |
| Worker protocol suite and HTTP front end on v3 models, both engines | development host only | 2026-11-29 | pass |
| Qwen3 suites on the changed ARM code; default x86 binaries | development host only | 2026-11-29 | suites pass; binaries unchanged, byte for byte |
| `scripts/verify_qwen35_real.sh` on synthetic models, with a golden file written by the numpy reference | development host only | 2026-11-29 | ran |

## Qwen3.5-2B, real weights

Commit fcaed45; the engine sources have not changed since. The export is 2,015,746,176 bytes (sha256 in [MODELS.md](MODELS.md#qwen35)). FINGERPRINT line: `8682a95ab8473ad552775b953f46c23b7490332c939fda80ccd1a055ab4c32b6`.

| Check | Where | Date | Result |
|---|---|---|---|
| `scripts/verify_qwen35_real.sh`, exact mode and fast mode: prompt token ids, generated ids and the 16 step-by-step ids of `golden_2b.json`, the golden top-1, thread counts | M5; Graviton2, 3, 4, 5 (c6g / c7g / c8g / c9g `.16xlarge`) | 2026-11-29 | all six checks pass in both modes on each machine |
| FINGERPRINT line | Graviton2, 3, 4, 5; M5 | 2026-11-29 | the same on all five |
| Exact against fast mode, stdout hashes on the five prompts | M5 | 2026-11-29 | the same |
| Every kernel at 1 and 32 threads, NUMA copy on and off, against the plain kernel | each Graviton | 2026-11-29 | the plain kernel's bytes (16-20 combinations per chip, none differing) |
| Qwen3-0.6B hashes on the same code | each Graviton | 2026-11-29 | unchanged |
| Decode speed against llama.cpp | Graviton2, 3, 4, 5; M5 | 2026-11-29 | [BENCHMARKS.md](BENCHMARKS.md#graviton-and-apple-m5-qwen35-2b) |
| `make test-a64-native`, published code | Graviton2, 3, 4, 5 (c6g / c7g / c8g / c9g `.4xlarge`) | 2026-11-30 | the thirteen Qwen3 suites and the six Qwen3.5 suites pass (`export` is skipped from a source tarball; the `il8mmla` cases are skipped on Graviton2, which has no i8mm) |
| `scripts/verify_qwen35_real.sh`, published code | Graviton2, 3, 4, 5 (`.4xlarge`) | 2026-11-30 | passes, same FINGERPRINT |
| Server on the real Qwen3.5-2B model | each Graviton (`.4xlarge`) | 2026-11-30 | answers a single question and a multi-turn chat |
| x86 targets and the Qwen3.5 worker and server tests | EPYC (c7a.4xlarge) | 2026-11-30 | pass |
| x86 Qwen3.5 Linux binary on the real weights | EPYC (c7a.4xlarge) | 2026-11-30 | passes the six checks, prints the same FINGERPRINT as the ARM machines; its generated ids on the five prompts match the ARM results |

## Q4 weights, test suites on synthetic models

Synthetic random-weight Qwen3 models with Q4_0 and Q4_K tensors (all layers, mixed Q8 / Q4 groups, Q4 embedding). Per-suite details: [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Q4 weights".

| Check | Where | Date | Result |
|---|---|---|---|
| x86 engine with the Q4 support against every x86 recording made before it (kernel vectors, end-to-end output, logit dumps; 754 files) | development host only | 2026-11-29 | the same bytes; only the `bad_version` fixture (now version 9) and the model list differ |
| ARM exact mode against the x86 engine on the Q4 kernel vectors and six Q4 models at 1 to 16 threads (`test-kernels-a64`, `test-e2e-a64`) | development host only | 2026-11-29 | byte for byte |
| Fast Q4 kernels `q4r1` and `q4il` against each other and against the error bound of exact mode, kernel level and end to end, NUMA copy off and on (`test-q4-a64`, `test-fast-a64`, `test-rt-a64`) | development host only | 2026-11-29 | identical bytes between the kernels; inside the bound |
| Worker protocol on Q4 models, 36-byte READY frame (`test-worker-a64`, `test-worker-x86`) | development host only | 2026-11-29 | pass |
| Malformed Q4 files, both engines (e2e cases `err-q4-*`) | development host only | 2026-11-29 | the same error line on both |
| Planted Q4 kernel bugs (`test-q4-plant-a64`) | development host only | 2026-11-29 | caught |
| Exporter Q4 output against the exporter of upstream pull request #64, every option, fabricated checkpoint (`test-export`) | development host only | 2026-11-29 | the same bytes |
| Exporter and x86 kernel sources of pull request #64 (head af0b150) against the versions ported here | development host only | 2026-11-29 | identical files |

## Q4 weights, real Qwen3-1.7B

| Check | Where | Date | Result |
|---|---|---|---|
| Q4_0 and Q4_K exports, text from every Q4 kernel and thread count (`scripts/bench_q4.sh`), commits 327673a and 9b87f36 of the Q4 branch | M5 | 2026-11-29 | sane text, identical across kernels and thread counts |
| Decode speed and peak RSS against Q8_0 and llama.cpp | M5 | 2026-11-29 | [BENCHMARKS.md](BENCHMARKS.md#apple-m5-qwen3-17b-with-q4-weights) |

## Qwen3.5 and Q4 in one tree

The code that holds both features, with the layer stride deciding between the two version 3 layouts.

| Check | Where | Date | Result |
|---|---|---|---|
| Every Qwen3 Q8_0 suite, every Q4 suite and every Qwen3.5 suite of [TESTING.md](TESTING.md), with the planted-bug targets and `check-a64-clang` | development host only | 2026-11-29 | pass |
| `test-v3-cross`: both x86 builds and ARM exact and fast on a Q4 file, a Qwen3.5 file and four files that mix or swap the layouts (24 checks) | development host only | 2026-11-29 | each x86 build refuses the other layout with the line that names the right build; ARM runs both; mixed files give one error line, exit status 2 |
| Exporter: Q4 options on a Qwen3.5 checkpoint (`test-export`) | development host only | 2026-11-29 | refused, exit status 2 |

## Qwen3.5 and Q4 in one tree, Graviton2-5

Commit 871f81b, built on each instance; c6g / c7g / c8g / c9g `.16xlarge`, 2026-11-30. Real Qwen3-0.6B, 1.7B and 4B weights as Q8_0, Q4_0 and Q4_K files.

| Check | Where | Date | Result |
|---|---|---|---|
| `make test-a64-native`: the Qwen3, Q4 (`q4`), Qwen3.5 (`q35-*`) and `v3-cross` suites | Graviton2, 3, 4, 5 | 2026-11-30 | 21 suites pass on each (`export` is skipped from a source tarball; the `il8mmla` cases are skipped on Graviton2, which has no i8mm) |
| Q4 kernels: `q4r1` and `q4il`, NUMA copy off and on, 1 and 32 threads, on the 0.6B and 1.7B Q4_0 and Q4_K files (8 runs per file); `q4r1` against `q4il` at 32 threads on the 4B files | each Graviton | 2026-11-30 | the same bytes within each file, no disagreement |
| Stdout hashes of all nine files, fast and exact mode, 8 threads | Graviton2, 3, 4, 5 | 2026-11-30 | every hash is the same on the four chips |
| Exact against fast mode, 8 threads, 48 tokens | each Graviton | 2026-11-30 | the same text for Q4_K (three sizes) and for Q8_0 on 1.7B and 4B; different text for Q4_0 (three sizes) and for Q8_0 on 0.6B. Fast mode is within an error bound of exact mode, not byte-identical |
| Text across every thread count and Q4 kernel of the speed sweeps (`scripts/bench_q4.sh`) | each Graviton | 2026-11-30 | identical for each model file |
| Decode speed, load time and peak RSS against Q8_0 and against llama.cpp b12855 with and without KleidiAI | Graviton2, 3, 4, 5 | 2026-11-30 | [BENCHMARKS.md](BENCHMARKS.md#graviton-qwen3-with-q4-weights); Graviton2 on 4B is partial |
| Forced `q4r1` and `q4il` at 1, 8 and 32 threads on Qwen3-1.7B | each Graviton | 2026-11-30 | [USAGE.md](USAGE.md#kernel-selection) |
| Quality of the Qwen3-1.7B Q8_0, Q4_0 and Q4_K files against the FP32 reference (`scripts/eval_quant.py`, 704 predictions) | Graviton3 | 2026-11-30 | [MODELS.md](MODELS.md#quality) |
| Round 18: the Graviton5 speed sweep repeated with every llama.cpp run under `numactl --interleave=all`, threads 8 to 64, same source, files and llama.cpp builds; kernel agreement and stdout hashes as above | Graviton5 (one c9g.16xlarge) | 2026-11-30 | [BENCHMARKS.md](BENCHMARKS.md#graviton5-with-llamacpp-interleaved); no kernel disagreement, the same hashes as in the round above |
| Q4 kernel table after the change of the Graviton5 threshold from 4 to 8 threads: `check-a64-clang`, `test-kernels-a64`, `test-rt-a64`, `test-q4-a64`, `test-rt-plant-a64`, `test-q4-plant-a64`, `test-v3-cross` | development host only | 2026-11-30 | pass |

## Bare-metal image

The UEFI image of [BAREMETAL.md](BAREMETAL.md), which has the full tables. AMI built by `scripts/baremetal/` from commit c2b747b with real Qwen3-0.6B Q8_0 weights; AWS us-west-2.

| Check | Where | Date | Result |
|---|---|---|---|
| Boot with no operating system to the engine: UEFI load of the 643 MB model, console, cores by PSCI, ENA network card, DHCP, HTTP listening | c7g.xlarge (4 vCPU), c7g.16xlarge (64 vCPU) | 2026-11-30 | 4 cores / 3 engine threads; 64 cores / 32 engine threads |
| `scripts/baremetal/5-http-test.sh`: `/healthz`, `/v1/models` with and without the bearer token, a chat completion compared byte for byte with the Linux binary's answer for the same model and prompt (25 prompt + 48 completion tokens), a streamed completion | c7g.xlarge, c7g.16xlarge | 2026-11-30 | pass on both |
| One request timed end to end from a workstation over the internet (rough, not a benchmark) | c7g.xlarge; c7g.16xlarge | 2026-11-30 | 25 + 63 tokens in 0.86 s; 22 + 256 tokens in 1.10 s |
| The image with the model-free engine on Google Cloud, from `scripts/baremetal/gcp/`, HTTP through an IAP tunnel: boot, PL011 console, gVNIC card in the GQI-QPL queue format, DHCP, `/healthz`, `/v1/models` with and without the token, plain and streamed chat completion; stop request | Google c4a-standard-4, us-central1 | 2026-11-30 | listens 0.47 s after entry; all requests answered; the stop arrives as the power button on the event register at 0x09080000, and the instance is `TERMINATED` 17 s after the request |
| The same with the DQO-RDA queue format forced (`gvnic=dqo-rda`) | Google c4a-standard-4 | 2026-11-30 | first boot: listens 0.09 s after entry, one of five requests got no answer (cause unknown). Second boot, with the transmit-buffer timeouts: all endpoint checks, 300 of 300 soak requests, stop request seen. Not the default |
| The image with real Qwen3-0.6B Q8_0 weights on Google Cloud (GQI-QPL): `gcp/5-http-test.sh` 7 rounds on 2 boots, `gcp/9-soak.sh` 100, `gcp/7-stop.sh` | Google c4a-standard-4 | 2026-11-30 | the chat completion equals the Linux binary's answer in every round; 100 of 100 soak requests; stop seen; 3 of 35 test requests unanswered, all in the first round through a new tunnel and none on the image's log |
| The same image under QEMU: console output and HTTP answers against the Linux binary, Qwen3 Q8 / Q4 and Qwen3.5 synthetic models, 1 and 4 cores, EL1 and EL2; ENA driver against a device model (`make test-baremetal-a64`, `test-baremetal-big-a64`) | development host | 2026-11-30 | pass |
| Linux binaries with the bare-metal sources in the tree | development host | 2026-11-30 | `build/a64/exact` and `fast` identical to a build of the parent commit |
| The image on Azure (Hyper-V), model-free engine, VHD made by `scripts/baremetal/azure/`: console, hypercalls, VMBus 5.3, netvsc (NVSP 6.1), DHCP, HTTP listening; `azure/5-http-test.sh` | Azure westus2, Standard_D2pls_v5 (Ampere, 2 vCPU) | 2026-11-30 | booted and served on the first try; all requests pass; the address took 6 s (fourth DHCP DISCOVER) |
| Azure stop and restart, asked of the image over `/v1/internal/power/event` (`azure/7-stop-test.sh`) | Standard_D2pls_v5 | 2026-11-30 | 2 runs: the image answered `Hyper-V shutdown -> poweroff` 1.3 and 1.7 s after `az vm stop`; a restart arrives as the same request and Azure starts the VM again |
| The image on Azure with real Qwen3-0.6B Q8_0 weights: `azure/5-http-test.sh` | Standard_D2pls_v5 | 2026-11-30 | pass; the chat completion equals the Linux binary's answer recorded on Graviton3 |
| Hyper-V code against a model of the host (`make test-hyperv-a64`) | development host | 2026-11-30 | pass in 6 host variants |

The first boot on c7g.xlarge, of an earlier commit, stopped at the network card: the ENA driver sent placement policy 2 for the TX queue where a queue in device memory needs 3, and the device model used for testing had accepted it. The model now refuses it.

## Streaming loader, GGUF, pre-tokenizer

2026-11-30, commit 8ad66d2, x86-64 host, A64 binaries under `qemu-aarch64 -cpu max`, the image under `qemu-system-aarch64`. Every engine now loads its model through `aarch64/loader.s`; nothing is mapped.

| | result |
|---|---|
| `test-e2e-a64` (381 cases), `test-q35-e2e-a64` (165) | byte-identical with the x86 recordings |
| `test-fast-e2e-a64`, `test-q35-fast-a64`, `test-kernels-a64`, `test-fast-a64`, `test-rt-a64`, `test-q35-rt-a64`, `test-numa-a64`, `test-rss-a64`, `test-q4-a64`, `test-worker-a64`, `test-q35-worker-a64`, `test-v3-cross`, `test-tune-a64`, `test-repack-e2e-a64`, `test-cpus-a64`, `test-bigfile`, `test-server`, `test-q35-server`, `check-a64-clang` | pass |
| `test-gguf-a64`, `test-pretok-a64` | pass |
| `test-baremetal-a64` (with `test-baremetal-load-a64`) | pass |
| Exact and fast binaries against the binaries built before the loader: 87 fixture files; 24 models with every kernel forced | same stdout, stderr and exit code |
| Stock `Qwen3-0.6B-Q8_0.gguf`, exact build and fast build with `il16sdot` | same stdout and logits as the `.asmbin` made from it by `scripts/gguf_to_asmbin.py`; tokenizer tables byte-identical with the project's export of the model; the weights differ from that export's ([MODELS.md](MODELS.md#gguf)) |
| `--pretok` with the Qwen3 vocabulary, 47 chunks | the reference tokenizer's ids |

At that commit, on hardware: the bare-metal load step at commit a6fd4fb, c7g.xlarge ([BAREMETAL.md](BAREMETAL.md#load-step)). Not on hardware: the Linux binary with the loader (start-up time, resident size, NUMA placement on Graviton5), any GGUF file, `--pretok`, the native suites (`test-a64-native`; an existing golden tarball still fits, the RSS and NUMA tests changed but not their models).

## Q4_K_M files, format version 4, pre-tokenizer in both engines

2026-11-30, commit fb6919b (three test scripts as of b13b15d, which only moves their temporary files), x86-64 host, A64 binaries under `qemu-aarch64 -cpu max`, the image under `qemu-system-aarch64`. The x86 recordings are made by this commit's x86 engine, so they carry the pre-tokenizer's token ids.

| | result |
|---|---|
| `test-e2e-a64` (381 cases), `test-q35-e2e-a64` | byte-identical with the x86 recordings |
| `test-fast-e2e-a64`, `test-q35-fast-a64`, `test-kernels-a64`, `test-fast-a64`, `test-rt-a64`, `test-q35-rt-a64`, `test-numa-a64`, `test-rss-a64`, `test-q4-a64` (with `test-q4-v4-a64`), `test-worker-a64`, `test-q35-worker-a64`, `test-v3-cross`, `test-tune-a64`, `test-repack-e2e-a64`, `test-cpus-a64`, `test-bigfile`, `test-server`, `test-q35-server`, `check-a64-clang` | pass |
| `test-gguf-a64` (Q8_0, Q4_K, Q6_K files against the reference conversion, a mixed file against the numpy forward pass, sixteen refusals), `test-pretok-a64` | pass |
| x86: `test-q4`, `test-worker-x86`, `test-threads-x86`, `test-pretok-x86` (47 chunks with the Qwen3 vocabulary: the reference tokenizer's ids) | pass |
| `test-export` (124 checks; Q4 files byte-identical with the exporter of upstream pull request #64, head cecd4bf), `test-compat` (120 checks, same pin) | pass |
| `test-power-scan-a64`, `test-baremetal-a64` (with `test-gvnic-a64`, `test-hyperv-a64`, `test-baremetal-load-a64`) | pass |
| `Qwen3-1.7B-Q4_K_M.gguf`, fast build, at commit c63c2f2 | answers the test prompt; logits against the numpy reference in [MODELS.md](MODELS.md#q4_k_m-files) |

On hardware: the bare-metal load step at commits a6fd4fb and ae525e5, c7g.xlarge: an `.asmbin`, the stock Q8_0 GGUF and a Q4_K_M GGUF ([BAREMETAL.md](BAREMETAL.md#load-step)). Not on hardware or not run: the Linux binary with the loader (start-up time, resident size, NUMA placement on Graviton5); GGUF files under the Linux binary natively; the native suites (`test-a64-native`) since the loader, and they need a golden tarball made after the pre-tokenizer became the default (`make golden-pack` on x86; an older one fails `test-e2e-a64` on text prompts); the x86 engine with the pre-tokenizer on real weights; the real Qwen3.5-2B golden prompt (`verify_qwen35_real.sh`) since the pre-tokenizer became the default; version 4 files with real weights; upstream pull request #64 after cecd4bf; perplexity of a Q4_K_M file and any comparison with llama.cpp on one.

## After the sync with upstream 31ec3af

2026-11-30, x86-64 host (2 CPUs), A64 binaries under `qemu-aarch64 -cpu max`, the image under `qemu-system-aarch64`. The fork's suites ran on the tree synced to upstream 9b81d25; the two upstream commits after it (to 31ec3af) change the x86 bare-metal kernel and a README only, and after them the kernels were rebuilt and scanned, not booted.

| | result |
|---|---|
| `make all`, `make check-all`, `make inference-qwen35`, `make os-qwen35` | build |
| `make inference os AVX1=1`, `make isa-check AVX1=1`; `make SSE2=1 os` and its `isa-check`; `make inference os FAST_Q8=0` | build; no instruction outside the baseline |
| upstream's tests: `export-check`, `scripts/test_model_check.py`, `scripts/test_cpu_check.py` (default and `AVX1=1` binary), `scripts/test_math.py`, `scripts/test_train_vocab.py`, `scripts/test_train_windows.py` | pass |
| the `AVX1=1` engine under `qemu-x86_64 -cpu SandyBridge` on a synthetic v2 model, with and without `--no-pretok` | runs, the prompt ids of the default build; a Q4 file is refused |
| `test-e2e-a64` (390 cases, with the new load-check fixtures), `test-q35-e2e-a64` (173 cases) | byte-identical with the x86 recordings |
| `check-a64-clang`, `test-fast-e2e-a64`, `test-gguf-a64`, `test-pretok-a64`, `test-pretok-x86`, `test-v3-cross`, `test-q4-v4-a64`, `test-bigfile`, `test-cpus-a64`, `test-server` | pass |
| x86: `test-math`, `test-q4`, `test-threads-x86`, `test-worker-x86`, `test-server-x86`, `test-q35-worker-x86`, `test-q35-server-x86` | pass |
| `test-export`, `test-compat` (pin cecd4bf, still the head of upstream pull request #64) | pass |
| `test-baremetal-a64`, its nine targets one at a time | pass; `test-baremetal-models-a64` failed once (a connection reset in the six-client HTTP test while other jobs loaded the host) and passed when repeated |

Not run after the sync: `test-kernels-a64`, `test-fast-a64`, `test-rt-a64`, `test-numa-a64`, `test-rss-a64`, `test-tune-a64`, `test-repack-e2e-a64`, `test-tp-stress-a64-all`, `test-worker-a64`, `test-q4-a64` apart from `test-q4-v4-a64`, the other Qwen3.5 targets, the native suites, anything on hardware; upstream's bare-metal OS in QEMU in any build (no `qemu-system-x86_64` on the host), upstream's CI, phases 04 to 06. A golden tarball for the native suites has to be made again: the load-check fixtures and messages changed.
## Qwen3.5 GGUF files, tensor types converted at load

2026-11-30, x86-64 host (2 CPUs), A64 binaries under `qemu-aarch64 -cpu max`, the image under `qemu-system-aarch64`. Two rounds: at commit 1455a20 of the branch before it was moved onto the sync with upstream 31ec3af, and again on the moved branch (its commit 30879dd; recordings made again by that tree's x86 engine).

| | before the sync | on the sync |
|---|---|---|
| `test-gguf-quant` (18 checks of the reference conversions against the `gguf` package and the exporter) | pass | pass |
| `test-gguf-a64` (292 engine checks: Qwen3 and Qwen3.5 files against the reference conversion, ten files of the types converted at load, two mixed files against the numpy forward pass, 24 refusals) | pass | pass, run as eight parts of the same script (as one target it was cut off by the host after 124 checks, none failed) |
| `test-e2e-a64`, `test-q35-e2e-a64` | byte-identical with the x86 recordings | byte-identical |
| `test-fast-e2e-a64`, `check-a64-clang`, `test-baremetal-load-a64` | pass | pass |
| `test-q4-a64` (with `test-q4-v4-a64`) | pass | `test-q4-v4-a64` pass |
| `test-compat` (120 checks) | not run | pass |
| `test-q35-fast-a64`, `test-kernels-a64`, `test-pretok-a64`, `test-rss-a64`, `test-bigfile`, `test-cpus-a64`, `test-v3-cross`, `test-tune-a64`, `test-repack-e2e-a64`, `test-fast-a64`, `test-worker-a64`, `test-q35-worker-a64` | pass | not run again |
| Stock `Qwen3.5-2B-Q8_0.gguf` against the `.asmbin` made from it by `scripts/gguf_to_asmbin.py`: stdout, token ids, logits | the same: exact build on six prompts, fast build with `il16sdot` on two ([MODELS.md](MODELS.md#qwen35-files)) | the same: exact build on two prompts |
| That `.asmbin` on the x86 engine (`build/asm-llm-qwen35`), `scripts/verify_qwen35_real.sh -S` | the six golden checks against the Hugging Face reference pass | not run again |
| Stock `Qwen3-0.6B-Q8_0.gguf`, `test-gguf-real-a64` with the project's export | not run | pass: same output as the `.asmbin` made from it (exact; fast with `il16sdot`), header and tokenizer section equal the export's, prompt ids equal |
| `Qwen3-1.7B-Q4_K_M.gguf`, fast build, `scripts/gguf_ref.py --act-quant`, 12 positions | not run | logits within 1.4% of the spread of the numpy reference, same most likely token at all 12, KL 0.0007 |
| Exact and fast binaries against the binaries of commit 36203e6 on generated Q4_K, Q6_K and mixed GGUF files | same logits | not run again |

Never run on this work: `test-rt-a64`, `test-q35-rt-a64`, `test-numa-a64`, `test-server`, `test-q35-server`, the x86 targets, `test-export`, `test-power-scan-a64`, and of `test-baremetal-a64` everything but the load step. Not on hardware: anything of this section. Real files of the converted types other than Q6_K: none loaded ([MODELS.md](MODELS.md#tensor-types)).

## Decisions: scoring requests, `/v1/decide`, `logprobs`, `logit_bias`

2026-11-30, development host, commits of the branch `decide` on 91bb245.

| | Result |
|---|---|
| `test-worker-a64` (default fast build), `test-worker-x86` | pass, with the new `score` and `logprobs` groups: SCORED and LOGPROBS values against ln softmax of the CLI's `--dump-all-logits` within 2e-4 per token |
| The `score` and `logprobs` groups on the Qwen3.5 fixtures (`worker_test.py --arch qwen35`): exact A64 build and x86 Qwen3.5 build both groups, fast A64 build `score` only | pass (run as these groups only, not as `test-q35-worker-*`) |
| `test-score-cross`: SCORED and LOGPROBS payloads, exact A64 build against the x86 engine | same bytes; the same comparison by hand on the Qwen3.5 fixtures (not through `SCORE_Q35=1`): same bytes |
| `test-e2e-a64` | all 390 cases byte-identical with recordings of this tree's x86 engine; the x86 engine of 91bb245 and this tree's x86 engine give the same 390 recordings (compared after the fact, the usage cases byte for byte) |
| `test-server`, `test-server-x86` | pass, with the integration test of `/v1/decide`, `logprobs` and `logit_bias` |
| `check-a64-clang`; `make inference AVX1=1` with `make isa-check AVX1=1`; `make baremetal-a64` (build only) | pass |
| Real Qwen3-0.6B Q8_0 through the server: fourteen prompts on the x86 engine natively and on the fast A64 build under qemu | 11 of 14 as expected in both; times, probabilities and how the wording was chosen: [server/README.md](../server/README.md#decide-on-the-real-model) |
| Real Qwen3-0.6B Q8_0, exact A64 build under qemu against the x86 engine: one SCORE (82 passes, options of one and of three tokens) and one GENERATE with `top_logprobs` | same payload bytes |

Not run on this work: every other target (`test-q35-*` as targets, `test-fast-*`, `test-rt-a64`, `test-gguf-a64`, `test-compat`, `test-baremetal-*` beyond the build, `test-q4*`, `image-test`), anything on ARM or x86 server hardware, `/v1/decide` with real Qwen3.5 weights, the quality of the decisions beyond the fourteen prompts.

## Kev decision models: POINT requests, `/v1/systemone`, the exporter's `--kev`

2026-11-30 and 2026-12-01, development host (x86-64, 2 vCPUs, shared with other jobs), A64 under `qemu-aarch64 -cpu max`, commits of the branch `kev` on 172f800 (suites at ff291fc).

| | Result |
|---|---|
| `test-worker-a64` (default fast build), `test-worker-x86`, `test-q35-worker-a64`, `test-q35-worker-x86` | pass, with the new `point` group: the LM head applied in Python to every HIDDEN vector gives the CLI's `--dump-all-logits` values within 1e-4 of the logit range (observed 2e-8 to 5e-8) |
| `test-point-cross`: HIDDEN payloads, exact A64 build against the x86 engines, Qwen3 and Qwen3.5 fixtures | same bytes |
| `test-score-cross SCORE_Q35=1` | same bytes |
| `test-q35-e2e-a64` | all 173 cases byte-identical with recordings of this tree's x86 Qwen3.5 engine (recorded after the change; that engine was not compared with the one before it) |
| `test-server`, `test-server-x86`, `test-q35-server`, `test-q35-server-x86` | pass, with the unit and integration tests of `/v1/systemone` |
| `test-export` | all pass (the exporter change leaves every earlier output byte-identical to its reference exporter) |
| `test-kev-export` | pass: `--kev` output equal to the export of the checkpoint merged beforehand; 21 hostile or malformed `head.pt` files refused, none executed; 9 refusals of the exporter |
| `check-a64-clang` | pass |
| Float32 numpy reference of Kev-0.8B against the logits Kev's author recorded (110 of 764 questions of `transfer-v4` development) | same top option in 110; logits within 0.056 (median 0.0043) |
| Real Kev-0.8B export, x86 engine against the quantized numpy reference, 10 questions | logits within 0.171 (median 0.062), vector cosines at least 0.99986, same top option in 10; the reference moves by as much against itself when perturbed by 1e-7 |
| Real Kev-0.8B, POINT vectors against the same engine's CLI logits (3 questions) | within 4.6e-8 of the logit range |
| Real Kev-0.8B, exact A64 build under qemu against the x86 engine: 4 questions (326 passes); x86 at one thread against two | same HIDDEN bytes |
| Real Kev-0.8B through `/v1/systemone` on the exact x86 engine against Kev's recorded float32 logits, all 764 questions of `transfer-v4` development | same top option in 753 (the other eleven are near ties), probabilities within 0.042, accuracy on the 656 unmodified items 0.652 (Kev's logits: 0.648), every token count equal to Hugging Face's tokenizer; details and times: [server/README.md](../server/README.md#kev-08b-on-the-engines) |
| The same through the exact A64 build under qemu (5 questions and one request of three questions) and through the fast A64 build (the same) | exact: the logits and answers of the x86 engine; fast: logits within 0.088, same top options |

Not run on this work: `test-e2e-a64` and the other Qwen3 e2e suites (the change to `transformer_forward` is one compare after the final norm; the worker and server suites exercise it), `test-fast-*`, `test-rt-a64`, `test-gguf-a64`, `test-q4*`, `test-compat`, `test-baremetal-*`, `image-test`; anything on ARM or x86 server hardware; Kev-0.8B on its other suites or its test split; Kev-4B and larger.

## Quality comparison with llama.cpp: the rig, not yet the measurement

2026-11-30, development host (x86-64, 2 CPUs), branch `qual` on 172f800. The scripts are in `scripts/quality/` ([TESTING.md](TESTING.md#quality-against-llamacpp)). Nothing here ran on ARM hardware or on EC2: the engine ran under `qemu-aarch64`, llama.cpp (tag b12855, commit 9a278b0, `llama-perplexity` only) natively on x86-64.

| | Result |
|---|---|
| `make test-quality LLAMA_PERPLEXITY=<the x86-64 build>` | pass: the script's ln p against the numpy reference on two generated files (largest difference 5e-7 on the Q8_0 file, 4e-3 on the file with mixed types, fast and exact build), the run with the stand-in, the run that a budget cuts, and llama.cpp's own `--kl-divergence` comparison on the generated Q8_0 file equal to the script's numbers |
| `run.sh` on generated files (context 64, 8 chunks): Q8_0, Q4_K_M-like, Q5_K_M-like, one name that does not exist | reports written; llama.cpp against the engine on the Q8_0 file: mean KL 3.5e-5, mean abs d ln p 0.007; a missing file is one line in the report |
| `1-run.sh` and `2-cleanup.sh --s3` with stand-ins for `aws` and the launch script, the "instance" being `userdata.sh` run on the host | source uploaded, user data filled in, progress lines printed, results fetched, the instance id terminated, the run's files deleted. `dnf` and `shutdown` were stand-ins too |
| A generated Qwen3.5-shaped file | llama.cpp refuses it (`qwen35.rope.dimension_sections` missing in the generated file); the report carries the error line |
| Real `Qwen3.5-2B-Q8_0.gguf`, context 16, 2 chunks (14 scored tokens), `LLAMA_ARGS="-b 16"`: only whether such a file goes through | it does: 248320 logits per position in both programs, no BOS token, llama.cpp : fast mean KL 0.0009 and the same first token at all 14 positions, llama.cpp's own comparison equal to the script's. Without `-b 16` llama.cpp was killed for memory on this 7 GiB host (128 sequences per batch at this context; at 512 it is 4) |
| Real `Qwen3-1.7B-Q4_K_M.gguf`, context 16, 2 chunks (14 scored tokens): only whether such a file goes through | it does: llama.cpp : fast mean KL 0.0086, exact : fast 0.0007, the same first token at all 14 positions, llama.cpp's own comparison equal to the script's |
| Real `Qwen3-0.6B-Q8_0.gguf`, context 512, 2 chunks (1024 tokens, 510 scored), exact build on the first chunk; 73 minutes, most of it one-thread emulation and waiting for the host | table below; llama.cpp's `--kl-divergence` comparison gives the script's numbers (mean KLD 0.001544, same top 98.431%) |

Real Qwen3-0.6B Q8_0, 510 scored tokens (255 for the pairs with the exact build). A sample this small shows that the pipeline works and the order of magnitude, not more:

| | llama.cpp | fast build | exact build (first chunk) |
|---|---:|---:|---:|
| Perplexity, 2 chunks | 18.1990 | 18.0713 | |
| Perplexity, first chunk | 12.8920 | | 12.8470 |

| Pair | Tokens | Top-1 same | Mean abs d ln p | 99th percentile | Largest | Mean KL | Largest KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp : fast | 510 | 98.43% | 0.0400 | 0.247 | 0.373 | 0.00154 | 0.0316 |
| llama.cpp : exact | 255 | 98.04% | 0.0381 | 0.243 | 0.315 | 0.00151 | 0.0144 |
| exact : fast | 255 | 98.82% | 0.0357 | 0.196 | 0.464 | 0.00133 | 0.0202 |

On this sample the fast build is as far from the exact build as either is from llama.cpp. The file adds no BOS token (`tokenizer.ggml.add_bos_token` false) and both programs have 151936 logits per position. Two of the 510 reference tokens were under the floor of llama.cpp's logits file and are not in the d ln p columns.

Not run: the comparison on any Graviton or other ARM machine; the default list of nine files (only the Q8_0 file of Qwen3-0.6B with 1024 tokens, and the Qwen3.5-2B Q8_0 and Qwen3-1.7B Q4_K_M files with 32 each); a real Q4_K_S, Q5_K_M, Q6_K or BF16 file in this engine at all; `userdata.sh` on Amazon Linux (its `dnf` package names, the llama.cpp build with that compiler, the download of the text from Hugging Face, which the development host cannot reach: the text came from a copy with the same SHA-256); `1-run.sh` against AWS; the time and cost estimate.

## Pre-tokenizer by architecture, Q4_K in Qwen3.5 files, more real GGUF files

2026-11-30 and 2026-12-01, x86-64 host (2 CPUs, shared), A64 binaries under `qemu-aarch64 -cpu max`. Three commits on d3ddbbb's line: 78eeefc (the pre-tokenizer), c7302c3 (Q4_K in Qwen3.5 files), d3ddbbb (the third Qwen3 chat template). The suites ran at d3ddbbb unless a row says otherwise; the x86 recordings were made by that commit's x86 engines over the synthetic models of an earlier checkout (`gen_synth_model.py` is unchanged), and compared with the recordings made before this work.

| | Result |
|---|---|
| `test-pretok-x86`, `test-pretok-a64` (generated vocabulary in which every piece is a token; also at 78eeefc) | no difference from the reference tokenizer: Qwen3 108 chunks, Qwen3.5 108 chunks as GGUF and 93 as `.asmbin`; 31 of 93 cases tell the two expressions apart |
| The same two targets with the real vocabularies, at 78eeefc (`PRETOK_GGUF35`, `PRETOK_JSON35` = the `tokenizer.json` of Qwen/Qwen3.5-0.8B-Base; `PRETOK_GGUF` = a small model with the Qwen3-0.6B vocabulary) | no difference: Qwen3.5 119 chunks (x86 Qwen3.5 build, ARM64 exact and fast), Qwen3 108 chunks ([MODELS.md](MODELS.md#tokenizer)) |
| x86 recordings of the Qwen3.5 matrix (384 files) and of the Qwen3 matrix (905 files) against those made before this work, timing lines masked | none differs. One prompt of the matrix has a combining mark; the synthetic vocabulary has no merge across the cut that moved, so its ids stay |
| `test-q35-e2e-a64` (173 cases; also on the code of 78eeefc), `test-e2e-a64` (390 cases) | byte-identical with the x86 recordings |
| `check-a64-clang`, `test-gguf-quant` (18 checks), `test-q4-v4-a64` (39 checks, on the earlier checkout's models), `test-compat` (120 checks) | pass |
| `test-worker-x86`, `test-worker-a64` (default fast build) | pass |
| `make baremetal-a64`, `test-baremetal-load-a64` (its six models, the synthetic ones of the earlier checkout), and the same test on `synth-q7-pieces.gguf`, a Qwen3.5-shaped file whose W_proj is split two and three ways | pass: the image gives the Linux binary's bytes with the table's kernel and three forced kernel pairs |
| `test-gguf-a64`, run as eight parts of the same script | pass, 302 engine checks: 210 on the five good files, 24 on the eight files of converted types, 4 on the two mixed Qwen3 files, 12 on the four Qwen3.5 files with Q4_K matrices (exact build, fast build, fast build with `il16sdot` and `q4il`), 4 on the two files with Unsloth's chat templates, 48 refusals |
| `Qwen3.5-2B-Q4_K_M.gguf` at c7302c3: three prompts, exact build on one, `scripts/gguf_ref.py --act-quant` on 12 positions, memory | answers as expected ("Hello there!" with the ids of the Hugging Face reference); logits within 0.97% of the spread, same most likely token at all 12, KL 0.0005; 1,553,088 to 1,553,880 kB resident for a file of 1,250,816 kB ([MODELS.md](MODELS.md#q4_k-in-qwen35-files)) |
| `Qwen3-0.6B` Q4_K_M, Q4_K_S, Q5_K_M, Q6_K and BF16 files: the same procedure | all five were refused for their chat template before d3ddbbb; with it each loads, answers the three prompts, and agrees with the reference within 1.6% to 1.9% (bound 2%; the stock Q8_0 file gives 2.0%), same most likely token at all 12 positions; memory and what the conversions move: [MODELS.md](MODELS.md#real-files) |

Not run on this work: `test-fast-e2e-a64`, `test-q35-fast-a64`, `test-fast-a64`, `test-kernels-a64`, `test-rt-a64`, `test-q35-rt-a64`, `test-q35-ref`, `test-q35-worker-*`, `test-score-cross`, `test-server*`, `test-q4-a64` beyond `test-q4-v4-a64`, `test-rss-a64`, `test-numa-a64`, `test-tune-a64`, `test-repack-e2e-a64`, `test-bigfile`, `test-cpus-a64`, `test-v3-cross`, `test-export`, `test-gguf-real-a64`, every bare-metal target but the load step. Nothing on hardware. No real Q3_K, Q2_K or F16 file. The x86 engine reads neither GGUF nor Qwen3.5 with Q4_K, so the Q4_K path of the Qwen3.5 layers has no byte-exact reference: the numpy forward pass is its check.

## Not tested

Deployment and platforms:

- `/v1/systemone` and Kev models: ARM or server hardware (the ARM64 engine ran under qemu only); Kev-0.8B beyond one suite of 764 short questions, with long states, with several questions per request beyond one example; Kev-4B and larger; Kev's SDK client; load. [server/README.md](../server/README.md#kev-08b-on-the-engines) has the list.

- The quality comparison with llama.cpp (`scripts/quality/`): not run on EC2 or any ARM machine; one real file, 510 scored tokens, under emulation ([above](#quality-comparison-with-llamacpp-the-rig-not-yet-the-measurement)).

- The quality comparison with llama.cpp (`scripts/quality/`): not run on EC2 or any ARM machine; one real file with 510 scored tokens and two with 14, under emulation ([above](#quality-comparison-with-llamacpp-the-rig-not-yet-the-measurement)).
- `/v1/decide`: how good or how well calibrated its answers are (fourteen prompts were run on Qwen3-0.6B, [server/README.md](../server/README.md#decide-on-the-real-model)); real Qwen3.5 weights; ARM hardware; load.
- The ECS deployment in `deploy/aws/`: never applied to an AWS account.
- Real pre-AVX2 x86 hardware: the CPU check was only exercised under qemu.
- The amd64 image under x86 emulation on Apple silicon: with Docker Desktop the engine dies with SIGSEGV there. It runs on real x86.
- Assemblers other than those used here: GNU binutils 2.41 and 2.42 and clang 18 for A64, nasm 2.16 for x86, and the Debian bookworm packages the Dockerfile installs.

Bare-metal image (the full list is in [BAREMETAL.md](BAREMETAL.md#not-tested-and-limits)):

- Graviton generations other than Graviton3, `.metal` types.
- Azure beyond one size (Standard_D2pls_v5): the Cobalt sizes, accelerated networking left on, timing against Linux.
- Google Cloud beyond C4A through an IAP tunnel: an external address, cold-start timing, N4A and T2A, a live migration, the cause of requests lost among the first through a new tunnel.
- Sustained load; more than 8 connections; packet loss.
- Real Q4_0 and Qwen3.5 weights on the image (synthetic models under QEMU only; Q8_0 and Q4_K ran on c7g.xlarge).
- Stop and reboot requests on anything but c7g.xlarge and c7g.16xlarge (9 stops and 9 reboots), and the sleep button's pin on EC2.

Threads, quotas and NUMA:

- cgroup v1 hosts: the `/proc/self/cgroup` walk is covered there by tests with fake directory trees only.
- Machines with more than two NUMA nodes: covered by tests with fake directory trees only.
- The actual page placement of the NUMA copy: only the `set_mempolicy` calls were observed.
- Kernel choice above 32 threads with the shipped table: the automatic choice was confirmed on 32-vCPU instances of Graviton2-5; 64 threads rest on the forced-kernel sweeps.
- More than 64 CPUs in one process (the pool caps at 64 threads; the affinity buffer holds 8192 CPUs).

Benchmarks:

- Repeatability across days and across instances of the same type: every number in [BENCHMARKS.md](BENCHMARKS.md) is from one day and one instance per type.
- Open: Graviton5 at two threads, forcing `il16sdot` measured 81.9 tok/s while the automatic choice (also `il16sdot`) measured 88.8; not explained beyond run-to-run variation.

Q4 weights:

- x86 hardware: the x86 engine's Q4 kernels ran on the development host only.
- The Q4 kernel table as shipped: the Graviton5 threshold (`q4il` up to 8 threads) was set from the round above and has run under qemu only. Forced kernels were measured at 1, 8 and 32 threads, nothing between 8 and 32.
- Graviton5 against llama.cpp with interleaved memory: measured for Qwen3 at 8 to 64 threads with the Q4 kernel table of commit 871f81b. Not measured: the published table there, one thread, and Qwen3.5-2B.
- Quality of llama.cpp's GGUF files: not measured, so the speed comparison is not at a measured equal quality. Quality of this engine's Q4 files was measured on Qwen3-1.7B only.
- Q4 weights for Qwen3.5: not implemented; the exporter refuses them.
- The page placement of a NUMA copy of Q4 matrices.
- The bare-metal OS with a Q4 file: not booted.

Qwen3.5:

- The bare-metal Qwen3.5 kernel: it builds (`make os-qwen35`) but was not booted.
- Qwen3.5-4B as a chat model (it ran only as the base of Kev-4B), and Qwen3.5-9B.
- A v3 file over 4 GiB is covered only by the Kev-4B export (4.49 GB), which ran; `test-bigfile` covers v2.
- `verify_export_qwen35.py` (the tensor-by-tensor check of the export), upstream's `ref_numpy.py` (they need torch / safetensors or the real files and 2B sizes) and `verify_qwen35.py` (KVM, bare-metal kernel, real weights) were not run.
- Sampling with `--temp` on real weights.
- NaN / Inf inputs to the four new math kernels, and overflow inside `conv4_step_avx2` and `deltanet_head_avx2`. Their golden vectors are finite and leave out the 1e30-class values, because inf - inf gives a default NaN whose sign differs between x86 and A64 (see [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Exactness notes"); these kernels have no NaN mapping.
- The Go front end's multi-message rendering for Qwen3.5 (system messages, earlier assistant turns): it follows the Qwen3 layout with the v3 ids. Only a single user message, with and without thinking, is compared with the CLI. It was not compared with the Hugging Face chat template.
- The weight-page release test (`test-rss-a64`) and the pool stress driver with DeltaNet jobs: not run for v3.
- The kernel table was not retuned for Qwen3.5, and the test suites use synthetic Qwen3.5 models only.

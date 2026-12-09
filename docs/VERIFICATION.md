# Verification

What has been run, on what, and what came out. [Not tested](#not-tested) at the end is the single list of gaps for the whole repository.

The checks compare the engines with each other: the A64 exact mode and the x86 engine give byte-identical output, and fast mode is checked against exact mode. Comparisons against Python and PyTorch references are upstream's and are documented upstream. The test targets named here are described in [TESTING.md](TESTING.md).

Machines:

| Name | Machine |
|---|---|
| Graviton2, 3, 4, 5 | AWS c6g, c7g, c8g, c9g; size given per row where it matters |
| EPYC | AWS c7a.4xlarge, AMD EPYC 9R14 |
| M5 | Apple M5 MacBook, Linux arm64 VM under Docker Desktop |
| development host | x86-64, 2 cores, AVX2; A64 binaries under `qemu-aarch64 -cpu max`, the bare-metal image under `qemu-system-aarch64` |

## What exact means

Exact mode gives the same output bytes on every machine and at every thread count, ARM and x86. It is not unrounded arithmetic: activations are rounded to 8 bits per block of 32 values (`xs = max|x| / 127`), as in llama.cpp's Q8_0, and the float steps round as IEEE single precision does. What makes it exact is that every kernel, on every CPU, does the same operations in the same order.

The order, per output row and token:

- Q8_0 weights (and the 8-bit rows that F16, BF16, F32, Q5_K and Q6_K weights become at load): per block b of 32, the exact integer total `T_b` of the 32 products, then `F[b % 4] += float(T_b) * fl(ws_b * xs_b)` (one fused multiply-add) for the blocks of whole 128-value groups and `t += ...` for the tail blocks in order; the result is `((F0 + F1) + (F2 + F3)) + t`.
- Q4_0: the same, with `T_b` the integer total of `(code - 8) * x`; a 64-value tail's two blocks go into `t` in order.
- MXFP4 (gpt-oss's experts): the same as Q8_0, with `T_b` the integer total of `v(code) * x` for the doubled E2M1 values (0, 1, 2, 3, 4, 6, 8, 12 and their negatives) and `ws_b` the block's scale 2^(e - 128) as a float32 (exact for every scale byte e); a tail of up to three blocks goes into `t` in order.
- Q4_K: per sub-block j, `S_j = fl(fl(float(sc_j) * d) * xs_j)`, `F[j % 4] += float(T_j) * S_j` with `T_j` the integer total of `code * x`, and `G[j % 4] += fl(float(m_j) * dmin) * xsum_j`; the result is `((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3))`.

Integer totals are exact on every instruction set (AVX2 `vpmaddubsw`/`vpmaddwd`, AVX-512 VNNI `vpdpbusd`, AMX `tdpbssd`, ARM `sdot`/`smmla`), so kernels can split rows across threads, lanes and tiles freely: each row's float steps are always the ones above. One float step per block is what the fast kernels (VNNI, AMX, ARM `sdot`/`smmla`) can do, so exact mode now runs on them. The previous definition (until December 2026) converted and added every group of 4 products, eight float steps per block, which only the AVX2 and plain kernels followed; it read prompts at about half llama.cpp's speed on Intel.

Accuracy: against an f64 dot product of the same 8-bit inputs (real Qwen3-0.6B rows, Gaussian and heavy-tailed activations), the mean error is 12 to 20% lower than the previous definition's, and as low or lower on 66 to 72% of rows. End to end, the KL divergence from a build with float32 activations over 48 prompts is 2.9e-3 (previously 3.2e-3), median 1.3e-3 (1.5e-3).

Hashes and fingerprints recorded below before December 2026 are of the previous definition. Under the current one, the logits of 32 tokens from `--raw -p "Explain why the sky is blue, briefly." --exact` have one md5 per file on c7i, c7a, c6g, c7g and c8g at 1, 8 and 16 threads: Qwen3-0.6B Q8_0 `41844d28`, Qwen3-1.7B Q8_0 `40b9b2b0`, Qwen3-1.7B Q4_K_M `3d6ee86f`, Mistral-7B-Instruct-v0.3 Q4_K_M `cb1dcec6`, Qwen3-8B Q8_0 `5b90e1be` (first 8 hex digits).

Fast mode (`--fast`, `--fast-prompt`) differs in Q4_K prompt chunks, which it reads with activations rounded per 256 values (llama.cpp's q8_K), and in its KV cache, 16-bit floats unless `--kv f32` is given ([16-bit KV cache](#16-bit-kv-cache)); for Qwen3.5 the x86 build gives the tokens the ARM engine reads in a chunk that arithmetic one token at a time, so the bytes match. The AVX1 and SSE2 x86 builds have no fused multiply-add and are outside this definition.

## 16-bit KV cache

`--kv f16` (the default with `--fast` and `--fast-prompt`) rounds each K and V row to 16-bit floats when it is stored (round to nearest even: `vcvtps2ph` on x86, `fcvtn` on ARM) and widens it exactly when attention reads it (`vcvtph2ps`, `fcvtl`), before the arithmetic of the 32-bit cache in the same order. The same bytes on every machine and thread count, as with 32 bits.

Same bytes (December 2026): Qwen3-1.7B Q8_0 and Mistral-7B-Instruct-v0.3 Q4_K_M, a prompt of 2,300 to 2,600 tokens of this repository's docs, 48 tokens written, `--exact` and `--fast`, `--kv f16` and `--kv f32`, at 1, 8 and 16 threads: one md5 of the text and one of the logits per case on c7i, c7a, c7g and c8g (Qwen3-1.7B `--fast --kv f16` also with `--no-batch`). Against the engine before the change, on c7i, c7a and c8g, 32 tokens after a 300-word prompt: with no mode flag and with `--exact` the text and logits are unchanged for Qwen3-0.6B Q8_0, Qwen3-1.7B Q4_K_M, SmolLM2-1.7B Q8_0, Phi-4-mini Q8_0 and Qwen3.5-2B Q8_0, and so are they with `--fast --kv f32`; Qwen3.5 is unchanged in every mode. `make test-arch-parity` compares the two engines on the synthetic models in every mode, so with the 16-bit cache in fast mode.

Against the 32-bit cache, exact mode, last-position logits after prompts of 450 to 6,700 tokens (two texts per length; Qwen3-0.6B, 1.7B and 8B Q8_0, Mistral-7B Q4_K_M): the same top token in 24 of 24 cases, KL divergence 1.0e-4 to 3.3e-3 (median 5.5e-4), largest logit difference 0.11 to 0.45. Greedy writing of 256 tokens after a 450- or 730-token prompt first differs at token 11 to 59 in six of eight cases and not at all in two (Mistral, Qwen3-8B), as with any change of rounding.

## 8-bit KV cache

`--kv q8` stores each K and V row of a head as blocks of 32 int8 values with a 16-bit scale, written as llama.cpp's q8_0 writes them. Scores read K as llama.cpp reads a q8_0 cache: the query quantized the same way, int8 dot products per block (exact integers), the two scales and a fixed order of additions; V is widened exactly (int8 times scale) before the arithmetic of the 32-bit cache ([DESIGN.md](../aarch64/DESIGN.md#8-bit-kv-cache---kv-q8)). The same bytes on every machine and thread count, as with 32 and 16 bits. Until December 2026 K was widened too; the evidence below is for the int8 dot products unless it says otherwise.

Same bytes (December 2026):

- Real files, 32 tokens written: Qwen3-0.6B Q8_0 after a 12,731-token prompt of this repository's docs gives one md5 of the text and one of the logits with `--exact --kv q8` at 1, 2 and 4 threads and `--fast --kv q8` at 2 and 4, on a Neoverse V3 runner and on a Xeon Platinum 8573C runner (AVX-512 VNNI); Qwen3-4B Q4_K_M after 6,877 tokens at 2 and 4 threads on both; Unsloth's Qwen3-8B-128K Q4_K_M (YaRN) after 1,817 tokens, `--exact` and `--exact --kv q8`, at 2 and 4 threads on both (run 48147610907; run 48125515375 gave the same agreement on a Neoverse N2 and a Xeon 6975P runner before the rebase).
- The ARMv8.0 build (`A64_PORTABLE=1`, `smull` / `sadalp` in place of `sdot`) under a Cortex-A72 CPU model gives the bytes of the default build and of x86 on the generated models.
- Generated models (`make test-arch-parity`'s): every shape, `--exact --kv q8` and `--fast --kv q8`, x86 against ARM; one model with a 900-word prompt (two attention chunks) at 1 thread on x86 against 3 on ARM. Prompts of 23,244 tokens (head_dim 32) and 11,311 tokens (head_dim 64, the x86 AVX-512 attention path) give the x86 engine's logits on the ARM engine and at 1 and 2 threads.
- The x86 engine reads K with AVX2 (four rows a pass) and, for prompt chunks on CPUs with AVX-512 VNNI, with up to 16 query heads as the lanes; both against ARM above (the VNNI path on the Xeon 6975P runner and on the development host). The 32-bit and 16-bit caches give the bytes of the engine before the change in every mode, on both engines (the generated models, `--no-batch` included).

Against the 32-bit cache, exact mode, the first written token's logits of Qwen3-4B Q4_K_M after 4,000, 12,000 and 22,000 bytes of this repository's docs (run 48147610907, both runners, the same numbers): KL divergence 0.0017, 0.0094 and 0.0015 (16-bit cache: 0.00036, 0.0085 and 0.00062), largest logit difference 0.26, 0.38 and 0.25 (16-bit: 0.19, 0.27, 0.18); the same top token in all three. Quantizing the query costs accuracy against the widened rows of before (Qwen3-8B, 1,000 to 4,500 tokens: KL 2.1e-7 to 5.5e-3, the same top token in 3 of 4 cases), as it does in llama.cpp.

Retrieval (`scripts/load/longctx.py needle`: a code placed at a given depth of this repository's docs, asked for after them, greedy, exact mode, 4-vCPU GitHub runners, run 48016531897): Qwen3-8B Q4_K_M with `--kv q8` gave it back at 29,366 tokens at 10% and 90% depth (x86) and at 50% (ARM); with the 32-bit cache at 15,174 tokens at 50% (ARM); Qwen3-14B Q4_K_M with `--kv q8` at 15,174 tokens at 90% (ARM). Every run found it (the earlier, widened 8-bit cache). At 64k and 128k, with the int8 dot products, on Graviton4 (32 vCPU, 32 threads): Unsloth's Qwen3-8B-128K Q4_K_M (YaRN) with `--kv q8` gave the code back at 60,331 and 125,704 tokens, and Qwen3.6-35B-A3B UD-Q4_K_M at 127,898 tokens, one run each ([BENCHMARKS.md](BENCHMARKS.md#reading-the-8-bit-cache-as-llamacpp-does-yarn-64k-and-128k)).

## Same output on every machine: Qwen3

| Check | Where | Result |
|---|---|---|
| Exact mode against the x86 engine, real Qwen3-0.6B, 1.7B and 4B, 1 to 32 threads, greedy and with `--temp 0.8 --seed 7` | Graviton2, 3, 4, 5; M5; EPYC (x86 engine natively and inside the amd64 image) | same bytes |
| Fast mode: every kernel at 1 to 64 threads, NUMA copy on and off, all three models | each Graviton | the plain kernel's bytes (48-60 combinations per chip, none differing) |
| x86 recordings made on the EPYC against those made on the development host | EPYC | all 246 stdout files and all 65 logit dumps match |
| `make test-a64-native` with the `bigfile` suite, `HOME` unset as under cloud-init | Graviton2, 3, 4, 5; M5 | thirteen suites pass; on Graviton2 the `il8mmla` kernel and the smmla builds are skipped (no i8mm); `export` needs a git checkout and is skipped from a source tarball; the checks that need qemu skip natively |
| x86 targets `test-math`, `scripts/test_math.py`, `test-threads-x86`, `test-worker-x86`, `test-server-x86`, and the over-4-GiB file test | EPYC | pass |
| Kernel table as shipped: automatic choice at 1, 4, 5, 8, 9, 16, 17 and 32 threads, Qwen3-0.6B and 1.7B | Graviton2, 3, 4, 5 (`.8xlarge`) | the table's kernel is picked, runs at the forced kernel's speed and gives the plain kernel's bytes |
| Every suite of [TESTING.md](TESTING.md#a64-targets) with synthetic models of the 1.7B and 4B structure (36 layers, 32 query / 8 KV heads, query width larger than `dim`, head_dim 128 with 28 layers, rows not a multiple of 128) | development host | byte-identical between the x86 engine and exact mode, and across all fast kernels and thread counts |
| `test-bigfile`: a model file larger than 4 GiB with its tensors above the 2^32-byte mark | development host; Gravitons and EPYC as part of the native and x86 suites | pass |
| Full-size random-weight Qwen3-4B checkpoint (three BF16 shards, 8 GB): export and run | development host | exports in 34 s with a peak RSS of 148 MB; the x86 engine and exact mode give the same bytes, and the five fast kernels and the NUMA copy the same bytes as each other |
| Default x86 engine on CPUs without AVX2/FMA/F16C | qemu CPU models Westmere, SandyBridge, IvyBridge | exits with status 4 and one error line |

## Threads, CPU quotas, NUMA

The thread rule: one thread per usable CPU, a CPU quota included, at most 64, the same on x86 and ARM ([USAGE.md](USAGE.md)). Upstream's rule was one less than the usable CPUs everywhere.

| Check | Where | Result |
|---|---|---|
| Engine and server under `systemd-run --scope -p CPUQuota=400%` | Graviton2, 3, 4, 5 | 3 threads (Graviton4: 100 tok/s); the server passes `-t 3` |
| No CPU limit, 64-vCPU instance | Graviton2 / 3 / 4 / 5 | 32 threads: 200 / 265 / 349 / 327 tok/s on Qwen3-0.6B |
| amd64 eval image with `--cpus=1` | EPYC | 1 thread |
| NUMA rule, `set_mempolicy` calls under strace | Graviton5 | none at 1 and 2 threads, two from 3 threads up; 111 tok/s at 3 threads, 144 at 4, 242 at 8, 310 at 16 |

## Containers

| Check | Where | Result |
|---|---|---|
| Build for both platforms with `docker buildx`, and as one multi-arch OCI archive | Apple silicon Mac | the archive's index lists linux/amd64 and linux/arm64 |
| amd64 eval and server images | EPYC | uid 65532, read-only root filesystem, chat completion, health check healthy; eval output has the same sha256 as the native binaries |
| arm64 eval and server images | M5 | eval gives the native output hashes (the engine picks `il16sdot`); the server answers a chat completion |
| amd64 eval and server images for Qwen3-0.6B, 1.7B and 4B, pulled from the registry | EPYC | eval: the native output hashes; server: a chat completion from each |

## Qwen3.5

Synthetic random-weight `.asmbin` v3 models of four shapes (among them the Qwen3.5-2B layer pattern at a quarter of its width), fp16 and fp32 scales; shapes and per-suite details in [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Verified, and how". Real Qwen3.5-2B: the export is 2,015,746,176 bytes (sha256 in [MODELS.md](MODELS.md#qwen35)), FINGERPRINT `8682a95ab8473ad552775b953f46c23b7490332c939fda80ccd1a055ab4c32b6`.

| Check | Where | Result |
|---|---|---|
| Exact mode against the x86 Qwen3.5 build: 164 invocations (stdout, stderr, exit codes, logit dumps; chat sessions, 1 to 64 threads, 27 broken model files) | development host | byte for byte |
| Fast mode: each of the five kernels and the default, NUMA copy off and on, against the plain kernel on all 164 invocations | development host | the same bytes; fast against exact within the logit bound of the Qwen3 suites |
| x86 engine, exact and fast against a numpy implementation of the model (`scripts/qwen35/ref_asmbin.py`) | development host | within 1e-5 of the logit range (6e-8 to 1e-7 observed) |
| The Qwen3.5 math kernels (sigmoid gate, scaling, causal conv step, DeltaNet head update), x86 against ARM, 1,020 golden-vector cases with zeros, denormals and other edge values | development host | byte-identical |
| Exporter against the upstream exporter that defined the format, fabricated checkpoint, single file or shards | development host | the same v3 bytes |
| `scripts/verify_qwen35_real.sh`, exact and fast mode: prompt ids, generated ids, the 16 step-by-step ids of `golden_2b.json`, the golden top-1, thread counts | Graviton2, 3, 4, 5; M5 | all six checks pass in both modes; the same FINGERPRINT on all five |
| The same script on the x86 Qwen3.5 Linux binary | EPYC | passes, same FINGERPRINT; generated ids on the five prompts equal the ARM results |
| Every kernel at 1 and 32 threads, NUMA copy on and off, against the plain kernel, real 2B | each Graviton | the plain kernel's bytes (16-20 combinations per chip) |
| `make test-a64-native`: the Qwen3 and the six Qwen3.5 suites | Graviton2, 3, 4, 5 (`.4xlarge`) | pass |
| Server on the real 2B model | each Graviton | answers a single question and a multi-turn chat |
| x86 targets and the Qwen3.5 worker and server tests | EPYC | pass |
| Grouped DeltaNet heads (fewer key heads than value heads, as in Qwen3.5-4B and 9B): synthetic models in the e2e matrix | development host | byte-identical between the x86 engine and exact mode |

## Q4 weights

Synthetic Qwen3 models with Q4_0 and Q4_K tensors (all layers, mixed Q8 / Q4 groups, Q4 embedding); per-suite details in [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Q4 weights". Real Qwen3-0.6B, 1.7B and 4B as Q8_0, Q4_0 and Q4_K files on hardware.

| Check | Where | Result |
|---|---|---|
| x86 engine with Q4 support against every x86 recording made without it (754 files) | development host | the same bytes, apart from the `bad_version` fixture and the model list |
| Exact mode against the x86 engine on the Q4 kernel vectors and six Q4 models at 1 to 16 threads | development host | byte for byte |
| Fast kernels `q4r1` and `q4il` against each other and the error bound of exact mode, kernel level and end to end, NUMA copy off and on | development host | identical bytes between the kernels; inside the bound |
| Worker protocol on Q4 models; malformed Q4 files on both engines; planted Q4 kernel bugs | development host | pass; the same error line on both; caught |
| Exporter Q4 output and x86 kernel sources against upstream pull request #64 | development host | the same bytes; identical files |
| `make test-a64-native` with the Q4, Qwen3.5 and `v3-cross` suites | Graviton2, 3, 4, 5 (`.16xlarge`) | 21 suites pass on each |
| `q4r1` and `q4il`, NUMA copy off and on, 1 and 32 threads, on all Q4 files | each Graviton | the same bytes within each file |
| Stdout hashes of all nine files, fast and exact mode | Graviton2, 3, 4, 5 | the same hash on the four chips for every file |
| Exact against fast mode, 48 tokens | each Graviton | the same text for Q4_K (three sizes) and for Q8_0 on 1.7B and 4B; different text for Q4_0 (three sizes) and Q8_0 on 0.6B. Fast mode is within an error bound of exact mode, not byte-identical |
| Text across every thread count and Q4 kernel of the speed sweeps | each Graviton, M5 | identical for each file |
| Quality of the 1.7B Q8_0, Q4_0 and Q4_K files against the FP32 reference | Graviton3 | [MODELS.md](MODELS.md#quality) |
| Q4 kernel table as shipped (Graviton5: `q4il` up to 8 threads): `check-a64-clang`, kernel, round-trip, Q4, planted-bug and `v3-cross` targets | development host | pass |
| Qwen3.5 and Q4 in one tree: `test-v3-cross`, both x86 builds and ARM exact and fast on a Q4 file, a Qwen3.5 file and four files that mix or swap the layouts | development host; each Graviton as part of the native suites | each x86 build refuses the other layout with the line that names the right build; ARM runs both; mixed files give one error line, exit status 2 |

Speed: [BENCHMARKS.md](BENCHMARKS.md#graviton-qwen3-with-q4-weights).

## Loader, GGUF files, pre-tokenizer

Every engine loads its model through `aarch64/loader.s`; nothing is mapped. GGUF files are read directly, and the tensor types the engine has no kernel for are converted at load ([MODELS.md](MODELS.md#gguf)).

| Check | Where | Result |
|---|---|---|
| `test-e2e-a64` (390 cases), `test-q35-e2e-a64` (173) | development host | byte-identical with the x86 recordings |
| The other A64 suites: fast e2e, kernels, round trip, NUMA, RSS, Q4 (with version 4 files), worker, `v3-cross`, tune, repack, CPUs, bigfile, server, `check-a64-clang` | development host | pass |
| Exact and fast binaries with the loader against the binaries built before it: 87 fixture files; 24 models with every kernel forced; generated Q4_K, Q6_K and mixed GGUF files | development host | same stdout, stderr, exit code and logits |
| `test-gguf-a64` (302 engine checks: good files against the reference conversion, files of the converted types, mixed files against the numpy forward pass, Qwen3.5 files with Q4_K matrices, Unsloth's chat templates, 48 refusals), `test-gguf-quant` (18 checks) | development host | pass |
| Stock `Qwen3-0.6B-Q8_0.gguf` and `Qwen3.5-2B-Q8_0.gguf` against the `.asmbin` made from each by `scripts/gguf_to_asmbin.py` | development host | same stdout, token ids and logits, exact and fast builds |
| Stock `Qwen3-1.7B-Q4_K_M.gguf`, `Qwen3.5-2B-Q4_K_M.gguf`, and Qwen3-0.6B Q4_K_M, Q4_K_S, Q5_K_M, Q6_K and BF16 files, `scripts/gguf_ref.py --act-quant`, 12 positions | development host | each answers the test prompts; logits within 0.97% to 1.9% of the spread of the numpy reference, the same most likely token at all 12 ([MODELS.md](MODELS.md#real-files)) |
| Nine stock GGUF files through the Linux binary: the quality comparison below | Graviton3 (c7g.4xlarge) | load and run, fast and exact builds |
| SmolLM2 and Granite 3.x GGUF files, ARM64 engine: `test-arch-tok-a64` on the vocabularies, merges, templates and scales of `SmolLM2-1.7B-Instruct-Q8_0.gguf` and `granite-3.1-2b-instruct-Q8_0.gguf` (first 25 MB of each; the weights were not available), and the SmolLM2 / Granite files of `test-gguf-a64` | development host | READY, 109 tokenizer texts, chat prompts and two-slot runs as the references give them; logits within 0.8% (SmolLM2) and 0.1% (Granite) of the spread of `scripts/arch_ref.py`; nine refusals |
| Real `SmolLM2-1.7B-Instruct`, `granite-3.1-2b-instruct` and `granite-3.1-8b-instruct` Q8_0 files: `test-arch-a64` against `scripts/arch_ref.py`, prompt ids against llama.cpp b12855's `llama-tokenize` (98 raw texts, 7 chat renders), `test-server-arch-a64` | Graviton4 (r8g.4xlarge, c8g.4xlarge) | ids match the reference; logits KL 6.3e-6 to 4.2e-5, same top token; same greedy answer from the CLI, the server and the reference. llama.cpp's ids: all match for Granite, 104 of 105 for SmolLM2 (a user message that starts with spaces, [MODELS.md](MODELS.md#smollm2-and-granite-3x-gguf)) |
| `--pretok` against the reference tokenizer, Qwen3 and Qwen3.5 vocabularies (`test-pretok-x86`, `test-pretok-a64`, real `tokenizer.json` files) | development host | the reference ids on every chunk: Qwen3 108, Qwen3.5 119 |
| `test-spm-a64` with the vocabulary of `Mistral-7B-Instruct-v0.3-Q8_0.gguf` (187 checks: SentencePiece prompt ids, chat template, READY, logits, written bytes, refusals; small llama files, exact and fast builds, against `scripts/arch_ref.py`) | development host, emulation | pass |
| Real `Mistral-7B-Instruct-v0.3-Q8_0.gguf`: `test-arch-a64` against `scripts/arch_ref.py`, prompt ids against llama.cpp b12855's `llama-tokenize` (29 raw texts, 6 chat renders), `test-server-arch-a64` | Graviton4 (r8g.4xlarge, c8g.4xlarge) | ids match both; logits KL 6.5e-6, same top token; same greedy answer from the CLI, the server and the reference |
| Real `Mistral-7B-Instruct-v0.3-Q4_K_M.gguf`: `test-arch-a64`, prompt ids against `llama-tokenize`, `test-server-arch-a64`, perplexity against llama.cpp b12855 (wikitext-2, 8,192 tokens) | Graviton4 (r8g.4xlarge, c8g.4xlarge) | ids match both; logits KL 2.4e-6 (exact), 5.3e-6 (fast), same top token; perplexity 7.6229 against llama.cpp's 7.6490 |
| `test-spm-x86`, synthetic and with the vocabulary of `Mistral-7B-Instruct-v0.3-Q8_0.gguf` (with `--fuzz`); the x86 suites `test-gguf-x86`, `test-pretok-x86`, `test-worker-x86`, `test-threads-x86`, `test-slots-x86`, `test-server-x86`, `test-fast-e2e-x86`, `test-q35-worker-x86` | development host | pass; fast e2e: 263 cases byte-identical with the ARM fast build |
| Real `Mistral-7B-Instruct-v0.3` Q8_0 and Q4_K_M files on the x86 engine: `test-spm-x86` with the file's vocabulary, `test-arch-x86`, prompt ids against llama.cpp b12855's `llama-tokenize` (30 raw texts, 6 chat renders), `test-server-arch-x86`, the answer with `--fast-prompt` (c7i) | c7i.4xlarge (Sapphire Rapids), c7a.4xlarge (EPYC Genoa) | all pass on both machines; logits KL 7.4e-6 (Q8_0), 9.5e-6 (Q4_K_M), same top token; same greedy answer from the CLI, the server and the reference |
| x86 recordings of the Qwen3.5 matrix (384 files) and the Qwen3 matrix (905 files) with the pre-tokenizer by architecture, against those made without it | development host | none differs |
| `test-export` (124 checks; Q4 files byte-identical with the exporter of upstream pull request #64), `test-compat` (120 checks) | development host | pass |
| The bare-metal image loading an `.asmbin`, the stock Q8_0 GGUF and a Q4_K_M GGUF | c7g.xlarge | the Linux binary's answer on the same file ([BAREMETAL.md](BAREMETAL.md#models-on-the-image)) |

## x86 builds

| Check | Where | Result |
|---|---|---|
| `make all`, `make check-all`, `make inference-qwen35`, `make os-qwen35` | development host | build |
| `make inference os AVX1=1` with `make isa-check AVX1=1`; `make SSE2=1 os` with its `isa-check`; `make inference os FAST_Q8=0` | development host | build; no instruction outside the baseline |
| Upstream's tests: `export-check`, `scripts/test_model_check.py`, `scripts/test_cpu_check.py` (default and `AVX1=1`), `scripts/test_math.py`, `scripts/test_train_vocab.py`, `scripts/test_train_windows.py` | development host | pass |
| The `AVX1=1` engine under `qemu-x86_64 -cpu SandyBridge` on a synthetic v2 model | development host | runs with the default build's prompt ids; a Q4 file is refused |
| AVX2 fast mode (`--kernel avx2` with `--fast`, `--fast-prompt`, `--fast-native`; the mode CPUs without AVX-512 VNNI get): `test-q4kf` (q4kf2 against the reference and q4kf, 24 cases), `test-fast-native-x86` and `test-fast-prompt-x86` with `--kernel avx2` added to their thread and kernel checks, synthetic Gemma 4 and Qwen3 GGUF files against the ARM fast engine under qemu in all three modes | development host (Xeon, AVX-512 and AMX, run with `--kernel avx2`) | the same bytes as the AVX-512 fast kernels and the ARM engine; exact mode unchanged (the x86 e2e matrix, 391 cases, byte for byte against the build before) |
| AVX2 fast mode on AVX2-only hardware against the ARM64 engine: `--fast`, `--fast-prompt` and `--fast-native` at 1, 2 and 4 threads on Qwen3-8B Q4_K_M and gemma-4-12b-it Q4_K_M (16 tokens after a raw prompt of about 300) and on 23 generated GGUF files (Qwen3 Q4_K, Q5_K, Q6_K, Q3_K, Q2_K, F16, F32, BF16 and mixed; Gemma 4; Qwen3.5 on the x86 Qwen3.5 build); one greedy chat request through the server on each model | GitHub runners: AMD EPYC 7763 (no AVX-512) and Neoverse-N2, December 8 (runs 48107598674 and 48119980161) | the same logits and text on both machines, at every thread count, in every mode; the server on the EPYC chose `--fast-native` by itself and answered both requests with the ARM64 server's bytes (`--fast-native`) |
| AVX2 fast-mode speed | GitHub runner, AMD EPYC 7763 (run 48022972483) | exact mode gives main's logits and tokens on Qwen3-8B and 14B Q4_K_M ([BENCHMARKS.md](BENCHMARKS.md#gemma-4-12b-and-31b)) |
| x86 thread placement: plans over fake topologies (two L3 domains, SMT, two sockets, one domain, missing files) and a real run pinned on a fake two-domain topology (`test-threads-x86`) | development host | pass |

## Quality against llama.cpp

Graviton3 (c7g.4xlarge), llama.cpp b12855 (commit 9a278b0), `scripts/quality/` ([TESTING.md](TESTING.md#quality-against-llamacpp)): wikitext-2 test, 20,480 tokens in chunks of 512 (the BF16 file 16,384), llama.cpp's own token ids given to both programs. The exact build ran the first 8 chunks of each file.

| File | Perplexity, llama.cpp | Perplexity, fast build | fast / llama.cpp | exact / llama.cpp (8 chunks) | Top-1 same as llama.cpp (fast) | Mean KL from llama.cpp (fast) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B-Q8_0 | 19.6165 | 19.6282 ± 0.642 | 1.0006 | 1.0010 | 97.58% | 0.0016 |
| Qwen3-0.6B-Q4_K_M | 20.3384 | 20.3075 ± 0.665 | 0.9985 | 0.9983 | 94.82% | 0.0096 |
| Qwen3-0.6B-Q4_K_S | 20.3060 | 20.3435 ± 0.662 | 1.0019 | 0.9988 | 94.37% | 0.0095 |
| Qwen3-0.6B-Q5_K_M | 19.9926 | 19.9670 ± 0.654 | 0.9987 | 0.9954 | 94.65% | 0.0095 |
| Qwen3-0.6B-Q6_K | 19.6950 | 19.6814 ± 0.645 | 0.9993 | 0.9973 | 94.35% | 0.0098 |
| Qwen3-0.6B-BF16 | 18.8453 | 18.8272 ± 0.685 | 0.9990 | 0.9972 | 96.88% | 0.0025 |
| Qwen3-1.7B-Q4_K_M | 15.8653 | 15.9172 ± 0.564 | 1.0033 | 1.0045 | 95.33% | 0.0097 |
| Qwen3.5-2B-Q8_0 | 11.2349 | 11.2263 ± 0.307 | 0.9992 | 1.0007 | 98.44% | 0.0008 |
| Qwen3.5-2B-Q4_K_M | 11.5426 | 11.5325 ± 0.319 | 0.9991 | 0.9970 | 96.70% | 0.0036 |

- Perplexity is within 0.5% of llama.cpp on every file, lower on six of the nine, and every difference is far inside the statistical error.
- Exact against fast mode agrees 97.5% to 98.3% on the top token, with a mean KL of 0.0007 to 0.0020.
- On the files with 5- and 6-bit tensors the top-1 agreement with llama.cpp is 94-95%, against 97-98% for the 8-bit files. The engine computes those tensors as 8-bit (converted at load, [MODELS.md](MODELS.md#tensor-types)); why that moves agreement while leaving perplexity where it was has not been looked into.
- llama.cpp's own `--kl-divergence` comparison, run on the first 8 chunks of each file against the fast build's logits written in its format, gives the script's numbers.
- The rig itself (`make test-quality`) checks its reader and writer against the numpy reference and llama.cpp's own comparison on generated files.

## Qwen3-8B to 32B, Llama 3.1-8B, Qwen2.5-7B: real files

Run 20261203-1911, one AWS instance per model and engine: c8g.4xlarge (Graviton4) for the 7B and 8B files and r8g.4xlarge (Graviton4) for 14B and 32B on ARM; c7i.4xlarge (Sapphire Rapids) for 7B and 8B and r7i.4xlarge for 14B on x86. The tree was main 1b70913 with the commits that added the untied LM head and rows of up to 32,768 values; the commit after them changes test files only. Each file was downloaded at the revision Hugging Face reported at launch and checked against its LFS sha256:

| File | Repository, revision | sha256 | Bytes |
|---|---|---|---:|
| `Qwen3-8B-Q8_0.gguf` | Qwen/Qwen3-8B-GGUF, 7c41481 | `408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6` | 8,709,518,112 |
| `Qwen3-14B-Q8_0.gguf` | Qwen/Qwen3-14B-GGUF, 530227a | `a0dfe649137410b7d82f06a209240508e218f32f5b6fd81b69d6932160cfcd9d` | 15,698,533,728 |
| `Qwen3-32B-Q8_0.gguf` | Qwen/Qwen3-32B-GGUF, 938a743 | `2c50eb8aad05047dbf24fa014eb621adf552e14176cabe0c5db4ef38c91e2169` | 34,817,718,912 |
| `Meta-Llama-3.1-8B-Instruct-Q8_0.gguf` | bartowski/Meta-Llama-3.1-8B-Instruct-GGUF, bf5b95e | `9da71c45c90a821809821244d4971e5e5dfad7eb091f0b8ff0546392393b6283` | 8,540,775,840 |
| `Qwen2.5-7B-Instruct-Q8_0.gguf` | bartowski/Qwen2.5-7B-Instruct-GGUF, 8911e8a | `9c6a6e61664446321d9c0dd7ee28a0d03914277609e21bc0e1fce4abe780ce1b` | 8,098,525,888 |

Every file loaded on its instances and answered `-p "What is the capital of France?" -n 32` with "The capital of France is Paris." (the Qwen3 files bold the city). Quality against llama.cpp b12855 with `scripts/quality/quality.py` ([TESTING.md](TESTING.md#quality-against-llamacpp)): wikitext-2 test, 4,096 tokens in chunks of 512, llama.cpp's token ids given to both programs; the exact build ran the first 2 chunks.

| File | Engine | Perplexity, fast / llama.cpp (8 chunks) | exact / llama.cpp (2 chunks) | Top-1 same as llama.cpp (fast) | Mean KL from llama.cpp (fast) |
|---|---|---:|---:|---:|---:|
| Qwen3-8B | ARM | 10.2187 / 10.2242 | 9.7192 / 9.7261 | 98.38% | 0.0008 |
| Qwen3-8B | x86 | 10.2089 / 10.2333 | 9.7192 / 9.7596 | 98.38% | 0.0008 |
| Qwen3-14B | ARM | 9.1721 / 9.1877 | 9.1562 / 9.1299 | 98.82% | 0.0006 |
| Qwen3-14B | x86 | 9.1697 / 9.1691 | 9.1562 / 9.1443 | 98.77% | 0.0006 |
| Qwen3-32B | ARM | 8.1417 / 8.1424 | 7.4076 / 7.4021 | 98.28% | 0.0016 |
| Qwen2.5-7B-Instruct | ARM | 6.5601 / 6.5586 | 7.6878 / 7.6981 | 98.68% | 0.0013 |
| Qwen2.5-7B-Instruct | x86 | 6.5611 / 6.5521 | 7.6878 / 7.7045 | 98.43% | 0.0011 |
| Llama-3.1-8B-Instruct | ARM | 7.7601 / 7.8449 | 5.2671 / 5.3457 | 96.32% | 0.0112 |
| Llama-3.1-8B-Instruct | x86 | 7.7695 / 7.8478 | 5.2671 / 5.3434 | 96.52% | 0.0112 |

- The exact perplexities of the ARM and x86 engines are the same to four places on all four files run on both. Only perplexity was compared; the logits and answers were not diffed byte for byte. llama.cpp's own numbers differ a little between the two machines.
- On the Qwen3 and Qwen2.5 files perplexity is within 0.5% of llama.cpp's and the mean KL is 0.0016 or less, about llama.cpp's own Q8_0 against FP16 (0.0014 for Llama 3 8B, [TESTING.md](TESTING.md#quality-against-llamacpp)).
- Llama-3.1-8B is the exception: perplexity about 1% lower than llama.cpp's on both engines and in both modes, a mean KL of 0.011 (largest 0.9 at one position), top-1 agreement 96%. That is about the step from Q8_0 to Q5_K_M in llama.cpp's table. The cause has not been found.
- The accuracy step ran in 4.5 to 4.6 minutes for the 7B and 8B files on ARM, 8.3 for 14B and 18.2 for 32B; on x86 8.4 to 9.7 minutes for 7B and 8B, 16.6 for 14B.
- Gate on the same tree: `make test-a64-native` on c7g.4xlarge passes 25 of 26 suites; the GGUF suite failed two checks that main's Q4_K prompt chunks (q4kb) broke for these files (q4kb_ref.py read the embedding where an untied file has `output.weight`; the wide file was compared byte for byte with q4kb on). Both are fixed in the test files, after which `test-gguf-a64` alone passes (0 failures) on c7g.4xlarge. The full native run was not repeated after that fix. On c7i.4xlarge `test-q8b`, `test-gguf-x86`, `test-worker-x86`, `test-slots-x86`, `test-threads-x86`, `test-long-prompt-x86` and the Go tests pass; `test-q8f` could not build there (no aarch64 cross-assembler on Amazon Linux 2023) and passes on the development host.
- Not run: the server with these files, Qwen3-32B on x86, 4-bit files of these models, contexts past 2,048, Llama 3.0, 3.2-3B and 3.3, Qwen2.5-14B.

## Gemma 4: real files

`gemma-4-12B-it-Q8_0.gguf` (ggml-org/gemma-4-12B-it-GGUF at 501d13d, 12,669,641,920 B, sha256 `3730903965b3e57bcad0a387110322ce66409559c356a1ae1b61701024e5ce60`), `gemma-4-12b-it-Q4_K_M.gguf` (unsloth/gemma-4-12b-it-GGUF at fc034cf, 7,121,861,440 B, sha256 `0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42`) and `gemma-4-31B-it-Q8_0.gguf` (ggml-org/gemma-4-31B-it-GGUF at f39d380, 32,635,676,896 B, sha256 `fcd52cebacb165a98df5abe6fb70dbf076835f4a06e064ffb33dd739b8835c9c`); llama.cpp at commit aa16847 built on the same machine. E2B, E4B and 26B-A4B: `gemma-4-E2B-it-Q8_0.gguf` (ggml-org/gemma-4-E2B-it-GGUF at 2a8538c, 4,967,491,520 B, sha256 `c36d5e6be0d91124d8b995f5ad4e1ab0d307f6d95cdd08308820350dbd96ad15`), `gemma-4-E4B-it-Q8_0.gguf` (ggml-org/gemma-4-E4B-it-GGUF at 8903cb4, 8,031,237,344 B, sha256 `49008e7cc7edadf154c8748904a89ee86eb6905d220aac568f6b7b92ca6aa0c6`), `gemma-4-26B-A4B-it-Q8_0.gguf` (ggml-org/gemma-4-26B-A4B-it-GGUF at 1ca99aa, 26,859,860,992 B, sha256 `b5108fd13147d1c866bb595295bc9d56f5fe744d7209f18421031d0cc47009c6`); llama.cpp at commit 0a59041 (Apple M5 Max) and at b12855 (9a278b0, AWS), each built on the machine it ran on. Results and how they were taken: [MODELS.md](MODELS.md#gemma-4-gguf).

| Check | Where | Result |
|---|---|---|
| Prompt ids of 12 raw texts and 8 chat prompts against llama.cpp's tokenizer, all three files | Apple M5 Max, Linux arm64 container, ARM64 exact and run-time builds (12B); Graviton4 m8g.4xlarge, ARM64 exact build (31B) | equal |
| 64 greedy tokens after 8 chat prompts against llama.cpp (flash attention off), 12B Q8_0 | Apple M5 Max | equal on 8 of 8, exact and fast; mean KL per prompt 6e-4 to 1.2e-2 |
| 48 greedy tokens after a 3,539-token chat prompt, 12B Q8_0 | the same | equal; KL 1.8e-4 (exact), 2.6e-3 (fast) after the prompt |
| The same 8 prompts, 12B Q4_K_M | the same | equal on 6 of 8 in exact mode (5 of 8 with `--fast-native`); mean KL per prompt 8.6e-3 to 9.3e-2; the rest is the Q6_K matrices and llama.cpp's rounding per 256 inputs ([MODELS.md](MODELS.md#gemma-4-gguf)) |
| The same 8 prompts, 31B Q8_0 | Graviton4 m8g.4xlarge, ARM64 exact build, 16 threads | equal on 7 of 8; mean KL per prompt 5.0e-4 to 3.1e-3; the eighth parts at token 27 of 48 at a near-tie |
| Exact mode, 12B Q4_K_M: 642 prompt tokens and 16 written, 2 and 4 threads, prompt in chunks and one token at a time; the x86 engine and both ARM64 builds | GitHub runners (run 48006174234): x86 AMD EPYC 7763 (AVX2, 4 vCPU), ARM64 Neoverse-N2 (4 vCPU) | one md5 of the logits and one of the tokens over all 12 runs |
| Exact mode: 1,026 prompt tokens and 16 written, chunks and one token at a time | x86: c7a.4xlarge (4 and 16 threads, 12B), m7i.4xlarge and c7i.4xlarge (16 threads); ARM64: m8g.4xlarge (exact and run-time builds, 16 threads), Apple M5 Max (4 and 12 threads, 12B) | one md5 per file on every machine: 12B Q8_0 `82bdccf58c77312f`, 12B Q4_K_M `61709c5c7d0a265d`, 31B Q8_0 `e140a7a7fc8a249f` (the first 64 bits); c7i.4xlarge on this build, the others on the build before its last two prompt changes |
| Gemma 4 on generated files, `make test-gemma-cross` (logits, chunks, threads, x86 against ARM64) | development host; GitHub runners (x86 natively and ARM64 under qemu; ARM64 natively) | pass; the 44 logits files of the x86 runner (AVX-512) equal the ARM64 runner's byte for byte (run 48006174234) |
| `--kv q8` with Gemma 4 (`make test-gemma-cross`) | development host, both engines | refused with the same line, exit status 2: Gemma 4's layers keep their own 32- or 16-bit cache |
| `--fast-native` on generated files, x86 (AVX-512 and `--kernel avx2`) against the ARM64 run-time build, `make test-gemma-cross` | development host | the same logits on all four files; before the fix of December 8 the x86 engine read a tied Q6_K embedding as 8-bit rows (`--fast-prompt`'s logits), so a file with one (`synth-gm-k2`) gave other logits than the ARM64 engine (the real files' embeddings are Q8_0 and Q4_K: not affected) |
| Prompt ids of 12 raw texts and 8 chat prompts against llama.cpp's tokenizer, E2B, E4B, 26B-A4B | Apple M5 Max, Linux arm64 container (E2B, E4B); Graviton4 m8g.4xlarge and Sapphire Rapids m7i.4xlarge (26B-A4B) | equal |
| 64 greedy tokens after 8 chat prompts against llama.cpp (flash attention off), E2B and E4B Q8_0 | Apple M5 Max, ARM64 exact build, 12 threads | equal on 6 of 8 for each; mean KL per prompt 1.5e-3 to 8.1e-3 (E2B), 1.1e-3 to 1.3e-2 (E4B); the others part at tokens 4 and 38 (E2B), 4 and 9 (E4B) |
| The same 8 prompts, 26B-A4B Q8_0 | Graviton4 m8g.4xlarge, ARM64 exact build; Sapphire Rapids m7i.4xlarge, x86; 16 threads | equal on 6 of 8 (Graviton4) and 8 of 8 (Sapphire Rapids); mean KL per prompt 3.2e-2 to 2.7e-1 and 7.5e-2 to 2.1e-1, top-1 agreement 0.89 to 0.97 |
| Exact mode, E2B, E4B, 26B-A4B: 642 prompt tokens and 16 written, chunks and one token at a time | GitHub runners (run 48164953115; E2B and E4B): x86 Intel Xeon 6975P-C (AMX, 4 vCPU) and ARM64 Neoverse-N2, 2 and 4 threads, the x86 engine and both ARM64 builds; AWS: m8g.4xlarge (exact and run-time builds, 4 and 16 threads; run-time build also `--fast`, which is its own), m7i.4xlarge (4 and 16 threads, twice: before and after the x86 attention change) | one md5 of the logits per file everywhere: E2B `2019da5d78e0842c`, E4B `d49b8b075d9707c5`, 26B-A4B `d7b31c5fd4df24b8` (the first 64 bits) |
| ARM64 run-time build, 26B-A4B prompt chunks on Graviton4 (il8mmla) | m8g.4xlarge | before the fix of December 8, a chunk's experts went through a kernel for one vector on stale inputs (il8mmla has no entry for plain rows): another md5 and a degenerate answer, with prompts read in chunks only. Fixed (`pf_q4_sel` counts Gemma's experts as Qwen's); `make test-gemma-cross` now runs the run-time build with `--kernel il8mmla` too, and fails without the fix |
| Gemma 4 E2B, E4B, 26B-A4B on generated files, `make test-gemma-cross` | development host; GitHub runners (x86 natively and ARM64 under qemu; ARM64 natively) | pass |
| Existing families after the change: `e2e.py compare` of the 391 Qwen3 cases and the 202 Qwen3.5 cases against recordings of main | development host (x86 default and Qwen3.5 builds; ARM64 exact and run-time builds under qemu) | byte-identical (x86: usage banners aside); the run-time build's status lines (kernel names) differ from the x86 recordings in the same 329 cases as main's own run-time build, and nowhere else |

## Qwen3-Next: real files

Unsloth's `Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf` (unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF at 6688872, 48,506,100,512 B, sha256 `f73551b55e3796526c37772c96227151fa11af328802b8f9865d635104e280fd`) and Qwen's (Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF at 4c8630c, 48,410,988,384 B, sha256 `d103b2733ec1012a52d01edda66b7e5c24ae50508c9f99f5297ea459ef3c061a`); llama.cpp b12855 (`9a278b0`) built on the same instance. Results: [MODELS.md](MODELS.md#qwen3-next-mixture-of-experts-gguf-arm-and-x86-engines).

| Check | Where | Result |
|---|---|---|
| Token ids of 12 raw texts (a small model with the file's tokenizer) and 8 chat prompts (the real file) against `llama-tokenize` | Graviton3 r7g.4xlarge, ARM64 dual build | equal |
| 48 greedy tokens after 8 chat prompts, exact mode, Unsloth's file | the same | equal on 7 of 8; the eighth parts after 12 characters at a near-tie |
| The first 4 prompts, Qwen's file (`ssm_in`, F16 shared-expert gate) | the same | equal on 3 of 4; the fourth parts after 54 characters |
| wikitext-2, 4 chunks of 512, `quality.py` | the same | same top token 97.8%, mean KL 0.0062 (fast) / 0.0033 (exact), perplexity 3.758 against 3.756; llama.cpp's own `--kl-divergence` agrees |
| Exact mode: 86 prompt tokens and 16 written, sha256 of logits and text | Graviton3 (dual build at 1, 7, 16 threads; exact build at 5, 16), AMD Zen 4 m7a.4xlarge (1, 7, 16), Sapphire Rapids r7i.4xlarge (5, 16; before and after the prompt-chunk change of `MOE_PMAX`); on the final commits Graviton3 (dual build at 5 and 16, exact build at 16) and AMD Zen 4 r7a.4xlarge (5, 16) | one hash, `b2f5369ceed078a1`; Qwen's file: one hash at 5 and 16 threads |
| Generated qwen3next files (`make test-moe-a64`: Q8_0 without the interval key, the `ssm_in` layout with Q4_K / Q6_K / BF16, 320 experts top-10; four refusals) against `scripts/gguf_ref.py`, threads, chunks | GitHub runners: x86-64 (AVX-512; exact, `--fast`, `--fast-native`) and ARM64 (exact, run-time and dual `--fast` builds), runs 48158273720, 48182148382, 48185451235 and 48188046236 (the last with fast mode's Q4_K experts as pool jobs) | pass; the 12 exact-mode results (logits and text, one-token prompts and chat prompts in chunks) equal on ARM64 and x86-64 |
| The server (`build/server/server`, x86 Qwen3.5 build) on Unsloth's file: one `/v1/chat/completions` request, "What is the capital of France?", 32 tokens at most | Sapphire Rapids r7i.4xlarge | it chose `--fast-prompt` by itself (AMX-INT8), was ready after 1 min 42 s and answered "The capital of France is Paris." (15 prompt tokens, 7 written, stop) |
| Every other model: base (main) against this branch on every generated file (`gen_synth_model.py` both architectures, `gen_gguf.py`, `gen_moe_gguf.py`'s qwen35moe files), two prompts, 1 and 3 threads, stdout, stderr, status and `--dump-all-logits` | the same runs: x86 default and Qwen3.5 builds; ARM64 exact, run-time and dual builds | byte-identical but for the refusal line of a file with more than 256 experts, whose limit is now 512 |

## gpt-oss: real files

`gpt-oss-20b-MXFP4.gguf` (ggml-org/gpt-oss-20b-GGUF at 41e8a94, 12,109,566,624 B, sha256 `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901`); llama.cpp b12855 built on the same machine; the system message's date fixed with `TIE_DATE=2026-12-08`. Results and how they were taken: [MODELS.md](MODELS.md#gpt-oss-gguf).

| Check | Where | Result |
|---|---|---|
| Prompt ids of 8 chat prompts (the file's template by jinja2, llama.cpp's tokenizer) and 4 raw texts | Apple M5 Max (Linux arm64 container); m7i.4xlarge | chat equal on 8 of 8; raw equal on 3 of 4 (the fourth holds the text `<\|start\|>`, which `--raw` reads as text) |
| 64 greedy tokens after the 8 chat prompts, logits at every position against llama.cpp's | the same | text equal on 5 of 8; top-1 agreement 592 of 629; KL mean 3.2e-2, median 6.0e-3 against flash attention off (3.4e-2 / 4.9e-3 against its default, flash attention on); llama.cpp's own flash attention on against off: 4.3e-2 / 5.4e-3 |
| Exact mode: 726 prompt tokens and 16 written, 4 and 16 threads, prompt in chunks and one token at a time | ARM64: m8g.4xlarge (exact and run-time builds); x86: m7i.4xlarge (AVX-512 VNNI kernels and `--kernel avx2`); at 2 and 4 threads on GitHub runners (run 48191325865): Neoverse-N2 (both ARM64 builds) and AMD EPYC 9V74 (Zen 4); on the tree with Gemma 4 E2B / E4B / 26B-A4B and Qwen3-Next, an Apple M5 Max (Linux arm64 container: both ARM64 builds; x86 engine under Rosetta 2, AVX2 kernels) at 4 and 16 threads | one md5 of the logits (`ca255f4897e95bc184049598898c36f7`) and one of the tokens (`c74c3faba93dde3a2b60f0c7bda9c67d`) over all 48 runs |
| gpt-oss on generated files, `make test-gptoss-cross` (logits, chunks, threads, x86 against ARM64), `make test-gptoss-a64`, `make test-gptoss-x86` | m8g.4xlarge (`test-gptoss-a64`), m7i.4xlarge (`test-gptoss-x86`); GitHub runners (runs 48186772239, 48189801895): Xeon 6975P-C (cross, natively and ARM64 under qemu; `test-gptoss-x86`), Neoverse-N2 (`test-gptoss-a64`); with Gemma 4 E2B / E4B / 26B-A4B and Qwen3-Next in the tree, an x86-64 Xeon with AVX-512 VNNI (cross, ARM64 under qemu, the run-time build also with `--kernel il8mmla`) and an Apple M5 Max (`test-gptoss-a64`, Linux arm64 container) | pass; the Go server tests pass too |
| Existing families after the change: `test-gemma-cross`, `test-gguf-x86 GGUF_A64=1`, `test-phi3-x86`, `test-spm-x86`, and the ARM64 equivalents | GitHub runners (runs 48186772239, 48189801895); with Gemma 4 E2B / E4B / 26B-A4B and Qwen3-Next in the tree, `test-gemma-cross`, `test-gguf-x86 GGUF_A64=1`, `test-cpu-line` and `moe_test.py` on the Qwen3.5 build on an x86-64 Xeon (ARM64 under qemu) and `test-gemma-a64`, `test-gguf-a64` and `test-moe-a64` on an Apple M5 Max (Linux arm64 container) | pass (two refusal tests updated for the template line that now names gpt-oss), but for `test-phi3-a64` on the Neoverse-N2 runner: its fast build parts from the reference at a near-tie on `synth-phi3.gguf` (KL 4.6e-5), the same on main's tree |

## Granite 4.0-H (Mamba-2): x86-64 against ARM64

IBM's files as `scripts/bench/pins.tsv` pins them: `granite-4.0-h-350m-Q8_0.gguf`, `granite-4.0-h-1b-Q8_0.gguf`, `granite-4.0-h-micro-Q8_0.gguf`, `granite-4.0-h-micro-Q4_K_M.gguf`. Each run: the prompt "Explain in two sentences why the sky is blue, then list three colors." through the file's chat template, 24 tokens written, `--exact`; hashed: the last logits (`--dump-logits`), the text, and the logits of every prompt position (`--dump-all-logits`, 16 threads). First 64 bits of the sha256:

| File | Last logits | Text | Every prompt position |
|---|---|---|---|
| 350m Q8_0 | `92df01a853142a6d` | `b79573271d908b54` | `40ef13d2b339aded` |
| 1b Q8_0 | `9ce2fb6e4af7f310` | `0160936553098dc6` | `4404d6bbee6c6cf0` |
| micro Q8_0 | `27912e0c6ec9f780` | `ba6c018a8e669995` | `d3036f47449affcb` |
| micro Q4_K_M | `681b7e62b7135d69` | `24f30ff505051dd2` | `1d40a7540ee5fe65` |

| Check | Where | Result |
|---|---|---|
| The four files at 1, 4, 8 and 16 threads, prompt in chunks | x86: m7i.4xlarge (Sapphire Rapids, AVX-512 and AMX), m7a.4xlarge (Zen 4, AVX-512); ARM64 exact build: c8g.4xlarge (350m, 1b), c7g.4xlarge (micro), Apple M5 VM (350m and micro last logits, the ARM change's own run) | the hashes above on every machine and thread count |
| 350m at 1, 2, 3 and 8 threads, chunks and one token at a time | development host (Xeon, AMX), x86 and the ARM64 exact build under qemu | the hashes above |
| Fast mode (`--fast`), the four files at 1, 8 and 16 threads | m7i.4xlarge, m7a.4xlarge | one hash per file at every thread count and on both machines (350m `57efec06c7054f6e`, 1b `9aa0724953ebed80`, micro Q8_0 `c9eeec0ad0aeab26`, micro Q4_K_M `32d0fce0ba84c4cf`); the same text as exact mode on 350m and micro; not compared with ARM64 fast mode |
| Generated files, `make test-granite-cross` (logits against `scripts/arch_ref.py`, threads, chunks, token and chat ids, refusals; x86 against both ARM64 builds) | development host (x86 natively, ARM64 under qemu) | pass; every exact binary gives the same bytes |

## Nemotron 3 Nano 4B (Mamba-2 hybrid): real file, x86-64 against ARM64

NVIDIA's `NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf` (`nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF` at ba223d1, 2,837,072,864 B, sha256 `be5d9a656a51922f24f1f09a759cebb694e1f5d9728bf0ef9f8c972c5a0b5ef2`, pinned in `scripts/bench/pins.tsv`); llama.cpp b12855 built on the same machine. Exact mode hashes as for Granite 4.0-H above (the prompt "Explain in two sentences why the sky is blue, then list three colors." through the file's template, 24 tokens written; first 64 bits of the sha256): last logits `19841fa9010bb574`, text `1f474cea477d1d6d`, logits of every prompt position `09663cc1ff0c3184`.

| Check | Where | Result |
|---|---|---|
| Exact mode at 1, 4 and 16 threads, prompt in chunks and one token at a time | ARM64: Apple M5 Max (Linux arm64 container; exact and run-time builds), m8g.4xlarge (Graviton4, run-time build); x86-64: m7i.4xlarge (Sapphire Rapids, AVX-512 / AMX); the M5's x86 engine under Rosetta 2 (AVX2 kernels) at 4 and 16 threads, one token at a time | the three hashes above on every run |
| Prompt ids of 10 chat prompts (the file's template by jinja2 with thinking off, `llama-tokenize`) | Apple M5 Max | equal on 10 of 10 (the BOS first) |
| 32 greedy tokens after the 10 prompts, logits of every prompt position against llama.cpp's (`tools/vs_llama.py`'s method, 16 threads, exact mode) | the same | text equal on 8 of 10 (each other one parts at a near tie: the first token of one, the fifth of the other); top-1 agreement 98.3%; KL mean 1.15e-3, max 1.72e-3 |
| Last-position logits of 3 chat prompts against `scripts/arch_ref.py` (float64, matmul inputs rounded to Q8_0) | the same | KL 7.1e-6, 3.4e-4, 4.9e-4; llama.cpp (16-bit KV) 4.7e-6, 1.2e-3, 6.9e-4; llama.cpp with a 32-bit KV cache 5.8e-6, 1.4e-3, 5.7e-4. Same top token on 2 of 3 (the third at a near tie, where llama.cpp agrees with the reference) |
| Generated files, `make test-nemotron-cross` (logits against `scripts/arch_ref.py` with Q5_0 / Q8_0 and Q4_K / Q6_K matrices, threads, chunks, token and chat ids with `pixtral` and `tekken`, refusals; x86 against both ARM64 builds) | x86-64 Xeon (AMX) with ARM64 under qemu | pass; every exact binary gives the same bytes |
| Existing families on the changed tree: `make test-granite-cross`, `test-gemma-cross`, `test-gptoss-cross`, `test-gguf-x86 GGUF_A64=1`, `test-moe-a64`, `test-cpu-line`, `test-fast-e2e-x86`, `test-fast-e2e-a64` | x86-64 Xeon (AMX) with ARM64 under qemu | pass |

The x86 engine under Rosetta 2 stops with a bus error on a prompt in chunks with any Mamba-2 model (Granite 4.0-H's generated files too, on main's tree): only its one-token-at-a-time runs above. On real x86-64 hardware the chunked runs give the hashes above.

## Decisions: `/v1/decide`, `logprobs`, `logit_bias`

| Check | Where | Result |
|---|---|---|
| Worker `score` and `logprobs` groups, Qwen3 and Qwen3.5 fixtures | development host | SCORED and LOGPROBS values within 2e-4 per token of ln softmax of the CLI's `--dump-all-logits` |
| `test-score-cross`: SCORED and LOGPROBS payloads, exact A64 against the x86 engine, Qwen3 and Qwen3.5 | development host | same bytes |
| `test-server`, `test-server-x86`: integration tests of `/v1/decide`, `logprobs` and `logit_bias` | development host | pass |
| Real Qwen3-0.6B Q8_0 through the server, fourteen prompts, x86 engine natively and fast A64 under qemu | development host | 11 of 14 as expected in both ([server/README.md](../server/README.md#decide-on-the-real-model)) |
| Real Qwen3-0.6B Q8_0, exact A64 against the x86 engine: one SCORE request (82 passes) and one GENERATE with `top_logprobs` | development host | same payload bytes |

## Structured output: `response_format`

| Check | Where | Result |
|---|---|---|
| `test-jgram`: x86 and ARM grammar code against `scripts/jgram_ref.py`, synthetic vocabulary, five seeds | development host (ARM under qemu) | every mask equal to the brute-force mask, 59 refused schemas with the reference's messages, the two binaries the same bytes |
| The same walks on Qwen3's vocabulary (151,936 tokens, `--vocab-from`) | development host | pass |
| Worker `grammar` group, x86 engine and ARM engine under qemu | development host | pass; the token ids of the two engines equal |
| `server/structured_test.go` with both engines | development host | pass |
| `bm_test.py server`: 23 structured requests and refusals, image against the Go front end | development host, ARM64 and x86 images under QEMU | pass |
| Invoice and claim extraction through the Go front end, Qwen3-0.6B Q8_0 (`test_structured.py`), 1, 2 and 4 threads | development host (x86, natively), Apple M (ARM64, Linux container) | every reply parses and passes the validator; the same bytes on both machines and at every thread count |
| The same with Qwen3-8B Q8_0, 4 and 12 threads | Apple M (ARM64, Linux container) | pass; every extracted value right in the greedy replies |
| CI `structured` jobs (runs 47972240269 and 47974941067): `test-jgram`, worker `grammar` group, Go tests, then extraction on Qwen3-0.6B and 1.7B Q8_0 at 1 and 4 threads | GitHub ubuntu-latest (x86-64) and ubuntu-24.04-arm | pass; `structured-compare`: the same reply hashes on x86-64 and arm64 for both models |
| `fuzz-jgram` (`scripts/fuzz_jgram.py`): per seed about 550 to 1,650 schemas, every limit at, below and past its value, the costliest shapes, random and mutated schemas; engine against the reference under time and memory limits; seeds 1 to 5 on x86, 1 to 3 on ARM64 | development host (x86 natively, ARM64 in a Linux container) | the same answers throughout, no hang or crash, slowest compile 7 ms, peak memory under 1 MiB |
| The same in CI on the Qwen3-0.6B vocabulary, then extraction and `structured-compare` (run 48129280408) | GitHub ubuntu-latest (x86-64) and ubuntu-24.04-arm | pass; costliest mask 6.0 ms (x86-64) and 7.5 ms (arm64), slowest compile 0.3 ms; the same reply hashes on both |
| `fuzz-jgram` against the grammar code of 0.6.1 | development host, both engines | compiles that do not end and crashes, in the cases the limits now refuse |
| `bm_test.py server` with two schemas past the limits, image against the Go front end | development host, ARM64 image under QEMU; CI run 48132450586, both images, before the two were added | pass; the same 400 `invalid_schema` and message from both |

## Kev decision models: POINT, `/v1/systemone`

| Check | Where | Result |
|---|---|---|
| Worker `point` group, Qwen3 and Qwen3.5 fixtures, both engines | development host | the LM head applied to every HIDDEN vector gives the CLI's logits within 1e-4 of the logit range (2e-8 to 5e-8 observed) |
| `test-point-cross`: HIDDEN payloads, exact A64 against the x86 engines | development host | same bytes |
| `test-server*`, `test-q35-server*`: unit and integration tests of `/v1/systemone` | development host | pass |
| `test-kev-export`: `--kev` output, and 21 hostile or malformed `head.pt` files | development host | equal to the export of the checkpoint merged beforehand; every hostile file refused, none executed |
| Float32 numpy reference of Kev-0.8B against the logits Kev's author recorded (110 questions) | development host | same top option in 110; logits within 0.056 |
| Real Kev-0.8B through `/v1/systemone`, exact x86 engine, all 764 questions of `transfer-v4` development | development host | same top option as Kev's recording in 753 (the other eleven are near ties); accuracy 0.652 on the 656 unmodified items against Kev's 0.648 ([server/README.md](../server/README.md#kev-08b-on-the-engines)) |
| Real Kev-0.8B, exact A64 under qemu against the x86 engine | development host | same HIDDEN bytes |
| Real Kev-4B through `/v1/systemone`, fast ARM engine, 12 threads, all 764 questions of `transfer-v4` | Graviton3 (c7g.4xlarge) | accuracy 0.840 on the 656 unmodified items against Kev's published 0.838 (0.823 on all 764); Brier score 0.224 against Kev's 0.242 (the difference is not explained); the same top option as a float32 reference on all 19 items sampled, logits within 0.20; median 2.6 s per request |
| Real Kev-4B through `/v1/systemone`, x86 engine, all 764 questions of `transfer-v4`, scored as on Graviton3 | c7a, c7i | accuracy 0.838 (c7a) and 0.837 (c7i) against Kev's published 0.838; median 4.7 s and 5.2 s per request |

## Embeddings and reranking: POINT, SCORE, `/v1/embeddings`, `/v1/rerank`

| Check | Where | Result |
|---|---|---|
| `go test`: `/v1/embeddings` (string, strings, token ids, base64, `dimensions`, inputs over several frames, 13 bad requests) and `/v1/rerank` (order, `top_n`, the card's prompt, frames, 10 bad requests) against a fake engine | development host | pass |
| `--embed` on a synthetic Qwen3 file: x86 engine at 1 and 2 threads, exact A64 under qemu at 1 and 3 threads | development host | same bytes across threads on each engine; cosine 0.9999999 between the engines |
| `/v1/embeddings` through the server on the same file, x86 engine and A64 under qemu: one input at a time against a batch | development host | same bytes |
| x86 SCORE and POINT with prompt runs through the batched prefill, against one token at a time: `/v1/embeddings` (3 inputs up to 400 tokens) and `/v1/decide` on a synthetic file | development host | same bytes, same token counts; 3.1x faster on the decide request |
| Qwen3-Reranker-0.6B, `.asmbin` Q8_0, 32 query/document pairs against Hugging Face transformers in float32 (the card's prompt) | Graviton4, Graviton3, c7i, c7a | score within 0.048 (mean 0.0054) on ARM, 0.046 (mean 0.0052) on x86; the same order of documents for all 8 queries; one document at a time = the batch; 8 and 16 threads the same bytes |
| The same pairs through llama.cpp b12855 `llama-server --reranking`, its own Q8_0 conversion | same | within 0.031 to 0.074 of the reference (mean 0.004 to 0.006); the same orders |
| Qwen3-Embedding-0.6B, 60 texts (13 languages besides English, code, instruction-prefixed queries, one-character inputs, emoji, odd whitespace) against Hugging Face transformers in float32, last-token pooling: the `.asmbin` Q8_0 export and Qwen's `Qwen3-Embedding-0.6B-Q8_0.gguf` and `-f16.gguf` | Graviton4, Graviton3, c7i, c7a | cosine 0.9985 at least, mean 0.9993, on each file and machine (the f16 file gives the export's vectors); one input at a time = the batch; 1 thread = all threads; the CLI's `--embed` = the server; `dimensions` 256 = the reference cut and normalised; token counts = the tokenizer's |
| The same texts through llama.cpp b12855 `llama-embedding` on Qwen's Q8_0 file | same | cosine 0.9986 at least, mean 0.9993 |
| The `.asmbin` export of each checkpoint at the pinned revision | Graviton4, Graviton3, c7i, c7a | the same sha256 on every machine (the pin files of the release rows) |
| x86 suites on main ac05032 with these commits: `test-worker-x86`, `test-server-x86`, `test-slots-x86`, `test-gguf-x86`, `test-long-prompt-x86`, end-to-end against recorded output | c7i | pass |

## Server under load

Graviton3, Qwen3-0.6B Q8_0, `server/cmd/loadgen` on CPUs of its own, 64-token answers (`scripts/load/`).

One engine, c7g.2xlarge, server and engine on 4 CPUs (3 engine threads):

| Check | Result |
|---|---|
| Cold start to `/readyz` | 0.2 s; first request 0.20 s |
| Chat, stream and decide at 1 to 64 clients, queue 4 (the default) | about 77 tok/s at every level; requests over the queue get 503 `queue_full` with `Retry-After` at once; `/readyz` p99 under 3 ms throughout |
| Streaming, time to first token | 140 ms at 1 client |
| Client hangs up mid-stream, 20 rounds | none failed; the next request served in 196 ms |
| A client that stops reading a long stream | the next client is served while it holds its connection |
| Engine killed with `kill -9` at 4 clients | about 2 s of 503s (and one 500), then served again; restart counted |
| Soak, mixed chat, stream and decide, 8 clients, 15 minutes | 1,513 answered; server RSS 13.0 to 13.6 MB, engine 647 to 648 MB, thread count flat |
| Queue of 64 instead of 4 | the same throughput; waits of up to 38 s at 64 clients |

Several engines behind one server (`WORKERS`), c7g.4xlarge, server and engines on 12 CPUs, loadgen on the other 4:

| Engines x threads | 1 client | At full load |
|---|---|---|
| 1 x 12 | 173 tok/s, p50 266 ms | the same |
| 2 x 6 | 126 tok/s, 366 ms | 206 tok/s, 446 ms (2 clients) |
| 3 x 4 | 93 tok/s, 494 ms | 222 tok/s, 619 ms (3 clients) |
| 4 x 3 | 74 tok/s, 618 ms | 228 tok/s, 806 ms (4 clients) |
| 12 x 1 | 30 tok/s, 1,523 ms | 244 tok/s, 2,226 ms (12 clients) |

- Up to 41% more in total, each request two to six times as long: decode is bound by memory bandwidth, so the engines share it rather than add to it.
- One idle CPU per engine costs 10 to 30% of the total (2 x 5: 199 tok/s; 3 x 3: 197; 4 x 2: 183; 6 x 1: 163 against 6 x 2: 229), so each engine runs one thread per CPU of its share.
- At twice as many clients as engines the total holds and the extra requests wait in the queue.

## Bare-metal image

Full tables in [BAREMETAL.md](BAREMETAL.md#verified-on-hardware).

| Check | Where | Result |
|---|---|---|
| Boot with no operating system: UEFI load of the model, console, cores by PSCI, ENA, DHCP, HTTP | c7g.xlarge, c7g.16xlarge | 4 cores / 3 engine threads; 64 cores / 32 engine threads |
| `scripts/baremetal/5-http-test.sh`: `/healthz`, `/v1/models` with and without the token, chat completion byte for byte equal to the Linux binary's answer, streamed completion | c7g.xlarge, c7g.16xlarge | pass |
| Real weights on the image: Qwen3-0.6B Q8_0 (`.asmbin` and stock GGUF), Q4_K, and stock `Qwen3-1.7B-Q4_K_M.gguf` | c7g.xlarge | the Linux binary's answer on each |
| Cold start against Linux; stop and reboot requests | c7g.xlarge, c7g.16xlarge | [BAREMETAL.md](BAREMETAL.md#cold-start-against-linux) |
| Google Cloud: gVNIC in GQI-QPL and DQO-RDA, HTTP through an IAP tunnel, real Qwen3-0.6B Q8_0, soak, stop request | c4a-standard-4 | the Linux binary's answer; 300 of 300 soak requests; stop seen |
| Azure: Hyper-V, VMBus, netvsc, real Qwen3-0.6B Q8_0, stop and restart requests | Standard_D2pls_v5 | the Linux binary's answer; stop and restart seen |
| QEMU: console and HTTP against the Linux binary, Qwen3 Q8 / Q4 and Qwen3.5 synthetic models, 1 and 4 cores, EL1 and EL2; ENA, gVNIC and Hyper-V code against device models | development host | pass ([BAREMETAL.md](BAREMETAL.md#verified-under-qemu)) |
| Linux binaries with the bare-metal sources in the tree | development host | identical to a build without them |

## Batched decode, prompt chunks, paired attention

| Check | Where | Result |
|---|---|---|
| `test-e2e-a64` (390 cases) and `test-fast-e2e-a64` with prompts read in chunks and paired attention | development host | byte-identical with the x86 recordings; fast mode 0 failures |
| `test-batch-a64`: `--batch B` against single runs of each sequence, B = 2 to 16, 1 to 4 threads, six synthetic models; chunked prompts against `--no-batch-prompt` | development host | the same tokens, up to where a single run stops at end of text (the batch keeps going) |
| The same comparison on real Qwen3-0.6B Q8_0 (GGUF and `.asmbin`), B = 4 to 9, 1 to 3 threads | development host | the same tokens |
| Prompt speed, decode speed with 512 to 3,000 tokens of context, batched decode against llama.cpp | Graviton3 (c7g.4xlarge) | [BENCHMARKS.md](BENCHMARKS.md#graviton3-several-sequences-long-contexts-and-prompts) |
| x86 paired attention: `e2e.py compare` of the AVX2/FMA build (390 cases) and the Qwen3.5 build (190 cases) against the recordings made before the change | development host | every model case byte-identical (only the usage banner cases differ: the recordings hold the AArch64 banner) |
| x86 paired attention, AVX1 build: 390 cases against the AVX1 build without it; `isa-check AVX1=1` | development host | byte-identical; no instruction outside AVX1 |
| x86 paired attention: SSE2 bare-metal kernel | development host | the same bytes as before the change (the SSE2 build keeps the per-head calls) |
| x86 paired attention: `test-worker-x86`, `test-threads-x86` (160 checks), `test-server-x86`, `test-q35-worker-x86` | development host | pass |
| Attention in chunks of 512 positions, x86: 390 e2e and 190 Qwen3.5 cases against the recordings; final logits of a 1,501-token prompt at 1 and 2 threads and with `--no-batch` | development host | every model case byte-identical (usage banner cases aside); the logits byte-identical to each other |
| Attention in chunks, the same 1,501-token logits on the ARM exact build against the x86 engine, at 1, 4, 8 and 12 threads and with `--no-batch-prompt` | Apple silicon Mac (Linux arm64 container) | byte-identical |
| Attention in chunks, x86 final logits of a 1,440-token prompt at 1, 4 and 16 threads and batched or not | c7a.4xlarge, c7i.4xlarge | byte-identical, and the same on both machines |
| x86 KV layout (prefetch through the block table, one KV mapping per block table on Linux, paired heads in prompt chunks): `e2e.py compare` of the AVX2/FMA build (390 cases) and the Qwen3.5 build (190 cases) against recordings of the build before; Qwen3-0.6B Q8_0, 32 tokens after prompts of 274, 718, 1,937, 2,130, 3,746, 3,983 and 4,096 tokens against the build before (all at 2 threads with prompt chunks; 274, 718, 1,937 and 2,130 also at 1 thread and with `--no-batch`, 4,096 at 1 thread and with `--no-batch` at 2) | development host | every model case byte-identical (usage banner cases aside); the same tokens |
| x86 KV layout: `test-slots-x86` with Qwen3-0.6B, `test-worker-x86`, `test-threads-x86`, `test-server-x86`, `test-gguf-x86`; the AVX1, FAST_Q8=0, SSE2, Qwen3.5 and 4-session builds | development host | pass; all build (bare-metal kernels built, not booted) |
| x86 attention on AVX-512: text and logits of 32 tokens after a 2,300-token prompt (Mistral-7B: 400) against the build before, Qwen3-0.6B, Qwen3-1.7B Q4_K_M, SmolLM2-1.7B, Phi-4-mini, Qwen2.5-0.5B, Mistral-7B Q4_K_M, `--exact`, `--fast-prompt`, `--fast` (on the main before the AMX prompt kernels also `--fast --kv f32` and `--exact --kv f16`), 16 threads and for the first and third also 1; SmolLM2 after 6,500 tokens | c7i.4xlarge, c7a.4xlarge | byte-identical |
| x86 attention on AVX-512: hashes of those models (Qwen3.5-2B too) after 2,300 tokens in `--exact`, `--fast`, `--fast-prompt` with each `--kv`, 1 and 16 threads, SmolLM2 `--fast-prompt --no-batch` | c7i.4xlarge, c7a.4xlarge, c8g.4xlarge | identical on the three machines |
| x86 attention on AVX-512: `test-arch-parity`, `test-fast-prompt-x86`, `test-fast-e2e-x86`, `test-slots-x86`, `test-worker-x86`, `test-threads-x86`, `test-long-prompt-x86`, `test-phi3-x86`, `test-server-x86`; the AVX1, SSE2, Qwen3.5, FAST_Q8=0, `os` and `os-qwen35` builds | development host (2 vCPUs, AVX-512) | pass; all build |
| Kernel choice with and without the `il8mmla` preference, through the `--midr` hook (`test-rt-sel-a64`) | development host | the table's kernel with `--no-batch-prompt`; `il8mmla` in place of `il16sdot` by default where i8mm is there |

## Speculative decoding

Greedy generation with a draft model must give the target's own tokens: every check runs the target alone (GENERATE, temperature 0) and the target checking a draft's tokens (SPEC steps, `aarch64/tests/spec_test.py`) and compares token ids and stop reasons ([aarch64/DESIGN.md](../aarch64/DESIGN.md#speculative-decoding-spec-frames)).

| Check | Where | Result |
|---|---|---|
| `test-spec-a64`, `test-spec-x86`: synthetic Q8_0 (v1, v2), Q4_0, Q4_K and mixed files, `--exact` and `--fast`, the target as its own draft (every draft kept), every third draft changed, another model of the vocabulary as draft (none kept), p_min 0.5; ARM also the Qwen3.5 fixtures (DeltaNet state ring) | GitHub runners (x86 with AVX-512 VNNI, arm64 Neoverse N2), development host, Apple silicon Mac (Linux arm64 container) | the same tokens and stops in every case |
| The same tests forced wrong: Q4_K verify passes left on q4kb in `--fast` | development host (ARM under qemu) | caught (mismatch) |
| Real files, 3 chat / extraction prompts, 64 tokens: Qwen3-1.7B Q8_0 with Qwen3-0.6B Q8_0 as draft at 1, 2, 4 and 16 threads; Qwen3-8B Q4_K_M with Qwen3-0.6B at 4 and 16 threads and with `--fast`; Qwen3.5-2B Q8_0 with Qwen3.5-0.8B Q8_0 at 1 and 4 threads (ARM: verify passes and the state ring; the x86 Qwen3.5 build generates alone) | GitHub runners, x86 and arm64 (run 47969747158) | the same tokens as the target alone everywhere; the token ids hash the same on both architectures and at every thread count (1.7B `ac19323d...`, 8B `6211e101...`, 3.5-2B `eda367a1...`) |
| Qwen3-8B Q4_K_M with Qwen3-0.6B, 6 prompts, 64 tokens, `--exact` and `--fast` | Apple silicon Mac (Linux arm64 container) | the same tokens |
| Qwen3.5-2B Q8_0 with Qwen3.5-0.8B, 6 prompts, 96 tokens | Apple silicon Mac (Linux arm64 container) | the same tokens |
| Real files, 2 prompts, 48 tokens, k 4 (k 3 for Qwen3.6): Qwen3-8B Q4_K_M with Qwen3-0.6B Q8_0 at 1, 2, 4 and 16 threads and with `--fast` at 16; Qwen3-14B Q4_K_M at 16 threads; Qwen3.6-35B-A3B UD-Q4_K_M with Qwen3.5-0.8B Q8_0 at 4 and 16 threads (ARM only) | Graviton4 m8g.4xlarge and Xeon 8488C c7i.4xlarge, 16 vCPUs (December 7) | the same tokens as the target alone everywhere; the token ids hash the same on both architectures and at every thread count (8B `d1e74527...`, `--fast` included; 14B `e4e11311...`; 3.6 `0f5eefdb...`) |
| Speed runs on the same instances, 6 prompts, 128 tokens, 3 runs each: 8B and 14B Q4_K_M and 8B Q8_0 at k 2 to 8, with and without p_min 0.6, measured k, Qwen3-1.7B as draft; Qwen3.6 at k 3 and 4 (ARM) ([BENCHMARKS.md](BENCHMARKS.md#speculative-decoding-december-2026)) | Graviton4, Xeon 8488C | the same tokens in every run |
| Server: greedy answers and usage with a draft (k 1, 4, 15, and 8 with p_min 0.6) against the server without one; sampling requests (`server/spec_test.go`) | GitHub runners, development host | the same text, usage and finish reason |

## Worker slots

| Check | Where | Result |
|---|---|---|
| `test-slots-a64`: requests sent to 3 to 16 slots, together and staggered, against the same requests one at a time on a worker without slots (greedy, seeded sampling, LOGPROBS, a bias, max_tokens 0, a stop at end of text; three synthetic models with GQA ratios 2 and 3 and head dim 128); CANCEL of one slot during its prompt and while it generates; busy slot, slot out of range, SCORE while slots run; EOF with slots running; Q4 and Qwen3.5 models report one slot; SCORE and POINT in slots beside two generating slots, staggered with GENERATEs and several at once, against the same requests on a worker without slots (prefixes read in chunks, prefixes past position 512, no prefix, a first group without tokens of its own, candidates of one and several tokens, marks one and many tokens apart; three synthetic models), CANCEL of a SCORE during its prefix and between candidates and of a POINT between marks, a SCORE, POINT or GENERATE for a slot running a SCORE, EOF during a SCORE; 300 fuzzed frames for random slots | development host (qemu) | the same TOKEN and LOGPROBS bytes, stop reasons and counts; the same SCORED and HIDDEN bytes and DONE counts; every error as specified |
| Go server, `TestIntegrationSlots`: six chat requests at once through four slots against each alone; a SCORE while slots generate | development host (qemu) | the same answers and usage; the SCORE gives the scores it gives alone |
| Go server, `TestIntegrationDecideInSlot` (ARM engine, READY feature bit 0): a SCORE, a POINT and a `/v1/decide` request through the pool while two 300-token requests run on four slots | development host (qemu) | the same scores, vectors and decisions as alone, answered while the long requests still run |
| Server under load with `SLOTS` 1 to 16 and `WORKERS=4` (`scripts/load/slots.sh`) | Graviton3 (c7g.4xlarge, 12 CPUs for the server) | [server/README.md](../server/README.md#slots) |
| `test-slots-x86`: the checks of `test-slots-a64` against the x86 engine (default build), SCORE and POINT in slots beside generating ones included, and: prompts and replies past position 512 (attention in chunks) on a synthetic model with GQA ratio 1, 16 requests on 16 slots, requests joining while others read long prompts, a request that fills the context; SCORE and POINT on slots 1 and 2 against a worker without slots, CANCEL of a SCORE on its own slot; 300 fuzzed frames for random slots; Qwen3-0.6B Q8_0, 10 requests through 4 slots, joining as others generate | development host (2 vCPUs, AVX2) | the same TOKEN and LOGPROBS bytes, stop reasons and counts; every error as specified; exit 0 or 5 under the fuzz, and a DONE for every running request at EOF |
| x86 AVX1, FAST_Q8=0 and Qwen3.5 builds, and a Q4 model on the default build, with `--slots 4` | development host | READY reports one slot, slot 1 is refused (error 1), slot 0 runs |
| Go server, `TestIntegrationSlots` with the x86 engine (`test-server-x86`) | development host | passes (it was skipped while the x86 engine reported one slot) |
| x86 per-row work on the pool and one attention job for all rows of a decode batch: `test-slots-x86` with Qwen3-0.6B, `test-worker-x86`, `test-threads-x86`, `test-server-x86`, `test-gguf-x86 GGUF_IMAGE=1`; `e2e.py compare` against recordings of the previous build (390 Qwen3 cases, 190 Qwen3.5 cases); 16 tokens after a 561-token prompt on the AVX2 and AVX1 builds and after a short prompt on the FAST_Q8=0 build against the same builds before; `make os`, `SSE2=1 os`, `AVX1=1 os`, `CHAT_SESSIONS=4 os`, `MODEL_ARCH=qwen35 os` | development host (2 vCPUs, AVX2) | pass; the same bytes everywhere except the usage-banner cases, which the recordings hold in their AArch64 form |

## Build your own model (`scripts/tie`)

The release path through `scripts/tie build`, dry run of `release.yml` on a branch (run 47968874884, December 2026; every row of `DIST_ROWS` in every form, `compare_ref` main), against each artifact built by main's `build-push.sh` and `raw-image.sh` on the same runner:

| Artifact | Same bytes | Differs |
|---|---|---|
| server images, 11 rows, amd64 and arm64 | `/asm-llm`, `/model/model.asmbin` (and the Kev head, the fetch row's CA file), every licence file | `/server` (serves `GET /v1/build`), `/licenses/BUILD.JSON` added; labels `build.manifest.sha256` added, `revision` and `created` (other commit) |
| eval images, Qwen3-0.6B and 1.7B | everything else | `/licenses/BUILD.JSON` added |
| raw images, Qwen3-0.6B and 1.7B, arm64 and amd64 | `BOOTAA64.EFI` / `BOOTX64.EFI`, `MODEL.BIN`, `LLM.CFG`, every licence file | `\LICENSES\BUILD.JSON` added |

- In each image job (amd64) the reference answer recorded by `scripts/tie build` was run again with the engine and model of the tie-built image and of main's image: the same generated token ids, logits md5, stdout and chat text (`scripts/tie verify --image --rerun`).
- Each smoke job built its architecture's server image natively, passed `smoke.sh` as a release does, then with `TIE_EXACT=1` served the manifest it was built with and answered the chat reference byte for byte (`scripts/tie verify --url`).
- `dry-report`: for every row the reference answers recorded on amd64 (image jobs) and on arm64 and amd64 (smoke jobs) are the same bytes.

A model of a user's own, on an Apple M-series Mac (Docker Desktop, arm64): a LoRA fine-tune of Qwen3-0.6B (60 steps on 256 rows of `tatsu-lab/alpaca`, one added control token `<|tie_ok|>`, the embedding grown from 151,936 to 152,000 rows, a chat template with a comment prepended as fine-tuning tools write them), merged, converted with llama.cpp b12855 to BF16 and quantized to Q4_K_M:

- `scripts/tie check`: the added token listed; the template found to render as Qwen's in all 78 cases and replaced (sha256 `a62c632e...` to Qwen's `57f1fd00...`).
- `scripts/tie build` with `--eval`: both images for amd64 and arm64; model file sha256 `f7b386f6...` (input `285f5ebc...`); reference answer `<|tie_ok|> Hello! I'm glad to hear ...`.
- Served on arm64 with `TIE_EXACT=1`: `GET /v1/build` equals the manifest and the chat answer equals the reference; `scripts/tie verify --image --rerun` on arm64: model and engine hashes, label, and the reference re-run byte for byte.
- `scripts/tie_fidelity.py` against the merged checkpoint in float32: top-1 0.828, mean KL 0.114 over 708 positions (bound for Q4_K_M: 0.80 and 0.30); the engine's tokenizer gives Hugging Face's ids on the three texts.

The steps of the website's [Bring your own model](https://trustedinference.ai/models/build-your-own/) page as written, on the same Mac, from a clone of v0.6.1 and llama.cpp b12855: a 40-step LoRA of Qwen3-0.6B on eight examples (one added control token, the embedding grown to 152,000 rows, a comment prepended to the template), merged with the base grown to the adapter's vocabulary, converted to BF16 and quantized to Q4_K_M; `tie check` (template replaced as equivalent in all 78 cases); `tie build` (server images for amd64 and arm64); the arm64 image loaded with `docker load` and served with `API_KEY` and `TIE_EXACT=1`: `tie verify --url`, `--image --rerun` and `--model` all pass, `GET /v1/build` without the token answers 401; `tie_fidelity.py`: top-1 0.843, mean KL 0.204 over 708 positions.

`make test-tie`: [TESTING.md](TESTING.md#gguf-targets).

## Not tested

Deployment and platforms:

- The ECS deployment in `deploy/aws/`: never applied to an AWS account.
- Real pre-AVX2 x86 hardware: the CPU check ran under qemu only.
- The amd64 image under x86 emulation on Apple silicon: with Docker Desktop the engine dies with SIGSEGV there. It runs on real x86.
- Assemblers other than GNU binutils 2.41 and 2.42 and clang 18 for A64, nasm 2.16 for x86, and the Debian bookworm packages the Dockerfile installs.
- The release workflow (`release.yml`) end to end: no tag has been pushed.
- `scripts/tie build --ami`, `--push` to a registry other than one on the runner, and `--raw` for a model of a user's own (the raw path was run for release rows only); booting a raw image built through `scripts/tie` (its boot file, model and `LLM.CFG` are byte-identical to the previous path's); a user build signed with a user's key.

Long contexts and the 8-bit KV cache:

- `--kv q8` on Graviton2, 3 and 5, Apple silicon, AMD CPUs and x86 CPUs without AVX-512 VNNI with real files (the AVX2-only path was checked against ARM on the generated models); in the bare-metal image and the server under load. Gemma 4, gpt-oss, Qwen3.5, Qwen3.6 and Qwen3-Next refuse it.
- Accuracy of the 8-bit cache past 22,000 bytes of prompt, and on tasks rather than single-token KL; the needles at 64k and 128k are one run each.
- YaRN on any file but Unsloth's Qwen3-8B-128K (run to 126,000 tokens) and the generated one; other GGUF rope scaling types are refused.
- Lowering the context to what memory holds: checked with cgroup limits given through `--cgroup-root` (both engines, the same numbers) and on machines with memory to spare; not on a machine running short of memory, nor with nested cgroups (only the mount root's files are read). Gemma 4 is not lowered (its KV store keeps windows).
- The bare-metal image with a real request of more than 256 KiB of chat text that fits the context (the tests send 800 kB that the small test models refuse as too long).
- Long-sequence attention beyond the 8-bit int8 dot products (a flash-attention style rework of the 32- and 16-bit paths is not done).

Structured output:

- Families other than Qwen3: the grammar works on any vocabulary the engine loads, but only Qwen3's was walked and only Qwen3 models generated with it. Mistral's control tokens (`[INST]`) are not "<|...|>" tokens and would be allowed as text inside a string.
- The x86 engine under Rosetta (Docker Desktop on Apple silicon): it does not run there at all, with or without a schema.
- Schemas from real deployments beyond the two extraction schemas of the tests and the synthetic corpus; how often a model's quality suffers from being held to a schema (Qwen3-0.6B files a burst pipe under "fire": valid, wrong).

Server:

- Several engines (`WORKERS`) on anything but Graviton3 with Qwen3-0.6B; with Qwen3.5 models; the memory cap with a model close to the machine's memory.
- Load on x86 hardware, with Qwen3.5, Q4 or GGUF models other than Qwen3-0.6B Q8_0, through TLS, behind a load balancer.
- `/v1/decide`: how good or how well calibrated its answers are beyond the fourteen prompts; real Qwen3.5 weights.
- `/v1/systemone`: Kev-0.8B on hardware; states longer than the suite's (380 tokens) and anything near Kev's 8,192; requests with several questions on real weights beyond one example; Kev's other suites, test split and calibration error; Kev's SDK client; Kev-9B and larger.
- The Go front end's multi-message rendering for Qwen3.5 (system messages, earlier assistant turns) against the Hugging Face chat template; only a single user message is compared with the CLI.

Engines:

- Qwen3-Next through the server on ARM64, and more than one request; Qwen3-Coder-Next; the Thinking model (refused); llama.cpp on a 64 GiB x86 machine (did not fit beside TIE's run).
- The native suites (`test-a64-native`) on hardware since the loader and the pre-tokenizer; they need a golden tarball made with this tree (`make golden-pack` on x86).
- The Linux binary with the loader: start-up time, resident size and NUMA placement on Graviton5.
- The x86 engine with the pre-tokenizer on real weights; `verify_qwen35_real.sh` with the pre-tokenizer as default.
- Format version 4 files with real weights; real Q3_K, Q2_K and F16 GGUF files.
- Qwen3-8B to 32B, Llama-3.1-8B and Qwen2.5-7B files through the server; Qwen3-32B on x86; 4-bit files of these models; contexts past 2,048; Qwen2.5-14B. Why Llama-3.1-8B sits further from llama.cpp (mean KL 0.011) than the Qwen files ([above](#qwen3-8b-to-32b-llama-31-8b-qwen25-7b-real-files)).
- cgroup v1 hosts, and machines with more than two NUMA nodes: tests with fake directory trees only.
- The actual page placement of the NUMA copy (Q8 or Q4): only the `set_mempolicy` calls were observed.
- Kernel choice above 32 threads with the shipped table: the automatic choice was confirmed at up to 32 threads; 64 threads rest on the forced-kernel sweeps. The Q4 Graviton5 threshold (`q4il` up to 8 threads) has run under qemu only, and forced Q4 kernels were measured at 1, 8 and 32 threads, nothing between.
- 4 KiB pages for the interleaved kernels with the NUMA placement on: measured on Graviton5 by turning THP off for the system; the engine's own rule (no `madvise`) is checked under qemu (`-strace`) only, and has not run on a two-node machine of another chip.
- Batched decode, chunked prompts and paired attention on Graviton2, 4 and 5, Apple M5 and with Qwen3-1.7B and 4B: measured on Graviton3 with Qwen3-0.6B only. Decode with `il8mmla` in place of `il16sdot` rests on the kernel sweeps in [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Run-time kernel selection".
- x86 paired attention on x86 hardware other than the development host's 2-CPU Xeon and a c7a.4xlarge (EPYC 9R14: the same tokens before and after at every point of the context benchmark); Intel servers; the x86 bare-metal kernels with it (built, not booted).
- Worker slots on real weights under load other than Qwen3-0.6B on Graviton3 (12 CPUs); Graviton4 and 5, Apple; the slots' memory use near the context limit with many slots busy; `/v1/decide` and `/v1/systemone` traffic mixed with chat under slots (SCORE and POINT in a slot beside chat requests ran with synthetic models under qemu only, not on ARM hardware or real weights).
- More than 64 CPUs in one process (the pool caps at 64 threads; the affinity buffer holds 8192 CPUs).
- x86 hardware with Q4 weights: the x86 engine's Q4 kernels ran on the development host only.
- Q4 weights for Qwen3.5 from the exporter (it refuses them; Q4_K Qwen3.5 GGUF files load).
- Qwen3.5: the bare-metal Qwen3.5 kernel of upstream (builds, not booted); Qwen3.5-4B as a chat model and Qwen3.5-9B; sampling with `--temp` on real weights; `verify_export_qwen35.py`, upstream's `ref_numpy.py` and `verify_qwen35.py`; the RSS test and the pool stress driver with DeltaNet jobs; a kernel table tuned for Qwen3.5.
- NaN / Inf inputs to the four Qwen3.5 math kernels, and overflow inside `conv4_step_avx2` and `deltanet_head_avx2`: their golden vectors are finite, because inf - inf gives a default NaN whose sign differs between x86 and A64 ([aarch64/DESIGN.md](../aarch64/DESIGN.md), "Exactness notes").
- Granite 4.0-H (Mamba-2): speculative decoding, the worker's SCORE and POINT, slots and the server on these files (ARM64: the state copies are in place, not run; x86-64: one sequence, SPEC refused); `--kv q8`; contexts past a few hundred tokens; Graviton2 and 5, Apple hardware other than the M5 VM, AVX2-only x86; granite-4.0-h-1b against llama.cpp's logits; x86-64 fast mode against ARM64 fast mode on the real files. Granite 4.1 and 4.2: the real files on the x86-64 engine (only the generated files of `make test-granite-cross` ran: pre-tokenizers, templates, an untied head); the 8B and 30B files; the server's rendering of template kinds 14 to 16 against a live engine.
- Nemotron 3 Nano 4B: the server, slots, batched decode, speculative decoding and the worker's SCORE and POINT on it; `--kv q8`; contexts past the 505-token benchmark prompt; AMD and AVX2-only x86 hardware (the AVX2 kernels ran under Rosetta 2 only, one token at a time); fast mode compared across architectures; the 30B-A3B (refused). The x86 engine's prompt chunks with any Mamba-2 model under Rosetta 2 (a bus error).

Bare-metal image (the full list is in [BAREMETAL.md](BAREMETAL.md#not-tested-and-limits)):

- Graviton generations other than Graviton3; `.metal` types.
- Azure beyond Standard_D2pls_v5; Google Cloud beyond c4a-standard-4 through an IAP tunnel.
- Sustained load and many clients; packet loss.
- Real Q4_0 and Qwen3.5 weights (synthetic models under QEMU only).

Benchmarks and quality:

- Repeatability across days and across instances of the same type: each table in [BENCHMARKS.md](BENCHMARKS.md) is one instance per type.
- Graviton5 against llama.cpp with interleaved memory: not measured at one thread, nor for Qwen3.5-2B, nor with the Q4 kernel table as shipped.
- The quality comparison with llama.cpp on any machine but Graviton3, and on Qwen3-4B.
- Graviton5 at two threads: forcing `il16sdot` measured 81.9 tok/s while the automatic choice (also `il16sdot`) measured 88.8; not explained beyond run-to-run variation.

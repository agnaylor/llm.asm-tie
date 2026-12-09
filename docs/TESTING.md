# Testing

The tests compare the engines with each other: ARM exact mode against the x86 engine byte for byte, and ARM fast mode against exact mode. Comparisons against Python and PyTorch references are upstream's and are documented upstream.

Needed: `python3` and `numpy`; Go for the front-end tests; on x86-64, `aarch64-linux-gnu-` binutils and `qemu-aarch64` for the A64 targets (see [USAGE.md](USAGE.md#requirements)).

What has been run on which hardware: [VERIFICATION.md](VERIFICATION.md).

## A64 targets

Run as `make <target>`. On x86-64 they run the A64 binaries under `qemu-aarch64` and record the x86 references first.

| Target | Covers |
|---|---|
| `test-kernels-a64` | exact mode kernels, byte comparison with the x86 engine |
| `test-e2e-a64` | exact mode, whole binary, byte comparison with the x86 engine |
| `test-fast-a64` | fast kernels against the exact one |
| `test-rt-a64` | every selectable kernel and the startup table |
| `test-cpu-line` | the startup line of both engines ([USAGE.md](USAGE.md#the-cpu-line)) against one grammar: the table's chips, unknown ones and the i8mm fallback through `--midr` (and `qemu-aarch64 -cpu neoverse-n1`), the exact build, x86 maker, model and features against `/proc/cpuinfo`, `--kernel avx2` / `vnni` (and `vnni` on a CPU without it, under `qemu-x86_64 -cpu Haswell-noTSX`), `--cpu-info`, the line's kernels on the statistics line |
| `test-tie-chip` | `scripts/tie chip` and `tie chip --bench` on a small GGUF file: the x86 engine natively, the ARM64 one under `A64_RUN` |
| `test-numa-a64` | the NUMA placement of the weights |
| `test-rss-a64` | one copy of the weights in memory, whatever the kernel |
| `test-cpus-a64` | the usable-CPU rule and quota parsing |
| `test-tune-a64` | the tunable build's configurations (see [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Tunable build") |
| `test-repack-e2e-a64` | the interleaved repack on the e2e matrix (see [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Interleaved repack") |
| `test-tp-stress-a64-all` | the thread pool |
| `test-worker-a64` | the worker protocol, with the scoring requests (`SCORE`, log-probabilities and logit bias of `GENERATE`) against the CLI's logits |
| `test-batch-a64` | batched decode (`--batch B`) against single runs of each sequence, and prompts read in chunks against one token at a time (fast build) |
| `test-slots-a64` | worker slots (`--slots N`): requests sent side by side, together and staggered, against the same requests one at a time (TOKEN and LOGPROBS bytes, stop, counts); SCORE and POINT in slots beside generating ones against the same requests on a worker without slots (SCORED and HIDDEN bytes, DONE counts); CANCEL of one slot during its prompt, while it generates and during a SCORE or POINT; busy slot, slot out of range, EOF; one slot for Q4 and Qwen3.5 models; the fast build with `il8mmla`, and `--exact` and `--fast` with the default kernel |
| `test-slots-x86` | the same against the x86 engine (default build), with prompts and replies past 512 positions, 16 slots at once, joins while others read long prompts, SCORE and POINT on a slot other than 0, a fuzz pass of frames for random slots; `REAL_MODEL=` adds a real Qwen3 model |
| `test-server` | the HTTP front end with the A64 engine |
| `test-jgram-a64` | structured output: the ARM grammar code (`aarch64/jgram.s`) against the reference model, as `test-jgram-x86` |
| `fuzz-jgram-a64` | the ARM grammar code fuzzed against the reference model, as `fuzz-jgram-x86` |
| `check-a64-clang` | every A64 source assembles with clang |
| `test-bigfile` | a model file larger than 4 GiB (sparse) on the x86 engine, exact mode and every fast kernel |
| `test-export` | the exporter on fabricated single-file and sharded checkpoints, byte-identical to upstream's exporter (Qwen3 and Qwen3.5); a shallow clone fetches its history first |

## ARMv8.0 build

These targets build the `A64_PORTABLE=1` engine in `build/portable` (`PORTABLE_BUILD`) and, on x86-64, run it under `qemu-aarch64 -cpu cortex-a72` (`PORTABLE_RUN`): that CPU model has neither dotprod nor LSE, so an instruction of a later architecture ends the process with SIGILL. On an aarch64 host they run natively.

| Target | Covers |
|---|---|
| `test-portable-a64` | both builds on Q8_0, Q4_0 and Q4_K models, `.asmbin` and GGUF, Qwen3-shaped and Qwen3.5-shaped (with Qwen3.5 Q4_0 slots when the Qwen3.5 fixtures are there), at one and three threads: both builds run all of them, and the exact build gives the default exact build's stdout, stderr and logits byte for byte (`PORTABLE_REF`, run under `A64_RUN`; `PORTABLE_REF=` leaves the comparison out on a CPU without dotprod). The objects of both builds hold no dotprod, i8mm or LSE instruction. Runs `test-portable-guard-a64` first |
| `test-portable-guard-a64` | `matmul.s` assembles as variants 1, 2 and 15 and refuses variants 16 and 19, the run-time selection build and a tunable build with `Q8T_R=4` |
| `test-portable-kernels-a64` | the exact kernels against the x86 recordings, byte for byte: every group of `test-kernels-a64` |
| `test-portable-e2e-a64` | the exact build on the e2e matrix, Q4 models included, byte for byte against the x86 recordings (`PORTABLE_E2E_EXACT` filters the cases) |
| `test-portable-q35-e2e-a64` | the exact build on the Qwen3.5 matrix, Q4_0 slots included, byte for byte against the x86 recordings |
| `test-portable-math-a64` | `test-math-a64` with the exact ARMv8.0 kernels |
| `test-portable-fast-a64` | the fast build gives the bytes of the default build's same variant (1, 2, 15): the kernel drivers on the recorded inputs and on random matrices, where variant 1 also equals the exact kernel (`fast_kernels.py --tuned-run`), and the engines on the e2e matrix with the Q4 models (`same_bytes.py --run-b`). The default build runs under `A64_RUN`, so this target needs a CPU or an emulator with dotprod |
| `test-portable-pool-a64` | the thread pool with LL/SC: the configurations of `test-tp-stress-a64-all`, `test-cpus-a64`, `test-worker-a64` |

Any other A64 target takes the build with `A64_PORTABLE=1 BUILD=build/portable A64_RUN="qemu-aarch64 -cpu cortex-a72"`; a fast target needs `Q8_VARIANT=15` (or `FAST_VARIANTS="1 2 15"`). `make test-a64-native` runs `test-portable-a64` (suite `portable`) and the kernels and e2e targets above (suite `portable-e2e`). `rock-4d/test.sh` runs the suites that fit on the board itself, from a golden pack recorded on x86-64.

## Bare-metal image

Needs `qemu-system-aarch64`, AArch64 UEFI firmware (`qemu-efi-aarch64`), `mtools`, `dosfstools` and `gdisk`; Go for the HTTP comparison. Each test boots the image under QEMU (emulation: behaviour, not speed). See [BAREMETAL.md](BAREMETAL.md).

| Target | Covers |
|---|---|
| `test-baremetal-console-a64` | console output of the image against the Linux binary's stdout, exact and fast builds, 1 and 4 cores, GICv2 / GICv3 / EL2; the 16550 console on a `pci-serial` card |
| `test-baremetal-server-a64` | the image's HTTP API against `server/` driving the Linux binary, request by request; then the HTTP server alone (large and split bodies, parallel clients, a client that goes away, bearer token, boot and load-step figures) |
| `test-baremetal-models-a64` | Q4_K, Q4_0 and Qwen3.5 models on the image: console output, and the HTTP comparison on the Qwen3.5 model |
| `test-baremetal-load-a64` | the load step: six models (Q8_0, Q4_K, a Q4_0 embedding, Qwen3.5, a GGUF file with Q8_0 tensors and one with Q4_K and Q6_K tensors changing by layer) streamed into the layouts of the table's kernel and of three forced kernel pairs, generated bytes against the Linux binary, the file not kept in memory; a truncated file and a file that is no model give the Linux binary's error line and `[exit 2]`; an unknown kernel name is left to the engine, which gets the whole file; the prompt is one the pre-tokenizer cuts differently and one kernel set runs with `engine=--no-pretok`, so the image's default and the switch are compared with the Linux binary's |
| `test-baremetal-echo-a64` | the model-free engine: platform, HTTP and the parallel-for pool without a model; answers larger than the TCP send buffer |
| `test-baremetal-sec-a64` | the image against a hostile peer on the wire of the TCP test (`aarch64/baremetal/tests/sec_test.py`): an empty `token=` (own boot: the API and the power routes stay closed), request paths with control characters (refused, nothing of them on the console), eight requests sent a byte at a time (reset at the 30 s read deadline), an answer taken a byte per window probe (reset after 10 s of a full send buffer, another request answered then), eight closed connections acknowledged a byte at a time (given up 10 s after the close), 76 malformed Ethernet, ARP, IPv4, ICMP, UDP and TCP frames, stray segments on an open connection, a header block larger than the receive buffer, 34 malformed requests, 54 odd JSON bodies, then a seeded fuzz pass of mutated frames, segments, requests and bodies (`BM_SEC_SECONDS`, 20; `BM_SEC_SEED`); no fault on the console and an ordinary request answered after every group |
| `test-baremetal-wx-a64` | memory protection, on a test image built with `BM_SELFTEST` (`aarch64/baremetal/tests/wx_test.py`, `platform/selftest.s`), EL1 and EL2: a store into the code and into the constants, a branch into bss, into `plat_alloc` memory and into the stack each fault at the address the case names (permission fault, write or instruction fetch); recursion on the main stack and on a second core stops in the guard page and is reported as a stack overflow; a control case reads code and constants and writes data, heap and stack without a fault. Then the image without memory protection (`selftest=no_page_tables`): refused (`[exit 3]`) without an override, served with `allow_unprotected_memory=1` or `TIE_ALLOW_UNPROTECTED_MEMORY=1` from a stand-in metadata service with a console warning and `/readyz` naming what is missing, refused when the user data has another value or no such line. `test-baremetal-wx-x86` runs the same cases on the x86 image (page faults, error codes 0x3, 0x11 and 0x2), plus `selftest=no_nx` and a CPU without NX (`-cpu max,-nx`) |
| `test-baremetal-net-a64` | the network stack's keyed numbers (`aarch64/baremetal/tests/net_test.py`): SipHash-2-4 of the 64 reference vectors printed by the test image against the script's own SipHash (which reproduces the paper's example); initial sequence numbers of 64 connections from one peer, ports in a row, all different with no constant step and every bit set in about half, and the same peer and port again a little ahead (the 4 us clock); with `RNDR` and on QEMU's Neoverse N1 model without it, where two boots must give unrelated numbers; a SYN flood: 40 handshakes nobody finishes and then a client, which must get in through a SYN cookie, made-up cookies and a cookie brought back on another port refused with RST, the peer's MSS carried in the cookie, 3000 SYNs from as many ports and then a client; the TCP per-peer cap at its default (16) and with `tcp_peer_conns=8`: one address holding 4 more than the cap gets the cap's worth answered and the other SYNs dropped without a cookie, another address answered at once, the first address answered again once one of its connections ends, and with every record held one more address gets in through a cookie; DHCP from this script as the server, where OFFERs with another xid, another `chaddr` or no server identifier get no REQUEST and an ACK or NAK from another server changes nothing; the metadata client's ARP for the gateway, where replies naming someone else as target, gratuitous ones, replies from another address or naming a group address, and replies after the real one, are not taken. `test-baremetal-net-x86` on the x86 image (`RDSEED`, and the SandyBridge model without `RDSEED` or `RDRAND`) |
| `test-baremetal-md-a64` | the bearer token from the instance metadata (`aarch64/baremetal/tests/md_test.py`): stand-ins for the AWS (IMDSv2, IMDSv1), Azure and Google metadata services on the host, reached through QEMU's user network; `TIE_TOKEN` in the user data against `token=` of `LLM.CFG`, no user data, an invalid token, a refused, silent or unreachable service, oversized, chunked, non-base64 and error answers, `metadata=off`; which token the API takes, `/healthz` open, the console line, no token on the console. Then the TCP per-peer cap from `TIE_TCP_PEER_CONNS` and `TIE_ALLOW_UNPROTECTED_TCP` in the user data and from `LLM.CFG` (invalid values included): the console line, `/readyz` and its `X-TIE-TCP-Peer-Cap` header, and what a cap of 8 and no cap do to connections held from one address |
| `test-baremetal-power-a64` | stop and reboot requests: QEMU's power button (QMP `system_powerdown`) on the ACPI event register and on a PL061 event pin, EL1 / EL2, GICv2 / GICv3, idle, at the console prompt, in the middle of an answer (cut after `stop_ms`) and with a stalled client; the sleep button; the power-off, reboot, power and event routes; the `power=` and `sleep_button=` settings; runs `test-power-scan-a64` first |
| `test-baremetal-multi-a64` | more than one request at a time (`aarch64/baremetal/tests/multi_test.py`), the shipped image with `slots=4`, `queue=4`: eight requests (plain and streamed, sampled, history, thinking, UTF-8) one at a time, then all at once, staggered and doubled, each against its own answer alone with only `id` and `created` taken out, chunk for chunk; four streams whose first tokens all come before any end; `/healthz`, `/readyz` and `/v1/models` during a long answer (bounded latency); eleven requests at once: eight answered, three refused with 503 `queue_full` and `Retry-After`; clients gone while waiting and while running, every slot free again; a Q4_K model with one slot, its requests in turn; with the echo engine, a client that never reads (the others unaffected, it is reset after 10 s, `tcp_given_up`) and one that reads slowly (every byte). `test-baremetal-multi-x86` runs the same on the x86 image with shorter answers. Without `mkfs.fat` (a Mac with Homebrew's QEMU) the rigs boot the volume from a directory (QEMU vvfat) and Homebrew's edk2 firmware |
| `test-power-scan-a64` | the scan of the ACPI tables for the stop signal source, as a Linux program, on tables built by the test (QEMU's layouts, a Google Cloud C4A's, an AWS Graviton's two-button layout and variations); `power_test.py --table FILE` scans a real DSDT |
| `test-baremetal-big-q4k-a64` | the Qwen3-0.6B shape with Q4_K projections (424 MB) on the image |
| `test-baremetal-big-a64` | a synthetic model of Qwen3-0.6B's shape and size (644 MB) on the image |
| `test-hyperv-a64` | the Hyper-V code (VMBus, netvsc, shutdown channel, the Hyper-V source of `power.s`) linked against a hypercall entry that forwards to a model of the host (`aarch64/baremetal/tests/hv_mock.s`, `hv_test.py`): synthetic registers, channel messages, GPADLs, both ring buffers over several wraps, NVSP and RNDIS, back pressure, malformed input, stop and restart requests, in 6 host variants; runs under `qemu-aarch64` or natively, needs no Hyper-V |
| `test-ena-a64` | the ENA driver linked against a device model (`aarch64/baremetal/tests/ena_mock.s`): admin commands, descriptors and rings checked against the reference layouts; runs under `qemu-aarch64` or natively |
| `test-gvnic-a64` | the gVNIC driver linked against a device model (`aarch64/baremetal/tests/gvnic_mock.s`): PCI probe and MSI-X, admin commands, descriptors and rings in all four queue formats checked against the reference layouts; a format that does not start, a reset by the host, bad completions and frames; runs under `qemu-aarch64` or natively |
| `test-baremetal-a64` | all of the above except the two models of Qwen3-0.6B's size |

The x86-64 image ([BAREMETAL-X86.md](BAREMETAL-X86.md)) needs `nasm`, `qemu-system-x86` and `ovmf` instead of the AArch64 tools:

| Target | Covers |
|---|---|
| `test-baremetal-boot-x86` | `BOOTX64.EFI` with the model-free engine under QEMU (q35, OVMF): 1, 2 and 4 cores started into the pool, `x2apic=1` (skipped where the CPU has no x2APIC), a payload read whole, 5 GiB of RAM, `clock=` overrides and the clock references compared with `trace=1`, `max_tokens`, server mode falling back to the console prompt with a typed line and Ctrl-D; DHCP under QEMU's user network (transitional and modern-only virtio-net); ARP and echo requests from a peer on a QEMU socket network (four sizes, a broken checksum, ARP for another address); serial console checked line by line, no exception, the machine powers itself off |

## GGUF targets

| Target | Covers |
|---|---|
| `test-gguf-a64` | generated GGUF files (`aarch64/tests/gen_gguf.py`), Qwen3-shaped and Qwen3.5-shaped: the engine prints for the GGUF what it prints for the `.asmbin` that `scripts/gguf_to_asmbin.py` makes of it (stdout with token ids, stderr, all logits). Exact build and fast build with every kernel, several prompts and thread counts: a Q8_0 file, a file with Q4_K projections, a file of Q6_K tensors, two Qwen3.5 files (`ssm_alpha` / `ssm_beta` Q8_0 and F32). One prompt, exact build and two kernels of the fast build: eight files of the types converted at load (Q5_K, Q3_K, Q2_K, F32, F16, BF16, each alone and mixed; one Qwen3.5-shaped). Two files whose types in the engine change from layer to layer (as Q4_K_M and Q4_K_S files) against the numpy forward pass of `scripts/gguf_ref.py --act-quant`, with each build's KV cache (`--kv f16` for the fast build). Four Qwen3.5-shaped files with Q4_K matrices, which have no `.asmbin` (all projections Q4_K; as a Q4_K_M file; one type per tensor kind; W_proj split two and three ways, ffn_gate and ffn_up of two types), against the Qwen3.5 forward pass of the same script: five prompts of 1 to 8 tokens, exact build, fast build and fast build with the interleaved kernels, all within 5% of the logit spread and at least three within 1e-5 (a rounding that falls the other way stays in the recurrent state, so the longer prompts are not held to the tight bound). Three files with the chat templates of Unsloth's Qwen3 files and of ggml-org's Qwen3-0.6B files: accepted, with the output of the file that has Qwen's template. A SmolLM2-shaped and a Granite-shaped file (`synth-sm1`, `synth-gr1`: the real files' templates, a vocabulary in which every piece of eight short texts is one token, Granite with a vocabulary of 4099 and scales that make the logits show each of them) through `arch_test.py --synth`, as in `test-arch-tok-a64`. Untied LM heads (`output.weight`): a random Q8_0 head, a Q6_K head beside Q4_K_M types and a head on rows of 25,600 values against the numpy forward pass, and the first and last against the `.asmbin` with the head at offset 112; the embedding's bytes as the head gives the output of the file without it. Rows longer than 16,384 values (hidden 18,944 and 25,600, `n_heads * head_dim` 17,408, Q4_K and Q6_K among them): against the `.asmbin`, the prompt read in chunks gives the tokens and logits of one token at a time, and `--batch 3` with `il8mmla` decodes each sequence as its single run (the Q8_0 file; `--batch` refuses Q4_K). Twenty-five broken files and nine broken SmolLM2 / Granite files, each refused with its line and exit status 2. Runs `test-gguf-quant` first |
| `test-tie` | `scripts/tie check` on the generated files (`scripts/test_tie.py`, x86 engine): the stock-shaped files pass with their template named; wrong architecture, version, special-token ids, missing keys and K types on short rows refused with their reason; a Q4_0 tensor refused with the requantize advice, an IQ4_XS one naming the tensor; a 4 GiB file refused for the bare-metal image only; a template that is not known but renders as a known one in all 78 test cases is replaced by the known text, the tensor table and data unchanged, the engine (which refuses the original) giving the original file's stdout and logits on the rewritten file; a template that renders otherwise refused, accepted with `--template-as qwen3` and recorded as approved. jinja2 for the template cases (SKIP without it) |
| `test-gguf-quant` | no engine: the conversions of `scripts/gguf_to_asmbin.py` on random blocks of every type. Decoded weights against the `gguf` Python package's dequantizers (SKIP without the package), the Q8_0 rows within half a step of the decoded weights, F32 rows equal to the bytes of `scripts/export_weights.py` |
| `test-gguf-real-a64 GGUF=file [GGUF_ASMBIN=export]` | the same on a real file, one kernel per build; with the project's export of the same model, that the tokenizer tables built from the GGUF are byte-identical with the export's and the prompts get the same ids |
| `test-arch-a64 ARCH_GGUF="file ..." [ARCH_TEST_FLAGS=...]` | real Llama 3.x, SmolLM2, Qwen2 / Qwen2.5, Qwen3, Granite 3.x and Phi-4-mini GGUF files (`aarch64/tests/arch_test.py`), exact and fast build, against `scripts/arch_ref.py`, a numpy reference written apart from the engine: raw-text token ids on six texts (numbers, punctuation, whitespace runs, contractions, non-ASCII letters, code) from the file's vocabulary, merges and pre-tokenizer; the chat prompt's ids against the file's own `tokenizer.chat_template` rendered with jinja2 in Hugging Face's environment (any jinja2 from 2.10; a Qwen3 file with `enable_thinking` false, as the engine's chat without `--think`; SKIP without jinja2); `--dump-logits` of the chat prompt against a float64 forward pass from the GGUF tensors, matmul inputs rounded to Q8_0 (same top token, KL at most 5e-3); a greedy answer containing "Paris"; the worker's READY frame (the template's kind, its special-token ids and end-of-turn ids as the vocabulary has them; a Qwen3 file: the 36-byte frame, its vocabulary size and end-of-turn ids). `ARCH_TEST_FLAGS`: `-t N`, `--quick` (two texts), `--gen-n N` (answer length, default 96: a DeepSeek-R1 distill thinks first) |
| `test-spm-a64 [SPM_VOCAB=file]` | the SentencePiece tokenizer (Mistral v0.3, `aarch64/tests/spm_test.py`), exact and fast build, on small llama files with a made-up vocabulary and, with `SPM_VOCAB`, a real file's vocabulary (its first megabytes are enough), against `scripts/arch_ref.py`: raw prompt ids (hand-written texts, random texts, a long one), chat prompt ids against the file's template (jinja2), READY, logits, the written bytes of a fixed answer, refusals |
| `test-arch-tok-a64 ARCH_TOK="file ..."` | SmolLM2 and Granite without their weights (only the file's key / value table is read; its first megabytes will do): `gen_gguf.py --tokenizer-from` makes a small random model with the file's vocabulary, merges, chat template and scales, and `arch_test.py --synth` checks it, exact and fast build: READY; raw-text ids of 109 texts (the six above, ten for the digit split and bytes the vocabulary lacks, the 93 cases of `pretok_test.py`) against `scripts/arch_ref.py`, which is itself checked against Hugging Face `tokenizers` (SKIP without the package); the chat prompt against jinja2; logits of the chat prompt and of a raw prompt on three threads within 2% of the reference's spread; on a binary with `--slots`, two sampled requests with LOGPROBS side by side against the same requests alone, and the first token's log-probability against the reference |
| `test-phi3-a64 [PHI3_VOCAB=file]` | Phi-4-mini's architecture on generated GGUF files (`aarch64/tests/phi3_test.py`), exact and fast build, against `scripts/arch_ref.py`: the READY frame (kind 10, special-token and end-of-turn ids, the context capped at the original one), `--dump-logits` of a 24-token prompt (same top token, KL at most 1e-3) and six greedy tokens against the reference's next token, the same prompt twice through the worker with `--slots 2` (side by side where READY grants two slots: the CLI's tokens, LOGPROBS within 0.05 of the reference), on a Q8_0 file with partial RoPE, LongRoPE factors and the attention factor and on a file with Q4_K fused matrices, Q6_K `ffn_down` and an untied head; chat and raw-text ids; twelve broken files refused with their line. `PHI3_VOCAB` (a Phi-4-mini GGUF file or its first megabytes) adds a small model with the real vocabulary: hand-written texts, twelve random texts of 800 characters and `scripts/eval_texts` against the reference tokenizer, and the reference against Hugging Face `tokenizers` (SKIP without it) |
| `test-gemma-a64` | Gemma 4 on generated GGUF files (`aarch64/tests/gemma_test.py`), exact and fast build and the run-time build with `--fast-native`, against a NumPy forward pass of llama.cpp's `gemma4` graph (with and without its 8-bit rounding of matmul inputs): raw and chat token ids against a reference tokenizer (BPE by merge rank, newline runs, byte fallback); `--dump-all-logits` of 24 and 1,100 positions (past the sliding window and one attention chunk), mean, median and 95th-percentile KL within the reference's own rounding noise and the same top token where the reference has a clear lead, on a Q8_0 file with sliding-window and global layers and softcapping and on three of Q4_K, Q5_K and Q6_K matrices (one with a Q4_K embedding, one with a Q4_K_M file's Q6_K attn_v and ffn_down beside Q4_K, whose `--fast-native` copies generate); on files with E2B's and E4B's per-layer embeddings and shared KV layers (global KV rows wider than the sliding ones, layers of two feed-forward widths) and with 26B-A4B's experts beside the dense feed-forward (F32 router, per-expert scales), each also with K-quant matrices and experts; the same bytes at 1 and 3 threads and from every exact binary; prompts read in chunks (1 and 3 threads) against one token at a time; per-layer embeddings, experts and shared KV layers of shapes the engine does not run, missing keys and tensors, wrong shapes and `--kv q8` refused with their line |
| `test-gptoss-a64` | gpt-oss on generated GGUF files (`aarch64/tests/gptoss_test.py`), exact and fast build and the run-time build with `--fast-native`, against a NumPy forward pass of llama.cpp's `openai-moe` graph (sinks, YaRN, sliding-window and full layers, softmax-weighted top-k routing, `swiglu_oai`, MXFP4 experts): raw and chat token ids (the harmony template with the date `TIE_DATE` gives) against the o200k reference tokenizer; `--dump-all-logits` of 24 and 700 positions within the reference's rounding noise; a second file with subnormal MXFP4 scales, zero blocks and experts of width 96 (no whole group of four blocks); the same bytes at 1 and 3 threads and from every exact binary; prompts read in chunks against one token at a time; broken files refused with their line. The script's `--vocab-from REAL.gguf` adds the real file's vocabulary, merges and template |
| `test-server-arch-a64 ARCH_GGUF="file ..."` | the Go server with real Llama 3.x, Qwen2 / Qwen2.5 and Phi-4-mini GGUF files and the A64 engine (`server/arch_integration_test.go`): "What is the capital of France?" through `/v1/chat/completions` gives the CLI's answer (which must contain "Paris"), its prompt and generated token counts and `finish_reason` `stop`; `/v1/models` names the file; then streaming with two slots and a `stop` of the template's end-of-turn texts. Prompt rendering per template kind, READY parsing and a fake engine for every kind are in `go test` (`make test-server`) |
| `test-server-arch-x86 ARCH_GGUF="file ..."` | the same with the x86 engine (default build), natively |
| `test-quality [LLAMA_PERPLEXITY=bin]` | `scripts/quality/quality.py` (the comparison with llama.cpp, [below](#quality-against-llamacpp)) without llama.cpp: its reader and writer of llama.cpp's logits file, its statistics against the formulas written out, the engine's ln p of every scored token (one process per chunk, second half of each chunk) against the numpy forward pass of `scripts/gguf_ref.py --act-quant` on a Q8_0 file and on a file whose types change by layer, fast and exact build; a whole run with a stand-in for `llama-perplexity` made of the same numpy pass; a run that its budget cuts. With `LLAMA_PERPLEXITY=` a built `llama-perplexity` runs on the generated Q8_0 file too, and its own `--kl-divergence` comparison must agree with the script's numbers |
| `scripts/gguf_ref.py --gguf file --bin engine [--run ...] [--also-file]` | not a make target: the engine's logits for a GGUF file against a numpy forward pass on the weights the loader makes from it (needed for a Q4_K_M file, which has no `.asmbin` form); `--also-file` adds the distance between the file's own values of the converted tensors and the Q8_0 ones; `--act-quant` makes the reference round matmul inputs as the engine does, which on the generated files brings the agreement from percents of the logit spread to a few thousandths (1.3e-7 on the files where no 8-bit rounding falls the other way; the reference's products are float64) (on the real Q4_K_M file it stays at 1.4%); `--kv f16|f32` is passed to the engine, and with f16 the reference rounds each K and V row to 16 bits as the cache stores it |

| `scripts/gguf_ref.py --gguf file --bin engine [--run ...] [--also-file]` | not a make target: the engine's logits for a GGUF file against a numpy forward pass on the weights the loader makes from it (needed for a Q4_K_M file, which has no `.asmbin` form); `--also-file` adds the distance between the file's own values of the converted tensors and the Q8_0 ones; `--act-quant` makes the reference round matmul inputs as the engine does, which on the generated files brings the agreement from percents of the logit spread to a few thousandths (1.3e-7 on the files where no 8-bit rounding falls the other way; the reference's products are float64) (on the real Q4_K_M file it stays at 1.4%); `--kv f16|f32` is passed to the engine, and with f16 the reference rounds each K and V row to 16 bits as the cache stores it; a Qwen3.5 file runs through the Qwen3.5 forward pass; `--tokens` may be given several times, with `--tight` and `--min-tight` for how many of the prompts must agree closely |

The chat template the generated files carry is `aarch64/tests/qwen3_chat_template.jinja`: Qwen's template, copied unchanged from the stock Qwen3-0.6B GGUF (Qwen/Qwen3-0.6B-GGUF, Apache License 2.0). The Qwen3.5-shaped files carry `aarch64/tests/qwen35_chat_template.jinja`, copied unchanged from Unsloth's Qwen3.5-2B GGUF (Apache License 2.0). `aarch64/tests/qwen3_chat_template_unsloth_a.jinja` and `_b.jinja` are the templates of Unsloth's Qwen3-1.7B and Qwen3-0.6B GGUF files, copied unchanged (Apache License 2.0). `aarch64/tests/qwen3_chat_template_hf.jinja` is the template of ggml-org's Qwen3-0.6B-GGUF files (Apache License 2.0), taken from the `chat_template` field the Hugging Face API reports for that repository: 4168 bytes with the FNV-1a hash the loader holds. The engine holds only its hash; the test files need the text to be accepted.

| Target | Covers |
|---|---|
| `test-pretok-a64 [PRETOK_GGUF=file] [PRETOK_GGUF35=file] [PRETOK_JSON35=tokenizer.json]` | the pre-tokenizer against the reference tokenizer (the Python package `tokenizers`; the test prints SKIP without the package), once per architecture: a Qwen3-shaped file with Qwen3's expression, a Qwen3.5-shaped file with Qwen3.5's (combining marks are letters), the latter as GGUF and as the `.asmbin` made of it. Prompt token ids of 93 hand-written cases (contractions, indentation, digits, punctuation, line ends, other scripts; decomposed accents, Devanagari, Thai, Tamil, Bengali, Arabic and Hebrew points, emoji with variation selectors, joiners and keycaps; a mark after a space, a digit, punctuation, a line end, an apostrophe) and of `scripts/eval_texts` in chunks. On the hand-written cases also the default (the reference's ids without a flag) and `--no-pretok` (the same ids from the exact and the fast build). The default files, `synth-p1.gguf` and `synth-p35.gguf`, have a vocabulary in which every piece of the 38 short cases is one token, so the ids are the cuts; the test prints how many cases the other architecture's expression would tokenize differently (31 of 93). The reference is built from the GGUF file's vocabulary and merges with the expression of its architecture. With `PRETOK_JSON35` (or `PRETOK_JSON` for Qwen3) it is a real `tokenizer.json`, used as it is, and the model file must carry its vocabulary: `aarch64/tests/gen_gguf.py --tokenizer-from REAL.gguf` makes such a small model. The real tokenizer normalizes to NFC and the engines do not: a case NFC changes is compared with the tokenizer without its normalizer, and its normalized form is added as a case for the whole tokenizer |
| `test-pretok-x86` (x86-64 host) | the same for the x86 engines, on the `.asmbin` that `scripts/gguf_to_asmbin.py` makes of each GGUF file: the default build on the Qwen3 file, `build/asm-llm-qwen35` on the Qwen3.5 file. Both suites compare with one reference, so the exact ARM64 build and the x86 engines give the same ids |
| `test-long-prompt-x86` (x86-64 host), `test-long-prompt-a64` | prompts of more bytes than the 8192-token buffer (`scripts/test_long_prompt.py`, numpy) on `long_ctx.asmbin` (context 8448): prompt token ids against a BPE in Python on the model file's own merge table (a heap, checked against the scan of `scripts/verify_ref.py`), for 9918 bytes of `scripts/eval_texts` with `--no-pretok`, with `--pretok` (Qwen3's expression with ASCII classes: the texts are ASCII) and with the chat template, and for a 9000-letter word with and without `--pretok` and after other text; the most whole pieces that fit in 8192 tokens. More than 8192 tokens (20,000 bytes, and that edge plus one piece) is refused: exit status 3, `prompt too long`, no ids. `TEST_LONG_GGUF="file.gguf ..."` adds real Llama 3.x / Qwen2 GGUF files (no generated file has these templates): raw text and the file's own chat template on 9918 bytes against `scripts/arch_ref.py` (the template rendered with jinja2), with and without `--pretok` (Qwen2), and 60,000 bytes refused raw and with the template |
| `test-cli-x86`, `test-cli-a64` | command-line errors (a missing value, an unknown option, an unexpected argument: one `error:` line, the usage text, exit status 1) and `-h` / `--help` (the usage text on stdout, exit status 0), the same on both engines (`scripts/test_inference_cli.py`; `ASMLLM_RUN` for a runner) |

## Q4 targets

Synthetic Qwen3 models with Q4_0 and Q4_K tensors; the x86 reference is the default `build/asm-llm`. The Q4 kernel vectors and Q4 models are also part of `test-kernels-a64`, `test-e2e-a64`, `test-fast-a64`, `test-rt-a64`, `test-worker-a64` and `test-export`.

| Target | Covers |
|---|---|
| `test-q4-kernels-a64` | the fast Q4 kernels against each other, the exact kernels and the error bound |
| `test-q4-e2e-a64` | `--q4-kernel` end to end, with and without the NUMA copy |
| `test-q4-rss-a64` | one copy of the Q4 weights in memory, whatever the kernel |
| `test-q4-a64` | runs the three above |
| `test-q4-plant-a64` | planted Q4 kernel bugs are caught by the suites that should catch them |
| `test-v3-cross` | the two version 3 layouts: each x86 build refuses the other layout by name, the ARM binary runs both, files that mix the layouts give one error line on every engine |

## Qwen3.5 targets

These use `.asmbin` v3 synthetic models, two of them with Q4_0 slots (flags2 EXT_QUANT: every matrix of `synth-q6-v3-q40`, a different set per layer in `synth-q4-v3-q40`); the x86 reference is `build/asm-llm-qwen35`.

| Target | Covers |
|---|---|
| `test-q35-e2e-a64` | exact mode, byte comparison |
| `test-q4-v4-a64` (part of `test-q4-a64`) | every Q4 fixture rewritten with upstream's version 4 header (mask at 120): exact and fast build print the bytes of the version 3 file; a version 4 and a version 2 file with the tied flag and a value at header offset 112 are refused with upstream's line |
| `test-compat` (x86-64 host) | this tree against upstream at a pinned commit (`COMPAT_REF`, the head of upstream pull request #64; SKIP with the fetch command when the commit is not in the clone): upstream's engine is built from `git archive`; v1, v2 and six Q4 variants exported by both exporters are byte-identical; upstream's files in this tree's x86 and ARM64 exact engines and this tree's files in upstream's engine give the stdout of upstream's engine on its own file at 1 and 3 threads; a version 3 Q4 file (`--q4-version 3`) gives the version 4 output here and is refused by upstream's engine; a value at header offset 112 is refused here |
| `test-q35-fast-a64` | fast mode against the recordings |
| `test-q35-rt-a64` | every kernel, with and without the NUMA copy |
| `test-q35-ref` | the engines against the numpy reference |
| `test-q35-worker-a64` | the worker protocol on a v3 model |
| `test-q35-server` | the HTTP front end on a v3 model |
| `test-q35-a64` | runs the first five |

## x86 targets

| Target | Covers |
|---|---|
| `make test-math` and `python3 scripts/test_math.py build/test_math` | math kernels |
| `make test-q4` | Q4 kernels against NumPy |
| `make test-threads-x86` | automatic thread count with the quota cap |
| `make test-worker-x86` | worker protocol with the x86 engine |
| `make test-score-cross` | the `score` and `logprobs` groups of the worker test on the exact A64 build and on the x86 engine, then a byte comparison of every SCORED and LOGPROBS payload of the two; `SCORE_Q35=1` adds the Qwen3.5 fixtures and the Qwen3.5 build |
| `make test-point-cross` | the `point` group of the worker test (hidden vectors of a POINT request: the LM head applied to them in Python against the CLI's logits) on the exact A64 build and on the x86 engines, Qwen3 and Qwen3.5 fixtures, then a byte comparison of every HIDDEN payload |
| `make test-kev-export` | the exporter's `--kev` on a fabricated Qwen3.5 checkpoint with a fabricated adapter and head: output equal to an export of the pre-merged checkpoint, the head file, the refusals; the restricted `head.pt` reader against hostile pickles (python3 + numpy, no engine) |
| `make test-gguf-x86 [GGUF_IMAGE=1] [GGUF_A64=1]` | the GGUF loader (`shared/gguf.asm`) on the generated files of `test-gguf-a64`: stdout, stderr and every position's logits equal those of the `.asmbin` that `scripts/gguf_to_asmbin.py --widen` makes of the file (default build on Qwen3 files, Qwen3.5 build on Qwen3.5 files); the Qwen3.5 files with Q4_K matrices (no `.asmbin`) against `scripts/gguf_ref.py`, and with `GGUF_A64=1` byte for byte against the ARM64 exact build (under `A64_RUN`); the bad files refused with the ARM64 engine's line, a file for the other build refused as its `.asmbin` is; the untied-head and long-row files of `test-gguf-a64` with the same checks (no `--batch` on x86); `GGUF_IMAGE=1` (gdb) also compares the image in memory with that `.asmbin`, byte for byte |
| `make test-arch-x86 ARCH_GGUF="file ..." [ARCH_TEST_FLAGS=...]` | Llama 3.x, Qwen2 / Qwen2.5, Mistral v0.3 and Phi-4-mini files (the x86 engine refuses SmolLM2 and Granite): the checks of `test-arch-a64` (`aarch64/tests/arch_test.py` against `scripts/arch_ref.py`) on the x86 default build, natively: the worker's READY frame, raw-text ids, chat prompt ids, logits of the chat prompt (same top token, KL at most 5e-3), a greedy answer containing "Paris" and whether it stopped at an end-of-turn token |
| `make test-phi3-x86 [PHI3_VOCAB=file]` | the checks of `test-phi3-a64` (`aarch64/tests/phi3_test.py`) on the x86 default build, natively |
| `make test-gemma-x86` | the checks of `test-gemma-a64` (`aarch64/tests/gemma_test.py`) on the x86 default build, natively, exact and `--fast-native` |
| `make test-gemma-cross` | x86-64 host: `test-gemma-a64`'s checks on the x86 engine and the ARM64 exact and run-time builds together (the run-time build also with `--kernel il8mmla`, the kernel Graviton4 picks, whose prompt chunks read the experts through another path); the logits, chunked prompts and thread counts byte for byte across all three; `--fast-native` on both engines (x86 also with `--kernel avx2`) byte for byte |
| `make test-gptoss-x86` | the checks of `test-gptoss-a64` on the x86 default build, natively, exact (AVX-512 VNNI where the CPU has it, and `--kernel avx2`) and `--fast-native` |
| `make test-gptoss-cross` | x86-64 host: `test-gptoss-a64`'s checks on the x86 engine (also with `--kernel avx2`) and the ARM64 exact and run-time builds together (the run-time build also with `--kernel il8mmla`, Graviton4's), byte for byte; `--fast-native` on both engines |
| `make test-spm-x86 [SPM_VOCAB=file]` | the checks of `test-spm-a64` (`aarch64/tests/spm_test.py`) on the x86 default build, natively |
| `make test-gguf-real-x86 GGUF=x.gguf [GGUF_ASMBIN=export.asmbin] [GGUF_IMAGE=1]` | the same on a real file, two prompts; with `GGUF_ASMBIN` the header and tokenizer section must equal the export's |
| `make test-server-x86` | front end with the x86 engine |
| `make test-jgram-x86`, `make test-jgram` | structured output: the grammar code (`shared/jgram.asm`; with `test-jgram` also `aarch64/jgram.s` under `A64_RUN`, byte for byte) against the reference model `scripts/jgram_ref.py`: refused schemas and their messages, every mask of random walks against the brute-force mask, finished texts against a validator; `scripts/test_jgram.py --vocab-from x.gguf` walks a real vocabulary, `--bench N` times the mask on it ([STRUCTURED.md](STRUCTURED.md#tests)) |
| `make fuzz-jgram-x86 [FUZZ_VOCAB=model.asmbin]` | the grammar code fuzzed against the reference model (`scripts/fuzz_jgram.py`): adversarial schemas at every limit and random, mutated ones; the same answers, every compile under 50 ms, no hang or crash, walks against the brute-force mask, peak memory under 96 MiB; with `FUZZ_VOCAB` the costliest masks under 50 ms on that vocabulary ([STRUCTURED.md](STRUCTURED.md#tests)) |
| `make test-structured REAL_MODEL=x` | structured output on a real Qwen3 model through the Go front end: invoice and claim extraction, greedy and sampled, plain and streamed, refused schemas, the same replies at 1 and 4 threads; `STRUCTURED_OUT=file` writes their hashes; `make test-structured-perf` times the engine with and without a schema |
| `make test-q35-worker-x86` | worker protocol with the Qwen3.5 build and a v3 model |
| `make test-q35-server-x86` | front end with the Qwen3.5 build and a v3 model |
| `make export-check` | `qwen3-8b-check` (upstream's Qwen3-8B shape, stride and untied-head size contract, no weights) and upstream's exporter test on fabricated checkpoints (`scripts/test_export.py --engine`): shards, atomic output, refused checkpoints, an untied lm_head (header, its rows, the engine's first-position logits against a numpy pass); here it also runs the Q4 and Qwen3.5 parts without the reference exporters |
| `python3 scripts/test_model_check.py` | upstream's load checks: every damaged header or tokenizer table refused with its line, exit status 2 |
| `python3 scripts/test_cpu_check.py [binary]` | upstream's CPU feature check under `qemu-x86_64` CPU models, default and `AVX1=1` build |
| `make isa-check AVX1=1`, `make BUILD=build-sse2 SSE2=1 isa-check` | upstream's scan of the `AVX1=1` binaries and the `SSE2=1` kernel for instructions outside the baseline |

On every push and pull request, `.github/workflows/worker.yml` runs `test-worker-x86`, `test-q35-worker-x86` and `test-export` on an x86-64 runner and `test-worker-a64` and `test-q35-worker-a64` on an arm64 runner. `.github/workflows/models.yml` runs the model-family suites on generated files: `test-phi3`, `test-granite`, `test-gemma`, `test-gptoss`, `test-spm`, `test-pretok` and `test-cpu-line` on both runners (the ARM64 builds natively on arm64), `test-moe-a64` on arm64, `test-granite-cross` and `test-gptoss-cross` on x86-64, and `test-gemma-cross` nightly and by hand.

## Under emulation on x86-64

The explicit A64 targets use `aarch64-linux-gnu-` binutils (`A64_PREFIX`) and run the binaries under `qemu-aarch64 -cpu max` (`A64_RUN`). Each test target records the x86 references it needs before comparing.

`test-rss-a64` and `test-q4-rss-a64` read the resident size of the engine (under emulation: of the qemu process) and require it to be the same for every kernel and with the NUMA placement on and off: one copy of the weights. The fixture is made by:

```bash
python3 aarch64/tests/gen_synth_model.py --out build/golden-rss --shapes rss --fp16-only
```

## Natively on an aarch64 host

The references can only be recorded on x86-64, so record them there and copy the tarball over:

```bash
make golden-pack                                          # x86-64: -> build/golden-a64.tar.gz
make test-a64-native GOLDEN=/path/to/golden-a64.tar.gz    # aarch64: every a64 suite, one PASS/FAIL/SKIP line each
```

`test-a64-native` unpacks the tarball into `build/golden-native/`, records nothing, and exits non-zero if any suite fails. Logs are in `build/native-logs/`. `NATIVE_SUITES="e2e rt"` runs a subset.

Suites it runs:

| Suite | Condition |
|---|---|
| `test-kernels-a64`, `test-cpus-a64`, `test-e2e-a64`, `test-fast-a64`, `test-rt-a64`, `test-numa-a64`, `test-tune-a64`, `test-repack-e2e-a64`, `test-tp-stress-a64-all`, `test-worker-a64`, `test-rss-a64`, `test-bigfile`, `test-cli-a64` (suite name `cli`) | always |
| `test-q4-a64` (suite name `q4`) | fails with a tarball that has no Q4 models |
| `test-server` | if Go is installed |
| `test-gguf-a64`, `test-pretok-a64` (suite names `gguf`, `pretok`) | if numpy is installed; the files are generated on the host, nothing of the tarball is used. `pretok` prints SKIP without the Python package `tokenizers` |
| `test-export` | in a git checkout only |
| `test-q35-e2e-a64`, `test-q35-fast-a64`, `test-q35-rt-a64`, `test-q35-worker-a64`, `test-q35-server` (suite names `q35-e2e` ... `q35-server`) | skipped with a tarball made before they existed |
| `test-q35-ref` | if numpy is installed |
| `test-v3-cross` (suite name `v3-cross`) | skipped with a tarball that lacks the Qwen3.5 or Q4 models |

Checks that need qemu (the `-strace` trace of `set_mempolicy`, a `-cpu neoverse-n1` runner without i8mm) print `SKIP`. On a CPU without i8mm the `il8mmla` kernel and the smmla tunables are left out.

## Real weights

`scripts/verify_real_model.sh` is the procedure for the real Qwen3 weights: prompts, hashes to compare between machines, optional comparison with llama.cpp.

```bash
scripts/verify_real_model.sh -e build/a64/exact/asm-llm -m models/qwen3-1.7b-q8_0.asmbin   # hashes to compare with x86
```

`scripts/verify_qwen35_real.sh` is the procedure for the real Qwen3.5-2B weights:

```bash
hf download Qwen/Qwen3.5-2B --include "*.json" "*.safetensors" --local-dir models/qwen3.5-2b-bf16
make inference-a64-exact inference-a64
scripts/verify_qwen35_real.sh -e build/a64/exact/asm-llm -d models/qwen3.5-2b-bf16 -m models/qwen35-2b-q8_0-v3.asmbin
scripts/verify_qwen35_real.sh -e build/a64/asm-llm -m models/qwen35-2b-q8_0-v3.asmbin    # fast mode
```

It exports the model, checks the prompt token ids, the generated ids and the first-token logits against `scripts/qwen35/golden_2b.json` (a Hugging Face float32 run recorded by the upstream author), and prints the hashes that must be equal between machines: exact mode on ARM and `build/asm-llm-qwen35` on x86; all fast kernels with each other.

Kev-0.8B (a decision model: [MODELS.md](MODELS.md#kev-decision-models)) has scripts in `scripts/kev/`, python3 + numpy, that never run Kev's code or unpickle its files:

```bash
# 1. the float32 reference against Kev's own recorded logits (needs the Kev repository for its suite and rows.json,
#    and the Hugging Face `tokenizers` package; about 2.2 GB of memory, 1 to 3 s per question)
python3 scripts/kev/ref_kev.py --base models/qwen3.5-0.8b-base --kev models/kev-0.8b \
    --suite kev/evals/v4/transfer-v4/development.jsonl --golden kev/runs/r15-08b/00-trial-0/transfer/rows.json \
    --every 7 --out ref-fp32.jsonl
# 2. export, then the same rows on the quantized weights, with the hidden vectors
python3 scripts/export_weights.py --model-dir models/qwen3.5-0.8b-base --kev models/kev-0.8b --out models/kev-0.8b.asmbin
python3 scripts/kev/ref_kev.py --asmbin models/kev-0.8b.asmbin --head models/kev-0.8b.asmbin.kev \
    --ids ref-fp32.jsonl --out ref-q8.jsonl --hidden ref-q8-hidden --limit 10
# 3. an engine against that reference, and against its own CLI; --dump for a byte comparison of two engines
python3 scripts/kev/check_kev.py engine --engine build/a64/exact/asm-llm --asmbin models/kev-0.8b.asmbin \
    --head models/kev-0.8b.asmbin.kev --rows ref-q8.jsonl --hidden ref-q8-hidden --cli-check 3 --dump hidden-a64.bin
# 4. the server against Kev's recorded logits, then the summary
python3 scripts/kev/check_kev.py server --url http://127.0.0.1:8080 --suite kev/evals/v4/transfer-v4/development.jsonl \
    --golden kev/runs/r15-08b/00-trial-0/transfer/rows.json --ref ref-fp32.jsonl --out server.jsonl
python3 scripts/kev/check_kev.py report server.jsonl
```

What these gave on the development host: [server/README.md](../server/README.md#kev-08b-on-the-engines).

## Quality against llama.cpp

`scripts/quality/` measures how far this engine's output is from llama.cpp's on the same GGUF file: perplexity on a public text, and agreement token by token. It is a measurement, not a pass / fail test. `make test-quality` tests the script itself (table above).

Per model file (`quality.py run`; the docstring has the details):

- Text: wikitext-2 raw, test split, the file llama.cpp's `scripts/get-wikitext-2.sh` fetches (checked by SHA-256). The first `N_TOKENS` tokens (20480) in chunks of `CTX` (512, `llama-perplexity`'s default), every chunk from an empty context, the second half of each chunk scored: 255 predictions per chunk, 10200 in all.
- Token ids: llama.cpp tokenizes, once. `llama-perplexity --kl-divergence-base` writes the ids and its log-probabilities to a file, and this engine is given the ids from that file (`--raw --tokens ... --dump-all-logits`, one process per chunk). The engine's tokenizer takes no part. A BOS token is put first in a chunk only if the file asks for one (`tokenizer.ggml.add_bos_token`), as `llama-perplexity` does; the Qwen files do not.
- Engines: llama.cpp at the tag and commit in `defaults.sh` (the one of [BENCHMARKS.md](BENCHMARKS.md)), built as there; this engine's fast build over all chunks and the exact build over the first `EXACT_CHUNKS` (8).
- Cross-check: for the first `CROSS_CHUNKS` (8) chunks the fast build's logits are written in llama.cpp's file format and `llama-perplexity --kl-divergence` compares the llama.cpp model with them. Its mean KLD and "Same top p" must equal the script's for those chunks (`agree` in the last table).
- `BUDGET_S` (1500) seconds per file: a file that takes longer is cut and reported with the chunks it got.

On EC2 (the workstation needs the `aws` CLI and the account settings of the bare-metal rig: `BUCKET`, `LAUNCH`, `AWS_PROFILE` in the environment or in `config.local.sh` beside `scripts/quality/config.sh` or `scripts/baremetal/config.sh`; the model files as `s3://$BUCKET/in/<name>` with the names in `defaults.sh`):

```bash
scripts/quality/1-run.sh                # c7g.4xlarge; or: 1-run.sh c8g.4xlarge
scripts/quality/2-cleanup.sh            # only after an interrupted run or KEEP=1; --s3 also deletes the run's files in S3
MODELS="Qwen3-0.6B-Q8_0.gguf" N_TOKENS=4096 scripts/quality/1-run.sh    # a subset
```

`1-run.sh` uploads `git archive HEAD` (commit first), launches the instance with `userdata.sh`, prints the instance's progress lines, fetches `results.md`, `results.json` and the logs into `scripts/quality/out/<run>/` and terminates the instance, also when it is interrupted. The instance halts itself `MAX_HOURS` (6) after boot and 10 minutes after it has finished. It needs outbound HTTPS for `dnf`, GitHub (llama.cpp) and Hugging Face (the text).

On any arm64 Linux host with the files in a directory, or on x86-64 with the engine under emulation (slow: one forward pass per token):

```bash
MODEL_SRC=/path/to/ggufs WORK=/var/tmp/quality scripts/quality/run.sh
MODEL_SRC=/path/to/ggufs MODELS=Qwen3-0.6B-Q8_0.gguf N_TOKENS=1024 EXACT_CHUNKS=1 ENGINE_RUN="qemu-aarch64 -cpu max" \
    LLAMA_PERPLEXITY=/path/to/llama-perplexity WIKI_FILE=/path/to/wiki.test.raw scripts/quality/run.sh
```

It needs up to 7 GiB for its logits files, one model at a time, in `/dev/shm` when that has 8 GiB free, else under `WORK` (`SCRATCH=` names another place): 2.9 GiB per Qwen3 file and 4.7 GiB per Qwen3.5 file from llama.cpp, a fifth of that for the cross-check, and one chunk of float32 logits at a time (0.3 and 0.5 GiB). A model file fetched from S3 is deleted after its run.

Time and cost of the default list (nine files) on c7g.4xlarge: 73 minutes from launch to termination, about $0.70 at $0.58 per hour on demand in us-west-2. Per file, the fast build took 114 to 378 s for 20480 tokens, the exact build 28 to 92 s for its 8 chunks, and llama.cpp 38 to 72 s (600 s for the BF16 file); the rest is booting, building llama.cpp, fetching the files and the numpy statistics. The engine is started once per chunk, and a file of a converted type is converted at every start. The caps: `BUDGET_S` per file (9 x 25 minutes) and `MAX_HOURS`, at most $3.50.

### Reading the tables

First table, per file: the perplexity of llama.cpp (the value `llama-perplexity` prints after as many chunks as the fast build ran), of the fast build with the statistical error of the sample, and fast / llama.cpp; then the same for the exact build over its fewer chunks. Both sides saw the same tokens, so the ratio is far more exact than the `±`, which says how well 10200 tokens of this text stand for text in general.

Second table, per file and pair `A : B`, over the positions both ran:

| Column | Meaning |
|---|---|
| top-1 same | share of positions where A and B rank the same token first |
| mean abs d ln p, p99, max | `abs(ln p_B(t) - ln p_A(t))` for the token `t` the text has next: mean, 99th percentile, largest. 0.01 is a 1% change of that token's probability |
| mean KL, p99 KL, max KL | KL(A, B) in nats per position over the whole vocabulary: `sum p_A (ln p_A - ln p_B)`. `results.json` has the other direction too (`kl_ba_*`) |

- `exact : fast` is the arithmetic of the fast kernels alone (same weights, same rounding of activations).
- `llama.cpp : exact` and `llama.cpp : fast` hold everything that differs between the two programs on the file: this engine rounds the input vector of every matmul to 127 steps per 32 values where llama.cpp keeps floats; summation order; the two `exp` implementations; and for the tensor types this engine has no kernel for (Q5_K, Q6_K, BF16, F16; Q4_K in a Qwen3.5 file) the conversion to Q8_0 at load ([MODELS.md](MODELS.md)). For those files the pair says how far the converted model is from llama.cpp running the original type.
- For scale: llama.cpp's `tools/perplexity/README.md` lists, for Llama 3 8B against its FP16 model, a mean KL of 0.0014 for Q8_0, 0.0055 for Q6_K, 0.011 for Q5_K_M and 0.031 for Q4_K_M. A KL between the engines on one file that is small against the step to the next quantization type means the choice of engine costs less than the choice of file.
- llama.cpp's side is read from its file, which keeps ln p in 16-bit steps between the largest value of a position and 16 below it: a decoded ln p is within 1.3e-4 of the float, which is the floor of every llama.cpp column, and a reference token further down than 16 is left out of the d ln p columns (`floor` in `results.json` counts them).
- Third table: the cross-check, the seconds each program took, and anything that went wrong for the file (not found, a file the loader refuses, a cut).

## Benchmarks

`make bench-a64` runs an interleaved sweep against llama.cpp: [BENCHMARKS.md](BENCHMARKS.md#method). `make bench-q4-a64` (`scripts/bench_q4.sh`) runs the Q8_0 / Q4_0 / Q4_K sweep: [BENCHMARKS.md](BENCHMARKS.md#apple-m5-qwen3-17b-with-q4-weights).

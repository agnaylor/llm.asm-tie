# AArch64 Linux port of 01-qwen3-inference: design

Port of the x86-64 NASM Qwen3-0.6B inference engine (`shared/*.asm`,
`01-qwen3-inference/main.asm`) to a static, zero-libc AArch64 Linux ELF in
pure A64 assembly. The x86 engine stays
the reference: every A64 build is tested against recordings of it, and the
two share the CLI, the worker protocol, the server and the container images.

## Hard requirements

- 100% A64 assembly for the engine. No C, no libc, no dynamic section.
- Same `.asmbin` model format (v1 fp32 scales and v2 fp16 scales), same CLI
  flags and `--chat` REPL behaviour as the x86 binary. The same ARM binary
  also reads both version 3 layouts ("The two version 3 layouts"): Qwen3
  with Q4_0 / Q4_K weights ("Q4 weights"; x86 reference: the default
  `build/asm-llm`) and Qwen3.5 ("Qwen3.5 (`.asmbin` v3)"; x86 reference:
  the separate `build/asm-llm-qwen35`).
- Only the `FAST_Q8=1` path is ported. The legacy `FAST_Q8=0` path is dropped.
- **Exact build bit-exact with the x86 build** (`A64_EXACT=1`): every kernel
  produces byte-identical output to the x86 kernel on the same input, and the
  full binary byte-identical stdout on the same model + prompt + seed. The
  default build uses faster kernels with a different float summation order
  (see "Exact and fast kernels"); its kernels are byte-identical with each
  other.
- Output identical at every thread count, in every build.
- Baseline ISA: ARMv8.2-A + NEON + dotprod (`sdot`) + LSE atomics. No SVE,
  no SME, no FP16 arithmetic (`fcvtl` half->single is base NEON). i8mm
  (`smmla`) is used only by the run-time selected `il8mmla` kernel and its
  batched kernel (`q8b_range`), and only when `HWCAP2_I8MM` is set.
- Source must assemble with BOTH `aarch64-linux-gnu-as` and clang's
  integrated assembler (`clang --target=aarch64-linux-gnu -c`). Plain `.s`
  files, GAS `.macro` / `.equ`; no C preprocessor.
- Never use `x18`. Keep `sp` 16-byte aligned at every memory access through
  it (x86 code pushes single 8-byte values; pair or pad them).

## Layout

New directory `aarch64/`, one file per x86 file, same function names and the
same argument order (mapped to AAPCS64: x0..x7, v0..v7; callee-saved x19-x28
and low 64 bits of v8-v15):

    aarch64/constants.inc   <- shared/constants.inc (aarch64 syscall numbers, stat=128 bytes)
    aarch64/syscalls.s      <- shared/syscalls.asm
    aarch64/math.s          <- shared/math.asm
    aarch64/matmul.s        <- shared/matmul.asm
    aarch64/threads.s       <- shared/threads.asm
    aarch64/tokenizer.s     <- shared/tokenizer.asm
    aarch64/transformer.s   <- shared/transformer.asm
    aarch64/main.s          <- 01-qwen3-inference/main.asm
    aarch64/pretok.s        <- shared/pretok.asm (pre-tokenizer)
    aarch64/unicode.inc     <- shared/unicode.inc (generated class tables, pretok.s)
    aarch64/test_math.s     <- 01-qwen3-inference/test_math.asm
    aarch64/loader.s        streaming model loader (.asmbin, GGUF through gguf.s)
    aarch64/gguf.s          GGUF container for the loader
    aarch64/q8il.inc        interleaved weight copies, copy table (matmul.s)
    aarch64/q8sel.inc       run-time kernel selection, NUMA copy (matmul.s)
    aarch64/q4.inc          Q4_0 / Q4_K kernels, exact and fast (matmul.s)
    aarch64/q4il.inc        interleaved Q4 copies and kernels (matmul.s)
    aarch64/trace.s         prompt-chunk timing trace (trace build only)
    aarch64/tests/          test harnesses, drivers, golden-vector tooling
    aarch64/baremetal/      the bare-metal UEFI image (engine/, platform/, tests/)

Makefile targets (top-level Makefile, next to the x86 targets):
`inference-a64` -> `build/a64/asm-llm`, `test-math-a64`, `check-a64`,
`bench-a64`, and the `test-*-a64` suites below. On an aarch64 host
`inference`, `test-math`, `check` and `all` build the A64 engine. Variable
`A64_PREFIX ?= aarch64-linux-gnu-` selects tools; `A64_RUN ?= qemu-aarch64
-cpu max` is the runner used by test targets when the host is not aarch64.

## AArch64 Linux syscall numbers (asm-generic)

read 63, write 64, close 57, fstat 80, mmap 222, munmap 215, clone 220,
exit 93, futex 98, clock_gettime 113, exit_group 94, openat 56,
sched_getaffinity 123. Number in x8, args x0..x5, `svc #0`, result in x0
(-errno on failure). `clone` argument order on aarch64 is
(flags, stack, parent_tid, tls, child_tid). `struct stat` is 128 bytes with
`st_size` at offset 48.

## Kernel mapping rules (bit-exactness)

- Each 256-bit ymm register maps to a fixed PAIR of 128-bit v registers
  (low half, high half). Preserve lane positions.
- Q8 dot: x86 does vpabsb + vpsignb + vpmaddubsw + vpmaddwd(ones). Each
  resulting int32 lane is the sum of 4 adjacent signed byte products.
  `sdot` gives exactly that lane grouping from signed x signed directly.
  Then `scvtf`, then `fmla` with the broadcast (weight_scale * x_scale).
- Reproduce the x86 ORDER of floating-point additions exactly, including the
  row reduction: (acc0+acc1)+(acc2+acc3), then vhaddps twice within each
  128-bit half ((l0+l1)+(l2+l3)), then low half + high half.
- Fusion must match: x86 `vfmadd231ps` -> `fmla`/`fmadd`; x86 separate
  `vmulps` + `vaddps` -> `fmul` + `fadd` (never fuse those).
- vcvtph2ps -> fcvtl / fcvt; vcvtps2dq (RNE) -> fcvtns; vroundps/vroundsd
  mode 0 -> frintn; vsqrtss -> fsqrt; vblendvps -> bsl/bit/bif with a mask
  built from the sign bit; vcvtdq2ps -> scvtf; vpackssdw/vpacksswb ->
  sqxtn (twice); vpmovsxbd -> sxtl twice.
- x86 min/max (`vmaxps`, `vminps`) return the SECOND operand when either is
  NaN or both are zero. A64 `fmax`/`fmin` differ on NaN and +-0. Where it
  can matter, use compare + select to mirror x86 exactly.
- Scalar x86 SSE ops on xmm leave upper lanes; make sure later reads of upper
  lanes are mirrored only where the x86 code actually depends on them.
- FPCR is left at its default (round-to-nearest, no flush-to-zero), matching
  the x86 default MXCSR.

## Memory ordering mapping

x86 relies on TSO and on `lock`-prefixed instructions being full barriers.
On ARM:

| Operation                         | x86                | AArch64                         |
|-----------------------------------|--------------------|---------------------------------|
| Publish job (bump generation)     | lock xadd          | `ldaddal` after plain stores     |
| Worker reads generation           | plain mov          | `ldar`                           |
| Worker signals done               | plain store        | `stlr`                           |
| Main waits on done slots          | plain cmp          | plain loads, then `dmb ishld`    |
| Sleep/wake (Dekker) re-check      | lock inc; re-read  | atomic; `dmb ish`; `ldar`        |
| Spin hint                         | pause              | none (workers), `isb` (main)     |

Rows are independent, so output is identical across thread counts whatever
the partition; each thread takes its range in chunks, then others' leftovers
(see "Ranges per thread").
Shared words sit on their own 128-byte lines. Worker stacks via mmap.

## Verification

References are recorded on x86 only, and every comparison is by bytes:

1. Kernel golden vectors (`make golden-x86`, `make test-kernels-a64`): the
   x86 kernels run natively on deterministic inputs (edge cases included:
   zeros, negative zero, denormals, large magnitudes, tails that are not
   multiples of the unroll); the A64 kernels must give the same bytes.
2. End-to-end (`make golden-e2e-x86`, `make test-e2e-a64`): small
   random-weight `.asmbin` models (real vocab size and tokenizer tables, tiny
   dim/layers) valid for both binaries; the x86 binary is recorded over a
   matrix of 250 invocations (greedy, seeded sampling, `--chat`, errors,
   usage, logit dumps) and the exact A64 binary must reproduce stdout, stderr
   (rules below), exit code and dump files.
3. Thread determinism: the same invocations at -t 1 2 3 4 5 7 8 16 64 must
   give the same bytes (checked on x86 at recording time, on A64 by the
   comparison).
4. Real weights on hardware: exact mode on all four Gravitons and the x86
   engine on an EPYC instance (native and inside the amd64 image) give the
   same bytes on Qwen3-0.6B at 1, 8 and 16 threads, greedy and with `--temp
   0.8 --seed 7`. Fast mode: all five kernels at 1, 8 and 64 threads, NUMA
   copy on and off, give identical bytes on every chip (30-36 combinations
   per chip); fast output differs from exact output (summation order). x86
   references recorded on the EPYC instance match those recorded on the dev
   host (all 246 stdout files, 65 logit dumps and the models; only stderr
   timing lines and three kernel-test vectors with random inputs differ).
5. Larger models (see "Model shapes and the larger Qwen3 models"): the
   matrix of item 2 includes models with the Qwen3-1.7B and Qwen3-4B
   structure and the load-time shape errors; `make test-bigfile` runs a model
   file larger than 4 GiB; `make test-export` checks the exporter. The
   real Qwen3-1.7B and Qwen3-4B weights were run on Graviton2-5, the M5 and
   the EPYC: same exact-mode output everywhere, all fast kernels identical.
6. Q4 weights (see "Q4 weights"): kernel vectors, synthetic v3 models and
   malformed v3 files are part of items 1-3; real Q4 files ran on
   Graviton2-5 ("Q4 weights", Hardware).

Native test runs: `make golden-pack` (x86) writes `build/golden-a64.tar.gz`
with `golden/` (kernel vectors), `golden-e2e/` (recordings and synthetic
models) and `golden-rss/` (the `test-rss-a64` and `test-q4-rss-a64` models); `make test-a64-native
GOLDEN=<tarball>` on aarch64 unpacks it to `build/golden-native/` and runs
every a64 suite through `scripts/test_a64_native.sh` with `A64_PREFIX=
A64_RUN=` and the unpacked directories (one PASS / FAIL / SKIP line per
suite, logs in `build/native-logs/`, exit 1 on any failure). On non-x86 hosts
the suites depend on `golden-check` / `golden-e2e-check`, which name the
missing directory instead of trying to record. qemu-only checks (`rt_sel.py
numa`'s `-strace` of set_mempolicy, `rt_sel.py sel`'s no-i8mm runner) print
SKIP; without i8mm the `il8mmla` rows of the selection test expect the
il16sdot fallback and the script leaves il8mmla and the smmla tunables out.
Without `HOME` (cloud-init) the Go build cache goes to `build/gocache`.

## Exactness notes (kernels; `make test-kernels-a64`)

Additions to the mapping rules above:

- **`sdot` is not exact for weight byte -128.** x86 computes
  `|x| * vpsignb(w, x)`; `vpsignb(-128, x<0)` wraps to -128, so the product
  has the wrong sign versus `w*x`. `matmul.s` therefore computes
  `b = (x<0) ? neg(w) : w` (wrapping) and `sdot(|x|, b)`. Plain `sdot(w, x)`
  matches only when every weight byte is in [-127, 127] (what the exporter
  writes). Activations never hold -128 (quantize clamps).
- **float->int conversions differ out of range.** `vcvtps2dq`/`vcvtsd2si`/
  `vcvttsd2si` return INT_MIN ("indefinite") for NaN and overflow; A64
  `fcvtns`/`fcvtzs` saturate and give 0 for NaN. Mirrored in
  `quantize_x_q8_0` (reachable with denormal block max: 127/max = inf),
  `fast_sincos_f64`, `exp_f64` and `write_f64_2dp`.
- **Default NaN sign.** An invalid operation (inf*0, inf-inf) yields
  0xFFC00000 / 0xFFF8000000000000 on x86 and 0x7FC00000 / 0x7FF8... on A64.
  With finite inputs this is reachable only in `matmul_q8_0_range`,
  `dot_f32_avx2` (accumulator overflow) and `exp_f64` (|x| near DBL_MAX);
  those map the A64 default NaN to the x86 one at the end. Any new kernel
  that can overflow into inf*0 / inf-inf needs the same treatment.
- `vpackssdw`/`vpacksswb` + `vpermd`: with lanes kept linear in A64
  registers, `sqxtn`/`sqxtn2` twice already gives the linear byte order; no
  permute is needed.
- Non-standard register contracts (documented in `math.s`):
  `fast_expf_avx2`/`fast_expf_scalar` clobber only x9, v0-v7, v24-v31;
  `fast_sincos_f64`/`fast_sincosf` only x9, x10, v0-v5; `log_f64` only
  x9-x11, v0-v4; `exp_f64` only x9, x10, v0-v3. Checked by the A64-only
  `contract_a64` test group.
- Domain of the byte-exact guarantee: all inputs finite, except
  `fast_expf_*`, `log_f64`, `quantize_x_q8_0`, `argmax_f32`, which are exact
  for arbitrary bit patterns (NaN, SNaN, Inf) and tested that way.
  NaN/Inf inputs to the other kernels can diverge through NaN propagation
  rules (x86 does not prioritise SNaN operands; A64 does) and default-NaN
  sign.
- The golden-vector flow is split: `make golden-x86` (x86 host: nasm, AVX2)
  writes `build/golden/`; `make test-kernels-a64` only needs that directory,
  the A64 toolchain and python3 (stdlib).

## Full binary (`make test-e2e-a64`)

`transformer.s`, `tokenizer.s`, `main.s` are full ports (same symbols, same
CLI / REPL / stdout / stderr); test tooling in `tests/gen_synth_model.py` and
`tests/e2e.py`. Binary: `make inference-a64` -> `build/a64/asm-llm` (static,
stripped, no dynamic section).

### Pool interface

All entry points are plain AAPCS64 (clobber only x0-x17, v0-v7, v16-v31;
never x18). Callers (`transformer_forward`, `main.s`) rely on nothing else.

- `tp_init(x0 = n_threads) -> x0`: as upstream's x86 pool since 66c4ed5,
  0 means automatic (`tp_default_threads`); otherwise it clamps to [1,
  MAX_THREADS] with SIGNED compares (`-t 1000` -> 64, a value >= 2^63 -> 1),
  spawns n-1 workers and returns the pool size (smaller after a failed
  spawn). `main` stores the result in `opt_threads`, so the `threads=` field
  and the worker READY frame print the pool size, not the raw `-t`.
- `tp_shutdown()`: called once from the `.Lshutdown` path before
  `model_free`; never on error exits (usage / model / prompt errors exit via
  `sys_exit_group` directly, before or without `tp_init`).
- `tp_matmul_q8_0(x0 W, x1 x, x2 out, x3 M, x4 K)`: MUST call
  `quantize_x_q8_0(x, K)` exactly once on the calling thread BEFORE any
  `matmul_q8_0_range` runs (also in the single-thread path, as x86), then
  cover rows [0, M) with `matmul_q8_0_range(W, x, out, K, r0, r1)`
  (x0 W, x1 x, x2 out, x3 K, x4 r0, x5 r1). x86 FAST_Q8 partition, to keep:
  tid t of N gets `r0 = (t*M + N-1) / N`, `r1 = ((t+1)*M + N-1) / N`
  (last tid: r1 = M); the main thread is tid 0 and runs `[0, ceil(M/N))`.
  Any partition gives identical bytes (rows are independent), but keep this one.
- `tp_gqa_attn(x0 layer_kv_base, x1 pos, x2 (gqa_ratio << 32) | att_scale_bits,
  x3 n_heads)`: covers heads [0, n_heads) with
  `gqa_attn_range(x0, x1, x2, x3 h0, x4 h1)`, same partition formula with
  M = n_heads. x86 signals an attention job to workers with `tp_K = 0`.
  A job whose packed argument `x2` is 0 is the Gated DeltaNet head job of a
  v3 model: `gqa_attn_range` passes `(h0, h1)` on to `deltanet_heads_range`
  (parameters in `g_dn_job`; see "Qwen3.5 (`.asmbin` v3)"). The pool does not
  know the difference.
- Shared state the workers touch (ordering needed on ARM, see the table above):
  - written by the main thread before dispatch, read by workers:
    `q8_xq`, `q8_xs` (matmul.s, file-local; written by `quantize_x_q8_0`),
    `g_fp16_scales` (written once at model load), the KV cache rows for `pos`
    (copied by `transformer_forward` just before `tp_gqa_attn`), `buf_q`
    (QK-norm + RoPE output), every `g_ctx` field (read-only after
    `model_init`; `gqa_attn_range` reads CTX_HEAD_DIM, CTX_MAX_SEQ, CTX_BUF_Q,
    CTX_BUF_ATT_SCR, CTX_BUF_ATT_OUT, CTX_BUF_K_CACHE, CTX_BUF_V_CACHE).
  - written by workers, read by the main thread after the join: `out[r0..r1)`
    of each matmul (fused QKV -> buf_q/k/v, o-proj -> buf_xb, gate+up ->
    buf_gate/buf_up, down -> buf_xb, LM head -> buf_logits); per head h:
    `buf_att_scr[h*max_seq .. +pos]` and `buf_att_out[h*head_dim .. +head_dim]`.
    Slices are disjoint, so the only synchronisation needed is the
    release (publish) / acquire (join) pair per job.
  - `gqa_attn_range` keeps everything else on its own stack (128-byte frame
    plus callee frames of dot/softmax/saxpy, well under the 64 KiB worker
    stacks) and is reentrant.

### Behaviour notes

- Startup CPU check (A64 only): `main.s` walks argv/envp to the auxiliary
  vector and reads AT_HWCAP (16). Bits checked: HWCAP_ASIMDDP = 1 << 20,
  HWCAP_ATOMICS = 1 << 8 (from arch/arm64/include/uapi/asm/hwcap.h;
  AT_HWCAP from include/uapi/linux/auxvec.h). Missing either -> one line on
  stderr and exit code 4, before argument parsing. QEMU 8.2: passes on
  `max`, `neoverse-n1`, `neoverse-v1`, `cortex-a76`, `cortex-a55`; fails on
  `a64fx` (LSE but no dotprod), `cortex-a72/a57/a53` (neither).
  An `A64_PORTABLE=1` build checks HWCAP_ASIMD = 1 << 1 only and passes on
  all of them (see "ARMv8.0 build").
- Intentional text differences: usage banner
  `asm-llm (pure AArch64 NEON Qwen3-0.6B Q8_0, zero libc)` instead of
  `asm-llm (pure x86-64 AVX2/FMA Qwen3-0.6B Q8_0, zero libc)`, the A64-only
  CPU-check message,
  and in the default fast build `, kernel=<name>` on the decode statistics
  line. Everything else is byte-identical.
- x86 quirks reproduced on purpose: QK-norm loops and the KV-copy head loop are
  do-while (n_heads / n_kv_heads = 0 would wrap); KV copies and the attention
  zeroing work in 32-byte chunks (head_dim not a multiple of 8 overruns exactly
  as x86 does); token ids are used as full 64-bit indexes (ids >= vocab read past
  the embedding table, same bytes on both); `--tokens` wraps mod 2^64 and stores
  the low 32 bits; `tok_encode_bpe` truncates the prompt to `max_toks` BYTES
  before merging (chat template uses 8192 - 16).
- Not reproducible bit-for-bit (unreachable with a valid model): x86 `div`
  traps (SIGFPE) when n_kv_heads = 0 or gqa_ratio = 0; A64 `udiv` returns 0.
- RoPE is shift-invariant: an off-by-one position changes outputs only through
  float rounding, and is caught only by the `--dump-logits` cases. Keep plenty
  of dump-logits cases in the matrix.
- Before upstream's adaptive spin/yield (66c4ed5) the x86 pool spun without
  bound and ran very slowly with more threads than cores (2-core host: `-t 64`
  ~25 s for a few tokens; `docker run --cpus=4` with the old fixed default of
  32: 0.28 tok/s). It now drops to short spins and `sched_yield` when the
  pool has as many threads as available CPUs, or after repeated yields.
  Keep high `-t` cases short anyway.
- `-n` is clamped to MAX_GEN_TOKENS (8192, the capacity of CTX_BUF_GEN), as
  upstream's x86 main since 9c13f6b (unsigned compare, at parse time).

### End-to-end comparison (`aarch64/tests/e2e.py`)

- `make golden-e2e-x86` (x86 host: nasm, AVX2): `gen_synth_model.py` writes
  ten models (shapes s1 dim64/4h/2kv/hd32/2L, s2 dim96/3h/1kv/hd64/3L with
  boosted EOS rows, s3 dim32/2h/2kv/hd32/1L, s4 dim160/hidden608/32h/8kv/
  hd32/36L (Qwen3-4B structure), s5 dim512/hidden1536/4h/2kv/hd128/28L
  (Qwen3-1.7B structure); each v1 fp32 and v2 fp16 scales; real 151936
  vocab, synthesized BPE tokenizer) plus broken files (bad magic / version,
  and 16 header edits of s1 that the shape check must reject) into
  `build/golden-e2e/models/`, then records the x86 binary over the matrix
  (argv, stdin, stdout, stderr, exit code, `--dump-logits` file) into
  `build/golden-e2e/{MANIFEST.json,cases/}`. `make golden-e2e-pack` ->
  `build/golden-e2e.tar.gz` (recordings + models).
- `make test-e2e-a64` (any host, python3 stdlib only) runs the A64 binary over
  the matrix stored in the MANIFEST and compares bytes. `E2E=<regex>` selects
  cases (write `$$` for a literal `$` on the make command line),
  `E2E_JOBS=N` parallelism, `E2E_TIMEOUT` seconds per invocation (40 native,
  600 under QEMU). Every run uses cwd = `build/golden-e2e/models`.
- Comparison rules, the only transformations applied:
  1. Timing mask, stderr only, applied to both recordings: in
     `[asm-llm] prefill: <N> tok in <MS> ms (<TPS> tok/s)\n` and
     `[asm-llm] decode : <N> tok in <MS> ms (<TPS> tok/s, threads=<T>` the
     `<MS>` and `<TPS>` fields (`[0-9]+\.[0-9][0-9]`, from `write_f64_2dp` of
     clock_gettime deltas) become `#`. `<N>`, `<T>` and all other bytes are
     compared. The number of masked lines must match on both sides and the
     manifest.
  2. Usage text: the x86 banner line in the golden stderr is replaced by the
     A64 banner before comparing (the `-t` usage lines are the same).
  3. Default thread count, only for cases that use the automatic `-t` (no
     `-t` element, or the last `-t` value parses to 0): the recording stores
     the x86 default of the recording host in the manifest
     (`x86_default_threads`; recordings without it, or made by an x86 binary
     older than upstream's automatic `-t`, are refused). The golden decode
     lines' `threads=<that value>` is rewritten to `threads=<D>` with D =
     the A64 default for U, the usable CPUs of the harness process
     (same rule as the engine, its own copy in e2e.py; the binary inherits
     mask and cgroup), and the number of rewritten lines must equal the
     number of decode lines. See "Default thread count".
  Cases marked `slow` in the manifest (more than 8192 decode steps, minutes
  under qemu) run only in `test-e2e-a64`; the suites that compare kernels
  or builds with each other (`fast_e2e.py`, `rt_sel.py e2e`,
  `same_bytes.py`) skip them.

## Thread pool (`aarch64/threads.s`)

Files: `threads.s` (pool, usable CPUs), `main.s` (default `-t`),
`tests/tp_stress.s` (pool stress driver), `tests/cpus_probe.s` (usable-CPU
driver), `tests/e2e.py` (thread-determinism groups, paced chat stdin,
default-`-t` rule, `soak`), Makefile targets `inference-a64-tiny`,
`test-e2e-a64-tiny`, `test-tp-stress-a64`, `test-tp-stress-a64-all`,
`test-cpus-a64`, `soak-a64`.

### Pool structure

Like `shared/threads.asm`: `n-1` workers from raw `clone`, private 64 KiB
mmap'd stacks, a generation word that is also the workers' futex word,
spin-then-futex waiting. Differences, all for performance under real core
counts (the x86 design, measured natively on ARM, fell from ~250 to 4.4 tok/s
at `-t 18` on 18 vCPUs):

1. **Ranges per thread (default, `A64_POOL=1`).** See "Ranges per thread"
   below. With `A64_POOL=0`, **dynamic chunk claiming**: every participant, main thread
   included, claims the next chunk of rows (matmul) or heads (attention) from
   a shared counter until the job is exhausted; a slow or descheduled thread
   holds at most one chunk. Rows and heads are independent, so who
   computes which row cannot change the output bytes. Matmul chunk =
   `max(A64_MM_CHUNK_MIN, ceil(M / (N * A64_CHUNKS_PER_THREAD)))` (defaults
   16 and 4: LM head 151936 rows at 18 threads -> 2111-row chunks, 72 claims;
   a 1024-row projection -> 16-row chunks); attention chunk =
   `A64_ATTN_CHUNK` heads (default 1). `A64_STATIC_PARTITION=1` assembles the
   x86 static ceiling partition with per-worker done slots instead (kept,
   tested byte-identical; tid t of N: `r0 = (t*M + N-1)/N`,
   `r1 = ((t+1)*M + N-1)/N`, last tid `r1 = M`, main is tid 0).
2. **Bounded spins on both sides.** x86 lets the main thread spin forever in
   its join and workers spin a fixed `pause` count. Here every spin ends at
   `A64_SPIN_LIMIT` polls or a time budget measured with the generic timer
   (`cntvct_el0`, frequency from `cntfrq_el0`), whichever comes first, so the
   bound does not depend on how long `isb` takes on a given core. The time
   budget (workers and main join alike) is chosen by `tp_init`: 500 us when
   the pool has no more threads than usable CPUs, 50 us otherwise (see
   "Spin budget and usable CPUs").
3. **Main-thread join sleep path**: after its spin budget the main thread
   blocks on a second futex word (`tp_join.JOIN_WORD`) that the thread
   completing the job wakes.

Shared words (all `.bss`, each group on its own 128-byte line: Apple cores
have 128-byte L2 lines, Neoverse 64):

| Word | Writer(s) | Reader(s) |
|------|-----------|-----------|
| `tp_ctl.gen` u32 (futex word) | main `ldaddal`; tp_init plain (no workers alive) | workers `ldar`; kernel futex |
| `tp_ctl.stop` u64: 0 or `(1<<32)\|G_s` | main plain (tp_shutdown, tp_init) | workers plain after `ldar gen` |
| `tp_ctl.{n,W,x,out,M,K,chunk}` | main plain | workers plain after `ldar gen` |
| `tp_ctl.{spin,join}_ticks` | tp_init plain (before clone) | workers / main |
| `tp_waiters` u32 | workers `ldaddal` +1/-1 | main `ldr` after `dmb ish` |
| `tp_claim.CLAIM_WORD` u64 `(gen<<32)\|next` | main plain (publish); all participants `casal` | all participants `ldar` |
| `tp_claim.CLAIM_DONE` u64 | main plain (publish, = 0); all participants `ldaddal` +rows | main `ldar` (join) |
| `tp_join.JOIN_WAIT` u32 | main `swpal` 1 / `stlr` 0 | completing thread `ldr` after `dmb ish` |
| `tp_join.JOIN_WORD` u32 (futex word, never reset) | completing thread `ldaddal` +1 | main `ldar`; kernel futex |
| `tp_done_arr[t]` u32, 128 B stride (ranges: u64 `rows<<32\|G`) | worker t `stlr` (static and ranges per job; every mode: exit ack); tp_init plain | main `ldar` (ranges: plain, then `dmb ishld`) |
| `tp_ctl.dgen` u32 (ranges) | main plain (`G + 2^31`, `dmb ishst`, fields, `G`) | all `ldar` |
| `tp_rng[t]` `G<<32\|next`, `G<<32\|end`, chunk (ranges) | all `casal` (first look sets it up for G; end word `stlr`) | all `ldr` / `ldar` |
| `tp_stacks[t]` | main | main |

Register/stack details: the worker's tid is in callee-saved `x21` at the
`svc` and the child inherits the register file (only `x0` = 0 and `sp` =
stack top differ), so nothing is popped from the new stack; the stack top is
page aligned, so `sp` is 16-byte aligned at the first instruction. The worker
zeroes `x29`/`x30` and keeps its state in x19-x27 across AAPCS64 calls.

### Ranges per thread

The default work split (`A64_POOL=1`, the x86 pool's design of
`shared/threads.asm` without its topology): thread t of N owns the range
`[ceil(t*U/N), ceil((t+1)*U/N))` of a job's U units, llama.cpp's static
slice, kept in a word on a 128-byte line of its own (`tp_rng[t]`:
`G<<32 | next`, then `G<<32 | end` and the chunk). It takes the range in
`A64_NCH` chunks (4) by `casal` on that word, which no other thread touches
while the owner keeps up, then what is left of the ranges of the next
`A64_STEAL_WIN - 1` threads (7): one look at a range's word (and, with
`ldar`, its end word, stored last) skips a range already used up. It
reports the rows it ran in its done slot (`stlr rows<<32 | G`); the job is
done when the rows reported for G add up to M, so a thread that has not
seen the job, or was preempted, holds up at most the chunk it is running.
The caller runs its range as tid 0, then sums the slots with plain loads
(their misses overlap; `dmb ishld` once they add up) and, still waiting
twice its own time after its range (+ about 2 us), takes what is left in
every range. A matmul's unit is 4 rows (`A64_MM_UNIT_SHIFT=2`), the row
group of the interleaved copies (q8il.inc, q4il.inc), whose kernels read a
group whole for any of its rows; attention items are their own unit; a
prompt chunk's matmul takes at least `A64_MM_CHUNK_MIN` rows per claim.

Ordering, in addition to edges 1-9 below (which hold as they are for the
generation, the sleep paths and shutdown):
- **Descriptor generation.** `CTL_DGEN` is G while job G's fields are in
  `tp_ctl`. The caller writes `G + 2^31` (no job's), `dmb ishst`, the fields,
  `CTL_DGEN = G`, then `ldaddal gen`. A thread reads `ldar CTL_DGEN` before
  it reads M and N; after every successful claim it runs `dmb ishld` (the
  bounds it computed came from fields read before) and `ldar CTL_DGEN`; if
  that is not G it leaves without running the chunk. A chunk claimed for G
  that is not reported keeps G from completing, so while it holds one the
  caller cannot have started G+1's fields: a thread that passes the check
  computes G's rows with G's fields, and a thread late for G (the case
  that made the shared claim word self-describing, above) finds every range
  of G used up, a later job's word, or the descriptor changed.
- **Range words.** A word is set up for G (`casal` from an older tag to
  `G<<32 | start`) by whoever looks at it first; once tagged G it is only
  advanced, so every unit of G is claimed once. A later tag means G is over.
- **Completion.** Each thread's rows are computed before its `stlr` of the
  slot; the caller counts a slot once, for G only, and its `dmb ishld`
  after the sum orders the rows before everything after the job; a slot
  still holding an earlier G' (a thread late for G' that reported after G'
  was done) is not counted.

Why: on a c8g.12xlarge (48 cores) the shared claim word (one line,
`casal` per 16-row chunk plus `ldaddal` of the rows on the same line, which
the caller polls) decoded Qwen3-0.6B Q8_0 at 332 tok/s with 48 threads and
372 with 32; a static slice per thread (`A64_STATIC_PARTITION`) at 487 with
32 threads but 331 with 48, where a few threads come late and nobody takes
their rows. Ranges in chunks with steals: 464 with 48 (BENCHMARKS.md, "ARM,
decode ranges per thread"). The workers' wait polls without `isb`
(`A64_SPIN_ISB=1` puts it back): with it 48 threads decoded 3-7% slower.
Removing the `isb` from the caller's wait too gave one decode of 0.4 of its
speed in 24, so it stays there.
`A64_TP_PROF=1` builds print per-kind caller and wait times and per-worker
start latency and work time (timer ticks) at tp_shutdown.

### ARMv8.0 build

`--defsym A64_PORTABLE=1` (make `A64_PORTABLE=1`) assembles the engine for
ARMv8.0-A. Three things change; the default build's objects do not.

- `matmul.s`: the kernels call the macro `Q8DOT d, a, b` where they had
  `sdot`. In the default build it is `sdot`. Here it is `smull` / `smull2`
  (16 products in int16; the largest, -128 * -128, fits), `saddlp` twice
  (adjacent pairs in 32 bits), `addp` (pairs of pairs) and `add`: lane k of
  the sum is p[4k] + .. + p[4k+3], as sdot's, for every input. Scratch
  v30/v31, which the exact kernel and the one- and two-row fast kernels leave
  free; the four-row kernels do not, and with the run-time selection and
  repack kernels (`sdot` and `smmla` in q8il.inc, q4il.inc) they stop the
  assembler with `.error`. The fast Q4 kernels use `Q4DOT` (two products per
  int16 lane, then `sadalp`): they add the four lanes up before the first
  float operation, so only the total has to be sdot's. The exact Q4 kernels
  are the same Q4-A5 kernels (no `sdot` in either build's objects), so both
  builds load Q4_0 and Q4_K models (`.asmbin`, Qwen3.5 Q4_0 slots, GGUF) as
  the default build does, and the exact build gives its bytes.
- `threads.s`: `ldaddal` becomes a loop of `ldaxr`, `add`, `stlxr`; `casal`
  a loop that stores only on equality and repeats only when the store fails;
  `swpal`, whose old value was never used, `stlr`. Every `dmb ish` stays. In
  the ordering argument below read each LSE instruction as its loop: the
  loop's `ldaxr` is the acquire, its successful `stlxr` the release, and no
  other access sits between them. Under contention a loop repeats where the
  LSE instruction does not; the contributor reports the claim loop as the
  cost that made him raise `A64_CHUNKS_PER_THREAD` on his board
  (rock-4d/results.md).
- `main.s`: the CPU check asks for Advanced SIMD only.

`.arch armv8-a` is in force in these three files, so the assembler rejects a
later instruction; in q4.inc `armv8.2-a+dotprod` is switched on for the exact
Q4 kernels alone. The other sources keep their `.arch` line and hold no such
instruction (`make test-portable-a64` disassembles the objects).

### Ordering argument

Rules used (ARMv8, other-multi-copy-atomic): an acquire (`ldar`, or the
read half of `ldaddal`/`casal`/`swpal`) that reads the value written by a
release (`stlr`, or the write half of those RMWs) synchronises-with it:
everything program-ordered before the release (loads AND stores) happens
before everything program-ordered after the acquire. `dmb ish` orders all
earlier accesses before all later ones. Reads of one location are coherent.
RMWs on one location are totally ordered and never lose updates.
`A -> B` means A happens-before B. Main publishes job G as: inputs (callers:
`quantize_x_q8_0` -> `q8_xq`/`q8_xs`, KV rows for `pos`, `buf_q`; long before:
`g_fp16_scales`, `g_ctx`), plain stores of `W x out M K chunk`,
`CLAIM_WORD = G<<32`, `CLAIM_DONE = 0`, then `ldaddal gen` (G-1 -> G).

**Why the claim word is self-describing (a failure seen on Apple M5).**
A simpler protocol reads `M` and `chunk` from `tp_ctl` with plain loads right
after the `ldar gen` that returned G, with the claim word published by a
plain store. A worker that latched G but arrived late
(main had finished G without it: M_G = 0, or the others drained it) could
then see job G+1's `M`/`chunk` while its `ldar CLAIM_WORD` still returned G's
final word `(G<<32)|next` with `next >= M_G`. Since `next < M_{G+1}`, its
`casal` on the OLD word succeeds: it computes rows of "job G" using G+1's
fields with no synchronisation on G+1's inputs (wrong bytes, e.g. the first
head of an attention job), and adds them to `CLAIM_DONE` after main has reset
it for G+1, so the count overshoots M and the join never finishes (watchdog,
matmul jobs: the chunk >= 16 makes the stale range large). qemu cannot show
it: on a TSO host the window is the few instructions between main's `M` store
and its claim-word store. Widening exactly that window
(`plant_bugs.py b13w_claim_trusts_ctl_M_widened`) reproduces both the hang
(`done_rows=26 M=21` in the dump) and the attention mismatch under qemu
within seconds, while the fixed protocol with the same delay passes
(`b13w_fixed_widened`); `b13_claim_trusts_ctl_M` is the unwidened bug.

The protocol used: the claim word is self-describing,
`[63:49] tag = G & 0x7FFF | [48] attention | [47:24] M | [23:0] next`
(jobs with M >= 2^23 run on the caller), and main publishes it with `stlr`
AFTER the job fields, `CLAIM_DONE = 0` and all inputs, then bumps `gen`.

**1. Publish -> claimant.** A claimant trusts nothing but the claim word.
It takes M, the type (hence the chunk; any chunk >= 1 tiles correctly) and
`next` from a word it read, and reads the job fields only AFTER its `casal`
succeeded. That `casal` read a value in the release chain headed by main's
`stlr` publish of the job (every claim is a `casal`: acquire read, release
write), so the fields, `CLAIM_DONE = 0` and the inputs of THAT job are
visible. The `ldar gen` is only a wake-up signal now; nothing is read on its
authority except `stop`.

**2. Claim exclusivity and liveness of the job.** A `casal` from
`(T|M|next)` to `(T|M|next+chunk)` with `next < M` succeeds for exactly one
thread per `next`; successful claims tile `[0, M)`. A successful claim implies
the job is unfinished (those rows were unclaimed), so main is still inside
that job's join and cannot touch its fields or `CLAIM_DONE`. This holds even
under ABA (a word identical to an old one): the claim is then simply a claim
of the CURRENT job, with the current job's fields (1). The tag check is only
an early exit for stale threads; correctness does not depend on it (planted
b9, which removes it, is therefore harmless now).

**3. Fields read by a claimant are its job's.** Main writes the next job's
fields only after its join saw `CLAIM_DONE == M`, which needs this claimant's
release add, program-ordered after its field loads.

**4. Completion -> main join (airtight).** Each claimant, after the range
function wrote its rows, executes `ldaddal CLAIM_DONE += rows` (release).
Main returns only after `ldar CLAIM_DONE == M`. By (2) chunks are disjoint and
cover `[0, M)`, and only completed chunks are added, so `CLAIM_DONE == M`
implies every chunk was claimed and completed. The `ldar` reading M reads the
last of these RMWs (they are the only writers after main's reset, which is
ordered before them by the `stlr` publish, and the counter only grows); each
increment is an `ldaddal` (acquire read of the previous one, release write),
so the chain carries happens-before from every claimant to main. No add can
belong to an older job: an add follows a successful claim of the job it is
counted in (2), and that job cannot end before the add. The simpler protocol
above breaks exactly this. A worker that never woke for a job claims nothing
and is not waited for. Static mode keeps per-tid `stlr done[t] = G` / `ldar`.

**5. Never a job twice / never a stale job.** A worker latches `my_gen = G`
from the `ldar gen` that started it and acts only when `gen != my_gen`; `gen`
never goes back (coherence), so it enters job G at most once. Within a job it
can claim each chunk at most once (2). Entering G late is harmless (2, 3).
In static mode the original argument holds: main publishes G+1 only after
`done[t] == G` for every t, so `gen` advances one step per job and each
worker runs every generation exactly once with its fields (edge 1).

**6. Worker sleep, lost-wakeup freedom (Dekker 1).** Worker: `ldaddal
waiters +1 ; dmb ish ; ldar gen`; if still `my_gen`, `futex_wait(&gen,
my_gen)`; afterwards `ldaddal waiters -1` and back to polling. Main:
`ldaddal gen ; dmb ish ; ldr waiters`; if non-zero, `FUTEX_WAKE(&gen, all)`.
Store-buffering shape with a full barrier between each side's write and read:
"worker reads old gen AND main reads waiters without this worker" is
forbidden. So either the worker sees G (no sleep) or main wakes. If the
worker has not entered the kernel yet, the futex value check closes the gap:
`futex_wait` compares `gen` with `my_gen` atomically with queuing, and main's
`gen` write precedes its wake, so the wait returns `-EAGAIN` or is queued
before the wake. The worker never trusts a futex return: it always re-polls
with `ldar`. Necessity: the worker side would already be ordered without
the `dmb` (store-release half of `ldaddal` then `ldar` is RCsc-ordered), but
main reads `waiters` with a plain `ldr`, which the model does not order after
the store half of the RMW without a barrier.

**7. Main join sleep, lost-wakeup freedom (Dekker 2).** Main, after its
spin budget: `v = ldar JOIN_WORD ; swpal JOIN_WAIT = 1 ; dmb ish ; ldar
CLAIM_DONE`; if `!= M`, `futex_wait(&JOIN_WORD, v)`; then `stlr JOIN_WAIT = 0`
and back to the spin. The completing claimant (the one whose `ldaddal` makes
`CLAIM_DONE == M`; in static mode every worker after its `stlr done`):
`dmb ish ; ldr JOIN_WAIT`; if set, `ldaddal JOIN_WORD +1 ;
FUTEX_WAKE(&JOIN_WORD, 1)`. (a) SB shape again (`CLAIM_DONE`/`done[t]` vs
`JOIN_WAIT`, full barrier on both sides): either main's re-check sees the
completion (no sleep) or the completer sees `JOIN_WAIT = 1` and wakes. (b) The
wake cannot be lost to the futex value check: main read `v` before writing
the flag (acquire orders it), the completer read that flag write before its
increment (control dependency to a store, plus `dmb`), so the increment is
coherence-after the value `v`; `futex_wait(v)` therefore returns `-EAGAIN`
if it sees the increment, or is queued before the completer's wake. (c)
Stale flags are harmless: a completer that sees an old `JOIN_WAIT = 1` only
bumps the counter and issues a spurious wake; main re-checks after every
return. `JOIN_WORD` is never reset, so a late bump from a previous job (or an
exiting worker) can only turn a later sleep into `-EAGAIN`.

**8. Shutdown.** tp_shutdown: G_s = gen + 1, plain `stop = (1<<32) | G_s`,
`ldaddal gen` (-> G_s), `dmb ish`, unconditional `FUTEX_WAKE(&gen, all)`.
Every worker reaches an `ldar gen` that returns a new value (it was asleep and
is woken, or between its `waiters++` and the syscall and gets `-EAGAIN`, or
polling); at the latest the one returning G_s is followed by a read of the
stop word that sees it (edge 1). The worker acknowledges with `stlr done[t] =
low32(stop)` = G_s, NOT with the generation it just read: with dynamic
claiming a worker can be late for the last job G, read `gen = G`, and then
already see the stop store (which precedes the bump). Acking with the
generation read hangs tp_shutdown (main waits for G_s); `tp_stress` finds
that within seconds (tiny-spin, `-t 33 -r 50`, watchdog reporting stage =
shutdown), and it is kept as planted bug b12. In static
mode (and on x86) it cannot happen because main joins every worker on every
job, so no worker can still latch G at shutdown. Then the worker runs the join-wake check (static `.bss` only, no
stack), and calls `SYS_exit`. Main waits for `done[t] == G_s` for every t with
the same bounded-spin + Dekker-2 sleep path as a static-mode join, then
`munmap`s the stacks and sets `n = 1`. When tp_shutdown returns no worker
will touch its stack or anything tp_init resets; at most a late
`ldaddal JOIN_WORD` / `FUTEX_WAKE` on the never-freed, never-reset
`tp_join` line can still happen (harmless by 7c). x86, by contrast, returns
right after the wake while workers still run on their stacks: fine for the
CLI (`model_free` + `exit_group`; workers touch no model memory after their
last done store), but no re-init and leaked stacks. With the A64 join,
`tp_init` after `tp_shutdown` is supported (stress driver `-r`), and `tp_*`
after `tp_shutdown` runs single-threaded. Not supported (nor on x86): two
`tp_init` without `tp_shutdown`, or concurrent `tp_*` calls.

**9. tp_init.** Resets (`gen`, `stop`, `waiters`, `JOIN_WAIT`, done slots,
`n`, tick budgets) are plain stores before the `clone` that creates each
worker; thread creation orders them before the child's first instruction
(the guarantee pthread_create relies on). After a partial spawn failure `n`
is lowered with a plain store, read by running workers only after a later
publish (edge 1). x86 leaks the stack of a failed clone; A64 unmaps it.

### Diagnostics and isolation builds

- Stress binaries link `A64_TP_DEBUG=1` pools: per-thread state word
  (spinning-for-job / sleeping-on-gen / claiming / computing [lo,hi) / left-job
  / main-spinning-in-join / main-sleeping-in-join / exited ...), last latched
  generation, and a 4096-entry claim log `{gen, tid, tag, lo, hi}`. Cost: one
  plain store per state change (not per poll), one `ldadd` + two stores per
  claim. `asm-llm` never links them; `.text.tpdbg` is garbage-collected.
- `tp_stress` watchdog / mismatch / late-write paths print the job, the
  whole pool state (`tp_dbg_dump`) and, for a mismatch, the differing word
  classified as poison / adjacent-job value / other, plus the claim-log
  entries that covered the differing row. Arenas alternate between two pairs
  so each job's output is re-verified after the next job (late writes).
- `stage=` in the watchdog line: 1 in tp_shutdown (re-init), 2 in tp_init,
  3 inside a job, 4 final shutdown. `last_type=`: 1 matmul, 2 attention.
- Isolation variants `make test-tp-stress-var TPV=...`: `dyn`, `static`,
  `nosleep`, `wsleep`, `jsleep`, each also `-tiny`, and `dyn-nodbg`;
  switches `A64_WORKER_SLEEP=0`, `A64_JOIN_SLEEP=0`.
- Planted bugs: `aarch64/tests/plant_bugs.py`, `make tp-stress-plant`,
  `make test-tp-stress-plant PLANT=<name>`.

### Kernel precondition found by the stress driver

`gqa_attn_range` is thread-safe per head only when `head_dim` is a multiple
of 32: `saxpy_f32_avx2` (as on x86) updates `att_out` in 32-float chunks, so a
head_dim of 8/16/24 makes head h's accumulation overrun into head h+1's
slice. Sequentially this is harmless (head h+1 is zeroed afterwards); with the
pool it is a data race when h+1 belongs to another thread (seen immediately
by `tp_stress` with head_dim 16). x86 has the same race. Real Qwen3
(head_dim 128) and every synthetic model (32, 64) satisfy it; `tp_stress`
uses head_dim in {32, 64, 96, 128}.

### Tuning knobs (assemble time; Makefile passes `--defsym`)

`A64_SPIN_LIMIT` (1000000), `A64_SPIN_US` / `A64_JOIN_SPIN_US` (unset: chosen
at run time, see below; set: that fixed budget in us), `A64_SPIN_US_FIT` (500),
`A64_SPIN_US_OVER` (50), `A64_STATIC_PARTITION` (0), `A64_MM_CHUNK_MIN` (16),
`A64_CHUNKS_PER_THREAD` (4), `A64_ATTN_CHUNK` (1), `A64_POOL` (1: ranges per
thread), `A64_NCH` (4), `A64_STEAL_WIN` (8), `A64_MM_UNIT_SHIFT` (2),
`A64_SPIN_ISB` (0), `A64_TP_PROF` (0). `make ... NAME=value` for
the main build (a stamp file rebuilds `threads.o` when the set changes); the
`build/a64/tiny/` binaries use `A64_SPIN_LIMIT=$(A64_TINY_SPIN)` (2), which
sends nearly every wait through both futex paths. `tp_spin_limit` (.rodata)
exposes the poll cap. Chunk minimum 8/16/32 and chunks-per-thread 2/4/8 were
within noise of each other; the spin budgets are set by the measurements
below.

### Spin budget and usable CPUs

Rule: `U` = usable CPUs = min(CPUs in the affinity mask, cgroup CPU quota).
`tp_init(n)` (after clamping n to [1, 64]) uses 500 us spin budgets when
`n <= U` and 50 us when `n > U`, for both the worker wait and the main-thread
join. Without `-t` the thread count is at most U (and 32), so the default
always gets 500 us.

Measured (Qwen3-0.6B decode tok/s; fixed 50 us / fixed 500 us / automatic):

| case | 50 us | 500 us | automatic |
|---|---|---|---|
| Graviton2, 64 cores, 32 threads | 198.8 | 204.0 | 203.3 |
| Graviton2, 48 threads | 187.5 | 200.2 | 198.7 |
| Graviton2, 56 threads | 180.3 | 197.8 | 195.9 |
| Graviton2, 64 threads | 56.8 | 192.3 | 189.8 |
| Graviton3, 64 threads | 234.8 | 248.5 | 244.9 |
| Graviton4, 64 threads | 259.4 | 291.1 | 279.8 |
| Graviton5, 64 threads | 230.9 | 235.1 | 238.7 |

More threads than cores (`taskset` to 8 cores):

| chip | 12 threads | 16 threads | 32 threads |
|---|---|---|---|
| Graviton2 | 142.3 / 125.7 / 141.2 | 121.9 / 83.3 / 123.2 | 71.7 / 44.6 / 74.7 |
| Graviton3 | 147.1 / 132.6 / 146.8 | 131.0 / 83.7 / 129.2 | 79.8 / 46.7 / 77.6 |
| Graviton4 | 175.4 / 157.5 / 174.0 | 152.7 / 102.9 / 153.0 | 96.7 / 56.2 / 101.2 |
| Graviton5 | 211.9 / 185.5 / 209.6 | 169.6 / 110.0 / 178.7 | 111.8 / 61.4 / 117.1 |

So 500 us is right when every thread has a core (50 us collapses Graviton2 at
full core count), 50 us when they do not (500 us loses up to 45%), and the
automatic choice tracks the better one in both cases. For comparison,
llama.cpp (built without OpenMP) with 12 threads on 8 cores ran at 0.13
tok/s. A container with a CPU quota is the realistic oversubscribed case: its
affinity mask still shows every host CPU.

`tp_usable_cpus` (computed once, cached):
- affinity: raw `sched_getaffinity(0, 1024, buf)` + popcount (failure:
  unknown);
- quota files: cgroup v2 `cpu.max` (`max <period>` = no limit, `<quota>
  <period>` -> ceil(quota / period)); cgroup v1 `cpu.cfs_quota_us` (-1 = no
  limit) with `cpu.cfs_period_us`, same rounding, under both `cpu/` and
  `cpu,cpuacct/`;
- where (`tp_cgroup_cpus`): at the mount root `/sys/fs/cgroup` (what a
  container with its own cgroup namespace sees; `docker run --cpus=4` works
  through this), and in the process's own cgroup and every parent up to the
  root, from `/proc/self/cgroup`: the v2 line `0::<path>` gives
  `/sys/fs/cgroup<dir>/cpu.max`, the v1 line whose controller list holds
  `cpu` gives `/sys/fs/cgroup/cpu<dir>/...` and
  `/sys/fs/cgroup/cpu,cpuacct<dir>/...`, for `<dir>` = the path and each
  parent. This finds a quota set on the host, e.g. `systemd-run --scope -p
  CPUQuota=400%` (measured before the walk existed: that quota was not seen,
  64 threads ran at 11.7-17 tok/s). At most 4095 bytes of
  `/proc/self/cgroup` are read; a line cut there still names an ancestor or a
  missing directory;
- every readable limit counts and the smallest wins; an unreadable or
  malformed file, a zero quota or period, a missing directory: no limit;
- `U` = min(affinity, limit); affinity unknown: 1 (as x86's
  `sys_detect_cpus`).

`A64_SPIN_US` / `A64_JOIN_SPIN_US` given on the build line fix the budgets.
Test hooks, not in the usage text: `--cpus <n>` replaces `U`,
`--cgroup-root <dir>` reads the quota files under `<dir>` instead of
`/sys/fs/cgroup`, `--proc-cgroup <file>` replaces `/proc/self/cgroup`.
`make test-cpus-a64` (`tests/cpus_test.py`, driver `tests/cpus_probe.s`)
covers quota parsing (v2 max, whole and fractional quotas, malformed, v1, v1
-1, both, missing), the path walk (leaf, parent only, smallest of several
levels, v1 `cpu` and `cpu,cpuacct`, missing directories, missing or malformed
proc file), the 500/50 choice, a fixed-budget build, and the default `-t` of
`asm-llm`, each against the harness's own copy of the rule. The x86 engine
(`shared/threads.asm`: upstream's `sys_detect_cpus` count, capped in
`tp_init` by `tp_cgroup_cpus`) and the server (`server/cpus.go`) compute the
same `U`.

### Differences from the x86 pool

- The same ranges per thread, chunks, steals and completion by rows as the
  x86 pool, without its L3-domain and SMT ranking (Graviton has one of each);
  the shared claim word and the static partition behind switches.
- Bounded spins with a timer budget on both sides, chosen from the usable CPU
  count, and a main-thread join futex (x86, upstream 66c4ed5: a spin count
  chosen from the pool size against the available CPUs, then `sched_yield`
  in the join; workers spin, then futex).
- `clone` flags are x86's `CLONE_THREAD_FLAGS | CLONE_SYSVSEM`: qemu-user's
  `do_fork()` returns EINVAL for a `CLONE_VM` clone without the full glibc set
  (VM|FS|FILES|SIGHAND|THREAD|SYSVSEM). CLONE_SYSVSEM only shares SysV
  semaphore undo state, which nothing uses. (With x86's exact flags the pool
  silently runs single-threaded under qemu: `n` drops to 1.)
- tp_shutdown joins the workers and unmaps their stacks (8).
- 128-byte line stride.
- Both pools have `tp_set_cpus`, `tp_set_cgroup_root`, `tp_set_proc_cgroup`
  (main test hooks) and `tp_cgroup_cpus`. The x86 automatic count is
  computed inside `tp_init` (upstream's code); A64 has `tp_default_threads`
  and `tp_usable_cpus` for it (main.s needs the count before `tp_init`, for
  the kernel choice). A64 only: `tp_get_nthreads`, `tp_get_spin_us`,
  `tp_affinity_cpus`, `tp_spin_limit` (drivers).

### Default thread count

Without `-t`, or with `-t 0`, both engines run one thread per usable CPU
`U` ("Spin budget and usable CPUs": the affinity mask capped by the cgroup
CPU quota), at most 64 (MAX_THREADS), SMT or not: a TIE engine runs in
a container or a VM of its own, so it uses every CPU, and a setup where more
CPUs decode slower is fixed rather than left with idle cores (the x86 pool's
attention split by L3 domain, BENCHMARKS.md "x86, every CPU"). Upstream's cap
of 32 is gone. Under a quota
(`docker run --cpus=N`) N threads beat N - 1 by 10 to 35%, and by 1 to 24%
with another process busy in the cgroup (BENCHMARKS.md, "Under a CPU
quota").

Upstream's rule (66c4ed5) was min(32, max(1, A - 1)) everywhere, A = the
affinity CPU count. Measured with `scripts/load/ctxbench.sh` (BENCHMARKS.md,
"Default thread count"): every CPU is faster on a 4- and a 16-vCPU Graviton
(decode and prompt) and on a 16-vCPU Zen 4 without SMT (prompt +4 to 10%);
on a Sapphire Rapids c7i.4xlarge (8 cores, 16 hardware threads) 15 threads
first beat both 16 and 8; after the x86 pool change (543b328) 16 beat 15 in
11 of 12 measurements (Qwen3-0.6B decode with 2,000 tokens in the cache:
-3%). `--cpus` (test hook) counts as given. The two engines print the same
`threads=`.
`docker run --cpus=4` gives 4 threads. `-t N` (N > 0) is clamped
to [1, 64] with signed compares on both, and `threads=` prints the pool
size. Usage line (both): `-t <threads>  Thread count (default: auto)`. The
server passes the same count explicitly when `THREADS` is 0. Measured
before the merge, with the earlier rule (all usable CPUs):
`docker run --cpus=4` of the amd64 eval image ran 32 threads at 0.28 tok/s
before any automatic count existed on x86; the arm64 image picked 4 threads
by itself. `make test-threads-x86` (`tests/x86_threads_test.py`) checks the
x86 default under fake cgroup trees, `--cpus`, `taskset` and fake
topologies (`--placement-test` with `-t 0` prints `auto: <n>`).

### Pool tests

- e2e matrix: 151 single-run cases plus 99 thread-determinism cases:
  for each shape s1/s2/s3, `greedy` (`--dump-logits`), `sample`, and `chat`
  (paced stdin, 0.25 s per line, so the pool sleeps on the futex between
  turns) at `-t 1 2 3 4 5 7 8 16`, plus `short` at those and `-t 64`. Recording
  asserts the x86 outputs of each group are identical.
- `tp_stress`: header of `tests/tp_stress.s`; Makefile `test-tp-stress-a64`
  (one configuration from `TP_*` variables) and `test-tp-stress-a64-all`
  (preset). Hangs are caught by a watchdog THREAD (nanosleep, no signals: a
  signal would interrupt a stuck `futex_wait` and the re-check loop would
  silently recover: a SIGALRM-based watchdog hides a planted missing-wake
  bug).
- `soak-a64`: e2e.py `soak`, see the e2e.py docstring.

## Exact and fast kernels (`A64_EXACT`, `Q8_VARIANT`)

Since December 2026 exact mode is the A5 arithmetic for Q8 and Q4-A5 for Q4 (docs/VERIFICATION.md "What exact means"), on both engines. The x86-order kernels described below ("exact" variant, the Q4 "Exact arithmetic (x86 order)") are history: an `A64_EXACT=1` build runs a plain one-row A5 kernel (`q8e_range_x`) and the plain Q4-A5 kernels, and the dual binary runs every mode on the fast object, with `--exact` turning q4kb off. Exact and fast output now differ only for Q4_K prompt chunks read by q4kb. Qwen3.5 models use q4kb too; the x86 Qwen3.5 build, which reads a prompt one token at a time, gives the same tokens the same arithmetic (q4kf for one token), so the bytes match.


`matmul_q8_0_range` exists in two modes, chosen at assemble time with
`--defsym` (upstream's `FAST_Q8` convention):

- `A64_EXACT=1`: the kernel that is bit-exact with x86 for any weight byte
  including -128. `make
  test-kernels-a64` and `make test-e2e-a64` always build and test this mode
  (`build/a64/exact/`, `build/a64/kt_a64`, `build/a64/test_math`), whatever
  the default is. `matmul.s` assembled without any `--defsym` is exact.
- `A64_EXACT=0`: fast kernels, `Q8_VARIANT=rt` (default: run-time
  selection, below) or a fixed variant `Q8_VARIANT=n`. Contract: weight bytes
  in [-127, 127] (what the exporter writes).
- Unset (the Makefile default): both, in one binary (`build/a64/dual/`,
  `mmdual.s`), chosen at run time with the x86 flags and meanings: `--exact`
  (default), `--fast`, `--fast-prompt`. `matmul.s` is assembled twice with
  `A64_DUAL` (the data the rest of the engine reads directly, `q8b_n`,
  `q8b_out`, `q8_prefer_mmla`, `q4kb_off`, is left to `mmdual.s`), every
  defined global renamed `mx_*` / `mf_*`, and `mmdual.s` routes each name the
  engine takes from `matmul.o`: kernels by the current phase (`mm_prompt`,
  called where x86 calls `q8_prompt`: prefill start / end / cancel, worker
  slots, prompt chunks of SCORE / POINT runs), start-up and load-time calls
  by the mode. `--fast-prompt` keeps the file layout that the exact kernels
  read: the fast object runs `r2pf512` / `q4r1`, no interleaved copies, no
  NUMA copy. One-mode builds take only their own mode (other mode flags:
  exit 1). `make test-dual-a64` checks each mode against the one-mode builds.

Builds (only `matmul.o` depends on the mode; it is assembled per mode into its
own directory, so modes cannot mix):

| path | contents |
|---|---|
| `build/a64/asm-llm` | the `A64_EXACT`-selected binary (both modes when unset; relinked when the mode changes) |
| `build/a64/dual/asm-llm` | both modes (the default) |
| `build/a64/exact/asm-llm`, `build/a64/fast/asm-llm` | both modes side by side (`inference-a64-exact`, `inference-a64-fast`; fast uses `Q8_VARIANT`) |
| `build/a64/rt/asm-llm` | the run-time selection build, whatever `Q8_VARIANT` is |
| `build/a64/var/{asm-llm,q8_bench,kt_a64}-vN` | every variant in `Q8_VARIANTS` (`make a64-variants`); `q8_bench-exact` too |

Targets: `test-fast-kernels-a64`, `test-fast-e2e-a64`, `test-fast-a64` (both),
`test-fast-bugs-a64` (planted bugs), `test-a64-modes` (exact golden tests +
fast tests), `check-a64-clang` (assembles every build and variant with clang).
All comparison scripts are python3 stdlib only; native runs use
`A64_PREFIX= A64_RUN=`.

### Variants

Ops are instructions per 32-byte block per row in the inner loop (ldp = 1),
excluding the per-128-byte loop overhead (~13 instructions: scale loads and
fp16 convert, fmul, prefetch, pointer and counter updates).

| v | change | ops/32 B | family |
|---|---|---|---|
| exact | abs/cmlt/neg/bit sign fix-up, 2 int lanes | 18 | x86 |
| 1 | plain `sdot`, two int32x4, two scvtf, two fmla (x86 float order) | 10 | x86 (byte-identical in contract) |
| 2 | both sdots into one int32x4, one scvtf, one fmla into acc[b%4]; prefetch as exact | 7 | A2 |
| 15 | V2 arithmetic, 2 rows per pass sharing each x load, software prefetch of each row stream 512 B ahead of its weight pointer + each row's scale area once per pass (DEFAULT) | 6.5 (+0.5 prfm) | A2 |
| 16 | as 15 with 4 rows per pass, 256 B ahead | 6.25 (+0.5 prfm) | A2 |
| 19 | per 128 B an addp tree reduces the 4 block int vectors to one int32x4 of block totals, one scvtf, one lane-wise fmla; 4 rows per pass, 256 B prefetch | 5.5 (+0.5 prfm) | A5 |

Families {1}, {2, 15, 16}, {19} are byte-identical internally: multi-row
passes keep independent accumulators per row and run the single-row
instruction sequence per row; leftover rows take the single-row path of the
same family. Variant numbers are those of the native measurements.

Measured natively (Apple M5 P-core, one thread, real Qwen3-0.6B, decode
tok/s, median of 5): exact 45.8; V1 75.5; V2 77.5-78.3; 2/4-row passes with
the exact kernel's prefetch scheme 74.7 / 67.6 (A5 4-row 63.7); with per-row
software prefetch: 2 rows 256 B 91.3, 2 rows 512 B 91.8 (V15), 4 rows 256 B
92.0 (V16), 4 rows 512 B 88.6; V2 prefetching the next row 80.3; llama.cpp
81.3-83.2. In cache (q8_bench) multi-row wins without prefetch; streaming from
DRAM, more concurrent streams per core defeat the hardware prefetcher unless
each stream is prefetched explicitly. Measured and removed: no prefetch,
prefetch w+1024, 8-block unroll, post-increment addressing, 64-byte loop
alignment, cumulative int accumulators without `movi`, A5 with 1/2 rows,
multi-row without software prefetch, next-row prefetch for one row.

Prefetch note: the exact kernel (like x86) prefetches `s_cur + b_q`. In the
v2 layout `row_stride = K + K/16`, so that address is first the row's own
scale area and then the next row's weights shifted back by K/16 bytes: the
next row's last K/16 weight bytes and its scale area are never prefetched,
and its scales are prefetched only in the iteration that already loads them.
(A next-row variant fixing this gained ~3% at one row; the per-row-stream
prefetch of the multi-row variants is what pays.)

### Tunable build (`Q8_VARIANT=0`, `make tune-a64`)

For native parameter sweeps: the memory walk comes from `Q8T_*` assemble-time
symbols (list and defaults in the matmul.s header of the variant block):
rows per pass, arithmetic family, software prefetch distance / hint / step,
per-pass scale prefetch, next-pass prefetch, the legacy x86-style prefetch of
the one-row path, and a 4- or 8-block inner loop (8 = the 128 B group body
twice per iteration, an odd group count peeled first; no cross-group
scheduling). Only prefetches and loop shape change, so every configuration is
byte-identical with its family (V2 for A2, V19 for A5). Defaults reproduce V2;
the V15/V16/V19 parameter sets assemble to the identical `.text`.

    make tune-a64 TUNE_NAME=<name> TUNE="Q8T_R=1 Q8T_PFD=512 Q8T_LEGACYPF=0"
    -> build/a64/tune/<name>/{asm-llm,q8_bench}   (only matmul.o per name)

`make test-tune-a64` checks the `.text` identities and runs `fast_kernels.py`
(parts A and B, `--tuned`) on `TUNE_TESTS` (R 1/2/4, both families, unroll 8,
all hints, next-pass and scale prefetch); `check-a64-clang` assembles them
with clang.

### Interleaved repack (`Q8T_REPACK=1`, tunable build only, default off)

`aarch64/q8il.inc`. The loader ("Streaming loader") writes every matrix that
the transformer passes to `tp_matmul_q8_0` (fused QKV, o_proj, fused gate/up,
down_proj per layer, then the tied embedding as the LM head) in the
interleaved layout as it reads it, with the kernel's repack function
(`q8_layout`), into memory with `madvise(MADV_HUGEPAGE=14)` when `Q8T_THP=1`
(14 and `__NR_madvise` 233 come from the asm-generic uapi headers), and adds
`{W, W}` to a table. `matmul_q8_0_range` looks W up in that table. The table
is written before `tp_init` and is read-only afterwards. A miss (test
drivers, the stress driver) takes the plain A5 path. The embedding lookup
unpacks its row from the interleaved matrix (`q8_emb_row`). Every other
build links stubs that say "file layout", so the shared objects call them
unconditionally. `q8_register` (a copy of a matrix that is already in
memory) remains for `q8_bench`.

Layout: each group of 4 rows is K/32 blocks of 128 + 4*ss bytes (ss = 2 for
fp16 scales, 4 for fp32). Block b holds its 128 weight bytes, chunk c
(Q8T_IL = 8/16/32 bytes) of row r at (c*4+r)*IL, then the four rows' scales
in the file format, row r at 128 + r*ss. Storing the scales inline after
each block's weights removes a second memory stream: the kernel reads one
stream per group. The alternative layout, all scales after the group's
weights (at 4K), is a second stream that restarts in every group; on
Neoverse V1 with Qwen3-1.7B at one thread its profile shows 62% of cycles
stalled in the back end and 29% of the time on the scale load alone, and
llama.cpp is then faster at one thread on every ARM machine, by up to
26-29% on Graviton3 with the larger models. Measured on one Graviton3 instance, Qwen3-1.7B, one thread:
11.6 tok/s with the scales after the group, 14.6 inline, same output bytes.
Software prefetch of a separate scale stream recovers about half of that
difference, prefetching the weights further ahead nothing. The group stride
is 4 * row_stride. When M is not a multiple of
4, the last group is padded with zero rows; their outputs are computed and
discarded. A range may start or end inside a group: the kernel computes the
whole group and stores only the rows inside [r0, r1), so any [r0, r1) works.
The extra memory equals the Q8 weights once more (tied embedding included).

Kernels (A5 arithmetic, rows across the 4 lanes): per block, an exact int32
total per row (IL 8: activation chunks are dup'd, then sdot, or smmla with
`Q8T_MMLA=1` via `.arch_extension i8mm`; IL 16/32: one sdot accumulator per
row, then an addp tree), one scvtf, and a lane-wise fmla into F[b%4] (tail
blocks go into t). The result is ((F0+F1)+(F2+F3))+t. Per lane this is V19's
per-row operation sequence, so the output bytes are identical to V19. Checked
by `test-tune-a64` (configs il8-mmla, il8-sdot, il16-sdot, il32-sdot with
`Q8T_REPACK_TEST=1`: an unregistered W is repacked per call into a scratch
buffer, single-threaded drivers only) and by `test-repack-e2e-a64`
(`same_bytes.py`: the whole e2e matrix, byte-identical to the V19 engine).

### Run-time kernel selection (`Q8_VARIANT=rt`, the default fast build)

`matmul.s` with `Q8_RTSEL=1` (`build/a64/fast/` when `Q8_VARIANT=rt`, and
always `build/a64/rt/`) assembles five A5 kernels from the same macros as the
tunable build, plus `q8il.inc` twice (IL 16 sdot, IL 8 smmla) and
`q8sel.inc`:

| name | walk | same as tunable |
|---|---|---|
| `r1legacy` | one row, x86-style prefetch (V2 walk) | `Q8T_ARITH=5` |
| `r1none` | one row, no software prefetch | `Q8T_ARITH=5 Q8T_LEGACYPF=0` |
| `r2pf512` | two rows, 512 B per row stream, scales once per pass (V15 walk) | `Q8T_ARITH=5 Q8T_R=2 Q8T_PFD=512 Q8T_PFSCALE=1` |
| `il16sdot` | 4-row interleaved copy made at load, sdot | `Q8T_REPACK=1 Q8T_IL=16 Q8T_THP=1` |
| `il8mmla` | same, smmla (only with `HWCAP2_I8MM`) | `Q8T_REPACK=1 Q8T_IL=8 Q8T_MMLA=1 Q8T_THP=1` |

All are A5, so they give V19's bytes on every input, at every thread count
(checked, see below). `matmul_q8_0_range` is a dispatcher: if the copy table
(`q8_tab`) has W, it jumps to the selected kernel's function for the copy,
otherwise to its function for a plain matrix (the interleaved kernels fall
back to `r2pf512`, which only test drivers and the stress driver reach).

Startup (`main.s`, after argument parsing, before `model_init`):
`q8_rt_init(hwcap2, threads, forced, midr_override)`. `threads` is `-t`
clamped to [1, 64] as `tp_init` does. MIDR_EL1 is read from
`/sys/devices/system/cpu/cpu0/regs/identification/midr_el1` (unreadable: 0,
which matches no row). HWCAP2 comes from the auxiliary vector (`AT_HWCAP2` =
26, `HWCAP2_I8MM` = 1 << 13); smmla never runs without it: `--kernel il8mmla`
then exits with status 4 and a message, and a table row that picks `il8mmla`
gets `il16sdot`. The interleaved layout (and `MADV_HUGEPAGE`) is used only
for `il16sdot` and `il8mmla`. The table is `q8_sel_tab` in `q8sel.inc`:

| CPU (MIDR implementer / part) | AWS | kernel |
|---|---|---|
| Arm 0x41 / Neoverse N1 0xd0c | Graviton2, Ampere Altra | `il4sdot` at <= 16 threads, else `r1legacy` |
| Arm 0x41 / Neoverse V1 0xd40 | Graviton3 | `il16sdot` |
| Arm 0x41 / Neoverse V2 0xd4f | Graviton4 | `il16sdot` at <= 8 threads, else `il8mmla` |
| Arm 0x41 / Neoverse V3 0xd84 | Graviton5 | `il8mmla` |
| Apple 0x61 / any | - | `il16sdot` |
| Qualcomm 0x51 / Oryon 0x001 | - | `il8mmla` (user report, issue #3) |
| anything else, unreadable MIDR | - | `r2pf512` |

With prompts read in chunks (the default, [USAGE.md](../docs/USAGE.md#prompts-in-chunks-batched-decode);
`q8_prefer_mmla`, cleared when they are off), a row's `il16sdot` becomes `il8mmla` on a CPU with
i8mm, because `il8mmla` has its own batched kernel (`q8b_range`); the
other kernels read chunks through `q8b_plain`. A forced
`--kernel` still wins.

The rows come from native sweeps of the forced kernels with the inline-scale
copy (decode tok/s, 64-vCPU instances, median of 3 interleaved rounds; the
last column is the table's choice):

| chip | model | threads | r1legacy | r1none | r2pf512 | il16sdot | il8mmla | table |
|---|---|---|---|---|---|---|---|---|
| Graviton2 | 0.6B | 1 | 25.3 | 20.3 | 19.5 | 28.0 | - | il16sdot |
| | | 8 | 149.0 | 121.6 | 119.6 | 150.1 | - | il16sdot |
| | | 16 | 195.1 | 178.3 | 179.3 | 194.7 | - | il16sdot |
| | | 32 | 195.4 | 199.9 | 196.8 | 196.9 | - | r1legacy |
| | | 64 | 182.9 | 184.3 | 180.6 | 182.2 | - | r1legacy |
| | 1.7B | 1 | 10.2 | 6.1 | 6.9 | 10.3 | - | il16sdot |
| | | 8 | 60.6 | 41.9 | 45.2 | 58.4 | - | il16sdot |
| | | 16 | 78.9 | 69.4 | 70.3 | 80.0 | - | il16sdot |
| | | 32 | 79.4 | 80.4 | 79.0 | 79.4 | - | r1legacy |
| | | 64 | 78.7 | 77.5 | 77.6 | 77.8 | - | r1legacy |
| Graviton3 | 0.6B | 1 | 32.9 | 32.8 | 26.9 | 41.5 | 41.3 | il16sdot |
| | | 8 | 174.8 | 172.3 | 160.9 | 199.1 | 201.1 | il16sdot |
| | | 16 | 234.3 | 236.9 | 225.6 | 242.1 | 235.4 | il16sdot |
| | | 32 | 257.0 | 240.6 | 261.7 | 261.3 | 259.4 | il16sdot |
| | | 64 | 237.6 | 245.9 | 248.0 | 240.6 | 243.5 | il16sdot |
| | 1.7B | 1 | 8.5 | 10.1 | 9.5 | 15.0 | 14.9 | il16sdot |
| | | 8 | 54.7 | 62.2 | 57.8 | 80.1 | 71.4 | il16sdot |
| | | 16 | 81.4 | 87.2 | 86.5 | 97.6 | 97.5 | il16sdot |
| | | 32 | 101.1 | 96.2 | 101.4 | 110.8 | 110.7 | il16sdot |
| | | 64 | 113.4 | 111.5 | 117.2 | 117.2 | 117.8 | il16sdot |
| Graviton4 | 0.6B | 1 | 36.5 | 37.5 | 33.2 | 39.3 | 38.9 | il16sdot |
| | | 8 | 198.3 | 205.8 | 188.3 | 205.7 | 206.9 | il16sdot |
| | | 16 | 283.0 | 280.6 | 262.6 | 283.6 | 284.8 | il8mmla |
| | | 32 | 339.3 | 336.4 | 322.1 | 338.2 | 338.4 | il8mmla |
| | | 64 | 281.7 | 281.4 | 267.4 | 274.8 | 264.9 | il8mmla |
| | 1.7B | 1 | 13.4 | 13.3 | 10.8 | 14.2 | 14.2 | il16sdot |
| | | 8 | 78.1 | 77.5 | 67.6 | 82.4 | 78.9 | il16sdot |
| | | 16 | 128.0 | 119.4 | 109.9 | 122.3 | 121.1 | il8mmla |
| | | 32 | 158.4 | 160.7 | 145.2 | 146.2 | 163.5 | il8mmla |
| | | 64 | 146.6 | 149.3 | 145.9 | 144.6 | 144.2 | il8mmla |
| Graviton5 | 0.6B | 1 | 54.7 | 53.6 | 50.4 | 55.8 | 54.7 | il8mmla |
| | | 8 | 269.4 | 264.5 | 254.9 | 264.9 | 261.6 | il8mmla |
| | | 16 | 349.2 | 345.5 | 342.2 | 286.3 | 282.6 | il8mmla |
| | | 32 | 344.0 | 327.9 | 329.8 | 278.6 | 283.5 | il8mmla |
| | | 64 | 237.9 | 232.6 | 239.3 | 233.1 | 240.4 | il8mmla |
| | 1.7B | 1 | 15.8 | 15.8 | 12.9 | 19.6 | 19.6 | il8mmla |
| | | 8 | 103.9 | 103.2 | 80.0 | 104.2 | 103.6 | il8mmla |
| | | 16 | 149.2 | 150.2 | 125.1 | 129.7 | 129.7 | il8mmla |
| | | 32 | 143.4 | 144.4 | 152.5 | 129.3 | 128.6 | il8mmla |
| | | 64 | 136.8 | 136.4 | 135.1 | 128.4 | 127.3 | il8mmla |

The table is not the best kernel at every point (Graviton4 at 64 threads):
rows have one threshold, and several differences are within run-to-run
noise. The Graviton5 interleaved figures of this sweep are on huge pages
under the NUMA interleave policy; with 4 KiB pages (below, "NUMA weight
copy") `il8mmla` decodes as fast as `r1none` or faster on the same machine
type (c9g.16xlarge, 16 threads: Qwen3-0.6B 284 against 264 tok/s, Qwen3-1.7B
138 against 130, `r1none` with prompt chunks off) and reads prompts 5 times
as fast (1936 against 372), so the row is `il8mmla` throughout. The Apple row comes from an M5 Linux VM, 1 to 12 threads,
Qwen3-0.6B and 1.7B: `il16sdot` 95 / 261 / 321 / 320 and 34.5 / 99 / 118 /
128 tok/s at 1 / 4 / 8 / 12 threads against 89 / 221 / 290 / 324 and 28.1 /
79 / 112 / 124 for `r2pf512`. Change a row, not the code, when new measurements disagree.

CLI (fast default build only): `--kernel <name>` forces a kernel (unknown
name: message listing the names, exit 1); `--midr <hex>` replaces the sysfs
value (a test hook for the table). Matrices with 4-bit weights have their own
kernels, a second pair of table columns and `--q4-kernel` ("Q4 weights"). The decode statistics line gets
`, kernel=<name>` after `threads=<T>`. Other builds (exact, named variants,
tunable) reject `--kernel` (exit 1), ignore `--midr`, and print no kernel
name, so the exact build's output is unchanged. Neither flag is in the usage
text (the usage cases compare it with x86).

The fixed builds stay as they are: `Q8_VARIANT=n` and `make tune-a64` are the
measurement tools.

Tests (`make test-rt-a64`): `test-rt-sel-a64` (`rt_sel.py sel`: the table
through `--midr` at several thread counts including the clamps, forced
kernels, the sysfs fallback, the error exits, and under `qemu -cpu
neoverse-n1`, which has no i8mm, the `il8mmla` refusal and the V2 fallback);
`test-rt-kernels-a64` (`fast_kernels.py` parts A and B on `kt_a64` forced to
each kernel by `tests/kt_sel.s`; the interleaved kernels repack unregistered
matrices per call; each must be byte-identical with V19);
`test-rt-e2e-a64` (`rt_sel.py e2e`: the whole e2e matrix on the V19 engine
and on the rt engine with `--kernel` for every kernel and without it; stdout,
exit code, dump files and stderr identical after removing the kernel suffix).
`test-rt-plant-a64` plants a bug in `il16sdot` only and requires both tests
to fail for it and pass for the other kernels.

### NUMA weight copy (run-time selection build)

On a 2-node Graviton5 the weights sit in one node's page cache (the model
file): without any spreading the machine plateaued at about 228 tok/s at 32
threads, and with everything bound to one node at about 230. `numactl
--interleave=all` around the engine lifted that to about 303. The engine
does the equivalent itself, so no wrapper is needed.

Measured with the engine's own copy (2-node Graviton5, decode tok/s, copy
off / on): 1 thread 49.7 / 46.1, 2 threads 88.5 / 83.0, 3 threads 104.2 /
119.6, 4 threads 129.8 / 147.0, 8 threads 196.7 / 241.8, 16 threads 191.2 /
320.4. The copy costs 6-7% at one and two threads and wins from three up,
hence the thread threshold of the automatic rule: at least 3 threads.
llama.cpp on the same machine: 193.8 tok/s at 16 threads, 284 under `numactl
--interleave=all`.

- `q8_numa_init(mode, list)` (main.s, before `model_init`): counts the nodes
  in `/sys/devices/system/node/online` ("0", "0-1", "0,2-3"; unreadable =
  none) and keeps a mask of nodes 0..63. On by default only when more than
  one node is online and the thread count (`-t` clamped to [1, 64], or the
  default) is at least `Q8_NUMA_MIN_THREADS` (3, q8sel.inc);
  `--numa-interleave=0` / `=1` override both conditions. `--numa-online
  <list>` replaces the sysfs text (test hook). Other builds reject
  `--numa-interleave` (exit 1).
- `q8_load_policy` around the load (`ld_linux_load`, single-threaded, before
  `tp_init`): when on, `set_mempolicy(MPOL_INTERLEAVE = 3, mask, 65)`
  (aarch64 syscall 237; maxnode 65 = 64 mask bits), then the loader
  allocates the model and writes it, then
  `set_mempolicy(MPOL_DEFAULT, NULL, 0)`. The policy is the calling thread's;
  pages are placed when they are first written, so the weights are
  interleaved and later allocations (KV cache, worker stacks, activations)
  are not. A failing call (ENOSYS, EPERM, EINVAL: qemu-user, restricted
  containers) is ignored: the model is loaded with the default policy.
- This is no longer a copy: the loader's memory is the only place the
  weights are, for plain and interleaved kernels alike, so the placement
  costs no memory. (Before the loader, the file was mapped, the weights
  were copied under the policy and the file pages of the copied layer
  matrices were released; the measurements above are from that
  arrangement. The placement itself is the same: anonymous pages first
  touched under the interleave policy.)
- Page size: with the placement on, `q8_layout` returns no huge-page
  request, so the weights block of an interleaved kernel (Q8 or Q4) is
  not given `madvise(MADV_HUGEPAGE)`; with it off, as on one node, it is.
  Huge pages under the interleave policy put each 2 MiB of a matrix on one
  node. c9g.16xlarge (two nodes), `il8mmla`, 16 threads, 512-token prompt,
  median of 3, prompt / decode tok/s, huge pages / 4 KiB pages: Qwen3-0.6B
  1937 / 223 and 1936 / 284, Qwen3-1.7B 895 / 117 and 901 / 138 (the same at
  32 threads and 2000-token prompts). c9g.4xlarge (one node), Qwen3-0.6B,
  16 threads: 1782 / 154 and 1800 / 145. Measured by turning THP off for
  the system (`never`), which is what 4 KiB pages look like to the engine.
  The Graviton4 sizes measured (c8g.4xlarge, c8g.16xlarge) are single-node,
  so the rule does not change them; on a machine with two nodes and another
  chip (two-socket Graviton4 sizes) it applies the same way, not measured.
- `q8_tab` is kept sorted by W and the dispatcher does a binary search
  (113 entries for Qwen3-0.6B with an interleaved kernel). With a plain
  kernel the table is empty.
- Single node, option not forced: no system call.

### One copy of the weights

The model file is not mapped. The loader reads each tensor once, into the
layout its kernel uses, so the resident size is the same for every kernel:
about the file size (the interleaved Q4_K layout is 2.8% larger than the
file's matrices), where the copying kernels used to keep the embedding twice
(copy for the LM head, file pages for token lookups). Under Linux the
tokenizer's merge table (8 MiB, sparsely used) is mapped from the file
rather than read, so its untouched pages stay out of the resident size as
before.

Measured under qemu-user on the 74.2 MB fixture (`gen_synth_model.py
--shapes rss`), peak RSS of an 8-token run (`ru_maxrss`, emulator included),
the build before the loader against this one: `r2pf512` 72.4 / 73.2 MB;
`r2pf512` with `--numa-interleave=1` 112.1 / 73.2 MB; `il16sdot` 112.3 /
78.2 MB (the 8 MiB scratch buffer is part of the peak). Not measured on
hardware: the earlier hardware figures (Qwen3-0.6B: 631 MB without a copy,
849 MB with one) are from the mapped arrangement.

What changed for the plain kernels: the weights are anonymous memory read at
start, where they were file pages faulted in on first use. A run reads the
whole file before its first token; two processes on the same file no longer
share the weights; the page cache holds the file as well until the kernel
reclaims it. Not measured: start-up time on hardware.

`make test-rss-a64` (`tests/rss_test.py`, model from `gen_synth_model.py
--shapes rss`: 12 layers of 1.9 MB next to a 41 MB embedding) starts the
engine as a worker, waits for READY and reads VmRSS / VmHWM from
`/proc/<pid>/status`: for the NUMA placement (r2pf512, r1legacy), il16sdot
(with and without it) and il8mmla, idle RSS is within 5% of the file size of
the plain kernel's, the peak is at most the idle size plus the scratch
buffer, and the output of a single-shot run is the plain kernel's.

Tests: `make test-numa-a64` (`rt_sel.py numa`: peak RSS the same with and
without `--numa-interleave=1` for r1none, r2pf512 and il16sdot; under qemu
`-strace` that set_mempolicy is called as interleave then default exactly
when on, for the auto rule through `--numa-online` at -t 1, 2, 3, 8, 16 and
for the overrides; the exact build's refusal; then the e2e matrix with
`--numa-interleave=1` for every kernel and without `--kernel`,
byte-identical with V19). Not tested here: real placement across nodes
(qemu-user has no set_mempolicy; the host has one node), and the mask bits
themselves beyond the node count.

### Row independence (hard rule for every fast variant)

The float result of a row depends only on that row's bytes and on
`q8_xq`/`q8_xs`, never on r0, r1, the row's position in the range or the
other rows in a pass. So output is byte-identical across thread counts and
any dynamic chunking of rows. Checked by `fast_kernels.py` part B.

### Error bound (kernel, derived)

For a row let `s_b = fl(ws_b * xs_b)` (computed identically by all modes) and
`d_{b,j}` the exact int lane dots (8 lanes of 4 products per block). All
modes compute the same real `S = sum_b s_b * sum_j d_{b,j}`: integer parts
(sdot, addp) are exact and every block total is < 2^24, so scvtf is exact.
The float part sums terms `D * s_b` (D = a partial integer sum) with fmla
(one rounding, product exact) and fadd/faddp (one rounding each). With `h`
the most roundings any term sees and `N` the number of rounded operations:

    |computed - S| <= gamma_h * T + N * 2^-150
    T = sum_b |s_b| * sum_j |d_{b,j}|,  gamma_h = h*u/(1-h*u),  u = 2^-24
    h <= ceil(nb/4) + 8,  N <= 8*nb + 16
    |fast - exact| <= 2 * gamma_h * T + 2 * N * 2^-150

(`N * 2^-150` covers gradual underflow.) Rows whose exact result is not finite
or where `T * (1 + gamma_h)` overflows float32 are excluded from the bound
check and counted. Observed worst case: 0.15 of the bound (A2), 0.20 (A5).

### Fast-mode tests

- `fast_kernels.py` part A: matmul golden records whose processed rows have
  no -128 weight (448 of 658; rows outside [r0, r1) may hold -128, they are
  never read). V1 byte-identical with the golden; others within the bound;
  families byte-identical; rows outside the range untouched.
- Part B: random in-contract matrices (K from 32 to 16384 incl. tails,
  v1/v2, M up to 37, a saturated all-±127 matrix); each row alone, the whole
  range, every length 1-9 at offsets 0-3 and end-aligned, random, empty and
  reversed ranges: every row byte-identical with its single-row result; V1 ==
  exact; bound vs exact.
- `fast_e2e.py`: non-numeric cases (no statistics line in the golden stderr:
  usage, errors, argument parsing, chat command handling without inference)
  byte-identical under the e2e.py rules. Numeric cases: exit code and line
  counts; `--dump-logits` within `TOL = 0.04 * max|L_exact|` (an EMPIRICAL
  bound: a rounding change can flip one `quantize_x_q8_0` rounding of an
  activation, which is not small in the kernel bound's sense; worst observed
  0.0076 * max|L| on the 1-3 layer models; the 28- and 36-layer models s4 /
  s5 amplify it to 0.047 * max|L|, so TOL is multiplied by max(1, n_layers /
  12)); a differing output must be a near tie: the first
  differing generated token (chat turns are replayed from the printed tokens
  and checked against `ctx=N`) is reproduced with `--tokens ... --dump-logits`
  on both builds; its logits must be within TOL and, for greedy cases, the
  exact top-2 margin must be <= 2*TOL.
- `plant_bugs.py`: six mutants of `matmul.s` (wrong row accumulator in the
  2-row pass, tail dropped in the 4-row pass, fp16 scales read as fp32,
  grouping-dependent reduction order, activation scale pointer not rewound
  per row, V1 hi/lo mix-up); each must fail the kernel tests and, where the
  bug is numeric, the e2e test.

### x86 fast mode (`--fast`)

The x86 engine's `--fast` (`shared/matmul_fast.inc`) runs the A5 arithmetic
above for Q8_0 matrices, so it prints the ARM fast build's bytes. Per row and
token: exact block totals (true signed products, -128 included: the u8
operand of `vpdpbusd` is w + 128, the accumulator starts at -128 times the sum
of the 4 x bytes; AMX `tdpbssd` is s8 x s8), `F[b % 4]` fused multiply-adds
for whole 128-byte groups, `t` for tail blocks in order, `((F0+F1)+(F2+F3))+t`
with t added when it is 0. x86 produces the x86 default NaN itself, which is
what the ARM build maps its own to.

| kernel | used for | per call |
|---|---|---|
| `q8f_row` | reference; rows and tokens the others leave; K with a tail | one row, one token |
| `q8f_range4` | 1 token, K a multiple of 128 | 4 rows per pass; the 16 block totals of a group from one shuffle-and-add tree over 8 `vpdpbusd` results |
| `q8f_vnni_range` | prompt chunks without AMX, K a multiple of 128 | one row, 4 tokens per pass, the same tree |
| `q8f_amx_range` | prompt chunks with AMX-INT8 | tiles of 16 rows x 16 tokens: per 32-byte block one `tdpbssd` from 0 gives the 256 totals; 4 C tiles in flight, then per row F0..F3 in registers over a chunk of 16 blocks |

AMX needs CPUID AMX-TILE and AMX-INT8, the tile data state granted with
`arch_prctl(ARCH_REQ_XCOMP_PERM)` and enabled in XCR0; the B tiles (per
block, 8 rows of 64 bytes: bytes 4i..4i+3 of the block for 16 tokens) and the
16 tokens' block scales are written when each token is quantized. Row tiles of
fewer than 16 rows get their own tile configuration.

Without a weight repack the VNNI kernels need a horizontal reduction per
block, which costs about what the exact kernel's per-lane float work does:
they run at about the exact kernels' speed. AMX does the reduction in the
tile. A repack like `il16sdot`'s (16 rows interleaved, so that each
`vpdpbusd` lane collects one row's block total) is what would speed them up.

Tests: `make test-q8f` (every kernel against `q8f_row` on random inputs,
both modes with and without AMX, and against `kt_a64-v19` under qemu on the
same inputs), `make test-fast-e2e-x86` (the e2e matrix recorded with the ARM
fast build, less usage and argument errors and Q4 models, against the x86
engine with `--fast`).

### x86 Q4_K decode rows on AVX-512 VNNI (`q4k1v_body`)

`shared/matmul_q4k1v.inc`, taken from `q4k_range_body` (every 1-token Q4_K
caller: decode, `--no-batch` prompts, the MoE and Gemma per-token rows) where
`matmul_isa_init` turns on the VNNI batched kernel; `--kernel avx2` and CPUs
without AVX-512 VNNI keep the AVX2 rows. On AMD a pool with more than 2
threads per L3 domain keeps them too (`g_q4kv1_dense`, set by `tp_init`):
decode there is bound by memory, and on the m7a the AVX2 rows were as fast at
8 threads (4 per CCD) and 1 to 3% faster at 16. Intel takes the VNNI rows at
every thread count, SMT pairs included. Exact
mode's Q4_K steps per row (docs/VERIFICATION.md) are kept as they are:

- four rows per pass, row r in 128-bit lane r; one `vpdpbusd` takes 16 code
  bytes of each row against the 16 matching activation bytes broadcast to
  every lane, so dword i of lane r holds 4 of row r's products;
- per sub-block the four dwords of a lane are added (integers, exact) into
  `T_j`, laid out as dword `j % 4` of the row's lane: exactly the AVX2 rows'
  `F[j % 4]` accumulator, so one `vfmadd231ps` does the step for all four
  rows, sub-blocks 0..3 first, then 4..7;
- `S_j` and `M_j` come from the four rows' 16-byte headers in one register
  (`vpermw` for d / dmin, `vpshufb` and `vpsrlvd` for the 6-bit scales), the
  same multiplies in the same order;
- the end reduction `((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3))` runs
  in the lanes with in-lane permutes.

Rows left over (`(r1 - r0) % 4`) go through the AVX2 body, so a row's bytes
do not depend on how rows are split between threads.

Memory: the four rows are four streams a row apart, plus their headers.
Left to the hardware prefetchers that ran Zen 4 decode 40% slower than the
AVX2 body, which reads one forward stream. Each super-block step therefore
prefetches the next four rows' bytes in file order, 576 bytes (their share
of codes and headers), so the memory system sees one forward stream again,
one row group ahead; a thread's last group prefetches its own rows instead
of the next thread's. Prefetching two groups ahead, into L2, or adding a
second near prefetch into L1 measured the same on Zen 4. Off Intel the
prefetches are non-temporal (`prefetchnta`), the bytes being read once: on
Zen 4 level at one thread and 2 to 3% faster at 4. On Sapphire Rapids the
same made decode about 30% slower at every thread count, so Intel keeps
`prefetcht0`.

Loads: the four rows' 16 bytes per register were gathered with three 512-bit
`vinserti32x4`, and on Zen 4 (512-bit shuffles take both halves of a shuffle
pipe) those inserts, with the reductions, kept the shuffle pipes the busiest
part of the loop: one core read Q4_K rows at about 22 GB/s where its memory
gives 31. Rows 0, 1 and rows 2, 3 now meet in ymm halves (two 256-bit
`vinserti128`) and one `vinserti64x4` joins them, the headers the same way:
1-thread decode 4 to 6% faster on the m7a. The loop is assembled twice
(`Q4K1V_LOOP`): this one off Intel, Intel's as it was measured. Masked `vbroadcasti32x4` loads
instead of the inserts measured no better, and activation codes kept already
repeated in the four lanes (to save the 16 broadcasts per super-block) were
slower: the broadcasts are not the bottleneck, the extra 3 K bytes are.

Tests: `make test-q4kv` (the 1-token kernels over a split row range, row
counts that leave 1 to 3 rows to the AVX2 body, against the AVX2 rows byte
for byte); `make bench-q4kv` times both.

### x86 Q8_0 decode rows on AVX-512 CPUs (`q8z_rows`), huge pages

One-token Q8_0 rows (Q8_0 files, and the 8-bit rows exact mode makes from a
file's Q6_K, Q5_K and other tensors) run on the AVX2 rows (`ROWDOT_A5`)
wherever `q8v_range` is not taken: on AMD always, on Intel for threads that
share a core. `q8v_range` on Zen 4 is much slower than the AVX2 rows (m7a,
Qwen3-1.7B Q4_K_M at one thread: 12.7 against 17.6 tok/s), so AMD keeps
them. The AVX2 rows prefetch one row ahead (K bytes), into L1. On CPUs with
AVX-512 VNNI other than Intel (`g_q8vnni`, `g_cpu_intel`) the same
instructions run from a copy, `q8z_rows`, whose prefetch is 4 KB farther and
non-temporal: one row of an
LM head or a projection with K = 2048 is 2 KB, too little in flight for one
core's share of memory. On the m7a at one thread that made Qwen3-1.7B Q4_K_M
decode 8% faster (`prefetcht0` at the same distance: 4%; 2 or 8 KB measured
no better). Intel, AVX2-only CPUs and `--kernel avx2` keep the original
rows, so their instructions are unchanged. Every Q8_0 kernel's bytes are the same.

The GGUF loader's image (`gguf_load`) is advised `MADV_HUGEPAGE`. Decode
reads all of it once per token; in a virtual machine each TLB miss walks two
page tables, and on the m7a one core's read stream (`bw`, plain AVX-512
loads over 1 GB) went from 24.5 GB/s with 4 KB pages to 31.6 GB/s with 2 MB
pages. The engine gained less, 1 to 3% at one thread and up to 13% at 2 to 4
threads on Granite 4.0-H micro, because its kernels already prefetch; the
m7i gained 0 to 1%. With the policy `never` the advice is ignored; the
bare-metal image's Linux ABI layer answers it with 0.

Tests: `make test-q8b` (the 1-token Q8_0 rows against the reference);
exact-mode logits of real files unchanged (docs/BENCHMARKS.md).

## The two version 3 layouts

Two independent pieces of work gave the number 3 to different extensions of
the format, and files of both exist. Upstream has since given Q4 the number
4 (below); version 3 Q4 files are still read. Every byte
either exporter wrote is read unchanged; the header says which layout a file
has.

| | Qwen3 with Q4 tensors (`kg/q4`, upstream PR #64) | Qwen3.5 (`scripts/ASMBIN_V3.md`) |
|---|---|---|
| header | 128 bytes, as v2 | 256 bytes |
| `layer_stride` (u64 at 88) | bytes per layer, never 0 | 0 |
| layers found by | `off_layers + l * layer_stride` | descriptor table at `off_layer_table` (u64 at 128), 136 bytes per layer |
| `off_tokenizer` (u64 at 64) | 128 | 256 or more (the table comes first) |
| flags (u32 at 60) | bit 2 (fp16 scales) required; bits 3-5 = Q4_LAYERS, Q4_EMBED, Q4K | bits 0-2 only |
| bytes 112..127 | u32 Q4 mask at 112, then 0 | 0 |
| weights | Q4_0 / Q4_K layer matrices, Q8_0 or Q4_0 embedding | Q8_0 |

Version 4 (upstream PR #64, head cecd4bf) is the Q4 column
with two changes: version 4, and bytes 112..127 are a u64 (the offset of an
untied output head, `HDR_OFF_LM_HEAD`, 0 when tied), the u32 Q4 mask at 120
and 4 reserved bytes. Both engines read it through the same code as a version
3 Q4 file (the mask's offset is the only difference: `HDR_Q4_MASK`,
`HDR_Q4_MASK_V3`). In v1, v2 and v4 an untied head is read from offset 112
(x86 `CTX_LMHEAD_PTR`, ARM a Q8_0 matrix of its own at `CTX_LM_PTR`), with
upstream's checks at upstream's place (after the file size). The
exporter writes version 4 (`--q4-version 3` for the earlier header, which
is read for a transition only); `make test-compat` holds it
to upstream's bytes and runs each side's files in the other side's engine,
`make test-q4-v4-a64` compares the two headers on the ARM engines.

The rule, for a file with magic `ASML` and version 3 (u32 at offset 4):

    layer_stride == 0  ->  Qwen3.5 layout
    layer_stride != 0  ->  Qwen3 layout with Q4 tensors

`layer_stride` is the discriminator because it is the one field both layouts
define with disjoint values: a uniform-stride file cannot have stride 0 (a
layer has at least its norm vectors), and the Qwen3.5 exporter writes 0
because its layers have two sizes. After the choice each side validates its
own layout as before, and two cross checks catch a file that mixes them:

| file | `build/asm-llm` (default x86) | `build/asm-llm-qwen35` | ARM binary |
|---|---|---|---|
| Qwen3.5 (stride 0) | `error: this is a Qwen3.5 model file (.asmbin v3 with a layer table); use the qwen35 build (make inference-qwen35)` | runs | runs |
| Q4 (stride != 0) | runs | `error: this is a Q4 model file (.asmbin v3 with a uniform layer stride); use the default build (make inference)` | runs |
| stride 0 with a Q4 flag (bits 3-5) | the Qwen3.5 line above | `error: Qwen3.5 model file with Q4 flags, which is not supported` | the same line as the qwen35 build |
| stride != 0 with `off_tokenizer >= 256` | `error: .asmbin v3 with a uniform layer stride and a 256-byte header: neither a Q4 nor a Qwen3.5 file` | the Q4 line above | the same line as the default build |

Every one of these is one line on stderr and exit status 2 (`model_init`
returns -5 with the message, like the shape checks). The x86 builds test the
stride first, so a file of the other layout gets the line that names the
build to use even when it is also malformed.

Where the checks are: `shared/transformer.asm` `model_init` (two blocks,
`%ifdef QWEN35` and `%ifndef QWEN35`); `aarch64/transformer.s` `model_init`.
On ARM a Q4 file is from then on a v2 file with Q4 information
(`CTX_VERSION` holds the layout: 1, 2, or 3 for the layer-table layout), so
everything that depends on the Qwen3.5 layout (descriptor table, token ids
from the header, sampling limit, the 76-byte READY frame) keys on one value,
and a Q4 file keeps the Qwen3 behaviour: Qwen3 token ids, the 36-byte READY
frame. Qwen3.5-layout checks then read `off_layer_table`, require `n_layers
* 136` bytes there inside the file, a type of 0 or 1 in every descriptor,
and non-zero in-file offsets for the slots that type needs
(`model_check_v3`); Q4-layout checks are those of "Q4 weights", "Loader".

What a reader outside these engines can test, beyond the stride: a Q4 file
has flags with bit 2 set and no bit above bit 5, a mask (u32 at 112) of at
most 0x7F and zero bytes at 116..127; a Qwen3.5 file has zero bytes at
112..127 and `off_layer_table` inside the file.

Exporter: `--quant q4_0|q4_k`, `--embed-quant q4_0`, `--q8-keep` and
`--imatrix` on a Qwen3.5 checkpoint are refused (exit 2, `Q4 weights ... are
not supported for Qwen3.5 models`): the Qwen3.5 layout has no field for a
weight type per matrix, and the Qwen3.5 kernels (x86 and ARM) are Q8_0. A
Qwen3 checkpoint exports to v1 / v2 / Q4 v3 and a Qwen3.5 checkpoint to the
Qwen3.5 layout, each byte-identical to the exporter that defined it (`make
test-export`).

Tests: `bad35_q4_flags.asmbin` in the Qwen3.5 matrix (qwen35 x86 build
recorded, ARM compared) and `bad_q4_layer_table.asmbin` in the Qwen3 matrix
(default x86 build recorded, ARM compared); `make test-v3-cross`
(`aarch64/tests/v3_cross.py`) runs both good files and four mixed or foreign
ones on both x86 builds and on ARM exact and fast, expecting the table
above (24 checks); the worker suite checks that a Q4 model gets the 36-byte
READY frame and a Qwen3.5 model the 76-byte one.

## Q4 weights (`.asmbin` v3: Q4_0 and Q4_K)

4-bit weights halve the bytes a core pulls from DRAM per token for the layer
matrices (0.5625 bytes per weight against 1.0625 for Q8_0 v2). The file
format and the x86 arithmetic were defined by another contributor's x86
implementation (branch `kg/q4`: exporter, `shared/matmul.asm`,
`shared/transformer.asm`); they are taken over byte for byte, so files and
exact-mode output interoperate with that branch. This section records the
format, the arithmetic contract of each mode, the ARM kernels and what was
checked. Sources: `aarch64/q4.inc` (plain kernels, exact and fast),
`aarch64/q4il.inc` (interleaved copy and kernels), `aarch64/q8sel.inc`
(selection), `aarch64/transformer.s` (loader), `shared/*.asm` (x86).

### File format

Header (128 bytes, as v2) with `version = 3`, a non-zero `layer_stride` and:

| field | meaning |
|---|---|
| flags bit 2 (4) `FP16_SCALES` | must be set in a v3 file |
| flags bit 3 (8) `Q4_LAYERS` | per-layer projections listed in the mask are Q4 |
| flags bit 4 (16) `Q4_EMBED` | the tied embedding / LM head is Q4_0 (always Q4_0, also in a Q4_K file) |
| flags bit 5 (32) `Q4K` | the Q4 projections use the Q4_K layout, else Q4_0 |
| u32 at offset 112 | mask, bit i = projection i of (q, k, v, o, gate, up, down) is Q4; 0 means all seven |

This is one of two layouts with version 3; a non-zero `layer_stride` marks
it ("The two version 3 layouts").

q, k, v run as one fused matmul, gate and up as another, so their mask bits
must be all set or all clear (0x07, 0x30). A v3 file without Q4 flags is a v2
file. The 4 norm vectors per layer and the final norm stay FP32. Layout,
padding (64 bytes before each matrix, none inside the fused groups) and the
layer stride rule are those of v2 with the row stride of each matrix's type.
The exporter's default for `--quant q4_0` / `q4_k` keeps the embedding Q8_0.

Row layouts, K weights per row, fp16 scales, row stride `K/2 + K/16` for
both types:

- **Q4_0** (K a multiple of 64): `[K/2 packed codes][K/32 fp16 d]`.
  Packed group g (32 bytes) holds weights 64g .. 64g+63: byte j has weight
  64g+j in its low nibble and weight 64g+32+j in its high nibble (one
  32-byte load, mask and shift give two blocks in Q8 order). Code c in
  [0, 15], `w = (c - 8) * d`; d may be negative (the exporter's scale search
  yields both signs).
- **Q4_K** (K a multiple of 256; not llama.cpp's GGUF Q4_K byte layout, the
  same model of the weights): `[K/2 packed codes, same order][K/256 headers
  of 16 bytes]`. Header of super-block s (8 sub-blocks of 32 weights): fp16
  d, fp16 dmin, 8 bytes `(sc_j & 15) | (m_j & 15) << 4`, u32 with bits
  2j..2j+1 = `sc_j >> 4` and bits 16+2j..17+2j = `m_j >> 4` (sc_j, m_j are
  6-bit). `w = d * sc_j * q - dmin * m_j` with q the unsigned code.

Exporter (`scripts/export_weights.py`, quantizers taken verbatim):
`--quant q4_0|q4_k`, `--embed-quant q4_0`, `--q8-keep qkv,o,gate_up,down`,
`--q4-search rmse|none` (Q4_0 block scale: an 11-point search minimising the
squared error, or d = max / -8), `--imatrix file.npz` (per input channel mean
x^2 from `scripts/make_imatrix.py`; weights the Q4_0 search with 23 candidate
scales and the Q4_K search, as llama.cpp's importance matrix does). Q4_K
scales come from a vectorised form of llama.cpp's `make_qkx2_quants` (21
candidate scales per sub-block), then d = max scale / 63, dmin = max min / 63.
Merged with this repository's exporter: sharded checkpoints, row-block
streaming, refusals with exit 2 (also: Q4 on row lengths that are not
multiples of 64 / 256, Q4 with fp32 scales, an imatrix of another model, an
unknown `--q8-keep` group). `make test-export` checks that every option
gives the same bytes as the `kg/q4` exporter on a fabricated checkpoint.

### Loader (both engines, same rules)

The tokenizer section is checked beyond its bounds: the token offsets must
not descend, and the ids stored in the tables (the 256 of the byte table,
the merged id of every used merge slot) must be below `vocab_size`, with
at least one merge slot empty (`error: a token id in the tokenizer tables
is outside the vocabulary, or the merge table is full`): those ids index
the embedding and the offsets at the first prompt, and a probe for a pair
that is not in a full table would not end. x86: `model_check`; ARM: the
loader, once the tables are read (`aarch64/loader.s`).

`model_init`: version 1, 2 or 3 with a non-zero layer stride ("The two
version 3 layouts"); a Q4 file without the fp16 flag, or with a partial
q|k|v or gate|up mask, is rejected like a bad version ("failed to load", as
on `kg/q4`). `model_check` gets the Q4 groups and adds, between the
vocabulary check and the layer stride check: Q4_0 groups and a Q4_0
embedding need row lengths that are multiples of 64, Q4_K groups multiples of
256 (`error: Q4 weights need row lengths that are multiples of 64 (Q4_0) or
256 (Q4_K)`; `kg/q4` has no such check and would read past the row). The
layer stride and section bounds use each matrix's row stride. The context
holds `CTX_Q4_LAYERS` (groups q|k|v, o, gate|up, down), `CTX_Q4_EMBED`,
`CTX_Q4_TYPE`. On ARM `model_layer_table` walks the uniform layout with each
group's row stride when it fills the layer table, so `transformer_forward`
and the loader's matrix list read the same pointers for Q8 and Q4 files;
`transformer_forward` calls `matmul_set_wq4(type)` before
every matmul (a global the workers read after the job is published, the same
ordering as the other job inputs) and `dequant_row_q4_0` for a Q4_0
embedding.

### Activations (all weight types)

`quantize_x_q8_0` is unchanged in what it stores for Q8 (`q8_xq`, `q8_xs`:
int8 codes in [-127, 127] per 32-value block and `xs = max_abs * (1/127)`,
round to nearest even, same code on both engines). For Q4 it also stores per
block `q8_xsum[b] = fl(float(sum of the block's codes) * xs[b])` (x86 too),
and on ARM `q8_xi8[b] = 8 * (that integer sum)` (int32). The integer sum is
exact; an invalid operation cannot occur (an infinite scale gives every
infinite element the code -127, so the sum is not zero).

### Exact arithmetic (x86 order; `A64_EXACT=1` reproduces it byte for byte)

Q4_0, per row, K/128 steps of four blocks then a 64-weight tail:

    s_b = fl(ws_b * xs_b)                               (4 at a time)
    d_{b,l} = sum of 4 adjacent (c - 8) * xq products   (8 int lanes per block)
    acc[b % 4].lane[l] += float(d_{b,l}) * s_b          (fused; tail: blocks into acc0, acc1)
    row = hsum((acc0 + acc1) + (acc2 + acc3))           (the Q8 reduction)

x86 computes the int lanes with `vpsignb` / `vpmaddubsw` / `vpmaddwd`; codes
are in [-8, 7] and activations never -128, so plain `sdot` gives the same
lanes (no saturation: |pair| <= 2032).

Q4_K, per row, per super-block (no tail):

    S_j = fl(fl(float(sc_j) * d) * xs_j),  M_j = fl(float(m_j) * dmin)
    min.lane[j] += M_j * q8_xsum[j]                     (fused, 8 lanes)
    acc[j % 4].lane[l] += float(d_{j,l}) * S_j          (fused; d_{j,l} from unsigned codes)
    row = hsum(((acc0 + acc1) + (acc2 + acc3)) - min)

`hsum` = add adjacent lanes twice within each 128-bit half, then low + high.
The A64 default NaN is mapped to the x86 one at the end, as for Q8.
`dequant_row_q4_0`: `out = float(c - 8) * d` (one multiply).

### Fast arithmetic (Q4-A5; default build)

The same shape as A5 for Q8: one exact integer total per block, one
conversion, one fused multiply-add per block.

    Q4_0:  T_b = sum_block (c - 8) * xq = (sum c * xq) - q8_xi8[b]
           F[b % 4] += float(T_b) * fl(ws_b * xs_b)     for whole 128-weight groups
           t += ...                                     the two blocks of a 64-weight tail, in order
           row = ((F0 + F1) + (F2 + F3)) + t
    Q4_K:  T_j = sum_block q * xq
           F[j % 4] += float(T_j) * S_j
           G[j % 4] += M_j * q8_xsum[j]
           row = ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3))

S_j, M_j, s_b and q8_xsum are computed with the exact mode's operations, so
they are the same floats in every mode. The unsigned-code trick (subtract
8 * sum xq once per block) removes the per-byte subtraction; all integer
steps are exact. Every fast Q4 kernel runs this per-row sequence, so they
give identical bytes to each other, for any range and thread count (row
independence as for Q8).

Kernels:

| name | layout | notes |
|---|---|---|
| plain (`matmul_q4_0_range`, `matmul_q4k_range` of a fast build; `q4r1` in the run-time selection build) | the file's rows | one row at a time, 128 weights (64 code bytes) per step, prefetch as the x86 kernel (scale area + offset: one row ahead). Used by every fixed-variant and tunable build, by `q4r1`, and for matrices without a copy |
| `q4il` | 4-row interleaved copy made at load | indexed `sdot` (`sdot v, v, v.4b[i]`): 4 packed bytes of each of the 4 rows per vector, so the row totals land in the 4 lanes without a reduction tree; scale data inline |

Why a copy: the file keeps a row's scale data after all of its codes, so a
row is two streams and the second restarts every row; for Q8 that cost 20%
at one thread on Neoverse V1 before the scales moved next to their weights
("Interleaved repack"). The file format is left alone and the load-time copy
fixes it. Layout of the copy (`q4il.inc`), per group of 4 rows, in "pairs"
(the file's 32-byte packed group: 64 weights, two blocks):

- pair = 128 code bytes, packed bytes 4k..4k+3 (k = 0..7) of row r at
  `16k + 4r`, then 16 bytes of scale data for the pair's two blocks and 4
  rows;
- Q4_0: scale data = 8 fp16 (block 2p rows 0..3, block 2p+1 rows 0..3);
  group = K/64 pairs of 144 bytes = 4 row strides: the copy has the matrix's
  size (plus zero rows up to a multiple of 4);
- Q4_K: a super-block is 16 bytes (fp16 d rows 0..3, fp16 dmin rows 0..3)
  and its 4 pairs; a pair's scale data = the 6-bit sc and m of its two
  sub-blocks for the 4 rows, unpacked to one byte each. 592 bytes per
  super-block against 576 in the file: the copy is 2.8% larger.

Instruction counts of the `q4il` inner loop, per pair (4 rows x 64 weights):
Q4_0 55 (8 x load / and / ushr / 2 sdot, 2 activation loads, 2 movi, 15 for
the two blocks' offsets, scales and fmla), Q4_K 64 (24 for the scale part:
widening the 6-bit bytes, two multiplies per scale, the min term). Per 32
weights of a row that is 6.9 and 8.0, against 6.5 for Q8 `il16sdot`, which
moves twice the bytes for them. The floor for 4-bit codes with `sdot` is the
8 x 5 = 40 of the code vectors: mask, shift and two dot products per 16
bytes, where Q8 needs one dot product. A loop with 16-byte row
chunks, one accumulator per row and block and an addp tree takes 72 and 84
(the first version; its M5 numbers are in `docs/BENCHMARKS.md`). Considered and
not done:
`usdot` / `smmla` on the packed bytes (the low and high nibbles meet
different activations, so the cross terms have to be removed again: no
fewer operations); storing fl(sc * d) per sub-block in the Q4_K copy (saves
4 instructions per pair for 4 more bytes per 32 weights, 25% more to read);
a cheaper Q4_K header decode in the plain kernel `q4r1` (about 45
instructions per 256 weights of one row; it is the fallback kernel).

No `smmla` variant was written: on the Q8 kernels i8mm gave no consistent
gain over `sdot` in the forced-kernel sweeps above, and a 4-bit `smmla`
kernel needs the codes unpacked into another interleave; without hardware
to measure it there is no case for it.

Cost of the copy (computed from the layout, not measured): memory as for the
Q8 copies: each copied layer matrix has its file pages released, so layers
are resident once (Q4_K: 1.028 times); a copied embedding stays resident
twice (the Q8 kernel's copy for a Q8_0 embedding, the Q4 kernel's for a
Q4_0 one). Load time: one pass over the Q4 matrices, single-threaded; the
Q4_K repack unpacks 16 scale bytes per 256 weights with scalar code. Not
measured on hardware.

Bytes read per token (computed; layers + LM head, v2 scales): Qwen3-0.6B
Q8_0 633 MB, Q4 layers with the default Q8_0 embedding 413 MB (0.65), with
`--embed-quant q4_0` 335 MB (0.53); Qwen3-1.7B 1828 MB, 1123 MB (0.61),
968 MB (0.53). With the default export the Q8_0 LM head is 29-40% of what is
left.

### Error bound (kernel, derived)

All modes compute the same real number per row,

    Q4_0: R = sum_b s_b * sum_l d_{b,l}
    Q4_K: R = sum_j S_j * sum_l d_{j,l} - sum_j M_j * q8_xsum[j]

with the factors identical floats in every mode and the integer parts exact
(|block total| <= 32 * 15 * 127 < 2^24, so the conversion is exact). The
float part accumulates terms with fmla (one rounding, product exact) and
fadd / fsub / faddp (one rounding each):

    |computed - R| <= gamma_h * T + N * 2^-150
    T = sum |factor| * sum_l |d_l|   (+ sum_j |M_j * q8_xsum[j]| for Q4_K)
    gamma_h = h*u / (1 - h*u), u = 2^-24, h <= ceil(nb/4) + 8, N <= 10*nb + 16
    |fast - exact| <= 2 * gamma_h * T + 2 * N * 2^-150

h counts the longest chain: nb/4 accumulator updates, the tail, and the row
reduction (at most 6 in exact mode, 3 in fast mode). Rows with a non-finite
exact result or factor, or where `T * (1 + gamma_h)` overflows float32, are
excluded and counted. Observed worst case (`fast_q4_kernels.py`): 0.154 of
the bound on the golden inputs, 0.088 on the random matrices. End to end the
same empirical logit tolerance as for Q8 applies (`fast_e2e.py`).

### Exact and fast output on a real model

Fast and exact mode differ in the last bits of every matmul result (the
bound above), for Q4 exactly as for Q8. The generated text is the same until
some step where two logits are closer than that difference moved them (a
near tie, or a sampled token at a boundary); from there the texts diverge.
Whether that happens within a given number of tokens depends on the model
and prompt, not on the format: on real weights (below) the
64-token outputs of exact and fast mode had the same hash for Q8_0 and Q4_K
and different hashes for Q4_0. That is within the contract; it is not
evidence for or against either kernel. The check that separates a near tie
from a wrong kernel is the one `fast_e2e.py` does on the synthetic models:
dump the logits of the first differing step in both modes (`--tokens <prompt
and the tokens before it> -n 1 --dump-logits`) and require them within the
logit tolerance and the exact top-2 margin below twice that. It was not run
on the real Q4_0 case. What the contract does promise, and what that run
showed for every kernel and thread count: all fast kernels print the same
text.

### Kernel selection for Q4

A v3 file usually holds both formats (Q4 layers, Q8_0 embedding), so the
run-time selection build selects one kernel per format: the Q8 kernel as
before, and a Q4 kernel (`q4r1` or `q4il`) for Q4_0 and Q4_K matrices.
`q8_sel_tab` rows have three more columns: a Q4 thread threshold, the Q4
kernel at or below it, and the Q4 kernel above it. They come from forcing
`q4r1` and `q4il` on the real Qwen3-1.7B (Q4_0 and Q4_K) at 1, 8 and 32
threads on Graviton2-5 (`docs/USAGE.md`, "Kernel selection", has the
numbers): `q4il` is faster at 1 and 8 threads on all four chips; at 32
threads the two are level on Graviton2-4 and `q4r1` is 8-10% faster on
Graviton5 (two NUMA nodes; the Q8 column selects a plain kernel there
too). Rows: Graviton2 `q4il` up to 16 threads (the Q8
threshold; 32 threads is a tie), Graviton3 and Graviton4 `q4il`, Graviton5
`q4il` up to 8 threads and `q4r1` above (nothing was measured between 8 and
32), Apple `q4il` (M5, 1-12 threads). The Graviton5 threshold was 4 when
those runs were made; the row with 8 has run under qemu only. Unknown CPUs
get `q4r1` (no copy, no extra memory), like `r2pf512` for Q8. `--q4-kernel <name>` forces the Q4 kernel
(unknown name: the names listed, exit 1; other builds reject it with exit 1);
`--kernel` keeps its meaning. For a model with Q4 tensors the decode
statistics line ends `, kernel=<q8 name>, q4=<q4 name>`; for any other model
it is unchanged. The dispatcher indexes its function pointers by the weight
type of the current matmul (`q8_hit_fn[3]`, `q8_miss_fn[3]`, `q8_rp_fn[3]`);
the kernel table, the loader's layout choice (`q8_layout`: file layout for
`q4r1`, interleaved for `q4il`), the NUMA placement and worker mode work per
matrix with its type. The fixed-variant, tunable and repack builds run Q4
matrices with the plain Q4 kernels on the file layout.

### Prompt chunks with Q4_K matrices (q4kb, q4kpm, q4kq, q4kp)

With `--fast` or `--fast-prompt` (and no `--no-q4k-batch`), the tokens of a
prompt chunk meet Q4_K matrices with one activation scale per 256 values
(llama.cpp's q8_K shape), as the x86 engine's q4kf does:
`q4kb_quant` writes each token's codes, its scale per super-block and its
code sums per 32 next to the plain inputs, and per (row, token) and
super-block

    F = fma(F,  float(sum_j sc_j * T_j), fl(d * xs))
    F = fma(F, -float(sum_j m_j * S_j),  fl(dmin * xs))

with T_j the sub-block's unsigned codes times the activation codes and S_j
the sum of its activation codes. The integer sums are exact, so every kernel
gives the same bytes whatever its loop order, tile or thread count. Four
kernels run it, chosen by what the CPU and the weight layout allow:

- `q4kb_range`: `smmla` on the q4il copy (i8mm: Graviton3 and later). A
  group's scales are widened once for all its vector pairs (sc and m as
  32-bit lanes, d and dmin in `smmla`'s lane order; 576 B per super-block on
  the stack).
- `q4kpm_range`: `smmla` on the file layout (i8mm, no copy: `--fast-prompt`,
  and Graviton5 above 8 threads, whose Q4 selection is `q4r1`): q4kb's tile,
  the four rows' headers decoded once per super-block and their codes
  gathered 8 bytes at a time.
- `q4kq_range`: `sdot` on the q4il copy (no i8mm: Neoverse N1 / Graviton2).
  From 4 vectors on, `q4kq8_range` (`q4kq8.inc`) instead: the 4 rows in
  the lanes (q4il's `sdot` by element), a 16-byte load of `q4kb_px` holding
  8 columns of both vectors of a pair (`.4b[0..1]` for t0, `.4b[2..3]` for
  t1), so 4 pairs share every code vector load and nibble split. The min sums
  of a super-block are made before its codes and kept on the stack; the float
  steps are `q4kq_range`'s.
- `q4kp_range`: `sdot` on the file layout (no i8mm, no copy).

So the prompt bytes of a Q4_K file depend only on the mode, not on the CPU,
the Q4 kernel or `--fast` against `--fast-prompt`. The prompt's last token,
whose logits are taken, is fed one token at a time with the mode's 1-token
kernels (`--fast`: Q4-A5; `--fast-prompt`: Q4-A5 too, the mode switches after
the prompt). `aarch64/tests/q4kb_test.py` checks each kernel byte for byte
against a reference of the arithmetic (`make test-q4kb-a64 test-q4kp-a64`;
the sdot kernels also on an emulated Neoverse N1).

### `--dump-all-logits`

From `kg/q4` (needed by `scripts/eval_quant.py`): `--dump-all-logits <path>`
writes the float32 logits of every prompt position (the file is rewritten
per `run_tokens` call, i.e. per chat turn). Both engines. Unlike on `kg/q4`
it is not in the usage text (the usage text of this repository's engines is
compared between architectures and kept as it was) and it is ignored in
worker mode.

### Tests

x86 references are recorded on x86 as for Q8; nothing is recorded on ARM.

- `make test-q4` (x86, numpy): `kg/q4`'s unit test of the x86 kernels
  against a NumPy reference.
- `make test-kernels-a64`: golden groups `quantize_x_q4` (300 cases incl.
  arbitrary bit patterns), `dequant_row_q4_0` (300), `matmul_q4_0_range`
  (431: K 64 to 16384 with and without the tail, any nibble, signed and edge
  fp16 scales, ranges incl. empty and reversed), `matmul_q4k_range` (255:
  random headers incl. all-63 scales, zero mins, edge d / dmin). Exact ARM
  kernels byte-identical with x86.
- `make test-e2e-a64`: six synthetic v3 models (`gen_synth_model.py`
  `Q4_MODELS`: Q4_0 and Q4_K, all projections or only some groups, Q8_0 or
  Q4_0 embedding, row lengths with the 64-weight tail) in 73 cases (greedy,
  sampling, logit dumps, chat, `--dump-all-logits`, thread counts 1 to 16),
  9 malformed Q4 files (`err-q4-*`: missing fp16 flag, partial masks, row
  lengths, stride, a v3 file read as Q8, truncation) and 4
  `--dump-all-logits` cases on Q8 models. The x86 recording asserts identical
  output across thread counts.
- `make test-fast-e2e-a64`: the same cases, fast build against the x86
  recordings under the Q8 rules (logit tolerance, near-tie analysis).
- `make test-q4-kernels-a64` (`fast_q4_kernels.py`): the plain fast kernels
  (two fixed-variant drivers) and `q4r1` / `q4il` of the run-time selection
  build on the golden Q4 inputs and on random matrices: identical bytes
  between all drivers, every range identical to the single-row results,
  rows outside the range untouched, bound against exact.
- `make test-q4-e2e-a64`: the Q4 cases with `--q4-kernel q4r1` / `q4il` and
  without, then again with `--numa-interleave=1`, byte-identical with the V19
  engine; the worker's Q4 group (`worker_test.py --group q4`) with the
  interleaved kernels. `make test-rt-sel-a64` covers the Q4 table columns and
  `--q4-kernel` errors; `make test-worker-a64` / `test-worker-x86` include
  the Q4 group.
- `make test-q4-rss-a64`: the file pages of copied Q4 matrices are released
  (model `synth-rss-q4k`).
- `make test-q4-plant-a64`: a planted bug in the exact Q4_K kernel fails the
  golden kernel group and the exact e2e case of a Q4_K model only; one in
  the `q4il` kernel and one in the Q4_K repack fail the fast Q4 kernel test
  and the e2e run for `q4il` only.
- `make test-export`: Q4 exporter options, header fields, refusals, round
  trip through the reference decoders, byte identity with the `kg/q4`
  exporter, and both engines on the exported files.
- Native: suite `q4` of `scripts/test_a64_native.sh` (= `make test-q4-a64`),
  next to `kernels`, `e2e`, `fast`, `rt`, which include the Q4 cases; the
  golden tarball carries the Q4 vectors, recordings and models.
- Micro-benchmark: `q8_bench K M N q4_0|q4_k [q4r1|q4il]` (the kernel name
  needs `build/a64/rt/q8_bench`). Hardware sweep: `scripts/bench_q4.sh`.

### Verified, and not

Run on the x86 development host (2 cores; ARM binaries under `qemu-aarch64
-cpu max`), on synthetic random-weight models:

- the x86 engine after the merge reproduces every earlier x86 recording
  (the 753 golden files of the unmodified tree: kernel vectors, e2e stdout,
  stderr with timings masked, logit dumps, model files), so Q8 v1 / v2
  behaviour did not change; the ARM exact build reproduces the same
  recordings (`test-e2e-a64`);
- ARM exact = x86 on the Q4 kernels and the Q4 models (above);
- all fast Q4 kernels identical to each other, kernel level and end to end,
  with and without the NUMA copy, in worker mode;
- the exporter gives the `kg/q4` exporter's bytes for every option.

Procedure for hardware and real weights:

    # x86 host: references for the native ARM suites
    make golden-pack                                   # -> build/golden-a64.tar.gz
    # ARM host: every suite natively (q4 = the Q4 suites; kernels, e2e, fast, rt include Q4 cases)
    make test-a64-native GOLDEN=golden-a64.tar.gz
    # export (any host), then the same output on x86 and ARM exact, and fast kernels against each other
    python3 scripts/export_weights.py --model-dir models/qwen3-1.7b-bf16 --out models/qwen3-1.7b-q4_k.asmbin \
        --quant q4_k --imatrix scripts/imatrix/qwen3-1.7b.npz
    scripts/verify_real_model.sh -e build/asm-llm -m models/qwen3-1.7b-q4_k.asmbin                # x86
    scripts/verify_real_model.sh -e build/a64/exact/asm-llm -m models/qwen3-1.7b-q4_k.asmbin      # ARM: same FINGERPRINT
    scripts/verify_real_model.sh -e build/a64/asm-llm -m models/qwen3-1.7b-q4_k.asmbin -x "--q4-kernel q4r1"
    scripts/verify_real_model.sh -e build/a64/asm-llm -m models/qwen3-1.7b-q4_k.asmbin -x "--q4-kernel q4il"   # same FINGERPRINT as q4r1
    # speed: formats x Q4 kernels x threads, llama.cpp GGUF, load cost, micro-benchmark
    make bench-q4-a64 A64_PREFIX= A64_RUN= MODELS="q8_0=... q4_0=... q4_k=..." \
        LLAMA_BENCH=/path/llama-bench GGUFS="gguf-q4_k_m=... gguf-q4_0=..."
    # quality (python3 + numpy, minutes per text)
    python3 scripts/eval_quant.py --bf16-dir models/qwen3-1.7b-bf16 --bin build/a64/asm-llm \
        --models models/qwen3-1.7b-q8_0.asmbin models/qwen3-1.7b-q4_0.asmbin models/qwen3-1.7b-q4_k.asmbin \
        --texts scripts/eval_texts/*.txt

The Q4 columns of `q8_sel_tab` are set from such a sweep ("Kernel selection for Q4").

Hardware. Graviton2-5 (c6g / c7g / c8g / c9g `.16xlarge`),
real Qwen3-0.6B, 1.7B and 4B as Q4_0 and Q4_K: the native suites pass, both
Q4 kernels give the same bytes with the NUMA copy off and on at 1 and 32
threads, and every stdout hash is the same on the four chips. Q4_K exact
and fast mode print the same text at 8 threads on all three sizes; Q4_0
exact and fast differ on all three. Speed against Q8_0 and llama.cpp, load
time and peak RSS: `docs/BENCHMARKS.md`, "Graviton, Qwen3 with Q4 weights".
Quality: `docs/MODELS.md`, "Quality". An Apple M5 (Linux VM) ran the real
Qwen3-1.7B with the 72 / 84-instruction loop and with the current one: `docs/BENCHMARKS.md`, "Apple M5, Qwen3-1.7B with Q4 weights".

Not done:

- The kernel table with the Graviton5 threshold at 8 threads has not run on
  hardware. Forced kernels were not measured between 8 and 32 threads. The
  prefetch of the plain kernel is unmeasured.
- Quality on Qwen3-0.6B and 4B, and the reported x86 numbers of `kg/q4`,
  were not measured.
- x86 hardware with Q4 files.
- A real set_mempolicy placement of the Q4 copies was not observed.
- The bare-metal OS loads v3 files through the shared loader but its banner
  still says Q8_0 (the `kg/q4` banner change was not taken); not booted with
  a Q4 file here.

## Batched decode, prompt chunks and paired attention

Batched decode: fast build, `Q8_RTSEL` (the run-time selection build), the
`il8mmla` kernel. Prompt chunks: also the other Q8 kernels and the exact
build (`q8b_plain`, below). Code: `aarch64/q8il.inc` (the batched kernel),
`aarch64/matmul.s` (`q8b_plain`), `aarch64/transformer.s` (the `tfb_*`
routines, `gqa_attn_range`).

### Sequences in slots

Up to `TFB_MAX` (16) sequences advance together. Each has its own activation
buffers and KV cache: `tfb_init(B)` keeps the bytes `CTX_BUF_X` to
`CTX_LAYER_TAB` of `g_ctx` for each sequence in a slot (`TFB_SZ` bytes),
slot 0 being the model's own arena and slots 1.. arenas of their own from
`ctx_alloc_arena`. `tfb_swap(s)` puts slot s into `g_ctx`, so single-sequence
code runs on that sequence unchanged. Supported: Qwen3 layers (type 0),
Q8_0 weights, the fused `W_proj`, the `il8mmla` kernel (prompt chunks: any
Q8 kernel, Q4_0 / Q4_K weights, and Qwen3.5 layers, below); anything else makes
`tfb_init` fail and the caller falls back to one sequence at a time.

### One step (`transformer_forward_batch`)

Per layer: four batched matmuls (`W_proj`, `o_proj`, gate|up, down) and,
between them, the per-sequence work as pool jobs over the sequences
(`tfb_mode = TFB_MODE_PHASE`: `gqa_attn_range` hands the items to
`tfb_phase_one`): RMSNorm, QK-norm, RoPE, the KV store, residuals, SwiGLU.
Each phase ends by quantizing that sequence's input to the next matmul into
its half of a pair (`q8b_quant`, `quantize_x_q8_0`'s arithmetic), so the
matmul needs no serial quantize step. Attention is one pool job over
sequences x heads (`TFB_MODE_ATTN`). The embeddings and the RoPE tables are
the only serial part.

### The batched matmul (`q8b_range`)

While `q8b_n` is not 0, `matmul_q8_0_range` runs `q8b_range` instead of the
single-vector kernel for each row range. Activations are interleaved in
pairs: per 32-column block, `[b0 c0|b1 c0][b0 c1|b1 c1][b0 c2|b1 c2][b0
c3|b1 c3]` (64 bytes), scales `[xs_b0, xs_b1]`. Two pairs at a time form a
4 x 4 tile (4 rows x 4 vectors): per block, 16 `smmla`, each weight load used
for four vectors (`Q8BQ`). An odd pair count ends with one 4 x 2 tile
(`Q8BP`), and a row length with tail blocks (K not a multiple of 128) uses
the 4 x 2 tiles throughout. Per vector the arithmetic is the single-vector
`il8mmla` kernel's: `scvtf`, `fmul`(row scales, x scale), `fmla` into
`F[block % 4]`, `((F0+F1)+(F2+F3))+t`, the NaN mapping. Each vector's output
therefore has the bytes of that kernel, and a batched sequence produces the
same tokens as the same sequence run alone.

### Prompt chunks with the other kernels (`q8b_plain`)

With any other Q8 kernel, and in the exact build, `q8b_quant` quantizes each
token's input on its own (`q8b_quant_plain`, `quantize_x_q8_0`'s arithmetic:
codes of token s at `q8b_px + s*K`, scales at `q8b_ps + s*K/8`), and
`matmul_q8_0_range` sends the row range to `q8b_plain` with the kernel's
`_x` entry (the same kernel, taking the activation codes / scales in x7 /
x8 instead of `q8_xq` / `q8_xs`; table `q8_kxdesc`). `q8b_plain` splits the
range into tiles of `Q8B_TILE` (16) rows and runs the kernel on the tile for
each token in turn: the tile is read from memory once and comes from cache
for the other tokens. Each output row is that kernel's row result for that
token, as x86's `matmul_q8_0_batch_range`, so the bytes are those of one
token at a time (the exact build stays byte-identical to x86). `--batch`
and `--slots` run with every kernel and in the exact build (`q8b_supported`:
the kernels other than `il8mmla` read the vectors one at a time, as for
prompt chunks), `--fast-prompt` included (slots reading prompts run the fast
kernels, generating slots the exact ones, a SCORE or POINT in a slot its
chunks fast and its single passes exact, as without slots); prompt chunks
ask `q8b_pf_supported`.

### Prompt chunks with Q4 matrices

The Q4 kernels (`q4r1`, `q4il` and the exact ones) read chunks through
`q8b_plain` as well. `q8b_quant_plain` also writes each token's block sums
(`q8_xsum`, `q8_xi8` arithmetic) to `q8b_pxsum` / `q8b_pxi8` + s*K/8, and each
Q4 kernel has an `_x` entry that takes the token's codes, scales, float sums
and integer sums in x7, x8, x16, x17 (`q4_kxdesc`; `q8_hit_xfn` /
`q8_miss_xfn` are indexed by weight type, the exact build goes through
`q4_plain_dispatch`). `transformer_forward_batch` sets the weight type before
each batched matmul, as `transformer_forward` does, and `tfb_embed` reads a
Q4_0 embedding. In a model with Q4 matrices every input is quantized on its
own. Where `il8mmla` is the Q8 kernel, `q8b_quant_q4` also writes each input
into the pair layout of `q8b_qx` / `q8b_qs` (`q8b_q4p`, set by `q8b_pf_q4`,
called by `tfb_setup`), and the Q8_0 copies run `q8b_range_q4`: `q8b_range`
on those buffers, 4 rows x 4 vectors per tile. A Q4_K_M file keeps its
6-bit tensors (half of `ffn_down` and `attn_v`) as Q8_0, and these read a
chunk one vector at a time before (the one-vector entry through
`q8b_plain`). The bytes are again those of one token at a time.
`--batch` and `--slots` still refuse Q4 matrices.

Q4_K matrices on the `q4il` copy, in a chunk of 4 or more tokens, go to
`q4ck_range` (`q4ck.inc`) instead: the same arithmetic, 8 tokens per load of
the weights. `q4i_range_k` holds F0..F3 and G0..G3 for one token, and a
second token would not fit the register file; but the chains do not depend on
each other. F_c sees only the sub-blocks j with j % 4 = c (in a super-block,
c and c + 4: pairs c/2 and c/2 + 2, one nibble). So `q4ck_range` runs a pass
per c over a group's super-blocks with one accumulator per token, and the 8
tokens share every code vector load and nibble split; G_c gets a pass of its
own over the scale bytes. Each F_c and G_c of a (row, token) gets the
operations of `q4i_range_k` in the same order, and the row is put together
the same way, so the bytes are again those of one token at a time. About 40
instructions per pair and token, against 64. With `q8b_q4p` (i8mm) the same
passes run as `q4cm_range` (`q4cm.inc`): in an F pass the 8 tokens are 4
pairs of `q8b_qx`, and each 8-column chunk of a sub-block is two code
vectors (rows 0,1 and 2,3, zipped from q4il's 4-byte row groups as in
`q4kb_range`) against the 4 pair vectors: 8 `smmla` give the integer totals
of 4 rows x 8 tokens. The float steps of each (row, token) and the G passes
are q4ck's, and so are the bytes. Groups go in tiles of 64 rows,
so a batch's activations stay in cache across the tile. Both kernels decode
the tile's scales once for all its batches: fl(sc_j * d) and fl(m_j * dmin)
of the 4 rows per group and super-block (256 B) go to a table on the stack,
and the passes read them in place of the per-sub-block decode (in `q4cm` also
xs_j by `ld1r`), and the G chains run in pairs (one walk of the table for
G_c and G_c+1). The float operations of each chain are the same, in the same
order, so the bytes are too. `q4kq8` keeps such a table per tile as well
(sc_j and m_j widened, d and dmin as floats: 288 B per group and super-block). A
table of up to 256 KB keeps tiles at 16 groups up to K = 16384 and at 8 or
more up to `MODEL_MAX_K`; worker stacks are 320 KB for it (bare metal: a
512 KB main stack). The last batch of a chunk repeats its first token in the
unused places and stores nothing for them.

### Prompt chunks (`tfb_prefill`)

A prompt is read up to `TFB_PF_MAX` (128, as x86's `PREFILL_BATCH_MAX`)
tokens at a time through the same path: the
tokens of one sequence occupy the slots, every slot's KV pointers are set to
the sequence's own cache, and slot s takes position `pos + s`. The QK phase
writes all the chunk's K and V before the attention job reads any, and
token s reads positions up to its own only, so the causal result is the
one-token-at-a-time result. `tfb_nolm` skips the final norm and the LM head:
the prompt's last token always goes through `transformer_forward` for its
logits. `tfb_prefill_init(128)` runs at startup (not with `--batch`, not with
the chunks off: [USAGE.md](../docs/USAGE.md#prompts-in-chunks-batched-decode)). Slots 1 to 15 get a KV cache, because a worker's
`--slots` may own them; it stays unmapped pages until then, so it costs
address space, not memory (the bare-metal image assembles this file with
`BM_KV`: there a mapping is committed memory, so only the slots the
platform asks for, `g_want_slots`, get a cache, one fewer at a time while
they do not fit; `tfb_count` counts only those, and a failed `tfb_setup`
gives back the arenas it mapped). Slots 16 to 127 are only ever lent to
`tfb_prefill` and get no KV cache (`ca_nokv`). `--batch` and `--slots` stay
at `TFB_MAX` (16). If the arenas cannot be mapped, the engine says so on
stderr and reads prompts one token at a time. `tfb_prefill` saves the slots
it borrows and `g_ctx`, and puts them back. `--dump-all-logits` reads one
token at a time. In worker mode the prompts of SCORE and POINT requests go
through `tfb_prefill` too (`rs_chunk`): the prefix and each group's tokens,
all but the last of each run, which gives the logits or the hidden vector;
a candidate's tokens still take one pass each, since each needs its logits.

### Prompt chunks with Qwen3.5 layers

`tfb_prefill_init` accepts a Qwen3.5 model (DeltaNet layers, the attention
output gate); batched decode (`--batch`, `--slots`) still does not, and a
worker keeps one slot (`ws_init`). The tokens of a chunk are one sequence at
consecutive positions, which the recurrent layers need. Per DeltaNet layer:

1. `[qkv | z] = W_proj xb` for every token, one batched matmul.
2. The causal conv over the chunk's tokens in order, on the main thread:
   `conv4_step_avx2` of token 0, 1, .. on the layer's history in `g_ctx`
   (the sequence's), so each token sees the pre-conv vectors of the three
   before it and the history ends at the chunk's last three.
3. `PH_DN_PRE` per token on the pool: `a`, `b` (fp32 dots of its `xb`),
   `silu` of its conv output, l2norm of q (then the q scale) and k per key
   head.
4. The head job (`tp_gqa_attn(0, 0, 0, H)`, `g_dn_job.DN_NTOK` = chunk
   size): each value head runs tokens 0, 1, .. in order, token s on slot s's
   q / k / v, `a` / `b` and output and on the sequence's state, with the
   steps of one token (`deltanet_heads_range`). Heads are independent, so
   the pool splits them as before; within a head the state update stays
   sequential.
5. `PH_DN_POST` per token: `z = silu(z) * o`, quantized for the batched
   `W_out` matmul; then `PH_POST` as for an attention layer.

Full-attention layers of a Qwen3.5 model take the Qwen3 path with the output
gate in `PH_AO` (`att_out *= sigmoid(gate)` before it is quantized) and RoPE
on the rotary dims (`rope_apply_avx2` with `CTX_ROT_DIM`, as `rope_heads`).
`tfb_prefill` clears the DeltaNet state and conv history when a chunk starts
at position 0, as `transformer_forward` does. Every step is the same
operation on the same data as `deltanet_layer` and the attention layer, in
the same order per token, so the bytes are those of one token at a time
(exact build: x86's). The serial conv is `B * conv_dim` multiply-adds per
layer (Qwen3.5-4B: 32 x 8,192). In the trace build the DeltaNet phases and
head jobs are the kind `dn`.

### Paired attention

With an even GQA ratio, `gqa_attn_range` takes items of two query heads of
one KV head (`ga_pair`, set by the caller, which halves the item count). One
pass over the cached K computes both heads' scores and one pass over V
accumulates both outputs, 32 columns at a time in registers, instead of a
`dot_f32_avx2` and a `saxpy_f32_avx2` call per position per head. Per head
the operations and their order are those of `dot_f32_avx2`,
`softmax_avx2` and `saxpy_f32_avx2`, so exact mode stays byte-identical to
the x86 engine.

The x86 engine (`shared/transformer.asm`) has the same path in its AVX2/FMA
and AVX1 builds, with the same order of operations, so its output does not
change either. The SSE2 bare-metal build keeps the call per head.

### Chunked attention

Positions 0..pos are split into chunks of `ATT_CHUNK` = 512 positions
(`ATT_CHUNK_SHIFT` 9, `constants.inc`), as in the x86 engine. `ga_attend`
replaces the direct `tp_gqa_attn` call in `transformer_forward` and
`transformer_forward_batch`. It sets `ga_nchunk` = pos / 512 + 1 and runs
units x `ga_nchunk` items on the pool; an item is (head unit, chunk).

- One chunk (pos < 512): the same items and operations as before, so the
  same bytes.
- More than one chunk: an item computes the scores of t0..t1 (t0 = 512 c,
  t1 = min(t0 + 511, pos)), runs `softmax_ml_avx2` on that slice as an array
  of its own, and accumulates V over t0..t1 from zero. It writes head_dim
  floats, the slice's max m_c and the sum l_c that the softmax divides by
  into its own (head, chunk) slot after the scores in `ATT_SCR`.
- Each head has a count of chunks still to finish, set to the chunk count
  by `ga_attend` (in the 64 bytes after the head's chunk 0 slot). When an
  item has written its slot, it takes one from the count of each of its heads
  (a pair item: both) with `ldaddal` (acquire-release; an `ldaxr`/`stlxr`
  loop in the `A64_PORTABLE` build). The item that takes a count from 1 to 0
  sees every other item's slot of that head and merges it (`ga_merge`),
  in the order of the x86 routine: M = m_0, then M = (M > m_c) ? M : m_c
  (fcmp/fcsel, as vmaxss); w_c = expf(m_c - M) * l_c (`fast_expf_scalar`);
  L = 0 + w_0 + w_1 + ...; a_c = w_c / L (fdiv); out = 0, then
  out = fma(a_c, o_c, out) for c ascending. The merge order is fixed, so it
  does not matter which thread runs it. The pool's barrier then makes
  `ATT_OUT` visible to the caller.
- Every item writes only its own slot, so the thread count changes no bit.
  Exact mode stays byte-identical to the x86 engine at any context length.

Batched attention (`TFB_MODE_ATTN`, `tfb_prefill`, `tfb_step`): each sequence
has its own pos. `ga_nchunk` is the most chunks of any sequence in the job;
`gqa_attn_range` decides the chunks of each item from that sequence's pos and
skips items past them. Each sequence with more than one chunk has its own
counts and is merged from its own arena's `ATT_SCR` and `ATT_OUT`, so a
batched sequence gets the bits of the same sequence run alone. `ga_nchunk` = 0 (direct `gqa_attn_range` or
`tp_gqa_attn` calls, as in `tests/tp_stress.s`) means no chunks.

Memory: `ATT_SCR` grows by n_heads x (max_seq / 512 + 1) x (head_bytes + 64)
bytes per arena (Qwen3-0.6B at -c 4096: 9 x 16 x 576 = 82,944 bytes). Only
the slots of chunks in use are touched.

### Prompt-chunk attention in groups of tokens

In a prompt chunk (`tfb_prefill`: one KV cache, consecutive positions)
`ga_attend` sets `ga_blk` and the items go to `ga_block_range`, as in the
x86 engine's `ga_block`: an item is (pair of query heads, or one head when
the GQA ratio is odd; chunk c of 512 positions; group of `GB_ROWS` = 8
tokens). For each token of the group whose position reaches c, the item
does what that token's (unit, c) item of `gqa_attn_range` does, but walks
the positions once for the whole group: it computes every token's scores
against a cached K row while the row is in L1, and reads V in blocks of 32
rows, each token's output accumulators stored to its output between blocks
and loaded back (a float32 store and load are exact). Per score, softmax and
output element the operations and their order are unchanged, so the output
bytes are the same; counts and merges are per token, as above. K and V are
read from L2 or memory once per 8 tokens instead of once per token.

With head_dim up to 256, both steps of an item are register-blocked like a
GEMM micro-kernel. The item's queries (8 tokens, times 2 with pairs of
heads) are taken in quads, and each quad's q is transposed once
(`gb_scores_tiled`: element e of the 4 queries in one vector). A pass of the
scores step computes 4 queries against 2 cached K rows: per step of 4
elements it loads the quad's 4 transposed vectors and one vector of each K
row, and does 8 `fmla` by element, 0.75 loads per `fmla` instead of 1.5
(pairs) or 2 (one head). Lane block b, element m of this kernel is lane
4b + m of the 8 accumulators of `dot_f32_avx2` and of the pair path: each
accumulates the same products from +0 in the same order, and the additions
that reduce them, the NaN mapping and the scale are the same operations lane
by lane, so every score has the same bits. The output step (`gb_v_tiled`)
packs the quad's 4 probabilities per position into one vector and, over the
positions all 4 queries reach in a block of 32, accumulates 16 columns of
the 4 outputs per pass (one V load per 4 queries); the positions only some
queries reach follow one query at a time, before the next block. Each output
element is still the fused multiply-adds of p_t * v_t from +0, t ascending.

### 8-bit KV cache (`--kv q8`)

Each cached K or V row of one head is `head_dim` int8 values followed by
one 16-bit float scale per block of 32 (`head_dim * 17 / 16` bytes: 136 for
`head_dim` 128). A row is written as llama.cpp's q8_0 writes a block, with
the rounding of its SIMD paths, on both engines (`KVQ_ROW` here, `kvq_row`
on x86): amax = the largest |x| of the block, d = amax / 127 (a float32
division), the stored scale is d rounded to a 16-bit float (to nearest
even), q = x * (1 / d) rounded to the nearest integer, ties to even, and
saturated to int8; when the stored scale is 0 the block's q are 0.

Scores read K as llama.cpp's CPU backend reads a q8_0 K cache (`vec_dot`
of q8_0 by q8_0): the query head is quantized as a cached row is (the same
`KVQ_ROW` / `kvq_row`), then per cached row and block b the int8 products
are added up as an int32, i_b, which is exact (`sdot` here, its ARMv8.0 form
`smull` / `sadalp` in the `A64_PORTABLE` build; `vpsignb`, `vpmaddubsw`,
`vpmaddwd` on x86). t_b = i_b * (dq_b * dk_b): the product of two 16-bit
scales is exact in float32, so t_b is rounded once. The score is
(t0 + t1) + (t2 + t3), blocks past `head_dim / 32` counting as 0 (two
`faddp`, two `vhaddps`), then times the attention scale, with x86's default
NaN for ARM's. One routine per engine does this for a range of positions of
one query head (`q8_scores` here, `q8_scores_avx2` on x86, which walks the
paged cache's block table, four rows a pass); the one-head path, the pair
path and the prompt chunks (`gb_scores_tiled`, `GA_BLOCK`) all call it, so
their scores are the same bytes. On x86 CPUs with AVX-512 F, BW, VL and VNNI
(`q8z_detect`), a prompt chunk's scores go to `q8_scores_zq` instead: up to
16 query heads (a group's rows, and both heads of a pair) as the lanes, the
queries quantized and stored transposed plus 128 (unsigned), `vpdpbusd`
against each row's broadcast dwords giving i_b + 128 sum(k), and sum(k) from
`vpsadbw`, so i_b is the same exact integer; the steps after it are the ones
above. x86 decode with `--kv q8` uses its AVX2 attention items, not the
AVX-512 ones (`gbz_*`).

V is read by widening a row exactly: int8 * scale is a product of an 8-bit
integer and an 11-bit significand, which float32 holds without rounding.
The widened values go through the float32 arithmetic of the 32-bit cache in
the same order (`KV_LD8Q` in the pair path, `saxpy_f32q` for one head,
`GB_WIDENQ` for prompt chunks). So the output is the same on every machine
and thread count, and depends only on the stored rows and the query; the
AVX1 and SSE2 builds refuse the flag.

`g_kv_f16` holds the format (0 float32, 1 16-bit, 2 8-bit; `main.s` passes 3
for `--kv q8`, `model_init` settles it). `KVHALF` turns float32 byte counts
into cache byte counts (`* 17 / 64` for 8-bit). Qwen3.5 layers and
`head_dim` over 128 refuse `--kv q8` with the same message on both engines.

### YaRN

A `qwen3` GGUF file with `qwen3.rope.scaling.type` = `yarn` (keys 166..168:
the type, `factor` as float32, `original_context_length`; `GG_YARN`, `GG_YS`,
`GG_YOCTX`) gets `CTX_YARN_S` and `CTX_YARN_OCTX`; `gg_plan` refuses a factor
not above 1 (or not finite) and a missing original context. `model_init`
calls `arch_rope_yarn` after the inverse frequencies are made (`inv[i] =
base^(-2i / rot_dim)` in float64): llama.cpp's `rope_yarn` with
`beta_fast` 32, `beta_slow` 1 and `ext_factor` 1, applied to the inverse
frequencies once instead of to every angle. llama.cpp's correction dims are
`floor` and `ceil` of `rot_dim * ln(L / (2 pi beta)) / (2 ln base)`;
`arch_rope_yarn` finds the same integers by comparing f(k) = base^(-2k /
rot_dim) (the table, or a table entry divided by base past it) with
2 pi beta / L, so no logarithm enters them: low is one less than the count
of k < rot_dim with f(k) >= 2 pi 32 / L (at least 0), high the first k with
f(k) <= 2 pi / L (at most rot_dim - 1). Then per i: y = clamp((i - low) /
max(0.001, high - low), 0, 1), mix = 1 - y, inv[i] *= (1 - mix) / factor +
mix. cos and sin are multiplied by `CTX_ROPE_AF` = (float)(1 + 0.1 ln
factor) (`arch_rope_cs`, as phi3's attention factor), with ln factor from
a fixed series in float64 (factor = m 2^e, z = (m - 1) / (m + 1), 24 terms
of 2 z^(2j+1) / (2j + 1), plus e ln 2). The x86 engine (`arch.asm`,
`g_arch_ys`, `g_arch_yoctx`; keys 146..148 of its default build) does the same
float64 operations in the same order, so both engines give the same bytes.
`scripts/gguf_ref.py` computes the reference with llama.cpp's logarithms.

### Memory and the context

`model_init` calls `ctx_mem_cap` once the KV cache format is settled and
before the arena is sized: with `g_mem_div` set (`main.s`: the worker slots
times `--mem-share`), `CTX_MAX_SEQ` becomes at most the positions whose
K and V rows (every full-attention layer, and the Mamba-2 layers too, as
the x86 engine's cache keeps a place for each; `g_mem_div` copies: one arena
per slot) fit in 7/8 of `mem_avail()`, and not less than min(256, the
context asked for); Gemma 4, whose KV store is its own, is not capped. `g_mem_low` keeps the context asked for, and `main.s` prints
both. `mem_avail` (`threads.s`, next to the cgroup CPU quota code, whose
`--cgroup-root` it follows) is MemAvailable of `/proc/meminfo`, at most the
cgroup mount root's limit less its usage less the inactive file pages of
its `memory.stat` (v2: `memory.max`, `memory.current`, `inactive_file`; v1:
`memory/memory.limit_in_bytes`, `memory.usage_in_bytes`,
`total_inactive_file`; a limit of 2^62 or more is none), 0 when
`/proc/meminfo` cannot be read (the bare-metal image: no cap). A request
past the lowered context is then refused like any request past the context
(error 8). The x86 engine does the same (`ctx_mem_cap` in
`shared/transformer.asm`, `mem_avail` in `shared/threads.asm`).

### Profiling build

`--defsym TFB_PROF=1` on `transformer.s` and `main.s` adds timer counts per
category (matmuls, phases, attention, embeddings, sampling) to `--batch`,
printed as `[prof] ...` with the timer frequency.

### Prompt-chunk trace build

`make inference-a64-trace` -> `build/a64/trace/asm-llm`: the run-time
selection build with `threads.s`, `transformer.s` and `main.s` assembled with
`--defsym A64_TRACE=1`, plus `aarch64/trace.s`. Every other binary is built
without it and contains none of its code (the default binary is
byte-identical with or without the trace sources). Output, all on stderr:

- At startup, after `tp_init` and `tfb_prefill_init`: `[trace]
  midr=<sysfs MIDR_EL1 text> i8mm=<0|1> kernel=<Q8 kernel>
  threads=<pool size> tick_hz=<cntfrq_el0>
  prompt_matmul=<batched|plain|off> weights_thp=<0|1> phase_pairs=<0|1>`
  (`batched`: prompt chunks run `q8b_range`; `plain`: one vector at a time;
  `weights_thp`: huge pages asked for the Q8_0 matrices, see "NUMA weight
  copy").
- After each `tfb_prefill`: `[trace] chunk=C pos=P n=N wall_us=W
  serial_us=S`, then one line per job kind that ran:
  `[trace] chunk=C <kind> jobs=J wall_us=W busy_us=b0,b1,.. wait_us=w0,..
  rows=r0,..`. Kinds: `qkv`, `o`, `gateup`, `down` (the batched matmuls),
  `attn`, the phases `ph_in`, `ph_qk`, `ph_ao`, `ph_post`, `ph_silu`,
  `ph_res_in`, `ph_res_fin`, and `dn` (a Qwen3.5 model's DeltaNet phases and
  head jobs; its conv is in `serial_us`). `wall_us` is the main thread's time from just
  before the dispatch to the join, summed over the chunk's jobs of that kind
  (28 per kind for Qwen3-0.6B, one per layer). Lists are per pool thread,
  tid 0 first (the main thread): `busy_us` the time inside the chunks it
  claimed, `wait_us` = `wall_us` - `busy_us` (claiming, spinning, sleeping,
  waking, idle at the join), `rows` the matmul rows or phase / attention
  items it computed. `serial_us` is the main thread's serial part
  (embedding rows, RoPE tables). `wall_us` of the header is the whole chunk.
- After the prompt (CLI runs): the same lines with `chunk=all`, summed over
  every chunk.

Times are integer microseconds from `cntvct_el0`. Per claimed chunk the
pool reads the timer twice and adds two counters in the thread's own
256-byte slot before its release of `CLAIM_DONE`; the main thread reads the
slots after its join. Printing happens between chunks, outside the timed
windows, but inside the run's `prefill:` time. With one thread there is no
pool and `busy_us` stays 0.

`--trace-phase-pairs` (trace build only) makes each phase item two
sequences (2i, 2i+1) instead of one, so both halves of an `il8mmla` input
pair (`q8b_quant`) are written by the same thread. Output bytes are the
same; it exists to measure the cost of the pair layout's shared cache lines
(below).

What the batched path shares between threads, per prompt chunk of B tokens
(reference for reading the trace):

- `q8b_quant` (`il8mmla`) writes token s's codes into 8-byte pieces of the
  pair s/2, interleaved with token s^1's in every 64-byte line, and both
  tokens' scales into one 8-byte slot. Phase items are claimed one sequence
  at a time (`A64_ATTN_CHUNK` 1), so the two tokens of a pair are usually
  quantized by two threads at once and every line of the pair moves between
  their caches. Per layer that is K/32 x 64 bytes per pair for each of
  `ph_in` / `ph_res_in` (K = dim), `ph_ao` (q_dim), `ph_post` (dim) and
  `ph_silu` (hidden_dim). `q8b_quant_plain` (the other kernels) writes token
  s's codes at s*K and scales at s*K/8: no line is shared when K is a multiple of 512
  (every Qwen3-0.6B matrix).
- `q8b_range` walks a row range one 4-row group at a time and, per group,
  every pair of the chunk: the group's weights (4 x (K + K/16) bytes) stay
  in L1, the activations (B x (K + K/8) bytes: 36 KiB at K = 1024, 72 KiB at
  2048, 108 KiB at 3072 for B = 32) are read again for each group, from L2
  when they exceed L1 (`o` and `down` on Qwen3-0.6B). `q8b_plain` keeps a
  16-row tile of weights (16 x (K + K/16) bytes) and reads one token's
  activations at a time.
- Every claim and every completed chunk is an atomic on the `tp_claim` line
  (`CLAIM_WORD` and `CLAIM_DONE` share it), which the main thread polls with
  `ldar` once its own chunks are done. Matmul jobs take about 4N claims;
  phase and attention jobs one claim per item (B per phase job).

### Tests

Batched against single runs: `--batch B` output against single runs of the
same token lists, on synthetic models and real Qwen3-0.6B Q8_0, B = 2 to 16,
1 to 4 threads, under qemu (`make test-batch-a64`). Prompt chunks: the same
test reads long token lists in chunks and one token at a time, with every
Q8 kernel and every Q4 kernel (Q4_0 and Q4_K files) of the fast build and
with the exact build, and on the Qwen3.5 fixtures (q2 with fp16 and fp32
scales, q4, q5 with fewer key than value heads, q6) with `il8mmla`,
`il16sdot`, `r1none` and the exact build, and requires the
chunks to be used (`--print-prompt-chunks`) and the same tokens and logits;
every e2e suite runs with them on (the Qwen3.5 ones included). Paired attention: every e2e suite, since
it changes no bytes. Worker slots against one request at a time:
`make test-slots-a64`.

## Measured performance

Decode speed against llama.cpp on every machine: [docs/BENCHMARKS.md](../docs/BENCHMARKS.md).
Time to first response with prompt chunks and one token at a time per Graviton generation, and thread scaling on 16- and 64-vCPU Graviton4 and Graviton5 instances: [TTFR](../docs/BENCHMARKS.md#time-to-first-response-ttfr), [Thread count and instance size](../docs/BENCHMARKS.md#thread-count-and-instance-size).

## Model shapes and the larger Qwen3 models

Both engines take every dimension from the `.asmbin` header; nothing in the
forward pass, the kernels, the thread pool or the worker protocol is sized
for Qwen3-0.6B. Audit for Qwen3-1.7B (dim 2048, hidden 6144, 28 layers,
16/8 heads) and Qwen3-4B (dim 2560, hidden 9728, 36 layers, 32/8 heads,
q_dim 4096 > dim), both engines:

- File offsets and sizes: the header stores the section offsets, the layer
  stride and the file size as u64 (only the dimensions are u32); both
  loaders use them with 64-bit arithmetic, `fstat`'s 64-bit `st_size` is
  the file size the offsets are checked against, and every `row * stride`, `layer *
  stride` and KV-cache product is a 64-bit multiply. The Qwen3-4B v2 file
  (4,284,422,336 B) is just under 2^32 bytes, the v1 file over it; offsets
  above 2^31 occur in both. Nothing needed a change.
- q / k / v widths: the fused Q+K+V matmul uses M = q_dim + 2 kv_dim and
  K = dim; o_proj uses M = dim, K = q_dim; the attention reads
  `n_heads * head_dim` from buf_q. Arena buffers are sized from q_dim and
  kv_dim. Already correct for q_dim != dim (0.6B has q_dim 2048 > dim 1024).
- Fused matmuls assume q/k/v and gate/up are contiguous in the file. The
  exporter pads each matrix to 64 bytes, so this holds when every matrix
  size is a multiple of 64: true whenever head_dim and hidden_dim are
  multiples of 32 (the row stride K + K/16 or K + K/8 is even), which the
  load check enforces.
- Row alignment: v2 row strides of Qwen3-4B (2720 for K = 2560, 10336 for
  K = 9728) are multiples of 32, not 64; every kernel loads weights with
  unaligned loads (x86 `vmovdqu`, A64 `ldp`/`ld1`), and the kernel tests
  already covered strides that are not even multiples of 32 (K = 1056).
- K multiples: the exact kernels (x86 and A64) do 128-value steps plus a
  32-value tail, the fast kernels likewise; K = 2048 / 2560 / 4096 / 6144 /
  9728 are all multiples of 128, the synthetic shapes use K = 160 and 608
  to keep the tail paths covered. The activation buffer `q8_xq` holds
  Q8_MAX_K = 32768 values on both engines (`MODEL_MAX_K`): Qwen3-32B's
  largest K is 25600, Qwen2.5-7B's 18944; larger K is refused at load time.
  Every buffer sized by it is static: `q8_xq` and its scales and block sums,
  `q8_row_tmp`, the prompt chunks' and batched decode's quantized inputs
  (`q8b_px`, `q8b_ps`, `q8b_pxsum`, `q8b_pxi8`; x86 `q8b_xq`, `q8b_xs`), the
  x86 GGUF loader's row buffers, the VNNI kernel's `q8v_xc` / `q8v_se` and
  the x86 per-head attention counters (`ga_left`, MODEL_MAX_K / 32 heads).
  .bss at 32768 against 16384 (ARM also with `ld_mats` for five matrices
  per layer and the untied head, +65 KB): ARM exact 3.35 MB (2.54), fast
  3.40 MB (2.58), bare-metal image 3.65 MB (2.82), x86 default build
  14.83 MB (8.05; its 128-token prompt chunks hold three K-wide tables per
  token), x86 Qwen3.5 build 1.50 MB (1.30). The pages
  a model's K does not reach are never touched: peak RSS of an 8-token
  Qwen3-0.6B run before and after, within run-to-run noise: x86 native
  635.6 / 635.8 MB, ARM fast under qemu 646.2 / 646.2 MB. They stay static rather than sized at load because the
  kernels address them PC-relative.
  The accumulators are not affected: products are summed per block of 32
  in int32 and then in float.
- Thread pool: rows (x86 static ceil(M/N), A64 claim word with M < 2^23)
  and heads (32 for 4B) are 64-bit counts; M up to 151,936.
- Copy table (`q8il.inc`, 1024 entries): 4 matrices per layer plus the LM
  head, 145 for 36 layers. A full table would only skip the copy (same
  bytes); the load check caps layers at 255 so that it never fills.
- KV cache: `n_layers * max_seq * kv_dim * 4` per K and V (half with `--kv
  f16`, `* 17 / 64` with `--kv q8`), anonymous, 64-bit size (4B at the
  default context of 2048: 576 MiB together in float32).
- Worker protocol: no field depends on the model size beyond u32 vocab,
  context length and token ids.
- Exporter: reads shards via each shard's own header (index file
  optional and cross-checked); streams row blocks (peak RSS 148 MB for a
  full-size 4B checkpoint) instead of holding whole tensors and float32
  temporaries in memory (several GB for the 4B embedding); writes an untied
  lm_head after the final norm (offset at 112); refuses non-Qwen3,
  rope-scaled, sliding-window and out-of-limit configs. Output
  for 0.6B is byte-identical to upstream's exporter, which reads only
  `model.safetensors` and writes an untied model as if tied.

`model_check` (shared/transformer.asm, aarch64/transformer.s) runs in
`model_init` after the magic / version check; on failure `model_init`
unmaps the file and returns -5 and `main` prints the check's line on stderr
and exits with status 2 (other load failures keep "error: failed to load
.asmbin model", status 2). Checks, in order, with identical text on both
engines:

| check | message |
|---|---|
| file of 128 bytes or more (before the magic / version check) | `error: model file is shorter than the 128-byte .asmbin header` |
| header file size <= actual size | `error: model file is shorter than its header says (truncated or incomplete copy)` |
| v1, v2, v4, tied: 0 at header offset 112 (`HDR_OFF_LM_HEAD`) | `error: model header sets both tied embeddings and an lm_head offset` |
| untied (v1, v2, v4): an offset at 112; Q4 v3: tied | `error: model header has neither tied embeddings nor an lm_head` |
| untied: the offset 64-byte aligned, 128 or more | `error: lm_head offset (header off_lm_head) is not 64-byte aligned or points into the header` |
| untied: no Q4_0 embedding | `error: Q4 embedding / LM head flag is only valid when embeddings are tied` |
| `HDR_FLAG_QK_NORM` set | `error: model header lacks the QK-norm flag: not a Qwen3 .asmbin` |
| hash mask = 2^19 - 1 | `error: tokenizer merge table is not 2^19 slots` |
| no zero dimension, vocab or max_seq | `error: model header has a zero dimension` |
| n_layers <= 255 | `error: model has more than 255 layers` |
| dim, hidden_dim % 32 = 0 | `error: dim and hidden_dim must be multiples of 32` |
| head_dim % 32 = 0 (saxpy / rope / rmsnorm steps) | `error: head_dim must be a multiple of 32` |
| n_heads % n_kv_heads = 0 | `error: n_heads must be a multiple of n_kv_heads` |
| dim, hidden_dim, q_dim <= 32768 | `error: dim, hidden_dim and n_heads*head_dim must be at most 32768` |
| vocab > 151668, EOS ids < vocab | `error: vocab_size is too small for the Qwen3 special tokens` |
| layer_stride >= one layer's tensors | `error: layer_stride is smaller than one layer's tensors` |
| embedding, layers, final norm inside the file | `error: a tensor in the model header lies outside the file` |
| tokenizer section header inside the file | `error: tokenizer section header lies outside the file` |
| the tokenizer's four tables inside the file | `error: a tokenizer table lies outside the file` |
| token offsets do not descend, the last one fits the token bytes | `error: tokenizer token offsets descend or run past the token bytes` |

The order and the text are upstream's (`shared/transformer.asm`). The x86
engine makes the tokenizer checks inside `model_check`; the ARM loader makes
the header check there and the table checks where it lists the tables
(`loader.s`), so a file with one fault gets the same line from both, and a
file with a tokenizer fault and overlapping matrices gets the loader's
overlap line on ARM.

None of this is in the per-token path: the kernels' objects (`matmul.o`,
`threads.o`, `math.o`) assemble to the same `.text` as before on both
architectures, and `transformer_forward` / `gqa_attn_range` to the same
instructions (only their addresses moved).

Tests: e2e cases `s4*`, `s5*`, `tdet-s4-*`, `tdet-s5-*` (all suites that
run the e2e matrix: exact, fast, rt with every kernel, NUMA copy, repack),
`err-shape-*` (one per check); kernel tests with K = 608, 2560, 4096, 6144
and 9728; `make test-bigfile` (`tests/bigfile_test.py`: a sparse 4.3 GB copy
of synth-s1-v2 with the embedding straddling 2^32 and the layers above it,
x86, exact and every fast kernel plus the NUMA copy, identical to the
original; the copy cut short is rejected); `make test-export`
(`scripts/test_export.py` on checkpoints from `scripts/make_synth_hf.py`).
`scripts/make_synth_hf.py --shape q4 --shards 3` writes a full-size
random-weight Qwen3-4B checkpoint (8 GB BF16) for an end-to-end export and
run outside the test suites. `scripts/verify_real_model.sh` is the
procedure for real weights.

## Qwen3.5 (`.asmbin` v3)

Qwen3.5-2B is a hybrid model: 24 layers in the pattern 6 x (3 Gated DeltaNet +
1 full attention), dim 2048, hidden 6144, vocabulary 248,320. Its file format
is `.asmbin` v3 (`scripts/ASMBIN_V3.md`): the v1 / v2 header fields, then a
v3 extension up to byte 256, and a table with one descriptor per layer (type
and up to 16 file offsets) instead of a uniform layer stride. The format, the
exporter and the x86 kernel are the work of an upstream pull request (author
tcsenpai); their commits are in this repository unchanged apart from merges. The
x86 code is under `%ifdef QWEN35` in `shared/*.asm`.

Files: `aarch64/transformer.s` (layer table, `deltanet_layer`,
`deltanet_heads_range`, `rope_heads`, `model_check_v3`), `aarch64/loader.s`,
`aarch64/math.s` (`sigmoid_mul_avx2`, `scale_f32_avx2`, `conv4_step_avx2`,
`deltanet_head_avx2`),
`aarch64/tokenizer.s`, `aarch64/main.s`; x86: `shared/transformer.asm`
(`model_check` for v3), `01-qwen3-inference/main.asm`.

### Decisions

- **Reference = upstream's x86 code as a Linux binary.** Upstream builds the
  `QWEN35` kernel only for the bare-metal OS. `make inference
  MODEL_ARCH=qwen35` (or `make inference-qwen35`) assembles the same shared
  sources with `-DQWEN35=1` plus `01-qwen3-inference/main.asm` into
  `build/asm-llm-qwen35` (objects in `build/q35/`). What had to be added to
  the Linux side, all under `%ifdef QWEN35`: sampling and argmax over the
  header's `argmax_limit` instead of the vocabulary (`pick_next_token`), the
  header's `<|im_end|>` / newline ids when a chat turn is closed in the KV
  sequence, the v3 load checks, and the longer READY frame. The forward pass
  is upstream's. That binary reads the Qwen3.5 layout only, as upstream's
  kernel does, and refuses a Q4 file by name ("The two version 3 layouts").
  The Qwen3.5 work left the default x86 binary (`build/asm-llm`),
  `test_math`, the trainer and the default bare-metal kernel byte-identical
  (checked with sha256 against a build of the commit before it; the Q4
  support, added on top, changes the default binary).
- **One ARM binary for v1, v2 and both v3 layouts.** `model_init` turns either layout
  into one table (`CTX_LAYER_TAB`, 128 bytes per layer: type, 12 tensor
  pointers in descriptor-slot order, rows of the fused projection, columns of
  the output projection). For v1 / v2 the table is the pointer walk over the
  uniform layer stride, done once at load; `transformer_forward` only reads
  the table. A v1 / v2 file is a model whose layers are all type 0,
  rotary dims = head_dim, no output gate, sampling limit = vocabulary, the
  Qwen3 token ids. The Qwen3 output is unchanged (every Qwen3 suite passes
  on this code, see "Verified").
- **Arithmetic = upstream's x86 code, operation for operation**, so exact
  mode is byte-identical with `build/asm-llm-qwen35`. Where upstream's code
  and the Hugging Face definition could differ, upstream's code wins; the
  numpy reference (below) is the check on the math.
- **DeltaNet heads on the pool.** The x86 Linux build runs the per-head work
  on the calling thread (the bare-metal kernel has a `tp_deltanet` job).
  Here it is a pool job without a change to `threads.s`: `deltanet_layer`
  calls `tp_gqa_attn(0, 0, 0, n_heads)`, and `gqa_attn_range` hands a job
  whose packed argument is 0 (never valid for attention: gqa_ratio >= 1) to
  `deltanet_heads_range(h0, h1)`. Heads only read shared inputs written
  before the dispatch and write their own slices, so the bytes do not depend
  on the thread count (thread-determinism groups in the matrix).
- **v3 load checks on Linux only.** `model_check` for v3 (x86) /
  `model_check_v3` (A64) run in the Linux engines; the bare-metal kernel is
  left as upstream wrote it (its own type / shape checks, error -5).
- **READY frame.** For a v3 model the worker's READY payload is 76 bytes: the
  36 bytes as before, then ten u32: ids of `<|im_start|>`, `<|im_end|>`,
  `<think>`, `</think>`, "user", "assistant", "\n", "\n\n", the sampling
  limit, and 1 if thinking appends `<think>\n`. For v1 / v2 it stays 36
  bytes. The Go front end builds its template from these ids
  (`server/template.go`); a v3 frame has no id for "system", so that role
  name is sent as text.
- **Exporter.** Upstream's v3 writer is merged into the exporter of this
  branch (`Checkpoint`: shards, row-block streaming, refusals with exit
  status 2); its v3 output is byte-identical to upstream's exporter on a
  fabricated checkpoint (`make test-export`). It refuses what the engines
  refuse (below).
- **Fixture change.** `bad_version.asmbin` now carries version 9: version 3
  is a real format for every binary.

### Layer math as implemented

Per token, residual stream `x` (dim floats). Norm vectors hold `1 + w`
(baked by the exporter; flag2 bit 1), so `rmsnorm` is the Qwen3 one:
`x * rsqrt(mean(x^2) + eps) * stored`.

Every layer: `n = rmsnorm(x, in_norm)`; `x += mixer(n)`; `n =
rmsnorm(x, post_norm)`; `[g | u] = W_gateup n` (one matmul); `x += W_down
(silu(g) * u)`. After the last layer `logits = E rmsnorm(x, final_norm)`
(tied embedding, all vocabulary rows; only ids below `argmax_limit` are
picked).

Full attention (type 0), `mixer(n)`:

1. `[q | k | v | gate] = W_proj n`, one matmul of `q_dim + 2 kv_dim +
   q_dim` rows (without the gate flag: no gate rows).
2. per head `q = rmsnorm(q, q_norm)`, `k = rmsnorm(k, k_norm)`.
3. split-half RoPE on the first `rot_dim` dims of each head (pairs `(i, i +
   rot_dim/2)`, `inv_freq_i = theta^(-2i / rot_dim)` in f64, sin / cos of
   `pos * inv_freq` as for Qwen3); the other dims are not rotated.
4. K and V rows stored in the KV cache of this full-attention layer (the
   cache is indexed by the layer's ordinal among full-attention layers).
5. per head: scores = `k_cache . q / sqrt(head_dim)`, softmax, `o = probs .
   v_cache` (GQA: head h uses KV head `h / (n_heads / n_kv_heads)`).
6. `o *= sigmoid(gate)` (flag2 bit 0), then `W_out o`.

Gated DeltaNet (type 1), `H` heads of dim 128, `C = 3 * H * 128`:

1. `[qkv | z] = W_proj n`, one matmul of `C + H*128` rows; `a_h = W_a[h] .
   n`, `b_h = W_b[h] . n` (fp32 weights, `dot_f32_avx2`).
2. causal depthwise conv over the `C` channels with the last 3 pre-conv
   vectors of this layer: `y = ((h0*w0 + h1*w1) + h2*w2) + cur*w3`, each
   product and sum rounded on its own; history <- `[h1, h2, cur]`; then
   `y = silu(y)` (computed as `silu_mul(y, ones)`, as x86).
3. per head h, `q, k, v` = its 128-float slices of `y`:
   `q *= 1 / sqrt(sum(q^2) + 1e-6)`, `q *= (float)(1 / sqrt(128.0))`,
   `k *= 1 / sqrt(sum(k^2) + 1e-6)` (f32; the sum is `dot_f32_avx2`);
   in f64: `sp = a_h + dt_bias_h`; `softplus = sp > 20 ? sp : log(1 +
   exp(sp))`; `g = softplus * negExpA_h`; `dec = (float)exp(g)`;
   `beta = (float)(1 / (1 + exp(-b_h)))` (`exp_f64`, `log_f64`).
4. state `S` (128 keys x 128 values per head): `kv = S^T k`; `delta = (v -
   dec * kv) * beta`; `S <- dec * S + k (x) delta`; `o = S^T q`. In
   `deltanet_head_avx2` every value column is independent and runs over the
   key index in the x86 order with the x86 fusion (`fmla` for
   `vfmadd231ps`, separate `fmul` for `vmulps`); x86 holds 64 columns in 8
   ymm accumulators per half, A64 in 16 q registers.
5. `o_h = rmsnorm(o_h, gnorm_w)` (plain `w`, eps = the model's), then
   `z = silu(z) * o` and `W_out z`.

Chat template: `<|im_start|>user\n TEXT <|im_end|>\n<|im_start|>assistant\n`,
then `<think>\n\n</think>\n\n` without `--think`. With `--think` a v3 model
gets `<think>\n` appended (Qwen3: nothing), as upstream's kernel does. All ids
come from the header. The golden prompt of `scripts/qwen35/golden_2b.json`
has this form for thinking off.

### State layout

Arena additions (all sizes from the header):

| Buffer | Size | Notes |
|---|---|---|
| projection region (`CTX_BUF_Q`) | `max(q + 2 kv + gate, C + H*128) * 4` | `CTX_BUF_K` / `CTX_BUF_V` point into it |
| `CTX_BUF_ATT_OUT` | `max(q_dim, H*128) * 4` | attention output / DeltaNet `o` |
| KV cache | `n_full * max_seq * kv_dim * 4`, twice | full-attention layers only |
| `CTX_BUF_DN_STATE` | `n_lin * H * 65536` | `S`, 64 KiB per head and layer |
| `CTX_BUF_DN_CONV` | `n_lin * 3 * C * 4` | conv history, right after the state |
| `CTX_BUF_MISC` | 1024 | `a` at +0, `b` at +256 (at most 64 heads) |
| `CTX_BUF_ONES` | `C * 4` | 1.0f |
| `CTX_LAYER_TAB` | `n_layers * 128` | the layer table |

The DeltaNet state and conv history are cleared whenever a forward pass or
a prompt chunk runs at position 0 (first token, `/clear`, a context-full
reset, a worker request with RESET, a discarded prefill). The engines only ever continue from the
current position or restart at 0 (`g_chat_pos` is never set back to an
earlier non-zero value), which a recurrent state needs.

Qwen3.5-2B, computed from these formulas (not measured): state 18 layers x
16 heads x 64 KiB = 18.9 MB; conv history 1.3 MB; KV cache 24.6 KB per
position (6 layers x 512 floats x 2), 100.7 MB at the header's 4096
positions; logits and probabilities 2 MB. The file is 2,015,746,176 bytes
(`ASMBIN_V3.md`); the fast build's interleaved or NUMA copy keeps the
embedding resident twice (540 MB more), as for Qwen3.

### Limits

Checked at load by both Linux engines (one `error:` line, exit status 2,
same order and text; `gen_synth_model.py` `Q35_ERRORS` has one broken file
per check): file not shorter than its header says; tied embeddings (offset
112 zero) or an untied Q8_0 head at offset 112 (64-byte aligned, past the
256-byte header, inside the file), as for v1/v2/v4; the QK-norm flag; merge table of 2^19 slots; no zero dimension; at most 255
layers; `dim`, `hidden_dim`, `head_dim` multiples of 32; `n_heads` a multiple
of `n_kv_heads`; `dim`, `hidden_dim`, `n_heads * head_dim` at most 32,768;
rotary dims a multiple of 16 and at most `head_dim`; EOS ids, template ids
and the sampling limit inside the vocabulary; the layer table inside the
file; layer types 0 or 1 only; with DeltaNet layers: 1 to 64 value heads, a
whole number of them per key head, head dim 128, conv kernel 4; every tensor a
layer's type needs present in its descriptor and inside the file; embedding,
final norm and tokenizer inside the file. The exporter also refuses more than
64 layers (the header's layer-type mask is one u64).

Not limits of the format but of the kernels: the DeltaNet head dim (128) and
conv kernel (4) are fixed in `deltanet_head_avx2` / `conv4_step_avx2` on
both architectures, and the `a` / `b` scratch holds 64 heads.

Qwen3.5-4B: not examined (no config or weights here). Nothing is sized for
2B: dims, layer count and pattern, head counts, rotary dims, vocabulary and
token ids come from the header, and the synthetic shapes use other values
for each. It would load if it stays inside the limits above; if its
DeltaNet head dim is not 128, its key and value head counts differ, or a
row is longer than 32,768, the kernels on both architectures need work
first. A v3 file over 4 GiB was not tested (`test-bigfile` covers v2).

Tokenizer: byte-level BPE behind the regex pre-tokenizer ("Pre-tokenizer"
below), as for Qwen3. The golden prompt of `golden_2b.json` must come out
identical (checked by `verify_qwen35_real.sh` on real weights only; not run
again since the pre-tokenizer became the default).

### Verified, and how

All on the x86-64 development host (2 cores, AVX2), A64 under `qemu-aarch64
-cpu max`, with synthetic models (`gen_synth_model.py --arch qwen35`:
random weights, fp16 and fp32 block scales):

| Shape | dim / hidden | layers | attention heads / KV / head_dim / rotary | DeltaNet heads | vocabulary |
|---|---|---|---|---|---|
| q1 | 64 / 96 | LLLF | 4 / 2 / 32 / 16, gate | 2 | 248,320 with the Qwen3.5-2B ids |
| q2 | 96 / 160 | LLLFLLLF | 3 / 1 / 64 / 32, gate | 3 | 8,192, other ids |
| q3 | 32 / 64 | FL | 2 / 2 / 32 / 32, no gate | 1 | 8,192 |
| q4 | 512 / 1536 | 6 x LLLF | 8 / 2 / 64 / 16, gate | 4 | 8,192 |

q4 has the 2B structure at a quarter of its width. In every model the
embedding rows from the sampling limit on have their scales multiplied by
50, so an argmax over the whole vocabulary would pick them. q2 has a
`dt_bias` above 20 (the other softplus branch) and boosted EOS rows.

1. **x86 vs ARM exact** (`make test-q35-e2e-a64`): `e2e.py record --matrix
   qwen35` records `build/asm-llm-qwen35` over 164 invocations (greedy,
   sampling, `--think`, `--raw`, `--tokens` including ids from the sampling
   limit on, logit dumps, long prompts, chat sessions with `/clear` and a
   context-full reset, thread counts 1 to 64, the 27 broken files); the
   exact ARM build reproduces stdout, stderr, exit code and dump files byte
   for byte.
2. **Fast mode** (`make test-q35-fast-a64`, `test-q35-rt-a64`): the fast
   build against the recordings under the rules of `fast_e2e.py` (the
   sampling limit applies to its argmax and margin checks); then each of the
   five kernels and the default choice, without and with
   `--numa-interleave=1`, against the V19 engine on all 164 cases: same
   bytes (12 passes).
3. **Numpy reference** (`make test-q35-ref`, `aarch64/tests/q35_ref.py`):
   `scripts/qwen35/ref_asmbin.py` implements the model in numpy from the
   `.asmbin` file (same formulas as upstream's `ref_numpy.py`, which reads
   the safetensors file; inputs of every Q8_0 product quantized as the
   engines do). For the x86 engine, ARM exact and ARM fast, on 7 models and 5
   prompts each: every model has prompts whose logits agree with the
   reference to 1e-5 of the logit range (observed 6e-8 to 1e-7), including
   the 24-layer q4; the others are within 6e-2 with cosine above 0.99. The
   two levels come from the int8 rounding of activations: a 1e-7 difference
   now and then moves a value across a rounding boundary and the one-step
   change spreads (the reference shows the same against itself when
   perturbed by 1e-7).
4. **Worker and server** (`make test-q35-worker-a64`,
   `test-q35-worker-x86`, `test-q35-server`, `test-q35-server-x86`): the
   worker protocol suite on v3 models (READY ids, CHAT segment == CLI `-p`
   with and without thinking, the front end's template == CHAT, continue ==
   REPL, limits, cancel, errors, fuzz); the Go front end's integration test
   on a v3 model.
5. **Exporter** (`make test-export`): a fabricated Qwen3.5 checkpoint
   (`make_synth_hf.py --shape q35a|q35b`: `text_config`, tensors under
   `model.language_model.`, a vision tensor to ignore, special tokens in
   `tokenizer_config.json`) exports to the same bytes as upstream's exporter,
   single file == shards, header fields as expected, untied LM head and a
   DeltaNet head dim of 64 refused; the x86 Qwen3.5 engine and ARM exact
   print the same bytes on the exported files.
6. **Qwen3 unchanged**: the Qwen3 suites pass on the ARM code with Qwen3.5 (records
   in [docs/VERIFICATION.md](../docs/VERIFICATION.md)), and the default x86 binaries are byte-identical
   to those built without the Qwen3.5 code.
7. **Kernel golden vectors** (`make test-kernels-a64`): `sigmoid_mul_avx2`,
   `scale_f32_avx2`, `conv4_step_avx2` and `deltanet_head_avx2` run in the
   x86 driver (its `math.asm` is assembled with `-DQWEN35=1`) and in the
   A64 driver on 1,020 cases with zeros, negative zeros, denormals and
   mixed magnitudes; same bytes, and the A64 driver's callee-saved register
   check passes. A planted change (dec * kv fused into the subtraction)
   makes 52 of the 120 head cases differ.
8. `make check-a64-clang`: the sources assemble with clang.

On the development host `scripts/verify_qwen35_real.sh` ran on synthetic
models, with a golden file written by the numpy reference (`ref_asmbin.py
--golden-out`).

### Real weights on hardware

Qwen3.5-2B exported from the Hugging Face files: 2,015,746,176 bytes, sha256
`9cc4697b605aa5dcea5bb2a9cf1be22eee13eccfc12f87c00d897589e8b44e94`.
`verify_qwen35_real.sh` passes its six checks in exact and in fast mode on an
Apple M5 (Linux VM) and on Graviton2, 3, 4 and 5 (`.16xlarge`): prompt token
ids, generated ids and the 16 step-by-step ids of `golden_2b.json` (Hugging
Face float32), the golden top-1, equal output across thread counts. The
FINGERPRINT (`8682a95a...4c32b6`) is the same on all five machines; on the M5
exact and fast give the same stdout hashes on the five prompts. On each
Graviton every kernel at 1 and 32 threads, NUMA copy on and off, gives the
plain kernel's bytes (16-20 combinations per chip). Peak RSS with a short
prompt on Graviton2: 2.0 GB (`r1legacy`), 2.6 GB with a copying kernel.
Decode speed against llama.cpp is in
[docs/BENCHMARKS.md](../docs/BENCHMARKS.md#graviton-and-apple-m5-qwen35-2b); the kernel
table was not retuned for this model.

### Not verified

See [docs/VERIFICATION.md](../docs/VERIFICATION.md#not-tested).

## Mixture of experts (GGUF `qwen35moe`: Qwen3.6-35B-A3B)

Qwen3.6-35B-A3B is the Qwen3.5 hybrid (40 layers, 10 x (3 Gated DeltaNet +
1 full attention), dim 2048) with a mixture-of-experts FFN: 256 experts of
width 512, 8 per token, and a shared expert of width 512 whose output is
scaled by `sigmoid(w . x)`. The engine reads llama.cpp's GGUF files of it
directly (`general.architecture qwen35moe`); there is no `.asmbin` form.

Files: `aarch64/moe.inc` (included by `transformer.s`), `aarch64/gguf.s`
(keys, tensors, plan), `scripts/gguf_ref.py` (numpy reference),
`aarch64/tests/gen_moe_gguf.py`, `aarch64/tests/moe_test.py`.

### What the GGUF file differs in

- Keys under `qwen35moe.`: the Qwen3.5 ones without `feed_forward_length`,
  plus `expert_count`, `expert_used_count`, `expert_feed_forward_length`,
  `expert_shared_feed_forward_length`. Refused outside 1..256 experts, 1..16
  per token, an expert width that is a multiple of 256 up to 2048 (one line).
- DeltaNet key heads `ssm.group_count` (16), value heads
  `ssm.time_step_rank` (32). llama.cpp's converter stores the value heads
  tiled (`[k0 .. k15 | k0 .. k15]`): value head `j` reads key head `j % 16`,
  where a Hugging Face / `.asmbin` file has `j / 2`. `CTX_LIN_TILED` (set by
  `gg_plan` for any GGUF file with fewer key than value heads) selects the
  index in `deltanet_heads_range`; the rest of the DeltaNet code is the
  grouped-head code. A Qwen3.5 GGUF file with grouped heads now loads too.
- An untied `output.weight` (kept in `CTX_LM_PTR`, as for Qwen3 GGUF files).
- Per layer: `ffn_gate_inp` (router, F32 [dim, E]), `ffn_gate_exps` /
  `ffn_up_exps` [dim, F, E], `ffn_down_exps` [F, dim, E] (3D, expert-major),
  `ffn_{gate,up,down}_shexp`, `ffn_gate_inp_shexp` (F32 [dim]).
- The Qwen3.6 chat template (8,057 bytes, FNV-1a `0x77679534b83745d6`) is a
  known template; the CLI renders the built-in Qwen template (thinking off
  unless `--think`).

### Layout

- The shared expert is the layer's dense FFN: slots 4 / 5, `hidden_dim` =
  its width, the dense code's weight types.
- The router and the shared expert's gate stay F32 (items, `LT_MOE_ROUTER`,
  `LT_MOE_SHG`).
- The experts are two matrices per layer, never repacked: `LT_MOE_GU` holds
  every expert's gate rows (E x F, expert-major), then every expert's up
  rows; `LT_MOE_DOWN` the down rows (E x dim, K = F). Q4_K stays Q4_K where
  gate and up both are; every other type becomes Q8_0 rows at load (Q5_K,
  Q6_K through the existing conversions). A plain-row matrix is what every
  build's kernels take at any row offset (`q8_miss_fn`), so an expert is a
  pointer and a row count.
- Prompts are read in chunks (`tfb_moe`, below); `--batch` / `--slots`
  refuse a mixture of experts (`tfb_setup`, decode 1).

### Arithmetic (exact mode: the same bytes at every thread count)

Per token and layer, on the post-attention-normed `x`:

1. `logits[e] = router[e] . x`: one `dot_f32_avx2` per expert (the order of
   the W_a / W_b dots), a pool job split by expert only.
2. Top-k in rank order: larger logit first, then lower expert id; -0 counts
   as +0, NaN as -inf. One pass with an insertion list; an equal logit never
   displaces an entry already in it.
3. `e_j = (float)exp_f64((double)(l_j - l_0))`, `S` their float sum in rank
   order, `w_j = e_j / S` (llama.cpp: softmax over all experts, then the
   selected weights renormalised; the same values but for rounding).
4. `x` quantized once; one pool job (`gqa_attn_range` packed argument 2,
   `moe_range`) computes the k experts' gate and up rows in blocks of 4 rows,
   each row one `matmul_q8_0_range` dot; then `h = silu(gate) * up` per expert.
5. `y_e = down_e . h_e`: one `tp_matmul_q8_0` per expert (h_e quantized on
   its own, as one token's activations are).
6. Shared expert: the dense FFN into its own buffer; `gs = (float)(1 / (1 +
   exp_f64(-(shg . x))))`.
7. `out[r] = fma(gs, s[r], fma(w_e, y_e[r], ... fma(w_e0, y_e0[r], 0)))`,
   the experts in ascending id (not rank), the shared one last, every term
   an `fmla` on its own output lane. The caller adds the residual.

Dispatches per layer: router, gate | up, k downs, the shared expert's two;
fusing the downs into one job (activations per expert) is the next step for
speed.

### Prompt chunks (`tfb_moe`)

A chunk's FFN runs by expert, so an expert's weights are read once for all
the chunk's tokens that picked it:

1. Routes: one pool job computes every token's router logits (blocks of 4
   experts for all tokens, so the rows stay in cache) and quantizes each
   token's `x` once (`q8_quant_to`); then each token in order takes its top-k,
   weights and `gs` (`moe_pick`, steps 2-3; its `--dump-experts` record in
   slot order).
2. The shared expert runs as a dense model's chunk FFN (`tfb_mm` on the
   inputs `PH_POST` quantized, `PH_SILU`, down) into a buffer of its own.
3. One pool job over (expert with tokens, block of 32 gate | up rows): each
   tile of 16 rows runs on each of the expert's tokens in turn (up to 8
   while it is in cache) through `q8_xfn`, the kernel entry `q8b_plain`
   would call for one vector anywhere in memory; `h = silu(gate) * up` of
   the block is quantized as that block of the pair's input to down (a
   block of 32 quantizes on its own).
4. One pool job over blocks of R output rows (R = 64, halved down to 8 to
   give each thread 4 items): `acc_t = 0`, then for each expert with tokens
   in ascending id, its R down rows on each of its tokens' `h`, `acc_t =
   fma(w, y, acc_t)`; then `x_t = fma(gs_t, s_t, acc_t)`.

Each row is the kernel's row result for that vector, the block quantizations
are those of the whole vector, and `acc_t` takes its experts in ascending id
from 0, so each token gets the bytes of step 7 above, whatever the thread
count or R: a chunked prompt and `--dump-all-logits` give the same logits.
Six dispatches a layer replace up to 3 per expert with tokens plus one per
token (on Graviton3 at 8 threads, the workers' spin time in a 512-token
prompt fell from ~19% to ~4% of the profile). A mixture takes `q8b_pf_q4` in
`tfb_setup` (`pf_q4_sel`) whatever its types, so the shared expert's inputs
are each vector's plain codes (il8mmla would otherwise write its pair
layout). Where `q8_xfn` has no one-vector entry (fast mode's Q4_K chunks,
`q4kb`, which quantize inputs per 256; builds without `q8b_plain`), steps 3
and 4 run per expert as before: their x quantized as vectors 0 .. n-1
(`q8b_quant`), one batched matmul each for gate, up and down, then the fma
chain. `q4kb` is the exception every Q4_K model has; with `--no-q4k-batch`
it matches too.

### Verified, and how

- Synthetic (`gen_moe_gguf.py`: dim 256, 4 layers LLLF, 2 key / 4 value
  DeltaNet heads, 16 experts top-4, width 256; router rows copied so that
  five experts of layer 0 tie to the bit and only four can be taken; a
  Q4_K_M-shaped file with Q4_K gate / up and Q5_K / Q6_K down; a file with
  equal head counts and top-1; five refusals) against `gguf_ref.py`
  (`make test-moe-a64`): the engine picks the reference's experts, in rank
  order, in every layer of every prompt whose logits agree to 1e-5, and the
  same expert sets on all 14 x 4 (token, layer) pairs of a longer prompt;
  half or more of the one-token prompts agree to about 1e-7 of the logit
  spread (ties included), the rest and the longer prompts to 1e-2 after an
  int8 rounding falls the other way (the Qwen3.5 behaviour above); exact and
  fast give the same bytes at 1, 3, 8 and 17 threads.
- Real weights on an Apple M5 Max (Linux VM, 16 vCPUs):
  - Unsloth's Qwen3.6-35B-A3B-Q8_0.gguf: correct short answers; exact and
    fast give the same logits at 4, 7 and 16 threads; peak RSS 34.4 GiB.
    Against `gguf_ref.py` on 8 tokens: the same top-1 at all 8, KL 1.8e-3,
    largest difference 5e-3 (first token) to 2.5e-2 (last) of the spread;
    the same expert set in 279 of 320 (token, layer) pairs, all of the first
    and third token's 40 layers; each other pair has one expert swapped, 74
    of the 78 swapped entries at rank 8, more of them the further the
    hidden state has drifted.
    Against llama.cpp (CPU build of f10ff3b, its `ffn_moe_topk` /
    `ffn_moe_logits` taps, the same 93 tokens of English text): the same
    expert set in 3,370 of 3,720 (token, layer) pairs (90.6%; token 0 all
    40 layers, tokens 1-3 99.2%, later tokens about 90%). Each difference is
    an expert llama.cpp ranks 9th to 13th, its router logit within 2.2e-2 of
    the spread below llama.cpp's 8th (median 2.2e-3); llama.cpp's own 8th-9th
    margin is under 2e-2 of the spread in 75% of all pairs, so the eighth
    slot is close to a tie most of the time. Logits: the same top-1 at 88 of
    93 positions, KL(llama.cpp || TIE) 1.3e-3; perplexity of the text 7.31
    (llama.cpp 7.38).
  - Unsloth's UD-Q4_K_M file: the Q8_0 file's answer to the same prompt,
    the same logits at 3 and 8 threads, peak RSS 24.4 GiB.
  - Prompt chunks: a 115-token chat prompt (one chunk of 114 tokens) gives
    the logits of one token at a time, byte for byte, in exact mode at 16
    threads, on the Q8_0 and the UD-Q4_K_M file. Speed was not measured
    usefully (the host was saturated by other work).
- Synthetic prompt chunks (`make test-moe-a64`, "modes"): a prompt of two
  chunks gives the last logits and text of one token at a time on all three
  files, exact and fast (`--no-q4k-batch`); a 284-token prompt (three
  chunks) the same at 1 and 5 threads, il8mmla included.
- Pool jobs over experts x row blocks (Graviton3: r7g.2xlarge and
  r7g.4xlarge): a 512-token prompt on the Q8_0 file gives the same logits
  chunked and one token at a time, in the dual build at 3, 5, 8 and 16
  threads and in the exact and fast builds at 16, the same as the commit
  before; on the UD-Q4_K_M file the dual build's (`--exact`) at 3 and 16
  threads, the same as the commit before. Prefill of the 500-token benchmark
  prompt (median of 3, tok/s at 1 / 8 / 16 threads): Q8_0 17.2 / 100.4 /
  152.7 before, 17.4 / 111.1 / 183.2 after; UD-Q4_K_M exact 14.5 / 88.3 /
  138.6 before, 14.6 / 91.3 / 146.4 after; UD-Q4_K_M fast (q4kb, the
  per-expert path) unchanged at 18.2 / 101.6 / 151.2. The comparison
  below, rerun against the commit before: 1,920 comparisons on 188 files
  (the generated files, the three MoE files, the same real files), all
  the same; chunked logits of the MoE files the same at 1, 3, 8 and 17
  threads in every build and mode.
- Every other model's output is unchanged: the exact, fast and dual
  binaries of the commit before and after (dual also with `--fast` and
  `--fast-prompt`) print the same bytes (text, errors, `--dump-all-logits`
  files) on all 177 files `gen_synth_model.py` (both architectures) and
  `gen_gguf.py` write, refusals included, and on real Qwen3-0.6B (Q8_0,
  Q4_K_M, `.asmbin`), Qwen3.5-2B (Q8_0, Q4_K_M, `.asmbin`), Llama-3.2-1B,
  Qwen2.5-0.5B and SmolLM2-360M files: 1,874 comparisons. No Mistral or
  Phi-4-mini file was compared.

### Qwen3-Next (GGUF `qwen3next`)

Qwen3-Next-80B-A3B runs the forward pass above unchanged; only `gguf.s` (and
`shared/gguf.asm`) know the file:

- `general.architecture qwen3next` sets `GG_MOE` and `GG_NEXT`. Its keys are
  read as the qwen35moe ones (`gg_alias9` swaps the 9-byte prefix in a copy of
  the name; a missing key is reported under the file's own prefix).
  `general.architecture` comes first in llama.cpp's files, so the prefix is
  known before any other key. No `full_attention_interval`: 4.
- `CTX_LIN_TILED` stays 0: these files keep the Hugging Face value-head order.
- `ssm_ba` (tensor kind 43) gives slots 10 and 11 through `GI_BAROWS`
  items (`gg_item_ba`): value head i is file row (i / r) * 2r + part * r +
  i % r, decoded as `GI_FROWS` decodes a row (F32 copied).
- `ssm_in` (kind 44, older files) gives W_proj as four runs of one tensor:
  q, k (blocks of D rows), v, z (blocks of r D rows), one block per key head,
  2D + 2rD rows apart. `ME_GRP` above 16 bits holds a block size per run
  (16 bits each) and `ME_GMASK >> 16` the rows from block to block; with the
  upper bits 0 both mean what they did (every other block of `ME_GRP` rows,
  Qwen3.5's attn_q), so no other file's matrices change. `gg_add_proj`
  shifts the per-run sizes with the runs it hands to a piece.
- The shared expert's gate may be any vector type (F16, BF16 in the
  published files): a `GI_FROWS` item.
- The template must be ChatML without a system message and without
  `<think>` (`gg_tpl_sniff` kind 6); the header gets `HDR_FLAG2_NO_THINK`,
  the loader sets `CTX_TPL_THINK_NL` to 2, and `tok_build_chat_prompt` then
  appends no think block. `g_tok_marks` is cleared (Qwen3's pre-tokenizer).
- `MOE_MAX_E` is 512 (moe.inc's per-expert arrays); nothing else in the
  mixture-of-experts code depends on the count.

Tests: `gen_moe_gguf.py` writes three qwen3next files (Q8_0 without the
interval key and an F16 gate; the older `ssm_in` layout with Q4_K experts,
Q6_K down rows and a BF16 gate; 320 experts, 10 per token, Q4_K `ssm_ba`)
and four refusals; `scripts/gguf_ref.py` reads them.

## Mamba-2 layers (GGUF `granitehybrid`: Granite 4.0-H)

Granite 4.0-H is a hybrid of Mamba-2 and attention layers: micro (3B) has 40
layers, 4 of them attention (layers 5, 15, 25, 35), dim 2048, a dense SwiGLU
FFN of 8192 in every layer, Mamba-2 with 64 heads of 64 channels, state size
128, one group of B / C, conv kernel 4. Attention has no position encoding.
Granite's four scales (embedding, residual, attention, logit) are those of
Granite 3.x and are applied the same way (`.Lgp_family`, "SmolLM2 and
Granite 3.x"). The engine reads llama.cpp's GGUF files
(`general.architecture granitehybrid`); the x86-64 engine too (default
build), with the same exact-mode bytes ("The x86-64 engine" below).

Files: `aarch64/gguf.s` (keys `granitehybrid.*`, `.Lgp_gh`),
`aarch64/transformer.s` (`mamba2_layer`, `ssm_conv_one`, `ssm_post_one`,
`mamba_heads_range`, `.Ltb_ssm`, `PH_SSM_POST`), `aarch64/math.s`
(`ssm_scan_head`), `aarch64/arch.s` (`AF_NO_ROPE`, templates 14-16),
`scripts/arch_ref.py` (the float64 reference).

### What the GGUF file has

- Keys under `granitehybrid.`: the nine dimension keys (`head_count_kv` an
  array: 0 for a Mamba-2 layer, one number for the attention layers), the
  four Granite scales, `ssm.conv_kernel`, `ssm.state_size`,
  `ssm.group_count`, `ssm.time_step_rank` (heads), `ssm.inner_size`,
  `expert_count` (0 for the dense files) and `rope.scaling.finetuned`
  (false: no RoPE). Refused (one line): experts (h-tiny, h-small), RoPE, KV
  heads that differ between attention layers, conv kernel other than 4, a
  head width that is not a multiple of 16, a state size that is not a
  multiple of 4, groups that do not divide the heads, a norm group that is
  not a multiple of 32 channels.
- Per Mamba-2 layer: `ssm_in` [dim, inner + C + H] (rows z | x B C | dt,
  C = inner + 2 G N), `ssm_conv1d.weight` F32 [4, C] and `.bias` [C],
  `ssm_dt.bias` [H], `ssm_a` [1, H] (-exp(A_log)), `ssm_d` [1, H],
  `ssm_norm` [inner] (or [inner / G, G]), `ssm_out` [inner, dim]; then
  `ffn_norm` and the dense FFN as in every layer.
- `tokenizer.ggml.pre` `dbrx`: llama.cpp's regex for it is Llama 3's, with
  numbers in runs of up to three and without Llama 3's whole-token rule
  (`GG_PRE` 6).

### Layout

A Mamba-2 layer is layer type 2 (`LAYER_TYPE_MAMBA2`). Slots: 0 attn_norm,
1 ffn_norm, 2 `ssm_in` (one matrix; Q4_K stays Q4_K, any other type
becomes Q8_0), 3 `ssm_out`, 4 / 5 the FFN, 6 the conv weights tap-major
(`GI_CONV`, as Qwen3.5's), 7 A, 8 dt bias, 9 norm weights, 10 conv bias,
11 D. An attention layer is type 0 with q | k | v one matrix (all Q4_K stays
Q4_K, else all Q8_0), `AF_NO_ROPE` skips RoPE in `arch_qk`. The shape is in
`CTX_SSM_*`; the state uses the DeltaNet buffers: `CTX_BUF_DN_STATE`
[n_ssm][H][N][P] f32 (state index major, channels contiguous) and
`CTX_BUF_DN_CONV` [n_ssm][3][C], cleared together at position 0 and
copied whole by the code that keeps a sequence's recurrent state (worker
SCORE, speculative steps; `CTX_DN_ZERO_BYTES`). The projection region holds
inner + C + H floats (`CTX_CONV_DIM` = C, `CTX_VAL_DIM` = inner + H).
Prompt-chunk slots without a KV cache get no Mamba-2 state (a chunk runs on
the sequence's).

Micro, from these formulas: state 36 layers x 64 heads x 64 x 128 x 4 B =
75.5 MB; conv history 1.9 MB; KV cache 4 layers x 1024 x 2 x 4 B = 32 KB
per position.

### Arithmetic (exact mode: the same bytes at every thread count)

Per token and Mamba-2 layer, on the normed input:

1. `[z | xBC | dt] = W_in x` (one matmul).
2. `xBC = silu(conv4(xBC) + b)`: `conv4_step_avx2`'s order (`((h0 w0 + h1
   w1) + h2 w2) + x w3`, each product and sum rounded on its own), then the
   bias added, then SiLU as `silu_mul_avx2(x, ones)`.
3. Per head h (a pool job over heads, packed argument 4), group `g = h / (H /
   G)`: in f64 `v = dt_h + dt_bias_h`, `sp = v > 20 ? v : log(1 + exp(v))`
   (`exp_f64`, `log_f64`), `dt = (float)sp`, `dA = (float)exp((double)dt *
   A_h)`; then for every channel p alone (`ssm_scan_head`): `xdt = x_p * dt`,
   for n = 0 .. N-1 `s = S[n][p] * dA; s = fma(xdt, B_g[n], s); S[n][p] = s;
   acc = fma(s, C_g[n], acc)` from +0, and `y_p = acc + x_p * D_h`. No
   channel mixes with another, so the bytes do not depend on the vector
   width or the thread count.
4. `z = silu(z) * y`, then `rmsnorm` per group of inner / G channels with the
   file's epsilon (not the one the Granite residual scale changes) times the
   norm weights (`ssm_post_one`).
5. `out = W_out z`; the caller adds it to the residual stream.

llama.cpp computes step 3 with `expf` in f32 and reduces each channel's
state over n in SIMD lanes; the bytes differ from it (the scan is not its
order), not the math.

### Prompt chunks (`.Ltb_ssm`)

`ssm_in` and `ssm_out` run as one batched matmul each for the chunk's
tokens; the conv runs token after token on the main thread (one history per
layer; a speculative step's history is copied after each token, as for
DeltaNet); the head job runs each head over the chunk's tokens in order
(`g_ssm_job` + 16 = tokens; a speculative step's head state is copied after
each token to `g_dn_snapv`); `PH_SSM_POST` does step 4 and quantizes z per
token on the pool. Each token gets the bytes of one token at a time: a
chunked prompt and `--dump-all-logits` give the same logits.

### Verified, and how

- Against llama.cpp (CPU build of 0a59041, through its C API: the same token
  ids in one batch, logits of every position, then greedy decoding) on 10
  chat prompts, granite-4.0-h-350m and micro Q8_0 (IBM's files), Apple M5
  (Linux VM): prompt ids equal on 10 of 10 (the file's template rendered with
  jinja2, `llama-tokenize`); KL over every prompt position 1.0e-2 (350m) and
  3.9e-3 (micro); the same greedy 32 tokens on 6 / 10 (350m) and 9 / 10
  (micro), each difference at a near tie. llama.cpp against itself with a
  32-bit instead of its default 16-bit KV cache: KL 1e-2 on 350m.
- Against `scripts/arch_ref.py` (float64, unquantized activations), last
  position: 350m on three prompts KL(ref || TIE) 2.2e-6, 5.3e-3, 5.4e-4
  and KL(ref || llama.cpp) 5.1e-6, 5.8e-3, 2.6e-3; micro on the prompt where
  the two engines' first token differs: the reference picks TIE's token (KL
  8.3e-3 TIE, 9.8e-3 llama.cpp).
- Exact and fast builds (350m and micro Q8_0, M5 VM): the same logits and
  text at 1, 3, 8 and 16 threads; a chunked prompt equals one token at a
  time in both; the dual build with `--exact` equals the exact build. On
  Graviton4 (`scripts/bench/reproduce.sh`, 350m, 1b, micro Q8_0 and
  Q4_K_M) the same text at 1, 8 and 16 threads in every round, exact and
  fast.
- Kernel golden vectors (`make test-kernels-a64`): `ssm_scan_head` of
  `shared/math.asm` (x86, AVX2; the kernel the x86 engine runs) recorded by `gen_golden.py` on 160 cases (head widths 16 to
  128, state sizes 4 to 156, zero and denormal decays, empty states) and the
  A64 kernel give the same bytes; with `x * D` fused into the sum on A64,
  118 of the 160 differ.
- Every other GGUF family is unchanged: `make test-gguf-a64`,
  `test-moe-a64`, `test-gemma-a64` pass.

### The x86-64 engine

Files: `shared/gguf.asm` (keys `granitehybrid.*`, `gg_header_gh`,
`gg_gh_layer`), `shared/granite.inc` (`gh_mamba`, `gh_chunk`,
`gh_heads_range`, `gh_conv_range`, `gh_j_post`), `shared/math.asm`
(`ssm_scan_head`, `conv4_step_avx2` / `conv4_step_ld` in the default
build), `shared/arch.asm` (`AF_NO_ROPE`, templates 14 to 16),
`shared/pretok.asm` (`g_tok_gpt2` = 2).

The x86 loader builds an `.asmbin` image in memory (`gguf_load`); a
granitehybrid file gets every layer in the `.asmbin` layer layout (the
norms, q | k | v and attn_output, the FFN), so the attention layers and
every layer's FFN run as a granite file's do in `transformer_forward` and
`transformer_forward_batch`. In a Mamba-2 layer the attention tensors'
places are left unwritten (anonymous memory: never touched, never
resident), and after its FFN, from a 64-byte boundary, come its own
tensors: conv weights tap-major, conv bias, A, dt bias, D, norm weights,
`ssm_in`, `ssm_out` (Q4_K stays Q4_K, any other type becomes Q8_0, as
above), their addresses in `g_gh_lt` (`GHL_*`). Every layer reserves the
bytes of a Mamba-2 layer's tensors there (`gg_gh_ext`), so the stride stays
uniform. A Mamba-2 layer calls `gh_mamba` (one token) or `gh_chunk` (a
prompt chunk) between its input norm and the residual add; both do the
operations of `mamba2_layer` / `.Ltb_ssm` in the same order with the x86
kernels whose bytes equal the A64 ones (`conv4_step_*`, `vec_add_avx2`,
`silu_mul_avx2`, `rmsnorm_avx2`, `exp_f64`, `log_f64`, `ssm_scan_head`).
In a chunk the conv runs on the pool in 32-channel slices, each over the
tokens in order (a channel never mixes with another), the heads each over
the tokens in order, the gated norm and z's quantization per token. The
state and conv history are one mapping per model (`gh_setup`), cleared at
position 0. One sequence: no slots (the batched-decode path is refused as
for Gemma 4) and no speculative steps (the worker's SPEC answers
`unknown frame type`). The x86 loader also refuses a conv width that is
not a multiple of 32 channels (C = inner + 2 G N; every real file has
one). Not in the AVX1 build (no FMA): there these files are not known.

Verified: `make test-granite-cross` (x86-64 host, the ARM builds under
qemu): the generated files give the same logits and tokens on the x86
engine and the ARM exact and run-time builds; IBM's 350m, 1b, micro Q8_0
and micro Q4_K_M: the same last-position logits, text and logits of every
prompt position on x86-64 (m7i, AVX-512 / AMX; m7a, AVX-512) and arm64 (c8g, c7g, and
the M5's 350m / micro hashes) at 1, 4, 8 and 16 threads
(docs/VERIFICATION.md).

### Not done

Granite 4.0-H tiny and small
(Mamba-2 with a mixture of experts), Nemotron-H with experts
(`nemotron_h_moe`, "Nemotron-H layers" below), batched decode and slots with a
Mamba-2 model (refused by `tfb_setup` as for Qwen3.5), speculative decoding
and the worker's SCORE on a Mamba-2 model (the state copies are in place,
not run).

## Nemotron-H layers (GGUF `nemotron_h`: Nemotron 3 Nano 4B)

Nemotron-H builds on the Mamba-2 layers above, but each of its layers is one
block: Mamba-2, attention, or an FFN, with an RMSNorm in front and the
residual add after (llama.cpp's `nemotron_h` graph). The 4B has 42 layers,
dim 3136: 21 Mamba-2 (96 heads of 80, state 128, 8 groups), 4 attention (40
heads / 8 KV heads of 128, no position encoding, scale 1 / sqrt(128)) and 17
FFN blocks of 12544 (`up`, relu(x)², `down`; no gate). No Granite scales;
untied LM head; vocabulary 131,072. Both engines read it.

Files: `aarch64/gguf.s` (`gg_alias_nm`, the layer map `gg_nm_map`,
`.Lgp_nm_ffn`, `gg_q5_rows`), `aarch64/transformer.s` (`LT_NOFFN`,
`AF_RELU2`, `PH_RELU2`), `aarch64/math.s` (`relu2_f32`), `aarch64/pretok.s`
and `aarch64/tokenizer.s` (tekken, the BOS), `aarch64/arch.s` (template 17);
x86: `shared/gguf.asm` (`gg_alias_nm`, `gg_nm_remap`, `NM_DRY`,
`gg_q5_row`), `shared/transformer.asm` (`GHL_NOFFN`, `bb_j_relu2`),
`shared/math.asm` (`relu2_f32`), `shared/pretok.asm`,
`shared/tokenizer.asm`, `shared/arch.asm`.

### One engine layer: a mixer and the FFN block after it

`x += mixer(norm1(x)); x += ffn(norm2(x))` is two Nemotron-H layers in a row
and also one layer of the engine, so an FFN block joins the Mamba-2 or
attention block before it: the mixer's `attn_norm` is the layer's input
norm, the FFN block's `attn_norm` its post norm. A mixer followed by another
mixer gets `LT_NOFFN` (x86: `GHL_NOFFN`): the single-token pass adds the
mixer's output and goes on to the next layer, a prompt chunk skips
`PH_POST` and the FFN, and `PH_RES_IN` / `PH_RES_FIN` (x86: the next
layer's 2a) add it. The 4B becomes 25 engine layers. Which file layers go
together comes from the per-layer arrays: `head_count_kv` > 0 is attention,
`feed_forward_length` > 0 an FFN block, neither Mamba-2. Refused (one line):
an FFN block with no mixer before it, FFN widths that differ, a width not a
multiple of 32, a gate tensor, a layer with both KV heads and a width.

Keys under `nemotron_h.` are read as the same keys under `granitehybrid.`
(`gg_alias_nm` rewrites the name), so the Mamba-2 shape checks and layout
are Granite 4.0-H's; `rope.freq_base` may be absent and the Granite scales
are not wanted. The x86 loader rewrites its tensor records into engine-layer
order once (`gg_nm_remap`); a layer without an FFN block gets the first
FFN block's records as stand-ins, and `gg_walk` lays out their places with
`gg_dry` set (`NM_DRY`: the layout, no bytes written, never resident).
`ffn_up` sits in gate's place, with gate | up's per-layer Q4_K rule; up's own
place is laid out the same way and never written.

### FFN, weights, tokenizer

`AF_RELU2`: the gate | up matmul runs with M = hidden (up's rows only),
then `relu2_f32` (`max(x, 0)`, then one multiply; any vector width gives the
same bytes), then `down`. llama.cpp's Q4_K_M file has `Q5_0` matrices
wherever the row length is dim (3136 is no multiple of 256): `Q5_0` becomes
the engine's Q8_0 rows with no arithmetic (`q - 16` fits in 8 bits; the
block's own fp16 scale), so the engine computes with the file's weights.
`tokenizer.ggml.pre` `pixtral` (or `tekken`) is llama.cpp's TEKKEN: o200k's
expression without the contractions, `\p{N}` one digit at a time, and the
whole-token rule (`GG_PRE` 8, `g_tok_gpt4o` 2). The file asks for a BOS:
template 17 is template 16 after `<s>`, and a `--raw` prompt starts with it
(`g_bpe_bos`). The template's thinking default is on; as for Granite 4.2 the
engine opens the reply with `<think></think>` (thinking off).

### exp at large negative arguments

`exp_f64` has no range reduction below about -708 (2^k is built from the
exponent bits). Granite's files never get there; Nemotron's do (dt * A on
some heads). `mamba_heads_range` (x86: `gh_heads_range`) now gives 0 for
softplus below -110 (log(1 + exp(v)) is 0 in f64 there) and for dA below
-110 (exp is 0 in f32 there), the values llama.cpp's `expf` gives; Granite's
bytes are unchanged.

Not done: `nemotron_h_moe` (Nemotron 3 Nano 30B-A3B): 128 experts of 1856,
6 per token, a sigmoid router whose choice adds `exp_probs_b`, the chosen
weights normalized and times 2.5, ReLU² experts without a gate beside a
ReLU² shared expert of 3712, dim 2688. The engine refuses it (`moe.inc`
takes softmax routing, SwiGLU experts, widths a multiple of 256). Its
Q4_K_M files keep the experts as Q5_0 / Q8_0 (2688 and 1856 are no
multiples of 256): about 31 GB as the engine's Q8_0 rows.

## Not tested, or open

See [docs/VERIFICATION.md](../docs/VERIFICATION.md#not-tested), the single list for the repository.

## Worker mode (`--worker`)

Both engines implement it (x86: `01-qwen3-inference/main.asm`, tested by
`make test-worker-x86`). `asm-llm -m MODEL [-t N] [-c CTX] --worker` turns
the binary into a
long-lived worker that a front end (`server/`) drives over stdin/stdout with
binary frames, one request at a time, or with `--slots N` up to N side by
side ("Slots (`--slots N`)" below). The flag is additive: without it the
CLI and REPL are unchanged (all e2e cases byte-identical; the usage text does
not mention the flag, because changing it would change the usage cases).
In worker mode `-p`, `-n`, `--chat`, `--think`, `--raw`, `--tokens`,
`--temp`, `--topp`, `--seed`, `--dump-logits` and `--print-tokens` are
ignored; every request carries its own settings. Nothing is written to
stderr and nothing is written to disk.

### Framing

All integers little-endian. Every frame is an 8-byte header plus payload:

| off | type | field |
|---|---|---|
| 0 | u32 | payload length (bytes after the header): at most 1,048,576 for a frame the engine reads, 65,536 for one it sends |
| 4 | u8 | protocol version, 1 |
| 5 | u8 | frame type |
| 6 | u16 | reserved, 0 |

Front end -> engine: `0x01` GENERATE, `0x02` CANCEL (empty payload),
`0x03` SCORE, `0x04` POINT.
Engine -> front end: `0x81` READY, `0x82` TOKEN, `0x83` DONE, `0x84` ERROR,
`0x85` SCORED, `0x86` LOGPROBS, `0x87` HIDDEN.

**READY** (sent once after the model is loaded and the pool started;
36 bytes): u32 protocol version, vocab size, context length (`max_seq`
after `-c`), max prompt tokens (the larger of 8192 and the context length),
max generated tokens (8192), EOS id 1,
EOS id 2, threads (the pool size as printed in `threads=`; since the merge
of upstream 47808f6 both engines store `tp_init`'s result in `opt_threads`,
before it this was the raw `-t` value), threads in the pool.
For an `.asmbin` v3 model 40 more bytes follow (76 in all): u32 ids of
`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, "user", "assistant",
"\n", "\n\n", then the sampling limit (ids the engine may generate) and 1
if THINK appends `<think>\n` to a CHAT segment's template. A front end
that builds its own template needs them; token ids in requests are still
accepted up to the vocabulary size.
For a llama (Llama 3.x, Mistral, SmolLM2), qwen2, granite or phi3 GGUF file
("Llama 3.x and Qwen2", "SmolLM2 and Granite 3.x" and "Phi-4-mini" below) 28 more
bytes follow instead (64 in all): u32 the chat template's kind
(`gg_tpl_sniff`: 1 Llama 3.1+, 2 Llama 3.0, 3 DeepSeek-R1, 4 DeepSeek-R1
with `<think>\n` after `<｜Assistant｜>`, 5 Qwen2.5's ChatML with its default
system message, 6 ChatML without one, 7 Mistral v0.3, 8 SmolLM2's ChatML
with its default system message, 9 Granite 3.0 / 3.1, 10 Phi-4-mini), then six u32: the
template's special tokens in the order they first appear in its sequences
(start, user prefix, generation prompt, end of an assistant turn, then
tokens only a front end writes), 0 after the last. Kinds 1 and
2: `<|begin_of_text|>`, `<|start_header_id|>`, `<|end_header_id|>`,
`<|eot_id|>`; 3: `<｜begin▁of▁sentence｜>`, `<｜User｜>`, `<｜Assistant｜>`,
`<｜end▁of▁sentence｜>`; 4: the same with `<think>` before
`<｜end▁of▁sentence｜>`; 5, 6 and 8: `<|im_start|>`, `<|im_end|>`; 7: `<s>`,
`[INST]`, `[/INST]`, `</s>`; 9: `<|start_of_role|>`, `<|end_of_role|>`,
`<|end_of_text|>` (token 0 in Granite's vocabulary, so there the third id
is 0); 10: `<|user|>`, `<|end|>`, `<|assistant|>`, `<|system|>`. EOS 1 and
EOS 2 are the template's end-of-turn ids. The server builds the template
from them (`server/archtmpl.go`). With `--slots` the slot count follows
(68 bytes); the lengths 36, 76 and 64 with or without the slot count (and
a front end's optional feature word after it) never coincide.

**GENERATE** payload: 32 fixed bytes, then `n_segments` segments.

| off | type | field |
|---|---|---|
| 0 | u32 | flags: bit 0 RESET (new conversation: KV position 0), bit 1 THINK (for CHAT segments), bit 2 SEED (reseed the sampler), bit 3 LOGPROBS, bit 4 BIAS, bit 5 GRAMMAR; other bits must be 0 |
| 4 | u32 | max_tokens, 0..8192 |
| 8 | f32 | temperature, 0..100 (0 = greedy) |
| 12 | f32 | top_p, (0, 1] |
| 16 | u64 | seed (used with SEED; 0 is treated as 1, like `--seed`) |
| 24 | u32 | n_segments, 1..4096 |
| 28 | u32 | with LOGPROBS: top_n, 0..20; otherwise 0 |

With BIAS a block follows the last segment: u32 n (1..1024), then n times
{u32 token id (< vocab size), f32 bias, -100..100}. Before every pick the
bias is added to the logit of its token (an id listed twice gets both).
With LOGPROBS every TOKEN frame is preceded by a LOGPROBS frame (below).

With GRAMMAR a grammar block follows (after the bias block, if any): u32
kind, u32 n, n bytes. Kind 1: any JSON object, n = 0. Kind 2: a JSON Schema
of the subset in [docs/STRUCTURED.md](../docs/STRUCTURED.md), n at most
16384. The engine compiles it into the slot's grammar (`jgram.s`,
`shared/jgram.asm`) and from then on picks only tokens that continue a value
of it: greedy takes the argmax if the grammar takes all its bytes, else (and
always when sampling or with LOGPROBS) the logits of the refused ids become
-inf before the argmax or the sampler; the end-of-text ids are allowed only
once the value is complete, and only they once it is. LOGPROBS then describe
the masked logits. A kind other than 1 or 2, or kind 1 with n > 0, is ERROR
5; a block that does not fit the payload, ERROR 6; a schema the compiler
refuses, ERROR 14 with its message (`schema/<path>: <reason>`, at most 239
bytes); no memory for the slot's 1 MiB arena or the vocabulary tables (built
once, at the first grammar), ERROR 12.

Segment: u32 kind, u32 n, then data (no padding).
Kind 1 TOKENS: n token ids (u32 each, each < vocab size).
Kind 2 TEXT: n bytes of UTF-8 (any bytes), encoded with the built-in BPE, no
template (as `--raw`). Kind 3 CHAT: n bytes, no NUL, wrapped exactly like a
CLI prompt (`tok_build_chat_prompt`: user turn, assistant header, empty think
block unless THINK). Segments are concatenated into the prompt.

Validation, in order; a failure answers with ERROR and the worker keeps
serving: fixed part present, flags, max_tokens, temperature, top_p (NaN is
rejected), reserved, segment count; every segment header and its data must
lie inside the payload; token ids < vocab; the prompt buffer (the larger of
8192 tokens and the context length) must hold every segment without
truncation (TEXT: its tokens <= free slots, the encoder answering
TOK_TOO_LONG otherwise; CHAT: n + 16 <= free slots, the template's
reserve); the bias block (count, inside the payload, ids, values;
NaN and infinity are rejected); the grammar block (kind, inside the payload,
the schema); no bytes after the last segment, the bias block or the grammar
block; total tokens >= 1 and <= context length.

A valid request runs through the CLI's own `run_tokens` with `opt_chat = 1`,
so without RESET the KV cache continues from the previous request exactly as
in the `--chat` REPL, including the REPL's automatic reset when
`pos + n_prompt + 64 >= max_seq` (reported in DONE flags) and the closing
`<|im_end|>\n` it feeds after each reply. The sampler state persists between
requests unless SEED is set (as in the REPL).

**TOKEN** (one per generated token, written as soon as it is sampled):
u32 token id, u32 n, n raw token bytes (a token can hold part of a UTF-8
sequence; the front end must buffer). EOS tokens are not sent.

**LOGPROBS** (before the TOKEN frame it describes): f64 ln p of the token,
u32 n = top_n, u32 0, then n times {u32 token id, u32 nbytes, f64 ln p,
nbytes of token text}: the n most likely ids, most likely first, ties to the
lower id. A token text over 255 bytes is sent with nbytes 0. The
probabilities are the softmax of the logits the token was picked from, after
the bias and before the temperature, over the ids the engine can generate
(the whole vocabulary; for a v3 model the ids below its sampling limit).
ln p(t) = (logit[t] - max logit) + ln p(argmax): the float32 softmax of the
sampler (`softmax_avx2`) gives p(argmax), `log_f64` its logarithm, the rest
is two float64 additions, so the exact A64 build and the x86 build send the
same bytes (`make test-score-cross`).

**SCORE** asks for log-probabilities of given continuations instead of
generated text. Payload: u32 flags (only THINK, for CHAT segments), u32
n_segments (1..4096), u64 0, then segments. Two more kinds, both with n = 0
and no data, structure the list:

    prefix segments                      shared by every group (may be empty)
    GROUP (kind 4)  the group's own segments (may be empty in the first group only)
      CAND (kind 5) the candidate's segments (at least one token)
      CAND ...
    GROUP ...

Limits: at least one group, at least one candidate per group, at most 1024
GROUP and CAND markers together, the prompt buffer's tokens in all; prefix + a group's own
tokens: 1..context length; prefix + own + a candidate's tokens minus its
last: at most the context length; candidate ids below the sampling limit.
Errors: 5 for the fixed part, 6 for the structure (a marker with data, a
candidate before the first group, a group without candidates, a later group
without tokens of its own, too many markers, markers in a GENERATE frame),
7, 8, 9 (no prompt tokens, or an empty candidate) as for GENERATE, 12 when
the state copies of a DeltaNet model cannot be mapped.

The engine runs the prefix once from KV position 0, then per group the
group's tokens after it, and reads every candidate's first token from the
logits of that last pass. A candidate of m tokens costs m - 1 passes of its
own (its tokens but the last, each giving the next token's probability); so
a request whose candidates are single tokens costs exactly one pass per
prompt token. Logits are computed only where they are read: at a group's
last token, at the prefix's last token only when the first group adds none,
and at every candidate pass. Going back to the end of the prefix or of a
group costs nothing for attention layers (the KV cache is indexed by
position and later rows are overwritten); for DeltaNet layers the recurrent
state and conv history are copied after the prefix and after a group that
has a candidate of several tokens, and copied back before each use (two
copies of `CTX_DN_ZERO_BYTES`, mapped at the first SCORE; computed for
Qwen3.5-2B: 20 MB each). The score of a candidate is the sum of its tokens' ln p, as
float64, added in token order; ln p as for LOGPROBS.

**SCORED** (24 bytes, one per candidate, in request order, sent when the
candidate is done): u32 group, u32 candidate (within the group), u32 token
count, u32 first token id, f64 score. A SCORE ends with DONE: stop reason 6,
"prompt tokens" = forward passes run, "generated tokens" = SCORED frames,
prefill time = the prefix, decode time = everything after it, KV position 0.
The KV cache is left empty: the next GENERATE starts a new conversation
with or without RESET. CANCEL (polled before every pass) ends it with stop
reason 4 and DONE flag bit 1; a SCORE never continues a conversation.

**POINT** asks for hidden vectors instead of text or scores: the residual
stream after the last layer and the final RMSNorm (what the LM head would
read), at marked tokens. It is what a decision head outside the engine
needs (`server/systemone.go`: Kev's pointer head). Payload as SCORE: u32
flags (only THINK, for CHAT segments), u32 n_segments (1..4096), u64 0,
then segments. The
structure uses GROUP and a third marker kind, 6 MARK (n = 0, no data):

    prefix segments                      shared by every group (may be empty)
    GROUP (kind 4)
      segments (at least one token)  MARK (kind 6)    the vector of the token before the MARK
      segments (at least one token)  MARK
      ...
    GROUP ...

Rules (error 6 otherwise): at least one group; every MARK has at least one
token since the marker before it, so no token is reported twice and no group
is empty; a group ends with a MARK (no tokens after its last one); no CAND
marker; at most 1024 GROUP and MARK markers together. Error 8: the prefix as long
as the context, or prefix + a group's tokens longer than it. Error 5: flags,
the reserved field, or a model whose vector does not fit a frame (`dim * 4 +
16 > 65536`). Errors 7, 8 (prompt buffer) and 12 as for SCORE. Token ids up
to the vocabulary size are accepted (nothing is sampled).

The engine runs the prefix once from KV position 0, then per group its
tokens after the prefix, one pass per token: `prefix + all group tokens`
passes in all. The LM head never runs. A pass at a marked token ends with
the final RMSNorm (`transformer_forward` with `compute_logits = 2`: the
normed vector stays in the residual buffer); every other pass stops after
the last layer. Going back to the end of the prefix is as for SCORE: free
for attention layers, and one copy of the DeltaNet state and conv history,
taken after the prefix and copied back before every group but the first.
The vector at a token depends only on the tokens before it in its row, so
it is the same whether or not earlier tokens carry a MARK, and whether the
group stands alone or among others (`worker_test.py`, group `point`).

**HIDDEN** (16 + 4 * dim bytes, one per MARK, in request order, sent as
soon as its pass is done): u32 group, u32 mark (within the group), u32 dim,
u32 position of the token in its row (prefix length + tokens of the group
before it), then dim float32. A POINT ends with DONE: stop reason 7,
"prompt tokens" = forward passes run, "generated tokens" = HIDDEN frames,
prefill time = the prefix, decode time = everything after it, KV position 0;
the KV cache is left empty, as after a SCORE. CANCEL ends it with stop
reason 4 and DONE flag bit 1. The exact A64 build and the x86 build send the
same bytes (`make test-point-cross`).

**DONE** (40 bytes, ends every request that started generating):

| off | type | field |
|---|---|---|
| 0 | u32 | stop reason: 1 EOS, 2 max_tokens, 3 context full, 4 cancelled, 5 error, 6 scored (SCORE), 7 vectors sent (POINT) |
| 4 | u32 | flags: bit 0 KV cache was reset before prefill (context full), bit 1 KV cache discarded (cancel during prefill) |
| 8 | u32 | prompt tokens processed |
| 12 | u32 | generated tokens (= number of TOKEN frames) |
| 16 | u64 | prefill nanoseconds |
| 24 | u64 | decode nanoseconds |
| 32 | u32 | KV position after the request |
| 36 | u32 | context length |

**ERROR**: u32 code, u32 n, n bytes of ASCII message. Codes: 1 bad frame
header (reserved bits, CANCEL with payload), 2 unsupported version, 3 frame
too large, 4 unknown frame type, 5 invalid request field, 6 malformed
segment list, 7 token id out of range, 8 prompt too long, 9 empty prompt,
10 unexpected frame during generation, 11 truncated frame, 12 out of memory
(SCORE on a DeltaNet model, a grammar), 13 slot busy (`--slots`), 14 schema
refused (GENERATE with GRAMMAR). Codes 2, 3, 10
and 11 are fatal: the worker sends ERROR and exits with status 5 (after a
bad length or version it cannot find the next frame boundary). All others
reject one request.

### Cancellation and end of input

Between tokens (after each TOKEN frame) and before each prefill token the
worker polls stdin with `ppoll` and a zero timeout (one syscall per token).
If a frame is pending it reads its header: CANCEL stops the request with
reason 4. During decode the last emitted token is fed and `<|im_end|>\n`
closed into the KV cache exactly as when max_tokens is reached, so the
conversation can continue; during prefill the partial prompt is dropped (KV
position 0, DONE flag bit 1). EOF stops the request with reason 4, sends
DONE and exits 0. Any other frame stops it with reason 5, then ERROR 10 and
exit 5. A CANCEL that arrives while idle is ignored (the race where the
request ended just before the cancel was sent). EOF at a frame boundary
exits 0 (`tp_shutdown`, `model_free`). A write error on stdout exits 5.

### Slots (`--slots N`)

`--slots N` (2..16) lets one worker run N requests side by side. It needs
batched decode (ARM: `tfb_init`: Qwen3 layers, Q8_0 weights, any kernel,
`--exact` or `--fast`; x86: the default build, Qwen3 layers, Q8_0 weights, see "Slots on
the x86 engine" below); otherwise the worker has one slot, and in every
case it says how many it has. Without the flag nothing changes.

- READY gets one more u32 at the end (40 bytes, or 80 for a v3 model): the
  slots. An engine without slots (the x86 AVX1 and Qwen3.5 builds, a Q4
  model) reports 1. With more than one slot the ARM
  engine adds a feature word (44 or 84 bytes): bit 0 set, SCORE and POINT
  run in a slot beside the others (below); other bits 0. The x86 engine
  sends no feature word.
- The header's reserved field carries the slot, 0..N-1, both ways: a
  GENERATE, CANCEL, SCORE or POINT names its slot, and every frame the
  engine sends for it (TOKEN, LOGPROBS, DONE, ERROR, SCORED, HIDDEN) carries
  the same number. A slot number of N or more is error 1. With one slot the
  field must be 0, as before.
- Error 13, "slot busy": a GENERATE, SCORE or POINT for a slot that has a
  request; on the x86 engine also a SCORE or POINT while any slot has one
  (it runs them alone, on slot 0's buffers and the whole pool). Not fatal.
- Every GENERATE starts a new conversation at KV position 0, RESET or not,
  and nothing is fed after its last token: the front end sends whole
  conversations anyway (`server/`), and a slot frees as soon as its DONE is
  sent. DONE's KV position is the tokens in the cache.
- CANCEL ends one slot's request, as without slots (during its prompt the
  cache is discarded, DONE flag bit 1). EOF on stdin ends every running
  request with a DONE (reason 4), then the worker exits 0. Frames for other
  slots are expected at any time; only a bad header, version, length or a
  truncated frame is fatal.

Scheduling (`ws_step`, run whenever no frame is waiting): each slot reading
its prompt reads one piece of it, up to 128 tokens through `tfb_prefill`
(32 while another slot is busy, `ws_pf_cap`; all but
the last two tokens, as `run_tokens` does) or its last tokens one at a time,
after which it picks its first token. Then every slot that is generating
advances one token: alone through `transformer_forward`, or all of them in
one `transformer_forward_batch` (each weight matrix read once). The slots'
buffer sets move: the generating ones are put in front (`ws_place`), and a
slot reading its prompt is put first, because `tfb_prefill` takes the
current sequence as its slot 0 and borrows the others' activation buffers
(it puts them back, and now also restores g_ctx and every slot it
borrowed). Each slot keeps its own temperature, top_p, generator state,
bias entries (copied out of the receive buffer) and LOGPROBS setting, put
into the globals that `pick_next_token` and `w_emit_logprobs` read around
each call. With slots and no `--kernel`, the worker uses `il8mmla` for the
single-sequence passes too, so a request gives the same tokens whether its
steps run alone or batched. When a request ends, the pages of its KV cache
are given back (`madvise(MADV_DONTNEED)` on whole 64 KiB blocks), so memory
follows the requests that are running.

SCORE and POINT in a slot (ARM): the frame is parsed into the slot's own
prompt buffer, checked as without slots (`rs_check`, `rp_check`), and its
markers copied into the slot (`sl_marks`, with the candidates' running
log-probabilities in `sl_lps`; `ws_dbegin`). It then advances in `ws_step`
like a slot reading its prompt, put first in the same way (`wd_step`). Its
passes are runs of consecutive tokens: the prefix from position 0; per
group of a SCORE its own tokens from the end of the prefix, logits at the
last; per candidate of several tokens one pass per token but the last,
from the end of its group, each with logits; per MARK of a POINT the tokens
since the marker before, the final-norm vector at the last. In a run, the
tokens but the last go through `tfb_prefill` up to 128 at a time (32 while
another slot is busy) while there are
two or more of them, one chunk per step (`wd_feed`), and the rest one pass
each through `transformer_forward` with `compute_logits` 0, then 1 or 2 at
the last. The output is read at once in the same step (`rs_prep`, `rs_lp`,
the SCORED and HIDDEN frames of `run_score` and `run_point`), so nothing
depends on the activation buffers that other slots' chunks borrow between
steps. Chunks give the bytes of one pass per token ([Prompt
chunks](#prompt-chunks-tfb_prefill)) and the single passes use `il8mmla`
as without slots, so the frames are the bytes of the same request alone:
the order of passes, the KV positions, the float64 sums and the DONE counts
("prompt tokens" = passes, "generated tokens" = frames) are run_score's and
run_point's. The passes whose output is read run alone, not as rows of the
batched step. A CANCEL for the slot (read between steps) ends it with stop
reason 4, DONE flag bit 1 and KV position 0; every DONE of a SCORE or POINT
says position 0 and gives the KV pages back. With one slot nothing changes:
`run_score` and `run_point` run as before, and `w_poll_cancel` accepts a
CANCEL with the request's slot number (`w_tag`).

Tests: `aarch64/tests/slots_test.py` (`make test-slots-a64`,
`make test-slots-x86`); group `decide` runs SCORE and POINT in slots.

### Slots on the x86 engine

`01-qwen3-inference/main.asm` (`ws_*`) and `shared/transformer.asm`
(`transformer_decode_batch`), in the default build (FAST_Q8=1, AVX2) for
Qwen3 with Q8_0 weights; the AVX1, FAST_Q8=0 and Qwen3.5 builds and a Q4
model report one slot. The protocol and the scheduling are the ARM
engine's above; the data differ, because the x86 batched path already
keeps per-row activations in the `CTX_BB_*` buffers of prompt
chunks, so between forward passes the only per-sequence state is the KV
cache and the sampler.

- A slot (`sl_tab`, `SL_*`) is a request (its prompt buffer, prompt tokens
  read, KV position, tokens generated, max_tokens, the token to feed next,
  DONE flags and times), its sampler state (temperature, top_p, generator,
  LOGPROBS, bias entries in `sl_bias`) and its own KV block table in the
  `CTX_KV_TABLE` format. Slot 0 is `g_ctx`'s own table and prompt buffer;
  slots 1.. get a table and a prompt buffer from one mapping in `ws_init`,
  and `kv_reserve` maps the whole context once, as `model_init` does for
  `g_ctx`: on Linux one mapping per table, head-major over the context
  (address space; pages as positions are written). A GENERATE is parsed
  straight into its slot's prompt buffer.
- Single-sequence code runs for slot s with s's block table written into
  `g_ctx` (`ws_kv_in`); slot 0's is written back afterwards.
- `ws_step`: each slot reading its prompt reads up to 128 tokens of it (32
  while another slot is busy), a
  `transformer_forward_batch` chunk of all but its last token (one token at
  a time with `--no-batch`); its last token goes through
  `transformer_forward` for logits and the first token is picked. Then one
  generating slot runs `transformer_forward`, two or more one
  `transformer_decode_batch`. Each slot's token is picked from its logits
  row with its own sampler state, put into the globals that
  `pick_next_token` and `w_emit_logprobs` read.
- `transformer_decode_batch(tokens, pos[], B, kv_tables[], logits)` is
  `transformer_forward_batch` with row b at its own position `pos[b]` in
  the sequence whose block table is `kv_tables[b]`: RoPE tables per row,
  the KV store into that table, attention, and every row's final RMSNorm
  and LM head (one batched matmul into `logits + b * vocab * 4`).
  For attention each row has a context of its own (`bb_rows_init`: a copy
  of `g_ctx` in `bb_rctx` with the row's block table, q, output, scratch
  and chunk count), and one pool job (`ga_rows`) runs the `gqa_attn_ctx`
  items of every row: row, head (pairs of heads with an even GQA ratio, as
  `transformer_forward`) and chunk of 512 positions. The per-row work of
  `transformer_forward_batch` runs on the pool too, in prompt chunks as
  well (`tp_run` jobs `bb_j_*`): embedding and RoPE tables, norms with the
  residual add folded in, quantization of the matmul inputs and SwiGLU over
  rows; QK-norm, RoPE and the KV store over rows and KV heads.
  The four layer matmuls and the LM head read each weight matrix once for
  all rows (`bb_matmul`, `matmul_q8_0_batch_range`, which runs the
  single-vector kernel's `ROWDOT` macros per row and token, or on a CPU
  with AVX-512 VNNI `q8v_batch_range`, which runs `ROWDOT`'s operations per
  lane in `ROWDOT`'s order), so each row has the bytes of
  `transformer_forward` for that sequence. Prompt chunks build the same row
  contexts (`bb_rows_init`, every row on `g_ctx`'s block table at
  consecutive positions), so their attention is one job too: `ga_block`
  with pairs of query heads (items of 8 tokens that share each K row and V
  block, every token's operations in its own order), else `ga_rows`.
- When a request ends, `kv_discard` gives back the pages of every KV
  block its slot wrote, in every layer and head (`madvise(MADV_DONTNEED)`:
  the next request reads zeros).
- A SCORE or POINT runs alone, with every slot free (error 13 otherwise),
  and READY has no feature word; a CANCEL during it is accepted with its
  own slot number, as the ARM engine's `w_poll_cancel` does with one slot.

### Implementation notes

- `main.s` only: `worker_main` (frame loop, validation, prompt assembly with
  `tok_encode_bpe` / `tok_build_chat_prompt`), `w_read_exact`, `w_send_tx`,
  `w_send_error`, `w_emit_token`, `w_poll_cancel`. Static buffers in `.bss`
  (1 MiB receive buffer, chat text copy, 256-byte transmit buffer).
- SCORE: the segment loop of GENERATE also records the GROUP / CAND markers
  with the token offset they stand at (`w_marks`); `run_score` checks the
  structure (`rs_check`) and runs it (`rs_forward`, `rs_prep`, `rs_lp`,
  `rs_state_copy`). POINT: the same segment loop and marker list (`w_mode`
  2, MARK in place of CAND); `run_point` checks the structure (`rp_check`),
  runs the passes through
  `rs_forward` and writes each HIDDEN frame as two writes (24 bytes of
  header and fields from `w_tx`, then the vector straight from the
  residual buffer).
  LOGPROBS: `w_emit_logprobs`, which finds the top ids with `argmax_f32`,
  masking each found id with -inf and putting the logits back afterwards.
  BIAS: applied at the top of `pick_next_token` from the entries where they
  lie in the receive buffer; without a worker request that set it the count
  is 0 and the CLI and REPL are unchanged. No new arithmetic kernels: the
  softmax, argmax and logarithm are the ones the sampler and RoPE setup use.
- `run_tokens` changes, all inert without `--worker`: stop reasons stored in
  `w_stop` at each decode exit; TOKEN frame instead of `tok_write_stdout`;
  cancel poll in prefill and decode; no trailing newline, no statistics and
  no `[chat] context full` line in worker mode; counts and KV position
  stored for DONE.
- Tests: `aarch64/tests/worker_test.py` (`make test-worker-a64`): READY;
  CHAT segment == CLI `-p` (greedy, seeded sampling, think, UTF-8), TOKENS ==
  `--tokens`, TEXT == `--raw`, the front end's template == CHAT; several
  requests per process; continue == REPL multi-turn per turn (incl. the
  automatic KV reset with a small `-c`); limits (0 / 8192 / 8193 tokens,
  context full == CLI `-c`, prompt length bounds, token range, NUL, sampling
  ranges); cancel between tokens, during prefill, idle, EOF and unexpected
  frames during generation; every error code; and a seeded fuzz pass of
  mutated, truncated, oversized and garbage frames that fails on any exit
  other than 0 or 5 (a signal shows as a negative status, also under qemu)
  or on a malformed response frame. Groups `score` and `logprobs`: every
  SCORED and LOGPROBS value against ln softmax of the CLI's
  `--dump-all-logits` for the same token sequence (tolerance 2e-4 per token:
  the engine's softmax is float32 with a polynomial exp), candidates of one
  and several tokens, three groups over one prefix, no prefix, pass counts,
  the same bytes on a second run, alone or among other groups, at one
  thread, and after a GENERATE; text candidates; bias against a reference
  with the bias added; every error; cancel and EOF during a SCORE; the fuzz
  pass mutates SCORE and POINT frames too. Group `point`: the LM head is
  applied in Python to every HIDDEN vector (the embedding rows read from the
  model file, the vector quantized per block of 32 as the engines do) and
  must give the CLI's `--dump-all-logits` values for the same token row at
  eight probe ids (tolerance 1e-4 of the logit range); one group, three
  groups over one prefix, no prefix; positions and pass counts; the same
  bytes for a group alone or among others, with or without earlier marks, on
  a second run, at one thread, after a GENERATE and after a SCORE; text
  segments; every error; the context exactly full; 1023 markers; cancel and
  EOF during a POINT. With `--arch qwen35` the same groups run on
  the DeltaNet fixtures, which is what tests the state copies.

## Speculative decoding (SPEC frames)

A front end runs two workers: the target model and a small draft model of
the same tokenizer (Qwen3-0.6B for Qwen3-8B / 14B). For greedy requests
the draft proposes k tokens, the target reads its pending token and the k
drafts in one batched pass with logits at every position, and keeps the
drafts for as long as each is the target's own next token. The method is
llama.cpp's (`common/speculative.cpp`, `tools/server`): draft k, verify in
one batch, accept the longest matching prefix, plus its `--draft-p-min`
(the draft stops at a token it gives less than p_min). The tokens the
target emits are those it generates alone, and its KV cache holds the same
tokens: each logits row of the pass has the bytes of `transformer_forward`
for that token, and the emitted tokens go through `run_tokens`' checks in
its order. Greedy only; a front end sends sampling, LOGPROBS and BIAS
requests as GENERATE. `server/spec.go` is the front end.

### Frames

**SPEC** (front end -> engine, type `0x05`; one slot only, error 4 with
`--slots`): 32 fixed bytes, then segments as in GENERATE (TOKENS, TEXT,
CHAT; no markers).

| off | type | field |
|---|---|---|
| 0 | u32 | flags: bit 0 RESET, bit 1 THINK (as GENERATE), bit 2 PROMPT, bit 3 DRAFT; other bits 0 |
| 4 | u32 | max_tokens, 0..8192 (DRAFT: tokens to propose, 1..16) |
| 8 | u32 | keep (DRAFT without PROMPT): the KV position to go back to, at most the current one |
| 12 | f32 | p_min (DRAFT), 0..1; 0: off |
| 16 | u64 | 0 |
| 24 | u32 | n_segments, 1..4096 |
| 28 | u32 | 0 |

- PROMPT (needs RESET): the tokens are a prompt, read through `run_tokens`
  with max_tokens 0 (the same chunks and kernels as GENERATE, nothing fed
  after it); the next token is the greedy pick of its last logits.
- Target, PROMPT: starts a sequence of at most max_tokens generated tokens
  and emits the first one (TOKEN frame) unless a stop applies.
- Target, no PROMPT: the tokens are drafts d1..dk (k at most 15 and at
  most `max_seq - 1 - pos`) after the pending token g. g, d1..dk are read
  at positions pos.. in one pass with logits at each: ids[i], the pick after
  token i. Then, as `run_tokens` would: take ids[0]; check max_tokens and
  EOS, emit it, check max_tokens and the context; while the token taken is
  d_{i+1}, its logits are already there (ids[i+1]). The first token that
  is not the next draft becomes the pending token (emitted, not fed); the KV
  cache keeps g and the drafts that matched. A CANCEL is read between
  tokens as in GENERATE.
- DRAFT, no PROMPT: back to KV position keep, the tokens fed (the last with
  logits); DRAFT with PROMPT: the prompt as above. Then up to max_tokens
  tokens, greedy, each but the last fed; with p_min a token whose
  probability (softmax of the logits over the sampling limit) is below it
  ends the list before it. Nothing is emitted.

**SPECD** (engine -> front end, `0x88`): u32 stop (0: the sequence goes on;
otherwise the DONE stop reason), u32 tokens emitted by this step (DRAFT:
tokens listed), u32 drafts accepted (a target PROMPT step: how many drafts
one pass can check, 0 when it would read them one token at a time), u32 KV
position, u32 pending token, u32 tokens generated in the sequence, then the
listed ids (DRAFT). Errors as for GENERATE (5 for the fixed part, a target
step without a running sequence, keep past the position or a DeltaNet
state the ring no longer holds; 12 when the ring cannot be mapped).

A round of the front end: target PROMPT (the first token); draft PROMPT
with the same segments plus the pending token, k tokens; then per round the
target checks the draft's tokens, and the draft goes back to
min(its position, the target's) and reads the target's tokens from there
up to the pending one before proposing again. With `DRAFT_ADAPT` the
server picks k per round by measured time per emitted token (0 included: no
draft step); the number of drafts never changes the output, only the time.

### Verify pass (`tfb_verify`)

`tfb_prefill` with the final norm and LM head of every token
(`transformer_forward_batch` with `tfb_nolm` 0: `tfb_run_lm`, one batched
LM-head matmul into each slot's logits) and `q4kb_hold(0)`: in `--fast`,
Q4_K rows of a chunk take the one-vector kernels (the bytes of one token at
a time, as `--no-q4k-batch`) instead of q4kb's activations per 256 values.
The pass runs with the generating kernels (not `mm_prompt`), so each row has
the bytes of `transformer_forward` for its token in every mode and at every
thread count. Each slot's ids are `argmax_f32` over the sampling limit, the
greedy pick of `pick_next_token`. Without prompt chunks (`--no-batch`, a
build without them) the tokens are read one at a time, and a PROMPT step
says 0 drafts.

### DeltaNet layers (Qwen3.5, Qwen3.6)

Going back in the KV cache costs nothing for attention layers (rows are
indexed by position); DeltaNet layers keep a recurrent state and conv
history (`CTX_DN_ZERO_BYTES`), which a rejected draft has already changed.
A ring of 17 copies (`spec_ring`, mapped at the first PROMPT step) holds
the state after position p in slot p % 17 (`spec_ringpos`). During a verify
pass the chunk's DeltaNet code copies, per token but the last, each head's
state after the token (`deltanet_heads_range`, 64 KiB per head, on the
pool) and the layer's conv history (`transformer_forward_batch`, main
thread) into the token's slot (`g_dn_snapv`); after a rejection the state
after the last kept token is copied back (`spec_restore`). A draft saves
the state after every token it feeds (`spec_save`) and goes back the same
way. Qwen3.6-35B-A3B: 63 MB a copy (30 DeltaNet layers x 32 heads x 64 KiB
plus conv history).

### x86 engine

`run_spec` in `01-qwen3-inference/main.asm`, step for step the ARM one. The
verify pass is `transformer_decode_batch` with every row on `g_ctx`'s block
table at consecutive positions (the rows of slots' batched decode: each
row the bytes of `transformer_forward`; Q4_K rows on the exact kernels,
since q4kf is for prompt chunks only), the logits rows in `spec_lbuf`. It
needs the default build's batched path and a Q8_0 LM head; otherwise, and
in the Qwen3.5 build (no state ring there yet), a PROMPT step says 0
drafts and the front end generates alone.

### Tests

`aarch64/tests/spec_test.py` (`make test-spec-a64`, `make test-spec-x86`):
per prompt, GENERATE at temperature 0 against the SPEC rounds, token ids and
stop reasons, on the synthetic Q8_0, Q4_0, Q4_K and mixed files in each
mode, with the target as its own draft (every draft kept), every third
draft changed (passes end at every place), another model of the
vocabulary (none kept) and a p_min; on ARM also the Qwen3.5 fixtures
(state ring). `server/spec_test.go`: the server with a draft writes the
target's text and usage, greedy, for k = 1, 4, 15 and a p_min, and sends
sampling requests to the target.

## Streaming loader (`aarch64/loader.s`)

`model_load(ops, file size)` reads an `.asmbin` file (v1, v2, both v3
layouts) through three functions of its caller and leaves every tensor at its
final address in the layout its kernel reads. The file is never in memory as
a whole, and no tensor is in memory twice.

    read(offset, length, dst) -> 0 or nonzero     a byte range of the file
    alloc(bytes, flags) -> memory or 0            contents undefined
    free(block, bytes)

(`LD_OPS_*` in constants.inc.) The loader makes no system call, so the
bare-metal image runs it before it leaves the firmware (docs/BAREMETAL.md,
`engine_load`). Under Linux `model_init` opens the file and calls
`ld_linux_load`: the three functions are `pread`, `mmap` and `munmap`. It is
the only way a model is loaded on either platform; the file is not mapped
(but for the one exception below).

Steps:

1. Header: 256 bytes, zero behind the end of a shorter file (what a mapping
   shows there). The checks are `model_init`'s: same code path through
   `model_check` / `model_check_v3`, same order, same messages. For a v3
   file `model_check_v3` runs twice: first on the header alone, which also
   tells whether the layer table lies inside the file; the table is then read
   and the full check runs on it.
2. Layer table in file offsets: `model_layer_table` with base 0.
3. Matrices: what the transformer passes to `tp_matmul_q8_0` (per layer the
   fused projection, the output projection, gate|up, down_proj; then the tied
   embedding). `q8_layout(M, K, wtype)` of the linked `matmul.o` names the
   repack function of the kernel selected for that weight type, or 0 when the
   kernel reads the file layout. The list is sorted by file offset; every
   matrix must lie inside the file and none may overlap another.
4. Items: everything else the engine reads, each a byte range of known
   length: the tokenizer's byte table (1024 bytes), merge table
   ((mask + 1) * 16), token offsets ((vocab + 1) * 4) and token bytes (their
   length is the last offset, read ahead for this), the final norm, and every
   small slot of every layer with the slot lengths `model_check_v3` computes
   (`g_slot_len`; for v1 / v2 the four norm vectors). Each range is checked
   against the file size and gets a place in one block, at the file's
   alignment modulo 64. Bytes of the file that nothing names are not read
   (the 4 GiB hole of the `test-bigfile` model, for one).
5. The items are read, and each pointer is stored where the engine keeps it.
   The token offsets must ascend. A platform with demand paging may pass
   `map(offset, length)`: an item of 1 MiB or more is then mapped from the
   file instead of read (Linux: the merge table and the token bytes), the
   same bytes at another address.
6. Weights: one block for all matrices. A matrix in the file layout is read
   straight into place. For an interleaved kernel its rows are read into a
   scratch buffer, 8 MiB at a time (at least 481 rows), and written by the
   kernel's own repack function (`q8_repack_rows_il16` / `_il8m`,
   `q4_repack_rows_0` / `_k`: the functions the copy path uses, which take a
   row range); the padding rows of the last 4-row group are zeroed. The
   matrix is entered in `q8_tab` under its own address, so the dispatcher of
   `matmul_q8_0_range` finds it as before.
7. The scratch buffer is given back. `g_ld.LD_STATE` = 1 and
   `g_ld.LD_LAYOUT` = `q8_layout_id()` (the selected kernels).

`model_init` with a model already loaded (`LD_STATE`) checks that the kernels
selected now are the ones the weights were laid out for
(`error: the model was loaded for another kernel than the one selected`) and
allocates the arena; the layer table is the loader's (static, 255 entries),
not part of the arena.

Token lookups read the embedding in whatever layout it has:
`q8_emb_row(W, row, K, wtype, row stride)` returns the row in the file layout:
in place, or, when the embedding is interleaved, unpacked into a row buffer
by the reverse of the repack (`q8_unpack_row_il16` / `_il8m`,
`q4_unpack_row_0`: 1088 bytes per token for Qwen3-0.6B, against 633 MB read
by the matmuls of the same token). `dequant_row_q8_0` / `_q4_0` then run on
the same bytes as before, so the embedding is resident once. Not measured on
hardware.

Errors. `model_load` returns `model_init`'s codes: -2 the header cannot be
read (empty file, a directory), -3 bad magic or version, -5 with one
`error:` line in `g_model_err`: the `model_check` lines, and

    error: a tensor in the model header lies outside the file
    error: tensors in the model file overlap
    error: a tokenizer table lies outside the file
    error: tokenizer token offsets descend or run past the token bytes
    error: not enough memory for the model
    error: cannot read the model file

After a failed load everything allocated is given back.

Not checked by the loader: the contents of the tokenizer tables (token ids
in the byte table and the merge table are used as they are, as with the
mapped file).

Verified under emulation: the exact build gives the bytes, exit
codes and error lines of the build before the loader on all 87 model files
of the Qwen3 and Qwen3.5 fixture sets (39 of them files the engine refuses);
the fast build likewise on the 24 loadable models with every Q8 kernel and
both Q4 kernels forced (360 runs), and with `--numa-interleave=1`. The test
suites: docs/VERIFICATION.md. On the bare-metal image: docs/BAREMETAL.md.
Not run on hardware.

### Token ids past the vocabulary

`--tokens` takes any number. The x86 engine, with the file mapped, reads the
embedding row of an id past the vocabulary from whatever follows the
embedding in the file, or faults. To keep the output the same for ids just
past the end (two e2e cases), the loader reads up to 64 rows behind an
`.asmbin` embedding along with it (`LD_EMB_EXTRA`, `CTX_EMB_ROWS`); an id
past those, and any id past the vocabulary of a GGUF file, gets a zero
embedding instead of a read outside the model's memory.

## GGUF (`aarch64/gguf.s`)

`model_load` sees the magic `GGUF` in the header and calls three entry
points of `gguf.s` at the places where an `.asmbin` has its header, its
layer table and its tokenizer section. Everything else (kernel layouts,
allocation, the matrix loop, the checks of `model_check`) is the loader's
own code.

- `gg_parse`: a cursor over the file with a 4 MiB read window (the first
  half of the scratch buffer). Key / value table: the keys of `gg_keys` are
  acted on, each with one accepted type: sixteen for Qwen3, the same nine
  dimension keys under the `qwen35.` prefix and seven more for Qwen3.5 (a
  key index past 22 is an alias of index - 22; a key under the prefix of
  the other architecture fails). The tokens array is walked, noting the
  first token with each of the nine template texts; the token types are
  scanned for the last entry that is not UNUSED; of the merges only the
  position is kept; other keys are skipped by type. The template's hash is
  checked against the list of the file's architecture once all keys are
  read. Tensor table: a name is `token_embd.weight`, `output_norm.weight` or
  `blk.N.<one of 21 suffixes>`, anything else is ignored; `output.weight`
  is an untied LM head (`CTX_LM_PTR`), refused in a Qwen3.5 file. Then the header copy is rewritten as the
  `.asmbin` header of the model: v2 for Qwen3; for Qwen3.5 the v3 header
  with layer stride 0, the template ids and the sampling limit found in
  the vocabulary, the Gated DeltaNet dimensions, and the layer types
  written to the loader's copy of the layer table (`ld_desc`; the loader
  reads no table from a GGUF file). Section offsets are placeholders, and
  the checks are given a file size that lets their range checks pass, so
  dimensions are checked and stored by the same code.
- `gg_plan`: per layer the four norm vectors become items and the four
  matrices entries of the matrix list, each tensor checked for type, shape
  and place in the file (`gg_tensor`). A fused matrix is a list of up to
  four runs, each with its file offset, rows, format and file row bytes
  (`ME_NSEG`, `ME_SEG`, `SEG_*`): q | k | v are three tensors, gate | up
  two. Qwen3.5: a Gated DeltaNet layer's W_proj is attn_qkv | attn_gate;
  a full-attention layer's is q | k | v | gate, where q and gate are both
  in attn_q, per head head_dim rows of one and then of the other: runs 0
  and 3 take every other block of `ME_GRP` rows (`ME_GMASK`), which the
  matrix loop turns into file rows. The runs of a Qwen3.5 W_proj need not
  have one weight type in the engine (`PLAN_RUN`, `gg_add_proj`): runs that
  follow each other with one type are one matrix, the first of them the
  layer's W_proj (`LT_PROJ_M` rows, `LT_WT_PROJ`), each further one a
  piece in the layer table (`LT_NPC`, `LT_PC`: pointer, first row, rows,
  weight type). The forward pass multiplies W_proj and then each piece
  into its rows of the projection buffer (`proj_pieces`; `tfb_pieces` for
  every token of a prompt chunk), setting the weight type before each; a
  row's result does not depend on the matrix it is in, so the split changes
  no value, and a file with pieces reads its prompts in chunks like one
  without. A stock Q4_K_M file needs it:
  attn_qkv is Q5_K (Q8_0 in the engine) beside a Q4_K attn_gate, and
  attn_v is Q6_K between Q4_K q, k and gate rows in some layers (three
  matrices). An `.asmbin` has no pieces. gate | up stay one matrix: when
  one of the two is Q4_K and the other is not, a Qwen3 file is refused as
  before and in a Qwen3.5 file the Q4_K one becomes Q8_0 (`MF_GG_Q4K_Q8`),
  as does a Q4_K embedding of a Qwen3.5 file, or of a file whose untied
  `output.weight` is the LM head (the embedding is then only looked up:
  Mistral's Q4_K_M file); a tied one is refused. Items that are not the file's bytes
  (`ld_add_citem`, `gg_item`): ssm_conv1d transposed to tap-major, and
  ssm_alpha / ssm_beta decoded to float32 from whatever type they have.
- Matrix loop: a run has a format (`SEG_FMT`: `.asmbin` rows or an `MF_GG_*`)
  and the bytes of a row in the file (`SEG_SRS`); `gg_conv` gives the
  function that turns file rows into the engine's rows: for a plain kernel
  straight into place, for an interleaved one into the second half of the
  scratch buffer, from where the kernel's repack function takes them. Same
  bytes per row in both layouts. Runs of different formats may share a
  matrix when their type in the engine is one.
  - `gg_q8_rows`: Q8_0 blocks (fp16 scale, 32 int8) to K int8, K/32 scales.
  - `gg_q4k_rows`: a Q4_K super-block (d, dmin, 12 bytes of packed 6-bit
    scales and minimums, 128 code bytes) to the engine's row: the code
    bytes of the row, then per super-block d, dmin, eight bytes
    `sc | m << 4` (low four bits) and a word of the high two bits. No
    arithmetic on the values.
  - `gg_conv_rows`, every other type, to Q8_0, block by block through
    `gg_fmt_tab` (decoder, block bytes, weights per block):
    - Q6_K, Q3_K: the decoder (`gg_v_q6k`, `gg_v_q3k`) gives the 256
      integers v of a super-block (int16; weight = d * v), then
      `gg_int_q8` per 32 of them: the largest magnitude m,
      `q8 = sign(v) * ((2 |v| 127 + m) / (2 m))` in integers, and the
      scale `fp16(float32(d) * float32(m) / 127)`.
    - Q5_K, Q2_K, F16, BF16, and Q4_K where it becomes Q8_0 (a Qwen3.5
      embedding; ffn_gate or ffn_up beside another type): the decoder gives
      float32 weights (`gg_d_q5k`, `gg_d_q4k`, `gg_d_q2k`: `(d * sc) * q -
      (dmin * m)`, fmul, fmul, fmul, fsub); F32 needs none. Then
      `gg_f32_q8` per 32 weights: the largest magnitude, `/ 127`, to fp16
      and back, `1 / scale`, `fcvtns(w * that)` kept in -127..127: the
      steps of `export_weights.py`'s Q8_0 quantizer.
    Integer steps and single correctly rounded float operations: the same
    bytes on any machine, and the bytes `scripts/gguf_to_asmbin.py`
    computes. The decoders are scalar code; what they add to the load
    time on hardware was not measured.
- Weight types per layer: the layer table has a type byte per projection
  group (`LT_WT_PROJ`, `LT_WT_OUT`, `LT_WT_GU`, `LT_WT_DOWN`) that the
  forward pass sets before each matmul (`SET_WT`; the Gated DeltaNet
  layer sets it for its W_proj and out_proj too, so Q4_K matrices of a
  Qwen3.5 file run with the Q4_K kernels the Qwen3 layers use); an `.asmbin` fills all
  layers alike from its header. Where a GGUF layer's attn_v has another
  type than attn_q and attn_k, `gg_plan` makes two matrices, q | k and v
  (slot `LT_V_SLOT`, type `LT_WT_V`, otherwise `LT_WT_FUSED`), and the
  layer runs a second matmul for v into its part of the projection
  buffer. q with k, and gate with up, must agree in type.
- `gg_tokenizer`: the four tables of an `.asmbin` tokenizer section, the way
  `export_weights.py` builds them. Token text: a NORMAL token's characters
  are the GPT-2 byte alphabet (U+0021..U+00FF printable as themselves,
  U+0100..U+0143 for the other 68 bytes), CONTROL and USER_DEFINED tokens
  are their text, UNUSED entries are empty. A hash of token string -> first
  id (2^21 slots, FNV-1a) resolves the merges' left, right and joined
  strings; the merge table is filled in rank order with the exporter's
  Fibonacci hash and linear probing, so it is the same table. The ids the
  engine has built in (the nine of the chat template) must have their
  texts (Qwen3; a Qwen3.5 file's ids were found by their texts in
  `gg_parse`). Working memory (the tokens array, a pointer per token, the types,
  the hash: about 12 MB for Qwen3) is given back.
- Errors unwind to the entry point (`gg_fail`) with one line; the messages
  are in `gg_e_*` / `gg_m_*`.

`scripts/gguf_to_asmbin.py` does the same conversion in Python and writes
the `.asmbin`; the tests require the engine to print the same bytes for
both (`make test-gguf-a64`: generated files, every kernel, 24 files
that must be refused; `make test-gguf-real-a64`: a real file). A file whose
types change by layer has no `.asmbin`, and neither has a Qwen3.5 file with
Q4_K matrices (the version 3 layout has no Q4_K form; the x86 engine does
not run it); `scripts/gguf_ref.py` runs a numpy forward pass on the same
converted weights and compares logits, for Qwen3.5 the forward pass of
`scripts/qwen35/ref_asmbin.py`. Results
with the stock Qwen3-0.6B file, a Qwen3-1.7B Q4_K_M file and the stock
Qwen3.5-2B Q8_0 file:
docs/MODELS.md, "GGUF".

## Llama 3.x and Qwen2 (`aarch64/arch.s`)

A GGUF file with `general.architecture` = `llama` (Llama 3.x) or `qwen2`
(Qwen2.5, Qwen2.5-Coder, DeepSeek-R1-Distill-Qwen) is a Qwen3 model with a
few things changed. It goes through the same loader steps as a Qwen3 GGUF
file and runs the same forward pass, with flags read from the file. A small
step toward the per-model layer table of the README, not the table itself.
Every `.asmbin` and every Qwen3 / Qwen3.5 GGUF file has all of them 0 and
runs the code it ran before (Qwen3 output byte-identical, docs/MODELS.md).

- `gg_parse`: dimension keys under `llama.` / `qwen2.` (keys 32..49, aliases
  of keys 1..9 like the `qwen35.` ones); `attention.key_length` may be absent
  (head_dim = dim / heads). `tokenizer.ggml.pre` is required: `llama-bpe`,
  `qwen2` or `deepseek-r1-qwen` (Qwen2's expression; llama.cpp maps it to the
  same pre-tokenizer type), anything else is refused. A
  `rope.scaling.type` other than `none` is refused. The header copy gets
  `HDR_FLAG_GG_ARCH` (bit 6, never set in an `.asmbin`: the loader clears
  it), which lets `model_check` skip the "vocabulary holds the Qwen3 ids"
  test; the end-of-turn ids are set later from the template.
- `gg_plan`: no `attn_q_norm` / `attn_k_norm`. If layer 0 has `attn_q.bias`,
  every layer's q, k, v biases are F32 items in layer slots 6, 7, 9
  (`LT_BQ_SLOT`..). `rope_freqs.weight` (Llama 3.1+) is an item at
  `CTX_ROPE_FF`; `output.weight`, when the file has one, a matrix at
  `CTX_LM_PTR` (an untied head; a Qwen3 file's `output.weight` goes there too,
  with nothing else of this section).
  Then `CTX_ARCH` and `CTX_AFLAGS`: `AF_NO_QKNORM`, `AF_QKV_BIAS`,
  `AF_ROPE_PAIRS` (llama only).
- Forward pass: where Qwen3 does QK-Norm and RoPE (transformer_forward and
  the PH_QK phase of the batched step), a nonzero `CTX_AFLAGS` calls
  `arch_qk`: biases added to q, k, v, then RoPE on every q and k head.
  Qwen2 uses Qwen3's NeoX RoPE (`rope_apply_avx2`). llama.cpp's converter
  permutes llama's q / k rows so that its own RoPE turns adjacent pairs; the
  engine reads the file as it is and turns pairs (`rope_pairs`), the same
  cos / sin table. `arch_rope_freqs` divides the inverse frequencies by
  `rope_freqs` once per arena. The LM head reads `CTX_LM_PTR` when it is set.
- Tokenizer: `g_tok_num3` makes `\p{N}` take up to three numbers
  (Llama 3's `\p{N}{1,3}`). `llama-bpe` also has the reference's
  `ignore_merges`: a pre-tokenizer piece that is a NORMAL token is that token
  (588 of Llama 3's tokens cannot be reached by its merges). `gg_whole`
  builds a hash of token bytes for it (`CTX_TOK_WHOLE`, 2^19 slots), and
  `tok_encode_bpe` looks each piece up there first. The merge table may now
  be three quarters full (Llama 3 has 280,147 merges).
- Chat template: not interpreted. `gg_tpl_sniff` tells the file's template
  by the tokens it writes (`gg_tpl_rules`, first match): Llama 3.1+ (header
  tokens and "Cutting Knowledge Date"), Llama 3.0, DeepSeek-R1 with and
  without `<think>\n` after `<｜Assistant｜>`, Qwen2.5's ChatML with its
  default system message, ChatML without one. A file whose template matches
  none is refused. Fine-tunes reword their templates, so this does not use
  hashes as the Qwen3 path does. `arch_tpls` holds per template the four
  token sequences (conversation start, user prefix, generation prompt, end
  of an assistant turn) as special-token texts and plain texts, and the
  texts of the two end-of-turn tokens; `gg_tpl_compile` finds the special
  tokens by text in the vocabulary (`gg_lookup`) and writes `g_tpl_seq` and
  `CTX_EOS_1` / `CTX_EOS_2`. `tok_build_chat_prompt` hands such a file to
  `tok_tpl_chat`: the start only at position 0 (in worker mode: on the first
  segment of a new conversation), the user prefix, the text, the generation
  prompt. `--chat` closes an assistant turn with the template's end
  sequence. Llama 3.1+: the system header the template writes when there is
  no system message, with the template's default date (26 Jul 2024: what it
  writes when the renderer gives it neither `date_string` nor
  `strftime_now`; renderers that have `strftime_now` write today's date).

The Go server learns the template from the worker's READY frame (its kind
and special-token ids, "Worker mode") and writes the conversation in it
itself (`server/archtmpl.go`), as it does for Qwen3.

Not done: `--think` changes nothing for these files; a DeepSeek-R1 distill's earlier reasoning stays in the
KV cache across `--chat` turns (its template drops it from the history).

### SentencePiece and Mistral v0.3

Mistral-7B-Instruct-v0.3 is a `llama` file with Llama 2's tokenizer:
`tokenizer.ggml.model` = `llama` (SentencePiece), `tokenizer.ggml.scores`,
256 BYTE tokens `<0x00>`..`<0xFF>`, no merges, `pre` = `default`. The
forward pass is the llama one above (no `rope_freqs`, untied
`output.weight`). The tokenizer follows llama.cpp's `llm_tokenizer_spm`.

- `gg_parse`: `tokenizer.ggml.model` `gpt2` or `llama`, anything else
  refused; `llama` only in a `llama` file. For it `tokenizer.ggml.scores`
  (F32 array) is required instead of the merges, the pre-tokenizer is not
  read (llama.cpp reads none for SentencePiece), and `bos_token_id`,
  `add_bos_token` and `add_space_prefix` are read, with llama.cpp's
  defaults 1, yes and yes.
- `gg_tokenizer`: the token bytes hold what the engine writes for each
  token: a NORMAL token's text with U+2581 as a space, a BYTE token's byte,
  any other token its text. Where a BPE vocabulary has its merge table come
  `gg_spm_layout`'s tables: the token texts as the file has them, the
  scores as unsigned keys (a higher score, a larger key), a hash of text to
  id (every token type; the later id wins, as llama.cpp's `token_to_id`),
  and `tok_spm`'s scratch. The byte table holds the `<0xNN>` token of each
  byte. `gg_spm_post` fills `g_spm` (arch.s, `SPM_*` in constants.inc).
- `tok_spm(parts, out, max, prefix)`: three byte ranges taken as one piece
  of text, U+2581 in front (the prefix) and in place of each space, cut
  into UTF-8 characters (by the lead byte, as llama.cpp's
  `unicode_len_utf8`). Neighbour pairs whose joined text is a token wait in
  a binary heap keyed `score << 32 | ~left`; the top pair is joined unless
  either side changed since it was pushed, and the new symbol's two
  neighbour pairs are pushed. That is llama.cpp's priority queue: the
  highest score first, the leftmost pair among equal scores. A symbol that
  is no token goes out as its bytes' BYTE tokens. At most `SPM_MAX_IN`
  (32 KiB) of text per call, in O(n log n).
- Where a piece starts. llama.cpp splits the special tokens off the
  rendered template first and puts a space in front of every piece of
  text. So: `--raw` is BOS (`add_bos_token`) and the text with the prefix;
  an empty text is BOS alone. In the chat template a text item that ends
  the user prefix and one that starts the generation prompt join the
  user's text in one piece: Mistral's `[INST]`, `" " + text + " "`,
  `[/INST]` becomes `[INST]`, `▁▁text▁`, `[/INST]`, as llama.cpp gives it.
  `tok_encode_bpe` (worker TEXT segments) encodes the text as it is, no
  space in front: the front end writes that space itself.
- Writing: `tok_write_stdout` drops the leading space of a chat reply's
  first piece (llama.cpp's detokenizer drops it too); `--raw` and `--tokens`
  keep it. Worker TOKEN frames carry the bytes unchanged; the server drops
  the space.
- Template kind 7 (`gg_tpl_rules`: the template writes `[INST]` and
  `[/INST]`): start `<s>`, user prefix `[INST]` `" "`, generation prompt
  `" "` `[/INST]`, end of an assistant turn `</s>`. Mistral v0.1 / v0.2
  files, whose `[INST]` is plain text, fail with "a token the chat
  template needs is not in the vocabulary".

Text in a prompt is never a special token: `[INST]` typed by a user is
plain text, as for the other families (llama.cpp with special-token parsing
on would take it as the control token). Not done: USER_DEFINED tokens are
not split off raw text (llama.cpp does; Mistral v0.3 has none); the server
assumes `add_space_prefix` (Mistral v0.3 has no key, so the default holds).

## SmolLM2 and Granite 3.x

SmolLM2 is a `llama` file: the path above, with a tied embedding, as many
KV heads as heads and no `rope_freqs.weight`. What is new is its
pre-tokenizer and template. Granite (`general.architecture` = `granite`,
GA_GRANITE 5, CTX_ARCH 3) is llama's layout (q / k rows in llama.cpp's
order: `AF_ROPE_PAIRS`) with four more keys, all required, each a positive
normal float or the file is refused.

- Keys: `granite.*` dimension keys are aliases of keys 1..9 (62..70);
  `granite.embedding_scale`, `residual_scale`, `attention.scale`,
  `logit_scale` are keys 58..61 (`GG_GSCALE`); `granite.rope.scaling.type`
  (key 57) is refused unless `none`. A key under another family's prefix makes the
  file malformed, as before.
- Scales (`gg_plan`). The model is x = e * es, then x += rs * f(x) for each
  attention and MLP block, scores q.k * as, logits z / ls. The engine runs
  y = x / rs instead: y = e * (es / rs) and y += f(y). Every RMSNorm reads
  the residual stream, and norm(y) with epsilon eps / rs^2 equals norm(x)
  with eps, so each block sees the vector it would see on x and the final
  norm gives the same vector: the residual scale costs nothing per token.
  `CTX_EMB_MUL` = es / rs (`arch_emb` after each embedding row:
  transformer_forward and `tfb_embed`), `CTX_RMS_EPS` = eps / rs^2,
  `CTX_ATT_SCALE` = as in place of 1 / sqrt(head_dim) (transformer_forward
  and transformer_forward_batch), `CTX_LOGIT_MUL` = 1 / ls (`arch_logits`
  after the LM head, per sequence in the batched step). POINT vectors are
  the final norm's, as for every model.
- Pre-tokenizer: `tokenizer.ggml.pre` `smollm` or `refact` (GG_PRE 4) sets
  `g_tok_gpt2`, llama.cpp's expression pair for both: every `\p{N}` alone,
  then GPT-2's `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
  on the text between numbers (the Hugging Face files: Digits with
  individual digits, then ByteLevel). A number ends that text, so a space
  before a digit is a piece of its own and a run of spaces before a digit
  is not split. Contractions are lower case only; combining marks are
  punctuation. No `ignore_merges`.
- Vocabulary: SmolLM2 has no token for 21 byte values and Granite for 14
  (0xC0, 0xC1, 0xF5..0xFF, which UTF-8 never has, and a few others). For a
  llama, qwen2 or granite file such a byte gets -1 in the byte table and
  `tok_bpe_piece` drops it, as llama.cpp and the reference tokenizer do;
  a Qwen3 file still needs all 256.
- Templates (`gg_tpl_rules`): 8, `<|im_start|>` and SmolLM's default system
  message ("You are a helpful AI assistant named SmolLM, trained by Hugging
  Face"), before plain ChatML; 9, "Knowledge Cutoff Date: April 2024. You
  are Granite, developed by IBM." with a space after `<|end_of_text|>`:
  `<|start_of_role|>system<|end_of_role|>` and that message with " You are a
  helpful AI assistant." (no tools, no documents), then
  `<|start_of_role|>role<|end_of_role|>` content `<|end_of_text|> ` per
  turn. Both end a turn at their EOS token (`<|im_end|>` / `<|endoftext|>`,
  `<|end_of_text|>`). A Granite template without that sentence, or with a
  newline after `<|end_of_text|>`, matches neither and is refused; only the
  granite-3.1-2b-instruct template has been seen.

## Phi-4-mini (phi3)

`general.architecture` = `phi3` with `tokenizer.ggml.model` gpt2 and
`tokenizer.ggml.pre` gpt-4o: Microsoft's Phi-4-mini-instruct. (Phi-3 and
Phi-3.5 files carry a SentencePiece vocabulary, which the engine takes in
llama files only, and are refused.) It takes the Llama / Qwen2 path above with these changes,
following llama.cpp's `phi3` graph:

- `gg_parse`: dimension keys under `phi3.` (keys 75..83, aliases of 1..9),
  and `phi3.rope.dimension_count`, `phi3.rope.scaling.attn_factor`,
  `phi3.rope.scaling.original_context_length` (keys 72..74, optional; with `phi3.rope.scaling.type`, key 71, past the 64 bits of `GG_HAVE`, so they set none: none of them is required);
  `phi3.rope.scaling.type` other than `none` is refused. The context is
  capped at `original_context_length` (4096 for Phi-4-mini), below which
  llama.cpp uses LongRoPE's short factors; the engine never exceeds it, so
  the long factors are never read. `phi3.attention.sliding_window` is
  ignored, as llama.cpp ignores it for phi3.
- `gg_plan` (`.Lgp_phi3`): `attn_qkv` holds q | k | v rows and `ffn_up`
  gate | up rows (2 x feed_forward_length), which are the engine's fused
  matrices row for row: each is one run, any type a Qwen3 file's matrices
  may have. No biases, no QK-norm. `attn_qkv` is required (llama.cpp also
  takes separate q / k / v; no converter writes them). `CTX_ARCH` = 4 (GA_PHI3 6),
  `CTX_AFLAGS` = `AF_NO_QKNORM`: NeoX RoPE in `arch_qk`.
- RoPE (`.Lgp_phi3_rope`): `CTX_ROT_DIM` = `rope.dimension_count` (96 of a
  128-dim head: the last 32 dims pass through), refused unless a multiple of
  16 no larger than the head. `rope_factors_short.weight` is the item at
  `CTX_ROPE_FF`, so `arch_rope_freqs` divides the inverse frequencies by it
  (ggml's `theta / freq_factor`). `CTX_ROPE_AF` holds `attn_factor`
  (1.190 for Phi-4-mini); `arch_rope_cs`, called where `compute_rope_cs`
  was, multiplies cos and sin by it, which is ggml's `mscale` in
  `rope_yarn` with `ext_factor` 0 (llama.cpp multiplies the context's
  `yarn_attn_factor` by the file's value). The pass-through dims are not
  scaled. A phi3 file with `rope_freqs.weight` is refused.
- Tokenizer: `tokenizer.ggml.pre` `gpt-4o` (GG_PRE 5) sets `g_tok_gpt4o`, which selects the gpt-4o expression in `pretok_next`
  (below), numbers in runs of up to three; no `ignore_merges`.
- Template, kind 10: `<|user|>` text `<|end|><|assistant|>`, no start and
  no newlines; an assistant turn ends with `<|end|>`; end of turn
  `<|end|>`, `<|endoftext|>`. Told by `<|assistant|>` and
  `|>' + message['content'] + '<|end|>'` in the file's template. Templates
  now have a fifth sequence, tokens the engine never writes that READY
  lists for a front end: Phi-4-mini's `<|system|>` (empty for the others,
  whose READY frames are unchanged).

## Gemma 4 (gemma4)

`general.architecture` = `gemma4`, `tokenizer.ggml.model` = `gemma4`: Google's
Gemma 4 text models: dense (12B, 31B), with per-layer embeddings and shared KV
layers (E2B, E4B), and with experts beside the dense feed-forward (26B-A4B),
text only. The forward pass is llama.cpp's `gemma4` graph
(`src/models/gemma4.cpp`), in `aarch64/gemma.inc` and `shared/gemma.inc`
(the x86 engine's default build), step for step the same on both.

- `gg_parse`: keys under `gemma4.` (`KEY_GEMMA` ..), with
  `attention.head_count_kv` as a number or an array (one per layer),
  `attention.sliding_window_pattern` (a BOOL array: 1 for a sliding-window
  layer), `attention.key_length` / `key_length_swa`, `rope.freq_base` /
  `freq_base_swa`, `attention.sliding_window` and
  `final_logit_softcapping`, `feed_forward_length` as a number or an array,
  `embedding_length_per_layer_input`, `attention.shared_kv_layers`,
  `expert_count`, `expert_used_count`, `expert_feed_forward_length`.
  `gg_header_gm` checks the shape the engine runs: two head widths (the
  sliding layers' in the header, the global layers' in `g_gm_hdg`), one KV
  head count per layer type, a global layer's KV rows a whole number of
  sliding heads' rows, a pattern that has both types, shared KV layers
  that read a sliding and a global layer, widths in whole blocks of 32, at
  most 256 experts and 16 per token.
- `gg_plan` (`.Lgp_gm`): per layer the slots of a Qwen3 layer (norms,
  q | k | v as one matrix, W_o, gate | up, down, q / k norms) plus
  `post_attention_norm` (9), `post_ffw_norm` (10) and `layer_output_scale`
  (11, one float), and `LT_GM_FL` (`GMF_SWA`, `GMF_V`: a global layer has
  no `attn_v`, its v is the raw k projection). A matrix whose tensors are all
  Q4_K stays Q4_K rows (`GM_QT`; `LT_WT_*` name the type, `SET_WT` sets it
  before each matmul); every other one becomes Q8_0 rows (`GM_Q8`: Q4_K
  through float32, Q5_K / Q6_K / BF16 as for any file). The embedding
  (the LM head) follows the same rule: a Q4_K one stays Q4_K rows
  (`g_gm_embq4`), the LM head is a Q4_K matmul and a token's row comes from
  `gm_dq4k_row` (llama.cpp's `dequantize_row_q4_K`: (d sc) q - dmin m, each
  operation rounded; through `q4_unpack_row_k` when the run-time build's
  interleaved Q4_K kernel holds the matrix). The x86 loader follows the
  same rule (`GM_ET`, a layer's `GM_WT` bytes, `g_gm_embq4`), so both
  engines run the same kernels on the same rows. With `--fast-native`
  (`g_gg_q6`) a layer whose ffn_down is Q6_K also gets the file's Q6_K
  rows (`PLAN_Q6`, x86 `gg_e_q6reg`), and one whose q and k are Q4_K and
  v Q6_K (a Q4_K_M file) a copy of q | k as Q4_K and v as Q6_K (`LT_QKM`,
  x86 `gg_e_qkvmix`), as Qwen3's files get: generating reads the copies
  (`WT_STUB`, x86 `gm_setwt`: weight types 3 and 4), a prompt the Q8_0
  rows. `rope_freqs.weight` (the global
  layers' frequency divisors: 1 for the first 64 pairs of a 512-wide head,
  1e30 for the rest) is kept for `gm_setup`. Norm weights are used as the
  file has them (the Gemma 4 converter adds no 1).
- Tokenizer (`gemma4`): spaces become U+2581, no space in front, `<bos>`
  first. The text is cut into runs of newlines and of everything else; a
  run of newlines that is one token is that token. Otherwise BPE by merge
  rank over UTF-8 characters (lowest rank first, then leftmost), and what
  is left without a token becomes `<0xNN>` byte tokens. The merges are
  looked up by pair (`gg_gm_ranks`: a 2^20-slot table of the 514,667
  merges of the real file, `SPM_RANK`); `tok_spm_pair` takes the rank
  path when the table is there.
- Chat templates 11 and 12 (`arch.s`): `<bos><|turn>user\n...<turn|>\n<|turn>model\n`,
  with the empty thought channel `<|channel>thought\n<channel|>` after it
  when the file's template writes one with thinking off (11, every Gemma 4
  file seen), or without it (12). End of turn `<turn|>`, `<eos>`.
- Forward pass (`gemma_forward`): the embedding row times sqrt(dim); per
  layer h = rmsnorm(x), q | k | v = W h, per-head RMSNorm of q and k (their
  weights) and of v (no weight), NeoX RoPE (the sliding layers' table from
  the header's base, the global layers' from theirs divided by
  `rope_freqs`), attention with scale 1 over positions pos - window + 1 ..
  pos on sliding layers (`g_att_lo`, `g_att_c0` in `ga_attend`: the chunks
  from the one holding the first position) and 0 .. pos on global ones,
  x += rmsnorm(W_o a, post_attention_norm), x += rmsnorm(W_down
  (gelu_tanh(W_gate h') * W_up h'), post_ffw_norm), x *= layer_output_scale;
  logits = c tanh(E rmsnorm(x) / c), c = 30. g_ctx's shape fields (head
  width, KV heads, q and KV rows, the buffers and RoPE table) are set at
  the top of each layer and put back at the end (`GM_XFER`), so the shared
  kernels run unchanged. The KV cache and its buffers have the sliding
  layers' shape; a global layer's rows (fewer heads, wider) lie in the same
  place of its layer, at a kv-head stride of max_seq rows of its own width
  (on x86 through a block table of their own, `gm_tab`). `gm_setup` maps
  the wider q, attention, score and merge buffers and the global RoPE
  table once.
- Exact arithmetic: GELU as x2 = x x; t = x2 k2; t = t + k1; u = x t;
  e = expf(-|u|); g = (x (u < 0 ? e : 1)) / (1 + e) * up, k1 = 2 sqrt(2/pi),
  k2 = 0.044715 k1; softcapping as v = z (1/c); e = expf(-2|v|);
  t = (1 - e) / (1 + e) with v's sign; z = t c; no fused multiply-add,
  the engines' own expf. Attention items are single heads on the generic
  path (no pairs), so the bytes are the same on both engines and at any
  thread count.
- Per-layer embeddings (E2B, E4B: `embedding_length_per_layer_input` = ple,
  256): `per_layer_token_embd` (Q8_0 rows of layers * ple values, whatever
  the file's type; a token's row is read), `per_layer_model_proj` (layers *
  ple Q8_0 rows of dim; BF16 in the files) and `per_layer_proj_norm` lie past
  the image (x86 `gg_x_ple`), each layer's `inp_gate` (ple rows of dim),
  `proj` (dim rows of ple, both Q8_0 rows) and `post_norm` in its entry
  (x86 `GM_PG`, `GM_PP`, `GM_PN`; ARM `LT_GM_*`). Per token, llama.cpp's
  `project_per_layer_inputs` (`gm_ple_fin`): pin = W_proj x (x the scaled
  embedding row), per layer rmsnorm(pin_l, eps / (1 / sqrtf(dim))^2) *
  (proj_norm / sqrtf(2)) (the weight scaled once, `gm_plw`), plus the
  token's row times sqrtf(ple) / sqrtf(2); after a layer's feed-forward
  (`gm_ple_layer`): x += rmsnorm(W_proj (gelu(W_gate x) * pin_l),
  post_norm), before `layer_output_scale`. `feed_forward_length` may be an
  array (E2B's shared layers are twice as wide): `GM_HID` / `LT_GM_HID` per
  layer, the header's hidden_dim the largest.
- Shared KV layers (`attention.shared_kv_layers`: layers S .. L - 1, S = L -
  shared): they compute q only (their `attn_k` / `attn_v` are not read) and
  attend over the cache of layer S - 2 (sliding) or S - 1 (global), as
  llama.cpp's `kv_source` (`GM_KVL` / `LT_GM_KVL`; `GMF_SH`); `gg_header_gm`
  checks that those two layers are of those kinds. Only layers 0 .. S - 1
  get a place in the KV cache. A layer's place holds `g_gm_kva` sliding
  heads' rows: the sliding layers' KV heads, or as many as a global layer's
  KV rows take where those are wider (E2B, E4B: one KV head of 512 against
  one of 256), `gm_kvrows` sizes the q | k | v rows for the wider kind. A
  token whose logits are not wanted stops at layer S (nothing after it is
  read); a prompt chunk goes on with its last row only, or stops
  (llama.cpp prunes those rows the same way).
- Experts (26B-A4B: `expert_count` E, `expert_used_count` k,
  `expert_feed_forward_length` F): the layer's dense FFN is the shared
  expert, `ffn_gate_inp` (the router, F32 [dim, E]) stays F32,
  `ffn_gate_up_exps` (an expert's F gate rows, then its F up rows) and
  `ffn_down_exps` are plain rows addressed by expert (Q4_K kept where the
  file has it, else Q8_0 rows; never repacked), `ffn_gate_inp.scale`,
  `ffn_down_exps.scale`, `pre_ffw_norm_2`, `post_ffw_norm_1` and
  `post_ffw_norm_2` as vectors. llama.cpp's graph (`gm_moe`): the router
  reads rmsnorm(x) * (1 / sqrtf(dim)) * ffn_gate_inp.scale (x the residual
  after attention), one float32 dot per expert (`dot_f32_avx2`); the k
  largest logits (larger first, an equal logit keeps the lower id) with
  weights exp(l_j - l_max) / S (`exp_f64`, S their float sum in rank order:
  llama.cpp's softmax over all experts, divided by the selected ones' sum);
  each selected expert reads rmsnorm(x, pre_ffw_norm_2): y_j = (down_j
  (gelu(gate_j xe) * up_j xe)) * scale[e_j] * w_j, summed in rank order;
  the FFN's output is rmsnorm(shared, post_ffw_norm_1) + rmsnorm(sum,
  post_ffw_norm_2), then post_ffw_norm as for a dense layer. Generating, as
  llama.cpp's `mul_mat_id`: one pool job for the router, one for every
  selected expert's gate | up rows (x86 `gm_gu_range` through
  `q35_rows_xp`, ARM `gm_range` kind 1 through `matmul_q8_0_range`), and on
  x86 one for their down rows with the combine per output row
  (`gm_dn_range`; ARM: a matmul per expert). A prompt chunk routes each row
  on the pool (`GMP_MR`), then runs each expert once for the rows that chose
  it (their inputs in batch slots 0 .. n_e - 1, x86 `.experts` /
  `bb_matmul`, ARM `gm_xchunk` / `q8b_out`), each output into its row's slot
  of its rank, and sums each row on the pool (`GMP_MC`): every row the bytes
  it gets one token at a time. The experts are plain rows, never copies, so
  a chunk reads them through the kernel's one-vector entry for any W
  (`q8_miss_xfn`); il8mmla has none, so with experts `pf_q4_sel` counts the
  layer as it counts Qwen's (`q8b_pf_q4`: inputs one vector at a time, the
  copies through `q8b_range_q4`), as for Q4 matrices.
- Prompt chunks (`gemma_chunk`): up to `GM_CB` (128, the batched
  kernels' token slots; 32 in the x86 bare-metal build) prompt tokens at
  a time. Each matrix is read once for the chunk (`q8b_quant`, then
  `tp_matmul_q8_0` with `q8b_n`); the work between the matmuls runs row by
  row on the pool (`gm_phase` through `tfb_run`, `PH_GM`; on x86 `gm_job`
  through `tp_run`). Between q | k | v and W_o a row runs the two halves of
  `gm_row`, the functions `gemma_forward` calls: `gm_prep` (v, head norms,
  RoPE, K and V into the cache), which reads no per-row field of g_ctx and
  so runs on the pool, a row each (`GMP_RP`), then attention, after every
  row's K and V are stored (a row reads only positions up to its own). On
  x86 the chunk's first rows whose attention is one chunk of `ATT_CHUNK`
  positions from position 0 (below 512 and, on a sliding layer, the window)
  take one pool job over their (row, head) items (`gm_attr_job`: each the
  `gqa_attn_ctx` item `ga_attend` runs for that row, on a copy of g_ctx with
  the row's q, output and a score buffer of its own); the rest, and every
  row on ARM64, take `gm_attn`, a pool job per row. With 8 query heads a
  job per row leaves half of 16 threads idle at each of the prompt's rows
  times layers joins (7,460 for E2B's 496-token prompt). Every row gets the bytes it gets one token at
  a time (`make test-gemma-a64`: final logits and tokens against
  `--no-batch-prompt`). In fast mode a chunk's Q4_K matrices take the fast
  prompt kernels, inputs rounded per 256 values as llama.cpp's q8_K (ARM64
  `q4kb`; x86 `q4kf`, on AMX where the CPU has it, for every row but the
  one whose logits are taken, as `transformer_forward_batch`), so there
  chunks agree with each other at any thread count, not with one token at
  a time. `tfb_setup` reports prompt chunks where the kernel reads them
  (`q8b_pf_supported`) and nothing else: one sequence, no `--batch` and no
  `--slots` for these files, and no draft checking for speculative
  decoding (the SPEC frame's prompt step reports 0 drafts per pass).

## gpt-oss (gpt-oss)

`general.architecture` = `gpt-oss`: OpenAI's gpt-oss-20b and gpt-oss-120b,
text only. The forward pass is llama.cpp's `openai-moe` graph
(`src/models/openai-moe.cpp`), in `aarch64/gptoss.inc` and `shared/gptoss.inc`
(the x86 engine's default build), step for step the same on both.

- `gg_parse`: keys 1..9 under `gpt-oss.` (`KEY_GO` ..) and its own
  (`KEY_GOX` .., `GG_GO`): `expert_count`, `expert_used_count`,
  `expert_feed_forward_length`, `attention.sliding_window` (required),
  `rope.scaling.type` (`yarn` or `none`; `factor` and
  `original_context_length` required with `yarn`, `yarn_beta_fast` /
  `yarn_beta_slow` 32 and 1 where absent, as llama.cpp's defaults) and
  `attention.value_length`. The experts' shape has the limits of the
  buffers (1 to 256 experts, 1 to 16 per token, widths a multiple of 32 up to
  4096; `hidden_dim` is the experts' width), `gg_header_go` the rest (value
  heads as wide as key heads, a multiple of 32 up to 256, a window, a YaRN
  factor of at least 1 and finite betas, fast above slow). One line each.
- Weights (`gg_plan` `.Lgp_go`, x86 `gg_walk_go`): q | k | v as one matrix
  and attn_output, Q8_0 rows (any type the loader converts); the q / k / v
  and attn_output biases, `attn_sinks` (a float per head) and the router
  (`ffn_gate_inp`, F32 [E][dim]) with its bias, as the file has them; the
  experts stacked as in the file (`ffn_gate_exps`, `ffn_up_exps` [dim, F, E],
  `ffn_down_exps` [F, dim, E]): the gate rows of every expert, then their up
  rows (one matrix, so an expert's rows are `e F ..` and `(E + e) F ..`),
  and the down rows, with their biases F32 [E][F] and [E][dim]. MXFP4 stacks
  stay MXFP4 (weight type 5): the loader moves each row's 16-byte code
  blocks together and its E8M0 scale bytes after them (`gg_mx_rows`, x86
  `gg_e_mx`), no arithmetic. When `ffn_gate_exps` is not MXFP4 the stacks
  become Q8_0 rows; MXFP4 anywhere else is refused with the tensor-type
  line. The embedding and an untied `output.weight` are Q8_0 rows whatever
  their type (`GM_Q8`, x86 `gg_e_mat`). Layer l is a sliding-window layer
  when l is even (llama.cpp's `set_swa_pattern(2)`; `LT_GO_FL` / `GO_FL`).
- MXFP4 kernels (`aarch64/mx.inc`, `shared/matmul_mx.inc`): one row of K
  weights is K/32 blocks of 16 code bytes (byte j: weight 32b + j in its low
  nibble, 32b + 16 + j in its high one), then the K/32 scale bytes. A code
  is looked up in the doubled E2M1 values {0, 1, 2, 3, 4, 6, 8, 12, -0, -1,
  .., -12} (`tbl`, `vpshufb`), multiplied by the 8-bit activations exactly
  (`sdot`; `vpsignb` + `vpmaddubsw` + `vpmaddwd`), and the block's scale is
  the float32 llama.cpp's `GGML_E8M0_TO_FP32_HALF` gives (bits (e - 1) << 23,
  or 0x00200000 << e for e < 2: 2^(e - 128), exact for every byte), decoded
  in the kernel. The float steps are exact mode's (A5, as Q8_0:
  [VERIFICATION.md](../docs/VERIFICATION.md#what-exact-means)), so every
  build and mode runs the same kernel and gets the same bytes; on ARM the
  default NaN is written as x86's. Prompt chunks (`mxf4_batch`, x86
  `mxf4_tile_range`) look a tile of rows up once (16 rows on ARM, 8 on x86,
  on the stack: int8 values, float32 scales, and on x86 128 times each
  block's sum of values) and run every token of the chunk on it; x86 takes
  the token's codes as x + 128 (unsigned) against the values, `vpmaddubsw`
  or AVX-512 VNNI `vpdpbusd`, and subtracts 128 times the block's sum, the
  same integer. One token on AVX-512 VNNI (`mxf4_vrange`): the token's codes
  are copied once per call in each group of four blocks as the four
  low-nibble halves then the four high-nibble halves, so one 64-byte load of
  codes is four blocks with no lane moves; the values go in as v + 12
  (unsigned) and 12 times the block's sum of codes comes off; a prefetch
  6 KB ahead in the row stream (`MXV_PF`). The experts of one token each
  read their own activations (`q8_quant_to` vectors; x86 batch slots,
  `mxf4_range_xp`).
- Chat template 13 (`arch.s`, harmony): the system message as the file's
  template writes it with no tools and no developer message (model
  identity, knowledge cutoff 2024-06, today's date, `Reasoning: medium`,
  the channels), `<|start|>user<|message|>`text`<|end|>`, then
  `<|start|>assistant`. The date is the template item `D` (`tpl_date`):
  `TIE_DATE` when it holds 10 bytes, else today in UTC, as the template's
  `strftime_now("%Y-%m-%d")`. A reply ends at `<|return|>` or `<|call|>`;
  `<|end|>` ends one message of it. The merge table now takes up to 7/8 of
  its 2^19 slots (gpt-oss has 446,189 merges).
- Reasoning: a reply is messages, `<|channel|>analysis<|message|>`...`<|end|>`
  `<|start|>assistant<|channel|>final<|message|>`... The CLI (`go_emit`)
  and the server (`harmonyFilter`) write the final channel's text only; with
  `--think` (the server's `think` / `enable_thinking`) the other channels'
  text too, each between `<think>\n` and `\n</think>\n\n`, the shape of a
  Qwen3 reply with thinking. Control tokens are never written. The server
  renders the conversation as the template does (a first system or developer
  message as the developer message's instructions, earlier answers in the
  final channel without their reasoning) and takes `reasoning_effort`
  (low, medium, high) into the system message.
- Forward pass (`gptoss_forward`): the embedding row; per layer h =
  rmsnorm(x, attn_norm); q | k | v = W h plus the biases; NeoX RoPE of q and
  k with YaRN; attention with scale 1/sqrt(64) over positions pos - 127 ..
  pos on sliding-window layers and 0 .. pos on the others (`g_att_lo`), with
  the head's sink in the softmax; x += W_o a + b_o; h = rmsnorm(x,
  post_attention_norm); the router's logits plus its bias, the top k
  (larger first, then the lower id), their weights the softmax of their
  logits (llama.cpp's `SOFTMAX_WEIGHT`: e_j = exp(l_j - l_0) in double,
  rounded, summed in rank order); per expert gate and up plus their biases,
  `swiglu_oai` (x = min(g, 7), y = clamp(u, -7, 7), x / (1 + exp(-1.702 x))
  (y + 1)), down plus its bias, weighted; x += the experts' sum, ascending
  id, fused multiply-adds from 0; logits = W_out rmsnorm(x). Decode: the k
  experts' gate | up rows are one pool job (blocks of 8 rows), so are their
  down rows (`go_range`; x86 `go_j_gu`, `go_j_dn` through `tp_run`, one
  kernel call for each thread's run of blocks in one half of one expert).
- YaRN (`go_setup`, in double): inv_i = theta^(-2i/d) (`init_rope_freqs`);
  corr(b) = d ln(n / (b 2 pi)) / (2 ln theta), lo = max(0, floor(corr(32))),
  hi = min(d - 1, ceil(corr(1))); t = clamp((i - lo) / max(0.001, hi - lo),
  0, 1); inv_i *= (1/f)(1 - (1 - t)) + (1 - t); cos and sin times
  (float)(1 + 0.1 ln f) = 1.3466 for f = 32 (ggml's mscale; llama.cpp's
  attention factor cancels its own), one multiply each.
- Attention sinks (`g_att_sink`, transformer.s / transformer.asm): with one
  chunk of positions the softmax's max M and sum S are kept and the head's
  output is multiplied by S / (S + expf(sink - M)); with several, `ga_merge`
  adds expf(sink - M) to its sum before the weights. The engines' own expf,
  the same steps on both.
- Exact arithmetic: `swiglu_oai` with `fminf` / `fmaxf` in the operand order
  of x86's `vminps` / `vmaxps`, the engines' expf, no fused multiply-add;
  the router's dot products as attention's (`dot_f32_avx2`). Attention items
  are single heads on the generic path, so the bytes are the same on both
  engines and at any thread count.
- Prompt chunks (`gptoss_chunk`): up to `GM_CB` (128) prompt tokens at a
  time. q | k | v and attn_output are read once for the chunk (`q8b_quant`,
  `tp_matmul_q8_0` with `q8b_n`; x86 `bb_quant`, `bb_matmul`); the experts
  by expert (`go_moe_chunk`): every row routed, the pairs grouped by expert,
  and each expert that some rows picked runs one batched matmul for its gate
  rows, one for its up rows and one for its down rows over those rows only;
  the sum per row in ascending expert id, as one token at a time. Every row
  gets the bytes it gets one token at a time (`make test-gptoss-a64`).
  One sequence: no `--batch`, no `--slots`, no draft checking (the SPEC
  prompt step reports 0 drafts per pass); the KV cache f32 or f16 (`--kv q8`
  refused), as for Gemma 4 (`g_gm_on` = 2 selects this forward pass).
- gpt-oss-120b (36 layers, 128 experts, the same widths) takes the same
  code path; it was not run.

## Pre-tokenizer (`aarch64/pretok.s`, `--pretok` / `--no-pretok`)

The reference tokenizer splits text with

    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+

and runs BPE inside each piece. `tok_encode_bpe` does the same when
`g_tok_pretok` is set: `pretok_next(text, length)` returns the length of the
first piece and each piece goes through the merge loop by itself. There is
no regex engine; the expression is matched by hand, alternatives in order,
with c0 the first character:

1. `'` and, case-insensitive ASCII, `s`, `t`, `re`, `ve`, `m`, `ll`, `d`.
2. c0 a letter: the run of letters. c0 neither letter, number, CR nor LF and
   the next character a letter: c0 and the run of letters.
3. c0 a number: c0.
4. An optional space, then one or more characters that are neither
   whitespace, letter nor number, then any CR / LF.
5. to 7. c0 is whitespace. Over the whole whitespace run: if it holds a
   CR or LF, up to the last one (`\s*[\r\n]+` after backtracking);
   otherwise all of it at the end of the text, all but its last character
   when something follows and it has two or more (`\s+(?!\S)`: the last
   one is left to lead the next word), else the single character (`\s+`).

Every character falls under one of these, so the pieces tile the text.

Qwen3.5's expression has `[\p{L}\p{M}]+` where Qwen3's has `\p{L}+`, and
`[^\s\p{L}\p{M}\p{N}]+` for the punctuation run. That is the same matcher
with combining marks classed as letters: a mark starts or continues a word
(step 2) and never enters a punctuation run (step 4). The optional first
character of step 2 may itself be a mark in the expression (`\p{M}` is not in
`[^\r\n\p{L}\p{N}]`), which gives the same piece as the mark being the first
of the run. `pt_class` looks a character up in the marks table when
`g_tok_marks` is set, after the other three, and answers LETTER. The loader
sets `g_tok_marks` where it stores what version 3 adds: 1 for the Qwen3.5
layout, which is what a Qwen3.5 `.asmbin` and a `qwen35` GGUF file both are
by then, 0 for every other file. The x86 matcher does the lookup in the
Qwen3.5 build (`-DQWEN35=1`) and not in the default build; each of the two
reads one architecture only.

The gpt-4o expression (Phi-4-mini, o200k) is matched by the second half of
`pretok_next`:

    [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+C?
    |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*C?
    |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+

with C the contractions, case-insensitive (U+017F counts as `s`, as the
reference folds it). `pt_class4` splits letters into upper (Lu, Lt), lower
(Ll) and both (Lm, Lo) and tells marks from other characters. `pg_word`
takes, at the word's start and then one character on (the optional first
character, tried first when c0 may be it), the run of upper / both
characters and then the run of lower / both. The first alternative needs at
least one character of the second run; when there is none, a backtracking
matcher gives back upper characters until the run's last Lm, Lo or mark,
so the word ends there. The second alternative takes any non-empty first
run. Then the contraction, numbers, the punctuation run (marks are in it;
`/` and CR / LF after it), whitespace as for Qwen. Words split where lower
case turns upper ("helloWorld": "hello", "World") and an all-capital run
keeps the lower-case letters after it ("HELLOworld").

Classes: ASCII by comparison, the rest by binary search in
`aarch64/unicode.inc` (677 ranges of `\p{L}`, 144 of `\p{N}`, 10 of
`\s`, 321 of `\p{M}`; for gpt-4o 654 of `[\p{Lu}\p{Lt}]` and 662 of
`\p{Ll}`), generated by `scripts/gen_unicode_tables.py` from the reference
library's own regex engine (its Unicode tables are newer than Python's
`unicodedata`: 4302 more letters). A byte that starts no valid UTF-8
sequence is a character in no class.

On by default in every build, and in the x86 engine, which has the same
matcher in NASM (`shared/pretok.asm`, tables `shared/unicode.inc` from the
same generator): `g_tok_pretok` is 1 in `tokenizer.s` and
`shared/tokenizer.asm`, `--no-pretok` / `--pretok` write it. The x86
recordings are made with the default, so the exact comparison covers the
pre-tokenizer on every text prompt of the matrix. Not done: NFC
normalization and special tokens inside text (the
reference does both before splitting); `(?i)` is ASCII only (the reference
also folds U+017F to `s`). Test: `make test-pretok-a64`
(docs/TESTING.md); with the Qwen3 vocabulary all 47 chunks of the first
version of the test give the reference's ids. The test has a Qwen3-shaped
and a Qwen3.5-shaped file whose vocabulary turns every piece of its short
cases into one token, so the ids show each cut; results with them and with
the real Qwen3.5 `tokenizer.json`: docs/MODELS.md, "Tokenizer".

## Bare-metal UEFI image (`aarch64/baremetal/`)

User documentation, the engine interface and the test results are in
`docs/BAREMETAL.md`. Internals:

- `platform/efi.s`: PE32+ image linked as a PIE at address 0 (`link.ld`,
  header in `pe.s`), relocates itself (R_AARCH64_RELATIVE), reads `LLM.CFG`
  through Loaded Image / Simple File System, counts the cores
  (`cpu_discover`, tables only), then calls `engine_load` with the payload
  file open: `efi_file_read` (SetPosition, then Read in 8 MiB pieces),
  `efi_load_alloc` / `efi_load_free` (AllocatePages / FreePages,
  EfiLoaderData: memory the image's own allocator never hands out, as the
  payload was before). If the engine answers `LOAD_WHOLE` the whole file is
  read into memory. Then ExitBootServices. Boot services are left so that
  cores, vectors and timing belong to the image: no firmware timer or
  watchdog runs under the engine.
- `engine/asmllm.s` `engine_load`: runs before ExitBootServices as plain
  calls into the engine objects (no `svc`): builds the engine's command
  line, selects the kernels with `q8_rt_init` (MIDR_EL1 and HWCAP2 from the
  ID registers, the thread count from `threads=` or the engine's rule on
  `plat_ncpus`; with `slots=` above 1, `il8mmla` where the CPU has i8mm, as
  `main.s` does for `--slots`), and calls `model_load` ("Streaming loader").
  `engine_init` passes `--kernel` / `--q4-kernel` with the names selected
  there, and `--slots N`.
- `platform/kernel.s`, `mmu.s`, `smp.s`: an identity map of the whole physical
  address space replaces the firmware's (1 GiB blocks, 2 MiB where RAM and
  devices share a GiB; RAM from the UEFI memory map, the rest device memory),
  so device registers are reachable wherever they are. Only
  EfiConventionalMemory is handed out (bump allocator). EL1 or EL2 as found.
  Interrupts stay masked; everything is polled. Cores come from the MADT and
  are started with PSCI CPU_ON (conduit from the FADT); a started core copies
  the boot core's translation registers, runs one function at a time and
  parks in WFE between them.
- `platform/ena.s`: AWS ENA, written from the Linux headers and iPXE's
  polled driver (sources named in the file): admin queue, async events
  disabled, one TX and one RX queue. The TX queue is the first the device
  accepts of: low-latency queue with 32 entries, with 256, host memory with
  32, with 256. `smmu.s` installs a bypass entry when the IORT routes the card
  through an enabled SMMUv3; `pci.s` places a BAR the firmware left
  unassigned. `ena_mmio.s` holds the only code that touches the device, so
  `tests/ena_mock.s` can stand in for it.
- `platform/net.s`, `tcp.s`, `http.s`, `api.s`: the boot core runs the whole
  network stack in one loop: the card, requests that have arrived (answered
  at once, or a chat request becomes a job of its connection), the jobs
  (started in free engine slots oldest first, answers moved from each job's
  buffer to TCP without waiting), then one engine step (`engine_step`).
  The other cores compute.
- `platform/metadata.s`: between DHCP and the HTTP server, the token from
  the cloud's instance metadata service (cloud chosen by the network
  driver's name: ena, netvsc, gvnic). An HTTP client with its own
  one-connection TCP (active open, request in one segment, in-order
  receive into a 260 KiB buffer, FIN or Content-Length ends it, chunked
  answers joined); `net.s` hands it ARP replies for its next hop and the
  segments from the service's address to its port, ahead of `tcp.s`. The
  token found replaces `g_cfg`'s `token=` pointer; no token on a cloud
  points it at an empty string, which `http.s` already treats as refusing
  every `/v1/` request.
- `engine/linux_abi.s`: the engine objects run as a guest with SPSel = 0; `svc` traps to the platform, which serves the sixteen
  system calls the engine makes (files are memory, `mmap` is the allocator,
  `clone` puts a thread on its own core, `futex` is WFE/SEV on a global
  sequence number). The guest's main thread and the platform switch stacks
  when the guest blocks reading fd 0, and when it polls fd 0 between two
  steps (`guest_poll` answers "yield" once per poll).
- `engine/asmllm.s`: other end of the worker protocol; renders the chat
  template of `server/template.go` into GENERATE frames for a slot, with
  Qwen3's token ids or, for an `.asmbin` v3 model, the ids of its READY
  frame; TOKEN, DONE and ERROR frames go to the request of the slot their
  header names. Frames for the guest wait in a queue that GENERATE enters
  only empty (CANCELs append), so a CANCEL is never read after the next
  GENERATE of its slot.
- `platform/power.s`: the stop request (ACPI power button). The event source
  is found by scanning the DSDT bytes for the Generic Event Device's event
  register or a PL061 event pin, and polled; requests in flight get
  `stop_ms`, then PSCI `SYSTEM_OFF`.
- `platform/boot.s`: milliseconds since entry at each boot milestone and the
  allocator's byte counts, on the console and at `GET /v1/internal/boot`.

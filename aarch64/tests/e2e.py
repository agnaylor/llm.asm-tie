#!/usr/bin/env python3
"""
e2e.py -- end-to-end byte comparison of the x86 and AArch64 asm-llm binaries.

Same philosophy as the kernel goldens (gen_golden.py / cmp_golden.py):

  record   (x86 host): run the reference binary over the invocation matrix
           and store argv, stdin, stdout, stderr, exit code and any
           --dump-logits file under GOLDEN/ (default build/golden-e2e/).
           The synthetic models live in GOLDEN/models/ (gen_synth_model.py).
  compare  (any host, python3 stdlib only): run the A64 binary over the
           matrix stored in GOLDEN/MANIFEST.json and compare bytes.
  list     print the case names in GOLDEN/MANIFEST.json.

Every invocation runs with cwd = GOLDEN/models, so model paths in argv are
relative and identical on both machines. The token @DUMP@ in argv is replaced
by a fresh path in a private temporary directory; the file it names (if the
binary wrote it) is part of the comparison.

Comparison rules (the ONLY transformations applied; see DESIGN.md):

  1. Timing mask (stderr only, applied identically to both recordings):
     in each per-turn statistics line
        "[asm-llm] prefill: <N> tok in <MS> ms (<TPS> tok/s)\\n"
        "[asm-llm] decode : <N> tok in <MS> ms (<TPS> tok/s, threads=<T>"
     the two wall-clock derived numbers <MS> and <TPS> (each [0-9]+.[0-9][0-9],
     printed by write_f64_2dp) are replaced by "#". Token counts <N>, the
     thread count <T> and every other byte are compared unmasked.
  2. Intentional usage-text difference: the x86 usage banner line
        "asm-llm (pure x86-64 AVX2/FMA Qwen3-0.6B Q8_0, zero libc)\\n"
     is expected to appear as
        "asm-llm (pure AArch64 NEON Qwen3-0.6B Q8_0, zero libc)\\n"
     in A64 stdout and stderr (the golden side is rewritten before comparing).
  3. Default thread count, ONLY for cases that use the automatic -t (no
     "-t" element in argv, or the last -t value parses to 0, as parse_u64
     does): both binaries pick one thread per usable CPU U (affinity mask
     capped by the cgroup CPU quota), at most 32, so the value depends
     on the machine (and on several L3 domains without SMT the x86 pool
     leaves a core per domain free: x86_pool_threads). The recording stores
     the default of the recording binary on the recording host in MANIFEST
     "x86_default_threads"
     (recordings without it are refused). In the golden stderr, each
     decode statistics line's "threads=<that value>" is rewritten to
     "threads=<D>", D = a64_default_threads() of this harness process (the
     binary inherits its mask and cgroup; under qemu-user the syscall and the
     file reads are passed through to the host). The number of rewritten lines
     must equal the number of decode lines in the golden. The A64 value is
     then compared byte for byte like everything else.

Nothing else is masked, normalised or skipped.

Thread-determinism groups: cases named "tdet-<shape>-<kind>-t<T>"
form a group per "<shape>-<kind>" that differ only in -t. When recording,
the x86 outputs of a group must be identical (stdout, exit code, dump file,
and stderr after the timing mask with the decode line's threads=<T> value
ignored); record fails otherwise. Each case is still compared against its
own golden like any other case.

Paced stdin: a case with "stdin_pause" > 0 gets its stdin one line at a
time with that many seconds before each line (output is timing independent),
so a --chat session's thread pool falls asleep on the futex between turns.

soak (any host): repeatedly runs thread-determinism groups at arbitrary -t
values (default list, or --threads) until --seconds elapse, comparing each run
against the group's -t 1 golden with the decode line's "threads=1" rewritten
to "threads=<T>" (exact count check). Valid because record asserts that x86
output does not depend on -t.
"""

import argparse
import base64
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

MANIFEST = "MANIFEST.json"
FORMAT = 1

X86_BANNER = b"asm-llm (pure x86-64 AVX2/FMA Qwen3-0.6B Q8_0, zero libc)\n"
A64_BANNER = b"asm-llm (pure AArch64 NEON Qwen3-0.6B Q8_0, zero libc)\n"
# -t usage line, the same in both binaries
X86_USAGE_T = A64_USAGE_T = b"  -t <threads>         Thread count (default: auto)\n"
# x86 default -t of the recording: MANIFEST "x86_default_threads" (set by
# load_manifest)
X86_DEFAULT_THREADS = None
X86_MAX_DEFAULT = 32
MAX_THREADS = 64
IGNORE_THREADS = False


def load_manifest(golden):
    """GOLDEN/MANIFEST.json; sets X86_DEFAULT_THREADS from it."""
    global X86_DEFAULT_THREADS
    with open(os.path.join(golden, MANIFEST)) as f:
        man = json.load(f)
    usage_h = os.path.join(golden, "cases", "usage-h")
    if "x86_default_threads" not in man or b"default: auto" not in (
            open(usage_h + ".stdout", "rb").read() + open(usage_h + ".stderr", "rb").read()):
        sys.exit(f"{golden}: recorded by an x86 binary older than upstream's automatic -t; re-record")
    X86_DEFAULT_THREADS = int(man["x86_default_threads"])
    return man


def usage_to_a64(golden_stderr):
    """Rule 2: the x86 usage banner as the A64 binary prints it."""
    return golden_stderr.replace(X86_BANNER, A64_BANNER)

_NUM = rb"[0-9]+\.[0-9][0-9]"
TIMING_RES = [
    re.compile(rb"(\[asm-llm\] prefill: [0-9]+ tok in )" + _NUM + rb"( ms \()" + _NUM + rb"( tok/s\)\n)"),
    re.compile(rb"(\[asm-llm\] decode : [0-9]+ tok in )" + _NUM + rb"( ms \()" + _NUM + rb"( tok/s, threads=[0-9]+)"),
]


# decode statistics line after mask_timing: the thread count field
DECODE_THREADS_RE = re.compile(rb"(\[asm-llm\] decode : [0-9]+ tok in # ms \(# tok/s, threads=)([0-9]+)")


def cgroup_paths(proc="/proc/self/cgroup"):
    """(v2 path, v1 cpu path) from a /proc/self/cgroup text, None = absent.
    Same rule as tp_cg_parse in threads.s: lines "<id>:<controllers>:<path>",
    an empty controller list is the v2 line, a comma-separated list holding
    "cpu" the v1 cpu line; the path must start with '/'; first match wins;
    at most 4095 bytes are read."""
    try:
        with open(proc, "rb") as f:
            text = f.read(4095)
    except OSError:
        return None, None
    text = text.split(b"\0", 1)[0]
    v2 = v1 = None
    for line in text.split(b"\n"):
        parts = line.split(b":", 2)
        if len(parts) < 3 or not parts[2].startswith(b"/"):
            continue
        path = parts[2].decode("utf-8", "surrogateescape")
        if parts[1] == b"":
            if v2 is None:
                v2 = path
        elif v1 is None and b"cpu" in parts[1].split(b","):
            v1 = path
    return v2, v1


def cgroup_dirs(path):
    """path and each parent directory, stopping before "/" (tp_cg_walk)."""
    out = []
    n = len(path)
    while n > 1:
        out.append(path[:n])
        n = path.rfind("/", 0, n)   # parent: up to the last '/' before n
        n = max(n, 0)
    return out


def cgroup_cpu_limit(root="/sys/fs/cgroup", proc="/proc/self/cgroup"):
    """CPU limit from the cgroup quota files, None = no limit. Same rule as
    tp_cgroup_cpus in threads.s: cpu.max (v2, "max <period>" or "<quota>
    <period>") and cpu.cfs_{quota,period}_us (v1 under <root>/cpu and
    <root>/cpu,cpuacct, -1 = no limit), ceil(quota / period), at the mount
    root and in each directory from the process's own cgroup (from proc) up
    to the root; the smallest of the readable limits."""
    def read(path):
        if len(path.encode("utf-8", "surrogateescape")) >= 4095:
            return None
        try:
            with open(path, "rb") as f:
                return f.read(63).decode("ascii", "replace")
        except OSError:
            return None
    def num(t):
        m = re.match(r"[0-9]{1,19}", t or "")
        return int(m.group(0)) if m else None
    limits = []
    def v2(d):
        t = read(root + d + "/cpu.max")
        if t and not t.startswith("m"):
            m = re.match(r"([0-9]{1,19}) ([0-9]{1,19})", t)
            if m and int(m.group(1)) and int(m.group(2)):
                q, p = int(m.group(1)), int(m.group(2))
                limits.append(-(-q // p))
    def v1(d):
        for ctl in ("/cpu", "/cpu,cpuacct"):
            q = num(read(root + ctl + d + "/cpu.cfs_quota_us"))
            if q is not None:
                p = num(read(root + ctl + d + "/cpu.cfs_period_us"))
                if q and p:
                    limits.append(-(-q // p))
    v2("")
    v1("")
    p2, p1 = cgroup_paths(proc)
    for d in cgroup_dirs(p2 or ""):
        v2(d)
    for d in cgroup_dirs(p1 or ""):
        v1(d)
    return min(limits) if limits else None


def a64_usable_cpus(root="/sys/fs/cgroup", proc="/proc/self/cgroup"):
    """U of both engines: CPUs in the affinity mask (1 if unreadable, as x86
    sys_detect_cpus), capped by the cgroup CPU quota."""
    try:
        n = len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        n = 1
    lim = cgroup_cpu_limit(root, proc)
    if lim is not None:
        n = min(n, lim)
    return n


def auto_threads(u):
    """The engines' automatic -t for u usable CPUs: min(32, u), at least 1."""
    return min(X86_MAX_DEFAULT, max(1, u))


def a64_default_threads(root="/sys/fs/cgroup", proc="/proc/self/cgroup"):
    """The automatic -t of both engines: one thread per usable CPU (affinity
    mask capped by the cgroup CPU quota), at most 32."""
    return auto_threads(a64_usable_cpus(root, proc))


def x86_pool_threads(n, sysfs="/sys/devices/system/cpu"):
    """The x86 pool for -t n (after the clamp to 1..64), as tp_plan: when n
    is every CPU of the affinity mask, on several L3 domains without SMT,
    one core per domain is left free (n - domains, if n > domains)."""
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return n
    if n != len(cpus):
        return n
    l3, cores = set(), set()
    try:
        for c in cpus:
            d = "%s/cpu%d/" % (sysfs, c)
            l3.add(int(open(d + "cache/index3/id").read()))
            cores.add((int(open(d + "topology/physical_package_id").read()) << 20)
                      | int(open(d + "topology/core_id").read()))
    except (OSError, ValueError):
        return n
    if len(l3) > 1 and len(cores) == len(cpus) and n > len(l3):
        return n - len(l3)
    return n


def elf_machine(path):
    """e_machine of an ELF file (0x3E x86-64, 0xB7 AArch64), or 0."""
    try:
        with open(path, "rb") as f:
            h = f.read(20)
        return int.from_bytes(h[18:20], "little") if h[:4] == b"\x7fELF" and len(h) == 20 else 0
    except OSError:
        return 0


def x86_default_threads(root="/sys/fs/cgroup", proc="/proc/self/cgroup"):
    """The automatic -t of the x86 engine: both engines' count, then the
    pool rule of x86_pool_threads."""
    return x86_pool_threads(auto_threads(a64_usable_cpus(root, proc)))


def parse_u64(s):
    """The engines' parse_u64: leading decimal digits, wrapping mod 2^64."""
    v = 0
    for ch in s:
        if not "0" <= ch <= "9":
            break
        v = (v * 10 + ord(ch) - 48) & 0xFFFFFFFFFFFFFFFF
    return v


def passes_t(args):
    return "-t" in args


def kernel_suite_cases(cases):
    """Cases for the suites that compare kernels or builds with each other
    (fast_e2e, rt_sel e2e, same_bytes): all but those marked "slow" (over
    8192 decode steps, minutes under qemu; test-e2e-a64 runs them)."""
    return [c for c in cases if not c.get("slow")]


def default_t(args):
    """True if the run uses the automatic -t: no -t, or -t parsing to 0."""
    idx = [i for i, x in enumerate(args) if x == "-t" and i + 1 < len(args)]
    return not idx or parse_u64(args[idx[-1] + 1]) == 0


def effective_threads(t):
    """Pool size, as printed in threads=, for an explicit nonzero -t value:
    signed clamp to [1, MAX_THREADS] (both engines)."""
    if t >= 1 << 63:
        return 1
    return max(1, min(MAX_THREADS, t))


def set_decode_threads(masked_stderr, old, new):
    """Rewrite threads=<old> -> threads=<new> in every (masked) decode line.
    Returns (bytes, n_rewritten, n_decode_lines)."""
    n_lines = len(DECODE_THREADS_RE.findall(masked_stderr))
    n_rw = 0

    def sub(m):
        nonlocal n_rw
        if int(m.group(2)) != old:
            return m.group(0)
        n_rw += 1
        return m.group(1) + str(new).encode()
    return DECODE_THREADS_RE.sub(sub, masked_stderr), n_rw, n_lines


# ", kernel=<name>" after threads=<T>: printed only by the run-time kernel
# selection build (matmul.s Q8_RTSEL=1); never by the exact build.
# For a model with Q4 tensors it is followed by ", q4=<name>" (the Q4 kernel).
KERNEL_SUFFIX_RE = re.compile(rb"(\[asm-llm\] decode : [^\n]*threads=[0-9]+), kernel=([a-z0-9]+)"
                              rb"(?:, q4=([a-z0-9]+))?")


def strip_kernel_suffix(stderr, q4_names=None):
    """Remove ", kernel=<name>[, q4=<name>]" from decode lines. Returns
    (bytes, [names]); the Q4 kernel names are appended to q4_names (None for a
    line without the q4 part)."""
    names = []

    def sub(m):
        names.append(m.group(2).decode())
        if q4_names is not None:
            q4_names.append(m.group(3).decode() if m.group(3) else None)
        return m.group(1)
    return KERNEL_SUFFIX_RE.sub(sub, stderr), names


def mask_timing(stderr):
    """Return (masked_bytes, number_of_lines_masked)."""
    n = 0
    for rx in TIMING_RES:
        stderr, k = rx.subn(rb"\1#\2#\3", stderr)
        n += k
    return stderr, n


# ----------------------------------------------------------------------------
# Invocation matrix
# ----------------------------------------------------------------------------
MODELS = [f"synth-{s}-v{v}.asmbin" for s in ("s1", "s2", "s3") for v in (1, 2)]
# Larger-model structure at reduced size (gen_synth_model.py): s4 = Qwen3-4B
# (36 layers, 32/8 heads, q_dim > dim, K = 160 / 608), s5 = Qwen3-1.7B
# (head_dim 128, q_dim == dim, 28 layers).
BIG_MODELS = [f"synth-{s}-v{v}.asmbin" for s in ("s4", "s5") for v in (1, 2)]
# tokenizer section checks, every layout (gen_synth_model.py TOK_ERRORS)
TOK_ERRORS = ("tok_header_outside", "tok_b2t_outside", "tok_merges_outside", "tok_offsets_outside",
              "tok_bytes_outside", "tok_offsets_descend", "tok_bytes_long")
SHAPE_ERRORS = ("truncated", "untied", "no_qknorm", "ht_mask", "zero_layers", "layers_256", "dim_not_32",
                "head_dim_48", "gqa_3_2", "row_32800", "q_dim_32832", "vocab_small", "eos_past_vocab",
                "stride_small", "norm_outside", "layers_outside", "short_header", "lm_head_offset") + TOK_ERRORS
# .asmbin v3 with 4-bit weights (gen_synth_model.py Q4_MODELS): Q4_0 / Q4_K
# projections, all or some groups, Q8_0 or Q4_0 embedding. Case names start
# with "q4-" (selectable with E2E='^q4-|^tdet-q4|^err-q4').
Q4_MODEL_NAMES = ("q0-q40e", "q1-q4k", "q1-q4ke", "q1-mixk", "q2-q40", "q2-mix0")
Q4_ERRORS = ("nofp16", "mask_qkv", "mask_gate_up", "q4k_rows_64", "q4_0_rows_32", "q4_embed_dim_32",
             "stride_small", "read_as_q8", "truncated")
LONG_MODEL = "long_ctx.asmbin"   # synth-s3-v2 with max_seq 8448 (gen_synth_model.py)

LONG_EN = ("The quick brown fox jumps over the lazy dog while the assistant explains how attention "
           "mixes information between tokens. ")
UTF8_MIX = "Café naïve résumé Straße — 日本語のテキスト 中文测试 Привет, мир! Γειά σου 😀🚀 ∑∞→ é ​"


def build_matrix():
    cases = []

    def add(name, args, stdin=None, timeout_scale=1, group=None, stdin_pause=0, slow=False):
        assert all(c["name"] != name for c in cases), name
        c = dict(name=name, args=args, stdin=stdin, timeout_scale=timeout_scale)
        if group:
            c["group"] = group
        if slow:
            c["slow"] = True
        if stdin_pause:
            c["stdin_pause"] = stdin_pause
        cases.append(c)

    # --- per-model core coverage (3 shapes x v1/v2) ---
    for m in MODELS:
        tag = m[len("synth-"):-len(".asmbin")]
        add(f"{tag}-greedy-default-prompt", ["-m", m, "-n", "40", "-t", "1", "--print-tokens"])
        add(f"{tag}-sample-t0.8-p0.9-seed7", ["-m", m, "-p", "Write a short poem about the sea.", "-n", "40",
                                              "-t", "2", "--temp", "0.8", "--topp", "0.9", "--seed", "7",
                                              "--print-tokens"])
        add(f"{tag}-dump-logits", ["-m", m, "-p", "The capital of France is", "-n", "6", "-t", "2",
                                   "--dump-logits", "@DUMP@"])
        add(f"{tag}-dump-logits-long", ["-m", m, "-p", LONG_EN * 3, "-n", "2", "-t", "1",
                                        "--dump-logits", "@DUMP@", "--print-tokens"])
        add(f"{tag}-think", ["-m", m, "--think", "-p", "Explain how a transformer works.", "-n", "24",
                             "-t", "1", "--print-tokens"])
        add(f"{tag}-utf8-prompt", ["-m", m, "-p", UTF8_MIX, "-n", "24", "-t", "2", "--print-tokens"])
        add(f"{tag}-chat-3turns-clear", ["-m", m, "--chat", "-n", "16", "-t", "1"],
            stdin="Hello there\nWhat is 2+2?\n/clear\nCafé ünïcode 日本語 😀\n")

    s1, s1b, s2, s2b, s3, s3b = MODELS

    # --- larger-model structure (s4, s5): core coverage, fewer cases ---
    for m in BIG_MODELS:
        tag = m[len("synth-"):-len(".asmbin")]
        add(f"{tag}-greedy-default-prompt", ["-m", m, "-n", "24", "-t", "1", "--print-tokens"])
        add(f"{tag}-sample-t0.8-p0.9-seed7", ["-m", m, "-p", "Write a short poem about the sea.", "-n", "24",
                                              "-t", "2", "--temp", "0.8", "--topp", "0.9", "--seed", "7",
                                              "--print-tokens"])
        add(f"{tag}-dump-logits", ["-m", m, "-p", "The capital of France is", "-n", "4", "-t", "3",
                                   "--dump-logits", "@DUMP@"])
        add(f"{tag}-chat-2turns", ["-m", m, "--chat", "-n", "8", "-t", "2"], stdin="Hello there\nCafé 日本語 😀\n")
    for name in SHAPE_ERRORS:
        add(f"err-shape-{name}", ["-m", f"bad_{name}.asmbin", "-n", "4", "-t", "1"])

    # --- prompts ---
    add("s1v2-empty-prompt-template", ["-m", s1b, "-p", "", "-n", "12", "-t", "1", "--print-tokens"])
    add("s1v2-empty-prompt-raw-error", ["-m", s1b, "-p", "", "--raw", "-n", "12", "-t", "1"])
    add("s1v1-raw-prompt", ["-m", s1, "--raw", "-p", "user assistant the and of", "-n", "24", "-t", "1",
                            "--print-tokens"])
    add("s2v2-raw-think", ["-m", s2b, "--raw", "--think", "-p", "Hello! How are you today?", "-n", "24",
                           "-t", "2", "--print-tokens"])
    add("s3v1-long-prompt-2k", ["-m", s3, "-p", LONG_EN * 18, "-n", "16", "-t", "2", "--print-tokens"],
        timeout_scale=2)
    add("s3v2-long-utf8-prompt", ["-m", s3b, "-p", UTF8_MIX * 12, "-n", "16", "-t", "1", "--print-tokens"],
        timeout_scale=2)
    add("s1v1-prompt-exceeds-ctx", ["-m", s1, "-c", "40", "-p", LONG_EN * 4, "-n", "16", "-t", "1",
                                    "--print-tokens"])
    add("s1v2-prompt-equals-ctx", ["-m", s1b, "-c", "20", "--raw", "-p", LONG_EN, "-n", "16", "-t", "1",
                                   "--print-tokens"])
    add("s2v1-prompt-over-8192-bytes-chat", ["-m", s2, "-c", "96", "-p", LONG_EN * 90, "-n", "8", "-t", "1",
                                             "--print-tokens"], timeout_scale=3)
    add("s3v2-prompt-over-8192-bytes-raw", ["-m", s3b, "-c", "128", "--raw", "-p", "ab" * 6000, "-n", "8",
                                            "-t", "1", "--print-tokens"], timeout_scale=3)
    add("s1v1-invalid-utf8-prompt", ["-m", s1, "-p", "bad \udcff\udcfe bytes \udcc3(", "-n", "12", "-t", "1",
                                     "--print-tokens"])
    add("s2v2-newlines-tabs-prompt", ["-m", s2b, "-p", "line one\n\nline two\tTabbed\r\n  end", "-n", "16",
                                      "-t", "1", "--print-tokens"])

    # --- --tokens ---
    add("s1v2-tokens-csv", ["-m", s1b, "--tokens", "151644,872,198,9707,0,1,2,151645,198", "-n", "20",
                            "-t", "1", "--print-tokens"])
    add("s2v1-tokens-messy-separators", ["-m", s2, "--tokens", "17, 42,,7x9;100,", "-n", "12", "-t", "2",
                                         "--print-tokens"])
    add("s1v1-tokens-empty-error", ["-m", s1, "--tokens", "", "-n", "8", "-t", "1"])
    add("s3v1-tokens-nondigit-start", ["-m", s3, "--tokens", "abc", "-n", "8", "-t", "1", "--print-tokens"])
    add("s3v2-tokens-special-empty-ids", ["-m", s3b, "--tokens", "151669,151700,151935,151667,151668",
                                          "-n", "12", "-t", "1", "--print-tokens"])
    add("s1v2-tokens-past-vocab", ["-m", s1b, "--tokens", "9,151936,151937", "-n", "8", "-t", "1",
                                   "--print-tokens"])
    add("s2v2-tokens-overflow-wrap", ["-m", s2b, "--tokens", "4294967297,18446744073709551616", "-n", "8",
                                      "-t", "1", "--print-tokens"])
    add("s3v1-tokens-over-ctx", ["-m", s3, "-c", "16", "--tokens", ",".join(str(i * 37 % 900) for i in range(40)),
                                 "-n", "8", "-t", "1", "--print-tokens"])
    add("s3v2-tokens-over-8192", ["-m", s3b, "-c", "32", "--tokens", ",".join(["5"] * 9000), "-n", "4",
                                  "-t", "1", "--print-tokens"])

    # --- generation length / ctx ---
    add("s1v1-n0", ["-m", s1, "-n", "0", "-t", "1", "--print-tokens"])
    add("s1v2-n1", ["-m", s1b, "-n", "1", "-t", "1", "--print-tokens"])
    add("s2v1-n2", ["-m", s2, "-n", "2", "-t", "1", "--print-tokens"])
    add("s1v1-n-huge-stops-at-ctx", ["-m", s1, "-c", "96", "-n", "100000", "-t", "2", "--print-tokens"])
    # -n is clamped to the generated-token buffer (MAX_GEN_TOKENS = 8192): the
    # context (8448) would allow 8192 + 256 tokens. Recording this case under
    # qemu-x86_64 takes ~25 minutes; use a large E2E_TIMEOUT there.
    add("long-n-above-gen-buffer", ["-m", LONG_MODEL, "-c", "8448", "-p", "Hi", "-n", "8193", "-t", "2"],
        timeout_scale=4, slow=True)
    add("s3v2-n-200", ["-m", s3b, "-p", "Tell me a long story.", "-n", "200", "-t", "2", "--print-tokens"],
        timeout_scale=2)
    add("s1v2-n-nonnumeric", ["-m", s1b, "-n", "abc", "-t", "1", "--print-tokens"])
    add("s2v2-c0-uses-header", ["-m", s2b, "-c", "0", "-n", "8", "-t", "1"])
    add("s2v1-c-above-header", ["-m", s2, "-c", "999999", "-n", "8", "-t", "1"])
    add("s1v1-c-1", ["-m", s1, "-c", "1", "-n", "8", "-t", "1", "--print-tokens"])

    # --- sampling ---
    add("s1v1-temp0-explicit", ["-m", s1, "--temp", "0.0", "-n", "16", "-t", "1", "--print-tokens"])
    add("s1v2-temp-negative-greedy", ["-m", s1b, "--temp", "-0.5", "-n", "16", "-t", "1", "--print-tokens"])
    add("s2v1-temp1.5-topp1-fullcdf", ["-m", s2, "--temp", "1.5", "--topp", "1.0", "--seed", "123", "-n", "32",
                                       "-t", "2", "--print-tokens"])
    add("s3v1-topp0.5", ["-m", s3, "--temp", "0.7", "--topp", "0.5", "--seed", "99", "-n", "32", "-t", "1",
                         "--print-tokens"])
    add("s3v2-topp0", ["-m", s3b, "--temp", "1.0", "--topp", "0", "-n", "32", "-t", "1", "--print-tokens"])
    add("s1v1-seed0-becomes-1", ["-m", s1, "--temp", "0.9", "--seed", "0", "-n", "24", "-t", "1",
                                 "--print-tokens"])
    add("s1v1-seed1", ["-m", s1, "--temp", "0.9", "--seed", "1", "-n", "24", "-t", "1", "--print-tokens"])
    add("s2v2-seed-max-u64", ["-m", s2b, "--temp", "2.0", "--seed", "18446744073709551615", "-n", "24",
                              "-t", "2", "--print-tokens"])
    add("s1v2-seed-wraps", ["-m", s1b, "--temp", "0.6", "--seed", "99999999999999999999999", "-n", "24",
                            "-t", "1", "--print-tokens"])
    add("s3v1-temp-tiny", ["-m", s3, "--temp", "0.0001", "-n", "24", "-t", "1", "--print-tokens"])
    add("s3v2-temp-huge", ["-m", s3b, "--temp", "1000000", "--topp", "0.99", "-n", "24", "-t", "1",
                           "--print-tokens"])
    add("s1v1-temp-garbage", ["-m", s1, "--temp", "abc", "--topp", "x", "-n", "16", "-t", "1",
                              "--print-tokens"])
    add("s2v1-temp-many-digits", ["-m", s2, "--temp", "0.333333333333333333333", "--topp", "0.9500000001",
                                  "-n", "16", "-t", "1", "--print-tokens"])

    # --- threads: odd / clamped / default -t values ---
    for t in ("0", "3", "7", "64", "1000"):
        add(f"s2v2-threads-{t}", ["-m", s2b, "-p", "Hi", "-n", "6", "-t", t, "--print-tokens"],
            timeout_scale=2)
    # -t wrapping to 0 (automatic) and to a negative signed value (clamped to 1)
    add("s2v1-threads-wraps-to-0", ["-m", s2, "-p", "Hi", "-n", "6", "-t", "18446744073709551616",
                                    "--print-tokens"], timeout_scale=2)
    add("s2v1-threads-negative-signed", ["-m", s2, "-p", "Hi", "-n", "6", "-t", "18446744073709551615",
                                         "--print-tokens"])
    add("s3v2-threads-0-chat", ["-m", s3b, "--chat", "-n", "6", "-t", "0"], stdin="hi\nagain\n",
        timeout_scale=2)
    add("s1v1-threads-default", ["-m", s1, "-p", "Hi", "-n", "4", "--print-tokens"], timeout_scale=2)
    add("s3v1-threads-5-sample", ["-m", s3, "-p", "Hi", "-n", "6", "-t", "5", "--temp", "0.8",
                                  "--print-tokens"], timeout_scale=2)
    add("s1v2-threads-garbage", ["-m", s1b, "-n", "6", "-t", "x", "--print-tokens"])

    # --- CLI / error paths ---
    add("usage-no-args", [])
    add("usage-h", ["-h"])
    add("usage-help-after-model", ["-m", s1, "--help"])
    add("usage-no-model", ["-p", "hi", "-n", "4"])
    for flag in ("-m", "-p", "-n", "-t", "-c", "--tokens", "--temp", "--topp", "--seed", "--dump-logits"):
        pre = [] if flag == "-m" else ["-m", s1]
        add(f"usage-missing-value{flag}", pre + [flag])
    add("usage-unknown-flag", ["-m", s1, "--bogus", "-x", "-n", "6", "-t", "1"])
    add("usage-unexpected-argument", ["-m", s1, "extra", "-n", "6", "-t", "1"])
    add("usage-flag-is-case-sensitive", ["-m", s1, "-N", "3", "-n", "6", "-t", "1"])
    add("repeated-flags-last-wins", ["-m", s2, "-m", s1b, "-n", "3", "-n", "6", "-p", "a", "-p", "b",
                                     "-t", "1", "--print-tokens"])
    add("err-missing-file", ["-m", "does-not-exist.asmbin"])
    add("err-empty-file", ["-m", "empty.asmbin"])
    add("err-bad-magic", ["-m", "bad_magic.asmbin"])
    add("err-bad-version", ["-m", "bad_version.asmbin"])
    add("err-directory", ["-m", "a_directory.asmbin"])
    add("dump-logits-unwritable-path", ["-m", s1, "-n", "4", "-t", "1", "--dump-logits",
                                        "/nonexistent-e2e-dir/logits.bin"])
    add("s3v1-dump-logits-tokens", ["-m", s3, "--tokens", "1,2,3", "-n", "2", "-t", "1",
                                    "--dump-logits", "@DUMP@", "--print-tokens"])

    # --- --chat REPL ---
    add("chat-eof-immediately", ["-m", s1, "--chat", "-t", "1"], stdin="")
    add("chat-no-stdin-devnull", ["-m", s1, "--chat", "-t", "1"], stdin=None)
    add("chat-all-commands", ["-m", s1b, "--chat", "-n", "8", "-t", "1"],
        stdin="/think\nhi\n/nothink\nhi\n/new\nhey\n/reset\n/clear\nok\n/exit\nnot reached\n")
    add("chat-quit", ["-m", s1, "--chat", "-n", "8", "-t", "1"], stdin="hello\n/quit\nnot reached\n")
    add("chat-exit-bare", ["-m", s1, "--chat", "-n", "8", "-t", "1"], stdin="exit\nnot reached\n")
    add("chat-commands-trimmed", ["-m", s2, "--chat", "-n", "8", "-t", "1"],
        stdin="  /think \t\nhello\n\t/nothink\nhello\n   /quit   \n")
    add("chat-not-commands", ["-m", s2b, "--chat", "-n", "6", "-t", "1"],
        stdin="/QUIT\n/clear now\nquit\n/ quit\nexit!\n")
    add("chat-blank-and-whitespace-lines", ["-m", s3, "--chat", "-n", "6", "-t", "1"],
        stdin="\n\n   \n\t\t\n  hi  \n\n")
    add("chat-crlf", ["-m", s3b, "--chat", "-n", "6", "-t", "1"], stdin="hello\r\nagain\r\n/quit\r\n")
    add("chat-cr-inside-line", ["-m", s1, "--chat", "-n", "6", "-t", "1"], stdin="ab\rcd\r\r\n")
    add("chat-no-trailing-newline", ["-m", s1b, "--chat", "-n", "6", "-t", "1"], stdin="first\nlast line")
    add("chat-line-over-4096", ["-m", s3, "--chat", "-n", "4", "-t", "1"],
        stdin=("xy" * 2600) + "\nshort\n", timeout_scale=3)
    add("chat-with-p-turn1", ["-m", s2, "--chat", "-p", "Turn one from argv", "-n", "10", "-t", "1"],
        stdin="turn two\n")
    add("chat-with-empty-p", ["-m", s1, "--chat", "-p", "", "-n", "6", "-t", "1"], stdin="x\n")
    add("chat-with-empty-p-raw", ["-m", s1, "--chat", "--raw", "-p", "", "-n", "6", "-t", "1"], stdin="x\n")
    add("chat-raw", ["-m", s1b, "--chat", "--raw", "-n", "8", "-t", "1"], stdin="one\ntwo\nthree\n")
    add("chat-think-flag", ["-m", s2b, "--chat", "--think", "-n", "10", "-t", "2"], stdin="why?\n/nothink\nwhy?\n")
    add("chat-context-full-reset", ["-m", s1, "--chat", "-c", "100", "-n", "24", "-t", "1"],
        stdin="first question here\nsecond question here\nthird question\nfourth\n")
    # turn 1 leaves pos 17, turn 2 has 5 tokens: 17 + 5 + 64 = 86 -> reset at -c 86, not at -c 87
    add("chat-ctx-boundary-reset", ["-m", s3, "--chat", "--raw", "-c", "86", "-n", "8", "-t", "1",
                                    "--print-tokens"], stdin="turn one text\nturn two\n")
    add("chat-ctx-boundary-noreset", ["-m", s3, "--chat", "--raw", "-c", "87", "-n", "8", "-t", "1",
                                      "--print-tokens"], stdin="turn one text\nturn two\n")
    add("chat-ctx-tiny-skip-close", ["-m", s3, "--chat", "-c", "16", "-n", "8", "-t", "1"],
        stdin="hello\nagain\n")
    add("chat-ctx-exact-unfed", ["-m", s3b, "--chat", "-c", "40", "-n", "12", "-t", "1", "--raw"],
        stdin="aaaa bbbb cccc\ndddd\neeee\n")
    add("chat-n0", ["-m", s1, "--chat", "-n", "0", "-t", "1"], stdin="hi\nhi again\n")
    add("chat-sampling", ["-m", s3, "--chat", "-n", "12", "-t", "2", "--temp", "0.9", "--seed", "5"],
        stdin="one\ntwo\n/clear\nthree\n")
    add("chat-print-tokens", ["-m", s2, "--chat", "-n", "8", "-t", "1", "--print-tokens"],
        stdin="hi\nthere\n")
    add("chat-eos-heavy-model", ["-m", s2, "--chat", "-n", "40", "-t", "1", "--print-tokens"],
        stdin="Hello\nThe capital of France\nWrite a poem\n日本語\n")
    add("chat-dump-logits-last-turn", ["-m", s1b, "--chat", "-n", "4", "-t", "1", "--dump-logits", "@DUMP@"],
        stdin="a\nb\n")
    add("chat-binary-junk-line", ["-m", s1, "--chat", "-n", "6", "-t", "1"],
        stdin="\udc80\udcffjunk\x00after-nul\x01\x02\x7f\n")
    add("chat-many-turns", ["-m", s3b, "--chat", "-n", "6", "-t", "1"],
        stdin="".join(f"turn {i}\n" for i in range(12)))
    add("chat-threads-3", ["-m", s1b, "--chat", "-n", "4", "-t", "3"], stdin="hi\n/clear\nyo\n",
        timeout_scale=2)
    # --- thread determinism (same invocation at many -t) ---
    # Shapes s1 (4 heads), s2 (3 heads), s3 (2 heads): at -t > heads some
    # workers get empty attention ranges; M < N never happens for matmuls here
    # (dim >= 32) but does for attention. v1 / v2 alternate per kind.
    for shape, va, vb in (("s1", 2, 1), ("s2", 1, 2), ("s3", 2, 1)):
        ma, mb = f"synth-{shape}-v{va}.asmbin", f"synth-{shape}-v{vb}.asmbin"
        kinds = [
            ("greedy", ["-m", ma, "-p", "The capital of France is", "-n", "8", "--dump-logits", "@DUMP@",
                        "--print-tokens"], None, 0),
            ("sample", ["-m", mb, "-p", "Write a short poem about the sea.", "-n", "8", "--temp", "0.8",
                        "--topp", "0.9", "--seed", "11", "--print-tokens"], None, 0),
            # paced stdin: the pool sleeps on the futex between turns, then wakes
            ("chat", ["-m", mb, "--chat", "-n", "6", "--print-tokens"],
             "Hello there\nWhat is 2+2?\n/clear\nCafé 日本語\n", 0.25),
        ]
        for kind, args, stdin, pause in kinds:
            for t in TDET_THREADS:
                add(f"tdet-{shape}-{kind}-t{t}", args + ["-t", str(t)], stdin=stdin, stdin_pause=pause,
                    group=f"{shape}-{kind}", timeout_scale=2 if t >= 8 else 1)
        # very short invocation, also at -t 64 (x86 spins oversubscribed: slow)
        for t in TDET_THREADS + (64,):
            add(f"tdet-{shape}-short-t{t}", ["-m", ma, "-p", "Hi", "-n", "2", "--dump-logits", "@DUMP@",
                                             "-t", str(t)], group=f"{shape}-short",
                timeout_scale=4 if t == 64 else (2 if t >= 8 else 1))
    # s4: 32 heads (attention chunks over more heads than threads), 36 layers
    for kind, m, extra in (("greedy", "synth-s4-v2.asmbin", ["--dump-logits", "@DUMP@"]),
                           ("sample", "synth-s4-v1.asmbin", ["--temp", "0.8", "--topp", "0.9", "--seed", "11"])):
        for t in (1, 3, 8, 16, 33):
            add(f"tdet-s4-{kind}-t{t}", ["-m", m, "-p", "The capital of France is", "-n", "6", "--print-tokens",
                                         *extra, "-t", str(t)], group=f"s4-{kind}",
                timeout_scale=2 if t >= 8 else 1)
    for t in (1, 4, 8):
        add(f"tdet-s5-greedy-t{t}", ["-m", "synth-s5-v2.asmbin", "-p", "Hi", "-n", "4", "--dump-logits", "@DUMP@",
                                     "--print-tokens", "-t", str(t)], group="s5-greedy",
            timeout_scale=2 if t >= 8 else 1)

    # --- Q4 weights (.asmbin v3). Added after every older case: the order of
    # the older cases, and so their recordings, stay as they were. ---
    for name in Q4_MODEL_NAMES:
        m = f"synth-{name}.asmbin"
        add(f"q4-{name}-greedy-default-prompt", ["-m", m, "-n", "24", "-t", "1", "--print-tokens"])
        add(f"q4-{name}-sample-t0.8-p0.9-seed7", ["-m", m, "-p", "Write a short poem about the sea.", "-n", "24",
                                                  "-t", "2", "--temp", "0.8", "--topp", "0.9", "--seed", "7",
                                                  "--print-tokens"])
        add(f"q4-{name}-dump-logits", ["-m", m, "-p", "The capital of France is", "-n", "6", "-t", "3",
                                       "--dump-logits", "@DUMP@"])
        add(f"q4-{name}-dump-logits-long", ["-m", m, "-p", LONG_EN * 2, "-n", "2", "-t", "1",
                                            "--dump-logits", "@DUMP@", "--print-tokens"])
        add(f"q4-{name}-chat-3turns-clear", ["-m", m, "--chat", "-n", "12", "-t", "2"],
            stdin="Hello there\nWhat is 2+2?\n/clear\nCafé ünïcode 日本語 😀\n")
        add(f"q4-{name}-tokens-dump-all", ["-m", m, "--raw", "--tokens", "9707,17,42,151645,198,271,5", "-n", "3",
                                           "-t", "2", "--dump-all-logits", "@DUMP@", "--print-tokens"])
    for name in Q4_ERRORS:
        add(f"err-q4-{name}", ["-m", f"bad_q4_{name}.asmbin", "-n", "4", "-t", "1"])
    # --dump-all-logits on Q8 models: every prompt position, file rewritten per chat turn
    add("s1v2-dump-all-logits", ["-m", s1b, "-p", "The capital of France is", "-n", "3", "-t", "2",
                                 "--dump-all-logits", "@DUMP@", "--print-tokens"])
    add("s3v1-dump-all-logits-chat", ["-m", s3, "--chat", "-n", "3", "-t", "1", "--dump-all-logits", "@DUMP@"],
        stdin="one\ntwo words\n")
    add("dump-all-logits-unwritable-path", ["-m", s1, "-n", "3", "-t", "1", "--dump-all-logits",
                                            "/nonexistent-e2e-dir/all.bin"])
    add("usage-missing-value--dump-all-logits", ["-m", s1, "--dump-all-logits"])
    # thread determinism on Q4 models
    for name, kinds in (("q1-q4k", ("greedy", "sample", "chat")), ("q2-q40", ("greedy", "sample")),
                        ("q1-q4ke", ("greedy",)), ("q2-mix0", ("greedy",)), ("q1-mixk", ("greedy",)),
                        ("q0-q40e", ("greedy",))):
        m = f"synth-{name}.asmbin"
        for kind in kinds:
            if kind == "greedy":
                args, stdin, pause = ["-m", m, "-p", "The capital of France is", "-n", "6", "--dump-logits",
                                      "@DUMP@", "--print-tokens"], None, 0
            elif kind == "sample":
                args, stdin, pause = ["-m", m, "-p", "Write a short poem about the sea.", "-n", "6", "--temp",
                                      "0.8", "--topp", "0.9", "--seed", "11", "--print-tokens"], None, 0
            else:
                args, stdin, pause = ["-m", m, "--chat", "-n", "5", "--print-tokens"], \
                    "Hello there\n/clear\nCafé 日本語\n", 0.25
            threads = TDET_THREADS if (name, kind) in (("q1-q4k", "greedy"), ("q2-q40", "greedy")) else (1, 3, 8)
            for t in threads:
                add(f"tdet-q4-{name}-{kind}-t{t}", args + ["-t", str(t)], stdin=stdin, stdin_pause=pause,
                    group=f"q4-{name}-{kind}", timeout_scale=2 if t >= 8 else 1)
    return cases


TDET_THREADS = (1, 2, 3, 4, 5, 7, 8, 16)


# ----------------------------------------------------------------------------
# Qwen3.5 matrix (record --matrix qwen35): the .asmbin v3 fixtures of
# gen_synth_model.py --arch qwen35 against build/asm-llm-qwen35. Covers what
# the model changes (DeltaNet state over positions and across chat turns,
# gated attention, partial RoPE, header token ids, sampling limit, both scale
# types, the v3 load checks); option parsing is covered by the Qwen3 matrix.
# ----------------------------------------------------------------------------
Q35_MODELS = [f"synth-{s}-v3{f}.asmbin" for s in ("q1", "q2", "q3") for f in ("-fp32", "")]
Q35_BIG = ["synth-q4-v3-fp32.asmbin", "synth-q4-v3.asmbin"]
# fewer DeltaNet key heads than value heads (Qwen3.5-4B and 9B): q5 two value heads per key head, q6 three
Q35_GROUPED = [f"synth-{s}-v3{f}.asmbin" for s in ("q5", "q6") for f in ("-fp32", "")]
# Q4_0 slots (flags2 EXT_QUANT): q6 all of them, q4 per layer
Q35_Q40 = ["synth-q6-v3-q40.asmbin", "synth-q4-v3-q40.asmbin"]
Q35_ERRORS = ("truncated", "untied", "no_qknorm", "ht_mask", "zero_layers", "layers_256", "dim_not_32",
              "head_dim_48", "gqa_3_2", "row_32800", "q_dim_32832", "rot_24", "rot_over_head_dim",
              "eos_past_vocab", "limit_past_vocab", "tok_past_vocab", "table_outside", "layer_type_2",
              "lin_heads_differ", "lin_heads_3_2", "lin_heads_33", "lin_dim_64", "conv_k_3", "slot_missing", "slot_outside",
              "embed_outside", "norm_outside", "version_9", "q4_flags", "qtype_no_ext", "qtype_2", "qtype_norm_slot",
              "qtype_k_not_64", "short_header") + TOK_ERRORS
Q35_TDET_THREADS = (1, 2, 3, 5, 8, 16)


def build_matrix_q35():
    cases = []

    def add(name, args, stdin=None, timeout_scale=1, group=None, stdin_pause=0):
        assert all(c["name"] != name for c in cases), name
        c = dict(name=name, args=args, stdin=stdin, timeout_scale=timeout_scale)
        if group:
            c["group"] = group
        if stdin_pause:
            c["stdin_pause"] = stdin_pause
        cases.append(c)

    for m in Q35_MODELS:
        tag = m[len("synth-"):-len(".asmbin")].replace("-v3", "").replace("-fp32", "f32")
        add(f"{tag}-greedy-default-prompt", ["-m", m, "-n", "40", "-t", "1", "--print-tokens"])
        add(f"{tag}-sample-t0.8-p0.9-seed7", ["-m", m, "-p", "Write a short poem about the sea.", "-n", "40",
                                              "-t", "2", "--temp", "0.8", "--topp", "0.9", "--seed", "7",
                                              "--print-tokens"])
        add(f"{tag}-dump-logits", ["-m", m, "-p", "The capital of France is", "-n", "6", "-t", "2",
                                   "--dump-logits", "@DUMP@"])
        add(f"{tag}-dump-logits-long", ["-m", m, "-p", LONG_EN * 3, "-n", "2", "-t", "1",
                                        "--dump-logits", "@DUMP@", "--print-tokens"])
        add(f"{tag}-think", ["-m", m, "--think", "-p", "Explain how a transformer works.", "-n", "24",
                             "-t", "1", "--print-tokens"])
        add(f"{tag}-utf8-prompt", ["-m", m, "-p", UTF8_MIX, "-n", "24", "-t", "2", "--print-tokens"])
        add(f"{tag}-chat-3turns-clear", ["-m", m, "--chat", "-n", "16", "-t", "1", "--print-tokens"],
            stdin="Hello there\nWhat is 2+2?\n/clear\nCafé ünïcode 日本語 😀\n")
    q1f, q1, q2f, q2, q3f, q3 = Q35_MODELS
    for m in Q35_BIG:
        tag = "q4f32" if "fp32" in m else "q4"
        add(f"{tag}-greedy-default-prompt", ["-m", m, "-n", "16", "-t", "1", "--print-tokens"])
        add(f"{tag}-sample-t0.8-p0.9-seed7", ["-m", m, "-p", "Write a short poem about the sea.", "-n", "16",
                                              "-t", "2", "--temp", "0.8", "--topp", "0.9", "--seed", "7",
                                              "--print-tokens"])
        add(f"{tag}-dump-logits", ["-m", m, "-p", "The capital of France is", "-n", "4", "-t", "3",
                                   "--dump-logits", "@DUMP@"])
        add(f"{tag}-chat-2turns", ["-m", m, "--chat", "-n", "8", "-t", "2"], stdin="Hello there\nCafé 日本語 😀\n")
    for m in Q35_GROUPED:
        tag = m[len("synth-"):-len(".asmbin")].replace("-v3", "").replace("-fp32", "f32")
        add(f"{tag}-greedy-default-prompt", ["-m", m, "-n", "32", "-t", "1", "--print-tokens"])
        add(f"{tag}-sample-t0.8-p0.9-seed7", ["-m", m, "-p", "Write a short poem about the sea.", "-n", "32",
                                              "-t", "3", "--temp", "0.8", "--topp", "0.9", "--seed", "7",
                                              "--print-tokens"])
        add(f"{tag}-dump-logits-long", ["-m", m, "-p", LONG_EN * 2, "-n", "2", "-t", "2",
                                        "--dump-logits", "@DUMP@", "--print-tokens"])
        add(f"{tag}-chat-2turns", ["-m", m, "--chat", "-n", "12", "-t", "4", "--print-tokens"],
            stdin="Hello there\nCafé ünïcode 日本語 😀\n")
    for m in Q35_Q40:
        tag = m[len("synth-"):-len(".asmbin")].replace("-v3", "")
        add(f"{tag}-greedy-default-prompt", ["-m", m, "-n", "24", "-t", "1", "--print-tokens"])
        add(f"{tag}-sample-t0.8-p0.9-seed7", ["-m", m, "-p", "Write a short poem about the sea.", "-n", "24",
                                              "-t", "3", "--temp", "0.8", "--topp", "0.9", "--seed", "7",
                                              "--print-tokens"])
        add(f"{tag}-dump-logits-long", ["-m", m, "-p", LONG_EN * 2, "-n", "2", "-t", "2",
                                        "--dump-logits", "@DUMP@", "--print-tokens"])
        add(f"{tag}-chat-2turns", ["-m", m, "--chat", "-n", "12", "-t", "4", "--print-tokens"],
            stdin="Hello there\nCafé ünïcode 日本語 😀\n")
    for name in Q35_ERRORS:
        add(f"err-shape-{name}", ["-m", f"bad35_{name}.asmbin", "-n", "4", "-t", "1"])
    add("usage-h", ["-h"])
    add("err-bad-magic", ["-m", "bad_magic.asmbin"])
    add("err-empty-file", ["-m", "empty.asmbin"])

    # prompts, token lists (ids from the sampling limit on are valid inputs), context
    add("q1-empty-prompt-template", ["-m", q1, "-p", "", "-n", "12", "-t", "1", "--print-tokens"])
    add("q2-raw-prompt", ["-m", q2, "--raw", "-p", "user assistant the and of", "-n", "24", "-t", "1",
                          "--print-tokens"])
    add("q2f32-raw-think", ["-m", q2f, "--raw", "--think", "-p", "Hello! How are you today?", "-n", "24",
                            "-t", "2", "--print-tokens"])
    add("q3-long-prompt-2k", ["-m", q3, "-p", LONG_EN * 18, "-n", "16", "-t", "2", "--print-tokens"],
        timeout_scale=2)
    add("q1-tokens-csv", ["-m", q1, "--tokens", "248045,846,198,9707,0,1,2,248046,198", "-n", "20", "-t", "1",
                          "--print-tokens"])
    add("q1f32-tokens-from-limit-on", ["-m", q1f, "--tokens", "248077,248100,248319,248068,248069", "-n", "12",
                                       "-t", "1", "--print-tokens", "--dump-logits", "@DUMP@"])
    add("q2-tokens-from-limit-on", ["-m", q2, "--tokens", "8033,8100,8191,17,42", "-n", "12", "-t", "1",
                                    "--print-tokens"])
    add("q3-tokens-past-vocab", ["-m", q3, "--tokens", "9,8192,8193", "-n", "8", "-t", "1", "--print-tokens"])
    add("q3f32-n-200", ["-m", q3f, "-p", "Tell me a long story.", "-n", "200", "-t", "2", "--print-tokens"],
        timeout_scale=2)
    add("q1-n-huge-stops-at-ctx", ["-m", q1, "-c", "96", "-n", "100000", "-t", "2", "--print-tokens"])
    add("q2-prompt-exceeds-ctx", ["-m", q2, "-c", "40", "-p", LONG_EN * 4, "-n", "16", "-t", "1",
                                  "--print-tokens"])
    add("q3-c-1", ["-m", q3, "-c", "1", "-n", "8", "-t", "1", "--print-tokens"])
    add("q1f32-temp1.5-topp1-fullcdf", ["-m", q1f, "--temp", "1.5", "--topp", "1.0", "--seed", "123", "-n", "32",
                                        "-t", "2", "--print-tokens"])
    add("q3-temp-huge", ["-m", q3, "--temp", "1000000", "--topp", "0.99", "-n", "24", "-t", "1",
                         "--print-tokens"])
    add("q2-threads-default", ["-m", q2, "-p", "Hi", "-n", "4", "--print-tokens"], timeout_scale=2)
    add("q2-threads-64", ["-m", q2, "-p", "Hi", "-n", "4", "-t", "64", "--print-tokens"], timeout_scale=4)

    # chat: the recurrent state continues across turns and restarts at position 0
    add("chat-all-commands", ["-m", q1, "--chat", "-n", "8", "-t", "1", "--print-tokens"],
        stdin="/think\nhi\n/nothink\nhi\n/new\nhey\n/reset\n/clear\nok\n/exit\nnot reached\n")
    add("chat-raw", ["-m", q2, "--chat", "--raw", "-n", "8", "-t", "1", "--print-tokens"],
        stdin="one\ntwo\nthree\n")
    add("chat-think-flag", ["-m", q2f, "--chat", "--think", "-n", "10", "-t", "2", "--print-tokens"],
        stdin="why?\n/nothink\nwhy?\n")
    add("chat-context-full-reset", ["-m", q1f, "--chat", "-c", "100", "-n", "24", "-t", "1", "--print-tokens"],
        stdin="first question here\nsecond question here\nthird question\nfourth\n")
    add("chat-ctx-tiny-skip-close", ["-m", q3, "--chat", "-c", "16", "-n", "8", "-t", "1"],
        stdin="hello\nagain\n")
    add("chat-ctx-exact-unfed", ["-m", q3f, "--chat", "-c", "40", "-n", "12", "-t", "1", "--raw"],
        stdin="aaaa bbbb cccc\ndddd\neeee\n")
    add("chat-sampling", ["-m", q3, "--chat", "-n", "12", "-t", "2", "--temp", "0.9", "--seed", "5"],
        stdin="one\ntwo\n/clear\nthree\n")
    add("chat-eos-heavy-model", ["-m", q2, "--chat", "-n", "40", "-t", "1", "--print-tokens"],
        stdin="Hello\nThe capital of France\nWrite a poem\n日本語\n")
    add("chat-dump-logits-last-turn", ["-m", q1, "--chat", "-n", "4", "-t", "1", "--dump-logits", "@DUMP@"],
        stdin="a\nb\n")
    add("chat-many-turns", ["-m", q3, "--chat", "-n", "6", "-t", "1"],
        stdin="".join(f"turn {i}\n" for i in range(12)))

    # thread determinism: DeltaNet heads (q1 2, q2 3, q3 1, q4 4) and attention
    # heads are pool jobs, so -t above the head count leaves chunks unclaimed
    for shape, ma, mb in (("q1", q1, q1f), ("q2", q2f, q2), ("q3", q3, q3f)):
        kinds = [
            ("greedy", ["-m", ma, "-p", "The capital of France is", "-n", "8", "--dump-logits", "@DUMP@",
                        "--print-tokens"], None, 0),
            ("sample", ["-m", mb, "-p", "Write a short poem about the sea.", "-n", "8", "--temp", "0.8",
                        "--topp", "0.9", "--seed", "11", "--print-tokens"], None, 0),
            ("chat", ["-m", mb, "--chat", "-n", "6", "--print-tokens"],
             "Hello there\nWhat is 2+2?\n/clear\nCafé 日本語\n", 0.25),
        ]
        for kind, args, stdin, pause in kinds:
            for t in Q35_TDET_THREADS:
                add(f"tdet-{shape}-{kind}-t{t}", args + ["-t", str(t)], stdin=stdin, stdin_pause=pause,
                    group=f"{shape}-{kind}", timeout_scale=2 if t >= 8 else 1)
    for t in (1, 3, 8, 16):
        add(f"tdet-q4-greedy-t{t}", ["-m", "synth-q4-v3.asmbin", "-p", "Hi", "-n", "4", "--dump-logits", "@DUMP@",
                                     "--print-tokens", "-t", str(t)], group="q4-greedy",
            timeout_scale=2 if t >= 8 else 1)
    return cases


# ----------------------------------------------------------------------------
# Running
# ----------------------------------------------------------------------------
def enc_stdin(s):
    return None if s is None else s.encode("utf-8", "surrogateescape")


def run_paced(cmd, cwd, env, stdin, pause, timeout):
    """Like subprocess.run, but feed stdin one line at a time, sleeping
    `pause` seconds before each line. Returns a CompletedProcess."""
    import threading
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out = {}

    def reader(name, f):
        out[name] = f.read()

    def writer():
        try:
            for line in stdin.splitlines(keepends=True):
                time.sleep(pause)
                p.stdin.write(line)
                p.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                p.stdin.close()
            except OSError:
                pass
    ths = [threading.Thread(target=reader, args=("o", p.stdout)),
           threading.Thread(target=reader, args=("e", p.stderr)),
           threading.Thread(target=writer)]
    for t in ths:
        t.daemon = True
        t.start()
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        raise
    for t in ths:
        t.join()
    return subprocess.CompletedProcess(cmd, rc, out.get("o", b""), out.get("e", b""))


def run_case(case, binary, runner, models_dir, timeout):
    tmpd = tempfile.mkdtemp(prefix="e2e-")
    try:
        dump = os.path.join(tmpd, "logits.bin")
        argv = [os.fsencode(a) if a != "@DUMP@" else os.fsencode(dump) for a in case["args"]]
        cmd = shlex.split(runner) + [os.path.abspath(binary)] + argv
        stdin = enc_stdin(case["stdin"])
        env = {"LC_ALL": "C", "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        tmo = timeout * case.get("timeout_scale", 1)
        t0 = time.monotonic()
        if stdin is not None and case.get("stdin_pause"):
            p = run_paced(cmd, models_dir, env, stdin, case["stdin_pause"], tmo)
        else:
            p = subprocess.run(cmd, cwd=models_dir, input=stdin if stdin is not None else None,
                               stdin=subprocess.DEVNULL if stdin is None else None,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               timeout=tmo, env=env)
        dt = time.monotonic() - t0
        files = {}
        if "@DUMP@" in case["args"]:
            files["dump"] = open(dump, "rb").read() if os.path.exists(dump) else None
        return dict(stdout=p.stdout, stderr=p.stderr, rc=p.returncode, files=files, secs=dt)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def cmd_record(a):
    models_dir = os.path.join(a.golden, "models")
    if not os.path.isfile(os.path.join(models_dir, "models.json")):
        sys.exit(f"record: {models_dir}/models.json missing (run gen_synth_model.py --out {models_dir})")
    cdir = os.path.join(a.golden, "cases")
    shutil.rmtree(cdir, ignore_errors=True)
    os.makedirs(cdir)
    cases = build_matrix_q35() if a.matrix == "qwen35" else build_matrix()
    if a.filter:
        rx = re.compile(a.filter)
        cases = [c for c in cases if rx.search(c["name"])]
    results = {}
    t_all = time.monotonic()

    def job(c):
        return c["name"], run_case(c, a.bin, a.run, models_dir, a.timeout)

    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for name, r in ex.map(job, cases):
            results[name] = r
            print(f"  rec {name:45s} rc={r['rc']:<3d} {r['secs']:7.2f}s", file=sys.stderr)
    out_cases = []
    n_masked_total = 0
    for c in cases:
        r = results[c["name"]]
        base = os.path.join(cdir, c["name"])
        for ext, data in (("stdout", r["stdout"]), ("stderr", r["stderr"])):
            with open(f"{base}.{ext}", "wb") as f:
                f.write(data)
        files = {}
        for k, v in r["files"].items():
            if v is not None:
                with open(f"{base}.{k}", "wb") as f:
                    f.write(v)
            files[k] = None if v is None else dict(bytes=len(v), sha256=sha(v))
        _, nm = mask_timing(r["stderr"])
        n_masked_total += nm
        if r["rc"] < 0:
            print(f"WARNING: {c['name']} killed by signal {-r['rc']}", file=sys.stderr)
        oc = dict(name=c["name"], args=c["args"], stdin=c["stdin"],
                  timeout_scale=c["timeout_scale"], rc=r["rc"],
                  stdout_sha256=sha(r["stdout"]), stderr_sha256=sha(r["stderr"]),
                  files=files, timing_lines=nm, x86_secs=round(r["secs"], 3))
        for k in ("group", "stdin_pause", "slow"):
            if k in c:
                oc[k] = c[k]
        out_cases.append(oc)
    check_groups_identical(cases, results)
    man = dict(format=FORMAT, matrix=a.matrix, reference_binary=os.path.basename(a.bin),
               x86_default_threads=(x86_default_threads() if elf_machine(a.bin) == 0x3E
                                    else a64_default_threads()),
               reference_sha256=sha(open(a.bin, "rb").read()),
               models=json.load(open(os.path.join(models_dir, "models.json"))),
               n_cases=len(out_cases), cases=out_cases)
    with open(os.path.join(a.golden, MANIFEST), "w") as f:
        json.dump(man, f, indent=1)
        f.write("\n")
    print(f"record: {len(out_cases)} cases, {n_masked_total} timing lines, "
          f"{time.monotonic() - t_all:.1f}s -> {a.golden}", file=sys.stderr)


def group_key_output(r):
    """x86 output of one tdet case with the -t dependent field ignored."""
    err, _ = mask_timing(r["stderr"])
    err = DECODE_THREADS_RE.sub(rb"\1*", err)
    return (r["rc"], r["stdout"], err, tuple(sorted((k, v) for k, v in r["files"].items())))


def check_groups_identical(cases, results):
    groups = {}
    for c in cases:
        if "group" in c:
            groups.setdefault(c["group"], []).append(c["name"])
    bad = []
    for g, names in sorted(groups.items()):
        ref = group_key_output(results[names[0]])
        for n in names[1:]:
            if group_key_output(results[n]) != ref:
                bad.append(f"{n} != {names[0]}")
    if bad:
        sys.exit("record: x86 output depends on -t within a thread-determinism group:\n  " + "\n  ".join(bad))
    if groups:
        print(f"record: {len(groups)} thread-determinism groups, x86 output identical across -t "
              f"({sum(len(v) for v in groups.values())} cases)", file=sys.stderr)


def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else -1


def show(b, i):
    lo = max(0, i - 40)
    return repr(b[lo:i + 40])


def cmd_compare(a):
    global IGNORE_THREADS
    IGNORE_THREADS = a.ignore_threads
    man = load_manifest(a.golden)
    if man.get("format") != FORMAT:
        sys.exit("compare: unsupported manifest format")
    models_dir = os.path.join(a.golden, "models")
    for m in man["models"]["models"]:
        p = os.path.join(models_dir, m["file"])
        if not os.path.isfile(p) or os.path.getsize(p) != m["bytes"]:
            sys.exit(f"compare: model {p} missing or wrong size")
        if a.verify_models and sha(open(p, "rb").read()) != m["sha256"]:
            sys.exit(f"compare: model {p} sha256 mismatch")
    cases = man["cases"]
    if a.filter:
        rx = re.compile(a.filter)
        cases = [c for c in cases if rx.search(c["name"])]
    if not cases:
        sys.exit("compare: filter selected no cases")
    cdir = os.path.join(a.golden, "cases")

    def job(c):
        return c, run_case(c, a.bin, a.run, models_dir, a.timeout)

    fails = []
    n_bytes = 0
    max_secs = 0.0
    t_all = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(job, c) for c in cases]
        for fut in futs:
            try:
                c, r = fut.result()
            except subprocess.TimeoutExpired as e:
                fails.append(f"TIMEOUT: {' '.join(map(str, e.cmd))[:200]}")
                print(f"  TIMEOUT", file=sys.stderr)
                continue
            problems, nb = check_case(c, r, cdir)
            n_bytes += nb
            max_secs = max(max_secs, r["secs"])
            status = "ok  " if not problems else "FAIL"
            print(f"  {status} {c['name']:45s} rc={r['rc']:<3d} {r['secs']:7.2f}s", file=sys.stderr)
            if problems:
                fails.append(c["name"] + ":\n    " + "\n    ".join(problems))
    dt = time.monotonic() - t_all
    if fails:
        print(f"\ntest-e2e-a64: {len(fails)} of {len(cases)} cases FAILED", file=sys.stderr)
        for f in fails:
            print("  " + f, file=sys.stderr)
        sys.exit(1)
    print(f"test-e2e-a64: all {len(cases)} cases byte-identical ({n_bytes:,} golden bytes compared; "
          f"slowest case {max_secs:.2f}s; total {dt:.1f}s)")


def check_case(c, r, cdir, golden_case=None, soak_threads=None):
    """Compare one A64 run r against the golden of case c (or, for soak, the
    golden of golden_case with the decode threads field rewritten from that
    case's -t value to soak_threads). Returns (problems, golden_bytes)."""
    gc = golden_case or c
    base = os.path.join(cdir, gc["name"])
    n_bytes = 0
    g_out = open(f"{base}.stdout", "rb").read()
    g_err = open(f"{base}.stderr", "rb").read()
    # rule 2: usage text (-h / --help print it to stdout)
    g_out = usage_to_a64(g_out)
    g_err = usage_to_a64(g_err)
    # rule 1: timing mask
    gm_err, g_nm = mask_timing(g_err)
    am_err, a_nm = mask_timing(r["stderr"])
    problems = []
    # rule 3: default -t, only for cases that use the automatic -t
    if default_t(gc["args"]) and not IGNORE_THREADS:
        gm_err, n_rw, n_dec = set_decode_threads(gm_err, X86_DEFAULT_THREADS, a64_default_threads())
        if n_rw != n_dec:
            problems.append(f"default-threads rule: rewrote {n_rw} of {n_dec} decode lines")
    if soak_threads is not None:
        t_ref = int(gc["args"][gc["args"].index("-t") + 1])
        gm_err, n_rw, n_dec = set_decode_threads(gm_err, effective_threads(t_ref),
                                                 effective_threads(soak_threads))
        if n_rw != n_dec:
            problems.append(f"soak threads rewrite: rewrote {n_rw} of {n_dec} decode lines")
    if IGNORE_THREADS:
        # Cross-emulation recordings: the x86 pool cannot create threads under
        # qemu-user and always reports threads=1. The requested/effective pool
        # size is still checked by cpus_test and by the tdet groups.
        gm_err = DECODE_THREADS_RE.sub(rb"\1*", gm_err)
        am_err = DECODE_THREADS_RE.sub(rb"\1*", am_err)
    if r["rc"] != gc["rc"]:
        problems.append(f"exit code {r['rc']} != {gc['rc']}")
    for what, g, x in (("stdout", g_out, r["stdout"]), ("stderr", gm_err, am_err)):
        n_bytes += len(g)
        i = first_diff(g, x)
        if i >= 0:
            problems.append(f"{what} differs at byte {i} (golden {len(g)} B, a64 {len(x)} B)\n"
                            f"      golden: {show(g, i)}\n      a64   : {show(x, i)}")
    if g_nm != a_nm or g_nm != gc["timing_lines"]:
        problems.append(f"timing lines masked: golden {g_nm}, a64 {a_nm}, manifest {gc['timing_lines']}")
    for k, meta in gc["files"].items():
        got = r["files"].get(k)
        if meta is None:
            if got is not None:
                problems.append(f"{k}: a64 wrote a file, x86 did not")
            continue
        g = open(f"{base}.{k}", "rb").read()
        n_bytes += len(g)
        if got is None:
            problems.append(f"{k}: a64 wrote no file")
        elif got != g:
            problems.append(f"{k} differs at byte {first_diff(g, got)} ({len(g)} vs {len(got)} B)")
    return problems, n_bytes


def cmd_soak(a):
    import itertools
    import random
    man = load_manifest(a.golden)
    if man.get("format") != FORMAT:
        sys.exit("soak: unsupported manifest format")
    models_dir = os.path.join(a.golden, "models")
    cdir = os.path.join(a.golden, "cases")
    groups = {}
    for c in man["cases"]:
        if "group" in c and passes_t(c["args"]):
            groups.setdefault(c["group"], []).append(c)
    if a.filter:
        rx = re.compile(a.filter)
        groups = {g: v for g, v in groups.items() if rx.search(g)}
    if not groups:
        sys.exit("soak: no thread-determinism groups selected (re-record the goldens with this e2e.py?)")
    # reference golden per group: its -t 1 case
    refs = {}
    for g, cs in groups.items():
        r1 = [c for c in cs if c["args"][c["args"].index("-t") + 1] == "1"]
        refs[g] = r1[0] if r1 else cs[0]
    threads = [int(t) for t in a.threads.replace(",", " ").split()]
    rng = random.Random(a.seed)
    plan = [(g, t) for g in sorted(refs) for t in threads]

    def runs():
        while True:
            rng.shuffle(plan)
            for item in plan:
                yield item

    deadline = time.monotonic() + a.seconds
    t0 = time.monotonic()
    n_ok = 0
    per_t = {}
    fails = []
    lock = __import__("threading").Lock()
    gen = runs()

    def worker():
        nonlocal n_ok
        while time.monotonic() < deadline and not fails:
            with lock:
                g, t = next(gen)
            ref = refs[g]
            args = list(ref["args"])
            args[args.index("-t") + 1] = str(t)
            c = dict(ref, args=args, name=f"soak:{g}:t{t}")
            try:
                r = run_case(c, a.bin, a.run, models_dir, a.timeout)
            except subprocess.TimeoutExpired:
                with lock:
                    fails.append(f"{c['name']}: TIMEOUT")
                return
            problems, _ = check_case(c, r, cdir, golden_case=ref, soak_threads=t)
            with lock:
                if problems:
                    fails.append(f"{c['name']} ({shlex.join(args)[:160]}):\n    " + "\n    ".join(problems))
                else:
                    n_ok += 1
                    per_t[t] = per_t.get(t, 0) + 1
    ths = [__import__("threading").Thread(target=worker) for _ in range(a.jobs)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    dt = time.monotonic() - t0
    summary = " ".join(f"t{t}:{per_t[t]}" for t in sorted(per_t))
    if fails:
        print(f"soak-a64: FAILED after {n_ok} good runs, {dt:.1f}s", file=sys.stderr)
        for f in fails:
            print("  " + f, file=sys.stderr)
        sys.exit(1)
    print(f"soak-a64: OK {n_ok} runs byte-identical in {dt:.1f}s over {len(refs)} groups [{summary}]")


def cmd_list(a):
    if a.matrix:
        for c in build_matrix() + build_matrix_q35():
            print(c["name"])
        return
    man = load_manifest(a.golden)
    for c in man["cases"]:
        print(f"{c['name']:45s} rc={c['rc']:<3d} {shlex.join(c['args'])[:100]}")


def main():
    ap = argparse.ArgumentParser(description="asm-llm end-to-end x86 vs AArch64 comparison")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("record", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--bin", required=True, help="binary under test (x86 for record, A64 for compare)")
        p.add_argument("--run", default="", help="runner prefix, e.g. 'qemu-aarch64 -cpu max'")
        p.add_argument("--golden", default="build/golden-e2e")
        p.add_argument("--filter", default="", help="regex on case names (subset)")
        p.add_argument("--jobs", "-j", type=int, default=1 if name == "record" else (os.cpu_count() or 1))
        p.add_argument("--timeout", type=float, default=40.0, help="seconds per invocation (x timeout_scale)")
        if name == "compare":
            p.add_argument("--verify-models", action="store_true", help="also check model sha256")
            p.add_argument("--ignore-threads", action="store_true",
                           help="ignore the threads= field in decode statistics (goldens recorded "
                                "under qemu-user, where the x86 pool reports 1)")
        else:
            p.add_argument("--matrix", choices=["qwen3", "qwen35"], default="qwen3",
                           help="qwen35: the .asmbin v3 fixtures (reference: the x86 Qwen3.5 build)")
    p = sub.add_parser("soak")
    p.add_argument("--bin", required=True)
    p.add_argument("--run", default="")
    p.add_argument("--golden", default="build/golden-e2e")
    p.add_argument("--filter", default="", help="regex on group names (e.g. 's1-|chat')")
    p.add_argument("--threads", default="1 2 3 4 5 6 7 8 12 16 17 18",
                   help="space/comma separated -t values to cycle through")
    p.add_argument("--seconds", type=float, default=30.0, help="stop starting runs after this")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--jobs", "-j", type=int, default=1)
    p.add_argument("--timeout", type=float, default=40.0)
    p = sub.add_parser("list")
    p.add_argument("--golden", default="build/golden-e2e")
    p.add_argument("--matrix", action="store_true", help="list the built-in matrix instead")
    a = ap.parse_args()
    {"record": cmd_record, "compare": cmd_compare, "soak": cmd_soak, "list": cmd_list}[a.cmd](a)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""One copy of the weights, whatever the kernel (loader.s).

  rss_test.py --bin build/a64/rt/asm-llm --model build/golden-rss/synth-rss-v2.asmbin
              [--run "qemu-aarch64 -cpu max"]

The loader writes every matrix straight into the layout of its kernel, so
the interleaved kernels (il16sdot / il8mmla, q4il for a model with Q4 layers:
--q4) and the NUMA placement (--numa-interleave=1) need no second copy of
anything, the embedding included. The test starts the engine as a worker,
waits for READY (model loaded), reads VmRSS and VmHWM from
/proc/<pid>/status and requires, for every kernel and with the NUMA
placement on and off:
  - idle RSS within 5% of the file size (+ 2 MiB) of the plain kernel's
    (the interleaved Q4_K layout is 2.8% larger than the file's matrices);
  - peak RSS at most the idle RSS plus the loader's 8 MiB scratch buffer
    (+ 2 MiB): nothing was resident twice on the way;
  - idle RSS of the plain kernel not above the file size plus 64 MiB (arena,
    and under qemu-user the emulator itself);
  - stdout and stderr (timing and kernel name masked) of a single-shot run
    equal to the plain kernel's.
Every Q8 and Q4 kernel reads prompts in chunks, so the weights rule is
checked with prompt chunks off (--no-batch-prompt). With them on (the
default), each kernel's idle RSS may exceed that by at most the buffers of
the extra prompt-chunk sequences: (TFB_PF_MAX - 1) arenas without a KV
cache, sized from the model header, each rounded up to a 2 MiB huge page.
The model (gen_synth_model.py --shapes rss) has large layers next to its
embedding. Under qemu-user the counts are those of the qemu process.
python3 stdlib only.
"""

import argparse
import os
import re
import shlex
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e  # noqa: E402



def status_kb(pid):
    d = {}
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            k, _, v = line.partition(":")
            if k in ("VmRSS", "VmHWM"):
                d[k] = int(v.split()[0]) * 1024
    return d


def idle_rss(run, binary, model, extra):
    cmd = run + [binary, "-m", model, "--worker", "-t", "1"] + extra
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        hdr = p.stdout.read(8)
        if len(hdr) != 8 or hdr[5] != 0x81:
            raise RuntimeError(f"{extra}: no READY frame ({hdr!r}) {p.stderr.read()!r}")
        p.stdout.read(struct.unpack("<I", hdr[:4])[0])
        return status_kb(p.pid)
    finally:
        p.stdin.close()
        p.wait(timeout=120)


def tfb_pf_max():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "constants.inc")
    with open(path) as f:
        return int(re.search(r"^\.equ TFB_PF_MAX,\s*(\d+)", f.read(), re.M).group(1))


def chunk_bytes(model, ctx=2048):
    """Bytes of one prompt-chunk arena (ctx_alloc_arena without the KV cache,
    rounded up to 2 MiB), for a Qwen3 v1 / v2 model."""
    with open(model, "rb") as f:
        h = f.read(40)
    dim, hidden, _, heads, kv_heads, head_dim, vocab, max_seq = struct.unpack_from("<8I", h, 8)
    seq = min(ctx, max_seq)
    q, kv = heads * head_dim, kv_heads * head_dim
    a64 = lambda n: (n + 63) & ~63  # noqa: E731
    bufs = [dim * 4, dim * 4, (q + 2 * kv) * 4, q * 4, heads * seq * 4, hidden * 4, hidden * 4,
            vocab * 4, vocab * 4, max(hidden, q), max(hidden, q) // 8, head_dim * 4, head_dim * 2,
            head_dim * 2, 8192 * 4, 8192 * 4, 1024]
    return (sum(a64(b) for b in bufs) + (2 << 20) - 1) & ~((2 << 20) - 1)


def single(run, binary, model, extra):
    cmd = run + [binary, "-m", model, "-p", "hello", "-n", "8", "-t", "2"] + extra
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
    return p.returncode, p.stdout, e2e.mask_timing(p.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--q4", action="store_true",
                    help="the model has Q4 layers: test the Q4 kernels' copies (q4il, NUMA copy for q4r1)")
    a = ap.parse_args()
    run = shlex.split(a.run)
    fsize = os.path.getsize(a.model)
    print(f"INFO  model {fsize / 1e6:.1f} MB")
    fails = []

    def check(desc, ok):
        print(f"{'PASS' if ok else 'FAIL'}  {desc}")
        if not ok:
            fails.append(desc)

    have_i8mm = True
    if not run:
        try:
            have_i8mm = " i8mm" in open("/proc/cpuinfo").read()
        except OSError:
            pass
    off = ["--no-batch-prompt"]
    copy_cases = [["--kernel", "r2pf512", "--numa-interleave=1"] + off, ["--kernel", "r1legacy", "--numa-interleave=1"] + off,
                  ["--kernel", "il16sdot", "--numa-interleave=0"] + off, ["--kernel", "il16sdot", "--numa-interleave=1"] + off]
    if have_i8mm:
        copy_cases.append(["--kernel", "il8mmla", "--numa-interleave=0"] + off)
    else:
        print("SKIP  il8mmla (CPU without i8mm)")
    nocopy = ["--kernel", "r2pf512", "--numa-interleave=0"] + off
    if a.q4:
        # every layer matrix is Q4: its copies follow the Q4 kernel
        copy_cases = [["--q4-kernel", "q4r1", "--numa-interleave=1"] + off, ["--q4-kernel", "q4il", "--numa-interleave=0"] + off,
                      ["--q4-kernel", "q4il", "--numa-interleave=1"] + off,
                      ["--q4-kernel", "q4il", "--kernel", "r2pf512", "--numa-interleave=0"] + off]
        nocopy = ["--kernel", "r2pf512", "--q4-kernel", "q4r1", "--numa-interleave=0"] + off
    scratch = 8 << 20
    plain = idle_rss(run, a.bin, a.model, nocopy)
    check(f"{' '.join(nocopy)}: idle RSS {plain['VmRSS'] / 1e6:.1f} MB, peak {plain['VmHWM'] / 1e6:.1f} MB "
          f"(file {fsize / 1e6:.1f} MB)",
          plain["VmRSS"] <= fsize + (64 << 20) and plain["VmHWM"] - plain["VmRSS"] <= scratch + (2 << 20))
    for extra in [None] + copy_cases:
        if extra is None:  # the plain kernel itself: only its prompt-chunk check
            extra, r = nocopy, plain
        else:
            r = idle_rss(run, a.bin, a.model, extra)
            tag = " ".join(extra)
            check(f"{tag}: idle RSS {r['VmRSS'] / 1e6:.1f} MB against {plain['VmRSS'] / 1e6:.1f} MB",
                  abs(r["VmRSS"] - plain["VmRSS"]) <= 0.05 * fsize + (2 << 20))
            check(f"{tag}: peak RSS {r['VmHWM'] / 1e6:.1f} MB", r["VmHWM"] - r["VmRSS"] <= scratch + (2 << 20))
        if "--no-batch-prompt" in extra:
            # the same kernel with prompt chunks: their buffers on top, no more
            on = [e for e in extra if e != "--no-batch-prompt"]
            c = idle_rss(run, a.bin, a.model, on)
            bound = (tfb_pf_max() - 1) * chunk_bytes(a.model)
            check(f"{' '.join(on)} (prompt chunks): idle RSS {c['VmRSS'] / 1e6:.1f} MB against "
                  f"{r['VmRSS'] / 1e6:.1f} MB + chunk buffers <= {bound / 1e6:.1f} MB",
                  c["VmRSS"] - r["VmRSS"] <= bound)
            check(f"{' '.join(on)} (prompt chunks): peak RSS {c['VmHWM'] / 1e6:.1f} MB",
                  c["VmHWM"] - c["VmRSS"] <= scratch + (2 << 20))

    def masked(r):
        return r[0], r[1], re.sub(rb", (kernel|q4)=[a-z0-9]+", b"", r[2][0]), r[2][1]

    ref = masked(single(run, a.bin, a.model, nocopy))
    out_cases = copy_cases + [[e for e in c if e != "--no-batch-prompt"] for c in [nocopy] + copy_cases
                              if "--no-batch-prompt" in c]
    for extra in out_cases:
        if a.q4 and "--no-batch-prompt" not in extra:
            # prompt chunks on a Q4_K model run q4kb (one activation scale per 256 values), which
            # rounds differently from one vector at a time; this compares the kernels, not q4kb
            extra = extra + ["--no-q4k-batch"]
        r = masked(single(run, a.bin, a.model, extra))
        check(f"{' '.join(extra)}: same output as the plain kernel (rc {r[0]})", r[0] == 0 and r == ref)
    print(f"rss_test: {len(fails)} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

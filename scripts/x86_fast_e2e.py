#!/usr/bin/env python3
"""x86 fast mode (--fast) against recordings of the ARM fast build, byte for byte.

The recordings are e2e.py's (aarch64/tests/e2e.py record) made with the ARM
fast build (A64_EXACT=0, under qemu-aarch64 on an x86 host or natively):
    e2e.py record --bin build/a64/fast/asm-llm --run "qemu-aarch64 -cpu max" \\
        --golden DIR --filter '^(?!usage-|err-)(?!.*q4)'
(usage and argument errors print the engine's own banner, and Q4 matrices
keep the exact arithmetic on x86, where the ARM fast build has its Q4-A5
kernels, so those cases are left out). Every case is run with the x86 binary
and "--fast" before its arguments, and compared under e2e.py compare's rules,
except that the ARM fast build's ", kernel=<name>" suffix is removed from the
recorded decode lines instead of the banner rule. stdout, exit code, every
--dump-logits file and the masked stderr must be byte-identical.
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aarch64", "tests"))
import e2e  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/asm-llm")
    ap.add_argument("--golden", required=True)
    ap.add_argument("--filter", default="")
    ap.add_argument("--flag", default="--fast", help="argument put before every case's own")
    ap.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--timeout", type=float, default=120.0)
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.golden, e2e.MANIFEST)))
    # The recordings are the ARM fast build's and the runs are x86's, the reverse of e2e.py
    # compare: rewrite a recorded automatic -t (the ARM default, made on this host by
    # test-fast-e2e-x86) to the x86 engine's, which is one less on a host with SMT siblings.
    e2e.X86_DEFAULT_THREADS = e2e.a64_default_threads()
    x86_t = e2e.x86_default_threads()
    e2e.a64_default_threads = lambda *_a, **_k: x86_t
    e2e.usage_to_a64 = lambda g: e2e.strip_kernel_suffix(g)[0]
    cases = man["cases"]
    if a.filter:
        rx = re.compile(a.filter)
        cases = [c for c in cases if rx.search(c["name"])]
    if not cases:
        sys.exit("x86_fast_e2e: no cases")
    models_dir = os.path.join(a.golden, "models")
    cdir = os.path.join(a.golden, "cases")

    def job(c):
        run = dict(c, args=[a.flag] + c["args"])
        return c, e2e.run_case(run, a.bin, "", models_dir, a.timeout)

    fails, n_bytes, t0 = [], 0, time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for fut in [ex.submit(job, c) for c in cases]:
            try:
                c, r = fut.result()
            except subprocess.TimeoutExpired as e:
                fails.append(f"TIMEOUT: {' '.join(map(str, e.cmd))[:200]}")
                continue
            problems, nb = e2e.check_case(c, r, cdir)
            n_bytes += nb
            print(f"  {'ok  ' if not problems else 'FAIL'} {c['name']:45s} rc={r['rc']:<3d} {r['secs']:7.2f}s",
                  file=sys.stderr)
            if problems:
                fails.append(c["name"] + ":\n    " + "\n    ".join(problems))
    if fails:
        print(f"\nx86_fast_e2e: {len(fails)} of {len(cases)} cases FAILED", file=sys.stderr)
        for f in fails:
            print("  " + f, file=sys.stderr)
        return 1
    print(f"x86_fast_e2e: all {len(cases)} cases byte-identical with the ARM fast build "
          f"({n_bytes:,} recorded bytes; {time.monotonic() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

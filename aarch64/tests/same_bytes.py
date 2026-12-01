#!/usr/bin/env python3
"""same_bytes.py -- run every e2e.py case (build/golden-e2e MANIFEST: all
shapes, thread counts 1..64, chat sessions, --dump-logits) on two A64 engine
builds and require identical stdout, stderr (statistics timings masked as in
e2e.py), dump files and exit codes. For builds of one arithmetic family that
differ only in memory layout / walk (e.g. the repacked interleaved build vs
the V19 build), or only in the instructions that compute the same integers
(the A64_PORTABLE build of a variant vs its sdot build; --run-b runs the
second build under another CPU model). Python 3 stdlib only.
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--run-b", default=None, help="run --b with this command (default: --run)")
    ap.add_argument("--golden", default="build/golden-e2e")
    ap.add_argument("--filter", default="")
    ap.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--timeout", type=float, default=60.0)
    a = ap.parse_args()
    man = e2e.load_manifest(a.golden)
    models_dir = os.path.join(a.golden, "models")
    cases = e2e.kernel_suite_cases(man["cases"])
    if a.filter:
        rx = re.compile(a.filter)
        cases = [c for c in cases if rx.search(c["name"])]
    if not cases:
        sys.exit("same_bytes: no cases")

    def job(c):
        ra = e2e.run_case(c, a.a, a.run, models_dir, a.timeout)
        rb = e2e.run_case(c, a.b, a.run if a.run_b is None else a.run_b, models_dir, a.timeout)
        bad = []
        if ra["rc"] != rb["rc"]:
            bad.append(f"rc {ra['rc']} != {rb['rc']}")
        if ra["stdout"] != rb["stdout"]:
            bad.append(f"stdout differs at byte {e2e.first_diff(ra['stdout'], rb['stdout'])}")
        ea, eb = e2e.mask_timing(ra["stderr"])[0], e2e.mask_timing(rb["stderr"])[0]
        if ea != eb:
            bad.append(f"stderr differs at byte {e2e.first_diff(ea, eb)}")
        if ra["files"] != rb["files"]:
            bad.append("dump files differ")
        return c, bad

    fails, numeric = [], 0
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for fut in [ex.submit(job, c) for c in cases]:
            try:
                c, bad = fut.result()
            except subprocess.TimeoutExpired as e:
                fails.append(f"TIMEOUT {e.cmd}")
                continue
            numeric += c["timing_lines"] > 0
            if bad:
                fails.append(c["name"] + ": " + "; ".join(bad))
    print(f"same_bytes: {len(cases) - len(fails)} of {len(cases)} cases identical "
          f"({numeric} ran the model) between {a.a} and {a.b}")
    for f in fails:
        print("  FAIL " + f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

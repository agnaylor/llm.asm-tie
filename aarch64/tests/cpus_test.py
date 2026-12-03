#!/usr/bin/env python3
"""Usable-CPU count, spin budget choice and default -t of the AArch64 engine.

  cpus_test.py --probe build/a64/cpus_probe --probe-fixed build/a64/cpus_probe-fixed
               --bin build/a64/asm-llm --model <synth .asmbin> [--run "qemu-aarch64 -cpu max"]

Fake cgroup trees are written to a temporary directory and passed with -g
(cpus_probe) / --cgroup-root (asm-llm):
  - quota parsing: v2 "max", v2 whole and fractional quotas (ceil), v2
    malformed, v1 quota/period, v1 -1, both v1 and v2 (smaller wins), missing
    files, a quota of 0 / period of 0 (no limit);
  - the /proc/self/cgroup walk (-P / --proc-cgroup): v2 and v1 ("cpu" and
    "cpu,cpuacct") paths, a limit on the leaf, on a parent only, the smallest
    over several levels, missing directories, a missing or malformed proc
    file;
  - usable = min(affinity, quota); -c (--cpus) replaces it;
  - spin budgets: 500 us when threads <= usable, 50 us otherwise; a build with
    A64_SPIN_US / A64_JOIN_SPIN_US given keeps them fixed;
  - default = usable, at most 32, one less (at least 1) when the quota sets usable; asm-llm without -t or with -t 0 prints threads=<default> on its
    decode statistics line; with -t N > 0 the pool size (N clamped to [1, 64]),
    whatever the quota; stdout is the same as with an explicit -t.
python3 stdlib only. Exit 0 if every check passes.
"""

import argparse
import os
import re
import shlex
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e  # noqa: E402  (cgroup_cpu_limit: the harness copy of the rule)

FIT_US, OVER_US = 500, 50
FIXED_SPIN, FIXED_JOIN = 123, 77      # Makefile: cpus_probe-fixed defsyms

fails = 0
checks = 0


def check(cond, what):
    global fails, checks
    checks += 1
    if not cond:
        fails += 1
        print("FAIL:", what)


def write_tree(root, v2=None, v1=None):
    os.makedirs(root, exist_ok=True)
    if v2 is not None:
        with open(os.path.join(root, "cpu.max"), "w") as f:
            f.write(v2)
    if v1 is not None:
        os.makedirs(os.path.join(root, "cpu"), exist_ok=True)
        q, p = v1
        if q is not None:
            with open(os.path.join(root, "cpu", "cpu.cfs_quota_us"), "w") as f:
                f.write(q)
        if p is not None:
            with open(os.path.join(root, "cpu", "cpu.cfs_period_us"), "w") as f:
                f.write(p)
    return root


def probe(run, binary, *args):
    out = subprocess.run(run + [binary] + [str(a) for a in args], capture_output=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError("%s %s: exit %d %r" % (binary, args, out.returncode, out.stderr))
    return {k.decode(): int(v) for k, v in re.findall(rb"([a-z_]+)=([0-9]+)", out.stdout)}, out.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--probe-fixed", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    run = shlex.split(a.run)

    with tempfile.TemporaryDirectory(prefix="cpus_test.") as tmp:
        return run_checks(a, run, tmp)


def run_checks(a, run, tmp):
    aff = len(os.sched_getaffinity(0))

    # (name, v2 text, v1 (quota, period) or None, expected cgroup limit; 0 = none)
    cases = [
        ("missing", None, None, 0),
        ("v2-max", "max 100000\n", None, 0),
        ("v2-whole", "200000 100000\n", None, 2),
        ("v2-one", "100000 100000\n", None, 1),
        ("v2-frac", "150000 100000\n", None, 2),
        ("v2-small", "1000 100000\n", None, 1),
        ("v2-big", "6400000 100000\n", None, 64),
        ("v2-frac-big", "1250000 100000\n", None, 13),
        ("v2-period", "50000 25000\n", None, 2),
        ("v2-garbage", "x 100000\n", None, 0),
        ("v2-nospace", "150000\n", None, 0),
        ("v2-zero-quota", "0 100000\n", None, 0),
        ("v2-zero-period", "100000 0\n", None, 0),
        ("v2-empty", "", None, 0),
        ("v1-unlimited", None, ("-1\n", "100000\n"), 0),
        ("v1-whole", None, ("300000\n", "100000\n"), 3),
        ("v1-frac", None, ("250000\n", "100000\n"), 3),
        ("v1-no-period", None, ("300000\n", None), 0),
        ("v1-no-quota", None, (None, "100000\n"), 0),
        ("v1-zero-period", None, ("300000\n", "0\n"), 0),
        ("both-v1-smaller", "400000 100000\n", ("100000\n", "100000\n"), 1),
        ("both-v2-smaller", "150000 100000\n", ("900000\n", "100000\n"), 2),
        ("v2-max-v1", "max 100000\n", ("200000\n", "100000\n"), 2),
    ]
    for name, v2, v1, want in cases:
        root = write_tree(os.path.join(tmp, name), v2, v1)
        lim = e2e.cgroup_cpu_limit(root)
        check((lim or 0) == want, "%s: harness limit %r, want %d" % (name, lim, want))
        r, raw = probe(run, a.probe, "-g", root, "-t", 1)
        check(r["cgroup"] == want, "%s: cgroup=%d want %d (%r)" % (name, r["cgroup"], want, raw))
        check(r["affinity"] == aff, "%s: affinity=%d want %d" % (name, r["affinity"], aff))
        usable = min(aff, want) if want else aff
        check(r["usable"] == usable, "%s: usable=%d want %d" % (name, r["usable"], usable))
        check(r["default"] == e2e.auto_threads(usable, bool(want and want < aff)), "%s: default=%d" % (name, r["default"]))
        check(r["usable"] == e2e.a64_usable_cpus(root), "%s: harness usable differs" % name)
    # /proc/self/cgroup path walk: (name, files {relpath: text}, proc text or
    # None = no proc file, expected limit)
    walk = [
        ("w-v2-leaf", {"a/b/cpu.max": "300000 100000\n"}, "0::/a/b\n", 3),
        ("w-v2-parent-only", {"a/cpu.max": "200000 100000\n", "a/b/cpu.max": "max 100000\n"},
         "0::/a/b\n", 2),
        ("w-v2-deep-min", {"a/cpu.max": "500000 100000\n", "a/b/cpu.max": "250000 100000\n",
                           "a/b/c/d/cpu.max": "400000 100000\n"}, "0::/a/b/c/d\n", 3),
        ("w-v2-root-and-leaf", {"cpu.max": "100000 100000\n", "a/cpu.max": "400000 100000\n"},
         "0::/a\n", 1),
        ("w-v2-missing-dirs", {"cpu.max": "max 100000\n"}, "0::/no/such/dir\n", 0),
        ("w-v2-unrelated", {"x/cpu.max": "100000 100000\n"}, "0::/a/b\n", 0),
        ("w-v1-cpu", {"cpu/s/t/cpu.cfs_quota_us": "200000\n", "cpu/s/t/cpu.cfs_period_us": "100000\n"},
         "5:cpuacct:/q\n4:cpu:/s/t\n0::/\n", 2),
        ("w-v1-cpu-cpuacct-parent", {"cpu,cpuacct/s/cpu.cfs_quota_us": "150000\n",
                                     "cpu,cpuacct/s/cpu.cfs_period_us": "100000\n",
                                     "cpu,cpuacct/s/t/cpu.cfs_quota_us": "-1\n",
                                     "cpu,cpuacct/s/t/cpu.cfs_period_us": "100000\n"},
         "12:pids:/s/t\n3:cpu,cpuacct:/s/t\n", 2),
        ("w-v1-cpuacct-only", {"cpu/s/cpu.cfs_quota_us": "100000\n", "cpu/s/cpu.cfs_period_us": "100000\n"},
         "3:cpuacct:/s\n", 0),
        ("w-v1-no-period", {"cpu/s/cpu.cfs_quota_us": "100000\n"}, "4:cpu:/s\n", 0),
        ("w-v1-and-v2", {"cpu/s/cpu.cfs_quota_us": "400000\n", "cpu/s/cpu.cfs_period_us": "100000\n",
                         "u/cpu.max": "300000 100000\n"}, "4:cpu,cpuacct:/s\n0::/u\n", 3),
        ("w-no-proc", {"a/cpu.max": "100000 100000\n"}, None, 0),
        ("w-proc-garbage", {"a/cpu.max": "100000 100000\n"}, "nonsense\n0:a\n1::rel/a\n", 0),
        ("w-proc-no-newline", {"a/cpu.max": "100000 100000\n"}, "0::/a", 1),
        ("w-first-v2-wins", {"a/cpu.max": "100000 100000\n", "b/cpu.max": "300000 100000\n"},
         "0::/b\n0::/a\n", 3),
        ("w-trailing-slash", {"a/cpu.max": "200000 100000\n"}, "0::/a/b/\n", 2),
    ]
    for name, files, proc_text, want in walk:
        root = os.path.join(tmp, name)
        os.makedirs(root, exist_ok=True)
        for rel, text in files.items():
            os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
            with open(os.path.join(root, rel), "w") as f:
                f.write(text)
        proc = os.path.join(tmp, name + ".proc")
        if proc_text is not None:
            with open(proc, "w") as f:
                f.write(proc_text)
        lim = e2e.cgroup_cpu_limit(root, proc)
        check((lim or 0) == want, "%s: harness limit %r, want %d" % (name, lim, want))
        r, raw = probe(run, a.probe, "-g", root, "-P", proc, "-t", 1)
        check(r["cgroup"] == want, "%s: cgroup=%d want %d (%r)" % (name, r["cgroup"], want, raw))
        usable = min(aff, want) if want else aff
        check(r["usable"] == usable, "%s: usable=%d want %d" % (name, r["usable"], usable))
        check(r["usable"] == e2e.a64_usable_cpus(root, proc), "%s: harness usable differs" % name)
    # this process's real /proc/self/cgroup under a fake root: whatever the
    # walk finds there must agree with the harness
    r, _ = probe(run, a.probe, "-g", os.path.join(tmp, "w-v2-leaf"), "-t", 1)
    check(r["cgroup"] == (e2e.cgroup_cpu_limit(os.path.join(tmp, "w-v2-leaf")) or 0),
          "real /proc/self/cgroup under a fake root")

    # unreadable root (a path that is a file)
    r, _ = probe(run, a.probe, "-g", os.path.join(tmp, "missing", "nope"), "-t", 1)
    check(r["cgroup"] == 0 and r["usable"] == aff, "nonexistent root")

    # --cpus override and the spin choice: threads <= usable -> 500, else 50
    for cpus, t in [(1, 1), (1, 2), (4, 3), (4, 4), (4, 5), (8, 16), (64, 64), (8, 64), (100, 64)]:
        r, raw = probe(run, a.probe, "-c", cpus, "-t", t)
        check(r["usable"] == cpus, "-c %d: usable=%d" % (cpus, r["usable"]))
        check(r["default"] == min(32, max(1, cpus)), "-c %d: default=%d" % (cpus, r["default"]))
        check(r["threads"] == t, "-c %d -t %d: threads=%d" % (cpus, t, r["threads"]))
        want = FIT_US if t <= cpus else OVER_US
        check(r["spin_us"] == want and r["join_us"] == want,
              "-c %d -t %d: spin %d/%d want %d (%r)" % (cpus, t, r["spin_us"], r["join_us"], want, raw))
    # tp_init clamps first: -t 200 is 64 threads, compared against usable
    r, _ = probe(run, a.probe, "-c", 64, "-t", 200)
    check(r["threads"] == 64 and r["spin_us"] == FIT_US, "-t 200 clamps to 64 before the choice")
    # quota drives the choice too: 1.5 CPUs -> 2 usable (if the host has 2+)
    root = os.path.join(tmp, "v2-frac")
    r, _ = probe(run, a.probe, "-g", root, "-t", 3)
    check(r["spin_us"] == OVER_US, "quota 1.5, 3 threads: spin %d" % r["spin_us"])
    r, _ = probe(run, a.probe, "-g", root, "-t", 1)
    check(r["spin_us"] == FIT_US, "quota 1.5, 1 thread: spin %d" % r["spin_us"])
    # default thread count -> always fits
    r, _ = probe(run, a.probe, "-c", 3)
    check(r["threads"] == 3 and r["spin_us"] == FIT_US, "default -t with -c 3: %r" % r)
    r, _ = probe(run, a.probe, "-c", 3, "-t", 0)
    check(r["threads"] == 3 and r["spin_us"] == FIT_US, "tp_init(0) with -c 3: %r" % r)

    # explicit build-time budgets stay fixed
    for cpus, t in [(1, 8), (8, 1), (8, 8)]:
        r, _ = probe(run, a.probe_fixed, "-c", cpus, "-t", t)
        check(r["spin_us"] == FIXED_SPIN and r["join_us"] == FIXED_JOIN,
              "fixed build -c %d -t %d: %d/%d" % (cpus, t, r["spin_us"], r["join_us"]))

    # asm-llm: default -t from the quota / --cpus, decode line threads=<T>
    def llm(*args):
        cmd = run + [a.bin, "-m", a.model, "-n", "6", "-p", "hello"] + [str(x) for x in args]
        p = subprocess.run(cmd, capture_output=True, timeout=300)
        check(p.returncode == 0, "asm-llm %s: exit %d" % (args, p.returncode))
        m = re.search(rb"threads=([0-9]+)", p.stderr)
        return p.stdout, int(m.group(1)) if m else None

    ref_out, t = llm("-t", "1")
    check(t == 1, "asm-llm -t 1: threads=%r" % t)
    def dflt(u, quota=False):
        return e2e.auto_threads(u, quota)
    for args, want in [
        (["--cgroup-root", os.path.join(tmp, "v2-one")], 1),
        (["--cgroup-root", os.path.join(tmp, "v1-unlimited")], dflt(aff)),
        (["--cgroup-root", os.path.join(tmp, "missing")], dflt(aff)),
        (["--cgroup-root", os.path.join(tmp, "w-v2-parent-only"),
          "--proc-cgroup", os.path.join(tmp, "w-v2-parent-only.proc")], dflt(min(2, aff), 2 < aff)),
        (["--cgroup-root", os.path.join(tmp, "w-v1-cpu"),
          "--proc-cgroup", os.path.join(tmp, "w-v1-cpu.proc")], dflt(min(2, aff), 2 < aff)),
        (["--cgroup-root", os.path.join(tmp, "v2-one"),
          "--proc-cgroup", os.path.join(tmp, "absent.proc")], 1),
        (["--cpus", "1"], 1),
        (["--cpus", "3"], 3),
        (["--cpus", "33"], 32),
        (["--cpus", "100"], 32),
        (["--cpus", "5", "-t", "2"], 2),
        (["--cpus", "5", "-t", "0"], 5),
        (["-t", "100"], 64),
        (["-t", "7", "--cgroup-root", os.path.join(tmp, "v2-one")], 7),
        (["-t", "0"], e2e.a64_default_threads()),
        ([], e2e.a64_default_threads()),
    ]:
        out, t = llm(*args)
        check(t == want, "asm-llm %s: threads=%r want %d" % (args, t, want))
        check(out == ref_out, "asm-llm %s: stdout differs from -t 1" % (args,))

    print("cpus_test: %d checks, %d failed" % (checks, fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

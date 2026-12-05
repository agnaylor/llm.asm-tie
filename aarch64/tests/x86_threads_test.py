#!/usr/bin/env python3
"""Default thread count of the x86 engine (x86_64 host).

  x86_threads_test.py --bin build/asm-llm --model <synth .asmbin> [--run "..."]

Without -t (or with -t 0) the x86 engine runs one thread per usable CPU,
min(64, U), with U = CPUs in the affinity mask capped by the cgroup CPU quota
(shared/threads.asm, tp_init, tp_auto_threads); the decode statistics line
reports the pool size as threads=<T>. Checked against the harness copy of
the rule (e2e.cgroup_cpu_limit, e2e.x86_default_threads) with fake cgroup
trees and /proc/self/cgroup files (--cgroup-root, --proc-cgroup), --cpus
(replaces U), and taskset (when available and the host has more than one
CPU). With -t N > 0 the pool has N threads (clamped to [1, 64]) whatever the
quota or mask. Either way, a count equal to every CPU of the mask on several
L3 domains without SMT leaves one core per domain free (e2e.x86_pool_threads).
stdout is the same in every run.

Thread placement (tp_plan): over fake topologies (--sysfs-cpu, with
--placement-test printing the plan for CPUs 0..n-1) the pool's CPUs go
round-robin over the L3 domains, first hardware threads of cores before
siblings, and nothing is pinned with one L3 domain and no SMT, with as many
threads as CPUs (but on several L3 domains without SMT, where the pool has
one thread per CPU less one per domain, pinned), or when the topology files
are missing; then a real run on
a fake two-domain topology has its one thread pinned to CPU 0. With -t 0,
--placement-test also prints the automatic count over those CPUs ("auto:
<n>"): one per CPU, 64 at most.
python3 stdlib only. Exit 0 if every check passes.
"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e  # noqa: E402

X86_MAX_DEFAULT = 64
fails = 0
checks = 0


def check(cond, what):
    global fails, checks
    checks += 1
    if not cond:
        fails += 1
        print("FAIL:", what)


def write(root, files):
    for rel, text in files.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    run = shlex.split(a.run)
    aff = len(os.sched_getaffinity(0))

    def llm(*args, pre=()):
        cmd = list(pre) + run + [a.bin, "-m", a.model, "-n", "6", "-p", "hello"] + [str(x) for x in args]
        p = subprocess.run(cmd, capture_output=True, timeout=300)
        check(p.returncode == 0, "%s: exit %d %r" % (cmd, p.returncode, p.stderr[-200:]))
        m = re.search(rb"threads=([0-9]+)", p.stderr)
        return p.stdout, int(m.group(1)) if m else None

    ref, t = llm("-t", "1")
    check(t == 1, "-t 1: threads=%r" % t)

    # (name, files, proc text or None, cgroup limit)
    cases = [
        ("missing", {}, "0::/\n", 0),
        ("v2-root", {"cpu.max": "100000 100000\n"}, "0::/\n", 1),
        ("v2-max", {"cpu.max": "max 100000\n"}, "0::/\n", 0),
        ("v2-frac", {"cpu.max": "150000 100000\n"}, "0::/\n", 2),
        ("v2-garbage", {"cpu.max": "x 100000\n"}, "0::/\n", 0),
        ("v2-leaf", {"a/b/cpu.max": "100000 100000\n"}, "0::/a/b\n", 1),
        ("v2-parent-only", {"a/cpu.max": "100000 100000\n", "a/b/cpu.max": "max 100000\n"}, "0::/a/b\n", 1),
        ("v2-deep-min", {"a/cpu.max": "500000 100000\n", "a/b/c/cpu.max": "100000 100000\n"},
         "0::/a/b/c\n", 1),
        ("v2-missing-dirs", {}, "0::/no/such\n", 0),
        ("v1-root", {"cpu/cpu.cfs_quota_us": "100000\n", "cpu/cpu.cfs_period_us": "100000\n"}, "", 1),
        ("v1-unlimited", {"cpu/cpu.cfs_quota_us": "-1\n", "cpu/cpu.cfs_period_us": "100000\n"}, "", 0),
        ("v1-nested", {"cpu,cpuacct/s/cpu.cfs_quota_us": "100000\n",
                       "cpu,cpuacct/s/cpu.cfs_period_us": "100000\n"}, "3:cpu,cpuacct:/s/t\n0::/\n", 1),
        ("v1-no-period", {"cpu/s/cpu.cfs_quota_us": "100000\n"}, "4:cpu:/s\n", 0),
        ("no-proc", {"a/cpu.max": "100000 100000\n"}, None, 0),
        ("big", {"cpu.max": "9900000 100000\n"}, "0::/\n", 99),
    ]
    with tempfile.TemporaryDirectory(prefix="x86_threads.") as tmp:
        for name, files, proc_text, want in cases:
            root = os.path.join(tmp, name)
            os.makedirs(root, exist_ok=True)
            write(root, files)
            proc = os.path.join(tmp, name + ".proc")
            if proc_text is not None:
                with open(proc, "w") as f:
                    f.write(proc_text)
            lim = e2e.cgroup_cpu_limit(root, proc) or 0
            check(lim == want, "%s: harness limit %d, want %d" % (name, lim, want))
            u = min(aff, want) if want else aff
            exp = e2e.x86_pool_threads(e2e.auto_threads(u))
            check(exp == e2e.x86_default_threads(root, proc), "%s: harness default differs" % name)
            out, t = llm("--cgroup-root", root, "--proc-cgroup", proc)
            check(t == exp, "%s: threads=%r want %d" % (name, t, exp))
            check(out == ref, "%s: stdout differs from -t 1" % name)
            # explicit -t wins over the quota
            out, t = llm("-t", "3", "--cgroup-root", root, "--proc-cgroup", proc)
            check(t == 3 and out == ref, "%s -t 3: threads=%r" % (name, t))

        q1 = ["--cgroup-root", os.path.join(tmp, "v2-root"), "--proc-cgroup", os.path.join(tmp, "v2-root.proc")]
        # --cpus stands for usable CPUs and cores alike
        for args, want in [(["--cpus", "1"], 1), (["--cpus", "2"], 2), (["--cpus", "5"], 5),
                           (["--cpus", "32"], 32), (["--cpus", "33"], 33), (["--cpus", "1000"], 64),
                           (["--cpus", "7", "-t", "2"], 2), (["--cpus", "6", "-t", "0"], 6),
                           (["--cpus", "6"] + q1, 6),
                           (["-t", "0"], e2e.x86_default_threads()), (["-t", "64"], 64),
                           (["-t", "100"], 64), (["-t", "18446744073709551615"], 1),
                           ([], e2e.x86_default_threads())]:
            if "--cpus" not in args:  # --cpus: no placement, so no core left free
                want = e2e.x86_pool_threads(want)
            out, t = llm(*args)
            check(t == want, "%s: threads=%r want %d" % (args, t, want))
            check(out == ref, "%s: stdout differs" % (args,))

        if shutil.which("taskset") and aff > 1:
            cpu = sorted(os.sched_getaffinity(0))[0]
            out, t = llm(pre=("taskset", "-c", str(cpu)))
            check(t == 1 and out == ref, "taskset 1 CPU: threads=%r" % t)
            out, t = llm("-t", "4", pre=("taskset", "-c", str(cpu)))
            check(t == 4 and out == ref, "taskset 1 CPU, -t 4: threads=%r" % t)
            two = ",".join(str(c) for c in sorted(os.sched_getaffinity(0))[:2])
            want2 = 2
            out, t = llm(pre=("taskset", "-c", two))
            check(t == want2 and out == ref, "taskset 2 CPUs: threads=%r want %d" % (t, want2))
            out, t = llm("--cpus", "3", pre=("taskset", "-c", two))
            check(t == 3 and out == ref, "taskset 2 CPUs, --cpus 3: threads=%r" % t)
            out, t = llm("--cgroup-root", os.path.join(tmp, "v2-root"), "--proc-cgroup",
                         os.path.join(tmp, "v2-root.proc"), pre=("taskset", "-c", two))
            check(t == 1, "taskset 2 CPUs, quota 1: threads=%r" % t)
        else:
            print("x86_threads_test: taskset checks skipped (no taskset or one CPU)")

        # thread placement over fake topologies
        def topo(name, cpus):  # cpus: (l3, package, core) per CPU
            for i, (l3, pkg, core) in enumerate(cpus):
                write(os.path.join(tmp, name), {
                    "cpu%d/cache/index3/id" % i: "%d\n" % l3,
                    "cpu%d/topology/core_id" % i: "%d\n" % core,
                    "cpu%d/topology/physical_package_id" % i: "%d\n" % pkg})
            return os.path.join(tmp, name, "cpu")

        topos = {
            "amd16": topo("amd16", [(i // 8, 0, i) for i in range(16)]),
            "smt16": topo("smt16", [(0, 0, i % 8) for i in range(16)]),
            "flat8": topo("flat8", [(0, 0, i) for i in range(8)]),
            "dual16": topo("dual16", [(p, p, c) for p in (0, 1) for c in range(4)] * 2),
            "two": topo("two", [(0, 0, 0), (1, 0, 1)]),
        }
        write(tmp, {"broken/cpu0/topology/core_id": "0\n"})
        topos["broken"] = os.path.join(tmp, "broken", "cpu")
        cases = [("amd16", 16, 8, "0,8,1,9,2,10,3,11"), ("amd16", 16, 4, "0,8,1,9"),
                 ("amd16", 16, 15, "0,8,1,9,2,10,3,11,4,12,5,13,6,14,7"), ("amd16", 16, 16, "0,8,1,9,2,10,3,11,4,12,5,13,6,14"),
                 ("amd16", 16, 1, "0"), ("smt16", 16, 8, "0,1,2,3,4,5,6,7"),
                 ("smt16", 16, 12, "0,1,2,3,4,5,6,7,8,9,10,11"), ("flat8", 8, 4, "none"),
                 ("dual16", 16, 4, "0,4,1,5"), ("dual16", 16, 10, "0,4,1,5,2,6,3,7,8,12"),
                 ("broken", 2, 1, "none")]
        for name, ncpu, nthr, want in cases:
            p = subprocess.run(run + [a.bin, "--sysfs-cpu", topos[name], "--placement-test", str(ncpu),
                                      "-t", str(nthr)], capture_output=True, timeout=60)
            got = p.stderr.decode(errors="replace").strip()
            check(p.returncode == 0 and got == "placement: " + want,
                  "placement %s %d CPUs -t %d: %r, want %r" % (name, ncpu, nthr, got, want))
        topos["big40"] = topo("big40", [(0, 0, i) for i in range(40)])
        for name, ncpu, want in [("amd16", 16, "auto: 16\nplacement: 0,8,1,9,2,10,3,11,4,12,5,13,6,14"),
                                 ("smt16", 16, "auto: 16\nplacement: none"),
                                 ("smt16", 6, "auto: 6\nplacement: none"),
                                 ("dual16", 16, "auto: 16\nplacement: none"),
                                 ("smt16", 12, "auto: 12\nplacement: none"),
                                 ("flat8", 8, "auto: 8\nplacement: none"),
                                 ("big40", 40, "auto: 40\nplacement: none")]:
            p = subprocess.run(run + [a.bin, "--sysfs-cpu", topos[name], "--placement-test", str(ncpu),
                                      "-t", "0"], capture_output=True, timeout=60)
            got = p.stderr.decode(errors="replace").strip()
            check(p.returncode == 0 and got == want,
                  "auto %s %d CPUs: %r, want %r" % (name, ncpu, got, want))
        if not run and aff >= 2 and shutil.which("taskset"):
            # a real run, CPUs 0 and 1 as two L3 domains: the one thread is pinned to CPU 0
            proc = subprocess.Popen(["taskset", "-c", "0,1", a.bin, "-m", a.model, "-p", "Hi", "-n", "4000",
                                     "-t", "1", "--sysfs-cpu", topos["two"]],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            allowed = None
            try:
                for _ in range(50):
                    try:
                        with open("/proc/%d/status" % proc.pid) as f:
                            m = re.search(r"Cpus_allowed_list:\s*(\S+)", f.read())
                        if m and m.group(1) == "0":
                            allowed = "0"
                            break
                        allowed = m.group(1) if m else None
                    except OSError:
                        break
                    if proc.poll() is not None:
                        break
                    import time
                    time.sleep(0.05)
            finally:
                proc.kill()
                proc.wait()
            check(allowed == "0", "pinning: Cpus_allowed_list %r, want '0'" % allowed)
        else:
            print("x86_threads_test: pinning check skipped (needs taskset, 2 CPUs, no runner)")

        # usage text names the default
        p = subprocess.run(run + [a.bin], capture_output=True, timeout=60)
        check(e2e.X86_USAGE_T in p.stderr, "usage text: -t line %r" % p.stderr)

    print("x86_threads_test: %d checks, %d failed" % (checks, fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

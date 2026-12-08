#!/usr/bin/env python3
"""rt_sel.py -- tests of the run-time kernel selection build (matmul.s
Q8_RTSEL=1, q8sel.inc). Python 3 stdlib only.

  rt_sel.py e2e --rt BIN --v19 BIN [--kernels "a b ..."] [--run R] [--golden D]
      Every case of the e2e matrix (build/golden-e2e MANIFEST: all shapes,
      -t 1..64, chat sessions, --dump-logits) runs once on the V19 engine and,
      for each kernel K, on the run-time selection engine with "--kernel K"
      put in front of the case's arguments, plus once without --kernel (the
      startup choice). stdout, exit code and dump files must be identical;
      stderr must be identical after the e2e.py timing mask and after removing
      ", kernel=<name>" from every decode statistics line of the rt engine.
      That suffix must be present on exactly as many lines as the V19 stderr
      has decode lines, and name K (or one single name for the startup choice).

      A kernel written "q4:K" forces the Q4 kernel instead ("--q4-kernel K";
      the Q8 kernel is then the startup choice). On a model with Q4 tensors
      every decode line must also end with ", q4=<name>" (K when forced), on
      any other model it must not.

      --rt-args "..." adds arguments to every rt engine run (e.g.
      "--numa-interleave=1": the same comparison with the NUMA placement).

  rt_sel.py sel --rt BIN --model M [--run R] [--run-noi8mm R] [--exact BIN]
      The selection table through the --midr test hook (MIDR_EL1 value given
      on the command line instead of sysfs) at several thread counts, the
      i8mm fallback and the error paths (unknown name, il8mmla without i8mm,
      --kernel on a build without run-time selection). With --q4-model M4 the
      Q4 column of the table, --q4-kernel and its error paths as well.

  rt_sel.py numa --rt BIN --model M [--run R] [--exact BIN]
      The NUMA placement of the weights: that it costs no memory (peak RSS
      the same with --numa-interleave=1 and 0, plain and interleaved
      kernels); under qemu-user (-strace) that set_mempolicy is called
      exactly twice around the load (interleave, then default) when on and
      never when off, for the auto rule through the --numa-online test hook
      ("0" off, "0-1" and "0,2-3" on at -t >= 3 and off below,
      unreadable/empty off) and for --numa-interleave=0/1; and that builds
      without run-time selection reject --numa-interleave.
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
import shlex
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e  # noqa: E402

KERNELS = ["r1legacy", "r1none", "r2pf512", "il16sdot", "il8mmla", "il4sdot"]
Q4_KERNELS = ["q4r1", "q4il"]
NUMA_MIN_THREADS = 3    # q8sel.inc Q8_NUMA_MIN_THREADS
KSUFFIX_RE = e2e.KERNEL_SUFFIX_RE
DECODE_RE = re.compile(rb"\[asm-llm\] decode : ")
strip_kernel = e2e.strip_kernel_suffix


def cmd_e2e(a):
    man = e2e.load_manifest(a.golden)
    models_dir = os.path.join(a.golden, "models")
    cases = e2e.kernel_suite_cases(man["cases"])
    if a.filter:
        rx = re.compile(a.filter)
        cases = [c for c in cases if rx.search(c["name"])]
    if not cases:
        sys.exit("rt_sel e2e: no cases")
    kernels = a.kernels.split() + [None]          # None: startup choice

    def job(c):
        ra = e2e.run_case(c, a.v19, a.run, models_dir, a.timeout)
        ea = e2e.mask_timing(ra["stderr"])[0]
        n_dec = len(DECODE_RE.findall(ra["stderr"]))
        out = []
        # the model that runs is the last -m (models with Q4 tensors: synth-q*,
        # except the Qwen3.5 fixtures synth-q*-v3* other than those with Q4_0
        # slots, synth-q*-v3-q40)
        ms = [c["args"][i + 1] for i, x in enumerate(c["args"][:-1]) if x == "-m"]
        is_q4 = bool(ms) and ms[-1].startswith("synth-q") and ("-v3" not in ms[-1] or "-q40" in ms[-1])
        for k in kernels:
            ck = dict(c)
            q4k = k[3:] if k and k.startswith("q4:") else None
            force = ["--q4-kernel", q4k] if q4k else (["--kernel", k] if k else [])
            ck["args"] = a.rt_args.split() + force + list(c["args"])
            rb = e2e.run_case(ck, a.rt, a.run, models_dir, a.timeout)
            bad = []
            if ra["rc"] != rb["rc"]:
                bad.append(f"rc {ra['rc']} != {rb['rc']}")
            if ra["stdout"] != rb["stdout"]:
                bad.append(f"stdout differs at byte {e2e.first_diff(ra['stdout'], rb['stdout'])}")
            q4n = []
            eb, names = strip_kernel(e2e.mask_timing(rb["stderr"])[0], q4n)
            if ea != eb:
                bad.append(f"stderr differs at byte {e2e.first_diff(ea, eb)}")
            if len(names) != n_dec:
                bad.append(f"{len(names)} kernel suffixes for {n_dec} decode lines")
            if k and not q4k and any(n != k for n in names):
                bad.append(f"kernel names {sorted(set(names))} != {k}")
            if (not k or q4k) and len(set(names)) > 1:
                bad.append(f"startup choice changed within a run: {sorted(set(names))}")
            if any((n is not None) != is_q4 for n in q4n):
                bad.append(f"q4 kernel suffix {'missing' if is_q4 else 'printed for a model without Q4 tensors'}")
            if q4k and any(n not in (None, q4k) for n in q4n):
                bad.append(f"q4 kernel names {sorted(set(map(str, q4n)))} != {q4k}")
            if len(set(q4n)) > 1:
                bad.append(f"q4 kernel changed within a run: {sorted(set(map(str, q4n)))}")
            if ra["files"] != rb["files"]:
                bad.append("dump files differ")
            out.append((k or "auto", names[0] if names else None, bad))
        return c, out

    fails = {k or "auto": [] for k in kernels}
    auto_names = set()
    numeric = 0
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for fut in [ex.submit(job, c) for c in cases]:
            try:
                c, out = fut.result()
            except subprocess.TimeoutExpired as e:
                fails["auto"].append(f"TIMEOUT {e.cmd}")
                continue
            numeric += c["timing_lines"] > 0
            for k, name, bad in out:
                if k == "auto" and name:
                    auto_names.add(name)
                if bad:
                    fails[k].append(c["name"] + ": " + "; ".join(bad))
    rc = 0
    for k in fails:
        what = f"--kernel {k}" if k != "auto" else f"no --kernel (chose {', '.join(sorted(auto_names)) or '-'})"
        if k.startswith("q4:"):
            what = f"--q4-kernel {k[3:]}"
        if a.rt_args:
            what = a.rt_args + " " + what
        st = "PASS" if not fails[k] else "FAIL"
        print(f"{st}  {what}: {len(cases) - len(fails[k])} of {len(cases)} cases identical to V19 "
              f"({numeric} ran the model)")
        for f in fails[k][:20]:
            print("    " + f)
        if fails[k]:
            rc = 1
    return rc


def run(runner, binary, args, cwd=None, timeout=600):
    cmd = shlex.split(runner) + [os.path.abspath(binary)] + args
    p = subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def host_has_i8mm(runner):
    """qemu -cpu max has i8mm; natively, the CPU's own feature list."""
    r = shlex.split(runner)
    if r:
        return "qemu" in os.path.basename(r[0]) and "neoverse-n1" not in runner
    try:
        with open("/proc/cpuinfo") as f:
            return any(l.startswith("Features") and " i8mm" in l for l in f)
    except OSError:
        return False


def chosen(runner, binary, model, extra):
    rc, _, err = run(runner, binary, ["-m", model, "-p", "a", "-n", "2"] + extra)
    m = KSUFFIX_RE.search(err)
    return rc, (m.group(2).decode() if m else None), err


# (MIDR_EL1, -t, expected kernel) with i8mm present (qemu -cpu max)
SEL_CASES = [
    ("0x413fd0c1", 1, "il4sdot"), ("0x413fd0c1", 16, "il4sdot"), ("0x413fd0c1", 17, "r1legacy"),
    ("0x413fd0c1", 64, "r1legacy"),
    ("0x411fd401", 1, "il16sdot"), ("0x411fd401", 8, "il16sdot"), ("0x411fd401", 9, "il16sdot"),
    ("0x411fd401", 64, "il16sdot"),
    ("0x410fd4f1", 1, "il16sdot"), ("0x410fd4f1", 8, "il16sdot"), ("0x410fd4f1", 9, "il8mmla"),
    ("0x410fd4f1", 64, "il8mmla"),
    ("0x410fd840", 1, "il8mmla"), ("0x410fd840", 4, "il8mmla"), ("0x410fd840", 5, "il8mmla"),
    ("0x410fd840", 64, "il8mmla"),
    ("0x610f0220", 1, "il16sdot"), ("0x611f0390", 16, "il16sdot"),     # Apple, any part
    ("0x514f0014", 4, "il8mmla"), ("0x513f0014", 8, "il8mmla"),       # Qualcomm Oryon
    ("0x510f8020", 4, "r2pf512"),                                       # Qualcomm, other part
    ("0x410fd0b0", 1, "r2pf512"),                                       # Cortex-A76: unknown
    ("0x480fd010", 4, "r2pf512"),                                       # other implementer
    ("0x0", 1, "r2pf512"), ("junk", 1, "r2pf512"),                      # unreadable -> MIDR 0
    ("0x410fd840", 0, "il8mmla"),                                       # -t 0 = automatic; run with --cpus 2 -> 1 thread
    ("0x410fd840", 1000, "il8mmla"),                                    # -t 1000 counts as 64
    ("0x411fd401", 18446744073709551615, "il16sdot"),                   # -t -1 (signed) -> 1
    ("0X410FD84F", 2, "il8mmla"),                                       # upper-case hex
]


def cmd_sel(a):
    fails = []
    model = os.path.abspath(a.model)

    def check(desc, ok, detail=b""):
        print(f"{'PASS' if ok else 'FAIL'}  {desc}")
        if not ok:
            fails.append(desc)
            if detail:
                print("    " + detail.decode(errors="replace").strip().replace("\n", "\n    "))

    i8mm = host_has_i8mm(a.run)
    if not i8mm:
        print("INFO  CPU without i8mm: il8mmla rows expect the il16sdot fallback")
    for midr, t, exp in SEL_CASES:
        if exp == "il8mmla" and not i8mm:
            exp = "il16sdot"
        # -t 0 takes the automatic count, which depends on the host: pin it
        auto = ["--cpus", "2"] if t == 0 else []
        rc, k, err = chosen(a.run, a.rt, model, ["--midr", midr, "-t", str(t), "--no-batch-prompt"] + auto)
        check(f"MIDR {midr} -t {t} {' '.join(auto)} -> {exp} (got {k}, rc {rc})", rc == 0 and k == exp, err if rc else b"")
        # by default (prompts read in chunks) il16sdot gives way to il8mmla where i8mm is there
        dexp = "il8mmla" if (exp == "il16sdot" and i8mm) else exp
        rc, k, err = chosen(a.run, a.rt, model, ["--midr", midr, "-t", str(t)] + auto)
        check(f"MIDR {midr} -t {t} {' '.join(auto)}, default -> {dexp} (got {k}, rc {rc})", rc == 0 and k == dexp, err if rc else b"")
    # --no-batch (the x86 engine's name for --no-batch-prompt) keeps the table's choice too
    rc, k, err = chosen(a.run, a.rt, model, ["--midr", "0x413fd0c1", "-t", "1", "--no-batch"])
    check(f"MIDR 0x413fd0c1 -t 1 --no-batch -> il4sdot (got {k}, rc {rc})", rc == 0 and k == "il4sdot", err if rc else b"")
    # automatic count on a large machine: 64 usable CPUs -> 32 threads
    rc, k, err = chosen(a.run, a.rt, model, ["--midr", "0x410fd840", "-t", "0", "--cpus", "64"])
    exp = "il8mmla" if i8mm else "il16sdot"
    check(f"MIDR 0x410fd840 -t 0 --cpus 64 -> {exp} (got {k}, rc {rc})", rc == 0 and k == exp, err if rc else b"")
    # forced kernel wins over the table
    for k in KERNELS:
        rc, got, err = chosen(a.run, a.rt, model, ["--midr", "0x413fd0c1", "--kernel", k])
        if k == "il8mmla" and not i8mm:
            check(f"--kernel {k} without i8mm: exit 4 (rc {rc})", rc == 4 and b"needs the i8mm extension" in err, err)
            continue
        check(f"--kernel {k} with an N1 MIDR -> {k} (got {got})", rc == 0 and got == k, err if rc else b"")
    # how prompt chunks run the matmuls (--print-prompt-chunks): q8b_range
    # ("batched", il8mmla) or one vector at a time ("plain")
    def pfmm(extra, runner=a.run):
        rc, _, err = run(runner, a.rt, ["-m", model, "-p", "a", "-n", "1", "--print-prompt-chunks"] + extra)
        m = re.search(rb"PROMPT_MATMUL: (\w+)", err)
        return rc, (m.group(1).decode() if m else None), err
    for extra, w8, wo in [
            (["--midr", "0x410fd841", "-t", "4"], "batched", "plain"),
            (["--midr", "0x410fd841", "-t", "32"], "batched", "plain"),
            (["--midr", "0x410fd841", "-t", "32", "--kernel", "r1none"], "plain", "plain"),
            (["--midr", "0x410fd841", "-t", "32", "--kernel", "il4sdot"], "batched", "batched"),
            (["--midr", "0x410fd841", "-t", "32", "--no-batch-prompt"], "off", "off"),
            (["--midr", "0x413fd0c1", "-t", "32"], "plain", "plain"),
            (["--midr", "0x0", "-t", "8"], "plain", "plain")]:
        for runner, exp, tag in ((a.run, w8 if i8mm else wo, ""), (a.run_noi8mm, wo, ", no i8mm")):
            if runner is None or (tag and not i8mm):
                continue
            rc, got, err = pfmm(extra, runner)
            check(f"{' '.join(extra)}{tag}: prompt chunks {exp} (got {got}, rc {rc})", rc == 0 and got == exp, err if rc else b"")
    # no --midr: sysfs (absent on non-ARM hosts under qemu-user)
    rc, k, err = chosen(a.run, a.rt, model, [])
    p = "/sys/devices/system/cpu/cpu0/regs/identification/midr_el1"
    if not os.path.exists(p):
        check(f"no sysfs MIDR -> r2pf512 (got {k})", rc == 0 and k == "r2pf512", err)
    else:
        print(f"INFO  sysfs MIDR {open(p).read().strip()} -> {k} (rc {rc})")
    # errors
    rc, out, err = run(a.run, a.rt, ["-m", model, "-n", "1", "--kernel", "nope"])
    check("unknown --kernel name: exit 1, names listed, no stdout",
          rc == 1 and not out and b"error: unknown --kernel name; one of: r1legacy r1none r2pf512 il16sdot il8mmla il4sdot (ARM), avx2 vnni (x86)\n" == err, err)
    if a.run_noi8mm is None:
        print("SKIP  no-i8mm runner checks (need e.g. 'qemu-aarch64 -cpu neoverse-n1'; RT_RUN_NOI8MM)")
    else:
        rc, out, err = run(a.run_noi8mm, a.rt, ["-m", model, "-n", "1", "--kernel", "il8mmla"])
        check("--kernel il8mmla without i8mm: exit 4, message, no stdout",
              rc == 4 and not out and b"needs the i8mm extension" in err, err)
        rc, k, err = chosen(a.run_noi8mm, a.rt, model, ["--midr", "0x410fd4f1"])
        check(f"Neoverse V2 MIDR without i8mm -> il16sdot (got {k})", rc == 0 and k == "il16sdot", err)
        rc, k, err = chosen(a.run_noi8mm, a.rt, model, ["--midr", "0x411fd401"])
        check(f"Neoverse V1 MIDR without i8mm, default -> il16sdot (got {k})", rc == 0 and k == "il16sdot", err)
        for kk in KERNELS[:4]:
            rc, got, err = chosen(a.run_noi8mm, a.rt, model, ["--kernel", kk])
            check(f"--kernel {kk} without i8mm runs (got {got})", rc == 0 and got == kk, err if rc else b"")
    if a.exact:
        rc, out, err = run(a.run, a.exact, ["-m", model, "-n", "1", "--kernel", "r1none"])
        check("exact build rejects --kernel: exit 1, message",
              rc == 1 and not out and b"needs the default fast build" in err, err)
        rc, out, err = run(a.run, a.exact, ["-m", model, "-p", "a", "-n", "2"])
        check("exact build prints no kernel name", rc == 0 and b"kernel=" not in err, err)
    if a.q4_model:
        # Q4 column of the table (q8sel.inc): (MIDR, -t, Q8 kernel, Q4 kernel)
        m4 = os.path.abspath(a.q4_model)

        def chosen4(runner, binary, extra):
            rc, _, err = run(runner, binary, ["-m", m4, "-p", "a", "-n", "2"] + extra)
            m = KSUFFIX_RE.search(err)
            return rc, (m.group(2).decode() if m else None), (m.group(3).decode() if m and m.group(3) else None), err

        for midr, t, k8, k4 in [("0x413fd0c1", 16, "il4sdot", "q4il"), ("0x413fd0c1", 17, "r1legacy", "q4r1"),
                                ("0x411fd401", 64, "il16sdot", "q4il"),
                                ("0x410fd4f1", 8, "il16sdot", "q4il"), ("0x410fd4f1", 9, "il8mmla", "q4il"),
                                ("0x410fd840", 4, "il8mmla", "q4il"), ("0x410fd840", 5, "il8mmla", "q4il"),
                                ("0x410fd840", 8, "il8mmla", "q4il"), ("0x410fd840", 9, "il8mmla", "q4r1"),
                                ("0x610f0220", 3, "il16sdot", "q4il"),
                                ("0x514f0014", 4, "il8mmla", "q4il"),
                                ("0x410fd0b0", 1, "r2pf512", "q4r1"), ("0x0", 2, "r2pf512", "q4r1")]:
            if k8 == "il8mmla" and not i8mm:
                k8 = "il16sdot"
            rc, g8, g4, err = chosen4(a.run, a.rt, ["--midr", midr, "-t", str(t), "--no-batch-prompt"])
            check(f"Q4 model, MIDR {midr} -t {t} -> {k8} + {k4} (got {g8} + {g4}, rc {rc})",
                  rc == 0 and g8 == k8 and g4 == k4, err if rc else b"")
        for k4 in Q4_KERNELS:
            for extra, k8 in ((["--midr", "0x413fd0c1", "-t", "17"], "r1legacy"), (["--kernel", "il16sdot"], "il16sdot"),
                              (["--midr", "0x0"], "r2pf512")):
                rc, g8, g4, err = chosen4(a.run, a.rt, ["--q4-kernel", k4] + extra)
                check(f"--q4-kernel {k4} {' '.join(extra)} -> {k8} + {k4} (got {g8} + {g4})",
                      rc == 0 and g8 == k8 and g4 == k4, err if rc else b"")
        rc, k, err = chosen(a.run, a.rt, model, ["--q4-kernel", "q4il"])
        check("a model without Q4 tensors prints no q4 kernel, also with --q4-kernel",
              rc == 0 and k is not None and b", q4=" not in err, err)
        rc, out, err = run(a.run, a.rt, ["-m", m4, "-n", "1", "--q4-kernel", "il16sdot"])
        check("unknown --q4-kernel name: exit 1, names listed, no stdout",
              rc == 1 and not out and b"error: unknown --q4-kernel name; one of: q4r1 q4il\n" == err, err)
        rc, out, err = run(a.run, a.rt, ["-m", m4, "--q4-kernel"])
        check("--q4-kernel without a value: usage, exit 1", rc == 1 and b"Usage" in err, err)
        if a.exact:
            rc, out, err = run(a.run, a.exact, ["-m", m4, "-n", "1", "--q4-kernel", "q4r1"])
            check("exact build rejects --q4-kernel: exit 1, message",
                  rc == 1 and not out and b"--q4-kernel needs the default fast build" in err, err)
            rc, out, err = run(a.run, a.exact, ["-m", m4, "-p", "a", "-n", "2"])
            check("exact build prints no kernel names for a Q4 model",
                  rc == 0 and b"kernel=" not in err and b"q4=" not in err, err)
    print(f"rt_sel sel: {len(fails)} failure(s)")
    return 1 if fails else 0


def cmd_numa(a):
    fails = []
    model = os.path.abspath(a.model)
    fsize = os.path.getsize(model)
    qemu = shlex.split(a.run)[:1] and "qemu" in os.path.basename(shlex.split(a.run)[0])

    def check(desc, ok, detail=b""):
        print(f"{'PASS' if ok else 'FAIL'}  {desc}")
        if not ok:
            fails.append(desc)
            if detail:
                print("    " + detail.decode(errors="replace").strip()[-2000:].replace("\n", "\n    "))

    def peak(extra, t=1):
        # Peak RSS (VmHWM) of a worker idling after READY: the model is loaded
        # by then. ru_maxrss from wait4 is no use here: a child inherits the
        # forking process's peak, so a small engine reports the test
        # harness's own RSS.
        cmd = shlex.split(a.run) + [os.path.abspath(a.rt), "-m", model, "--worker", "-t", str(t)] + extra
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        hwm = 0
        try:
            hdr = p.stdout.read(8)
            if len(hdr) == 8 and hdr[5] == 0x81:
                p.stdout.read(struct.unpack("<I", hdr[:4])[0])
                with open(f"/proc/{p.pid}/status") as f:
                    for line in f:
                        if line.startswith("VmHWM:"):
                            hwm = int(line.split()[1]) * 1024
        finally:
            p.stdin.close()
            err = p.stderr.read()
            rc = p.wait(timeout=120)
        return hwm, (rc if hwm else rc or 1), err

    # The interleaved placement costs no memory: the loader allocates the one
    # copy of the weights under the policy.
    for k in ("r1none", "r2pf512", "il16sdot"):
        r0, rc0, err0 = peak(["--kernel", k, "--numa-interleave=0"])
        r1, rc1, err1 = peak(["--kernel", k, "--numa-interleave=1"])
        check(f"{k}: peak RSS {r0 / 1e6:.1f} MB without, {r1 / 1e6:.1f} MB with --numa-interleave=1 "
              f"(model {fsize / 1e6:.1f} MB)", rc0 == 0 and rc1 == 0 and abs(r1 - r0) < 0.1 * fsize, err0 + err1)

    # (args, -t, policy expected). Auto rule: more than one node online and at
    # least NUMA_MIN_THREADS threads (q8sel.inc). Seen as the set_mempolicy
    # calls around the load: interleave (3), then default (0).
    cases = [([], 1, None), ([], NUMA_MIN_THREADS, None),
             (["--numa-online", "0"], 8, False),
             (["--numa-online", "0-1"], 1, False), (["--numa-online", "0-1"], NUMA_MIN_THREADS - 1, False),
             (["--numa-online", "0-1"], NUMA_MIN_THREADS, True), (["--numa-online", "0-1"], 16, True),
             (["--numa-online", "0,2-3"], 8, True), (["--numa-online", "0,2-3"], 2, False),
             (["--numa-online", "1"], 8, False),
             (["--numa-online", ""], 8, False), (["--numa-online", "x"], 8, False),
             (["--numa-online", "0-1", "--numa-interleave=0"], 8, False),
             (["--numa-online", "0", "--numa-interleave=1"], 1, True),
             (["--numa-online", "0-1", "--numa-interleave=1"], 1, True),
             (["--numa-interleave=1"], 1, True),
             (["--kernel", "il8mmla", "--numa-interleave=1"], 1, True),
             (["--kernel", "il16sdot", "--numa-online", "0-3"], NUMA_MIN_THREADS, True)]
    sysnodes = "/sys/devices/system/node/online"
    if qemu:
        runner = shlex.split(a.run)
        for extra, t, want in cases:
            if want is None:            # no hook: the real node list of this host
                try:
                    n = open(sysnodes).read().strip()
                except OSError:
                    n = ""
                nn = 0
                for part in filter(None, n.split(",")):
                    lo, _, hi = part.partition("-")
                    nn += int(hi or lo) - int(lo) + 1
                want = nn > 1 and t >= NUMA_MIN_THREADS
                desc_extra = f"-t {t} (no options; host node list {n!r})"
            else:
                desc_extra = f"-t {t} " + " ".join(repr(x) if x == "" else x for x in extra)
            kernels = [[]] if "--kernel" in extra else [["--kernel", "r1none"], ["--kernel", "r2pf512"]]
            for k in kernels:
                cmd = runner[:1] + ["-strace"] + runner[1:] + [os.path.abspath(a.rt), "-m", model, "-p", "a",
                                                               "-n", "1", "-t", str(t)] + k + extra
                p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                calls = [l for l in (p.stdout + p.stderr).split(b"\n") if b"set_mempolicy(" in l]
                pol = [l.split(b"set_mempolicy(")[1].split(b",")[0] for l in calls]
                exp = [b"3", b"0"] if want else []
                check(f"{' '.join(k)} {desc_extra}: set_mempolicy modes {[x.decode() for x in pol]} == "
                      f"{[x.decode() for x in exp]}, rc {p.returncode}", p.returncode == 0 and pol == exp)
        # huge pages for an interleaved kernel's weights, not with the NUMA
        # placement on (2 MiB pages would put each 2 MiB on one node)
        for extra, want in ((["--kernel", "il16sdot", "--numa-online", "0"], True),
                            (["--kernel", "il16sdot", "--numa-online", "0-1"], False),
                            (["--kernel", "il16sdot", "--numa-online", "0", "--numa-interleave=1"], False),
                            (["--kernel", "il16sdot", "--numa-online", "0-1", "--numa-interleave=0"], True),
                            (["--kernel", "r1none", "--numa-online", "0"], False)):
            cmd = runner[:1] + ["-strace"] + runner[1:] + [os.path.abspath(a.rt), "-m", model, "-p", "a",
                                                           "-n", "1", "-t", "4"] + extra
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            got = b"MADV_HUGEPAGE" in p.stdout + p.stderr
            check(f"-t 4 {' '.join(extra)}: weights with MADV_HUGEPAGE {got} == {want}, rc {p.returncode}",
                  p.returncode == 0 and got == want)
    else:
        print("SKIP  the placement rule (set_mempolicy trace: needs qemu-user -strace)")
    if a.exact:
        for opt in ("--numa-interleave=1", "--numa-interleave=0"):
            rc, out, err = run(a.run, a.exact, ["-m", model, "-n", "1", opt])
            check(f"exact build rejects {opt}: exit 1, message",
                  rc == 1 and not out and b"--numa-interleave needs the default fast build" in err, err)
    print(f"rt_sel numa: {len(fails)} failure(s)")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("e2e")
    e.add_argument("--rt", required=True)
    e.add_argument("--v19", required=True)
    e.add_argument("--kernels", default=" ".join(KERNELS))
    e.add_argument("--run", default="")
    e.add_argument("--golden", default="build/golden-e2e")
    e.add_argument("--filter", default="")
    e.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 1)
    e.add_argument("--timeout", type=float, default=60.0)
    e.add_argument("--rt-args", default="")
    s = sp.add_parser("sel")
    s.add_argument("--rt", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--run", default="")
    s.add_argument("--run-noi8mm", default=None,
                   help="runner for a CPU without i8mm (e.g. 'qemu-aarch64 -cpu neoverse-n1'); "
                        "omit to skip those checks")
    s.add_argument("--exact", default="")
    s.add_argument("--q4-model", default="", help="a model with Q4 tensors: also test the Q4 kernel selection")
    n = sp.add_parser("numa")
    n.add_argument("--rt", required=True)
    n.add_argument("--model", required=True)
    n.add_argument("--run", default="")
    n.add_argument("--exact", default="")
    a = ap.parse_args()
    return {"e2e": cmd_e2e, "sel": cmd_sel, "numa": cmd_numa}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

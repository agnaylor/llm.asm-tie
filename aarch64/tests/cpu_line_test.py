#!/usr/bin/env python3
"""cpu_line_test.py -- the engines' startup line (docs/USAGE.md "The cpu
line") and scripts/tie chip. Python 3 stdlib only.

  cpu_line_test.py line [--a64 BIN --a64-rt BIN --a64-exact BIN --run R
                         --run-noi8mm R] [--x86 BIN --x86-q35 BIN --x86-run R
                         --x86-run-novnni R] --model M --q4-model M4
      Every line must follow the one grammar (scripts/tie parse_cpu_line).
      ARM64: the chips of the selection table and unknown ones through --midr
      (Graviton2-5, Apple, Qualcomm Oryon, an Arm part without a row, another
      maker), the kernels each one gets at several thread counts, why
      (table, forced, fallback: chip not recognized / no i8mm / MIDR
      unreadable), the features of the CPU model (qemu -cpu max, and
      neoverse-n1: no i8mm), the build without run-time selection
      ("kernel fixed (build)"). x86-64: maker, family and model as
      /proc/cpuinfo has them, features, the kernel and why with and without
      --kernel avx2 / vnni (and vnni on a CPU without it, when a runner for
      one is given). Both: --cpu-info writes the line alone on stdout and
      exits 0 without a model; a model run writes it once, first, on stderr,
      naming the kernels of the statistics line.

  cpu_line_test.py bench --tie scripts/tie --engine BIN [--run R] --model M
      tie chip and tie chip --bench on a small model: the issue body has the
      chip line, the timings of the engine's pick and of every forced
      combination (refused ones marked), all checksums equal.
"""

import argparse
import importlib.machinery
import importlib.util
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TIE = os.path.join(REPO, "scripts", "tie")


def load_tie(path):
    loader = importlib.machinery.SourceFileLoader("tie_mod", path)
    spec = importlib.util.spec_from_loader("tie_mod", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


tie = load_tie(TIE)
parse = tie.parse_cpu_line

# q8sel.inc q8_sel_tab: impl, part, T, q8 <= T, q8 > T, T4, q4 <= T4, q4 > T4
ANY = 0xFFFF
TABLE = [
    (0x41, 0xd0c, 16, "il4sdot", "r1legacy", 16, "q4il", "q4r1"),
    (0x41, 0xd40, 64, "il16sdot", "il16sdot", 64, "q4il", "q4il"),
    (0x41, 0xd4f, 8, "il16sdot", "il8mmla", 64, "q4il", "q4il"),
    (0x41, 0xd84, 64, "il8mmla", "il8mmla", 8, "q4il", "q4r1"),
    (0x61, ANY, 64, "il16sdot", "il16sdot", 64, "q4il", "q4il"),
    (0x51, 0x001, 64, "il8mmla", "il8mmla", 64, "q4il", "q4il"),
]
NAMES = {(0x41, 0xd0c): "Neoverse N1", (0x41, 0xd40): "Neoverse V1", (0x41, 0xd4f): "Neoverse V2",
         (0x41, 0xd84): "Neoverse V3", (0x51, 0x001): "Qualcomm Oryon", (0x61, ANY): "Apple",
         (0x41, ANY): "Arm", (0x51, ANY): "Qualcomm"}
# the examples of docs/USAGE.md, which the grammar must take
DOC_EXAMPLES = [
    "cpu: arm64 · Qualcomm Oryon (0x51/0x001) · dotprod i8mm bf16 · kernels il8mmla + q4il (table)",
    "cpu: x86-64 · Intel (fam 6 model 143) · avx2 avx512 avx512vnni amx · kernel amx-vnni (features)",
    "cpu: arm64 · unknown (0x48/0xd01) · dotprod · kernels r2pf512 + q4r1 (fallback: chip not recognized)",
    "cpu: x86-64 · AMD (fam 25 model 17) · avx2 avx512 avx512vnni · kernel vnni (forced)",
    "cpu: arm64 · unknown (0x00/0x000) · dotprod · kernel fixed (build)",
]
NOT_LINES = [
    "cpu: arm64 · Neoverse N1 (fam 6 model 1) · dotprod · kernels il4sdot + q4il (table)",
    "cpu: x86-64 · Intel (0x41/0xd0c) · avx2 · kernel avx2 (features)",
    "cpu: arm64 · Apple (0x61/0x032) · dotprod · kernels il16sdot (table)",
    "cpu: arm64 · Apple (0x61/0x032) ·  · kernels il16sdot + q4il (table)",
    "cpu: arm64 · Apple (0x61/0x032) · dotprod · kernels il16sdot + q4il (guessed)",
]

fails = 0


def check(ok, what):
    global fails
    print("%s  %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        fails += 1


def run(runner, binary, args, timeout=600):
    p = subprocess.run(shlex.split(runner or "") + [os.path.abspath(binary)] + args, stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def expect_arm(midr, threads, i8mm):
    impl, part = (midr >> 24) & 0xFF, (midr >> 4) & 0xFFF
    t = max(1, min(64, threads))
    q8, q4, why = "r2pf512", "q4r1", "fallback: chip not recognized"
    for r in TABLE:
        if r[0] == impl and r[1] in (part, ANY):
            q8 = r[3] if t <= r[2] else r[4]
            q4 = r[6] if t <= r[5] else r[7]
            why = "table"
            break
    if q8 == "il16sdot" and i8mm:
        q8 = "il8mmla"                  # prompts in chunks prefer il8mmla's layout
    if q8 == "il8mmla" and not i8mm:
        q8 = "il16sdot"
        if why == "table":
            why = "fallback: no i8mm"
    name = NAMES.get((impl, part)) or NAMES.get((impl, ANY)) or "unknown"
    return name, "0x%02x/0x%03x" % (impl, part), [q8, q4], why


def model_run(runner, binary, model, extra, label):
    """A model run: the line once, first on stderr, naming the statistics
    line's kernels."""
    rc, so, se = run(runner, binary, ["-m", model, "-p", "Hello there", "-n", "4", "-t", "2"] + extra)
    lines = [l for l in se.splitlines() if l.startswith("cpu: ")]
    check(rc == 0 and len(lines) == 1 and se.startswith(lines[0] + "\n") and parse(lines[0]) is not None,
          "%s: a model run writes the line once, first, on stderr (rc %d)" % (label, rc))
    if rc or len(lines) != 1 or not parse(lines[0]):
        return None
    d = parse(lines[0])
    m = tie.STATS_DECODE_RE.search(se)
    stats = [k for k in (m.group(4), m.group(5)) if k] if m else None
    if d["kernels"] == ["fixed"]:
        check(stats == [], "%s: no kernel on the statistics line, as the line says" % label)
    else:
        check(stats == d["kernels"][:len(stats or [])] and bool(stats),
              "%s: the statistics line names the line's kernels (%s / %s)" % (label, stats, d["kernels"]))
    check("cpu: " not in so, "%s: nothing on stdout" % label)
    return d


def cpu_info(runner, binary, args, label):
    rc, so, se = run(runner, binary, ["--cpu-info"] + args)
    d = parse(so.rstrip("\n")) if so.count("\n") == 1 else None
    check(rc == 0 and se == "" and d is not None,
          "%s: --cpu-info: one line on stdout, rc 0, no stderr (rc %d, %r)" % (label, rc, (so + se)[-200:]))
    return d


def test_arm(a):
    run_max = a.run
    feat = cpu_info(run_max, a.a64, [], "arm64")
    if not feat:
        return
    i8mm = "i8mm" in feat["features"]
    if "qemu" in (run_max or "") and "-cpu max" in run_max:
        check(feat["features"] == ["dotprod", "i8mm", "bf16", "sve", "sve2"],
              "arm64 qemu -cpu max: features dotprod i8mm bf16 sve sve2 (%s)" % " ".join(feat["features"]))
    elif not run_max and os.path.exists("/proc/cpuinfo"):
        flags = re.search(r"^Features\s*:(.*)$", open("/proc/cpuinfo").read(), re.M)
        if flags:
            f = flags.group(1).split()
            want = [n for n, c in (("dotprod", "asimddp"), ("i8mm", "i8mm"), ("bf16", "bf16"), ("sve", "sve"),
                                   ("sve2", "sve2")) if c in f]
            check(feat["features"] == want, "arm64 native: features as /proc/cpuinfo (%s / %s)"
                  % (feat["features"], want))
    midr_file = "/sys/devices/system/cpu/cpu0/regs/identification/midr_el1"
    if not os.path.exists(midr_file):
        check(feat["why"] == "fallback: MIDR unreadable" and feat["id"] == "0x00/0x000",
              "arm64 without the sysfs MIDR file: unknown (0x00/0x000), fallback: MIDR unreadable (%s)" % feat["why"])
    for bin_, tag in ((a.a64, "dual"), (a.a64_rt, "rt")):
        for midr, ts in ((0x413fd0c1, (1, 16, 17)), (0x410fd401, (4,)), (0x410fd4f1, (4, 8, 9)),
                         (0x410fd840, (4, 9, 32)), (0x514f0014, (4, 64)), (0x513f0014, (4,)),
                         (0x611f0320, (8,)), (0x481fd010, (4,)), (0x410fd080, (4,)), (0x00000000, (2,))):
            for t in ts:
                d = cpu_info(run_max, bin_, ["--midr", "0x%x" % midr, "-t", str(t)], "%s midr 0x%x -t %d" % (tag, midr, t))
                if not d:
                    continue
                name, ident, ks, why = expect_arm(midr, t, i8mm)
                if midr == 0:
                    why = "fallback: chip not recognized"
                got = (d["arch"], d["chip"], d["id"], d["kernels"], d["why"])
                check(got == ("arm64", name, ident, ks, why),
                      "%s 0x%08x -t %d -> %s (%s) %s (%s): got %s" % (tag, midr, t, name, ident, " + ".join(ks), why, got))
        d = cpu_info(run_max, bin_, ["--midr", "0x514f0014", "--kernel", "r1none"], tag + " --kernel r1none")
        check(d and d["kernels"] == ["r1none", "q4il"] and d["why"] == "forced",
              "%s: --kernel r1none: kernels r1none + the table's q4il, forced" % tag)
        d = cpu_info(run_max, bin_, ["--midr", "0x514f0014", "--q4-kernel", "q4r1"], tag + " --q4-kernel q4r1")
        check(d and d["kernels"] == ["il8mmla" if i8mm else "il16sdot", "q4r1"] and d["why"] == "forced",
              "%s: --q4-kernel q4r1: forced" % tag)
        d = cpu_info(run_max, bin_, ["--midr", "0x514f0014", "--kernel", "avx2"], tag + " --kernel avx2")
        check(d and d["why"] == "table", "%s: --kernel avx2 (the x86 name) keeps the table's choice" % tag)
    if a.run_noi8mm:
        d = cpu_info(a.run_noi8mm, a.a64, ["--midr", "0x410fd840", "-t", "4"], "arm64 no i8mm")
        check(d and "i8mm" not in d["features"] and d["kernels"] == ["il16sdot", "q4il"]
              and d["why"] == "fallback: no i8mm",
              "arm64 without i8mm (%s): Graviton5's il8mmla -> il16sdot, fallback: no i8mm (%s)"
              % (a.run_noi8mm, d and d["why"]))
        d = cpu_info(a.run_noi8mm, a.a64, ["--midr", "0x413fd0c1", "-t", "4"], "arm64 no i8mm N1")
        check(d and d["kernels"] == ["il4sdot", "q4il"] and d["why"] == "table", "arm64 without i8mm: N1 row, table")
        rc, so, se = run(a.run_noi8mm, a.a64, ["--cpu-info", "--kernel", "il8mmla"])
        check(rc == 4 and so == "" and "i8mm" in se, "arm64 without i8mm: --cpu-info --kernel il8mmla refused, exit 4")
    if a.a64_exact:
        d = cpu_info(run_max, a.a64_exact, ["--midr", "0x410fd840"], "exact build")
        check(d and d["kw"] == "kernel" and d["kernels"] == ["fixed"] and d["why"] == "build"
              and d["chip"] == "Neoverse V3", "exact build: Neoverse V3 ... kernel fixed (build)")
    for bin_, tag in ((a.a64, "arm64 dual"), (a.a64_rt, "arm64 rt")):
        model_run(run_max, bin_, a.model, ["--midr", "0x410fd840"], tag + " Q8 model")
        model_run(run_max, bin_, a.q4_model, ["--midr", "0x413fd0c1"], tag + " Q4 model")
        model_run(run_max, bin_, a.q4_model, ["--midr", "0x413fd0c1", "--kernel", "il16sdot", "--q4-kernel", "q4r1"],
                  tag + " Q4 model, forced")
    if a.a64_exact:
        model_run(run_max, a.a64_exact, a.model, [], "arm64 exact")
    rc, so, se = run(run_max, a.a64, [])
    check(rc == 1 and "cpu: " not in so + se, "arm64: no model and no --cpu-info: usage, no line")


def x86_expect(runner):
    """Maker, family, model and features as /proc/cpuinfo has them (native)."""
    if runner or not os.path.exists("/proc/cpuinfo"):
        return None
    t = open("/proc/cpuinfo").read().split("\n\n")[0]
    g = lambda k: (re.search(r"^%s\s*:\s*(.*)$" % k, t, re.M) or [None, ""])[1]
    flags = g("flags").split()
    maker = {"GenuineIntel": "Intel", "AuthenticAMD": "AMD", "HygonGenuine": "Hygon"}.get(g("vendor_id"), "unknown")
    feats = [n for n, need in (("avx2", ["avx2"]), ("avx512", ["avx512f", "avx512dq", "avx512bw", "avx512vl"]),
                               ("avx512vnni", ["avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512_vnni"]),
                               ("amx", ["amx_tile", "amx_int8"])) if all(f in flags for f in need)]
    return maker, "fam %s model %s" % (g("cpu family"), g("model")), feats


def test_x86(a):
    exp = x86_expect(a.x86_run)
    for bin_, tag in ((a.x86, "x86"), (a.x86_q35, "x86 qwen35")):
        if not bin_:
            continue
        d = cpu_info(a.x86_run, bin_, [], tag)
        if not d:
            continue
        check(d["arch"] == "x86-64" and d["kw"] == "kernel" and d["why"] == "features",
              "%s: x86-64, one kernel, features (%s)" % (tag, d["why"]))
        if exp:
            check((d["chip"], d["id"], d["features"]) == exp,
                  "%s: maker, family/model and features as /proc/cpuinfo (%s)" % (tag, exp))
        vnni = "avx512vnni" in d["features"]
        k = d["kernels"][0]
        check(k in ("avx2", "vnni", "vnni-avx2", "amx-vnni", "amx-avx2") and (k == "avx2") == (not vnni),
              "%s: the automatic kernel %s fits the features" % (tag, k))
        d2 = cpu_info(a.x86_run, bin_, ["--kernel", "avx2"], tag + " --kernel avx2")
        check(d2 and d2["kernels"] == ["avx2"] and d2["why"] == "forced", "%s: --kernel avx2: avx2, forced" % tag)
        d3 = cpu_info(a.x86_run, bin_, ["--kernel", "vnni"], tag + " --kernel vnni")
        want = (["vnni"], "forced") if vnni else (["avx2"], "fallback: no avx512vnni")
        check(d3 and (d3["kernels"], d3["why"]) == want, "%s: --kernel vnni -> %s" % (tag, want))
        d4 = cpu_info(a.x86_run, bin_, ["--kernel", "il8mmla"], tag + " --kernel il8mmla")
        check(d4 and d4["why"] == "features", "%s: --kernel il8mmla (an ARM name) keeps the automatic choice" % tag)
        if a.x86_run_novnni:
            d5 = cpu_info(a.x86_run_novnni, bin_, ["--kernel", "vnni"], tag + " no VNNI")
            check(d5 and d5["kernels"] == ["avx2"] and d5["why"] == "fallback: no avx512vnni"
                  and "avx512vnni" not in d5["features"],
                  "%s on a CPU without AVX-512 VNNI (%s): --kernel vnni -> avx2, fallback: no avx512vnni"
                  % (tag, a.x86_run_novnni))
    if a.x86:
        model_run(a.x86_run, a.x86, a.model, [], "x86 Q8 model")
        model_run(a.x86_run, a.x86, a.q4_model, ["--kernel", "avx2"], "x86 Q4 model, --kernel avx2")
        rc, so, se = run(a.x86_run, a.x86, [])
        check(rc == 1 and "cpu: " not in so + se, "x86: no model and no --cpu-info: usage, no line")


def cmd_line(a):
    for l in DOC_EXAMPLES:
        check(parse(l) is not None, "grammar takes %r" % l)
    for l in NOT_LINES:
        check(parse(l) is None, "grammar refuses %r" % l)
    if a.a64:
        test_arm(a)
    if a.x86:
        test_x86(a)
    print("cpu_line_test line: %d failure(s)" % fails)
    return 1 if fails else 0


def cmd_bench(a):
    env = dict(os.environ)
    if a.run:
        env["TIE_ENGINE_RUN"] = a.run
    base = [sys.executable, a.tie, "chip", "--engine", a.engine]
    p = subprocess.run(base, capture_output=True, text=True, env=env, timeout=600)
    d = parse(p.stdout.rstrip("\n")) if p.stdout.count("\n") == 1 else None
    check(p.returncode == 0 and d is not None, "tie chip: the line (%r)" % (p.stdout + p.stderr)[-300:])
    if not d:
        return 1
    p_line = p.stdout.rstrip("\n")
    p = subprocess.run(base + ["--bench", "-m", a.model, "-n", "4", "-t", "1", "2", "-r", "2"], capture_output=True,
                       text=True, env=env, timeout=7200)
    body = p.stdout
    check(p.returncode == 0, "tie chip --bench: exit 0 (%s)" % p.stderr.strip()[-300:])
    check(re.search(r"^tie: [0-9]+ runs \([0-9]+ settings x 2 rounds\), about [0-9]+ (min|s)", p.stderr, re.M) is not None,
          "--bench: an estimate of the runs and time up front")
    num = r"([0-9.]+) \(([0-9.]+)-([0-9.]+)\)"
    timed = re.findall(r"^\| ([0-9]+) \| (.+?) \| (.+?) \| " + num + r" \| " + num + r" \| (.*) \|$", body, re.M)
    refused = re.findall(r"^\| ([0-9]+) \| `(.+?)` \| refused \|\s*\|\s*\| (.*) \|$", body, re.M)
    n_forced = 12 if d["arch"] == "arm64" else 2       # Q8 x Q4 kernels (a Q4 model); avx2, vnni
    for t in ("1", "2"):
        r = [x for x in timed if x[0] == t]
        rf = [x for x in refused if x[0] == t]
        pick = r[0] if r and "engine's pick" in r[0][1] else None
        # a forced combination that names the pick's kernels is the pick: left out
        same = d["arch"] == "arm64" or (pick is not None and pick[2] in ("avx2", "vnni"))
        check(pick is not None and len(r) + len(rf) == n_forced + (0 if same else 1),
              "--bench %s thread(s): the pick and the %d forced runs but the pick's own (%d timed, %d refused)"
              % (t, n_forced, len(r), len(rf)))
        check(pick is not None and all(x[2] != pick[2] for x in r[1:]),
              "--bench %s thread(s): no forced run with the pick's kernels" % t)
        check(all(re.fullmatch(r"`[0-9a-f]{12}`", x[9]) and 0 < float(x[4]) <= float(x[3]) <= float(x[5])
                  and 0 < float(x[7]) <= float(x[6]) <= float(x[8]) for x in r),
              "--bench %s thread(s): median within the rounds' range, a checksum on every run" % t)
        if d["arch"] == "arm64":
            if "i8mm" in d["features"]:
                check(not any("il8mmla" in x[1] for x in rf), "--bench: il8mmla runs where i8mm is there")
            else:
                check(sum("il8mmla" in x[1] for x in rf) == 2 and not any("il8mmla" in x[1] for x in r),
                      "--bench: il8mmla refused without i8mm")
    check("- 2 rounds, settings interleaved" in body, "--bench: the rounds named in the report")
    m = re.search(r"^- engine: (.*)$", body, re.M)
    check(m is not None and "archive/" not in m.group(1)
          and re.search(r"commit (v[^ ,]+|[0-9a-f]{7,40}(-dirty)?)(,|$)", m.group(1)) is not None,
          "--bench: the commit is a release tag or a hash (%s)" % (m and m.group(1)))
    check(re.search(r"^All checksums equal: yes$", body, re.M) is not None, "--bench: all checksums equal: yes")
    m = re.search(r"### Chip\n\n```\n(.*)\n```", body)
    check(m is not None and m.group(1) == p_line, "--bench: the issue body holds tie chip's line")
    check("### /proc/cpuinfo" in body and "### Recommendation" in body and "- engine: " in body
          and "- model: " in body, "--bench: cpuinfo, engine, model and recommendation sections")
    sys.stdout.write(body)
    print("cpu_line_test bench: %d failure(s)" % fails)
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("line")
    l.add_argument("--a64")
    l.add_argument("--a64-rt")
    l.add_argument("--a64-exact")
    l.add_argument("--run", default="")
    l.add_argument("--run-noi8mm", default="")
    l.add_argument("--x86")
    l.add_argument("--x86-q35")
    l.add_argument("--x86-run", default="")
    l.add_argument("--x86-run-novnni", default="")
    l.add_argument("--model", required=True)
    l.add_argument("--q4-model", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--tie", default=TIE)
    b.add_argument("--engine", required=True)
    b.add_argument("--run", default="")
    b.add_argument("--model", required=True)
    a = ap.parse_args()
    if a.cmd == "line" and a.a64 and not a.a64_rt:
        a.a64_rt = a.a64
    return cmd_line(a) if a.cmd == "line" else cmd_bench(a)


if __name__ == "__main__":
    sys.exit(main())

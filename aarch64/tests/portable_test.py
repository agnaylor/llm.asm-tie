#!/usr/bin/env python3
"""portable_test.py -- the ARMv8.0 build (A64_PORTABLE=1) on every kind of model.

  portable_test.py --exact BIN --fast BIN --models DIR --gguf DIR
                   [--run "qemu-aarch64 -cpu cortex-a72"] [--objdump aarch64-linux-gnu-objdump]

DIR of --models: the synthetic .asmbin files of gen_synth_model.py; of --gguf:
the files of gen_gguf.py. Python 3 stdlib only.

Run under a CPU model without dotprod and LSE (qemu-aarch64 -cpu cortex-a72),
or on such a CPU, an instruction of a later architecture ends the process with
SIGILL, which is a failure here. The checks:

1. Q8_0 models (.asmbin with fp16 and with fp32 scales, GGUF, a Qwen3.5-shaped
   GGUF): both builds run them, at one thread and at three.
2. Models with Q4_0 or Q4_K matrices (.asmbin v3 and v4 flags, GGUF files with
   Q4_K tensors, Qwen3-shaped and Qwen3.5-shaped): the fast build runs them;
   the exact build, whose Q4 kernels need sdot, refuses each at load with one
   line and exit status 2, and prints nothing else.
3. With --objdump, on the objects next to the binaries: no dotprod, i8mm or
   LSE instruction in any, except sdot in the exact build's two Q4 kernels,
   which the refusal keeps it out of.
"""
import argparse
import glob
import os
import re
import shlex
import subprocess
import sys

REFUSAL = b"error: this A64_PORTABLE build supports Q8_0 weights only (Q4_0/Q4_K need SDOT)\n"
Q8 = ["synth-s1-v2.asmbin", "synth-s3-v1.asmbin", "synth-g1.gguf", "synth-g3-q6k.gguf", "synth-q1.gguf"]
Q4 = ["synth-q0-q40e.asmbin", "synth-q2-q40.asmbin", "synth-q1-q4k.asmbin", "synth-q1-mixk.asmbin",
      "synth-g2-q4k.gguf", "synth-g4-mix.gguf", "synth-q6-q4k.gguf", "synth-q3-q4km.gguf"]
# instructions the ARMv8.0 build must not reach: dotprod, i8mm, LSE atomics
LATER = re.compile(r"^(sdot|udot|usdot|smmla|ummla|usmmla|cas[a-z]*|swp[a-z]*|"
                   r"ld(add|clr|eor|set|smax|smin|umax|umin)[a-z]*|"
                   r"st(add|clr|eor|set|smax|smin|umax|umin)[a-z]*)$")
Q4_KERNELS = {"matmul_q4_0_range", "matmul_q4k_range"}


def later_instructions(objdump, binary):
    """{symbol: {mnemonic: count}} for the instructions of a later architecture"""
    out = subprocess.run(shlex.split(objdump) + ["-d", binary], capture_output=True, check=True).stdout.decode()
    found, sym = {}, "?"
    for line in out.splitlines():
        m = re.match(r"^[0-9a-f]+ <([^>]+)>:$", line)
        if m:
            sym = m.group(1)
            continue
        f = line.split("\t")
        if len(f) >= 3 and LATER.match(f[2].strip()):
            d = found.setdefault(sym, {})
            d[f[2].strip()] = d.get(f[2].strip(), 0) + 1
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", required=True)
    ap.add_argument("--fast", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--objdump", default="")
    a = ap.parse_args()
    runner = shlex.split(a.run)
    fails = []

    def check(desc, ok, detail=""):
        print("%s  %s" % ("PASS" if ok else "FAIL", desc))
        if not ok:
            fails.append(desc)
            if detail:
                print("    " + detail[-600:].replace("\n", "\n    "))

    def path(f):
        return os.path.join(a.gguf if f.endswith(".gguf") else a.models, f)

    def run(binary, f, t):
        p = subprocess.run(runner + [binary, "-m", path(f), "-p", "hello world", "-n", "4", "-t", str(t),
                                     "--print-tokens"], stdin=subprocess.DEVNULL, capture_output=True, timeout=1800)
        # a signal: negative from a native run, 128 + n from the emulator
        return p, p.returncode < 0 or p.returncode >= 128

    for f in Q8 + Q4:
        if not os.path.exists(path(f)):
            sys.exit("missing %s" % path(f))
    for name, binary in (("exact", a.exact), ("fast", a.fast)):
        for f in Q8 + Q4:
            for t in (1, 3):
                p, sig = run(binary, f, t)
                err = p.stderr.decode(errors="replace")
                if name == "exact" and f in Q4:
                    check("%s %s -t %d: refused with the Q4 line, exit 2" % (name, f, t),
                          not sig and p.returncode == 2 and p.stdout == b"" and p.stderr == REFUSAL,
                          "rc %d\n%s" % (p.returncode, err))
                else:
                    check("%s %s -t %d: runs" % (name, f, t),
                          not sig and p.returncode == 0 and b"GEN_TOKENS:" in p.stderr and len(p.stdout) > 0,
                          "rc %d\n%s" % (p.returncode, err))
    if a.objdump:
        # the objects (the binaries are stripped): those every binary links, and each build's matmul.o
        d = os.path.dirname(os.path.dirname(os.path.abspath(a.exact)))
        common = {}
        for o in sorted(glob.glob(os.path.join(d, "*.o"))):
            for sym, v in later_instructions(a.objdump, o).items():
                common[os.path.basename(o) + ":" + sym] = v
        check("objects of both builds: no dotprod, i8mm or LSE instruction", not common, repr(common))
        got = later_instructions(a.objdump, os.path.join(os.path.dirname(os.path.abspath(a.fast)), "matmul.o"))
        check("fast matmul.o: no dotprod or i8mm instruction", not got, repr(got))
        got = later_instructions(a.objdump, os.path.join(os.path.dirname(os.path.abspath(a.exact)), "matmul.o"))
        ok = set(got) == Q4_KERNELS and all(set(v) == {"sdot"} for v in got.values())
        check("exact matmul.o: sdot in matmul_q4_0_range and matmul_q4k_range only", ok, repr(got))
    print("portable_test: %s" % ("%d FAILED" % len(fails) if fails else "ALL PASS"))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""portable_test.py -- the ARMv8.0 build (A64_PORTABLE=1) on every kind of model.

  portable_test.py --exact BIN --fast BIN --models DIR --gguf DIR
                   [--run "qemu-aarch64 -cpu cortex-a72"] [--objdump aarch64-linux-gnu-objdump]
                   [--ref-exact BIN [--ref-run CMD]]

DIR of --models: the synthetic .asmbin files of gen_synth_model.py; of --gguf:
the files of gen_gguf.py. Python 3 stdlib only.

Run under a CPU model without dotprod and LSE (qemu-aarch64 -cpu cortex-a72),
or on such a CPU, an instruction of a later architecture ends the process with
SIGILL, which is a failure here. The checks:

1. Q8_0 models (.asmbin with fp16 and with fp32 scales, GGUF, a Qwen3.5-shaped
   GGUF) and models with Q4_0 or Q4_K matrices (.asmbin v3 and v4 flags, Q4_0
   slots of a Qwen3.5 .asmbin, GGUF files with Q4_K tensors, Qwen3-shaped and
   Qwen3.5-shaped): both builds run them, at one thread and at three.
2. With --ref-exact (the default exact build, run with --ref-run): the ARMv8.0
   exact build prints its stdout, stderr (timings masked) and logits
   (--dump-logits), byte for byte, for every model and thread count.
3. With --objdump, on the objects next to the binaries: no dotprod, i8mm or
   LSE instruction in any.
"""
import argparse
import glob
import hashlib
import os
import re
import shlex
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e  # noqa: E402

Q8 = ["synth-s1-v2.asmbin", "synth-s3-v1.asmbin", "synth-g1.gguf", "synth-g3-q6k.gguf", "synth-q1.gguf"]
Q4 = ["synth-q0-q40e.asmbin", "synth-q2-q40.asmbin", "synth-q1-q4k.asmbin", "synth-q1-mixk.asmbin",
      "synth-g2-q4k.gguf", "synth-g4-mix.gguf", "synth-q6-q4k.gguf", "synth-q3-q4km.gguf"]
# Qwen3.5 .asmbin with Q4_0 slots (flags2 EXT_QUANT), from the Qwen3.5 fixtures when given
Q35_Q4 = ["synth-q6-v3-q40.asmbin", "synth-q4-v3-q40.asmbin"]
# instructions the ARMv8.0 build must not reach: dotprod, i8mm, LSE atomics
LATER = re.compile(r"^(sdot|udot|usdot|smmla|ummla|usmmla|cas[a-z]*|swp[a-z]*|"
                   r"ld(add|clr|eor|set|smax|smin|umax|umin)[a-z]*|"
                   r"st(add|clr|eor|set|smax|smin|umax|umin)[a-z]*)$")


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
    ap.add_argument("--q35-models", default="", help="DIR of the Qwen3.5 fixtures (Q4_0 slots)")
    ap.add_argument("--ref-exact", default="", help="the default exact build: same bytes required")
    ap.add_argument("--ref-run", default="")
    a = ap.parse_args()
    runner = shlex.split(a.run)
    q35 = Q35_Q4 if a.q35_models else []
    fails = []

    def check(desc, ok, detail=""):
        print("%s  %s" % ("PASS" if ok else "FAIL", desc))
        if not ok:
            fails.append(desc)
            if detail:
                print("    " + detail[-600:].replace("\n", "\n    "))

    def path(f):
        if f in Q35_Q4:
            return os.path.join(a.q35_models, f)
        return os.path.join(a.gguf if f.endswith(".gguf") else a.models, f)

    tmp = tempfile.mkdtemp(prefix="portable_test.")

    def run(binary, f, t, run_with=runner):
        dump = os.path.join(tmp, "logits")
        if os.path.exists(dump):
            os.unlink(dump)
        p = subprocess.run(run_with + [binary, "-m", path(f), "-p", "hello world", "-n", "4", "-t", str(t),
                                       "--print-tokens", "--dump-logits", dump],
                           stdin=subprocess.DEVNULL, capture_output=True, timeout=1800)
        logits = open(dump, "rb").read() if os.path.exists(dump) else b""
        # a signal: negative from a native run, 128 + n from the emulator
        return p, p.returncode < 0 or p.returncode >= 128, logits

    models = Q8 + Q4 + q35
    for f in models:
        if not os.path.exists(path(f)):
            sys.exit("missing %s" % path(f))
    for name, binary in (("exact", a.exact), ("fast", a.fast)):
        for f in models:
            for t in (1, 3):
                p, sig, logits = run(binary, f, t)
                err = p.stderr.decode(errors="replace")
                check("%s %s -t %d: runs" % (name, f, t),
                      not sig and p.returncode == 0 and b"GEN_TOKENS:" in p.stderr and len(p.stdout) > 0
                      and len(logits) > 0, "rc %d\n%s" % (p.returncode, err))
                if name == "exact" and a.ref_exact:
                    r, rsig, rlogits = run(a.ref_exact, f, t, shlex.split(a.ref_run))
                    same = (not rsig and r.returncode == p.returncode and r.stdout == p.stdout
                            and e2e.mask_timing(r.stderr)[0] == e2e.mask_timing(p.stderr)[0]
                            and rlogits == logits)
                    check("exact %s -t %d: the default exact build's bytes (logits %s)"
                          % (f, t, hashlib.sha256(logits).hexdigest()[:12]), same,
                          "rc %d / %d, logits %s / %s" % (p.returncode, r.returncode,
                                                         hashlib.sha256(logits).hexdigest()[:12],
                                                         hashlib.sha256(rlogits).hexdigest()[:12]))
    if a.objdump:
        # the objects (the binaries are stripped): those every binary links, and each build's matmul.o
        d = os.path.dirname(os.path.dirname(os.path.abspath(a.exact)))
        common = {}
        for o in sorted(glob.glob(os.path.join(d, "*.o"))):
            for sym, v in later_instructions(a.objdump, o).items():
                common[os.path.basename(o) + ":" + sym] = v
        check("objects of both builds: no dotprod, i8mm or LSE instruction", not common, repr(common))
        for name, binary in (("fast", a.fast), ("exact", a.exact)):
            got = later_instructions(a.objdump, os.path.join(os.path.dirname(os.path.abspath(binary)), "matmul.o"))
            check("%s matmul.o: no dotprod or i8mm instruction" % name, not got, repr(got))
    print("portable_test: %s" % ("%d FAILED" % len(fails) if fails else "ALL PASS"))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

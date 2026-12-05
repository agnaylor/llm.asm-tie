#!/usr/bin/env python3
"""The default A64 build carries both matmul builds (aarch64/mmdual.s).

Checks, per model, prompt and thread count:
  1. no flag and --exact give the bytes of the one-mode exact build;
  2. --fast gives the bytes of the one-mode fast build (also with
     --no-q4k-batch);
  3. --fast-prompt gives --fast's bytes (the logits after the prompt, at
     every prompt position, and the output), the same at -t 1, 2 and 3; on
     Q8_0-only files --fast gives --exact --kv f16's bytes (one arithmetic in every
     mode, docs/VERIFICATION.md "What exact means"); Q4_K prompt chunks
     give the same bytes on every CPU (q4kb, q4kpm, q4kp, q4kq);
  4. the one-mode builds refuse the other modes (exit 1).

  dual_test.py --dual build/a64/asm-llm --exact build/a64/exact/asm-llm \\
      --fast build/a64/fast/asm-llm --models DIR [--run "qemu-aarch64"]
"""
import argparse
import os
import shlex
import subprocess
import sys
import tempfile

PROMPTS = {
    "1tok": "a",
    "short": "hello world this is a test of the prompt and some more words to read",
    "long": " ".join("the quick brown fox %d jumps over the lazy dog, then reads line %d." % (i, i * 7)
                     for i in range(20)),
}
FAILS = []


def run(a, binary, model, args, dump_all=False):
    with tempfile.TemporaryDirectory() as d:
        lf = os.path.join(d, "l.f32")
        argv = shlex.split(a.run) + [binary, "-m", model] + args
        argv += ["--dump-all-logits" if dump_all else "--dump-logits", lf]
        p = subprocess.run(argv, capture_output=True, timeout=a.timeout)
        logits = open(lf, "rb").read() if os.path.exists(lf) else b""
    return p.returncode, p.stdout, logits, p.stderr


def check(what, ok):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def q4_model(path):
    with open(path, "rb") as f:
        h = f.read(64)
    return h[:4] == b"ASML" and int.from_bytes(h[4:8], "little") >= 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dual", required=True)
    ap.add_argument("--exact", required=True)
    ap.add_argument("--fast", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--model", action="append", help="model file names (default: every synth-*.asmbin)")
    a = ap.parse_args()
    names = a.model or sorted(n for n in os.listdir(a.models) if n.startswith("synth-") and n.endswith(".asmbin"))
    for name in names:
        m = os.path.join(a.models, name)
        q4 = q4_model(m)
        print(name + (" (v3)" if q4 else ""), flush=True)
        for pn, prompt in PROMPTS.items():
            base = ["-p", prompt, "-n", "24", "-t", "2"]
            ref_x = run(a, a.exact, m, base)
            if ref_x[0] != 0:
                check("%s %s: exact build exit %d: %s" % (name, pn, ref_x[0], ref_x[3][-200:]), False)
                continue
            for flags in ([], ["--exact"]):
                r = run(a, a.dual, m, base + flags)
                check("%s %s dual %s = exact build" % (name, pn, " ".join(flags) or "(default)"),
                      r[:3] == ref_x[:3])
            for extra in ([], ["--no-q4k-batch"]):
                ref_f = run(a, a.fast, m, base + extra)
                r = run(a, a.dual, m, base + ["--fast"] + extra)
                check("%s %s dual --fast %s= fast build" % (name, pn, " ".join(extra) + " " if extra else ""),
                      r[:3] == ref_f[:3])
            fflags = ["--fast"]
            fref = run(a, a.dual, m, base + fflags)
            outs = []
            for t in ("1", "2", "3"):
                r = run(a, a.dual, m, ["-p", prompt, "-n", "24", "-t", t, "--fast-prompt"])
                outs.append(r[:3])
                check("%s %s --fast-prompt -t %s: prompt logits = --fast's" % (name, pn, t), r[2] == fref[2])
            check("%s %s --fast-prompt: same bytes at -t 1, 2, 3" % (name, pn), outs[0] == outs[1] == outs[2])
            ra = run(a, a.dual, m, base + ["--fast-prompt"], dump_all=True)
            fa = run(a, a.dual, m, base + fflags, dump_all=True)
            check("%s %s --fast-prompt: logits at every prompt position = --fast's" % (name, pn), ra[2] == fa[2])
            check("%s %s --fast-prompt output = --fast's" % (name, pn), outs[1] == fref[:3])
            if not q4:
                # the KV cache is 16-bit with --fast, 32-bit with --exact
                check("%s %s --fast = --exact --kv f16 (Q8_0)" % (name, pn),
                      fref[:3] == run(a, a.dual, m, base + ["--exact", "--kv", "f16"])[:3])
                check("%s %s --fast --kv f32 = --exact (Q8_0)" % (name, pn),
                      run(a, a.dual, m, base + ["--fast", "--kv", "f32"])[:3] == ref_x[:3])
    m = os.path.join(a.models, names[0])
    for b, bad in ((a.exact, "--fast"), (a.exact, "--fast-prompt"), (a.fast, "--exact"), (a.fast, "--fast-prompt")):
        r = run(a, b, m, ["-p", "a", "-n", "1", bad])
        check("%s refuses %s (exit 1)" % (os.path.basename(os.path.dirname(b)) + "/asm-llm", bad),
              r[0] == 1 and b"one mode" in r[3])
    for b, good in ((a.exact, "--exact"), (a.fast, "--fast")):
        r = run(a, b, m, ["-p", "a", "-n", "1", good])
        check("%s takes %s" % (os.path.basename(os.path.dirname(b)) + "/asm-llm", good), r[0] == 0)
    print("dual_test: %d failure(s)" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

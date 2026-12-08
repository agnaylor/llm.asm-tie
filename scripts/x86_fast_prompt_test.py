#!/usr/bin/env python3
"""x86 --fast-prompt and --fast on Q8_0 models: the exact arithmetic in every mode.

Checks, per model and prompt (prompts of 1 token up to past two 128-token
chunks, so AMX groups of 16 tokens, partial groups and chunk ends all occur):
  1. the logits after the prompt (--dump-logits) are --fast's, byte for byte;
  2. so are the logits at every prompt position (--dump-all-logits, which
     reads the prompt one token at a time through the 1-token kernels);
  3. stdout and the logits are the same at -t 1, 2 and 3, and with --no-batch;
  4. with --kernel vnni (no AMX) and --kernel avx2, the same bytes as with AMX;
  5. a two-turn --chat: the same bytes at -t 1 and 3, and with --no-batch;
  6. --exact, --fast and --fast-prompt, and --exact with the AVX2 kernels,
     generate the same tokens with the same --kv: Q8_0 matrices have one arithmetic in every
     mode (docs/VERIFICATION.md "What exact means").
Needs a CPU with AVX-512 VNNI; AMX is used where the CPU has it.

  x86_fast_prompt_test.py --bin build/asm-llm --models DIR
"""
import argparse
import os
import subprocess
import sys
import tempfile

PROMPTS = {
    "1tok": "a",
    "short": "hello world this is a test of the prompt and some more words to read",
    "long": " ".join("the quick brown fox %d jumps over the lazy dog, then reads line %d of the book." % (i, i * 7)
                     for i in range(24)),
}
MODELS = ["synth-s1-v1.asmbin", "synth-s1-v2.asmbin", "synth-s2-v2.asmbin", "synth-s4-v1.asmbin",
          "synth-s5-v1.asmbin", "synth-s5-v2.asmbin"]
FAILS = []


def run(a, model, args, stdin=None):
    with tempfile.TemporaryDirectory() as d:
        lf = os.path.join(d, "l.f32")
        argv = [a.bin, "-m", model] + args
        if "--dump-all-logits" not in args:
            argv += ["--dump-logits", lf]
        else:
            argv[argv.index("--dump-all-logits") + 1] = lf
        p = subprocess.run(argv, input=stdin, capture_output=True, timeout=a.timeout)
        logits = open(lf, "rb").read() if os.path.exists(lf) else b""
    if p.returncode != 0:
        FAILS.append("%s %s: exit %d: %s" % (os.path.basename(model), " ".join(args), p.returncode,
                                             p.stderr.decode(errors="replace")[-300:]))
    toks = [l for l in p.stderr.decode(errors="replace").splitlines() if l.startswith("GEN_TOKENS")]
    return p.stdout, logits, toks


def same(what, x, y):
    if x != y:
        FAILS.append(what)
        print("  FAIL", what, flush=True)
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/asm-llm")
    ap.add_argument("--models", required=True)
    ap.add_argument("--timeout", type=float, default=300.0)
    a = ap.parse_args()
    n = 0
    for mf in MODELS:
        m = os.path.join(a.models, mf)
        if not os.path.exists(m):
            sys.exit("x86_fast_prompt_test: %s missing" % m)
        for pn, p in PROMPTS.items():
            base = ["-p", p, "--raw", "-n", "12", "--print-tokens"]
            tag = "%s/%s" % (mf, pn)
            fo, fl, _ = run(a, m, ["--fast", "-t", "2"] + base)
            ref = run(a, m, ["--fast-prompt", "-t", "2"] + base)
            same(tag + ": prompt logits are --fast's", ref[1], fl)
            for extra in (["-t", "1"], ["-t", "3"], ["-t", "2", "--no-batch"], ["-t", "2", "--kernel", "vnni"],
                          ["-t", "2", "--kernel", "avx2"]):
                r = run(a, m, ["--fast-prompt"] + extra + base)
                same(tag + ": %s stdout" % " ".join(extra), r[0], ref[0])
                same(tag + ": %s logits" % " ".join(extra), r[1], ref[1])
                same(tag + ": %s tokens" % " ".join(extra), r[2], ref[2])
            da = ["-p", p, "--raw", "-n", "1", "-t", "2", "--dump-all-logits", "X"]
            same(tag + ": every prompt position is --fast's",
                 run(a, m, ["--fast-prompt"] + da)[1], run(a, m, ["--fast"] + da)[1])
            n += 1
        chat = b"what is two plus two\nand three more\n"
        cbase = ["--chat", "--raw", "-n", "10", "-c", "400"]
        c1 = run(a, m, ["--fast-prompt", "-t", "1"] + cbase, stdin=chat)
        for extra in (["-t", "3"], ["-t", "2", "--no-batch"]):
            c = run(a, m, ["--fast-prompt"] + extra + cbase, stdin=chat)
            same("%s/chat: %s stdout" % (mf, " ".join(extra)), c[0], c1[0])
            same("%s/chat: %s logits" % (mf, " ".join(extra)), c[1], c1[1])
    # 6: one arithmetic in every mode
    m = os.path.join(a.models, "synth-s5-v2.asmbin")
    g = ["-p", PROMPTS["short"], "--raw", "-n", "40", "-t", "2", "--print-tokens"]
    for kv in ("f32", "f16"):       # the same KV cache precision in each mode
        te = run(a, m, ["--exact", "--kv", kv] + g)
        for mode in (["--fast"], ["--fast-prompt"], ["--exact", "--kernel", "avx2"]):
            r = run(a, m, mode + ["--kv", kv] + g)
            same("generated tokens %s --kv %s are --exact's" % (" ".join(mode), kv), r[2], te[2])
            same("stdout %s --kv %s is --exact's" % (" ".join(mode), kv), r[0], te[0])
    if FAILS:
        print("x86_fast_prompt_test: %d FAILED" % len(FAILS), file=sys.stderr)
        for f in FAILS:
            print("  " + f, file=sys.stderr)
        return 1
    print("x86_fast_prompt_test: %d model/prompt cases and %d chats pass" % (n, len(MODELS)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

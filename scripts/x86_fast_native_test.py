#!/usr/bin/env python3
"""x86 --fast-native on the synthetic GGUF files: the bytes do not depend on threads.

--fast-native is --fast-prompt, and generating reads a GGUF file's Q6_K
matrices (and q|k|v groups whose attn_q and attn_k are Q4_K and attn_v Q6_K)
as the file's rows. Checks, per Qwen3-family file of gguf.json ("good" and
"mixed"; tests/gen_gguf.py) and prompt (1 token, a short one, one past two
128-token chunks):
  1. stdout, the prompt logits and the generated tokens are the same at -t 1,
     2 and 3, and with --kernel vnni (no AMX) and --kernel avx2;
  2. so are the logits at every prompt position (--dump-all-logits) at -t 1
     and 3;
  3. a file with no Q6_K matrix gives --fast-prompt's bytes;
  4. a two-turn --chat: the same bytes at -t 1 and 3.
The ARM engine's bytes are checked against these by test-arch-parity.
Needs a CPU with AVX-512 VNNI; AMX is used where the CPU has it.

  x86_fast_native_test.py --bin build/asm-llm --dir build/gguf
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_to_asmbin  # noqa: E402

PROMPTS = {
    "1tok": "a",
    "short": "hello world this is a test of the prompt and some more words to read",
    "long": " ".join("the quick brown fox %d jumps over the lazy dog, then reads line %d of the book." % (i, i * 7)
                     for i in range(24)),
}
Q6_K = 14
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
    ap.add_argument("--dir", required=True)
    ap.add_argument("--timeout", type=float, default=300.0)
    a = ap.parse_args()
    files = json.load(open(os.path.join(a.dir, "gguf.json")))
    n = 0
    for name in files["good"] + files.get("mixed", []):
        m = os.path.join(a.dir, name)
        gf = gguf_to_asmbin.GGUF(m)
        if gf.kv.get("general.architecture") == b"qwen35":
            continue
        q6 = any(t[1] == Q6_K for t in gf.tensors.values())
        for pn, p in PROMPTS.items():
            base = ["-p", p, "--raw", "-n", "12", "--print-tokens"]
            tag = "%s/%s" % (name, pn)
            ref = run(a, m, ["--fast-native", "-t", "2"] + base)
            for extra in (["-t", "1"], ["-t", "3"], ["-t", "2", "--kernel", "vnni"],
                          ["-t", "2", "--kernel", "avx2"]):
                r = run(a, m, ["--fast-native"] + extra + base)
                same(tag + ": %s stdout" % " ".join(extra), r[0], ref[0])
                same(tag + ": %s logits" % " ".join(extra), r[1], ref[1])
                same(tag + ": %s tokens" % " ".join(extra), r[2], ref[2])
            da = ["-p", p, "--raw", "-n", "1", "--dump-all-logits", "X"]
            same(tag + ": every prompt position, -t 1 and 3",
                 run(a, m, ["--fast-native", "-t", "1"] + da)[1], run(a, m, ["--fast-native", "-t", "3"] + da)[1])
            if not q6:
                fp = run(a, m, ["--fast-prompt", "-t", "2"] + base)
                same(tag + ": no Q6_K matrix: --fast-prompt's bytes", (ref[0], ref[1], ref[2]), fp)
            n += 1
        chat = b"what is two plus two\nand three more\n"
        cbase = ["--chat", "-n", "10", "-c", "400"]
        c1 = run(a, m, ["--fast-native", "-t", "1"] + cbase, stdin=chat)
        c3 = run(a, m, ["--fast-native", "-t", "3"] + cbase, stdin=chat)
        same("%s/chat: -t 3 stdout" % name, c3[0], c1[0])
        same("%s/chat: -t 3 logits" % name, c3[1], c1[1])
    if FAILS:
        print("x86_fast_native_test: %d FAILED" % len(FAILS), file=sys.stderr)
        for f in FAILS:
            print("  " + f, file=sys.stderr)
        return 1
    print("x86_fast_native_test: %d file/prompt cases pass" % n)
    return 0


if __name__ == "__main__":
    sys.exit(main())

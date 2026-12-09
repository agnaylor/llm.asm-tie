#!/usr/bin/env python3
"""moe_test.py -- the engine on mixture-of-experts GGUF files (qwen35moe).

  moe_test.py --bin build/a64/exact/asm-llm [--bin build/a64/fast/asm-llm ...]
              --dir build/moe [--run "qemu-aarch64 -cpu max"] [--quick]

On the files gen_moe_gguf.py wrote (DIR/moe.json):
  ref      every binary's logits against the numpy forward pass of
           scripts/gguf_ref.py (qwen35moe: router, top-k with ties to the lower
           expert id, the experts, the shared expert and its gate): every
           prompt within 2e-2 of the logit spread with the same most likely
           token wherever the reference's lead is clear, and at least half the
           one-token prompts within 1e-5 (an int8 rounding that falls the other
           way, at the engine's own exp in silu, moves a prompt to about 1e-2,
           as in the Qwen3.5 tests)
  routes   the experts the engine picks (--dump-experts): the reference's,
           in rank order, in every layer where the logits agree to 1e-5; at
           least 90% of the (token, layer) sets elsewhere
  threads  the same bytes (logits and text) at 1, 3, 8 and 17 threads
  modes    a chat prompt of two chunks read in chunks (the default) gives the
           last logits and the text of one token at a time (--dump-all-logits)
  bad      each refusal prints its line, exit status 2
Prints one line per check and "moe_test: ok" or "moe_test: FAIL".
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import eval_quant  # noqa: E402
import gguf_ref  # noqa: E402

ONE = [[5], [1000], [1200], [77], [198], [10001]]     # 1000, 1200, 77: the tied router rows in layer 0
LONG = [5, 1000, 1200, 198, 2000, 3000, 77, 10000, 10001, 10002, 3, 4, 5, 6]


def tag(b):
    return os.path.join(os.path.basename(os.path.dirname(b)), os.path.basename(b))


def run(cmd, run_prefix):
    return subprocess.run(run_prefix + cmd, capture_output=True)


def logits(binp, model, toks, threads, run_prefix, experts=None):
    with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as f:
        path = f.name
    try:
        r = run([binp, "-m", model, "--raw", "--tokens", ",".join(map(str, toks)), "-n", "4", "-t", str(threads),
                 "--dump-all-logits", path] + (["--dump-experts", experts] if experts else []), run_prefix)
        if r.returncode:
            raise SystemExit("%s failed: %s" % (binp, r.stderr.decode(errors="replace")))
        return np.fromfile(path, dtype=np.float32).reshape(len(toks), -1), r.stdout
    finally:
        os.unlink(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", action="append", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--quick", action="store_true", help="one-token prompts and the thread check only")
    ap.add_argument("--hashes", help="write the sha256 of each file's and binary's thread-check bytes "
                    "(logits and text) to this JSON file, to compare engines on other machines")
    a = ap.parse_args()
    rp = a.run.split()
    np.seterr(over="ignore")
    files = json.load(open(os.path.join(a.dir, "moe.json")))
    ok = True
    hashes = {}

    def check(cond, line):
        nonlocal ok
        print(("ok    " if cond else "FAIL  ") + line)
        ok = ok and cond

    for name in files["good"]:
        model = os.path.join(a.dir, name)
        ref = gguf_ref.reference(model)
        ref.act_quant = eval_quant.act_q8
        prompts = ONE + ([] if a.quick else [LONG])
        want, routes = {}, {}
        for p in prompts:
            ref.route_log = []
            want[tuple(p)] = ref.logits(p)
            routes[tuple(p)] = np.stack(ref.route_log, 1)          # [tokens, layers, k]
        for b in a.bin:
            tight = 0
            for p in prompts:
                with tempfile.NamedTemporaryFile(suffix=".u32") as ex:
                    got, _ = logits(b, model, p, 4, rp, ex.name)
                    eng = np.fromfile(ex.name, dtype="<u4")
                r_ = routes[tuple(p)]
                eng = eng[:r_.size]                     # (the prompt's tokens; generated ones follow)
                rel, same, n, kl = gguf_ref.compare(want[tuple(p)], got)
                if eng.size != r_.size:
                    check(False, "routes %s %s: --dump-experts wrote %d ids, %d expected" % (name, tag(b), eng.size, r_.size))
                elif rel <= 1e-5:                       # the same hidden states: the same experts, in rank order
                    check((eng.reshape(r_.shape) == r_).all(),
                          "routes %s %s %d token(s): the reference's experts in every layer" % (name, tag(b), len(p)))
                else:                                   # after a rounding that fell the other way: near ties may
                    e3 = eng.reshape(r_.shape)          # flip; nearly all (token, layer) sets still agree
                    sets = np.mean([set(x) == set(y) for x, y in zip(e3.reshape(-1, r_.shape[2]), r_.reshape(-1, r_.shape[2]))])
                    check(sets >= 0.9, "routes %s %s %d token(s): %.0f%% of (token, layer) expert sets as the reference's"
                          % (name, tag(b), len(p), 100 * sets))
                srt = np.sort(want[tuple(p)], axis=1)
                clear = (srt[:, -1] - srt[:, -2]) > 2 * np.abs(want[tuple(p)] - got).max(axis=1)
                top = bool((want[tuple(p)].argmax(1) == got.argmax(1))[clear].all())
                tight += len(p) == 1 and rel <= 1e-5
                check(rel <= 2e-2 and top, "ref %s %s %d token(s): %.2g of the spread, KL %.2g"
                      % (name, tag(b), len(p), rel, kl))
            check(2 * tight >= len(ONE), "ref %s %s: %d of %d one-token prompts within 1e-5"
                  % (name, tag(b), tight, len(ONE)))
            seen = set()
            for t in (1, 3, 8, 17):
                l, out = logits(b, model, LONG, t, rp)
                seen.add((l.tobytes(), out))
            check(len(seen) == 1, "threads %s %s: the same bytes at 1, 3, 8, 17" % (name, tag(b)))
            if a.hashes is not None:
                lb, ob = next(iter(seen))
                hashes["%s %s" % (name, tag(b))] = hashlib.sha256(lb + b"\0" + ob).hexdigest()
            if not a.quick:
                # over two chunks; --no-q4k-batch: fast mode's Q4_K chunks (q4kb) quantize
                # their inputs per 256, by design not one token's bytes
                pr = ["-p", "Hello there, how are you today? " * 14, "-n", "8", "-t", "4", "--no-q4k-batch"]
                with tempfile.TemporaryDirectory() as d:
                    x = run([b, "-m", model] + pr + ["--dump-logits", d + "/c"], rp).stdout
                    y = run([b, "-m", model] + pr + ["--dump-logits", d + "/o", "--dump-all-logits", d + "/a"],
                            rp).stdout
                    same = open(d + "/c", "rb").read() == open(d + "/o", "rb").read()
                    strip = lambda s: b"\n".join(l for l in s.split(b"\n") if not l.startswith(b"[asm-llm]"))
                    if a.hashes is not None:
                        hashes["%s %s chat" % (name, tag(b))] = hashlib.sha256(
                            open(d + "/c", "rb").read() + b"\0" + strip(x)).hexdigest()
                check(same and strip(x) == strip(y), "modes %s %s: chunked prompt == one token at a time (logits, text)"
                      % (name, tag(b)))
    for name, line in files["bad"].items():
        for b in a.bin:
            r = run([b, "-m", os.path.join(a.dir, name), "-p", "hi", "-n", "1"], rp)
            err = r.stderr.decode(errors="replace").strip().split("\n")[0]
            check(r.returncode == 2 and err == line, "bad %s %s: %s" % (name, tag(b), err))
    if a.hashes is not None:
        json.dump(hashes, open(a.hashes, "w"), indent=1, sort_keys=True)
    print("moe_test: %s" % ("ok" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

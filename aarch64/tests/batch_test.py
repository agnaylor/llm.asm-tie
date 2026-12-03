#!/usr/bin/env python3
"""Batched decode against single runs (fast build, il8mmla).

For each model and batch size B, `--batch B` decodes B copies of a prompt,
sequence s starting from prompt token s, so the sequences differ. Each
sequence's tokens must equal a single run of the same token list
(`--tokens`), up to the point where the single run stops at end of text
(the batch keeps going). Also checks that reading the prompt in chunks
(the default) gives the same tokens as `--no-batch-prompt`, on the short
prompt and on long token lists that span many chunks (LONG).

KERNELS: for every Q8 kernel of the fast build (--kernel) and for the exact
build (--exact), a long token list read in chunks must really go through
the chunks (`--print-prompt-chunks`: all prompt tokens but the last) and
give the bytes of one token at a time: the same tokens and the same
`--dump-logits` file as `--no-batch-prompt`.

  batch_test.py --bin FAST_BIN [--exact EXACT_BIN] --models DIR [--run "qemu-aarch64 -cpu max"]
"""
import argparse, os, shlex, shutil, subprocess, sys, tempfile

PROMPT = "Hello there, how are you today my friend"
CASES = [  # model, B, threads
    ("synth-s1-v2.asmbin", 2, 1), ("synth-s2-v2.asmbin", 4, 3),
    ("synth-s3-v2.asmbin", 5, 2), ("synth-s1-v1.asmbin", 7, 2),
    ("synth-s2-v1.asmbin", 16, 4), ("synth-s3-v1.asmbin", 3, 4),
]
LONG = [  # model, prompt tokens, threads: several full chunks and a partial one
    ("synth-s2-v1.asmbin", 100, 4), ("synth-s1-v2.asmbin", 300, 2),
    ("synth-s3-v2.asmbin", 700, 4), ("synth-s3-v1.asmbin", 650, 3),
]
KERNELS = ["exact", "il16sdot", "r2pf512", "r1legacy", "r1none", "il8mmla"]
KLONG = [  # model, prompt tokens, threads: fp16 (v2) and fp32 (v1) scales
    ("synth-s3-v2.asmbin", 700, 4), ("synth-s2-v1.asmbin", 100, 3),
]


def long_tokens(n, seed):
    # fixed pseudo-random ids below the special tokens
    x, out = seed, []
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(str(300 + x % 30000))
    return ",".join(out)


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, timeout=1800)
    return p.returncode, p.stderr.decode(errors="replace")


def lines(err, key):
    return [l.split(":", 1)[1].strip() for l in err.splitlines() if l.startswith(key + ":")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--exact", help="exact build: also its KERNELS case")
    ap.add_argument("--models", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("-n", type=int, default=8)
    a = ap.parse_args()
    pre = shlex.split(a.run)
    fails = 0
    for model, b, t in CASES:
        m = os.path.join(a.models, model)
        base = pre + [a.bin, "-m", m, "--kernel", "il8mmla"]
        rc, err = run(base + ["-p", PROMPT, "-n", "1", "-t", "1", "--print-tokens"])
        ptoks = lines(err, "PROMPT_TOKENS")
        if rc or not ptoks:
            print(f"FAIL {model}: no prompt tokens (rc {rc})"); fails += 1; continue
        ptoks = ptoks[0].split(",")
        rc, err = run(base + ["-p", PROMPT, "-n", str(a.n), "-t", str(t), "--batch", str(b)])
        got = lines(err, "GEN_TOKENS")
        if rc or len(got) != b:
            print(f"FAIL {model} B={b}: batch run (rc {rc}, {len(got)} sequences)"); fails += 1; continue
        bad = 0
        for s in range(b):
            toks = ",".join(ptoks[min(s, len(ptoks) - 1):])
            outs = {}
            for flag in ([], ["--no-batch-prompt"]):
                rc, err = run(base + ["--tokens", toks, "-n", str(a.n), "-t", "2", "--print-tokens"] + flag)
                g = lines(err, "GEN_TOKENS")
                outs[bool(flag)] = g[0] if (rc == 0 and g) else None
            single = outs[False]
            if single is None or outs[True] != single:
                print(f"FAIL {model} s={s}: chunked prompt {single} != one at a time {outs[True]}")
                bad += 1; continue
            st, bt = single.split(","), got[s].split(",")
            if bt[:len(st)] != st:
                print(f"FAIL {model} B={b} s={s}: batch {got[s]} != single {single}")
                bad += 1
        fails += bad
        print(f"{'ok  ' if not bad else 'FAIL'} {model} B={b} T={t}: {b - bad} of {b} sequences match")
    for i, (model, n, t) in enumerate(LONG):
        m = os.path.join(a.models, model)
        base = pre + [a.bin, "-m", m, "--kernel", "il8mmla", "--tokens", long_tokens(n, i + 1),
                      "-n", str(a.n), "-t", str(t), "--print-tokens"]
        outs = {}
        for flag in ([], ["--no-batch-prompt"]):
            rc, err = run(base + flag)
            g = lines(err, "GEN_TOKENS")
            p = lines(err, "PROMPT_TOKENS")
            ok = rc == 0 and g and p and len(p[0].split(",")) == n
            outs[bool(flag)] = g[0] if ok else None
        if outs[False] is None or outs[False] != outs[True]:
            print(f"FAIL {model} {n} prompt tokens T={t}: chunked {outs[False]} != one at a time {outs[True]}")
            fails += 1
        else:
            print(f"ok   {model} {n} prompt tokens T={t}: chunked = one at a time")
    nk = 0
    tmp = tempfile.mkdtemp(prefix="batch-test-")
    for kern in KERNELS:
        if kern == "exact" and not a.exact:
            print("SKIP exact build (no --exact)"); continue
        for i, (model, n, t) in enumerate(KLONG):
            nk += 1
            m = os.path.join(a.models, model)
            kargs = [a.exact] if kern == "exact" else [a.bin, "--kernel", kern]
            base = pre + kargs + ["-m", m, "--tokens", long_tokens(n, 11 + i), "-n", str(a.n),
                                  "-t", str(t), "--print-tokens", "--print-prompt-chunks"]
            outs = {}
            for flag in ([], ["--no-batch-prompt"]):
                dump = os.path.join(tmp, f"{kern}-{i}-{len(flag)}.bin")
                rc, err = run(base + ["--dump-logits", dump] + flag)
                g, c = lines(err, "GEN_TOKENS"), lines(err, "PROMPT_CHUNKED")
                logits = open(dump, "rb").read() if os.path.exists(dump) else None
                outs[bool(flag)] = (rc, g[0] if g else None, c[0] if c else None, logits)
            on, off = outs[False], outs[True]
            why = []
            if on[0] or off[0]:
                why.append(f"rc {on[0]} / {off[0]}")
            if on[2] != str(n - 1):
                why.append(f"{on[2]} of {n} prompt tokens read in chunks (want {n - 1})")
            if off[2] != "0":
                why.append(f"--no-batch-prompt read {off[2]} in chunks")
            if on[1] is None or on[1] != off[1]:
                why.append(f"tokens {on[1]} != one at a time {off[1]}")
            if not on[3] or on[3] != off[3]:
                why.append("logits differ from one at a time")
            if why:
                print(f"FAIL {kern} {model} {n} prompt tokens T={t}: " + "; ".join(why))
                fails += 1
            else:
                print(f"ok   {kern} {model} {n} prompt tokens T={t}: {n - 1} read in chunks, "
                      f"logits ({len(on[3])} bytes) and tokens = one at a time")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"batch: {fails} mismatches" if fails else f"batch: all {len(CASES) + len(LONG) + nk} cases match")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

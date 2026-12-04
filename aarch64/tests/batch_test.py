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

Q4KERNELS: the same for models with Q4_0 / Q4_K matrices (all of them, or
some groups next to Q8_0 ones; Q8_0 or Q4_0 embedding), with each Q4 kernel
of the fast build (--q4-kernel, next to the default and other Q8 kernels)
and with the exact build.

Q4KB: Q4_K models read chunks with one activation scale per 256 values
(q4kb, q4kpm, q4kq or q4kp, whatever the Q4 kernel and CPU): the chunks must be
used, the logits must be the same bytes at 1 and 3 threads, and within
Q4KB_TOL (relative to the largest logit) of reading one token at a time, with
the same top token unless that run's top two are closer than the tolerance.

Q35 (with --models35, the Qwen3.5 fixtures of gen_synth_model.py --arch
qwen35): the same for Qwen3.5 models (DeltaNet layers, output gate, partial
RoPE, fewer key than value heads), with KERNELS35 and the exact build.

  batch_test.py --bin FAST_BIN [--exact EXACT_BIN] --models DIR [--models35 DIR]
                [--run "qemu-aarch64 -cpu max"]
"""
import argparse, os, shlex, shutil, struct, subprocess, sys, tempfile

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
Q4KERNELS = [  # name, fast-build arguments (None: the exact build); q4il with
    # --no-q4k-batch: the one-vector Q4 kernel for Q4_K matrices too (Q4KB below)
    ("exact", None), ("q4r1", ["--q4-kernel", "q4r1", "--no-q4k-batch"]),
    ("q4il", ["--q4-kernel", "q4il", "--no-q4k-batch"]),
    ("q4il/il16sdot", ["--q4-kernel", "q4il", "--kernel", "il16sdot", "--no-q4k-batch"]),
    ("q4r1/r1none", ["--q4-kernel", "q4r1", "--kernel", "r1none", "--no-q4k-batch"]),
]
Q35KERNELS = ["exact", "il8mmla", "il16sdot", "r1none"]
Q35LONG = [  # model, prompt tokens, threads, ids below (the "small" vocabulary: 8192)
    ("synth-q2-v3.asmbin", 300, 3, 7000), ("synth-q2-v3-fp32.asmbin", 131, 4, 7000),
    ("synth-q5-v3.asmbin", 200, 4, 7000), ("synth-q6-v3.asmbin", 250, 2, 7000),
    ("synth-q4-v3.asmbin", 170, 4, 7000),
]
Q4KB = [  # Q4_K models: chunks with one activation scale per 256 values (with each Q4
    # kernel, Q4KB_KERNELS), so not the bytes of one token at a time
    ("synth-q1-q4k.asmbin", 200), ("synth-q1-q4ke.asmbin", 131), ("synth-q1-mixk.asmbin", 200),
]
Q4KB_TOL = 0.1
Q4KB_KERNELS = ("q4il", "q4r1")
Q4LONG = [  # model, prompt tokens, threads (gen_synth_model.py Q4_MODELS; max_seq 512);
    # (n - 1) % 32 != 1, since a lone last chunk token is read on its own
    ("synth-q0-q40e.asmbin", 300, 1), ("synth-q1-q4k.asmbin", 200, 4),
    ("synth-q1-q4ke.asmbin", 131, 3), ("synth-q1-mixk.asmbin", 200, 4),
    ("synth-q2-q40.asmbin", 170, 2), ("synth-q2-mix0.asmbin", 250, 3),
]


def long_tokens(n, seed, span=30000):
    # fixed pseudo-random ids below the special tokens
    x, out = seed, []
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(str(300 + x % span))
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
    ap.add_argument("--models35", help="Qwen3.5 fixtures: also the Q35 cases")
    ap.add_argument("--run", default="")
    ap.add_argument("-n", type=int, default=8)
    a = ap.parse_args()
    pre = shlex.split(a.run)
    fails = 0
    probe = subprocess.run(pre + [a.bin, "--kernel", "il8mmla", "-m", "/nonexistent"], capture_output=True)
    i8mm = b"i8mm" not in probe.stderr
    if not i8mm:
        print("SKIP  --batch cases (il8mmla: CPU without i8mm)")
    for model, b, t in (CASES if i8mm else []):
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
    for i, (model, n, t) in enumerate(LONG if i8mm else []):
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
    tmp = tempfile.mkdtemp(prefix="batch-test-")

    def chunk_case(tag, kargs, model, n, t, seed, mdir=None, span=30000):
        # chunks really used, and the logits and tokens of one token at a time
        m = os.path.join(mdir or a.models, model)
        base = pre + kargs + ["-m", m, "--tokens", long_tokens(n, seed, span), "-n", str(a.n),
                              "-t", str(t), "--print-tokens", "--print-prompt-chunks"]
        outs = {}
        for flag in ([], ["--no-batch-prompt"]):
            dump = os.path.join(tmp, f"{tag.replace('/', '-')}-{seed}-{len(flag)}.bin")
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
            print(f"FAIL {tag} {model} {n} prompt tokens T={t}: " + "; ".join(why))
            return 1
        print(f"ok   {tag} {model} {n} prompt tokens T={t}: {n - 1} read in chunks, "
              f"logits ({len(on[3])} bytes) and tokens = one at a time")
        return 0

    def q4kb_case(model, n, seed, q4k="q4il"):
        m = os.path.join(a.models, model)
        base = pre + [a.bin, "--q4-kernel", q4k, "-m", m, "--tokens", long_tokens(n, seed),
                      "-n", "1", "--print-prompt-chunks"]
        res = {}
        for tag, extra in (("t1", ["-t", "1"]), ("t3", ["-t", "3"]), ("one", ["-t", "2", "--no-batch-prompt"])):
            dump = os.path.join(tmp, f"q4kb-{seed}-{tag}.bin")
            rc, err = run(base + extra + ["--dump-logits", dump])
            c = lines(err, "PROMPT_CHUNKED")
            res[tag] = (rc, c[0] if c else None, open(dump, "rb").read() if os.path.exists(dump) else b"")
        why = [f"rc {k} {v[0]}" for k, v in res.items() if v[0]]
        if res["t1"][1] != str(n - 1) or res["t3"][1] != str(n - 1):
            why.append(f"chunks {res['t1'][1]} / {res['t3'][1]} of {n} (want {n - 1})")
        if not res["t1"][2] or res["t1"][2] != res["t3"][2]:
            why.append("logits at 1 and 3 threads differ")
        if not why:
            q = struct.unpack(f"<{len(res['t1'][2]) // 4}f", res["t1"][2])
            o = struct.unpack(f"<{len(res['one'][2]) // 4}f", res["one"][2])
            big = max(abs(v) for v in o)
            dev = max(abs(x - y) for x, y in zip(q, o)) / big
            top = sorted(range(len(o)), key=lambda i: -o[i])[:2]
            tie = (o[top[0]] - o[top[1]]) / big < Q4KB_TOL
            if dev > Q4KB_TOL:
                why.append(f"logits {dev:.4f} of the largest from one at a time (> {Q4KB_TOL})")
            elif q.index(max(q)) != top[0] and not tie:
                why.append("top token differs from one at a time")
        if why:
            print(f"FAIL q4kb {q4k} {model} {n} prompt tokens: " + "; ".join(why))
            return 1
        print(f"ok   q4kb {q4k} {model} {n} prompt tokens: {n - 1} read in chunks, logits equal at 1 and 3 "
              f"threads, {dev:.4f} of the largest from one at a time")
        return 0

    nk = 0
    for kern in (KERNELS if i8mm else [k for k in KERNELS if k != "il8mmla"]):
        if kern == "exact" and not a.exact:
            print("SKIP exact build (no --exact)"); continue
        for i, (model, n, t) in enumerate(KLONG):
            nk += 1
            fails += chunk_case(kern, [a.exact] if kern == "exact" else [a.bin, "--kernel", kern], model, n, t, 11 + i)
    # Neoverse V3 row (il8mmla) with the NUMA placement on: weights on 4 KiB pages
    nk += 1
    fails += chunk_case("V3 numa", [a.bin, "--midr", "0x410fd841", "--numa-online", "0-1"], "synth-s1-v2.asmbin", 300, 4, 31)
    for kern, kargs in Q4KERNELS:
        if kargs is None and not a.exact:
            print("SKIP exact build, Q4 (no --exact)"); continue
        for i, (model, n, t) in enumerate(Q4LONG):
            nk += 1
            fails += chunk_case(kern, [a.exact] if kargs is None else [a.bin] + kargs, model, n, t, 21 + i)
    for q4k in Q4KB_KERNELS:
        for i, (model, n) in enumerate(Q4KB):
            nk += 1
            fails += q4kb_case(model, n, 61 + i, q4k)
    if a.models35:
        for kern in (Q35KERNELS if i8mm else [k for k in Q35KERNELS if k != "il8mmla"]):
            if kern == "exact" and not a.exact:
                print("SKIP exact build, Qwen3.5 (no --exact)"); continue
            for i, (model, n, t, span) in enumerate(Q35LONG):
                nk += 1
                fails += chunk_case("q35 " + kern, [a.exact] if kern == "exact" else [a.bin, "--kernel", kern],
                                    model, n, t, 41 + i, a.models35, span)
    else:
        print("SKIP Qwen3.5 (no --models35)")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"batch: {fails} mismatches" if fails else f"batch: all {len(CASES) + len(LONG) + nk} cases match")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

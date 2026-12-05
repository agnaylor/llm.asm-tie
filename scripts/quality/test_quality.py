#!/usr/bin/env python3
"""test_quality.py -- quality.py on generated models (`make test-quality`).

  test_quality.py --dir build/gguf --fast build/a64/fast/asm-llm --exact build/a64/exact/asm-llm
                  [--run "qemu-aarch64 -cpu max"] [--llama-perplexity BIN]

1. llama.cpp's logits file: rows written by quality.kld_rows and read back
   by quality.Kld are within half a 16-bit step of ln softmax, and exactly
   the floor below (largest - 16).
2. The statistics on small made-up distributions against the formulas
   written out.
3. quality.score (the engine, one process per chunk, the second half of
   every chunk) against the numpy forward pass of scripts/gguf_ref.py with
   --act-quant on a Q8_0 file and on a file whose types change by layer:
   ln p of every scored token, fast and exact build, each against a
   reference with its own KV cache (fast: 16-bit rows). On these random
   weights a value of the engine's own arithmetic now and then falls on
   the other side of a rounding step (an int8 step of a matmul input, a
   float16 step of a cached K or V row) than the reference's, and that
   chunk's later ln p move by up to ~0.2 (gguf_ref.py says more); a chunk
   without such a rounding agrees to ~1e-7. So, as gguf_ref.py does with
   several prompts: 32 chunks, every one within --score-loose and at least
   --score-min-tight of them within --score-tight. An error of the engine's
   arithmetic reaches every chunk; a chunk agrees closely with a
   probability of 0.4 to 1 (fast build on the mixed file: 0.4-0.5; 4 of 32:
   a chance of about 1e-4 to fail by bad luck).
4. `quality.py run` end to end with a stand-in for llama-perplexity (this
   script with --fake-llama: the same numpy forward pass, written in
   llama.cpp's file format and log lines, with a 32-bit KV cache, so both
   builds run with --kv f32 here): both builds agree with it, the
   perplexities agree, a budget that is too small cuts the run and says so.
5. With --llama-perplexity (a real one): `quality.py run` on the Q8_0 file,
   and llama.cpp's own --kl-divergence comparison must agree with the script.
   SKIP without it.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import quality as Q  # noqa: E402

FAILS = []


def check(ok, what):
    print("%s  %s" % ("ok  " if ok else "FAIL", what), flush=True)
    if not ok:
        FAILS.append(what)


def ref_logits(gguf, ids, kv="f32"):
    """kv: the KV cache of the build compared with (f16: --fast's default, rows rounded to 16 bits)."""
    import gguf_ref
    np.seterr(over="ignore")
    ref = gguf_ref.GgufRef(gguf)
    ref.act_quant = gguf_ref.eval_quant.act_q8
    if kv == "f16":
        ref.kv_round = lambda x: x.astype(np.float16).astype(np.float32)
    return ref.logits([int(t) for t in ids])


def text_ids(path, n, vocab):
    """The stand-in's tokenizer: one id per byte of the text, spread over the vocabulary."""
    b = np.frombuffer(open(path, "rb").read()[:n], dtype=np.uint8).astype(np.int64)
    return ((b * 577 + np.arange(len(b)) * 7919) % (vocab - 1000)).astype(np.int32)


# ------------------------------------------------------------ the stand-in for llama-perplexity
def fake_llama(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("-m")
    ap.add_argument("-f")
    ap.add_argument("-c", type=int)
    ap.add_argument("--chunks", type=int)
    ap.add_argument("--kl-divergence-base")
    ap.add_argument("-t")
    a = ap.parse_args(argv)
    import gguf_to_asmbin as ga
    vocab = len(ga.GGUF(a.m).kv["tokenizer.ggml.tokens"])
    ids = text_ids(a.f, a.c * a.chunks, vocab)
    first, nll, line = a.c // 2, [], ""
    with open(a.kl_divergence_base, "wb") as f:
        Q.write_kld_header(f, a.c, vocab, ids)
        for i in range(a.chunks):
            t = ids[i * a.c:(i + 1) * a.c]
            rows = ref_logits(a.m, t)[first:a.c - 1]
            f.write(Q.kld_rows(rows).tobytes())
            f.flush()
            lp = Q.log_softmax(rows)
            nll.extend((-lp[np.arange(len(rows)), t[first + 1:]]).tolist())
            line += "[%d]%.4f," % (i + 1, math.exp(sum(nll) / len(nll)))
            print("[%d]%.4f," % (i + 1, math.exp(sum(nll) / len(nll))), end="", flush=True)
    print("\nFinal estimate: PPL = %.4f +/- %.5f" % (math.exp(sum(nll) / len(nll)), 0.0))
    return 0


# ------------------------------------------------------------ tests
def test_kld(tmp):
    rng = np.random.default_rng(5)
    V, n = 1001, 6
    x = (rng.standard_normal((n, V)) * 6).astype(np.float32)
    x[1] *= 3                       # a row with logits far below the floor
    x[2] = 1.5                      # a flat row: scale 0
    p = os.path.join(tmp, "t.kld")
    with open(p, "wb") as f:
        Q.write_kld_header(f, 4, V, np.arange(8, dtype=np.int32))
        f.write(Q.kld_rows(x[:1]).tobytes())
        f.write(Q.kld_rows(x[1:2]).tobytes())
        f.write(b"\0" * 10)         # bytes after the last whole chunk are ignored
    k = Q.Kld(p)
    check((k.n_ctx, k.n_vocab, k.n_scored, k.n_chunk) == (4, V, 1, 2) and list(k.targets(1)) == [7], "logits file: header, chunks, targets")
    lp = Q.log_softmax(x)
    worst = 0.0
    for i in range(2):
        got, fl = k.chunk(i)
        mx = lp[i].max()
        above = lp[i] > mx - 16
        step = (mx - max(lp[i].min(), mx - 16)) / 65535
        worst = max(worst, float(np.abs(got[0][above] - lp[i][above]).max()) / step)
        check(bool((fl[0][~above]).all()) and not bool(fl[0][above & (lp[i] > mx - 16 + step)].any()),
              "logits file: row %d, floor mask (%d of %d under the floor)" % (i, int((~above).sum()), V))
        check(float(np.abs(got[0][~above] - (mx - 16)).max(initial=0)) < 1e-3, "logits file: row %d, values under the floor read as the floor" % i)
    check(worst <= 0.6, "logits file: decoded ln p within half a step (%.2f steps)" % worst)
    flat = Q.kld_rows(x[2:3])
    hdr = np.ascontiguousarray(flat[:, :4]).view("<f4")[0]
    check(hdr[0] == 0 and abs(hdr[1] + math.log(V)) < 1e-5 and not flat[0, 4:].any(), "logits file: a flat row")
    with open(p, "r+b") as f:
        f.truncate(k.data_off + k.chunk_bytes + 10)
    check(Q.Kld(p).n_chunk == 1, "logits file: a cut file has the whole chunks only")


def test_stats():
    rng = np.random.default_rng(7)
    n, V = 40, 50
    la = Q.log_softmax(rng.standard_normal((n, V)) * 2)      # every ln p above the -16 below which KL terms are skipped
    lb = Q.log_softmax(rng.standard_normal((n, V)) * 2)
    tgt = rng.integers(0, V, n)
    p = Q.Pair()
    p.add(la[:25], lb[:25], tgt[:25])
    p.add(la[25:], lb[25:], tgt[25:])
    r = p.result()
    kl = (np.exp(la) * (la - lb)).sum(axis=1)
    d = lb[np.arange(n), tgt] - la[np.arange(n), tgt]
    check(abs(r["kl_ab_mean"] - kl.mean()) < 1e-12 and abs(r["kl_ab_max"] - kl.max()) < 1e-12
          and abs(r["kl_ba_mean"] - (np.exp(lb) * (lb - la)).sum(axis=1).mean()) < 1e-12, "statistics: KL both ways")
    check(abs(r["dlp_abs_mean"] - np.abs(d).mean()) < 1e-12 and abs(r["dlp_abs_max"] - np.abs(d).max()) < 1e-12
          and abs(r["dlp_mean"] - d.mean()) < 1e-12 and r["tokens"] == n and r["floor"] == 0, "statistics: ln p differences")
    check(r["top1_same"] == float((la.argmax(1) == lb.argmax(1)).mean()), "statistics: top-1 agreement")
    lc = la.copy()
    lc[:, 0] = -20.0
    q = Q.Pair()
    q.add(lc, lb, tgt)
    check(abs(q.result()["kl_ab_mean"] - (np.exp(lc) * (lc - lb))[:, 1:].sum(axis=1).mean()) < 1e-12, "statistics: KL terms with ln p under -16 are skipped")
    q = Q.Pair()
    q.add(la, la, tgt)
    r = q.result()
    check(r["kl_ab_max"] == 0 and r["dlp_abs_max"] == 0 and r["top1_same"] == 1.0, "statistics: an engine against itself")
    fl = np.zeros((n, V), dtype=bool)
    fl[np.arange(5), tgt[:5]] = True
    q = Q.Pair()
    q.add(la, lb, tgt, floor_a=fl)
    r = q.result()
    check(r["floor"] == 5 and abs(r["dlp_abs_mean"] - np.abs(d[5:]).mean()) < 1e-12, "statistics: reference tokens under the floor are left out and counted")
    s = Q.Side()
    s.add(la, tgt)
    r = s.result()
    nll = -la[np.arange(n), tgt]
    check(abs(r["ppl"] - math.exp(nll.mean())) < 1e-9 and r["tokens"] == n
          and abs(r["ppl_err"] - math.exp(nll.mean()) * math.sqrt(nll.var() / (n - 1))) < 1e-9
          and r["top1_text"] == float((la.argmax(1) == tgt).mean()), "statistics: perplexity, its error, top-1 on the text")


def test_score(a, tmp):
    rng = np.random.default_rng(11)
    ctx, nch = 16, 32
    per = ctx - 1 - ctx // 2                                                # scored tokens per chunk
    for name in ("synth-g1.gguf", "synth-g4-mix.gguf"):
        gguf = os.path.join(a.dir, name)
        ids = rng.integers(0, 151000, nch * ctx + 5).astype(np.int32)       # the tail after the last whole chunk is not scored
        for mode, binp, kv in (("fast", a.fast, "f16"), ("exact", a.exact, "f32")):
            want_pos, want = [], []
            for c in range(nch):
                t = ids[c * ctx:(c + 1) * ctx]
                lp = Q.log_softmax(ref_logits(gguf, t, kv)[ctx // 2:ctx - 1])
                for k in range(per):
                    want_pos.append(c * ctx + ctx // 2 + 1 + k)
                    want.append(float(lp[k, int(t[ctx // 2 + 1 + k])]))
            pos, got = Q.score(binp, a.run.split(), gguf, ids, ctx=ctx, tmpdir=tmp)
            d = np.abs(np.array(got) - np.array(want)) if pos == want_pos else np.full(len(want), np.inf)
            worst = d.reshape(nch, per).max(axis=1)                         # per chunk
            tight = int((worst <= a.score_tight).sum())
            check(pos == want_pos and worst.max() <= a.score_loose and tight >= a.score_min_tight,
                  "score: %s, %s build, %d chunks of %d tokens: ln p within %.2g of the numpy reference in every "
                  "chunk (largest %.2g), within %.2g in %d (%d needed)"
                  % (name, mode, nch, per, a.score_loose, worst.max(), a.score_tight, tight, a.score_min_tight))


def run_quality(args, out):
    r = subprocess.run([sys.executable, os.path.join(HERE, "quality.py"), "run", "--out", out] + args, capture_output=True, text=True)
    return r.returncode, (json.load(open(out)) if os.path.exists(out) else {}), r.stdout + r.stderr


def test_run(a, tmp):
    fake = os.path.join(tmp, "fake-llama-perplexity")
    with open(fake, "w") as f:
        f.write("#!/bin/sh\nexec %s %s --fake-llama \"$@\"\n" % (sys.executable, os.path.abspath(__file__)))
    os.chmod(fake, 0o755)
    text = os.path.join(tmp, "text.txt")
    with open(text, "wb") as f:
        f.write(bytes(range(32, 127)) * 40)
    gguf = os.path.join(a.dir, "synth-g1.gguf")
    base = ["--gguf", gguf, "--text", text, "--llama-perplexity", fake, "--fast", a.fast, "--exact", a.exact,
            "--work", os.path.join(tmp, "w"), "--ctx", "32", "--tokens", "128", "--exact-chunks", "2", "--run", a.run,
            "--engine-arg=--kv", "--engine-arg=f32"]       # the stand-in keeps a 32-bit KV cache
    rc, r, log = run_quality(base + ["--cross-chunks", "0"], os.path.join(tmp, "r1.json"))
    ok = rc == 0 and not r.get("errors") and r["llama"]["chunks"] == 4 and r["fast"]["chunks"] == 4 and r["exact"]["chunks"] == 2
    check(ok, "run: 4 chunks from the stand-in, fast on 4, exact on 2" + ("" if ok else ": " + log[-600:]))
    if ok:
        p, e, x = r["pairs"]["llama/fast"], r["pairs"]["llama/exact"], r["pairs"]["exact/fast"]
        check(p["tokens"] == 60 and e["tokens"] == 30 and x["tokens"] == 30 and r["pairs"]["llama/fast@exact"]["tokens"] == 30, "run: tokens per pair")
        check(p["dlp_abs_max"] <= a.tol and e["dlp_abs_max"] <= a.tol and p["kl_ab_mean"] < 1e-4 and e["kl_ab_mean"] < 1e-4,
              "run: both builds agree with the reference (largest ln p difference %.2g, mean KL %.2g)" % (p["dlp_abs_max"], p["kl_ab_mean"]))
        check(abs(r["fast"]["ppl"] / r["llama"]["ppl_printed"] - 1) < 0.01 and abs(r["llama"]["ppl_from_file"] / r["llama"]["ppl_printed"] - 1) < 1e-3
              and r["llama"]["ppl_printed_at_exact_chunks"] is not None,
              "run: perplexity of the fast build, of the file and the printed one agree (%.1f, %.1f, %.1f)"
              % (r["fast"]["ppl"], r["llama"]["ppl_from_file"], r["llama"]["ppl_printed"]))
        check(not os.path.exists(os.path.join(tmp, "w", "synth-g1.llama.kld")), "run: the logits file is deleted")
        md, js = os.path.join(tmp, "r.md"), os.path.join(tmp, "r.json")
        q = subprocess.run([sys.executable, os.path.join(HERE, "quality.py"), "report", "--json", js, "--md", md, "--meta",
                            '{"note": "test"}', os.path.join(tmp, "r1.json")], capture_output=True, text=True)
        t = open(md).read() if os.path.exists(md) else ""
        check(q.returncode == 0 and "| synth-g1.gguf | llama.cpp : fast | 60 |" in t and "- note: test" in t
              and json.load(open(js))["models"][0]["model"] == "synth-g1.gguf", "report: tables and JSON")
    # a budget that the first step uses up: the stand-in is cut, or the engine stops early; either way it is said
    rc, r, log = run_quality(base + ["--cross-chunks", "0", "--budget", "6", "--tokens", "1024"], os.path.join(tmp, "r2.json"))
    cut = bool(r) and (r.get("llama", {}).get("cut") or r.get("fast", {}).get("chunks", 0) < r.get("llama", {}).get("chunks", 0)
                       or bool(r.get("errors")))
    check(cut and r.get("llama", {}).get("chunks", 0) < 32, "run: a budget of 6 s cuts the run (llama.cpp chunks %s, fast %s, errors %s)"
          % (r.get("llama", {}).get("chunks"), r.get("fast", {}).get("chunks"), r.get("errors")))
    if not a.llama_perplexity:
        print("SKIP  run with a real llama-perplexity (--llama-perplexity)")
        return
    args = [x if x != fake else a.llama_perplexity for x in base]
    args[args.index("--ctx") + 1] = "64"
    args[args.index("--tokens") + 1] = "256"
    rc, r, log = run_quality(args + ["--cross-chunks", "4"], os.path.join(tmp, "r3.json"))
    c = r.get("cross_check", {})
    check(rc == 0 and not r.get("errors") and c.get("agree") is True,
          "run: real llama-perplexity, its --kl-divergence comparison agrees (tool %s, script %s)" % (c.get("llama_tool"), c.get("this_script")))
    if rc == 0 and r.get("pairs"):
        p = r["pairs"]["llama/fast"]
        check(p["kl_ab_mean"] < 1e-3 and p["dlp_abs_mean"] < 0.05, "run: real llama.cpp and the fast build on the Q8_0 file (mean KL %.2g, mean |d ln p| %.2g)"
              % (p["kl_ab_mean"], p["dlp_abs_mean"]))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--fake-llama":
        return fake_llama(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="generated GGUF files (aarch64/tests/gen_gguf.py)")
    ap.add_argument("--fast", required=True)
    ap.add_argument("--exact", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--llama-perplexity", default="")
    ap.add_argument("--tol", type=float, default=0.02, help="largest |difference| of ln p against the numpy reference (run)")
    ap.add_argument("--score-loose", type=float, default=0.5, help="score: largest |difference| of ln p in any chunk")
    ap.add_argument("--score-tight", type=float, default=1e-5, help="score: largest |difference| of ln p in a close chunk")
    ap.add_argument("--score-min-tight", type=int, default=4, help="score: close chunks needed (of 32)")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        test_kld(tmp)
        test_stats()
        test_score(a, tmp)
        test_run(a, tmp)
    print("test_quality: %s" % ("PASS" if not FAILS else "FAIL (%d)" % len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

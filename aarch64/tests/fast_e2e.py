#!/usr/bin/env python3
"""
fast_e2e.py -- end-to-end check of the FAST (A64_EXACT=0) asm-llm build against
the x86 recordings of e2e.py (build/golden-e2e). Python 3 stdlib only.

The fast kernel changes float rounding, so only part of the matrix can be
byte-identical. Rules (see DESIGN.md "Exact and fast kernels"):

0. A run-time kernel selection build ends every decode statistics line with
   ", kernel=<name>"; that suffix is removed from the fast stderr first (it
   must then be on every decode line).

1. Non-numeric cases = recordings with no prefill/decode statistics line on
   stderr (timing_lines == 0 in the MANIFEST: usage, argument and model errors,
   chat sessions that never run the model, ...). These must be byte-identical
   to the golden under exactly the rules of e2e.py compare (timing mask and
   banner substitution only).

2. Numeric cases (the model ran):
   a. exit code and the number of statistics lines must match;
   b. every --dump-logits file must be within the logit bound of the golden
      (= exact) dump: |L_fast[i] - L_exact[i]| <= TOL for all i, with
      TOL = tol_rel * max_i |L_exact[i]| (default tol_rel 0.04). This is an
      EMPIRICAL integration bound, not a derived one: the kernel error itself
      is ~1e-7 relative (derived bound in fast_kernels.py), but a rounding
      change can move one activation across a quantize_x_q8_0 rounding
      boundary, which changes that int8 by one step (up to 1/254 of its block
      max) and propagates. Worst observed over the dump cases: 0.0076 * max|L|
      (V2 and V5); tol_rel = 0.04 leaves ~5x headroom while every planted
      kernel bug exceeds it by orders of magnitude (test-fast-bugs-a64).
      Deep models amplify such a step through more layers: on the random-
      weight models with the Qwen3-1.7B / 4B structure (28 / 36 layers) the
      observed worst is 0.047 * max|L|, so the bound is scaled by depth:
      tol_rel * max(1, n_layers / 12) (unchanged for models up to 12 layers,
      x2.33 for 28 layers, x3 for 36). The models with Q4 weights (.asmbin
      v3, up to 6 layers) use the same bound; worst observed 0.024 * max|L|.
   c. if stdout/stderr/dump are byte-identical to the golden: pass;
   d. otherwise the difference must be explained by a near tie. Token ids come
      from --print-tokens (cases without it are rerun with it added on both
      builds; the reruns must reproduce the original stdout). The first turn
      whose GEN_TOKENS differ is located; its PROMPT_TOKENS must be identical.
      For a later chat turn the KV contents are rebuilt as every earlier turn's
      prompt + generated tokens + <|im_end|> + newline (not with --raw), which must
      equal the ctx=N position printed after each of those turns (otherwise,
      e.g. after a context-full reset, the case fails as unanalysable); a
      "[chat] history cleared" line (/clear) empties the sequence. Let j be the first
      generated token of that turn where exact and fast differ. Both the exact and the fast A64
      binaries are re-run with --tokens <prompt + golden tokens before j> -n 1
      --dump-logits (prefill and decode use the same per-token forward pass,
      so this reproduces the step-j logits of each build). Those logits must be
      within TOL. For greedy cases (--temp <= 0) the top-2 margin of the EXACT
      step-j logits must be <= 2*TOL (only then can a perturbation of at most
      TOL per logit change the argmax); a larger margin is a failure. Sampled
      cases are accepted when the step-j logits are within TOL.
   For a dump case the greedy assertion at step 0 is explicit: if the exact
   top-2 margin exceeds 2*TOL, the fast argmax must be the exact argmax.
"""

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import struct
import subprocess
import sys
import re
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e  # noqa: E402  (run_case, mask_timing, banners)


TOK_IM_END, TOK_NL = 151645, 198     # Qwen3; .asmbin v3 models carry their ids (MODEL_IDS)
MODEL_IDS = {}  # model file -> ids of the manifest's models.json (v3 fixtures only)


def model_close(model):
    """<|im_end|>, newline: what a chat turn appends to the KV sequence."""
    ids = MODEL_IDS.get(model)
    return [ids["im_end"], ids["nl"]] if ids else [TOK_IM_END, TOK_NL]


def model_limit(model):
    """Number of ids the engine may pick (v3 argmax_limit), None = all."""
    ids = MODEL_IDS.get(model)
    return ids["argmax_limit"] if ids else None


def floats(b):
    return struct.unpack(f"<{len(b) // 4}f", b)


def top2(v, limit=None):
    if limit is not None:
        v = v[:limit]
    i1 = max(range(len(v)), key=lambda i: v[i])
    m2 = max(v[i] for i in range(len(v)) if i != i1)
    return i1, v[i1] - m2


def logit_check(exact_b, fast_b, tol_rel, limit=None):
    """-> (ok, tol, maxdiff, msg). limit (v3 argmax_limit): the bound is taken
    from, and applied to, the ids below it; the rows from it on (never picked,
    any magnitude) are checked the same way among themselves."""
    if fast_b is None or len(fast_b) != len(exact_b):
        return False, 0.0, 0.0, "logits missing or wrong length"
    if limit is not None and limit < len(exact_b) // 4:
        ok2, _, _, msg2 = logit_check(exact_b[limit * 4:], fast_b[limit * 4:], tol_rel)
        ok, tol, md, msg = logit_check(exact_b[:limit * 4], fast_b[:limit * 4], tol_rel)
        if not ok2:
            return False, tol, md, "ids from the sampling limit on: " + msg2
        return ok, tol, md, msg
    E, F = floats(exact_b), floats(fast_b)
    tol = tol_rel * max(abs(x) for x in E)
    md, at = 0.0, 0
    for i, (a, b) in enumerate(zip(E, F)):
        d = abs(a - b)
        if not d <= md:          # also catches NaN
            md, at = d, i
            if d != d:
                break
    ok = md <= tol
    msg = f"max |dL| {md:.3g} at {at} (exact {E[at]!r}, fast {F[at]!r}), tol {tol:.3g}"
    return ok, tol, md, msg


def arg_value(args, flag):
    v = None
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            v = args[i + 1]
    return v


def is_greedy(args):
    t = arg_value(args, "--temp")
    if t is None:
        return True
    try:
        return float(t) <= 0.0
    except ValueError:
        return True             # parse_f32 of a non-number gives 0.0


def tok_lines(stderr, key):
    out = []
    for line in stderr.split(b"\n"):
        k = line.find(key)              # chat mode: "asm-llm> PROMPT_TOKENS:..."
        if k >= 0:
            out.append([int(t) for t in line[k + len(key):].decode().split(",") if t])
    return out


def run_tokens(binary, runner, models_dir, model, toks, ctx, timeout, extra=()):
    case = dict(args=list(extra) + ["-m", model, "--tokens", ",".join(map(str, toks)), "-n", "1", "-t", "1",
                      "--dump-logits", "@DUMP@"] + (["-c", ctx] if ctx is not None else []),
                stdin=None, timeout_scale=2)
    r = e2e.run_case(case, binary, runner, models_dir, timeout)
    return r["files"].get("dump")


def analyse(c, r, a, models_dir, g_out, g_err, problems, notes):
    args = c["args"]
    if "--print-tokens" in args:
        e_err, f_err = g_err, r["stderr"]
    else:
        # --print-tokens only prints; rerun both builds with it and check that the
        # reruns reproduce their original stdout.
        c2 = dict(c, args=args + ["--print-tokens"])
        re_ = e2e.run_case(c2, a.exact, a.run, models_dir, a.timeout)
        rf = e2e.run_case(dict(c2, args=a.fast_args.split() + c2["args"]), a.fast, a.run, models_dir, a.timeout)
        if re_["stdout"] != g_out or rf["stdout"] != r["stdout"]:
            problems.append("rerun with --print-tokens did not reproduce the original stdout")
            return
        e_err, f_err = re_["stderr"], rf["stderr"]
    gp, fp = tok_lines(e_err, b"PROMPT_TOKENS:"), tok_lines(f_err, b"PROMPT_TOKENS:")
    gg, fg = tok_lines(e_err, b"GEN_TOKENS:"), tok_lines(f_err, b"GEN_TOKENS:")
    if not gp or not gg or len(gp) != len(gg) or len(fp) != len(fg):
        problems.append("token lines missing")
        return
    t = 0
    while t < min(len(gg), len(fg)) and gp[t] == fp[t] and gg[t] == fg[t]:
        t += 1
    if t == len(gg) and t == len(fg):
        problems.append("generated tokens identical but output bytes differ")
        return
    if t >= len(gg) or t >= len(fg) or gp[t] != fp[t]:
        problems.append(f"turn {t + 1}: prompt tokens or turn count differ")
        return
    # KV contents before turn t: every earlier turn's prompt + generated tokens
    # (all are fed) + <|im_end|> \n unless --raw; checked against the ctx=N/
    # position printed after each turn (anything else that moves it fails here).
    close = [] if "--raw" in args else model_close(arg_value(args, "-m"))
    # /clear (and /new, /reset) empties the sequence: "[chat] history cleared";
    # so does a turn that would not fit: "[chat] context full, resetting KV-cache".
    events = re.findall(rb"threads=[0-9]+\) ctx=([0-9]+)/|(\[chat\] history cleared|\[chat\] context full)", e_err)
    prev = []
    i = 0
    for ctx_n, cleared in events:
        if i >= t:
            if cleared:                 # cleared right before the differing turn
                prev = []
                continue
            break
        if cleared:
            prev = []
            continue
        prev += gp[i] + gg[i] + close
        if int(ctx_n) != len(prev):
            problems.append(f"cannot reconstruct the KV sequence before turn {t + 1} "
                            f"(turn {i + 1} ends at {int(ctx_n)}, tokens give {len(prev)})")
            return
        i += 1
    if i < t:
        problems.append(f"cannot reconstruct the KV sequence before turn {t + 1} (statistics lines missing)")
        return
    gp, gg, fg = prev + gp[t], gg[t], fg[t]
    if t:
        notes.append(f"chat turn {t + 1}: replaying {len(prev)} tokens of earlier turns")
    j = 0
    while j < len(gg) and j < len(fg) and gg[j] == fg[j]:
        j += 1
    model, ctx = arg_value(args, "-m"), arg_value(args, "-c")
    toks = gp + gg[:j]
    lx = run_tokens(a.exact, a.run, models_dir, model, toks, ctx, a.timeout)
    lf = run_tokens(a.fast, a.run, models_dir, model, toks, ctx, a.timeout, a.fast_args.split())
    if lx is None:
        problems.append(f"could not reproduce step {j} with the exact build")
        return
    ok, tol, md, msg = logit_check(lx, lf, case_tol_rel(c, a), model_limit(model))
    if not ok:
        problems.append(f"step-{j} logits out of bound: {msg}")
        return
    if is_greedy(args):
        E = floats(lx)
        i1, margin = top2(E, model_limit(model))
        if j < len(gg) and i1 != gg[j]:
            problems.append(f"reconstruction mismatch: exact argmax {i1} != golden token {gg[j]} at step {j}")
            return
        if margin > 2 * tol:
            problems.append(f"greedy token differs at step {j} although the exact top-2 margin "
                            f"{margin:.3g} > 2*tol {2 * tol:.3g}")
            return
        notes.append(f"near tie at step {j}: exact margin {margin:.3g} <= 2*tol {2 * tol:.3g}; {msg}")
    else:
        notes.append(f"sampled token differs at step {j}; step-{j} logits within bound ({msg})")


LAYERS = {}   # model file -> n_layers (from the manifest's models.json)


def case_tol_rel(c, a):
    """tol_rel for a case: scaled by depth for models over 12 layers."""
    layers = LAYERS.get(arg_value(c["args"], "-m"), 1)
    return a.tol_rel * max(1.0, layers / 12.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", required=True, help="fast A64 binary under test")
    ap.add_argument("--exact", required=True, help="exact A64 binary (test-e2e-a64 verified)")
    ap.add_argument("--fast-args", default="", help="extra arguments for every fast-binary run (e.g. --no-q4k-batch)")
    ap.add_argument("--run", default="")
    ap.add_argument("--golden", default="build/golden-e2e")
    ap.add_argument("--filter", default="")
    ap.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--timeout", type=float, default=40.0)
    ap.add_argument("--tol-rel", type=float, default=0.04)
    ap.add_argument("--ignore-threads", action="store_true",
                    help="as e2e.py compare --ignore-threads (recordings made under qemu-user)")
    a = ap.parse_args()
    man = e2e.load_manifest(a.golden)
    LAYERS.update({m["file"]: m["layers"] for m in man["models"]["models"]})
    MODEL_IDS.update({m["file"]: m["ids"] for m in man["models"]["models"] if "ids" in m})
    models_dir = os.path.join(a.golden, "models")
    cases = e2e.kernel_suite_cases(man["cases"])
    if a.filter:
        rx = re.compile(a.filter)
        cases = [c for c in cases if rx.search(c["name"])]
    if not cases:
        sys.exit("fast_e2e: filter selected no cases")
    cdir = os.path.join(a.golden, "cases")

    def job(c):
        r = e2e.run_case(dict(c, args=a.fast_args.split() + list(c["args"])), a.fast, a.run, models_dir, a.timeout)
        # run-time selection build: drop ", kernel=<name>" (one per decode line)
        n_dec = r["stderr"].count(b"[asm-llm] decode : ")
        r["stderr"], knames = e2e.strip_kernel_suffix(r["stderr"])
        base = os.path.join(cdir, c["name"])
        g_out = open(f"{base}.stdout", "rb").read()
        g_err = open(f"{base}.stderr", "rb").read()
        # same golden rewrites as e2e.check_case: usage text, then default -t
        g_out = e2e.usage_to_a64(g_out)
        g_err = e2e.usage_to_a64(g_err)
        gm_err, g_nm = e2e.mask_timing(g_err)
        am_err, a_nm = e2e.mask_timing(r["stderr"])
        numeric = c["timing_lines"] > 0
        problems, notes = [], []
        if knames and len(knames) != n_dec:
            problems.append(f"{len(knames)} kernel suffixes for {n_dec} decode lines")
        if e2e.default_t(c["args"]) and not a.ignore_threads:
            gm_err, n_rw, n_dec = e2e.set_decode_threads(gm_err, e2e.X86_DEFAULT_THREADS, e2e.a64_default_threads())
            if n_rw != n_dec:
                problems.append(f"default-threads rule: rewrote {n_rw} of {n_dec} decode lines")
        if a.ignore_threads:
            gm_err = e2e.DECODE_THREADS_RE.sub(rb"\1*", gm_err)
            am_err = e2e.DECODE_THREADS_RE.sub(rb"\1*", am_err)
        if r["rc"] != c["rc"]:
            problems.append(f"exit code {r['rc']} != {c['rc']}")
        if g_nm != a_nm:
            problems.append(f"statistics lines: golden {g_nm}, fast {a_nm}")
        files_same = True
        for k, meta in c["files"].items():
            got = r["files"].get(k)
            if meta is None:
                if got is not None:
                    problems.append(f"{k}: fast wrote a file, x86 did not")
                continue
            g = open(f"{base}.{k}", "rb").read()
            if got != g:
                files_same = False
                if not numeric:
                    problems.append(f"{k} differs")
                    continue
                lim = model_limit(arg_value(c["args"], "-m"))
                ok, tol, md, msg = logit_check(g, got, case_tol_rel(c, a), lim)
                if not ok:
                    problems.append(f"{k}: {msg}")
                else:
                    notes.append(f"{k} within bound: {msg}")
                    E, F = floats(g), floats(got)
                    i1, margin = top2(E, lim)
                    f1, _ = top2(F, lim)
                    if margin > 2 * tol and f1 != i1:
                        problems.append(f"{k}: fast argmax {f1} != exact {i1} with margin {margin:.3g} > 2*tol")
        same = (g_out == r["stdout"] and gm_err == am_err and files_same)
        if not numeric:
            kind = "plain"
            if g_out != r["stdout"]:
                problems.append(f"stdout differs at byte {e2e.first_diff(g_out, r['stdout'])}")
            if gm_err != am_err:
                problems.append(f"stderr differs at byte {e2e.first_diff(gm_err, am_err)}")
        else:
            kind = "numeric"
            if not same and not problems:
                if g_out != r["stdout"] or gm_err != am_err:
                    analyse(c, r, a, models_dir, g_out, g_err, problems, notes)
        return c, kind, same, problems, notes, r["secs"]

    stats = dict(plain=0, numeric_same=0, numeric_bound=0, near_tie=0)
    fails = []
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(job, c) for c in cases]
        for fut in futs:
            try:
                c, kind, same, problems, notes, secs = fut.result()
            except subprocess.TimeoutExpired as e:
                fails.append(f"TIMEOUT: {' '.join(map(str, e.cmd))[:200]}")
                continue
            if not problems:
                if kind == "plain":
                    stats["plain"] += 1
                elif same:
                    stats["numeric_same"] += 1
                elif any(n.startswith(("near tie", "sampled")) for n in notes):
                    stats["near_tie"] += 1
                else:
                    stats["numeric_bound"] += 1
            tag = "FAIL" if problems else ("same" if same else "ok~ ")
            print(f"  {tag} {kind:7s} {c['name']:45s} {secs:7.2f}s", file=sys.stderr)
            for n in notes:
                print(f"         {n}", file=sys.stderr)
            if problems:
                fails.append(c["name"] + ":\n    " + "\n    ".join(problems))
    print(f"fast e2e: {stats['plain']} non-numeric byte-identical, {stats['numeric_same']} numeric "
          f"byte-identical, {stats['numeric_bound']} numeric within logit bound (output identical), "
          f"{stats['near_tie']} explained near-tie divergences, {len(fails)} failed "
          f"(of {len(cases)}; tol_rel {a.tol_rel})")
    if fails:
        for f in fails:
            print("  " + f)
        sys.exit(1)


if __name__ == "__main__":
    main()

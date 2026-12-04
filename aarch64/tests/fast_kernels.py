#!/usr/bin/env python3
"""Fast-mode (A64_EXACT=0) kernel tests for matmul_q8_0_range.

Pure standard library, so it runs natively on a bare aarch64 box
(make test-fast-kernels-a64 A64_PREFIX= A64_RUN=).

Drivers: the exact golden driver (build/a64/kt_a64, verified byte-exact with
x86 by test-kernels-a64) and one kt_a64-vN per fast variant (same driver
source linked with matmul.s assembled with A64_EXACT=0 Q8_VARIANT=N, so every
call also goes through the AAPCS64 callee-saved check of kt_a64.s).
--tuned adds drivers of tunable builds (Q8_VARIANT=0, make test-tune-a64): each
gets every check of its family and must be byte-identical with the first
listed variant of that family. The drivers of an A64_PORTABLE build are added
the same way (make test-portable-fast-a64), run with --tuned-run.

Part A, golden inputs. The matmul_q8_0_range records of build/golden whose
processed rows [r0, r1) contain no weight byte -128 (0x80) are replayed (the
fast kernels' contract is weights in [-127, 127]; out-of-range rows may hold
-128, they are never read). For every variant:
  * bytes outside [r0, r1) keep the golden fill pattern;
  * A5 (v19) output is byte-identical with the golden (= exact) output;
  * every other variant is within the bound below of the golden output;
  * variants of one arithmetic family are byte-identical with each other.

Part B, row independence. Random in-contract matrices (several K incl. tails,
v1 and v2 scales); each row alone ([r, r+1)), the whole range, every length
1..9 at offsets 0..3 and end-aligned (covers the 2- and 4-row groupings and
all leftovers), random ranges, empty and reversed ranges. Per variant every
row must be BYTE-identical to its single-row result, rows outside the range
untouched. Plus A5 == exact, family equality and the bound vs exact.

Error bound (float summation reordering only; see DESIGN.md). For one row let
s_b = fl(ws_b * xs_b) (computed identically by every variant) and d_{b,j} the
exact int lane dots (8 lanes of 4 products per 32-byte block). Every variant
evaluates S = sum_b s_b * sum_j d_{b,j} exactly in integers inside a block
(sdot, addp, add are exact; |block total| < 2^24 so scvtf is exact) and then
as a float sum of terms t = D * s_b where each D is a sum of some d_{b,j}; an
fmla/fmadd rounds once (product not rounded), each fadd/faddp once. With h the
largest number of roundings any term passes through,
    |computed - S| <= gamma_h * T + N * 2^-150,
    T = sum_b |s_b| * sum_j |d_{b,j}|  (>= sum |t| for every grouping),
    gamma_h = h*u / (1 - h*u), u = 2^-24, N = number of rounded operations
(the N * 2^-150 term covers gradual underflow, absolute error <= 2^-150 per
operation). h <= ceil(nb/4) + 3 (accumulator chain incl. tail blocks) + 5
(row reduction) for every variant and for the exact kernel; N <= 8*nb + 16.
Hence
    |fast - exact| <= 2 * gamma_h * T + 2 * N * 2^-150.
T is evaluated in float64 and inflated by (1 + 2^-40). Rows whose exact result
is not finite, or where T * (1 + gamma_h) overflows float32, are excluded from
the bound check (overflow can then depend on the order) and counted.
"""

import argparse
import json
import math
import os
import random
import shlex
import struct
import subprocess
import sys

HDR = 128
OP_QUANT, OP_MATMUL = 17, 19
FILL = b"\xA5\xA5\xA5\x7F"
U = 2.0 ** -24
FLT_MAX = struct.unpack("<f", b"\xff\xff\x7f\x7f")[0]
FAMILY = {1: 1, 2: 2, 15: 2, 16: 2, 19: 5}
EXACT_FAMILY = 5   # exact mode is the A5 arithmetic (docs/VERIFICATION.md)


def fam(v):
    """Arithmetic family of a variant number or of a tuned config name."""
    return FAMILY[v] if isinstance(v, int) else TUNED_FAMILY[v]


def vname(v):
    return f"v{v:<3d}" if isinstance(v, int) else v


def lead_of(kts, v):
    """First driver (in command-line order) of v's arithmetic family."""
    return next(u for u, _ in kts if fam(u) == fam(v))


TUNED_FAMILY = {}
CHUNK = 48 * 1024 * 1024          # max driver input per run (kt_a64 IN_MAX is 96 MiB)


# ----------------------------------------------------------------------------
# records
# ----------------------------------------------------------------------------
class Rec:
    def __init__(self, op):
        self.op = op
        self.args = [0] * 12
        self.body = bytearray()
        self.out_off = self.out_len = 0

    def add(self, data):
        self.body += b"\0" * ((-len(self.body)) % 64)
        off = HDR + len(self.body)
        self.body += data
        return off

    def out_new(self, n, fill):
        self.out_off = self.add((fill * (n // len(fill) + 1))[:n])
        self.out_len = n

    def bytes(self):
        total = HDR + len(self.body)
        total += (-total) % 64
        hdr = struct.pack("<4Q", self.op, total, self.out_off, self.out_len)
        hdr += struct.pack("<12Q", *[a & 0xFFFFFFFFFFFFFFFF for a in self.args])
        return (hdr + bytes(self.body)).ljust(total, b"\0")


def split_records(blob):
    off = 0
    while off < len(blob):
        op, ln, oo, ol = struct.unpack_from("<4Q", blob, off)
        args = struct.unpack_from("<12Q", blob, off + 32)
        yield dict(op=op, raw=blob[off:off + ln], args=args, out_off=oo, out_len=ol)
        off += ln


def runner_of(args, v):
    """The emulator command of a driver: --tuned-run for the --tuned ones if it is given."""
    return args.a64_run if isinstance(v, int) or args.tuned_run is None else args.tuned_run


def run_driver(binary, runner, recs):
    """Run a kt driver over a list of record byte strings; return list of outputs."""
    outs = []
    i = 0
    while i < len(recs):
        blob, lens = bytearray(), []
        while i < len(recs) and (not lens or len(blob) + len(recs[i][0]) <= CHUNK):
            blob += recs[i][0]
            lens.append(recs[i][1])
            i += 1
        cmd = shlex.split(runner) + [os.path.abspath(binary)]
        p = subprocess.run(cmd, input=bytes(blob), capture_output=True)
        if p.returncode != 0:
            raise RuntimeError(f"{binary}: exit {p.returncode}: {p.stderr[:300]!r}")
        if len(p.stdout) != sum(lens):
            raise RuntimeError(f"{binary}: output {len(p.stdout)} B, expected {sum(lens)}")
        o = 0
        for n in lens:
            outs.append(p.stdout[o:o + n])
            o += n
    return outs


def stride_of(K, fp16):
    return K + (K >> 4 if fp16 else K >> 3)


def quant_rec(xbytes, K):
    r = Rec(OP_QUANT)
    r.args[0] = r.add(xbytes)
    r.args[1] = K
    r.out_new(K + K // 8, b"\xA5")
    return r


def matmul_rec(fp16, W, xbytes, K, M, r0, r1):
    r = Rec(OP_MATMUL)
    r.args[:6] = [fp16, r.add(W), r.add(xbytes), K, r0, r1]
    r.out_new(M * 4, FILL)
    return r


# ----------------------------------------------------------------------------
# bound
# ----------------------------------------------------------------------------
def f32(v):
    try:
        return struct.unpack("<f", struct.pack("<f", v))[0]
    except OverflowError:
        return math.copysign(math.inf, v)


def row_bound(wrow, fp16, K, xq, xs):
    """Return the |fast - exact| bound for one row, or None if not applicable."""
    nb = K // 32
    w = struct.unpack(f"<{K}b", wrow[:K])
    if fp16:
        ws = struct.unpack(f"<{nb}e", wrow[K:K + 2 * nb])
    else:
        ws = struct.unpack(f"<{nb}f", wrow[K:K + 4 * nb])
    T = 0.0
    for b in range(nb):
        s = f32(ws[b] * xs[b])
        if not math.isfinite(s):
            return None
        if s == 0.0:
            continue
        o = 32 * b
        a = 0
        for j in range(8):
            q = o + 4 * j
            a += abs(w[q] * xq[q] + w[q + 1] * xq[q + 1] + w[q + 2] * xq[q + 2] + w[q + 3] * xq[q + 3])
        T += abs(s) * a
    h = -(-nb // 4) + 8
    gamma = h * U / (1 - h * U)
    if not math.isfinite(T) or T * (1 + gamma) >= FLT_MAX:
        return None
    N = 8 * nb + 16
    return 2 * gamma * T * (1 + 2.0 ** -40) + 2 * N * 2.0 ** -150


def unq(q, K):
    return struct.unpack(f"<{K}b", q[:K]), struct.unpack(f"<{K // 32}f", q[K:K + K // 8])


def f32s(b):
    return struct.unpack(f"<{len(b) // 4}f", b)


# ----------------------------------------------------------------------------
class Report:
    def __init__(self, max_report):
        self.bad = 0
        self.lines = []
        self.max = max_report

    def fail(self, msg):
        self.bad += 1
        if len(self.lines) < self.max:
            self.lines.append("    " + msg)


def check_case(rep, label, v, got, exp_fill, r0, r1, M, ref_bytes, ref_kind, bounds, ref_vals):
    """Common per-output checks. ref_bytes: bytes that must match exactly (or None),
    bounds/ref_vals: per-row bound vs exact values (None entries = skipped)."""
    ok = True
    for r in range(M):
        g = got[4 * r:4 * r + 4]
        if not (r0 <= r < r1):
            if g != exp_fill[4 * r:4 * r + 4]:
                rep.fail(f"v{v} {label}: row {r} outside [{r0},{r1}) was written ({g.hex()})")
                ok = False
            continue
        if ref_bytes is not None and g != ref_bytes[4 * r:4 * r + 4]:
            rep.fail(f"v{v} {label}: row {r} {g.hex()} != {ref_kind} {ref_bytes[4 * r:4 * r + 4].hex()}")
            ok = False
        if bounds is not None and bounds[r] is not None:
            e = ref_vals[r]
            f = struct.unpack("<f", g)[0]
            if not (abs(f - e) <= bounds[r]):
                rep.fail(f"v{v} {label}: row {r} fast {f!r} exact {e!r} |diff| {abs(f - e):.3g} "
                         f"> bound {bounds[r]:.3g}")
                ok = False
    return ok


# ----------------------------------------------------------------------------
def part_a(args, kts, exact_kt):
    man = json.load(open(os.path.join(args.golden, "MANIFEST.json")))
    k = next(k for k in man["kernels"] if k["name"] == "matmul_q8_0_range")
    cases = []
    n_total = 0
    for ch in k["chunks"]:
        blob = open(os.path.join(args.golden, ch["base"] + ".in"), "rb").read()
        out = open(os.path.join(args.golden, ch["base"] + ".out"), "rb").read()
        o = 0
        for rec, lab, n in zip(split_records(blob), ch["labels"], ch["out_lens"]):
            exp = out[o:o + n]
            o += n
            n_total += 1
            a = rec["args"]
            fp16, K, r0, r1 = a[0], a[3], a[4], a[5]
            M = rec["out_len"] // 4
            st = stride_of(K, fp16)
            raw = rec["raw"]
            W = raw[a[1]:a[1] + M * st]
            rows = range(r0, r1) if r0 < r1 else range(0)
            if any(0x80 in W[r * st:r * st + K] for r in rows):
                continue
            fill = raw[rec["out_off"]:rec["out_off"] + n]
            cases.append(dict(label=lab, raw=raw, exp=exp, fill=fill, fp16=fp16, K=K, r0=r0,
                              r1=r1, M=M, W=W, x=raw[a[2]:a[2] + 4 * K], st=st))
    # quantized activations from the exact driver, for the bound
    need = [c for c in cases if c["r0"] < c["r1"]]
    qouts = run_driver(exact_kt, args.a64_run, [(quant_rec(c["x"], c["K"]).bytes(), c["K"] + c["K"] // 8)
                                                for c in need])
    n_skip = 0
    for c, q in zip(need, qouts):
        xq, xs = unq(q, c["K"])
        ev = f32s(c["exp"])
        c["bounds"] = [None] * c["M"]
        for r in range(c["r0"], c["r1"]):
            b = None
            if math.isfinite(ev[r]):
                b = row_bound(c["W"][r * c["st"]:(r + 1) * c["st"]], c["fp16"], c["K"], xq, xs)
            if b is None:
                n_skip += 1
            c["bounds"][r] = b
    print(f"part A (golden inputs): {len(cases)} of {n_total} matmul records in contract "
          f"(no -128 weight in [r0, r1)); {sum(c['r1'] - c['r0'] for c in need)} rows, "
          f"{n_skip} rows excluded from the bound (non-finite exact result or float32 overflow possible)")
    results = {}
    total_bad = 0
    for v, kt in kts:
        rep = Report(args.max_report)
        outs = run_driver(kt, runner_of(args, v), [(c["raw"], len(c["exp"])) for c in cases])
        results[v] = outs
        maxrel = 0.0
        for c, got in zip(cases, outs):
            exact_ref = c["exp"] if fam(v) == EXACT_FAMILY else None
            check_case(rep, c["label"], v, got, c["fill"], c["r0"], c["r1"], c["M"], exact_ref,
                       "exact", c.get("bounds"), f32s(c["exp"]))
            for r in range(c["r0"], c["r1"]) if c["r0"] < c["r1"] else ():
                b = c["bounds"][r]
                if b:
                    d = abs(struct.unpack("<f", got[4 * r:4 * r + 4])[0] - f32s(c["exp"])[r])
                    maxrel = max(maxrel, d / b)
        lead = lead_of(kts, v)
        if lead != v:
            for c, got, ref in zip(cases, outs, results[lead]):
                if got != ref:
                    rep.fail(f"{vname(v)} {c['label']}: differs from {vname(lead)} (same arithmetic family)")
        st = "PASS" if rep.bad == 0 else "FAIL"
        extra = "byte-identical with exact" if fam(v) == EXACT_FAMILY else f"max |diff|/bound {maxrel:.3f}"
        print(f"{st}  A {vname(v)} {len(cases):5d} cases  {rep.bad:4d} problems  ({extra})")
        for l in rep.lines:
            print(l)
        total_bad += rep.bad
    return total_bad


# ----------------------------------------------------------------------------
def gen_matrix(rng, K, M, fp16):
    nb = K // 32
    skew = rng.random() < 0.3
    rows = bytearray()
    for _ in range(M):
        if skew:
            q = [max(-127, min(127, int(round(rng.gauss(0, 40))))) for _ in range(K)]
        else:
            q = [rng.randint(-127, 127) for _ in range(K)]
        rows += struct.pack(f"<{K}b", *q)
        if fp16:
            s = [abs(rng.gauss(0, 0.01)) * (-1 if rng.random() < 0.15 else 1) for _ in range(nb)]
            rows += struct.pack(f"<{nb}e", *s)
        else:
            s = [rng.gauss(0, 0.01) if rng.random() > 0.05 else 0.0 for _ in range(nb)]
            rows += struct.pack(f"<{nb}f", *s)
    scale = rng.choice([1e-3, 0.5, 3.0, 100.0])
    x = [rng.gauss(0, scale) for _ in range(K)]
    for _ in range(rng.randint(0, 3)):                  # a few spikes / zero blocks
        i = rng.randrange(K)
        x[i] *= 1000.0
    if rng.random() < 0.2:
        b = rng.randrange(nb)
        x[32 * b:32 * b + 32] = [0.0] * 32
    return bytes(rows), struct.pack(f"<{K}f", *x)


def ranges_for(rng, M):
    rs = [(r, r + 1) for r in range(M)]
    rs.append((0, M))
    for L in range(1, min(M, 9) + 1):
        for a in range(0, 4):
            if a + L <= M:
                rs.append((a, a + L))
        rs.append((M - L, M))
    for _ in range(6):
        a = rng.randrange(M)
        rs.append((a, rng.randint(a, M)))
    rs.append((M // 2, M // 2))                          # empty
    if M > 1:
        rs.append((M - 1, 0))                            # reversed: no-op
    out = []
    for r in rs:
        if r not in out:
            out.append(r)
    return out


def part_b(args, kts, exact_kt):
    rng = random.Random(args.seed)
    Ks = [32, 64, 96, 128, 160, 224, 256, 288, 384, 416, 608, 640, 1024, 1056, 3072,
          2560, 4096, 6144, 9728]   # Qwen3-0.6B, 1.7B and 4B row lengths
    mats = []
    for i, K in enumerate(Ks * 2):
        fp16 = i % 2 if i < len(Ks) else 1 - i % 2
        M = rng.randint(1, 13) if K < 2560 else rng.randint(5, 9)
        if i in (3, len(Ks) + 3):
            M = 37
        W, x = gen_matrix(rng, K, M, fp16)
        mats.append(dict(K=K, M=M, fp16=fp16, W=W, x=x, ranges=ranges_for(rng, M)))
    # Q8_MAX_K, random; and saturated int dots (every |w| = |xq| = 127)
    for fp16 in (0, 1):
        W, x = gen_matrix(rng, 16384, 5, fp16)
        mats.append(dict(K=16384, M=5, fp16=fp16, W=W, x=x, ranges=ranges_for(rng, 5)))
    for fp16, K in ((1, 16384), (0, 1056)):
        M, nb = 6, K // 32
        W = bytearray()
        for r in range(M):
            sg = 1 if r % 2 == 0 else -1
            W += struct.pack(f"<{K}b", *[127 * sg] * K)
            W += struct.pack(f"<{nb}e" if fp16 else f"<{nb}f", *[0.0078125] * nb)
        x = struct.pack(f"<{K}f", *[(-1.0) ** (i // 32) for i in range(K)])
        mats.append(dict(K=K, M=M, fp16=fp16, W=bytes(W), x=x, ranges=ranges_for(rng, M)))
    recs = []
    for m in mats:
        for (r0, r1) in m["ranges"]:
            recs.append((matmul_rec(m["fp16"], m["W"], m["x"], m["K"], m["M"], r0, r1).bytes(), 4 * m["M"]))
    nrec = len(recs)
    # exact reference: whole range per matrix, plus quantized x for the bound
    ex = run_driver(exact_kt, args.a64_run,
                    [(matmul_rec(m["fp16"], m["W"], m["x"], m["K"], m["M"], 0, m["M"]).bytes(), 4 * m["M"])
                     for m in mats])
    qs = run_driver(exact_kt, args.a64_run, [(quant_rec(m["x"], m["K"]).bytes(), m["K"] + m["K"] // 8)
                                             for m in mats])
    for m, e, q in zip(mats, ex, qs):
        xq, xs = unq(q, m["K"])
        st = stride_of(m["K"], m["fp16"])
        m["exact"] = e
        m["bounds"] = [row_bound(m["W"][r * st:(r + 1) * st], m["fp16"], m["K"], xq, xs) for r in range(m["M"])]
    print(f"part B (row independence): {len(mats)} random matrices, {nrec} range calls per variant")
    singles_by_v = {}
    total_bad = 0
    fill = lambda M: FILL * M
    for v, kt in kts:
        rep = Report(args.max_report)
        outs = run_driver(kt, runner_of(args, v), recs)
        i = 0
        singles_all = []
        for m in mats:
            M = m["M"]
            singles = bytearray(fill(M))
            got_by_range = {}
            for (r0, r1) in m["ranges"]:
                got_by_range[(r0, r1)] = outs[i]
                if r1 == r0 + 1:
                    singles[4 * r0:4 * r0 + 4] = outs[i][4 * r0:4 * r0 + 4]
                i += 1
            singles = bytes(singles)
            singles_all.append(singles)
            lab = f"K={m['K']} M={M} fp16={m['fp16']}"
            # single-row results vs exact
            check_case(rep, lab + " singles", v, singles, fill(M), 0, M, M,
                       m["exact"] if fam(v) == EXACT_FAMILY else None, "exact", m["bounds"], f32s(m["exact"]))
            for (r0, r1), got in got_by_range.items():
                check_case(rep, lab + f" rows=[{r0},{r1})", v, got, fill(M), r0, r1, M, singles,
                           "single-row result", None, None)
        singles_by_v[v] = singles_all
        lead = lead_of(kts, v)
        if lead != v:
            for m, a, b in zip(mats, singles_all, singles_by_v[lead]):
                if a != b:
                    rep.fail(f"{vname(v)} K={m['K']} M={m['M']}: differs from {vname(lead)} (same arithmetic family)")
        st = "PASS" if rep.bad == 0 else "FAIL"
        print(f"{st}  B {vname(v)} {nrec:5d} calls  {rep.bad:4d} problems")
        for l in rep.lines:
            print(l)
        total_bad += rep.bad
    return total_bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact-kt", required=True)
    ap.add_argument("--var-dir", required=True, help="directory with kt_a64-vN")
    ap.add_argument("--variants", default="1 2 15 16 19")
    ap.add_argument("--tuned", default="",
                    help="extra drivers 'name:family:path ...' (tunable builds); each must be "
                         "byte-identical with the first listed driver of its family")
    ap.add_argument("--a64-run", default="")
    ap.add_argument("--tuned-run", default=None,
                    help="run the --tuned drivers with this command (default: --a64-run), e.g. the "
                         "ARMv8.0 build's drivers under a CPU model without dotprod")
    ap.add_argument("--golden", required=True)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--parts", default="AB")
    ap.add_argument("--max-report", type=int, default=6)
    args = ap.parse_args()
    vs = [int(v) for v in args.variants.replace(",", " ").split()]
    for v in vs:
        if v not in FAMILY:
            sys.exit(f"unknown variant {v}")
    kts = [(v, os.path.join(args.var_dir, f"kt_a64-v{v}")) for v in vs]
    for t in args.tuned.split():
        name, f, path = t.split(":", 2)
        if int(f) not in (1, 2, 5):
            sys.exit(f"bad family in {t}")
        TUNED_FAMILY[name] = int(f)
        kts.append((name, path))
    for v, _ in kts:
        if not isinstance(v, int) and not any(isinstance(u, int) and fam(u) == fam(v) for u, _ in kts):
            sys.exit(f"tuned driver {v}: no variant of family {fam(v)} listed to compare with")
    for _, kt in kts + [(0, args.exact_kt)]:
        if not os.path.isfile(kt):
            sys.exit(f"missing driver {kt}")
    bad = 0
    if "A" in args.parts:
        bad += part_a(args, kts, args.exact_kt)
    if "B" in args.parts:
        bad += part_b(args, kts, args.exact_kt)
    print(f"{'ALL PASS' if bad == 0 else 'FAILURES'}: fast kernels ({len(kts)} drivers), {bad} problems")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

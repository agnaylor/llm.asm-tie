#!/usr/bin/env python3
"""q4kb_quant / q4kb_range (aarch64/q4kb.inc) byte for byte against a
reference of the same arithmetic (kt_q4kb driver, i8mm needed: qemu -cpu max;
kt_q4kp / kt_q4kq with --sdot: q4kp_range / q4kq_range, no i8mm needed).

Per vector: one scale per 256 values (xs = max|x| * fl(1/127), codes =
round-half-even(x * fl(127 / max|x|)) in [-127, 127]), S_j = the codes' sum
per 32. Per row and super-block: ACC = sum_j sc_j * T_j, MIN = sum_j m_j * S_j
(T_j = unsigned codes x activation codes), then F = fma(F, float(ACC),
fl(d * xs)) and F = fma(F, -float(MIN), fl(dmin * xs)), rounded once each.

  q4kb_test.py --bin build/a64/kt_q4kb [--run "qemu-aarch64 -cpu max"]
"""
import argparse, random, shlex, struct, subprocess, sys
from fractions import Fraction
import numpy as np

F32 = np.float32


def rnd32(fr):
    """Fraction -> nearest float32, ties to even."""
    x = F32(float(fr))
    best = None
    for c in (np.nextafter(x, F32(-np.inf)), x, np.nextafter(x, F32(np.inf))):
        d = abs(Fraction(float(c)) - fr)
        key = (d, int(np.frombuffer(c.tobytes(), np.uint32)[0]) & 1)
        if best is None or key < best[0]:
            best = (key, c)
    return best[1]


def fma(a, b, c):
    return rnd32(Fraction(float(a)) + Fraction(float(b)) * Fraction(float(c)))


def quant(x):
    inv127 = np.frombuffer(struct.pack("<I", 0x3C010204), F32)[0]
    codes, xs, sums = [], [], []
    for s in range(0, len(x), 256):
        blk = x[s:s + 256]
        m = F32(np.max(np.abs(blk)))
        xs.append(F32(m * inv127))
        idv = F32(F32(127.0) / m) if m > 0 else F32(0)
        c = np.rint((blk * idv).astype(F32)).astype(np.int64)
        c = np.clip(c, -127, 127)
        codes.append(c)
        sums.extend(int(c[j:j + 32].sum()) for j in range(0, 256, 32))
    return np.concatenate(codes), xs, sums


def make_row(K, rng):
    q = [rng.randrange(16) for _ in range(K)]
    codes = bytearray()
    for g in range(0, K, 64):
        for j in range(32):
            codes.append(q[g + j] | (q[g + 32 + j] << 4))
    hdrs, sc, mn, d, dm = bytearray(), [], [], [], []
    for s in range(K // 256):
        dd = F32(rng.uniform(-0.02, 0.02)); dmn = F32(rng.uniform(0, 0.02))
        scs = [rng.randrange(64) for _ in range(8)]; ms = [rng.randrange(64) for _ in range(8)]
        hb = 0
        for j in range(8):
            hb |= (scs[j] >> 4) << (2 * j)
            hb |= (ms[j] >> 4) << (16 + 2 * j)
        hdrs += np.float16(dd).tobytes() + np.float16(dmn).tobytes()
        hdrs += bytes((scs[j] & 15) | ((ms[j] & 15) << 4) for j in range(8))
        hdrs += struct.pack("<I", hb)
        sc.append(scs); mn.append(ms)
        d.append(F32(np.float16(dd))); dm.append(F32(np.float16(dmn)))
    return bytes(codes) + bytes(hdrs), (q, sc, mn, d, dm)


def ref(rows, X, K):
    out = []
    for x in X:
        codes, xs, sums = quant(x)
        o = []
        for q, sc, mn, d, dm in rows:
            f = F32(0)
            for s in range(K // 256):
                acc = mins = 0
                for j in range(8):
                    lo = s * 256 + 32 * j
                    t = sum(q[lo + i] * int(codes[lo + i]) for i in range(32))
                    acc += sc[s][j] * t
                    mins += mn[s][j] * sums[s * 8 + j]
                dx = F32(d[s] * xs[s]); dmx = F32(dm[s] * xs[s])
                f = fma(f, F32(acc), dx)
                f = fma(f, -F32(mins), dmx)
            o.append(f)
        out.append(o)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--sdot", action="store_true", help="kt_q4kp / kt_q4kq: sdot only, no i8mm needed")
    a = ap.parse_args()
    if not a.run and not a.sdot:                # native: smmla needs i8mm
        try:
            feats = open("/proc/cpuinfo").read()
        except OSError:
            feats = ""
        if " i8mm" not in feats:
            print("SKIP q4kb_test: this CPU has no i8mm"); return
    rng = random.Random(5)
    cases = [(256, 4, 1), (512, 13, 2), (512, 7, 3), (768, 9, 5), (512, 16, 8), (256, 5, 7), (1024, 6, 4), (256, 3, 31)]
    fails = 0
    for K, M, B in cases:
        rows, meta = [], []
        for _ in range(M):
            b, mt = make_row(K, rng); rows.append(b); meta.append(mt)
        X = [np.array([rng.gauss(0, 1) * (3 if i % 97 == 0 else 1) for i in range(K)], F32) for _ in range(B)]
        if B > 2:
            X[1][:256] = 0                      # a super-block of zeros: xs 0
        blob = struct.pack("<QQQ", K, M, B) + b"".join(rows) + b"".join(x.tobytes() for x in X)
        r = subprocess.run(shlex.split(a.run) + [a.bin], input=blob, capture_output=True)
        got = np.frombuffer(r.stdout, F32)
        want = np.array(ref(meta, X, K), F32).reshape(-1)
        if r.returncode or got.size != want.size or got.tobytes() != want.tobytes():
            bad = int(np.sum(got != want)) if got.size == want.size else -1
            print(f"FAIL K={K} M={M} B={B}: rc {r.returncode}, {bad} of {want.size} differ"
                  + (f", e.g. {got[got != want][:3]} vs {want[got != want][:3]}" if bad > 0 else ""))
            fails += 1
        else:
            print(f"ok   K={K} M={M} B={B}: {want.size} results byte for byte")
    print("q4kb_test:", "all passed" if not fails else f"{fails} failed")
    sys.exit(1 if fails else 0)


main()

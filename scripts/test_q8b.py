#!/usr/bin/env python3
"""Q8_0 matmul kernels of the x86 engine (build/test_q8b), byte for byte.

For random shapes, token counts, row splits and both scale formats (v2 fp16,
v1 fp32), the driver runs the AVX2 batched kernel, the AVX-512 VNNI batched
kernel (q8v_batch_range, where the CPU has AVX512F/DQ/BW/VL + AVX512_VNNI)
and the 1-token kernels for each token (AVX2, and q8v_range with VNNI). All
must give the same bytes: the AVX2 1-token kernel is the arithmetic of the
x86 recordings and of the ARM exact build. Weight bytes of -128 (outside what the exporter writes, which
the AVX2 kernel maps through vpsignb) are planted in some cases, as are
all-zero tokens, K not a multiple of 128 (the VNNI kernel then leaves the
row to the AVX2 kernel) and extreme scales.

--bench prints the fastest call of each batched kernel per shape.
--need-vnni fails when the CPU has no VNNI kernel (for hardware runs).
"""
import argparse
import struct
import subprocess
import sys

import numpy as np


def make_rows(rng, M, K, fp16, minus128=0.0, scale=0.02):
    q = rng.integers(-127, 128, size=(M, K), dtype=np.int16)
    if minus128 > 0:
        mask = rng.random((M, K)) < minus128
        q[mask] = -128
    q = q.astype(np.int8)
    nb = K // 32
    s = (np.abs(rng.standard_normal((M, nb))) * scale + 1e-4).astype(np.float32)
    s[rng.random((M, nb)) < 0.1] *= -1
    if fp16:
        with np.errstate(over="ignore"):
            sb = s.astype(np.float16).tobytes()
        stride = K + nb * 2
    else:
        sb = s.tobytes()
        stride = K + nb * 4
    out = bytearray()
    sw = nb * (2 if fp16 else 4)
    for r in range(M):
        out += q[r].tobytes()
        out += sb[r * sw:(r + 1) * sw]
    assert len(out) == M * stride
    return bytes(out)


def make_x(rng, n, K, zero_tok=False, big=False):
    x = rng.standard_normal((n, K)).astype(np.float32)
    x[:, rng.integers(0, K, 4)] *= 20
    if big:
        x *= np.float32(1e18)
    if zero_tok and n > 1:
        x[rng.integers(0, n)] = 0
    return x


def run(binp, M, K, n, fp16, split, reps, x, w):
    inp = struct.pack("<6Q", M, K, n, fp16, split, reps) + x.tobytes() + w
    r = subprocess.run([binp], input=inp, capture_output=True, check=True)
    o = r.stdout
    vnni = struct.unpack_from("<Q", o, 0)[0]
    sz = 4 * n * M
    a = o[8:8 + sz]
    b = o[8 + sz:8 + 2 * sz]
    c = o[8 + 2 * sz:8 + 3 * sz]
    d = o[8 + 3 * sz:8 + 4 * sz]
    tm = struct.unpack_from("<4Q", o, 8 + 4 * sz) if reps else None
    return vnni, a, b, c, d, tm


def first_diff(p, q):
    fa = np.frombuffer(p, np.float32)
    fb = np.frombuffer(q, np.float32)
    i = int(np.nonzero(fa.view(np.uint32) != fb.view(np.uint32))[0][0])
    return i, fa[i], fb[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/test_q8b")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cases", type=int, default=60)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--need-vnni", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    if args.bench:
        print("shape (rows x K), tokens: batched AVX2 ms / VNNI ms; 1-token AVX2 / VNNI us (fastest of --reps calls, one thread)")
        for M, K in ((2048, 1024), (1024, 1024), (6144, 1024), (1024, 3072)):
            for n in (128, 32, 8):
                if n * M > (1 << 18):       # the driver's output buffers
                    continue
                x = make_x(rng, n, K)
                w = make_rows(rng, M, K, 1)
                vnni, a, b, c, d, tm = run(args.bin, M, K, n, 1, M // 2, args.reps, x, w)
                ok = a == b == c == d
                sp = tm[0] / tm[1] if tm[1] else 0
                s1 = tm[2] / tm[3] if tm[3] else 0
                print(f"{M:5d} x {K:5d}, {n:3d}: {tm[0]/1e6:8.3f} / {tm[1]/1e6:8.3f}  x{sp:.2f}"
                      f"   1 token: {tm[2]/1e3:8.1f} / {tm[3]/1e3:8.1f} us  x{s1:.2f}"
                      f"  vnni={vnni} same={ok}")
        return 0

    shapes = [(1, 128), (7, 128), (33, 256), (64, 1024), (37, 1152), (65, 3072),
              (16, 16384), (40, 96), (21, 1056), (9, 160), (5, 25600), (3, 32768)]
    fails = 0
    runs = 0
    vnni_seen = None
    for i in range(args.cases):
        M, K = shapes[i % len(shapes)]
        n = int(rng.choice([1, 2, 3, 4, 5, 7, 8, 13, 31, 32, 33, 77, 128]))
        if n * M > (1 << 18):
            n = max(1, (1 << 18) // M)
        fp16 = 1 if i % 3 else 0
        split = int(rng.integers(0, M + 1))
        m128 = [0.0, 0.0, 0.001, 0.05][i % 4]
        x = make_x(rng, n, K, zero_tok=(i % 5 == 0), big=(i % 17 == 16))
        w = make_rows(rng, M, K, fp16, minus128=m128,
                      scale=(1e20 if i % 19 == 18 else 0.02))
        vnni, a, b, c, d, _ = run(args.bin, M, K, n, fp16, split, 0, x, w)
        vnni_seen = vnni
        runs += 1
        tag = f"M={M} K={K} n={n} fp16={fp16} split={split} m128={m128}"
        if a != c:
            fails += 1
            print(f"FAIL AVX2 batch != 1-token: {tag} {first_diff(a, c)}")
        if b != a:
            fails += 1
            print(f"FAIL VNNI batch != AVX2 batch: {tag} {first_diff(b, a)}")
        if d != c:
            fails += 1
            print(f"FAIL VNNI 1-token != AVX2 1-token: {tag} {first_diff(d, c)}")
    # the VNNI kernels' 16 x 16 tile edges: 15/16/17 rows x 15/16/17 tokens
    for fp16 in (1, 0):
        for M in (15, 16, 17):
            for n in (15, 16, 17):
                x = make_x(rng, n, 384)
                w = make_rows(rng, M, 384, fp16)
                vnni, a, b, c, d, _ = run(args.bin, M, 384, n, fp16, M, 0, x, w)
                vnni_seen = vnni
                runs += 1
                tag = f"edge M={M} K=384 n={n} fp16={fp16}"
                for got, want, what in ((a, c, "AVX2 batch != 1-token"), (b, a, "VNNI batch != AVX2 batch"),
                                        (d, c, "VNNI 1-token != AVX2 1-token")):
                    if got != want:
                        fails += 1
                        print(f"FAIL {what}: {tag} {first_diff(got, want)}")
    print(f"test_q8b: {runs} cases, {fails} failures, VNNI kernel {'ran' if vnni_seen else 'NOT available (AVX2 only)'}")
    if args.need_vnni and not vnni_seen:
        print("FAIL: --need-vnni and this CPU has no AVX-512 VNNI")
        return 1
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

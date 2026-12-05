#!/usr/bin/env python3
"""Q4_K batched prefill of the x86 engine (build/test_q8b, weight mode 2), byte for byte.

For random Q4_K rows (asm layout: K/2 packed codes, then K/256 headers of
fp16 d, fp16 dmin, 8 x (sc_lo | m_lo << 4), u32 high bits), token counts and
row splits, the driver runs the AVX2 batched path (q4_batch_range: the
1-token kernel per row tile and token), the AVX-512 VNNI batched kernel
(q4kv_batch_range, where the CPU has it) and the 1-token kernel per token.
All must give the same bytes.

--bench prints the fastest call of each batched kernel per shape.
--need-vnni fails when the CPU has no VNNI kernel (for hardware runs).
"""
import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_q8b import make_x, run, first_diff  # noqa: E402


def make_rows(rng, M, K, scale=0.02):
    nsb = K // 256
    out = bytearray()
    for _ in range(M):
        out += rng.integers(0, 256, size=K // 2, dtype=np.uint8).tobytes()
        for _ in range(nsb):
            d = np.float16(abs(rng.standard_normal()) * scale + 1e-4)
            dm = np.float16(abs(rng.standard_normal()) * scale + 1e-4)
            out += np.array([d, dm], dtype=np.float16).tobytes()
            out += rng.integers(0, 256, size=8, dtype=np.uint8).tobytes()
            out += rng.integers(0, 1 << 32, dtype=np.uint64).astype(np.uint32).tobytes()
    assert len(out) == M * (K // 2 + K // 16)
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/test_q8b")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cases", type=int, default=40)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--need-vnni", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    if args.bench:
        print("Q4_K shape (rows x K), tokens: batched AVX2 ms / VNNI ms, default kernel (AMX where present) ms (fastest of --reps calls, one thread)")
        for M, K in ((2048, 1024), (1024, 3072), (2048, 2048)):
            for n in (128, 32, 8):
                if n * M > (1 << 18):
                    continue
                x = make_x(rng, n, K)
                w = make_rows(rng, M, K)
                vnni, a, b, c, d, tm = run(args.bin, M, K, n, 2, M // 2, args.reps, x, w)
                _, _, e, _, _, tm2 = run(args.bin, M, K, n, 2 | 0x100, M // 2, args.reps, x, w)
                ok = a == b == c == d == e
                sp = tm[0] / tm[1] if tm[1] else 0
                print(f"{M:5d} x {K:5d}, {n:3d}: {tm[0]/1e6:8.3f} / {tm[1]/1e6:8.3f}  x{sp:.2f}  default {tm2[1]/1e6:8.3f}  vnni={vnni} same={ok}")
        return 0

    shapes = [(1, 256), (7, 256), (33, 512), (64, 1024), (37, 1280), (65, 3072),
              (16, 16384), (5, 768)]
    fails = runs = 0
    vnni_seen = None
    for i in range(args.cases):
        M, K = shapes[i % len(shapes)]
        n = int(rng.choice([1, 2, 3, 4, 5, 7, 8, 13, 31, 32, 33, 77, 128]))
        if n * M > (1 << 18):
            n = max(1, (1 << 18) // M)
        split = int(rng.integers(0, M + 1))
        x = make_x(rng, n, K, zero_tok=(i % 5 == 0), big=(i % 11 == 7))
        w = make_rows(rng, M, K)
        vnni, a, b, c, d, _ = run(args.bin, M, K, n, 2, split, 0, x, w)
        _, _, e, _, _, _ = run(args.bin, M, K, n, 2 | 0x100, split, 0, x, w)
        vnni_seen = vnni
        runs += 1
        for name, p in (("vnni batch", b), ("default batch (AMX)", e), ("1-token", c), ("1-token vnni", d)):
            if p != a:
                fails += 1
                j, va, vb = first_diff(a, p)
                print(f"FAIL case {i} M={M} K={K} n={n} split={split}: avx2 batch != {name} at {j}: {va!r} vs {vb!r}")
                break
    print(f"test_q4kv: {runs} cases, {fails} failures; vnni={'yes' if vnni_seen else 'no'}")
    if args.need_vnni and not vnni_seen:
        print("FAIL: no VNNI kernel on this CPU")
        return 1
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

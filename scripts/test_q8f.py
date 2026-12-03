#!/usr/bin/env python3
"""Fast-mode Q8_0 kernels of the x86 engine (build/test_q8f), byte for byte.

Fast mode (--fast, shared/matmul_fast.inc) uses the ARM fast build's matmul
arithmetic (aarch64/DESIGN.md, family A5). For random shapes (K with and
without a tail past whole 128-byte groups, row counts that are not multiples
of 16, ranges split in two calls), token counts up to 128, v2 (fp16) and v1
(fp32) scales, weight bytes -128 in some cases, all-zero tokens and extreme
scales, in each kernel mode (0: AMX for the batched kernel where the CPU has
AMX-INT8, 2: VNNI only):
  * the batched kernel and the 1-token kernel equal the reference row kernel
    (q8f_row1) byte for byte;
  * with --a64-kt (kt_a64-v19, the A5 family of the ARM fast build, run under
    --a64-run), the reference equals the ARM kernel's output for every token,
    byte for byte.
--bench prints the fastest call of the fast and the exact kernels.
"""
import argparse
import os
import shlex
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aarch64", "tests"))
import fast_kernels as fk  # noqa: E402  (record format of the kt drivers)


def make_rows(rng, M, K, fp16, minus128=0.0, scale=0.02):
    q = rng.integers(-127, 128, size=(M, K), dtype=np.int16)
    if minus128 > 0:
        q[rng.random((M, K)) < minus128] = -128
    q = q.astype(np.int8)
    nb = K // 32
    s = (np.abs(rng.standard_normal((M, nb))) * scale + 1e-4).astype(np.float32)
    s[rng.random((M, nb)) < 0.1] *= -1
    with np.errstate(over="ignore"):
        sb = s.astype(np.float16).tobytes() if fp16 else s.tobytes()
    sw = nb * (2 if fp16 else 4)
    out = bytearray()
    for r in range(M):
        out += q[r].tobytes()
        out += sb[r * sw:(r + 1) * sw]
    return bytes(out)


def make_x(rng, n, K, zero_tok=False, big=False):
    x = rng.standard_normal((n, K)).astype(np.float32)
    x[:, rng.integers(0, K, 4)] *= 20
    if big:
        x *= np.float32(1e18)
    if zero_tok and n > 1:
        x[rng.integers(0, n)] = 0
    return x


def run(binp, M, K, n, fp16, split, mode, reps, x, w):
    inp = struct.pack("<7Q", M, K, n, fp16, split, mode, reps) + x.tobytes() + w
    o = subprocess.run([binp], input=inp, capture_output=True, check=True).stdout
    isa = struct.unpack_from("<q", o, 0)[0]
    if isa < 0:
        return isa, None, None, None, None
    sz = 4 * n * M
    g, b, d = o[8:8 + sz], o[8 + sz:8 + 2 * sz], o[8 + 2 * sz:8 + 3 * sz]
    tm = struct.unpack_from("<4Q", o, 8 + 3 * sz) if reps else None
    return isa, g, b, d, tm


def a64_ref(kt, runner, fp16, w, x, K, M):
    recs = []
    for t in range(x.shape[0]):
        r = fk.matmul_rec(fp16, w, x[t].tobytes(), K, M, 0, M)
        recs.append((r.bytes(), r.out_len))
    outs = fk.run_driver(kt, runner, recs)
    return b"".join(outs)


def first_diff(p, q):
    a = np.frombuffer(p, np.uint32)
    b = np.frombuffer(q, np.uint32)
    i = int(np.nonzero(a != b)[0][0])
    return i, hex(int(a[i])), hex(int(b[i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/test_q8f")
    ap.add_argument("--a64-kt", default=None)
    ap.add_argument("--a64-run", default="qemu-aarch64 -cpu max")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cases", type=int, default=40)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--need-amx", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    fk.CHUNK = getattr(fk, "CHUNK", 8 << 20)

    if args.bench:
        print("rows x K, tokens: batched fast / exact ms; 1 token fast / exact us (fastest of --reps, one thread)")
        for mode in (0, 2):
            for M, K in ((2048, 1024), (1024, 3072), (6144, 1024)):
                for n in (128, 32):
                    if n * M > (1 << 18):
                        continue
                    x = make_x(rng, n, K)
                    w = make_rows(rng, M, K, 1)
                    isa, g, b, d, tm = run(args.bin, M, K, n, 1, M // 2, mode, args.reps, x, w)
                    if isa < 0:
                        print("no fast mode on this CPU")
                        return 1
                    print(f"mode {mode} (isa {isa:#x}) {M:5d} x {K:5d}, {n:3d}: "
                          f"{tm[0]/1e6:8.3f} / {tm[1]/1e6:8.3f}  x{tm[1]/tm[0]:.2f}   "
                          f"{tm[2]/1e3:8.1f} / {tm[3]/1e3:8.1f}  x{tm[3]/tm[2]:.2f}  same={g == b == d}")
        return 0

    shapes = [(1, 128), (7, 128), (16, 256), (33, 256), (64, 1024), (37, 1152), (65, 3072),
              (16, 16384), (40, 96), (21, 1056), (9, 160), (130, 512)]
    fails = runs = 0
    amx_seen = False
    vnni = True
    for i in range(args.cases):
        M, K = shapes[i % len(shapes)]
        n = int(rng.choice([1, 2, 3, 4, 5, 7, 8, 13, 16, 17, 31, 32, 33, 77, 128]))
        if n * M > (1 << 18):
            n = max(1, (1 << 18) // M)
        fp16 = 1 if i % 3 else 0
        split = int(rng.integers(0, M + 1))
        m128 = [0.0, 0.0, 0.001, 0.05][i % 4]
        x = make_x(rng, n, K, zero_tok=(i % 5 == 0), big=(i % 17 == 16))
        w = make_rows(rng, M, K, fp16, minus128=m128, scale=(1e20 if i % 19 == 18 else 0.02))
        tag = f"M={M} K={K} n={n} fp16={fp16} split={split} m128={m128}"
        ref = None
        for mode in (0, 2):
            isa, g, b, d, _ = run(args.bin, M, K, n, fp16, split, mode, 0, x, w)
            if isa < 0:
                vnni = False
                break
            runs += 1
            if mode == 0 and isa & 8:
                amx_seen = True
            if b != g:
                fails += 1
                print(f"FAIL batched != reference (mode {mode}, isa {isa:#x}): {tag} {first_diff(b, g)}")
            if d != g:
                fails += 1
                print(f"FAIL 1-token != reference (mode {mode}, isa {isa:#x}): {tag} {first_diff(d, g)}")
            if ref is None:
                ref = g
            elif g != ref:
                fails += 1
                print(f"FAIL reference differs between modes: {tag}")
        if not vnni:
            break
        if args.a64_kt and i < args.cases:
            a = a64_ref(args.a64_kt, args.a64_run, fp16, w, x, K, M)
            if a != ref:
                fails += 1
                print(f"FAIL x86 fast != ARM fast (kt_a64-v19): {tag} {first_diff(ref, a)}")
    if not vnni:
        print("test_q8f: this CPU has no AVX-512 VNNI: no fast mode (nothing tested)")
        return 1
    print(f"test_q8f: {runs} kernel runs over {args.cases} cases, {fails} failures; AMX {'ran' if amx_seen else 'NOT available'}"
          f"{'; checked against kt_a64-v19' if args.a64_kt else ''}")
    if args.need_amx and not amx_seen:
        print("FAIL: --need-amx and no AMX")
        return 1
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

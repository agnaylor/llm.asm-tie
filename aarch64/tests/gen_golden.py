#!/usr/bin/env python3
"""Generate golden vectors for the AArch64 kernel port (x86 host step).

Builds deterministic test records for every exported kernel of shared/math.asm
and shared/matmul.asm (plus the syscalls.asm helpers), runs them through the
native x86 driver (kt_x86) and writes, per kernel chunk:

    <out>/<chunk>.in    input blob (record stream, see kt_x86.asm)
    <out>/<chunk>.out   x86 output bytes (the golden reference)
    <out>/MANIFEST.json chunk list, per-case output lengths and labels, sha256

The A64 side (cmp_golden.py) only needs that directory plus the A64 driver,
so inputs are shipped as bytes and numpy version differences cannot matter.

Usage: gen_golden.py --x86 build/kt/x86/kt_x86 --test-math build/kt/x86/test_math
                     --out build/golden [--x86-run CMD]
"""

import argparse
import hashlib
import json
import os
import shlex
import struct
import subprocess
import sys

import numpy as np

HDR = 128
MAX_CHUNK_IN = 6 * 1024 * 1024        # bytes of input per chunk file (keeps runs short)

OP = dict(expf8=1, expf1=2, sincos64=3, sincosf=4, log64=5, exp64=6,
          initrope=7, ropecs=8, ropeapply=9, rms=10, softmax=11, silu=12,
          vecadd=13, argmax=14, sample=15, setfp16=16, quant=17, dequant=18,
          matmul=19, dot=20, saxpy=21, sigmul=22, scalef=23, conv4=24, dnhead=25,
          quant4=26, dequant4=27, matmul4=28, ssmscan=29,
          strlen=30, streq=31, parseu64=32, parsef32=33, writeu64=34,
          writef64=35, writecstr=36, file=37, contract=50)


# ----------------------------------------------------------------------------
# record builder
# ----------------------------------------------------------------------------
class Rec:
    def __init__(self, op, label):
        self.op = op
        self.label = label
        self.args = [0] * 12
        self.body = bytearray()
        self.out_off = 0
        self.out_len = 0

    def add(self, data):
        """Append bytes (64-byte aligned); return offset from record start."""
        data = bytes(data)
        pad = (-len(self.body)) % 64
        self.body += b"\0" * pad
        off = HDR + len(self.body)
        self.body += data
        return off

    def out_new(self, nbytes, fill=b"\xA5"):
        off = self.add(fill * nbytes)
        self.out_off, self.out_len = off, nbytes
        return off

    def out_at(self, off, nbytes):
        self.out_off, self.out_len = off, nbytes

    def bytes(self):
        body = bytes(self.body)
        total = HDR + len(body)
        total += (-total) % 64
        hdr = struct.pack("<4Q", self.op, total, self.out_off, self.out_len)
        hdr += struct.pack("<12Q", *[a & 0xFFFFFFFFFFFFFFFF for a in self.args])
        return (hdr + body).ljust(total, b"\0")


def f64bits(x):
    return int(np.float64(x).view(np.uint64))


# ----------------------------------------------------------------------------
# value generators
# ----------------------------------------------------------------------------
F32_SPECIAL_FINITE = np.array([
    0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 3.4028235e38, -3.4028235e38,
    1.1754944e-38, -1.1754944e-38, 1e-45, -1e-45, 1e-40, -1e-40,
    88.37626, 88.3762626647949, -87.33654, -87.3365447504, 88.0, -88.0, 89.0, -104.0,
    127.0, -127.0, 127.5, -127.5, 126.5, 1e30, -1e30, 6.5e4, 1e-30, 0.1, -0.1,
], dtype=np.float32)


def denormals32(rng, n):
    bits = rng.integers(1, 0x00800000, size=n, dtype=np.uint32)
    sign = rng.integers(0, 2, size=n, dtype=np.uint32) << 31
    return (bits | sign).view(np.float32)


def mixed32(rng, n, scale=1.0, big=True):
    """Finite float32 values mixing normal data at `scale` with edge cases.
    big=False leaves out the +-1e30-class elements (which make most dot
    products / sums of squares overflow)."""
    kind = rng.integers(0, 100, size=n)
    if not big:
        kind = np.where((kind >= 15) & (kind < 23), 99, kind)
    with np.errstate(over="ignore"):
        out = (rng.standard_normal(n) * scale).astype(np.float32)
    m = kind < 6
    out[m] = 0.0
    m = (kind >= 6) & (kind < 10)
    out[m] = -0.0
    m = (kind >= 10) & (kind < 15)
    out[m] = denormals32(rng, int(m.sum()))
    m = (kind >= 15) & (kind < 19)
    out[m] = (rng.standard_normal(int(m.sum())) * 1e30).astype(np.float32)
    m = (kind >= 19) & (kind < 23)
    out[m] = rng.choice(F32_SPECIAL_FINITE, size=int(m.sum()))
    m = (kind >= 23) & (kind < 27)
    out[m] = rng.integers(-300, 300, size=int(m.sum())).astype(np.float32)
    return out


def vec32(rng, n, i, scales=(1e-3, 0.1, 1.0, 3.0, 50.0)):
    """Case-rotating vector data: 0,1 -> plain normal; 2 -> mixed edge values
    without huge magnitudes; 3 -> mixed incl. huge magnitudes."""
    sc = float(rng.choice(scales))
    mode = i % 4
    if mode < 2:
        return (rng.standard_normal(n) * sc).astype(np.float32)
    return mixed32(rng, n, sc, big=(mode == 3))


def anybits32(rng, n):
    """Arbitrary 32-bit patterns (NaN, SNaN, Inf, denormals...) mixed with finite."""
    out = rng.integers(0, 2**32, size=n, dtype=np.uint64).astype(np.uint32).view(np.float32).copy()
    kind = rng.integers(0, 10, size=n)
    special = np.array([0x7FC00000, 0xFFC00000, 0x7F800001, 0xFFA00000, 0x7F800000,
                        0xFF800000, 0x7FFFFFFF, 0x00000000, 0x80000000, 0x00000001],
                       dtype=np.uint32).view(np.float32)
    m = kind < 2
    out[m] = rng.choice(special, size=int(m.sum()))
    m = (kind >= 2) & (kind < 6)
    out[m] = mixed32(rng, int(m.sum()), 10.0)
    return out


def finite_f64(rng, n):
    kind = rng.integers(0, 10, size=n)
    out = rng.standard_normal(n) * 10.0
    m = kind == 0
    out[m] = rng.standard_normal(int(m.sum())) * 1e6
    m = kind == 1
    out[m] = rng.standard_normal(int(m.sum())) * 1e18
    m = kind == 2
    out[m] = rng.standard_normal(int(m.sum())) * 1e300
    m = kind == 3
    out[m] = (rng.integers(1, 2**52, size=int(m.sum()), dtype=np.uint64)
              | (rng.integers(0, 2, size=int(m.sum()), dtype=np.uint64) << np.uint64(63))).view(np.float64)
    m = kind == 4
    out[m] = rng.choice(np.array([0.0, -0.0, 1.0, -1.0, np.pi, -np.pi, np.pi / 2, 2.0**63,
                                  -2.0**63, 2.0**62, 9.3e18, -9.3e18, 1.7976931348623157e308,
                                  -1.7976931348623157e308, 709.0, -745.0, 710.0, 1e-310]),
                        size=int(m.sum()))
    m = kind == 5
    out[m] = rng.uniform(-1000, 1000, size=int(m.sum()))
    return out


def anybits64(rng, n):
    return rng.integers(0, 2**63, size=n, dtype=np.uint64) * np.uint64(2) + \
        rng.integers(0, 2, size=n, dtype=np.uint64)


def finite_f16_bits(rng, n):
    """Random finite IEEE half bit patterns (incl. +-0, denormal, max)."""
    exp = rng.integers(0, 31, size=n, dtype=np.uint16)
    man = rng.integers(0, 1024, size=n, dtype=np.uint16)
    sign = rng.integers(0, 2, size=n, dtype=np.uint16)
    kind = rng.integers(0, 10, size=n)
    exp = np.where(kind < 6, rng.integers(5, 16, size=n, dtype=np.uint16), exp)  # realistic small scales
    sign = np.where(kind < 8, 0, sign).astype(np.uint16)
    return ((sign << 15) | (exp << 10) | man).astype(np.uint16)


# ----------------------------------------------------------------------------
# per-kernel case builders: each returns list[Rec]
# ----------------------------------------------------------------------------
def k_fast_expf_avx2(rng):
    recs = []
    for i in range(3000):
        if i < 1500:
            v = anybits32(rng, 8)
        else:
            v = (rng.uniform(-110, 100, size=8)).astype(np.float32)
        r = Rec(OP["expf8"], f"expf8 case {i}")
        r.args[0] = r.add(v.tobytes())
        r.out_new(32)
        recs.append(r)
    return recs


def k_fast_expf_scalar(rng):
    recs = []
    vals = np.concatenate([anybits32(rng, 1500), rng.uniform(-110, 100, 1000).astype(np.float32),
                           F32_SPECIAL_FINITE])
    for i, v in enumerate(vals):
        r = Rec(OP["expf1"], f"expf1 x=0x{int(np.float32(v).view(np.uint32)):08x}")
        r.args[0] = int(np.float32(v).view(np.uint32))
        r.out_new(4)
        recs.append(r)
    return recs


def k_fast_sincos_f64(rng):
    vals = np.concatenate([finite_f64(rng, 2500), rng.uniform(-50000, 50000, 1000)])
    recs = []
    for v in vals:
        r = Rec(OP["sincos64"], f"sincos64 x={v!r}")
        r.args[0] = f64bits(v)
        r.out_new(16)
        recs.append(r)
    return recs


def k_fast_sincosf(rng):
    vals = np.concatenate([mixed32(rng, 1500, 100.0), rng.uniform(-5000, 5000, 1500).astype(np.float32),
                           F32_SPECIAL_FINITE])
    recs = []
    for v in vals:
        r = Rec(OP["sincosf"], f"sincosf x={float(v)!r}")
        r.args[0] = int(np.float32(v).view(np.uint32))
        r.out_new(8)
        recs.append(r)
    return recs


def k_log_f64(rng):
    vals = np.concatenate([anybits64(rng, 1500),
                           np.abs(finite_f64(rng, 1500)).view(np.uint64),
                           np.array([1e6, 1e4, 500000.0, 1.0, 2.0, 0.5, 1.4142135623730951,
                                     1.414213562373095, 0.0, 5e-324], dtype=np.float64).view(np.uint64)])
    recs = []
    for b in vals:
        r = Rec(OP["log64"], f"log64 bits=0x{int(b):016x}")
        r.args[0] = int(b)
        r.out_new(8)
        recs.append(r)
    return recs


def k_exp_f64(rng):
    vals = np.concatenate([finite_f64(rng, 2000), rng.uniform(-750, 720, 1000),
                           -np.log(1e6) * np.arange(64) * 2 / 128,
                           np.array([6.5e18, 9.3e18, 1e19, 2e19, 1e20, 1e22, 1e25, 6.4e18, 6.3e18])])
    recs = []
    for v in vals:
        r = Rec(OP["exp64"], f"exp64 x={v!r}")
        r.args[0] = f64bits(v)
        r.out_new(8)
        recs.append(r)
    return recs


def k_init_rope_freqs(rng):
    recs = []
    cases = [(128, 1e6), (128, 1e4), (64, 1e4), (256, 5e5), (2, 1e6)]
    for _ in range(300):
        hd = int(rng.integers(1, 257)) * 2
        th = float(rng.choice([float(rng.uniform(1.0, 2e6)), float(mixed32(rng, 1, 1e4)[0]),
                               float(10.0 ** rng.uniform(-3, 30))]))
        cases.append((hd, th))
    cases += [(127, 1e6), (129, 1e4), (128, 0.0), (128, -5.0), (128, 1e-40)]
    for hd, th in cases:
        r = Rec(OP["initrope"], f"init_rope head_dim={hd} theta={th!r}")
        r.args[0] = hd
        r.args[1] = int(np.float32(th).view(np.uint32))
        r.out_new((hd // 2) * 8)
        recs.append(r)
    return recs


def k_compute_rope_cs(rng):
    recs = []
    base = 1.0 / (1e6 ** (np.arange(0, 128, 2, dtype=np.float64) / 128.0))
    for i in range(400):
        if i < 150:
            half = 64
            inv = base
            pos = int(rng.choice([0, 1, 2, 7, 100, 4095, 40959, int(rng.integers(0, 41000))]))
        else:
            half = int(rng.integers(1, 130))
            inv = finite_f64(rng, half)
            inv = np.where(np.abs(inv) > 1e250, inv * 1e-100, inv)
            pos = int(rng.choice([int(rng.integers(0, 1 << 20)), int(rng.integers(0, 1 << 40)),
                                  int(rng.integers(0, 1 << 53))]))
        r = Rec(OP["ropecs"], f"rope_cs half={half} pos={pos} case={i}")
        r.args[0] = r.add(np.asarray(inv, dtype=np.float64).tobytes())
        r.args[1] = half
        r.args[2] = pos
        cos_off = r.add(b"\xA5" * (half * 4))
        sin_off = r.add(b"\xA5" * (half * 4))
        r.args[3] = sin_off
        r.out_at(cos_off, sin_off + half * 4 - cos_off)
        recs.append(r)
    return recs


def k_rope_apply_avx2(rng):
    recs = []
    for i in range(400):
        hd = int(rng.choice([16, 32, 64, 128, 128, 128, 256]))
        nh = int(rng.choice([1, 2, 3, 8, 16, int(rng.integers(1, 17))]))
        half = hd // 2
        if i % 3 == 0:
            ang = rng.uniform(-100, 100, half)
            cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        else:
            cos, sin = vec32(rng, half, i // 3, (1.0,)), vec32(rng, half, i // 3 + 1, (1.0,))
        vec = vec32(rng, nh * hd, i, (1e-3, 1.0, 30.0, 1e4))
        r = Rec(OP["ropeapply"], f"rope_apply heads={nh} head_dim={hd} case={i}")
        r.args[0] = r.add(cos.tobytes())
        r.args[1] = r.add(sin.tobytes())
        r.args[2] = nh
        r.args[3] = hd
        off = r.add(vec.tobytes())
        r.out_at(off, vec.nbytes)
        recs.append(r)
    return recs


def k_rmsnorm_avx2(rng):
    recs = []
    for i in range(500):
        n = int(rng.choice([32, 64, 96, 128, 160, 1024, 128, 1024, 2048, 32 * int(rng.integers(1, 40))]))
        sc = float(rng.choice([1e-20, 1e-3, 1.0, 1.0, 2.0, 100.0, 1e17, 1e25]))
        x = vec32(rng, n, i, (sc,))
        if i % 17 == 0:
            x[:] = 0.0
        if i % 19 == 0:
            x = denormals32(rng, n)
        w = vec32(rng, n, i // 2, (1.0, 0.3))
        eps = float(rng.choice([1e-6, 1e-5, 1e-12, 1.0, 1e-38]))
        inplace = i % 2
        r = Rec(OP["rms"], f"rmsnorm n={n} scale={sc} eps={eps} inplace={inplace} case={i}")
        r.args[1] = r.add(w.tobytes())
        r.args[2] = n
        r.args[3] = int(np.float32(eps).view(np.uint32))
        if inplace:
            off = r.add(x.tobytes())
            r.args[0] = off
            r.out_at(off, n * 4)
        else:
            r.args[0] = r.add(x.tobytes())
            r.out_new(n * 4)
        recs.append(r)
    return recs


def k_softmax_avx2(rng):
    recs = []
    ns = list(range(1, 41)) + [int(rng.integers(1, 5000)) for _ in range(300)] + [40960, 151936]
    for i, n in enumerate(ns):
        sc = float(rng.choice([1e-3, 1.0, 5.0, 30.0, 1e4, 1e30]))
        x = vec32(rng, n, i, (sc,))
        if i % 13 == 0:
            x[:] = rng.choice([0.0, -0.0], size=n)
        r = Rec(OP["softmax"], f"softmax n={n} scale={sc} case={i}")
        r.args[0] = n
        off = r.add(x.tobytes())
        r.out_at(off, n * 4)
        recs.append(r)
    return recs


def k_silu_mul_avx2(rng):
    recs = []
    for i in range(400):
        n = int(rng.choice([8, 16, 24, 32, 3072, 8 * int(rng.integers(1, 400))]))
        g = vec32(rng, n, i, (0.1, 1.0, 5.0, 50.0, 200.0))
        u = vec32(rng, n, i // 2, (2.0,))
        r = Rec(OP["silu"], f"silu n={n} case={i}")
        r.args[0] = r.add(u.tobytes())
        r.args[1] = n
        off = r.add(g.tobytes())
        r.out_at(off, n * 4)
        recs.append(r)
    return recs


# --- Qwen3.5 kernels (x86: math.asm under QWEN35). Inputs are finite and,
# for the conv and the DeltaNet head, without the 1e30-class values: products
# that overflow to inf lead to inf - inf, whose default NaN has another sign
# on A64 (DESIGN.md "Exactness notes").
def k_sigmoid_mul_avx2(rng):
    recs = []
    for i in range(300):
        n = int(rng.choice([8, 16, 24, 512, 2048, 8 * int(rng.integers(1, 300))]))
        d = vec32(rng, n, i, (0.1, 1.0, 50.0))
        g = vec32(rng, n, i // 2, (0.1, 1.0, 5.0, 50.0, 200.0))
        r = Rec(OP["sigmul"], f"sigmoid_mul n={n} case={i}")
        r.args[0] = r.add(g.tobytes())
        r.args[1] = n
        off = r.add(d.tobytes())
        r.out_at(off, n * 4)
        recs.append(r)
    return recs


def k_scale_f32_avx2(rng):
    recs = []
    alphas = [0.0, -0.0, 1.0, -1.0, float(np.float32(1.0 / np.sqrt(128.0))), 1e-30, 1.401298464324817e-45, 3.5, -7e20]
    for i in range(300):
        n = int(rng.choice([8, 16, 128, 8 * int(rng.integers(1, 200))]))
        x = vec32(rng, n, i)
        alpha = alphas[i % len(alphas)] if i % 3 else float(rng.standard_normal())
        r = Rec(OP["scalef"], f"scale_f32 n={n} alpha={alpha!r} case={i}")
        r.args[0] = n
        r.args[1] = int(np.float32(alpha).view(np.uint32))
        off = r.add(x.tobytes())
        r.out_at(off, n * 4)
        recs.append(r)
    return recs


def k_conv4_step_avx2(rng):
    recs = []
    for i in range(300):
        n = int(rng.choice([8, 16, 768, 6144, 8 * int(rng.integers(1, 300))]))
        x = vec32(rng, n, i % 3, (0.1, 1.0, 30.0))
        st = vec32(rng, 3 * n, (i // 3) % 3, (0.1, 1.0, 30.0))
        w = vec32(rng, 4 * n, (i // 9) % 3, (0.05, 0.5, 2.0))
        r = Rec(OP["conv4"], f"conv4_step n={n} case={i}")
        r.args[1] = r.add(w.tobytes())
        r.args[2] = n
        off = r.add(x.tobytes() + st.tobytes())         # x, then the history: one output region
        r.args[0] = off + 4 * n
        r.out_at(off, 16 * n)
        recs.append(r)
    return recs


def k_deltanet_head_avx2(rng):
    recs = []
    decs = [1.0, 0.0, 0.5, 0.999, 1e-30, 1.401298464324817e-45]
    betas = [0.0, 1.0, 0.5, 0.01, 0.99]
    for i in range(120):
        S = vec32(rng, 128 * 128, i % 3, (1e-3, 0.1, 1.0, 30.0))
        if i % 7 == 0:
            S[:] = 0.0                                   # first token: empty state
        q = vec32(rng, 128, (i // 3) % 3, (0.01, 0.1, 1.0))
        k = vec32(rng, 128, (i // 2) % 3, (0.05, 0.1, 1.0))
        v = vec32(rng, 128, i % 3, (0.1, 1.0, 10.0))
        dec = decs[i % len(decs)] if i % 2 else float(rng.uniform(0, 1))
        beta = betas[i % len(betas)] if i % 3 else float(rng.uniform(0, 1))
        r = Rec(OP["dnhead"], f"deltanet_head dec={dec!r} beta={beta!r} case={i}")
        r.args[0] = r.add(q.tobytes())
        r.args[1] = r.add(k.tobytes())
        r.args[2] = r.add(v.tobytes())
        r.args[3] = int(np.float32(dec).view(np.uint32))
        r.args[4] = int(np.float32(beta).view(np.uint32))
        off = r.add(S.tobytes() + b"\xA5" * 1024)        # S, then o and the delta scratch
        r.out_at(off, 65536 + 1024)
        recs.append(r)
    return recs


def k_ssm_scan_head(rng):
    recs = []
    dAs = [1.0, 0.0, 0.5, 0.999, 1e-30, 1.401298464324817e-45]
    for i in range(160):
        P = int(rng.choice([16, 32, 64, 80, 16 * int(rng.integers(1, 9))]))
        N = int(rng.choice([4, 8, 128, 4 * int(rng.integers(1, 40))]))
        S = vec32(rng, N * P, i % 3, (1e-3, 0.1, 1.0, 30.0))
        if i % 7 == 0:
            S[:] = 0.0                                   # first token: empty state
        x = vec32(rng, P, (i // 3) % 3, (0.01, 0.1, 1.0, 10.0))
        B = vec32(rng, N, (i // 2) % 3, (0.05, 0.1, 1.0))
        C = vec32(rng, N, i % 3, (0.05, 0.1, 1.0))
        dA = dAs[i % len(dAs)] if i % 2 else float(rng.uniform(0, 1))
        dt = float(rng.choice([0.0, 1e-4, 0.01, 0.5, 3.0, 20.0])) if i % 3 else float(rng.uniform(0, 2))
        D = float(rng.uniform(-2, 2))
        r = Rec(OP["ssmscan"], f"ssm_scan_head P={P} N={N} dA={dA!r} dt={dt!r} case={i}")
        r.args[0] = r.add(x.tobytes())
        r.args[1] = r.add(B.tobytes())
        r.args[2] = r.add(C.tobytes())
        r.args[3] = P
        r.args[4] = N
        r.args[5] = int(np.float32(dA).view(np.uint32))
        r.args[6] = int(np.float32(dt).view(np.uint32))
        r.args[7] = int(np.float32(D).view(np.uint32))
        off = r.add(S.tobytes() + b"\xA5" * (4 * P))     # S, then y
        r.out_at(off, 4 * (N * P + P))
        recs.append(r)
    return recs


def k_vec_add_avx2(rng):
    recs = []
    for i in range(300):
        n = int(rng.choice([32, 64, 96, 128, 160, 1024, 32 * int(rng.integers(1, 100))]))
        a = vec32(rng, n, i, (1.0, 1e3, 1e38))
        b = vec32(rng, n, i // 2, (1.0, 1e3, 1e38))
        r = Rec(OP["vecadd"], f"vec_add n={n} case={i}")
        r.args[0] = r.add(b.tobytes())
        r.args[1] = n
        off = r.add(a.tobytes())
        r.out_at(off, n * 4)
        recs.append(r)
    return recs


def k_argmax_f32(rng):
    recs = []
    ns = list(range(1, 41)) + [int(rng.integers(1, 3000)) for _ in range(500)] + [151936, 151936]
    for i, n in enumerate(ns):
        mode = i % 4
        if mode == 0:
            x = anybits32(rng, n)
        elif mode == 1:
            x = rng.integers(-3, 4, size=n).astype(np.float32)     # many ties
            x[rng.integers(0, 2, size=n) == 0] *= -0.0 if n % 2 else 1.0
        elif mode == 2:
            x = mixed32(rng, n, 10.0)
        else:
            x = rng.standard_normal(n).astype(np.float32)
        r = Rec(OP["argmax"], f"argmax n={n} mode={mode} case={i}")
        r.args[0] = r.add(x.tobytes())
        r.args[1] = n
        r.out_new(8)
        recs.append(r)
    return recs


def k_sample_top_p(rng):
    recs = []
    vocabs = [1, 2, 3, 7, 8, 9, 15, 16, 17, 100, 1000, 4096] + \
        [int(rng.integers(1, 3000)) for _ in range(300)] + [int(rng.integers(3000, 40000)) for _ in range(12)] + [151936, 151936, 151936]
    for i, v in enumerate(vocabs):
        sc = float(rng.choice([0.5, 2.0, 5.0, 10.0, 30.0]))
        logits = (rng.standard_normal(v) * sc).astype(np.float32)
        if i % 7 == 0:
            logits[rng.integers(0, v)] += 25.0
        if i % 11 == 0:
            logits = mixed32(rng, v, sc)
            logits = np.clip(logits, -1e36, 1e36).astype(np.float32)
        temp = float(rng.choice([0.1, 0.5, 0.6, 0.7, 1.0, 1.3, 2.0]))
        topp = float(rng.choice([0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 0.99999, 1.0, float(rng.uniform(0, 1))]))
        seed = int(rng.integers(1, 2**63))
        r = Rec(OP["sample"], f"sample vocab={v} temp={temp} topp={topp} case={i}")
        vb = v * 4
        out = r.out_new(16 + vb + vb)
        # output area: [ret u64][rng u64][probs vocab f32][logits copy (unchanged)]
        body_out = out - HDR
        r.body[body_out + 8: body_out + 16] = struct.pack("<Q", seed)
        r.body[body_out + 16 + vb: body_out + 16 + 2 * vb] = logits.tobytes()
        r.args[0] = out + 16 + vb
        r.args[1] = v
        r.args[2] = int(np.float32(temp).view(np.uint32))
        r.args[3] = int(np.float32(topp).view(np.uint32))
        recs.append(r)
    return recs


def k_matmul_set_fp16(rng):
    recs = []
    for v in [0, 1, 2, 0, 0xFFFFFFFFFFFFFFFF, 0x100000000, 0, 7, 1 << 63, 0]:
        r = Rec(OP["setfp16"], f"set_fp16 {v:#x}")
        r.args[0] = v
        r.out_new(4)
        recs.append(r)
    return recs


def quant_block_edges(rng, n):
    """Blocks of 32 engineered to hit int8 rounding/clamp boundaries."""
    x = np.empty(n, dtype=np.float32)
    for b in range(n // 32):
        m = np.float32(10.0 ** rng.uniform(-40, 38))
        k = rng.integers(-127, 128, size=32).astype(np.float32)
        frac = rng.choice(np.array([0.0, 0.5, -0.5, 0.49999, 0.50001], dtype=np.float32), size=32)
        v = ((k + frac) * (m / np.float32(127.0))).astype(np.float32)
        v[int(rng.integers(0, 32))] = m * (1 if rng.integers(0, 2) else -1)
        x[b * 32:(b + 1) * 32] = v
    return x


def k_quantize_x_q8_0(rng):
    recs = []
    for i in range(600):
        K = int(rng.choice([32, 64, 96, 128, 160, 1024, 2048, 3072, 32 * int(rng.integers(1, 64))]))
        if i < 2:
            K = (16384, 32768)[i]                                   # (Q8_MAX_K: 32768)
        mode = i % 5
        if mode == 0:
            x = anybits32(rng, K)
        elif mode == 1:
            x = quant_block_edges(rng, K)
        elif mode == 2:
            x = mixed32(rng, K, float(rng.choice([1e-3, 1.0, 100.0])))
        elif mode == 3:
            x = denormals32(rng, K)
            x[rng.integers(0, 3, size=K) == 0] = 0.0
        else:
            x = (rng.standard_normal(K) * 1.5).astype(np.float32)
        r = Rec(OP["quant"], f"quantize K={K} mode={mode} case={i}")
        r.args[0] = r.add(x.tobytes())
        r.args[1] = K
        r.out_new(K + K // 8)
        recs.append(r)
    return recs


def make_weights(rng, M, K, fp16, allow_m128, edge_scales=False):
    lo = -128 if allow_m128 else -127
    q = rng.integers(lo, 128, size=(M, K)).astype(np.int8)
    if rng.integers(0, 4) == 0:
        q[:, :] = np.clip(np.rint(rng.standard_normal((M, K)) * 40), -127, 127).astype(np.int8)
    nb = K // 32
    if fp16:
        s = finite_f16_bits(rng, M * nb).reshape(M, nb)
        if not edge_scales:
            s = np.abs(rng.standard_normal(M * nb) * 0.01).astype(np.float16).view(np.uint16).reshape(M, nb)
        rows = np.concatenate([q.view(np.uint8), s.astype("<u2").view(np.uint8).reshape(M, nb * 2)], axis=1)
    else:
        if edge_scales:
            s = np.abs(mixed32(rng, M * nb, 0.01, big=bool(rng.integers(0, 2)))).reshape(M, nb)
        else:
            s = np.abs(rng.standard_normal(M * nb) * 0.01).astype(np.float32).reshape(M, nb)
        neg = rng.integers(0, 8, size=s.shape) == 0
        s = np.where(neg, -s, s).astype(np.float32)
        rows = np.concatenate([q.view(np.uint8), s.astype("<f4").view(np.uint8).reshape(M, nb * 4)], axis=1)
    return rows.tobytes()


def k_dequant_row_q8_0(rng):
    recs = []
    for i in range(500):
        K = int(rng.choice([32, 64, 96, 128, 160, 1024, 32 * int(rng.integers(1, 64))]))
        fp16 = i % 2
        row = make_weights(rng, 1, K, fp16, True)
        r = Rec(OP["dequant"], f"dequant K={K} fp16={fp16} case={i}")
        r.args[0] = fp16
        r.args[1] = r.add(row)
        r.args[2] = K
        r.out_new(K * 4)
        recs.append(r)
    return recs


def k_matmul_q8_0_range(rng):
    recs = []
    Ks = [32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 384, 608, 1024, 1056, 2048, 3072,
          2560, 4096, 6144, 9728]   # Qwen3-0.6B, 1.7B and 4B row lengths
    i = 0
    for K in Ks:
        reps = 48 if K <= 384 else (32 if K <= 3072 else 12)
        for _ in range(reps):
            fp16 = int(rng.integers(0, 2))
            M = int(rng.integers(1, 25 if K <= 1056 else 9))
            choice = int(rng.choice([0, 0, 0, 1, 1, 2, 3, 4, 5, 5]))
            if choice == 0:
                r0, r1 = 0, M
            elif choice == 1:
                r0 = int(rng.integers(0, M)); r1 = int(rng.integers(r0, M + 1))
            elif choice == 2:
                r0 = int(rng.integers(0, M)); r1 = r0 + 1
            elif choice == 3:
                r0 = r1 = int(rng.integers(0, M + 1))                   # empty
            elif choice == 4:
                r1 = int(rng.integers(0, M)); r0 = int(rng.integers(r1 + 1, M + 1))  # r0 > r1: no-op
            else:
                r0 = int(rng.integers(0, M)); r1 = M
            xmode = int(rng.choice([0, 0, 0, 0, 1, 1, 1, 2, 2, 3]))
            if xmode == 0:
                x = (rng.standard_normal(K) * float(rng.choice([0.01, 1.5, 100.0]))).astype(np.float32)
            elif xmode == 1:
                x = mixed32(rng, K, float(rng.choice([1e-3, 1.0, 100.0])), big=False)
            elif xmode == 2:
                x = quant_block_edges(rng, K)
            else:
                x = mixed32(rng, K, 1e30)
            edge = bool(rng.integers(0, 4) == 0)
            m128 = bool(rng.integers(0, 3))
            W = make_weights(rng, M, K, fp16, m128, edge)
            r = Rec(OP["matmul"], f"matmul K={K} M={M} rows=[{r0},{r1}) fp16={fp16} xmode={xmode} "
                                  f"edge_scales={int(edge)} w-128={int(m128)} case={i}")
            r.args[0] = fp16
            r.args[1] = r.add(W)
            r.args[2] = r.add(x.tobytes())
            r.args[3] = K
            r.args[4] = r0
            r.args[5] = r1
            r.out_new(M * 4, fill=b"\xA5\xA5\xA5\x7F")
            recs.append(r)
            i += 1
    for fp16, K in ((0, 16384), (1, 16384), (0, 32768), (1, 32768)):  # up to Q8_MAX_K
        M = 3
        x = (rng.standard_normal(K) * 1.5).astype(np.float32)
        W = make_weights(rng, M, K, fp16, True)
        r = Rec(OP["matmul"], f"matmul K={K} M={M} rows=[0,{M}) fp16={fp16}")
        r.args[:6] = [fp16, r.add(W), r.add(x.tobytes()), K, 0, M]
        r.out_new(M * 4, fill=b"\xA5\xA5\xA5\x7F")
        recs.append(r)
    return recs


# ----------------------------------------------------------------------------
# Q4 weights (.asmbin v3). New groups go at the END of KERNELS: every group is
# seeded by its index there, so the vectors of the older groups do not change.
# ----------------------------------------------------------------------------
def k_quantize_x_q4(rng):
    """quantize_x_q8_0 with its Q4 side output q8_xsum (xs * block sum)."""
    recs = []
    for i in range(300):
        K = int(rng.choice([64, 128, 192, 256, 1024, 2048, 3072, 64 * int(rng.integers(1, 32))]))
        if i < 2:
            K = (16384, 32768)[i]                                   # (Q8_MAX_K: 32768)
        mode = i % 5
        if mode == 0:
            x = anybits32(rng, K)
        elif mode == 1:
            x = quant_block_edges(rng, K)
        elif mode == 2:
            x = mixed32(rng, K, float(rng.choice([1e-3, 1.0, 100.0])))
        elif mode == 3:
            x = denormals32(rng, K)
            x[rng.integers(0, 3, size=K) == 0] = 0.0
        else:
            x = (rng.standard_normal(K) * 1.5).astype(np.float32)
        if i % 7 == 3:                      # blocks whose codes sum to 0, some with an inf scale
            for b in range(0, K // 32, 3):
                v = np.float32(rng.choice([1.0, 3e38, np.inf, 1e-40]))
                x[b * 32:(b + 1) * 32] = np.tile(np.array([v, -v], dtype=np.float32), 16)
        r = Rec(OP["quant4"], f"quantize4 K={K} mode={mode} case={i}")
        r.args[0] = r.add(x.tobytes())
        r.args[1] = K
        r.out_new(K + K // 8 + K // 8)
        recs.append(r)
    return recs


def q4_scales_f16(rng, n, edge):
    """fp16 block scales as uint16 bits: small, either sign (the exporter's
    RMSE search yields negative d); edge: any finite half."""
    if edge:
        return finite_f16_bits(rng, n)
    s = (rng.standard_normal(n) * 0.01).astype(np.float16)
    s[rng.integers(0, 16, size=n) == 0] = 0.0
    return s.view(np.uint16)


def make_weights_q4_0(rng, M, K, edge=False):
    """M rows of Q4_0: K/2 packed bytes (every nibble value), K/32 fp16 scales."""
    packed = rng.integers(0, 256, size=(M, K // 2), dtype=np.uint8)
    kind = int(rng.integers(0, 6))
    if kind == 0:                           # codes clustered around 8 (small weights)
        c = np.clip(np.rint(rng.standard_normal((M, K)) * 2.5 + 8), 0, 15).astype(np.uint8).reshape(M, K // 64, 2, 32)
        packed = (c[:, :, 0, :] | (c[:, :, 1, :] << 4)).reshape(M, K // 2)
    elif kind == 1:                         # extremes only: codes 0 and 15
        packed = rng.choice(np.array([0x00, 0x0F, 0xF0, 0xFF], dtype=np.uint8), size=(M, K // 2))
    s = q4_scales_f16(rng, M * (K // 32), edge).reshape(M, K // 32)
    return np.concatenate([packed, s.astype("<u2").view(np.uint8).reshape(M, K // 16)], axis=1).tobytes()


def make_weights_q4k(rng, M, K, edge=False):
    """M rows of Q4_K (asm layout): K/2 packed bytes, K/256 x 16-byte headers
    (fp16 d, fp16 dmin, 8 scale/min nibble bytes, u32 high bits)."""
    nsb = K // 256
    packed = rng.integers(0, 256, size=(M, K // 2), dtype=np.uint8)
    if rng.integers(0, 5) == 0:
        packed = rng.choice(np.array([0x00, 0x0F, 0xF0, 0xFF], dtype=np.uint8), size=(M, K // 2))
    hdr = np.zeros((M, nsb, 16), dtype=np.uint8)
    if edge:
        d = finite_f16_bits(rng, M * nsb * 2).reshape(M, nsb, 2)
    else:
        d = np.abs(rng.standard_normal((M, nsb, 2)) * 0.002).astype(np.float16)
        d[rng.integers(0, 12, size=(M, nsb, 2)) == 0] = 0.0
        d = d.view(np.uint16)
    hdr[:, :, 0:4] = d.astype("<u2").view(np.uint8).reshape(M, nsb, 4)
    hdr[:, :, 4:16] = rng.integers(0, 256, size=(M, nsb, 12), dtype=np.uint8)
    kind = int(rng.integers(0, 6))
    if kind == 0:                           # every 6-bit scale and min at 63
        hdr[:, :, 4:16] = 0xFF
    elif kind == 1:                         # zero mins
        hdr[:, :, 4:12] &= 0x0F
        hdr[:, :, 14:16] = 0
    return np.concatenate([packed, hdr.reshape(M, nsb * 16)], axis=1).tobytes()


def k_dequant_row_q4_0(rng):
    recs = []
    for i in range(300):
        K = int(rng.choice([64, 128, 192, 256, 1024, 2560, 64 * int(rng.integers(1, 48))]))
        row = make_weights_q4_0(rng, 1, K, edge=bool(i % 2))
        r = Rec(OP["dequant4"], f"dequant4 K={K} case={i}")
        r.args[0] = r.add(row)
        r.args[1] = K
        r.out_new(K * 4)
        recs.append(r)
    return recs


def q4_matmul_cases(rng, wtype, Ks, make):
    recs = []
    i = 0
    name = "q4_0" if wtype == 1 else "q4_k"
    for K in Ks:
        reps = 40 if K <= 512 else (24 if K <= 3072 else 10)
        for _ in range(reps):
            M = int(rng.integers(1, 25 if K <= 1024 else 9))
            choice = int(rng.choice([0, 0, 0, 1, 1, 2, 3, 4, 5, 5]))
            if choice == 0:
                r0, r1 = 0, M
            elif choice == 1:
                r0 = int(rng.integers(0, M)); r1 = int(rng.integers(r0, M + 1))
            elif choice == 2:
                r0 = int(rng.integers(0, M)); r1 = r0 + 1
            elif choice == 3:
                r0 = r1 = int(rng.integers(0, M + 1))                   # empty
            elif choice == 4:
                r1 = int(rng.integers(0, M)); r0 = int(rng.integers(r1 + 1, M + 1))  # r0 > r1: no-op
            else:
                r0 = int(rng.integers(0, M)); r1 = M
            xmode = int(rng.choice([0, 0, 0, 0, 1, 1, 1, 2, 2, 3]))
            if xmode == 0:
                x = (rng.standard_normal(K) * float(rng.choice([0.01, 1.5, 100.0]))).astype(np.float32)
            elif xmode == 1:
                x = mixed32(rng, K, float(rng.choice([1e-3, 1.0, 100.0])), big=False)
            elif xmode == 2:
                x = quant_block_edges(rng, K)
            else:
                x = mixed32(rng, K, 1e30)
            edge = bool(rng.integers(0, 4) == 0)
            W = make(rng, M, K, edge)
            r = Rec(OP["matmul4"], f"matmul {name} K={K} M={M} rows=[{r0},{r1}) xmode={xmode} "
                                   f"edge_scales={int(edge)} case={i}")
            r.args[:6] = [wtype, r.add(W), r.add(x.tobytes()), K, r0, r1]
            r.out_new(M * 4, fill=b"\xA5\xA5\xA5\x7F")
            recs.append(r)
            i += 1
    for K in (16384, 32768):                                        # up to Q8_MAX_K
        M = 3
        x = (rng.standard_normal(K) * 1.5).astype(np.float32)
        r = Rec(OP["matmul4"], f"matmul {name} K={K} M={M} rows=[0,{M})")
        r.args[:6] = [wtype, r.add(make(rng, M, K, False)), r.add(x.tobytes()), K, 0, M]
        r.out_new(M * 4, fill=b"\xA5\xA5\xA5\x7F")
        recs.append(r)
    return recs


def k_matmul_q4_0_range(rng):
    # multiples of 64, with and without the 64-weight tail; Qwen3 row lengths
    Ks = [64, 128, 192, 256, 320, 448, 512, 1024, 1088, 2048, 3072, 2560, 4096, 6144, 9728]
    return q4_matmul_cases(rng, 1, Ks, make_weights_q4_0)


def k_matmul_q4k_range(rng):
    Ks = [256, 512, 768, 1024, 1280, 2048, 3072, 2560, 4096, 6144, 9728]
    return q4_matmul_cases(rng, 2, Ks, make_weights_q4k)


def k_dot_f32_avx2(rng):
    recs = []
    for i in range(500):
        n = int(rng.choice([32, 64, 96, 128, 128, 160, 1024, 32 * int(rng.integers(1, 64))]))
        a = vec32(rng, n, i, (1e-3, 1.0, 10.0, 1e5, 1e17))
        b = vec32(rng, n, i // 2, (1e-3, 1.0, 1e5, 1e17))
        r = Rec(OP["dot"], f"dot n={n} case={i}")
        r.args[0] = r.add(a.tobytes())
        r.args[1] = r.add(b.tobytes())
        r.args[2] = n
        r.out_new(4)
        recs.append(r)
    return recs


def k_saxpy_f32_avx2(rng):
    recs = []
    for i in range(500):
        n = int(rng.choice([32, 64, 96, 128, 128, 160, 1024, 32 * int(rng.integers(1, 64))]))
        d = vec32(rng, n, i, (1.0, 1e3, 1e30))
        s = vec32(rng, n, i // 2, (1.0, 1e3, 1e30))
        alpha = float(rng.choice([0.0, -0.0, 1.0, float(rng.random()), float(mixed32(rng, 1, 1e10)[0])]))
        r = Rec(OP["saxpy"], f"saxpy n={n} alpha={alpha!r} case={i}")
        r.args[0] = r.add(s.tobytes())
        r.args[1] = n
        r.args[2] = int(np.float32(alpha).view(np.uint32))
        off = r.add(d.tobytes())
        r.out_at(off, n * 4)
        recs.append(r)
    return recs


# ---- syscalls.asm helpers --------------------------------------------------
def cstr(s):
    return s.encode() + b"\0"


def k_syscalls_str(rng):
    recs = []
    words = ["", "a", "hello", "--temp", "--top-p", "x" * 300, "0.95", "1.25", "-0.5",
             "123456789", "18446744073709551615", "18446744073709551616", "12abc", "abc",
             "0.0", "0.6", "3.14159265358979", "-17.000001", "1e5", ".5", "-", "-.25",
             "99999999999.99999", "0000123", "4294967296"]
    for _ in range(200):
        n = int(rng.integers(0, 12))
        words.append("".join(rng.choice(list("0123456789.-ab"), size=n)))
        words.append(f"{rng.uniform(-1000, 1000):.{int(rng.integers(0, 9))}f}")
    for w in words:
        r = Rec(OP["strlen"], f"str_len {w!r}"); r.args[0] = r.add(cstr(w)); r.out_new(8); recs.append(r)
        r = Rec(OP["parseu64"], f"parse_u64 {w!r}"); r.args[0] = r.add(cstr(w)); r.out_new(8); recs.append(r)
        r = Rec(OP["parsef32"], f"parse_f32 {w!r}"); r.args[0] = r.add(cstr(w)); r.out_new(4); recs.append(r)
    for a, b in [("", ""), ("a", "a"), ("a", "b"), ("--temp", "--temp"), ("--temp", "--tem"),
                 ("--chat", "--chat\0x"), ("abc", "abd"), ("x" * 100, "x" * 100)] + \
            [(words[int(rng.integers(0, len(words)))], words[int(rng.integers(0, len(words)))]) for _ in range(100)]:
        r = Rec(OP["streq"], f"str_eq {a!r} {b!r}")
        r.args[0] = r.add(cstr(a)); r.args[1] = r.add(cstr(b)); r.out_new(8); recs.append(r)
    return recs


def k_syscalls_write(rng):
    recs = []
    vals = [0, 1, 9, 10, 99, 100, 12345, 2**32, 2**63, 2**64 - 1] + \
        [int(rng.integers(0, 2**63)) for _ in range(100)]
    for v in vals:
        r = Rec(OP["writeu64"], f"write_u64 {v}"); r.args[0] = v; recs.append(r)
    dv = [0.0, -0.0, 0.004, 0.005, 0.015, 1.0, 12.345, 123.455, 99.995, -1.0, 1e15, 9.2e16,
          9.3e16, 1e300, float("nan"), float("inf"), -float("inf")] + \
        list(rng.uniform(0, 1e6, 100)) + list(rng.uniform(0, 100, 100))
    for v in dv:
        r = Rec(OP["writef64"], f"write_f64_2dp {v!r}"); r.args[0] = f64bits(v); recs.append(r)
    for s in ["", "hello\n", "Qwen3 tokens/s: ", "x" * 5000]:
        r = Rec(OP["writecstr"], f"write_cstr len={len(s)}"); r.args[0] = r.add(cstr(s)); recs.append(r)
    for n in [1, 100, 4096, 65537]:
        data = rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()
        r = Rec(OP["file"], f"file roundtrip n={n}")
        r.args[0] = r.add(cstr("kt_file_roundtrip.tmp"))
        r.args[1] = r.add(data)
        r.args[2] = n
        recs.append(r)
    return recs


def k_contract(rng):
    """A64-only: register-contract checks of the NON-STANDARD math helpers."""
    recs = []
    names = ["fast_expf_avx2", "fast_expf_scalar", "fast_sincos_f64", "fast_sincosf", "log_f64", "exp_f64"]
    for which, name in enumerate(names):
        for j in range(8):
            if which in (0, 1, 3):
                inp = mixed32(rng, 8, 10.0).tobytes()
            else:
                inp = finite_f64(rng, 4).tobytes()
            r = Rec(OP["contract"], f"contract {name} #{j}")
            r.args[0] = which
            r.args[1] = r.add(inp)
            r.out_new(8)
            recs.append(r)
    return recs


TEST_MATH_IN = 2048 + 640 + 1440 + 1360        # as IN_TOTAL_BYTES in test_math.s / test_math.asm


def test_math_payloads(rng, count=60):
    """Inputs for the test_math binaries (same layout as scripts/test_math.py)."""
    out = []
    for i in range(count):
        sc = 1.0 if i < count // 2 else float(rng.choice([1e-3, 10.0, 1e3]))
        in_exp = np.concatenate([np.array([-120.0, -88.0, -87.0, -50.0, -10.0, -1.0, -0.5, 0.0, 0.5,
                                           1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 80.0], dtype=np.float32),
                                 rng.uniform(-20.0, 15.0, size=48).astype(np.float32)])
        if i % 3 == 2:
            in_exp = anybits32(rng, 64)
        in_sc = rng.uniform(-5000.0, 5000.0, size=64).astype(np.float32)
        x = (rng.normal(0.0, 2.0, size=128) * sc).astype(np.float32)
        w = rng.normal(1.0, 0.3, size=128).astype(np.float32)
        gate = rng.normal(0.0, 5.0, size=64).astype(np.float32)
        up = rng.normal(0.0, 2.0, size=64).astype(np.float32)
        # matmul: 8 rows x 160 columns = one 128-byte body and one 32-byte tail block
        K, NB = 160, 5
        mm_x = (rng.normal(0.0, 1.5, size=K) * sc).astype(np.float32)
        wf = rng.normal(0.0, 0.5, size=(8, K)).astype(np.float32)
        wb = wf.reshape(8, NB, 32)
        ws = (np.max(np.abs(wb), axis=2) / np.float32(127.0)).astype(np.float32)
        wq = np.clip(np.rint(wb / ws[:, :, None]), -127, 127).astype(np.int8)
        w1 = np.concatenate([wq.reshape(8, K).view(np.uint8),
                             ws.astype("<f4").view(np.uint8).reshape(8, NB * 4)], axis=1).tobytes()
        ws16 = ws.astype(np.float16)
        wq16 = np.clip(np.rint(wb / ws16.astype(np.float32)[:, :, None]), -127, 127).astype(np.int8)
        w2 = np.concatenate([wq16.reshape(8, K).view(np.uint8),
                             ws16.astype("<f2").view(np.uint8).reshape(8, NB * 2)], axis=1).tobytes()
        blob = (in_exp.tobytes() + in_sc.tobytes() + x.tobytes() + w.tobytes() + gate.tobytes()
                + up.tobytes() + mm_x.tobytes() + w1 + w2)
        assert len(blob) == TEST_MATH_IN
        out.append(blob)
    return out


# name -> (builder, compare mode). "records": per-record output lengths known.
# "stream": kernels write straight to stdout; compared as one byte stream.
KERNELS = [
    ("fast_expf_avx2", k_fast_expf_avx2, "records"),
    ("fast_expf_scalar", k_fast_expf_scalar, "records"),
    ("fast_sincos_f64", k_fast_sincos_f64, "records"),
    ("fast_sincosf", k_fast_sincosf, "records"),
    ("log_f64", k_log_f64, "records"),
    ("exp_f64", k_exp_f64, "records"),
    ("init_rope_freqs", k_init_rope_freqs, "records"),
    ("compute_rope_cs", k_compute_rope_cs, "records"),
    ("rope_apply_avx2", k_rope_apply_avx2, "records"),
    ("rmsnorm_avx2", k_rmsnorm_avx2, "records"),
    ("softmax_avx2", k_softmax_avx2, "records"),
    ("silu_mul_avx2", k_silu_mul_avx2, "records"),
    ("vec_add_avx2", k_vec_add_avx2, "records"),
    ("argmax_f32", k_argmax_f32, "records"),
    ("sample_top_p", k_sample_top_p, "records"),
    ("matmul_set_fp16", k_matmul_set_fp16, "records"),
    ("quantize_x_q8_0", k_quantize_x_q8_0, "records"),
    ("dequant_row_q8_0", k_dequant_row_q8_0, "records"),
    ("matmul_q8_0_range", k_matmul_q8_0_range, "records"),
    ("dot_f32_avx2", k_dot_f32_avx2, "records"),
    ("saxpy_f32_avx2", k_saxpy_f32_avx2, "records"),
    ("syscalls_str", k_syscalls_str, "records"),
    ("syscalls_write", k_syscalls_write, "stream"),
    ("contract_a64", k_contract, "a64only"),
    # appended (a kernel's random stream is seeded with its index here)
    ("sigmoid_mul_avx2", k_sigmoid_mul_avx2, "records"),
    ("scale_f32_avx2", k_scale_f32_avx2, "records"),
    ("conv4_step_avx2", k_conv4_step_avx2, "records"),
    ("deltanet_head_avx2", k_deltanet_head_avx2, "records"),
    ("quantize_x_q4", k_quantize_x_q4, "records"),
    ("dequant_row_q4_0", k_dequant_row_q4_0, "records"),
    ("matmul_q4_0_range", k_matmul_q4_0_range, "records"),
    ("matmul_q4k_range", k_matmul_q4k_range, "records"),
    ("ssm_scan_head", k_ssm_scan_head, "records"),
]


def run_driver(cmd, blob, workdir):
    p = subprocess.run(cmd, input=blob, capture_output=True, cwd=workdir)
    if p.returncode != 0:
        sys.exit(f"driver {cmd} failed rc={p.returncode}: {p.stderr[:500]!r}")
    return p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x86", required=True)
    ap.add_argument("--x86-run", default="")
    ap.add_argument("--test-math", required=True, help="x86 test_math binary (FAST_Q8=1)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261128)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    work = os.path.join(args.out, ".work")
    os.makedirs(work, exist_ok=True)
    cmd = shlex.split(args.x86_run) + [os.path.abspath(args.x86)]
    manifest = {"format": 1, "seed": args.seed, "numpy": np.__version__, "kernels": []}
    for ki, (name, builder, mode) in enumerate(KERNELS):
        rng = np.random.default_rng([args.seed, ki])
        recs = builder(rng)
        chunks, cur, cur_sz = [], [], 0
        for r in recs:
            b = r.bytes()
            if cur and cur_sz + len(b) > MAX_CHUNK_IN:
                chunks.append(cur); cur, cur_sz = [], 0
            cur.append((r, b)); cur_sz += len(b)
        if cur:
            chunks.append(cur)
        kent = {"name": name, "mode": mode, "cases": len(recs), "chunks": []}
        for ci, ch in enumerate(chunks):
            base = f"{name}.{ci}"
            blob = b"".join(b for _, b in ch)
            if mode == "a64only":
                out = b"\0" * sum(r.out_len for r, _ in ch)
            else:
                out = run_driver(cmd, blob, work)
            lens = [r.out_len for r, _ in ch]
            if mode in ("records", "a64only") and len(out) != sum(lens):
                sys.exit(f"{base}: output length {len(out)} != expected {sum(lens)}")
            with open(os.path.join(args.out, base + ".in"), "wb") as f:
                f.write(blob)
            with open(os.path.join(args.out, base + ".out"), "wb") as f:
                f.write(out)
            kent["chunks"].append({
                "base": base, "cases": len(ch),
                "out_lens": lens if mode != "stream" else None,
                "labels": [r.label for r, _ in ch],
                "sha256_in": hashlib.sha256(blob).hexdigest(),
                "sha256_out": hashlib.sha256(out).hexdigest(),
            })
        manifest["kernels"].append(kent)
        print(f"  {name:20s} {len(recs):6d} cases  {len(chunks)} chunk(s)")
    # test_math: one process per 5488-byte payload; outputs concatenated
    rng = np.random.default_rng([args.seed, 1000])
    pls = test_math_payloads(rng)
    tcmd = shlex.split(args.x86_run) + [os.path.abspath(args.test_math)]
    outs = [run_driver(tcmd, pl, work) for pl in pls]
    blob, out = b"".join(pls), b"".join(outs)
    for o in outs:
        if len(o) != 2112:
            sys.exit("test_math: unexpected output length")
    with open(os.path.join(args.out, "test_math.0.in"), "wb") as f:
        f.write(blob)
    with open(os.path.join(args.out, "test_math.0.out"), "wb") as f:
        f.write(out)
    manifest["kernels"].append({"name": "test_math", "mode": "records", "driver": "test_math",
                                "in_len": TEST_MATH_IN, "cases": len(pls), "chunks": [{
                                    "base": "test_math.0", "cases": len(pls),
                                    "out_lens": [2112] * len(pls),
                                    "labels": [f"test_math payload {i}" for i in range(len(pls))],
                                    "sha256_in": hashlib.sha256(blob).hexdigest(),
                                    "sha256_out": hashlib.sha256(out).hexdigest()}]})
    print(f"  {'test_math':20s} {len(pls):6d} cases  1 chunk(s)")
    for f in os.listdir(work):
        os.remove(os.path.join(work, f))
    os.rmdir(work)
    with open(os.path.join(args.out, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=0)
    print(f"golden vectors written to {args.out}")


if __name__ == "__main__":
    main()

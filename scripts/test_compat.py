#!/usr/bin/env python3
"""
test_compat.py -- model files and engines of this tree against upstream's at
one pinned commit, both ways. No real weights: fabricated checkpoints
(scripts/make_synth_hf.py).

  test_compat.py --work DIR --upstream SRC_DIR --x86 BIN [--a64 BIN --run "qemu-aarch64 -cpu max"]

SRC_DIR is a checkout of the pinned upstream commit (the Makefile target
test-compat makes it with git archive; default pin: the head of upstream
pull request #64, which makes Q4 files version 4). The script builds
upstream's x86 engine there (`make inference`) and then, for a Q8_0 file
with fp16 scales (v2), one with fp32 scales (v1) and Q4_0 / Q4_K files with
a Q8_0 and a Q4_0 embedding and with projection groups kept Q8_0 (v4):

  1. the file this tree's exporter writes is byte-identical with the one
     upstream's exporter writes;
  2. upstream's file in this tree's engines (x86, and the ARM64 exact build
     with --a64) and this tree's file in upstream's engine: the same stdout
     (text, prompt and generated token ids) as upstream's engine on
     upstream's file, exit status 0, at 1 and 3 threads. This tree's
     engines run with --no-pretok, which is upstream's tokenization;
  3. the Q4 file this tree wrote before version 4 (--q4-version 3: version 3,
     projection mask at header offset 112) loads in this tree's engines with
     the output of the version 4 file; upstream's engine refuses it;
  4. a file with the tied flag and a non-zero output head offset (header
     offset 112) is refused by this tree's engines with upstream's line.
"""
import argparse
import os
import shlex
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_export as te  # noqa: E402

TIEDHEAD = b"error: model header sets both tied embeddings and an lm_head offset\n"   # the tied flag and an output head offset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--x86", required=True)
    ap.add_argument("--a64")
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    w = os.path.abspath(a.work)
    os.makedirs(w, exist_ok=True)
    up = os.path.abspath(a.upstream)
    r = te.run(["make", "-C", up, "inference"])
    up_bin = os.path.join(up, "build", "asm-llm")
    if r.returncode or not os.path.exists(up_bin):
        sys.exit("upstream's engine did not build:\n" + (r.stdout + r.stderr).decode()[-2000:])
    up_export = os.path.join(up, "scripts", "export_weights.py")
    # (--no-pretok: upstream's tokenization; this tree's engines pre-tokenize by default)
    ours = [("x86", [os.path.abspath(a.x86), "--no-pretok"])]
    if a.a64:
        ours.append(("a64", shlex.split(a.run) + [os.path.abspath(a.a64), "--no-pretok"]))

    ck = os.path.join(w, "k256")
    te.make(ck, "--shape", "k256")
    cases = [("q8-fp16", "fp16", []), ("q8-fp32", "fp32", []),
             ("q4_0", "fp16", ["--quant", "q4_0"]), ("q4_k", "fp16", ["--quant", "q4_k"]),
             ("q4_k-embed", "fp16", ["--quant", "q4_k", "--embed-quant", "q4_0"]),
             ("q8-embed-q4", "fp16", ["--embed-quant", "q4_0"]),
             ("q4_0-keep-qkv-down", "fp16", ["--quant", "q4_0", "--q8-keep", "qkv,down"]),
             ("q4_k-keep-o-gate_up", "fp16", ["--quant", "q4_k", "--q8-keep", "o,gate_up"])]

    def gen(engine, model, t):
        p = te.run(engine + ["-m", model, "-p", "Hello there", "-n", "12", "-t", t, "--print-tokens"])
        return p.returncode, p.stdout, p.stderr

    for label, scale, extra in cases:
        q4 = bool(extra)
        fu, fo = os.path.join(w, label + "-upstream.asmbin"), os.path.join(w, label + "-ours.asmbin")
        ru = te.export(up_export, ck, fu, scale, *extra)
        ro = te.export(te.EXPORT, ck, fo, scale, *extra)
        ok = ru.returncode == 0 and ro.returncode == 0
        te.check(f"{label}: both exporters succeed", ok, (ru.stderr + ro.stderr).decode()[-400:])
        if not ok:
            continue
        ver = struct.unpack_from("<I", open(fu, "rb").read(8), 4)[0]
        te.check(f"{label}: this tree's file is byte-identical with upstream's (version {ver})", te.same(fu, fo))
        for t in ("1", "3"):
            want = gen([up_bin], fu, t)
            te.check(f"{label} -t {t}: upstream's engine runs upstream's file", want[0] == 0 and want[1] != b"",
                     want[2].decode(errors="replace")[-300:])
            got = gen([up_bin], fo, t)
            te.check(f"{label} -t {t}: upstream's engine on this tree's file: same stdout", got[:2] == want[:2])
            for name, eng in ours:
                got = gen(eng, fu, t)
                te.check(f"{label} -t {t}: this tree's {name} engine on upstream's file: same stdout",
                         got[:2] == want[:2], got[2].decode(errors="replace")[-300:])
        if q4:
            f3 = os.path.join(w, label + "-ours-v3.asmbin")
            r3 = te.export(te.EXPORT, ck, f3, scale, *(extra + ["--q4-version", "3"]))
            h3, h4 = open(f3, "rb").read(), open(fo, "rb").read()
            mask = struct.unpack_from("<I", h4, 120)[0]
            te.check(f"{label}: --q4-version 3 is version 3 with the mask at 112, otherwise the version 4 bytes",
                     r3.returncode == 0 and struct.unpack_from("<I", h3, 4)[0] == 3
                     and h3[112:128] == struct.pack("<I12s", mask, b"") and h3[8:112] == h4[8:112]
                     and h3[128:] == h4[128:])
            want = gen([up_bin], fu, "1")
            for name, eng in ours:
                te.check(f"{label}: this tree's {name} engine on the version 3 file: the version 4 output",
                         gen(eng, f3, "1")[:2] == want[:2])
            p = gen([up_bin], f3, "1")
            te.check(f"{label}: upstream's engine refuses the version 3 file", p[0] != 0 and p[1] == b"",
                     "rc %d %r" % (p[0], p[2][-200:]))
        # a non-zero output head offset
        fb = os.path.join(w, label + "-lmhead.asmbin")
        b = bytearray(open(fo, "rb").read())
        struct.pack_into("<Q", b, 112, 4096)
        open(fb, "wb").write(b)
        for name, eng in ours:
            p = gen(eng, fb, "1")
            te.check(f"{label}: this tree's {name} engine refuses a non-zero output head offset",
                     p[0] == 2 and p[1] == b"" and p[2] == TIEDHEAD, "rc %d %r" % (p[0], p[2][-200:]))
        for f in (fb,):
            os.unlink(f)

    print(f"\n{'ALL PASS' if not te.fails else str(len(te.fails)) + ' FAILED'}")
    return 1 if te.fails else 0


if __name__ == "__main__":
    sys.exit(main())

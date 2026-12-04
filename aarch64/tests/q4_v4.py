#!/usr/bin/env python3
"""q4_v4.py -- the two headers of a file with Q4 tensors, and the output head offset.

  q4_v4.py --models DIR --bin NAME=BINARY [--bin ...] [--run "qemu-aarch64 -cpu max"]

For every synth-q*.asmbin in DIR (version 3 with a layer stride: Q4 tensors,
projection mask at header offset 112) the script writes the same file as
version 4 (0 at offset 112, the mask at 120: upstream's layout) and each
engine must print the same stdout and stderr (timing masked) and exit status
for both. A version 4 file and a version 2 file with the tied flag and a
non-zero value at offset 112 (the offset of an untied output head) must be
refused with upstream's line for that and exit status 2. Python 3 stdlib only.
"""
import argparse
import glob
import os
import shlex
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e  # noqa: E402

TIEDHEAD = b"error: model header sets both tied embeddings and an lm_head offset\n"   # the tied flag and an output head offset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--bin", action="append", default=[], help="NAME=BINARY")
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    runner = shlex.split(a.run)
    fails = 0

    def check(desc, ok, detail=""):
        nonlocal fails
        print("%s  %s" % ("PASS" if ok else "FAIL", desc))
        if not ok:
            fails += 1
            if detail:
                print("    " + detail[-600:].replace("\n", "\n    "))

    def run(binary, model, t):
        p = subprocess.run(runner + [binary, "-m", model, "-p", "Hello there, world", "-n", "10", "-t", t,
                                     "--print-tokens"], stdin=subprocess.DEVNULL, capture_output=True, timeout=1200)
        return p.returncode, p.stdout, e2e.mask_timing(p.stderr)[0]

    models = sorted(glob.glob(os.path.join(a.models, "synth-q*.asmbin")))
    if not models:
        sys.exit("q4_v4: no synth-q*.asmbin in " + a.models)
    with tempfile.TemporaryDirectory(prefix="q4v4-") as tmp:
        v4, bad = os.path.join(tmp, "v4.asmbin"), os.path.join(tmp, "lmhead.asmbin")
        for m in models:
            b = bytearray(open(m, "rb").read())
            ver, mask = struct.unpack_from("<I", b, 4)[0], struct.unpack_from("<I", b, 112)[0]
            if ver != 3 or struct.unpack_from("<Q", b, 88)[0] == 0:
                sys.exit("q4_v4: %s is not a version 3 file with Q4 tensors" % m)
            struct.pack_into("<I", b, 4, 4)
            struct.pack_into("<QII", b, 112, 0, mask, 0)
            open(v4, "wb").write(b)
            struct.pack_into("<Q", b, 112, 4096)
            open(bad, "wb").write(b)
            for name, binary in (x.split("=", 1) for x in a.bin):
                for t in ("1", "3"):
                    r3, r4 = run(binary, m, t), run(binary, v4, t)
                    check("%s %s -t %s: version 4 header, same bytes as version 3 (mask 0x%02x)"
                          % (os.path.basename(m), name, t, mask), r3[0] == 0 and r3 == r4, (r3[2] + r4[2]).decode("latin1"))
                r = run(binary, bad, "1")
                check("%s %s: version 4, tied, with an output head offset is refused" % (os.path.basename(m), name),
                      r == (2, b"", TIEDHEAD), repr(r))
        m = os.path.join(a.models, "synth-s1-v2.asmbin")
        b = bytearray(open(m, "rb").read())
        struct.pack_into("<Q", b, 112, 4096)
        open(bad, "wb").write(b)
        for name, binary in (x.split("=", 1) for x in a.bin):
            r = run(binary, bad, "1")
            check("synth-s1-v2.asmbin %s: version 2, tied, with an output head offset is refused" % name,
                  r == (2, b"", TIEDHEAD), repr(r))
    print("q4_v4: %d failure(s)" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

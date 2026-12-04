#!/usr/bin/env python3
"""test_gguf.py -- the x86 engine's GGUF loader (shared/gguf.asm) against its reference.

  test_gguf.py --dir build/gguf --bin build/asm-llm --bin35 build/asm-llm-qwen35
  test_gguf.py --real MODEL.gguf --bin BINARY [--real-asmbin EXPORT.asmbin] [--image]

The x86 counterpart of aarch64/tests/gguf_test.py, on the files gen_gguf.py
writes. For every file the engine loads, `scripts/gguf_to_asmbin.py --widen`
writes the .asmbin the loader builds in memory, and the engine must print the
same stdout (text, prompt and generated token ids), the same stderr (timing
masked) and write the same logits file (--dump-all-logits) for the GGUF as
for that .asmbin, over several prompts and thread counts. That covers the
files with types that change by layer: on x86 they have an .asmbin form (a
group Q4_K in some layers only holds Q4_K rows in those layers). Qwen3.5
files with Q4_K matrices ("mixed35") run them as Q4_K, as ARM64 does, so they
have no .asmbin either: five prompts against the numpy forward pass, as in
aarch64/tests/gguf_test.py, and with --a64 BINARY (--a64-run "qemu-aarch64
-cpu max" on x86) the same stdout and logits bytes as the ARM64 engine.
Qwen3 files run on --bin, Qwen3.5 files on --bin35. Every bad file must end
the engine with exit status 2 and its one line, the line the ARM64 engine
prints.

Untied LM heads ("untied") are also compared with the numpy forward pass of
scripts/gguf_ref.py, which reads output.weight itself; "untied_same" (the head is the
embedding's bytes) must give the output of the file without the head; "wide"
files (rows longer than 16384 values) read a 70-token prompt in chunks with
the tokens and logits of one token at a time.

--image (needs gdb and the unstripped binary next to --bin, BINARY-dbg): the
image gguf_load builds is also compared byte for byte with the .asmbin.

--real: the same comparison on a real file, two prompts. --real-asmbin: the
project's own export of the same model; its header and tokenizer section must
equal the ones built from the GGUF, and the token ids are compared and
reported (the two files' weights were quantized separately: no failure).
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "aarch64", "tests"))
import e2e  # noqa: E402
import gguf_to_asmbin  # noqa: E402

PROMPTS = ["hello world", "The quick brown fox\n\njumps over the lazy dog.",
           "def f(x):\n    return x  # café ☕"]


def run(binary, model, prompt, n, t, tmp, tag, extra=(), runner=()):
    dump = os.path.join(tmp, "logits-" + tag)
    if os.path.exists(dump):
        os.unlink(dump)
    cmd = list(runner) + [binary, "-m", model, "-p", prompt, "-n", str(n), "-t", str(t), "--print-tokens",
           "--dump-all-logits", dump] + list(extra)
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=3600)
    logits = open(dump, "rb").read() if os.path.exists(dump) else b""
    return p.returncode, p.stdout, e2e.mask_timing(p.stderr)[0], logits


def dump_image(binary, model, out):
    """The image gguf_load returns, written by gdb from the unstripped binary."""
    open(out, "wb").close()
    script = ("set pagination off\nbreak gguf_load\nrun\nfinish\n"
              "set $b = $rax\nset $n = $rdx\nset $o = 0\n"           # in pieces of 256 MiB
              "while $o < $n\n  set $c = $n - $o\n  if $c > 268435456\n    set $c = 268435456\n  end\n"
              "  eval \"append binary memory %s %%lu %%lu\", $b + $o, $b + $o + $c\n  set $o = $o + $c\nend\n"
              "kill\nquit\n" % out)
    with tempfile.NamedTemporaryFile("w", suffix=".gdb", delete=False) as f:
        f.write(script)
    try:
        subprocess.run(["gdb", "-q", "-batch", "-x", f.name, "--args", binary, "-m", model, "-n", "1"],
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
    finally:
        os.unlink(f.name)
    return os.path.getsize(out) > 0


def is_q35(path):
    return gguf_to_asmbin.GGUF(path).kv.get("general.architecture") == b"qwen35"


def q35_q4k(path):
    """A Qwen3.5 file with Q4_K matrices: run as Q4_K, no .asmbin of it."""
    g = gguf_to_asmbin.GGUF(path)
    return g.kv.get("general.architecture") == b"qwen35" and any(
        t[1] == gguf_to_asmbin.T_Q4_K for n, t in g.tensors.items() if n != "token_embd.weight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35")
    ap.add_argument("--real")
    ap.add_argument("--real-asmbin")
    ap.add_argument("--image", action="store_true")
    ap.add_argument("--a64", help="ARM64 engine (exact build): mixed35 files byte for byte against it")
    ap.add_argument("--a64-run", default="", help="its runner, e.g. 'qemu-aarch64 -cpu max'")
    ap.add_argument("-n", type=int, default=8)
    a = ap.parse_args()
    fails = []

    def check(desc, ok, detail=""):
        print("%s  %s" % ("PASS" if ok else "FAIL", desc))
        if not ok:
            fails.append(desc)
            if detail:
                print("    " + detail[-1500:].replace("\n", "\n    "))

    def binary_for(path):
        return a.bin35 if is_q35(path) else a.bin

    with tempfile.TemporaryDirectory(prefix="gguf-x86-") as tmp:
        def pair(gguf, prompts, threads, n):
            binary = binary_for(gguf)
            name = os.path.basename(gguf)
            if not binary:
                print("SKIP  %s: Qwen3.5 file, no --bin35" % name)
                return
            ref = os.path.join(tmp, "ref.asmbin")
            gguf_to_asmbin.convert(gguf_to_asmbin.GGUF(gguf), ref, widen=True)
            if a.image:
                img = os.path.join(tmp, "image.bin")
                ok = dump_image(binary + "-dbg", gguf, img)
                same = ok and open(img, "rb").read() == open(ref, "rb").read()
                check("%s: the image gguf_load builds is the .asmbin, byte for byte (%d bytes)"
                      % (name, os.path.getsize(ref)), same, "" if ok else "gdb wrote no image")
                if ok:
                    os.unlink(img)
            for prompt in prompts:
                for t in threads:
                    g = run(binary, gguf, prompt, n, t, tmp, "g")
                    r = run(binary, ref, prompt, n, t, tmp, "r")
                    desc = "%s %s -t %d %r" % (name, os.path.basename(binary), t, prompt[:24])
                    check(desc + ": same as the .asmbin made from it (%d logits bytes)" % len(g[3]),
                          g[0] == 0 and g == r and len(g[3]) > 0, (g[2] + r[2]).decode(errors="replace"))
                    yield binary, prompt, g
            os.unlink(ref)

        def q4k35(gguf, ref_args, prompts, threads, n):
            """Qwen3.5 with Q4_K matrices: the numpy forward pass on the weights the loader makes,
            then (--a64) the ARM64 engine's stdout and logits bytes"""
            name = os.path.basename(gguf)
            p = subprocess.run([sys.executable, os.path.join(HERE, "gguf_ref.py"), "--gguf", gguf, "--bin", a.bin35,
                                "--threads", "2", "--act-quant"] + ref_args, capture_output=True, timeout=7200)
            check("%s: logits agree with the numpy reference on the weights the loader makes" % name,
                  p.returncode == 0, (p.stdout + p.stderr).decode(errors="replace"))
            if not a.a64:
                return
            for prompt in prompts:
                for t in threads:
                    g = run(a.bin35, gguf, prompt, n, t, tmp, "x")
                    r = run(a.a64, gguf, prompt, n, t, tmp, "a", runner=a.a64_run.split())
                    check("%s -t %d %r: stdout and logits bytes of the ARM64 engine (%d bytes)"
                          % (name, t, prompt[:24], len(g[3])),
                          g[0] == 0 and r[0] == 0 and g[1] == r[1] and g[3] == r[3] and len(g[3]) > 0,
                          (g[2] + r[2]).decode(errors="replace"))

        if a.dir:
            files = json.load(open(os.path.join(a.dir, "gguf.json")))
            for f in files["good"]:
                for _ in pair(os.path.join(a.dir, f), PROMPTS, (1, 3), a.n):
                    pass
            # converted at load, or widened (types changing from layer to layer, Qwen3.5 with Q4_K):
            # the conversion does not depend on the prompt or the thread count
            for f in files.get("conv", []) + files.get("mixed", []):
                for _ in pair(os.path.join(a.dir, f), PROMPTS[1:2], (2,), a.n):
                    pass
            # Qwen3.5 with Q4_K matrices: the numpy forward pass (all within 5% of the spread, three
            # within 1e-5), then the ARM64 engine's bytes
            for f in files.get("mixed35", []) if a.bin35 else []:
                q4k35(os.path.join(a.dir, f), ["--tol", "0.05", "--tight", "1e-5", "--min-tight", "3"]
                      + [x for t in ("17", "42,7", "900,33,5", "17,42,7,900,33", "5,1000,2000,3,77,4000,9,12")
                         for x in ("--tokens", t)], PROMPTS[:2], (1, 3), a.n)
            # untied LM heads: the numpy forward pass (wide files: see aarch64/tests/gguf_test.py)
            for f in files.get("untied", []):
                tol = "0.02" if f in files.get("wide", []) else "5e-3"
                p = subprocess.run([sys.executable, os.path.join(HERE, "gguf_ref.py"), "--gguf",
                                    os.path.join(a.dir, f), "--bin", a.bin, "--threads", "2", "--act-quant",
                                    "--tol", tol], capture_output=True, timeout=3600)
                check("%s: logits agree with the numpy reference (untied head)" % f, p.returncode == 0,
                      (p.stdout + p.stderr).decode(errors="replace"))
            for f, same in files.get("untied_same", {}).items():
                for t in (1, 3):
                    g = run(a.bin, os.path.join(a.dir, f), PROMPTS[1], a.n, t, tmp, "u")
                    r = run(a.bin, os.path.join(a.dir, same), PROMPTS[1], a.n, t, tmp, "s")
                    check("%s -t %d: the output of %s" % (f, t, same), g[0] == 0 and g == r and len(g[3]) > 0,
                          g[2].decode(errors="replace"))
            for f in files.get("wide", []):
                toks = ",".join(str(300 + (i * 7919) % 30000) for i in range(70))
                outs = []
                for flag in ([], ["--no-batch-prompt"]):
                    dump = os.path.join(tmp, "wide-%d" % len(flag))
                    p = subprocess.run([a.bin, "-m", os.path.join(a.dir, f), "--tokens", toks, "-n", "4", "-t", "2",
                                        "--print-tokens", "--dump-logits", dump] + flag,
                                       stdin=subprocess.DEVNULL, capture_output=True, timeout=3600)
                    gen = [ln for ln in p.stderr.split(b"\n") if ln.startswith(b"GEN_TOKENS:")]
                    outs.append((p.returncode, gen, open(dump, "rb").read() if os.path.exists(dump) else b""))
                check("%s: prompt read in chunks gives the tokens and logits of one token at a time" % f,
                      outs[0][0] == 0 and outs[0] == outs[1] and len(outs[0][2]) > 0)
            # other known chat templates: the file is accepted and gives what synth-g1 gives
            for f in files.get("template", []):
                g = run(a.bin, os.path.join(a.dir, f), PROMPTS[0], a.n, 2, tmp, "t")
                r = run(a.bin, os.path.join(a.dir, "synth-g1.gguf"), PROMPTS[0], a.n, 2, tmp, "s")
                check("%s: accepted, the output of synth-g1.gguf" % f,
                      g[0] == 0 and g == r and len(g[3]) > 0, g[2].decode(errors="replace"))
            for f, line in sorted(files["bad"].items()):
                binary = a.bin35 if f.startswith("bad35-") else a.bin
                if not binary:
                    continue
                p = subprocess.run([binary, "-m", os.path.join(a.dir, f), "-p", "hello", "-n", "2"],
                                   stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
                check("%s %s: exit 2, %r" % (f, os.path.basename(binary), line),
                      p.returncode == 2 and p.stdout == b"" and p.stderr == line.encode() + b"\n",
                      "rc %d stderr %r" % (p.returncode, p.stderr))
            # a file for the other build is refused as the .asmbin of it is
            other = [(a.bin, "synth-q1.gguf", "error: version 3 file with a layer table: "),
                     (a.bin35, "synth-g1.gguf", "error: failed to load .asmbin model")]
            for binary, f, line in other:
                if not binary:
                    continue
                p = subprocess.run([binary, "-m", os.path.join(a.dir, f), "-n", "2"],
                                   stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
                ref = os.path.join(tmp, "other.asmbin")
                gguf_to_asmbin.convert(gguf_to_asmbin.GGUF(os.path.join(a.dir, f)), ref, widen=True)
                q = subprocess.run([binary, "-m", ref, "-n", "2"], stdin=subprocess.DEVNULL,
                                   capture_output=True, timeout=600)
                os.unlink(ref)
                check("%s %s: refused as its .asmbin is (%r)" % (f, os.path.basename(binary),
                                                                  p.stderr.decode(errors="replace").strip()),
                      p.returncode != 0 and (p.returncode, p.stdout, p.stderr) == (q.returncode, q.stdout, q.stderr))

        if a.real and a.bin35 and q35_q4k(a.real):
            q4k35(a.real, [], ["What is the capital of France?", PROMPTS[2]], (2,), 12)
        elif a.real:
            exp = a.real_asmbin
            if exp:
                ref = os.path.join(tmp, "tok.asmbin")
                gguf_to_asmbin.convert(gguf_to_asmbin.GGUF(a.real), ref, widen=True)
                x, y = open(ref, "rb"), open(exp, "rb")
                hx, hy = x.read(128), y.read(128)
                ot, oe = struct.unpack_from("<QQ", hx, 64)
                x.seek(ot)
                y.seek(struct.unpack_from("<Q", hy, 64)[0])
                check("header and tokenizer section built from the GGUF equal the export's (%d bytes)" % (oe - ot),
                      hx == hy and x.read(oe - ot) == y.read(oe - ot))
                x.close()
                y.close()
                os.unlink(ref)
            for binary, prompt, g in pair(a.real, ["What is the capital of France?", PROMPTS[2]], (2,), 12):
                if exp:
                    e = run(binary, exp, prompt, 12, 2, tmp, "e")
                    ids = [x[2].split(b"PROMPT_TOKENS:")[1].split(b"\n")[0] for x in (g, e)]
                    check("%r: prompt token ids equal the export's" % prompt[:24], ids[0] == ids[1])
                    print("INFO  %r: generated text and ids %s the export's; logits %s"
                          % (prompt[:24], "equal" if g[1:3] == e[1:3] else "differ from",
                             "equal" if g[3] == e[3] else "differ (other quantized weights)"))
    print("test_gguf: %d failure(s)" % len(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

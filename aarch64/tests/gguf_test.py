#!/usr/bin/env python3
"""gguf_test.py -- the GGUF loader against its reference.

  gguf_test.py --dir build/gguf --bin NAME=BINARY [--bin ...] [--run "qemu-aarch64 -cpu max"]
               [--real MODEL.gguf [--real-asmbin EXPORT.asmbin]]

For every good file in DIR (gen_gguf.py) and every engine binary:
scripts/gguf_to_asmbin.py turns the GGUF into the .asmbin it amounts to, and
the engine must print the same stdout (text, prompt and generated token
ids), the same stderr (timing masked) and write the same logits file for the
GGUF as for that .asmbin, over several prompts, thread counts and, for a
build with kernel selection, every kernel (files of the "conv" list, whose
tensors are converted to Q8_0 at load: one prompt, two kernels). The
SmolLM2- and Granite-shaped files ("arch") go to arch_test.py --synth. Files
without an .asmbin form (types that change by layer; Qwen3.5 with Q4_K
matrices) are compared with the numpy forward pass of scripts/gguf_ref.py.
Every bad file must end the engine with exit status 2 and its one line.

Untied LM heads ("untied") are also compared with the numpy forward pass,
which reads output.weight itself; "untied_same" (the head is the embedding's bytes) must give the
output of the same file without the head. "wide" files (rows longer than 16384
values) also read a 70-token prompt in chunks and one token at a time (the same
tokens and logits), and the fast build decodes with --batch 3 (il8mmla) as in
single runs where the file runs as Q8_0 (synth-w2; --batch refuses Q4_K).

--real: the same comparison on a real file (slow under emulation), with one
kernel per build. --real-asmbin: the project's own export of the same model;
its tokenizer section must be byte-identical with the one built from the
GGUF, and the token ids and text of each run are compared with it and
reported (the weights of the two files differ, so this is no failure).
"""
import argparse
import json
import os
import shlex
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import e2e  # noqa: E402
import gguf_to_asmbin  # noqa: E402

PROMPTS = ["hello world", "The quick brown fox\n\njumps over the lazy dog.",
           "def f(x):\n    return x  # café ☕"]
KERNELS = [[], ["--kernel", "r1legacy"], ["--kernel", "il16sdot"], ["--kernel", "il8mmla"],
           ["--kernel", "r1legacy", "--q4-kernel", "q4r1"], ["--kernel", "il16sdot", "--q4-kernel", "q4il"]]
# each build's own KV cache precision (--fast stores 16-bit rows), for gguf_ref.py to round the same way
KV = {"exact": "f32", "fast": "f16"}


def run(runner, binary, model, prompt, n, t, extra, tmp, tag):
    dump = os.path.join(tmp, "logits-" + tag)
    cmd = runner + [binary, "-m", model, "-p", prompt, "-n", str(n), "-t", str(t), "--print-tokens",
                    "--dump-all-logits", dump] + extra
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=3600)
    logits = open(dump, "rb").read() if os.path.exists(dump) else b""
    return p.returncode, p.stdout, e2e.mask_timing(p.stderr)[0], logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir")
    ap.add_argument("--bin", action="append", default=[], help="NAME=BINARY")
    ap.add_argument("--run", default="")
    ap.add_argument("--real")
    ap.add_argument("--real-asmbin")
    ap.add_argument("-n", type=int, default=8)
    a = ap.parse_args()
    runner = shlex.split(a.run)
    bins = [b.split("=", 1) for b in a.bin]
    fails = []

    def check(desc, ok, detail=""):
        print("%s  %s" % ("PASS" if ok else "FAIL", desc))
        if not ok:
            fails.append(desc)
            if detail:
                print("    " + detail[-1500:].replace("\n", "\n    "))

    with tempfile.TemporaryDirectory(prefix="gguf-") as tmp:
        def pair(gguf, prompts, threads, kernels, n):
            ref = os.path.join(tmp, "ref.asmbin")
            gguf_to_asmbin.convert(gguf_to_asmbin.GGUF(gguf), ref)
            for name, binary in bins:
                # kernels this binary and CPU run (a build without selection: none; no i8mm: not il8mmla)
                usable = [k for k in kernels if not k or subprocess.run(
                    runner + [binary, "-m", ref, "-n", "1"] + k, capture_output=True).returncode == 0]
                for k in usable or [[]]:
                    for prompt in prompts:
                        for t in threads:
                            g = run(runner, binary, gguf, prompt, n, t, k, tmp, "g")
                            r = run(runner, binary, ref, prompt, n, t, k, tmp, "r")
                            desc = "%s %s %s -t %d %r" % (os.path.basename(gguf), name, " ".join(k), t, prompt[:24])
                            check(desc + ": same as the .asmbin made from it (%d logits bytes)" % len(g[3]),
                                  g[0] == 0 and g == r and len(g[3]) > 0, (g[2] + r[2]).decode(errors="replace"))
                            yield name, k, prompt, g
            os.unlink(ref)

        if a.dir:
            files = json.load(open(os.path.join(a.dir, "gguf.json")))
            for f in files["good"]:
                for _ in pair(os.path.join(a.dir, f), PROMPTS, (1, 3), KERNELS, a.n):
                    pass
            # types converted at load: the conversion does not depend on the prompt or the thread count, so
            # one prompt, with a kernel that reads the rows as converted and one that repacks them
            for f in files.get("conv", []):
                for _ in pair(os.path.join(a.dir, f), PROMPTS[1:2], (2,), [[], ["--kernel", "il16sdot"]], a.n):
                    pass
            # tensor types that change from layer to layer: the .asmbin the x86 loader makes of them
            # (gguf_to_asmbin.py --widen: a group Q4_K in some layers only holds Q4_K rows there), byte
            # for byte, and a numpy forward pass
            for f in files.get("mixed", []):
                ref = os.path.join(tmp, "widen.asmbin")
                gguf_to_asmbin.convert(gguf_to_asmbin.GGUF(os.path.join(a.dir, f)), ref, widen=True)
                for name, binary in bins:
                    g = run(runner, binary, os.path.join(a.dir, f), PROMPTS[1], a.n, 2, [], tmp, "g")
                    r = run(runner, binary, ref, PROMPTS[1], a.n, 2, [], tmp, "r")
                    check("%s %s: same as its --widen .asmbin (%d logits bytes)" % (f, name, len(g[3])),
                          g[0] == 0 and g == r and len(g[3]) > 0, (g[2] + r[2]).decode(errors="replace"))
                os.unlink(ref)
            for f in files.get("mixed", []):
                for name, binary in bins:
                    p = subprocess.run([sys.executable, os.path.join(HERE, "..", "..", "scripts", "gguf_ref.py"),
                                        "--gguf", os.path.join(a.dir, f), "--bin", binary, "--run", a.run,
                                        "--threads", "2", "--act-quant", "--tol", "5e-3", "--kv", KV[name]],
                                       capture_output=True, timeout=3600)
                    check("%s %s: logits agree with the numpy reference on the weights the loader makes" % (f, name),
                          p.returncode == 0, (p.stdout + p.stderr).decode(errors="replace"))
            # YaRN: against the numpy forward pass (llama.cpp's rope_yarn with its logarithms), and
            # the same bytes at 1 and 3 threads and one token at a time. A matmul input that the
            # engine's 8-bit rounding sends the other way from the reference's changes every later
            # position by a few thousandths of the spread (gguf_ref.py), so: within 1e-2 on short
            # prompts, and in exact mode three of them within 1e-6 (no rounding went the other way)
            ytoks = ["17,42,7", "900,33,5", "17,42,7,900,33", "5,1000,2000,3,77,4000,9,12",
                     "151644,872,198,1084,1104,1101,1032,1113,1117,1105,1099,1107,1032,1098,1114,2009,1110"]
            for f in files.get("yarn", []):
                for name, binary in bins:
                    tight = ["--tight", "1e-6", "--min-tight", "3"] if KV[name] == "f32" else []
                    p = subprocess.run([sys.executable, os.path.join(HERE, "..", "..", "scripts", "gguf_ref.py"),
                                        "--gguf", os.path.join(a.dir, f), "--bin", binary, "--run", a.run,
                                        "--threads", "2", "--act-quant", "--tol", "1e-2", "--kv", KV[name]]
                                       + tight + [x for t in ytoks for x in ("--tokens", t)],
                                       capture_output=True, timeout=3600)
                    check("%s %s: logits agree with the numpy reference (YaRN)" % (f, name),
                          p.returncode == 0, (p.stdout + p.stderr).decode(errors="replace"))
                    m = os.path.join(a.dir, f)
                    r1 = run(runner, binary, m, PROMPTS[1], a.n, 1, [], tmp, "y1")
                    r3 = run(runner, binary, m, PROMPTS[1], a.n, 3, [], tmp, "y3")
                    rn = run(runner, binary, m, PROMPTS[1], a.n, 2, ["--no-batch"], tmp, "yn")
                    same = [(r[0], r[1], r[3]) for r in (r1, r3, rn)]
                    check("%s %s: the same bytes at 1 and 3 threads and with --no-batch" % (f, name),
                          r1[0] == 0 and same[0] == same[1] == same[2] and len(r1[3]) > 0,
                          (r1[2] + r3[2]).decode(errors="replace"))
            # the same files read in prompt chunks (v_proj of its own weight type in layer 0): with
            # --no-q4k-batch the logits of one at a time, byte for byte; with q4kb (i8mm) equal at 2 and
            # 3 threads and within 0.02 of the largest logit of q4kb_ref.py, the same arithmetic in numpy
            # (one activation scale per 256 values rounds differently from one at a time: on these small
            # random files by up to 0.18 of the largest logit, so that is reported, not bounded)
            long_p = " ".join(PROMPTS) * 3
            for f in files.get("mixed", []) + [x for x in files.get("wide", []) if x == "synth-w1-wide.gguf"]:
                for name, binary in bins:
                    if name != "fast":
                        continue
                    m = os.path.join(a.dir, f)
                    k = ["--kernel", "il16sdot", "--q4-kernel", "q4il"]
                    if subprocess.run(runner + [binary, "-m", m, "-n", "1"] + k, capture_output=True).returncode:
                        continue
                    out, pt = {}, []
                    for tag, extra in (("one", ["-t", "2", "--no-batch-prompt", "--print-tokens"]),
                                       ("plain", ["-t", "2", "--no-q4k-batch"]),
                                       ("q2", ["-t", "2"]), ("q3", ["-t", "3"])):
                        d = os.path.join(tmp, "pc-" + tag)
                        p = subprocess.run(runner + [binary, "-m", m, "-p", long_p, "-n", "1", "--print-prompt-chunks",
                                                     "--dump-logits", d] + k + extra,
                                           stdin=subprocess.DEVNULL, capture_output=True, timeout=3600)
                        c = [l.split(b":")[1] for l in p.stderr.splitlines() if l.startswith(b"PROMPT_CHUNKED:")]
                        out[tag] = (p.returncode, int(c[0]) if c else -1,
                                    open(d, "rb").read() if os.path.exists(d) else b"")
                        if tag == "one":
                            pt = [l.split(b":")[1].decode() for l in p.stderr.splitlines()
                                  if l.startswith(b"PROMPT_TOKENS:")]
                    ok = all(v[0] == 0 and v[2] for v in out.values()) and out["one"][1] == 0 and \
                        all(out[t][1] > 0 for t in ("plain", "q2", "q3"))
                    check("%s fast: prompt chunks (%d tokens) with --no-q4k-batch give the logits of one at a time"
                          % (f, out["plain"][1]), ok and out["plain"][2] == out["one"][2], repr({t: v[:2] for t, v in out.items()}))
                    dev, dref = -1.0, -1.0
                    if ok and pt:
                        rf = os.path.join(tmp, "pc-ref")
                        subprocess.run([sys.executable, os.path.join(HERE, "q4kb_ref.py"), "--gguf", m,
                                        "--tokens", pt[0], "--out", rf], check=True, timeout=3600)
                        q = struct.unpack("<%df" % (len(out["q2"][2]) // 4), out["q2"][2])
                        o = struct.unpack("<%df" % (len(out["one"][2]) // 4), out["one"][2])
                        r = struct.unpack("<%df" % (os.path.getsize(rf) // 4), open(rf, "rb").read())
                        dev = max(abs(x - y) for x, y in zip(q, o)) / max(abs(v) for v in o)
                        dref = max(abs(x - y) for x, y in zip(q, r)) / max(abs(v) for v in r)
                    check("%s fast: q4kb prompt chunks equal at 2 and 3 threads, %.4f of the largest logit from "
                          "q4kb_ref.py (%.4f from one at a time)" % (f, dref, dev),
                          ok and bool(pt) and out["q2"][1] == len(pt[0].split(",")) - 1
                          and out["q2"][2] == out["q3"][2] and 0 <= dref <= 0.02)
            # Qwen3.5 files with Q4_K matrices (no .asmbin either): five prompts of 1 to 8 tokens against the
            # numpy forward pass, all within 5% of the spread and three within 1e-5 (gguf_ref.py says why
            # two bounds); the fast build also with the interleaved kernels
            for f in files.get("mixed35", []):
                for name, binary in bins:
                    for k in [[]] + ([["--kernel", "il16sdot", "--q4-kernel", "q4il"]] if name == "fast" else []):
                        if k and subprocess.run(runner + [binary, "-m", os.path.join(a.dir, f), "-n", "1"] + k,
                                                capture_output=True).returncode != 0:
                            continue
                        p = subprocess.run(
                            [sys.executable, os.path.join(HERE, "..", "..", "scripts", "gguf_ref.py"),
                             "--gguf", os.path.join(a.dir, f), "--bin", binary, "--run", a.run, "--threads", "2",
                             "--act-quant", "--tol", "0.05", "--tight", "1e-5", "--min-tight", "3"]
                            + [x for t in ("17", "42,7", "900,33,5", "17,42,7,900,33", "5,1000,2000,3,77,4000,9,12")
                               for x in ("--tokens", t)] + (["--"] + k if k else []),
                            capture_output=True, timeout=3600)
                        check("%s %s %s: logits agree with the numpy reference on the weights the loader makes"
                              % (f, name, " ".join(k)), p.returncode == 0, (p.stdout + p.stderr).decode(errors="replace"))
            # untied LM heads: the numpy forward pass (a wide file's random rows round more: at hidden
            # 16384 the engine before this limit was raised was 8.3e-3 of the spread off as well)
            for f in files.get("untied", []):
                tol = "0.02" if f in files.get("wide", []) else "5e-3"
                for name, binary in bins:
                    p = subprocess.run([sys.executable, os.path.join(HERE, "..", "..", "scripts", "gguf_ref.py"),
                                        "--gguf", os.path.join(a.dir, f), "--bin", binary, "--run", a.run,
                                        "--threads", "2", "--act-quant", "--tol", tol, "--kv", KV[name]],
                                       capture_output=True, timeout=3600)
                    check("%s %s: logits agree with the numpy reference (untied head)" % (f, name),
                          p.returncode == 0, (p.stdout + p.stderr).decode(errors="replace"))
            # the embedding's bytes as an untied head: the output of the file without it
            for f, same in files.get("untied_same", {}).items():
                for name, binary in bins:
                    for k in [[], ["--kernel", "il16sdot"]] if name == "fast" else [[]]:
                        for t in (1, 3):
                            g = run(runner, binary, os.path.join(a.dir, f), PROMPTS[1], a.n, t, k, tmp, "u")
                            r = run(runner, binary, os.path.join(a.dir, same), PROMPTS[1], a.n, t, k, tmp, "s")
                            check("%s %s %s -t %d: the output of %s" % (f, name, " ".join(k), t, same),
                                  g[0] == 0 and g == r and len(g[3]) > 0, g[2].decode(errors="replace"))
            # rows longer than 16384 values: the prompt in chunks (--no-q4k-batch: byte for byte; q4kb
            # rounds per 256 values, checked on the "mixed" files above), and batched decode
            for f in files.get("wide", []):
                m = os.path.join(a.dir, f)
                toks = ",".join(str(300 + (i * 7919) % 30000) for i in range(70))
                for name, binary in bins:
                    outs = []
                    for flag in (["--no-q4k-batch"], ["--no-q4k-batch", "--no-batch-prompt"]):
                        dump = os.path.join(tmp, "wide-%d" % len(flag))
                        p = subprocess.run(runner + [binary, "-m", m, "--tokens", toks, "-n", "4", "-t", "2",
                                                     "--print-tokens", "--print-prompt-chunks", "--dump-logits", dump]
                                           + flag, stdin=subprocess.DEVNULL, capture_output=True, timeout=3600)
                        lg = open(dump, "rb").read() if os.path.exists(dump) else b""
                        err = p.stderr.split(b"\n")
                        gen = [ln for ln in err if ln.startswith(b"GEN_TOKENS:")]
                        chunked = [ln for ln in err if ln.startswith(b"PROMPT_CHUNKED:")]
                        outs.append((p.returncode, gen, chunked, lg))
                    on, off = outs
                    check("%s %s: prompt read in chunks (%s) gives the tokens and logits of one token at a time"
                          % (f, name, b" ".join(on[2]).decode()),
                          on[0] == 0 and off[0] == 0 and on[2] == [b"PROMPT_CHUNKED:69"] and on[1] == off[1]
                          and len(on[1]) == 1 and on[3] == off[3] and len(on[3]) > 0)
                    if name != "fast" or b"i8mm" in subprocess.run(
                            runner + [binary, "--kernel", "il8mmla", "-m", m, "-n", "1"],
                            capture_output=True).stderr:
                        continue
                    # batched decode as batch_test.py does it: sequence s starts at prompt token s
                    base = runner + [binary, "-m", m, "--kernel", "il8mmla", "-t", "2"]
                    q = subprocess.run(base + ["-p", PROMPTS[0], "-n", "1", "--print-tokens"],
                                       stdin=subprocess.DEVNULL, capture_output=True, timeout=3600)
                    ptok = [ln.split(b":", 1)[1].strip().decode() for ln in q.stderr.split(b"\n")
                            if ln.startswith(b"PROMPT_TOKENS:")][0].split(",")
                    p = subprocess.run(base + ["-p", PROMPTS[0], "-n", "6", "--batch", "3"],
                                       stdin=subprocess.DEVNULL, capture_output=True, timeout=3600)
                    got = [ln.split(b":", 1)[1].strip() for ln in p.stderr.split(b"\n") if ln.startswith(b"GEN_TOKENS:")]
                    if p.returncode != 0 and b"a Qwen3 Q8_0 model" in p.stderr:
                        print("SKIP  %s %s --batch: Q4_K matrices (--batch runs Q8_0 models only)" % (f, name))
                        continue
                    single = []
                    for sq in range(3):
                        q = subprocess.run(base + ["--tokens", ",".join(ptok[sq:]), "-n", "6", "--print-tokens"],
                                           stdin=subprocess.DEVNULL, capture_output=True, timeout=3600)
                        g1 = [ln.split(b":", 1)[1].strip() for ln in q.stderr.split(b"\n")
                              if ln.startswith(b"GEN_TOKENS:")]
                        single.append(g1[0] if g1 else None)
                    check("%s %s il8mmla --batch 3: each sequence as its single run" % (f, name),
                          p.returncode == 0 and len(got) == 3 and all(
                              s1 is not None and got[i].split(b",")[:len(s1.split(b","))] == s1.split(b",")
                              for i, s1 in enumerate(single)),
                          "batch %r single %r" % (got, single))
            # other known chat templates: the file is accepted and gives what synth-g1 gives
            for f in files.get("template", []):
                for name, binary in bins:
                    g = run(runner, binary, os.path.join(a.dir, f), PROMPTS[0], a.n, 2, [], tmp, "t")
                    r = run(runner, binary, os.path.join(a.dir, "synth-g1.gguf"), PROMPTS[0], a.n, 2, [], tmp, "s")
                    check("%s %s: accepted, the output of synth-g1.gguf" % (f, name),
                          g[0] == 0 and g == r and len(g[3]) > 0, g[2].decode(errors="replace"))
            # SmolLM2- and Granite-shaped files: arch_test.py --synth (tokenizer, template, READY, logits
            # against scripts/arch_ref.py, two slots against single runs)
            for f in files.get("arch", []):
                p = subprocess.run([sys.executable, os.path.join(HERE, "arch_test.py"), "--synth", "--gguf",
                                    os.path.join(a.dir, f), "--run", a.run] + [x for b in a.bin for x in ("--bin", b)],
                                   capture_output=True, timeout=3600)
                out = p.stdout.decode(errors="replace")
                for line in out.splitlines():
                    if line.startswith("SKIP"):
                        print(line)
                check("%s: arch_test.py --synth (%d checks)" % (f, out.count("PASS  ")),
                      p.returncode == 0, out + p.stderr.decode(errors="replace"))
            for f, line in sorted(dict(files["bad"], **files.get("bad_arch", {})).items()):
                for name, binary in bins:
                    p = subprocess.run(runner + [binary, "-m", os.path.join(a.dir, f), "-p", "hello", "-n", "2"],
                                       stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
                    check("%s %s: exit 2, %r" % (f, name, line),
                          p.returncode == 2 and p.stdout == b"" and p.stderr == line.encode() + b"\n",
                          "rc %d stderr %r" % (p.returncode, p.stderr))
        if a.real:
            exp = a.real_asmbin
            if exp:
                ref = os.path.join(tmp, "tok.asmbin")
                gguf_to_asmbin.convert(gguf_to_asmbin.GGUF(a.real), ref)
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
            for name, k, prompt, g in pair(a.real, ["What is the capital of France?", PROMPTS[2]], (2,),
                                           [["--kernel", "il16sdot"]], 12):
                if exp:
                    binary = dict(bins)[name]
                    e = run(runner, binary, exp, prompt, 12, 2, k, tmp, "e")
                    ids = [x[2].split(b"PROMPT_TOKENS:")[1].split(b"\n")[0] for x in (g, e)]   # (on stderr)
                    same_p = ids[0] == ids[1]
                    check("%s %r: prompt token ids equal the export's" % (name, prompt[:24]), same_p)
                    print("INFO  %s %r: generated text and ids %s the export's; logits %s"
                          % (name, prompt[:24], "equal" if g[1:3] == e[1:3] else "differ from",
                             "equal" if g[3] == e[3] else "differ (other quantized weights)"))
    print("gguf_test: %d failure(s)" % len(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

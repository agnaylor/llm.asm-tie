#!/usr/bin/env python3
"""test_tie.py -- scripts/tie check on the generated GGUF files of
aarch64/tests/gen_gguf.py, and the engine on the files it rewrites.

  scripts/test_tie.py --dir build/gguf --bin build/asm-llm [--run "qemu-aarch64 -cpu max"]

Checks:
  - the stock-shaped files pass, with their known template named;
  - files the engine refuses are refused here too, each with its reason
    (architecture, version, template, special-token ids, K-type rows);
  - a Q4_0 tensor is refused with the requantize advice;
  - a template that is not known but renders as a known one in every test
    case is replaced by the known text (--write), and the engine loads the
    rewritten file and gives the original file's output byte for byte
    (stdout and logits): only the header changed;
  - a template that renders differently is refused, and accepted with
    --template-as qwen3, the replacement recorded as approved;
  - the rewritten file's tensor data is the original's, byte for byte;
  - the bare-metal limit (4 GiB) is reported with --raw (a sparse file).
A real grown vocabulary with an added token is the fine-tune test of
docs/build-your-own.md.
Needs jinja2 for the template cases (SKIP without it).
"""
import argparse
import hashlib
import importlib.machinery
import importlib.util
import os
import shlex
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_loader("tie", importlib.machinery.SourceFileLoader("tie", os.path.join(HERE, "tie")))
tie = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tie)

FAILS = []


def ok(cond, what):
    print("%s %s" % ("PASS" if cond else "FAIL", what))
    if not cond:
        FAILS.append(what)


def refused(path, needle, **kw):
    try:
        tie.check(path, **kw)
    except tie.Refused as e:
        return needle in str(e), str(e)
    return False, "not refused"


def with_type(src, dst, tensor, newtype):
    """A copy whose tensor table gives one tensor another type code (header
    only: enough for the check, which reads no tensor data)."""
    g = tie.GGUFHeader(src)
    data = bytearray(open(src, "rb").read())
    pos = g.ti_start
    for _ in range(len(g.tensors)):
        n = struct.unpack_from("<Q", data, pos)[0]
        name = bytes(data[pos + 8:pos + 8 + n]).decode()
        pos += 8 + n
        nd = struct.unpack_from("<I", data, pos)[0]
        pos += 4 + 8 * nd
        if name == tensor:
            struct.pack_into("<I", data, pos, newtype)
        pos += 4 + 8
    open(dst, "wb").write(data)


def run(cmd, args):
    r = subprocess.run(cmd + args, capture_output=True)
    return r.returncode, r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    eng = shlex.split(a.run) + [a.bin]
    d = a.dir
    g1 = os.path.join(d, "synth-g1.gguf")
    for f, known in (("synth-g1", "qwen3_chat_template.jinja"), ("synth-ta", "qwen3_chat_template_unsloth_a.jinja"),
                     ("synth-tb", "qwen3_chat_template_unsloth_b.jinja"), ("synth-tc", "qwen3_chat_template_hf.jinja"),
                     ("synth-g4-mix", "qwen3_chat_template.jinja"), ("synth-q1", "qwen35_chat_template.jinja")):
        r, _ = tie.check(os.path.join(d, f + ".gguf"))
        ok(r["template"].get("known_as") == known and r["template"]["action"] == "kept", "%s passes, template %s" % (f, known))
    for f, needle in (("bad-arch", "general.architecture is 'gemma'"), ("bad-version", "GGUF version 2"),
                      ("bad-specials", "token 872 must be 'user'"), ("bad-q4k", "rows of 64 weights"),
                      ("bad-nokey", "no qwen3.block_count")):
        good, msg = refused(os.path.join(d, f + ".gguf"), needle)
        ok(good, "%s refused: %s" % (f, msg.strip().splitlines()[0][:100]))

    t = tempfile.mkdtemp(prefix="test-tie.")
    q40 = os.path.join(t, "q40.gguf")
    with_type(g1, q40, "blk.0.ffn_up.weight", 2)
    good, msg = refused(q40, "llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M")
    ok(good, "a Q4_0 tensor is refused with the requantize advice")
    iq = os.path.join(t, "iq.gguf")
    with_type(g1, iq, "blk.0.ffn_up.weight", 23)
    good, msg = refused(iq, "has type IQ4_XS, which is not supported")
    ok(good, "an IQ4_XS tensor is refused, naming the tensor")

    big = os.path.join(t, "big.gguf")
    with open(big, "wb") as o, open(g1, "rb") as i:
        o.write(i.read())
        o.truncate(tie.FAT32_MAX + 4096)
    good, msg = refused(big, "FAT32 volume holds no file of 4 GiB", for_raw=True)
    ok(good, "a file of 4 GiB or more is refused for the bare-metal image")
    try:
        tie.check(big)
        ok(True, "... and accepted for the containers")
    except tie.Refused as e:
        ok(False, "... and accepted for the containers: %s" % e)
    os.unlink(big)

    g = tie.GGUFHeader(g1)
    tpl = g.kv["tokenizer.chat_template"]
    try:
        import jinja2  # noqa: F401
        have_jinja = True
    except ImportError:
        have_jinja = False
        print("SKIP template cases: no jinja2")
    rc0, out0 = run(eng, ["-m", g1, "--raw", "-p", "Hello there", "-n", "6", "-t", "1", "--exact",
                          "--dump-logits", os.path.join(t, "l0")])
    ok(rc0 == 0, "engine on synth-g1")
    if have_jinja:
        # the same template with a comment and other whitespace control: renders the same
        eq = tpl.replace(b"{%- for message in messages %}", b"{#- equivalent -#}\n{%- for message in messages %}", 1)
        assert eq != tpl
        f_eq = os.path.join(t, "eq.gguf")
        g.write_with(f_eq, "tokenizer.chat_template", eq)
        rc, _ = run(eng, ["-m", f_eq, "-p", "Hi", "-n", "1", "-t", "1"])
        ok(rc == 2, "the engine refuses the equivalent-but-unknown template (exit %d)" % rc)
        r, (gg, fixed) = tie.check(f_eq)
        ok(r["template"]["action"] == "replaced-equivalent" and fixed is not None and r["template"]["renderings"] == 78,
           "tie check finds it renders as %s in %s cases" % (r["template"].get("known_as"), r["template"].get("renderings")))
        f_fix = os.path.join(t, "fixed.gguf")
        gg.write_with(f_fix, "tokenizer.chat_template", fixed)
        r2, _ = tie.check(f_fix)
        ok(r2["template"]["action"] == "kept", "the rewritten file carries the known template")
        h1, h2 = tie.GGUFHeader(g1), tie.GGUFHeader(f_fix)
        same = all(h1.tensors[n][1:] == h2.tensors[n][1:] for n in h1.tensors)
        b1 = open(g1, "rb").read()[h1.data:]
        b2 = open(f_fix, "rb").read()[h2.data:]
        ok(same and b1 == b2, "tensor table and tensor data unchanged by the rewrite")
        rc1, out1 = run(eng, ["-m", f_fix, "--raw", "-p", "Hello there", "-n", "6", "-t", "1", "--exact",
                              "--dump-logits", os.path.join(t, "l1")])
        ok(rc1 == 0 and out1 == out0 and open(os.path.join(t, "l0"), "rb").read() == open(os.path.join(t, "l1"), "rb").read(),
           "the engine gives the original file's stdout and logits on the rewritten file")
        # a template that renders otherwise
        other = tpl.replace(b"<|im_start|>assistant\\n", b"<|im_start|>bot\\n")
        assert other != tpl
        f_ot = os.path.join(t, "other.gguf")
        g.write_with(f_ot, "tokenizer.chat_template", other)
        good, msg = refused(f_ot, "--template-as qwen3")
        ok(good, "a template that renders otherwise is refused, pointing at --template-as")
        r3, (_, fixed3) = tie.check(f_ot, template_as="qwen3")
        ok(r3["template"]["action"] == "replaced-approved" and fixed3 is not None and r3["template"]["first_difference"],
           "--template-as qwen3 replaces it, recorded as approved with the first difference")
        good, msg = refused(f_ot, "does not fit", template_as="qwen35")
        ok(good, "--template-as of another family is refused")

    print()
    print("%d failed" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

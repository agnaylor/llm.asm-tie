#!/usr/bin/env python3
"""Fuzzing the schema compiler and matcher (aarch64/jgram.s, shared/jgram.asm)
against the reference (scripts/jgram_ref.py), with time and memory limits:

  * adversarial schemas: every limit of docs/STRUCTURED.md at, just below
    and just past its value, and the shapes that cost the most work (empty
    groups repeated inside each other, deep groups, $ref chains, the widest
    pattern states, the largest enums and objects, the largest schemas);
  * random schemas of the supported subset, and byte mutations of them;
  * each schema is compiled by each binary and by the reference: the same
    answer (accepted, or the same message), every compile under --compile-ms;
    a binary that hangs or dies is a failure (it is restarted);
  * for accepted schemas, random walks where every mask equals the
    reference's (the synthetic vocabulary of test_jgram.py);
  * with --vocab-from, the mask time of the costliest states on that
    vocabulary, each under --mask-ms;
  * the binary's peak memory (local binaries) stays under --rss-mb.

Usage: fuzz_jgram.py --bin BIN [--bin BIN2 --run RUNNER ...] [--seed S]
       [--random N] [--walks N] [--vocab-from model.gguf]
"""

import argparse
import json
import os
import random
import select
import signal
import struct
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jgram_ref as R  # noqa: E402
import test_jgram as T  # noqa: E402


class Hang(Exception):
    pass


class FBin(T.Bin):
    """a test binary with a deadline on every answer; restarted after a hang
    or a crash"""

    def __init__(self, cmd, voc, extra, timeout):
        self.cmd0, self.voc, self.extra, self.timeout = cmd, voc, extra, timeout
        self.restarts = 0
        self.start()

    def start(self):
        T.Bin.__init__(self, self.cmd0)
        if self.vocab(self.voc, self.extra) != 0:
            raise RuntimeError("vocab refused")

    def req(self, op, payload=b"", timeout=None):
        self.p.stdin.write(op + struct.pack("<I", len(payload)) + payload)
        self.p.stdin.flush()
        r, _, _ = select.select([self.p.stdout], [], [], timeout or self.timeout)
        if not r:
            self.restart()
            raise Hang("no answer in %.0f s" % (timeout or self.timeout))
        hdr = self.p.stdout.read(4)
        if len(hdr) < 4:
            rc = self.p.wait()
            self.restart()
            raise Hang("died (status %s)" % rc)
        n = struct.unpack("<I", hdr)[0]
        return self.p.stdout.read(n)

    def restart(self):
        try:
            self.p.kill()
        except OSError:
            pass
        self.p.wait()
        self.restarts += 1
        self.start()

    def peak_kb(self):
        try:
            with open("/proc/%d/status" % self.p.pid) as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1])
        except OSError:
            pass
        return None


def vocab_from(path):
    """the token bytes of a .gguf file, or of an .asmbin file as the engine
    reads them (its tokenizer blob; scripts/export_weights.py)"""
    if path.endswith(".gguf"):
        return T.vocab_from_model(path)
    with open(path, "rb") as f:
        hdr = f.read(128)
        n, = struct.unpack_from("<I", hdr, 32)
        eos1, eos2 = struct.unpack_from("<II", hdr, 48)
        off_tok, = struct.unpack_from("<Q", hdr, 64)
        f.seek(off_tok)
        o_offs, o_bytes = struct.unpack("<QQQQ", f.read(32))[1:3]
        f.seek(off_tok + o_offs)
        offs = struct.unpack("<%dI" % (n + 1), f.read(4 * (n + 1)))
        f.seek(off_tok + o_bytes)
        blob = f.read(offs[n])
    toks = [blob[offs[i]:offs[i + 1]] for i in range(n)]
    return R.Vocab(toks, n, eos1, eos2, [eos1] * 4), [eos1] * 4


def ref_compile(src, limit_s):
    """the reference's answer, under a deadline (a hang is a failure too)"""
    def alarm(*_):
        raise Hang("reference: no answer in %.0f s" % limit_s)
    old = signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, limit_s)
    try:
        root = R.compile_schema(2, src)
        return None, root
    except R.SchemaError as e:
        return str(e), None
    except RecursionError:
        return "RecursionError", None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


# ---------------------------------------------------------------------------
# adversarial schemas: (name, schema text, the text written before the mask
# is timed, or None)
# ---------------------------------------------------------------------------
def js(o):
    return json.dumps(o, separators=(",", ":")).encode()


def s_pat(p, **kw):
    d = {"type": "string", "pattern": p}
    d.update(kw)
    return js(d)


def nest_rep(depth, inner, n=1000):
    s = inner
    for _ in range(depth):
        s = "(?:%s){%d}" % (s, n)
    return s


def refchain(ndef, wrap, last="{}"):
    """definitions d0 -> d1 -> ...: each wraps a reference to the next"""
    parts = []
    for i in range(ndef):
        inner = '{"$ref":"#/$defs/%d"}' % (i + 1) if i + 1 < ndef else last
        parts.append('"%d":%s' % (i, wrap % inner))
    return ('{"$defs":{%s},"$ref":"#/$defs/0"}' % ",".join(parts)).encode()


def nest_items(n, last='{"type":"string"}'):
    """n schemas inside each other (items), across $ref every 10"""
    per = 10
    ndef = (n + per - 1) // per
    parts = []
    left = n
    for i in range(ndef):
        k = min(per, left)
        left -= k
        inner = '{"$ref":"#/$defs/%d"}' % (i + 1) if i + 1 < ndef else last
        s = inner
        for _ in range(k - (1 if i + 1 < ndef else 0)):
            s = '{"items":%s}' % s
        parts.append('"%d":%s' % (i, s))
    return ('{"$defs":{%s},"$ref":"#/$defs/0"}' % ",".join(parts)).encode()


def adversarial():
    out = []
    a = out.append
    # empty groups repeated inside each other
    for inner in ("(?:)", "()", "(|)", "(()|(?:))", "(?:(?:){0})"):
        for d in (1, 2, 3, 4, 6, 10):
            a(("emptyrep %s x%d" % (inner, d), s_pat(nest_rep(d, inner)), None))
    a(("emptyrep then char", s_pat(nest_rep(5, "(?:)") + "a{3}"), b'"aa'))
    a(("emptyrep around char", s_pat(nest_rep(3, "(?:a{0})")), None))
    a(("emptyrep mixed", s_pat("(?:(?:){1000}a){20}"), None))
    a(("rep 1000 one position", s_pat("a{1000}"), None))
    a(("rep 64", s_pat("^a{62}$"), b'"aaaa'))
    a(("rep nested positions", s_pat("(?:(?:ab){8}){4}"), None))
    # groups inside groups
    for n in (31, 32, 33, 100, 1000, 8000):
        a(("groups %d" % n, s_pat("(" * n + "a" + ")" * n), None))
        a(("ncgroups %d" % n, s_pat("(?:" * n + "a" + ")" * n), None))
    # the widest pattern states: every position live after any character
    a(("rx64 alt", s_pat("^(?:%s)*$" % "|".join(["."] * 62)), b'"ab'))
    a(("rx64 unanchored", s_pat("(?:%s)*" % "|".join(["."] * 60)), b'"ab'))
    a(("rx64 classes", s_pat("^(?:%s)*$" % "|".join(["[ -~]"] * 62)), b'"x'))
    a(("rx64 nonascii", s_pat("^(?:%s)*$" % "|".join(["\\D"] * 62)), "\"é".encode()))
    a(("rx64 in array", js({"type": "array", "items": {"type": "string", "pattern": "^(?:%s)*$"
                                                       % "|".join(["."] * 62)}}), b'["a'))
    # schemas inside schemas
    for n in (60, 63, 64, 65, 66, 200):
        a(("nest items %d" % n, nest_items(n), None))
    for n in (20, 31, 32, 33, 40, 64, 127):
        a(("refchain items %d" % n, refchain(n, '{"items":%s}'), None))
        a(("refchain prop %d" % n, refchain(n, '{"properties":{"p":%s}}'), None))
        a(("refchain anyOf %d" % n, refchain(n, '{"anyOf":[%s,{"type":"null"}]}'), None))
        a(("referr %d" % n, refchain(n, '{"items":%s}', '{"type":"frob"}'), None))
        a(("referr prop %d" % n, refchain(n, '{"properties":{"p":%s}}', '{"type":"frob"}'), None))
    # pattern count
    for n in (63, 64, 65, 100):
        props = {"p%d" % i: ({"type": "string", "pattern": "^a+$"} if i % 2 else {"type": "string", "format": "date"})
                 for i in range(min(n, 64))}
        extra = {"q%d" % i: {"type": "string", "format": "uuid"} for i in range(max(0, n - 64))}
        s = {"type": "object", "properties": props}
        if extra:
            s["properties"]["more"] = {"type": "object", "properties": extra}
            del s["properties"]["p0"]
        a(("patterns %d" % n, js(s), None))
    # anyOf nodes with a branch in recursion
    for n in (63, 64, 65):
        defs = {"a": {"anyOf": [{"type": "object", "properties": {"x%d" % i: {"anyOf": [{"$ref": "#/$defs/a"},
                                                                                       {"type": "null"}]}
                                                                  for i in range(min(n, 64))}},
                                {"type": "null"}]}}
        if n > 64:
            defs["b"] = {"type": "array", "items": {"anyOf": [{"$ref": "#/$defs/a"}, {"type": "string"}]}}
            defs["a"]["anyOf"][0]["properties"]["y"] = {"$ref": "#/$defs/b"}
        a(("defer %d" % n, js({"$defs": defs, "$ref": "#/$defs/a"}), None))
    # the largest enums, objects, schemas
    a(("enum 1024 ints", js({"enum": list(range(1024))}), b""))
    a(("enum 1025", js({"enum": list(range(1025))}), None))
    a(("enum shared prefix", js({"enum": [" " * 9 + "%03d" % i for i in range(880)]}), b'"'))
    a(("enum dup", js({"enum": ["a"] * 1024}), b'"'))
    a(("enum in array", js({"type": "array", "items": {"enum": ["k" * 9 + "%03d" % i for i in range(880)]}}), b"[\n "))
    keys = {"k" * 40 + "%02d" % i: {"type": "string"} for i in range(64)}
    a(("props 64 shared prefix", js({"type": "object", "properties": keys, "required": list(keys)}), b'{"kkkk'))
    a(("props 65", js({"type": "object", "properties": {"p%d" % i: {} for i in range(65)}}), None))
    a(("required 64", js({"type": "object", "properties": {"p%d" % i: {} for i in range(64)},
                          "required": ["p%d" % i for i in range(64)]}), b"{"))
    # largest schemas the size limit lets through
    many = {"type": "object", "properties": {}}
    o = many
    for k in range(40):
        nxt = {"type": "object", "properties": {}}
        for i in range(60):
            o["properties"]["%d" % i] = {"type": "integer", "minimum": -1, "maximum": 1}
        o["properties"]["n"] = nxt
        o = nxt
        if len(js(many)) > 15000:
            break
    a(("max objects", js(many), None))
    arr = js({"enum": [0] * 1024, "description": "x" * 12000})
    a(("max dom nodes", js({"type": "array", "items": {"enum": [[0] * 2]}, "examples": [[0] * 7000]}), None))
    a(("enum 1024 described", arr, None))
    a(("16384 bytes", b'{"type":"string","description":"' + b"x" * 16350 + b'"}', None))
    a(("16385 bytes", b'{"type":"string","description":"' + b"x" * 16351 + b'"}', None))
    # anyOf of reference chains 63 deep
    defs = {"r%d" % i: {"$ref": "#/$defs/r%d" % (i + 1)} for i in range(62)}
    defs["r62"] = {"type": "string"}
    a(("ref chain 63", js({"$defs": defs, "$ref": "#/$defs/r0"}), b'"'))
    defs2 = dict(defs)
    defs2["r62"] = {"$ref": "#/$defs/r63"}
    defs2["r63"] = {"$ref": "#/$defs/r64"}
    defs2["r64"] = {"$ref": "#/$defs/r65"}
    defs2["r65"] = {"type": "string"}
    a(("ref chain 66", js({"$defs": defs2, "$ref": "#/$defs/r0"}), None))
    # numbers
    for b_ in ("1e999", "1e-999", "-0", "999999999999999999", "9999999999999999999", "1E+100",
               "0.0000001", "-1e-7", "123456789012.5"):
        a(("bound %s" % b_, ('{"type":"number","minimum":%s}' % b_).encode(), b""))
        a(("ibound %s" % b_, ('{"type":"integer","maximum":%s}' % b_).encode(), b""))
    a(("draft4 bool bounds", js({"type": "number", "minimum": 1, "exclusiveMinimum": True,
                                 "maximum": 1.000001, "exclusiveMaximum": False}), b""))
    for k in ("minItems", "maxItems", "minLength", "maxLength"):
        for v in ("4294967294", "4294967295", "99999999999", "0"):
            t = "array" if "Items" in k else "string"
            a(("%s %s" % (k, v), ('{"type":"%s","%s":%s}' % (t, k, v)).encode(), None))
    # the JSON written nests 64 levels
    a(("deep output", js({"$defs": {"n": {"type": "array", "items": {"$ref": "#/$defs/n"}}},
                          "$ref": "#/$defs/n"}), b"[" * 63))
    a(("deep output obj", js({"$defs": {"n": {"type": "object", "properties": {"a": {"$ref": "#/$defs/n"}}}},
                              "$ref": "#/$defs/n"}), b'{"a":' * 63))
    return out


# ---------------------------------------------------------------------------
# random schemas
# ---------------------------------------------------------------------------
def rand_pattern(rng, depth=0):
    parts = []
    for _ in range(rng.randint(1, 4)):
        r = rng.random()
        if r < 0.3:
            atom = rng.choice(["a", "b", "x", "-", "0", "\\.", "\\d", "\\w", "\\s", "\\D", ".", "[a-c]", "[^,]",
                               "[0-9_]", "\\\\", "\\n"])
        elif r < 0.5 and depth < 4:
            atom = "(" + ("?:" if rng.random() < 0.5 else "") + rand_pattern(rng, depth + 1) + ")"
        elif r < 0.6:
            atom = rng.choice(["()", "(?:)", "(|)", "(a|)"])
        else:
            atom = rng.choice(["a", "b", "z"])
        q = rng.random()
        if q < 0.15:
            atom += "*"
        elif q < 0.25:
            atom += "+"
        elif q < 0.35:
            atom += "?"
        elif q < 0.5:
            lo = rng.choice([0, 1, 2, 3, 8, 64, 999, 1000])
            atom += rng.choice(["{%d}" % lo, "{%d,}" % lo, "{%d,%d}" % (lo, lo + rng.choice([0, 1, 5, 100]))])
        parts.append(atom)
    s = "".join(parts)
    if rng.random() < 0.2:
        s += "|" + rand_pattern(rng, depth + 1)
    if depth == 0:
        if rng.random() < 0.5:
            s = "^" + s
        if rng.random() < 0.5:
            s += "$"
    return s


def rand_schema(rng, depth, defs):
    r = rng.random()
    if depth > 6 or r < 0.08:
        return rng.choice([{}, {"type": "boolean"}, {"type": "null"}, {"type": "integer"}])
    if r < 0.25:
        props = {}
        for i in range(rng.choice([0, 1, 2, 3, 5, 64, 65]) if rng.random() < 0.1 else rng.randint(0, 4)):
            props[rng.choice(["a", "b", "id", "name", "k%d" % i, "é", "x\"y"])] = rand_schema(rng, depth + 1, defs)
        s = {"type": "object", "properties": props}
        if props and rng.random() < 0.6:
            s["required"] = rng.sample(list(props), rng.randint(0, len(props)))
        if rng.random() < 0.5:
            s["additionalProperties"] = rng.choice([False, False, True])
        return s
    if r < 0.4:
        s = {"type": "array", "items": rand_schema(rng, depth + 1, defs)}
        if rng.random() < 0.3:
            s["minItems"] = rng.choice([0, 1, 2, 4294967294])
        if rng.random() < 0.3:
            s["maxItems"] = rng.choice([0, 1, 3, 4294967294])
        return s
    if r < 0.55:
        s = {"type": "string"}
        if rng.random() < 0.4:
            s["pattern"] = rand_pattern(rng)
        elif rng.random() < 0.3:
            s["format"] = rng.choice(["date", "time", "date-time", "uuid", "email", "ipv4"])
        if rng.random() < 0.3:
            s["maxLength"] = rng.choice([0, 1, 3, 15, 16, 100])
        if rng.random() < 0.2:
            s["minLength"] = rng.choice([0, 1, 2, 20])
        return s
    if r < 0.65:
        s = {"type": rng.choice(["number", "integer"])}
        for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
            if rng.random() < 0.3:
                s[k] = rng.choice([0, -1, 1, 2.5, -0.25, 1e3, 1e-7, 999999999999, True, False])
        return s
    if r < 0.72:
        return {"enum": rng.sample(["x", "yy", "red", "", 1, 12, -3, 2.5, True, False, None, "aé"],
                                   rng.randint(1, 6))}
    if r < 0.8:
        n = rng.randint(1, 4)
        kinds = rng.sample([{"type": "string"}, {"type": "integer"}, {"type": "null"}, {"type": "boolean"},
                            {"type": "array"}, {"type": "object"}], n)
        if rng.random() < 0.3:
            kinds[0] = rand_schema(rng, depth + 1, defs)
        return {rng.choice(["anyOf", "oneOf"]): kinds}
    if r < 0.9 and defs is not None:
        name = "d%d" % rng.randint(0, 5)
        if name not in defs and len(defs) < 6:
            defs[name] = None
            defs[name] = rand_schema(rng, depth + 1, defs)
        if name in defs:
            return {"$ref": "#/$defs/" + name}
        return {"$ref": "#"}
    return {"type": rng.sample(["string", "null", "integer", "boolean", "array", "object"], rng.randint(1, 3))}


def random_schemas(rng, n):
    out = []
    for i in range(n):
        defs = {}
        root = rand_schema(rng, 0, defs)
        if defs and isinstance(root, dict) and "$ref" not in root:
            root = dict(root)
            root["$defs"] = {k: (v if v is not None else {}) for k, v in defs.items()}
        elif defs:
            root = {"$defs": {k: (v if v is not None else {}) for k, v in defs.items()}, "$ref": root["$ref"]}
        src = js(root)
        if rng.random() < 0.15:          # byte mutations
            b = bytearray(src)
            for _ in range(rng.randint(1, 3)):
                p = rng.randrange(len(b) + 1)
                b[p:p] = rng.choice([b"(", b")", b"{1000}", b"[", b"]", b'"', b"\\", b"{", b"}", b",", b"0"])
            src = bytes(b)
        out.append(("random %d" % i, src, None))
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", required=True)
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--random", type=int, default=400, help="random schemas")
    ap.add_argument("--walks", type=int, default=2, help="walks per accepted schema")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--compile-ms", type=float, default=50.0)
    ap.add_argument("--mask-ms", type=float, default=50.0, help="on --vocab-from")
    ap.add_argument("--rss-mb", type=float, default=96.0)
    ap.add_argument("--timeout", type=float, default=10.0, help="an answer of a binary, seconds")
    ap.add_argument("--vocab-from", default="")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    sys.setrecursionlimit(4000)
    voc, extra = T.synth_vocab(random.Random(args.seed))
    bins = []
    for i, b in enumerate(args.bin):
        run = args.run[i] if i < len(args.run) else ""
        bins.append(FBin(run.split() + [b] if run else [b], voc, extra, args.timeout))
    fails = []

    def fail(msg):
        fails.append(msg)
        print("FAIL " + msg, flush=True)

    worst_compile = [0.0, ""]
    cases = adversarial() + random_schemas(rng, args.random)
    accepted = refused = 0
    for name, src, pre in cases:
        want, root = ref_compile(src, 10.0)
        if want == "RecursionError":
            fail("%s: the reference recursed too deeply" % name)
        for b in bins:
            t0 = time.monotonic()
            try:
                got = b.compile(2, src)
            except Hang as e:
                fail("%s: %s: %s" % (name, " ".join(b.cmd0), e))
                continue
            dt = (time.monotonic() - t0) * 1e3
            if dt > worst_compile[0]:
                worst_compile[:] = [dt, name]
            if dt > args.compile_ms:
                fail("%s: compile took %.1f ms" % (name, dt))
            if got != want:
                fail("%s: engine %r, reference %r" % (name, got, want))
        if want is not None:
            refused += 1
            continue
        accepted += 1
        # walks: every mask equals the reference's
        m = R.Matcher(root)
        for w in range(args.walks):
            m.reset()
            for b in bins:
                b.reset()
            text = b""
            for step in range(args.steps):
                wm, wfin = R.mask_brute(m, voc)
                bad = False
                for b in bins:
                    try:
                        ids, fin, _ = b.mask(len(voc.toks))
                    except Hang as e:
                        fail("%s walk: %s" % (name, e))
                        bad = True
                        break
                    if ids != wm or fin != wfin:
                        fail("%s walk %d step %d after %r: mask differs (extra %s, missing %s)" % (
                            name, w, step, text[-30:], sorted(ids - wm)[:8], sorted(wm - ids)[:8]))
                        bad = True
                        break
                if bad:
                    break
                ch = sorted(wm)
                tid = voc.eos[0] if (wfin and rng.random() < 0.3) else rng.choice(ch)
                if tid in voc.eos:
                    break
                R.accept_token(m, voc, tid)
                for b in bins:
                    b.accept(tid)
                text += voc.toks[tid]
    print("     %d schemas: %d accepted, %d refused; slowest compile %.2f ms (%s)"
          % (len(cases), accepted, refused, worst_compile[0], worst_compile[1]))

    # mask time on a real vocabulary
    if args.vocab_from:
        rv, rextra = vocab_from(args.vocab_from)
        for b in bins:
            b.voc, b.extra = rv, rextra
            b.restart()
        worst = [0.0, ""]
        timed = [(n, s, p) for n, s, p in cases if p is not None]
        timed += [("json_object", None, b'{"a'), ("plain string", b'{"type":"string"}', b'"ab')]
        for name, src, pre in timed:
            for b in bins:
                if src is None:
                    err = b.compile(1, b"")
                else:
                    err = b.compile(2, src)
                if err is not None:
                    continue
                b.reset()
                b.feed(pre)
                try:                      # the best of 3 rounds of 3 (a busy host)
                    ms = min(struct.unpack("<Q", b.req(b"T", struct.pack("<I", 3), timeout=60))[0]
                             for _ in range(3)) / 3 / 1e6
                except Hang as e:
                    fail("%s mask: %s" % (name, e))
                    continue
                print("     mask %-28s %8.3f ms" % (name, ms))
                if ms > worst[0]:
                    worst[:] = [ms, name]
                if ms > args.mask_ms:
                    fail("%s: mask took %.1f ms" % (name, ms))
        print("ok   mask on %s: slowest %.3f ms (%s)" % (os.path.basename(args.vocab_from), worst[0], worst[1]))

    for b in bins:
        kb = b.peak_kb()
        if kb is not None:
            print("ok   %s: peak memory %.1f MiB, %d restarts" % (b.cmd0[-1], kb / 1024, b.restarts))
            if kb / 1024 > args.rss_mb:
                fail("%s: peak memory %.1f MiB" % (b.cmd0[-1], kb / 1024))
        b.close()
    print("%d failures" % len(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

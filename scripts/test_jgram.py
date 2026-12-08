#!/usr/bin/env python3
"""The engine's grammar code (aarch64/jgram.s, shared/jgram.asm) against the
reference model (scripts/jgram_ref.py), through the test binaries
(aarch64/tests/jgram_test.s, 01-qwen3-inference/test_jgram.asm):

  * every schema of the corpus compiles, or is refused with the reference's
    message, in each binary;
  * texts are accepted up to the same byte;
  * random walks: at each step the token mask of each binary equals the
    reference's (every eligible token tried byte by byte), a random allowed
    token is taken, until the value is complete; the text then parses as
    JSON and satisfies the schema (a validator of its own, Python's re for
    the patterns);
  * with more than one binary (x86 and ARM), their answers are the same bytes.

Usage: test_jgram.py --bin BIN [--bin BIN2 ...] [--run "qemu-aarch64"] ...
       [--walks N] [--seed S]
       test_jgram.py --bin BIN --vocab-from model.gguf --bench N
         (mask times on that vocabulary, N repeats per step)
"""

import argparse
import json
import os
import random
import re
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jgram_ref as R  # noqa: E402


class Bin:
    def __init__(self, cmd):
        self.cmd = cmd
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def req(self, op, payload=b""):
        self.p.stdin.write(op + struct.pack("<I", len(payload)) + payload)
        self.p.stdin.flush()
        hdr = self.p.stdout.read(4)
        if len(hdr) < 4:
            raise RuntimeError("%s died (op %r)" % (" ".join(self.cmd), op))
        n = struct.unpack("<I", hdr)[0]
        return self.p.stdout.read(n)

    def close(self):
        try:
            self.p.stdin.write(b"Q" + struct.pack("<I", 0))
            self.p.stdin.flush()
        except BrokenPipeError:
            pass
        self.p.wait(timeout=30)

    def vocab(self, voc, extra):
        b = struct.pack("<IIII", len(voc.toks), voc.sample_n, voc.eos[0], voc.eos[1])
        b += struct.pack("<4I", *extra)
        b += b"".join(struct.pack("<H", len(t)) + t for t in voc.toks)
        return struct.unpack("<I", self.req(b"V", b))[0]

    def compile(self, kind, src):
        r = self.req(b"C", struct.pack("<I", kind) + src)
        st = struct.unpack("<I", r[:4])[0]
        return None if st == 0 else r[4:].decode("latin1")

    def feed(self, data):
        return struct.unpack("<III", self.req(b"F", data))

    def reset(self):
        self.req(b"R")

    def mask(self, nvoc):
        r = self.req(b"M")
        fin = struct.unpack("<I", r[:4])[0]
        bits = int.from_bytes(r[4:], "little")
        ids = set()
        i = 0
        while bits:
            if bits & 1:
                ids.add(i)
            bits >>= 1
            i += 1
        return ids, fin, r

    def check(self, tid):
        return struct.unpack("<I", self.req(b"K", struct.pack("<I", tid)))[0]

    def accept(self, tid):
        return struct.unpack("<I", self.req(b"A", struct.pack("<I", tid)))[0]


# ---------------------------------------------------------------------------
# vocabularies
# ---------------------------------------------------------------------------
def synth_vocab(rng):
    toks = [bytes([i]) for i in range(256)]
    toks += [s.encode() for s in [
        '{"', '":', '": ', '",', '", "', '"}', '"},', '},', '}', ']', '],', '[', '[{', ' {', ' [',
        '{\n', '\n', '\n  ', '  ', '    ', ' "', '":"', '"]', '"],', 'true', 'false', 'null',
        ' true', ' false', ' null', 'tru', 'nul', '0', '00', '10', '123', '1.5', '.5', '-1', '-0',
        '0.', '.0', '99', '2024', '-12-', '12', '01', '1e5', 'e', 'E', '\\n', '\\"', '\\u00',
        '\\u', '\\\\', '\\/', '\\', '","', '":{"', '":[', '":["', ', "', ',\n', ',\n  "',
        '"\n', '}\n', ' }', ' ]', '{}', '[]', '{"a', 'name', '"name', '"name"', 'id', '"id":',
        'total', '"total": ', 'items', ' items', 'value', 'USD', 'EUR', 'Acme', ' Corp', 'Inc.',
        'abc', 'xyz', ' the', 'The', 'Hello', ' world', '@', '.com', 'user', 'é', 'ü', '日本',
        '中', 'été', 'T12', ':00', 'Z', '+05', '-', '+', 'a-b', 'ab"', 'x"}', '\t',
        '\r\n', '"a"', '"b"', '"c"', 'aa', 'bb', '[1', ',2', ']}', '"x":1', '1,', '2]',
        'abcdefghijklmnop', ' the quick brown fox', '-' * 16, '=' * 24, ' ' * 31, 'é' * 17,
        'a' * 18 + '"', 'longer than fifteen',
    ]]
    toks += [b"\xe6\x97", b"\xa5", b"\xc3", b"\xa9", b"\xf0\x9f", b"\x98\x80", b"\xed\xa0\x80",
             b"\xc0\xaf", b"\x7f", b"\x01", b"a\x00b"]
    letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- .,:;!?'\"{}[]\\/@#$%"
    while len(toks) < 1400:
        n = rng.randint(2, 9)
        w = "".join(rng.choice(letters) for _ in range(n))
        toks.append(w.encode())
    toks.append(b"")                      # an empty (unused) entry
    toks.append(b"x" * 300)               # longer than a token may be
    toks += [b"<|fim_x|>", b"<think>", b"</think>", b"<|im_start|>", b"<|endoftext|>", b"<|im_end|>"]
    n = len(toks)
    eos1, eos2 = n - 1, n - 2
    extra = [n - 3, n - 5, n - 4, n - 3]
    return R.Vocab(toks, n, eos1, eos2, extra), extra


def vocab_from_model(path):
    """token bytes of a .gguf file, the engine's way (scripts/gguf_to_asmbin.py)"""
    import gguf_to_asmbin as G
    g = G.GGUF(path)
    tokens = g.kv["tokenizer.ggml.tokens"]
    types = g.kv["tokenizer.ggml.token_type"]
    u2b = {v: k for k, v in G.bytes_to_unicode().items()}
    toks = []
    for t, ty in zip(tokens, types):
        if ty == G.TOK_NORMAL:
            toks.append(bytes(u2b[ch] for ch in t.decode()))
        elif ty == G.TOK_UNUSED:
            toks.append(b"")
        else:
            toks.append(bytes(t))
    ids = {t: i for i, t in enumerate(toks)}
    eos = [ids.get(b"<|im_end|>", len(toks) - 1), ids.get(b"<|endoftext|>", len(toks) - 1)]
    return R.Vocab(toks, len(toks), eos[0], eos[1], [eos[0]] * 4), [eos[0]] * 4


# ---------------------------------------------------------------------------
# schemas
# ---------------------------------------------------------------------------
VALID = [
    {"type": "object", "properties": {"name": {"type": "string"}, "total": {"type": "number"}},
     "required": ["name", "total"], "additionalProperties": False},
    {"type": "object", "properties": {"a": {"type": "integer", "minimum": 3, "maximum": 250},
                                      "b": {"type": "string", "pattern": "^\\d{4}-\\d{2}$"},
                                      "c": {"enum": ["x", "yy", 1, 12, True, None]}},
     "required": ["a", "c"]},
    {"type": "array", "items": {"type": ["string", "null"], "maxLength": 3}, "minItems": 1, "maxItems": 3},
    {"type": "object", "properties": {"id": {"type": "string", "format": "uuid"},
                                      "when": {"type": "string", "format": "date"},
                                      "at": {"type": "string", "format": "date-time"},
                                      "t": {"type": "string", "format": "time"},
                                      "mail": {"type": "string", "format": "email"}},
     "required": ["id", "when"]},
    {"type": "object", "properties": {"price": {"type": "number", "exclusiveMinimum": 0, "maximum": 99.5},
                                      "qty": {"type": "integer", "minimum": -5, "exclusiveMaximum": 7},
                                      "neg": {"type": "number", "maximum": -0.25},
                                      "big": {"type": "integer", "minimum": 1e3}},
     "required": ["price", "qty", "neg"]},
    {"$defs": {"node": {"type": "object", "properties": {
        "v": {"type": "integer"}, "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}},
        "required": ["v", "next"], "additionalProperties": False}}, "$ref": "#/$defs/node"},
    {"definitions": {"item": {"type": "object", "properties": {"sku": {"type": "string", "minLength": 2},
                                                               "n": {"type": "integer"}},
                              "required": ["sku"]}},
     "type": "object", "properties": {"items": {"type": "array", "items": {"$ref": "#/definitions/item"}},
                                      "note": {"type": "string", "maxLength": 5}},
     "required": ["items"]},
    {"type": "object"},
    {},
    {"type": "object", "properties": {}, "additionalProperties": False},
    {"type": "object", "properties": {"meta": {"type": "object"}, "tags": {"type": "array"},
                                      "flag": {"type": "boolean"}, "nothing": {"type": "null"}},
     "required": ["meta", "flag"]},
    {"type": "string", "pattern": "a(b|c)+d"},
    {"type": "string", "pattern": "^[A-Z]{2,3}[^\\s\"]?\\.?$"},
    {"type": "string", "pattern": "^(?:x|yz)*$", "minLength": 1, "maxLength": 6},
    {"type": "object", "properties": {"s": {"type": "string", "maxLength": 20},
                                      "t": {"type": "string", "minLength": 2, "maxLength": 40}},
     "required": ["s", "t"]},
    {"type": "number", "minimum": 0, "maximum": 10},
    {"type": "integer"},
    {"enum": ["red", "green", "blue", "gr"]},
    {"const": "fixed"},
    {"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "boolean"}]},
    {"oneOf": [{"type": "object", "properties": {"k": {"const": 1}}, "required": ["k"]}, {"type": "array"}]},
    {"allOf": [{"type": "object", "properties": {"z": {"type": "string"}}, "required": ["z"]}],
     "description": "one schema"},
    {"type": "object", "properties": {"invoice_number": {"type": "string"}, "date": {"type": "string", "format": "date"},
                                      "vendor": {"type": "object", "properties": {"name": {"type": "string"},
                                                                                 "tax_id": {"type": ["string", "null"]}},
                                                 "required": ["name", "tax_id"], "additionalProperties": False},
                                      "lines": {"type": "array", "items": {
                                          "type": "object", "properties": {"description": {"type": "string"},
                                                                           "quantity": {"type": "number", "minimum": 0},
                                                                           "unit_price": {"type": "number"},
                                                                           "amount": {"type": "number"}},
                                          "required": ["description", "quantity", "unit_price", "amount"],
                                          "additionalProperties": False}, "maxItems": 4},
                                      "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
                                      "total": {"type": "number"}},
     "required": ["invoice_number", "date", "vendor", "lines", "currency", "total"], "additionalProperties": False},
    {"type": "object", "properties": {"opt1": {"type": "string"}, "req": {"type": "integer"}, "opt2": {"type": "boolean"},
                                      "opt3": {"type": "null"}}, "required": ["req"]},
    {"type": "object", "properties": {"esc\\\"aped": {"type": "string"}, "\\u00e9": {"type": "integer"}}},
    # limits: empty groups repeated (no positions), 32 groups deep, the widest
    # pattern states, schemas 41 deep across $ref
    {"type": "string", "pattern": "^(?:(?:(?:(?:){7}){9}){1000}|x)y{2}$"},   # (Python's re: small counts)
    {"type": "string", "pattern": "^" + "(" * 32 + "a|b" + ")" * 32 + "$"},
    {"type": "string", "pattern": "^(?:" + "|".join(["."] * 20 + ["[a-f]"] * 20 + ["\\d"] * 21) + ")*$",
     "maxLength": 12},
    {"type": "string", "pattern": "(?:a|b|\\D|[^x])+z", "maxLength": 9},
    {"$defs": dict(("d%d" % i, {"type": "array", "items": {"$ref": "#/$defs/d%d" % (i + 1)}, "maxItems": 2})
                   for i in range(20)) | {"d20": {"type": "integer"}}, "$ref": "#/$defs/d0"},
]

INVALID = [
    b'{"type": "object", "allOf": [{}]}',
    b'{"not": {}}',
    b'{"type": "strin"}',
    b'{"type": 7}',
    b'{"type": []}',
    b'{"properties": {"a": {"type": "string"}}, "additionalProperties": true}',
    b'{"properties": {"a": {"type": "string"}}, "additionalProperties": {"type": "string"}}',
    b'{"properties": {"a": {"type": "string"}}, "required": ["b"]}',
    b'{"properties": {"a": {"type": "string"}}, "required": "a"}',
    b'{"anyOf": [{"type": "string"}, {"enum": ["x"]}]}',
    b'{"anyOf": []}',
    b'{"anyOf": [{"type": "object"}, {"type": "object", "properties": {"a": {}}}]}',
    b'{"anyOf": [{}], "type": "string"}',
    b'{"type": ["number", "integer"]}',
    b'{"enum": []}',
    b'{"enum": [{"a": 1}]}',
    b'{"const": [1]}',
    b'{"enum": [1], "const": 1}',
    b'{"type": "string", "pattern": "a{2"}',
    b'{"type": "string", "pattern": "(?=x)"}',
    b'{"type": "string", "pattern": "\\\\1"}',
    b'{"type": "string", "pattern": "[z-a]"}',
    b'{"type": "string", "pattern": "a$b"}',
    b'{"type": "string", "pattern": "' + b"a" * 70 + b'"}',
    b'{"type": "string", "pattern": "\\\\n"}',
    b'{"type": "string", "pattern": "\\u00e9"}',
    b'{"type": "string", "pattern": "x", "format": "date"}',
    b'{"type": "string", "format": "hostname"}',
    b'{"type": "string", "minLength": 5, "maxLength": 2}',
    b'{"type": "string", "minLength": -1}',
    b'{"type": "string", "maxLength": 1.5}',
    b'{"type": "array", "minItems": 3, "maxItems": 1}',
    b'{"type": "array", "items": [{"type": "string"}]}',
    b'{"type": "array", "uniqueItems": true}',
    b'{"type": "array", "prefixItems": []}',
    b'{"type": "number", "minimum": "1"}',
    b'{"type": "number", "minimum": 5, "maximum": 4}',
    b'{"type": "integer", "minimum": 1.5, "maximum": 1.9}',
    b'{"type": "number", "multipleOf": 2}',
    b'{"type": "number", "minimum": 1e1000}',
    b'{"type": "number", "minimum": 1234567890123456789}',
    b'{"type": "number", "exclusiveMinimum": "x"}',
    b'{"$ref": "#/$defs/missing"}',
    b'{"$ref": "http://example.com/s.json"}',
    b'{"$ref": 5}',
    b'{"$ref": "#/$defs/a", "type": "object", "$defs": {"a": {}}}',
    b'{"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"}',
    b'{"$defs": 3}',
    b'{"properties": {"a": {"properties": {"b": {"type": "frob"}}}}}',
    b'{"properties": {"a": {"items": {"anyOf": [{"type": "string"}, {"type": "wat"}]}}}}',
    b'true',
    b'[]',
    b'{"type": "object",}',
    b'{"type": "object"} x',
    b'{"type": "\\x"}',
    b'{"a": 01}',
    b'',
    b'{"properties": {"a": {"type": "string"}}, "unevaluatedProperties": false}',
    b'[' * 40 + b']' * 40,
    b'{"properties":' * 20 + b'{}' + b'}' * 20,
    b'{"type": "string", "pattern": "' + b"(" * 33 + b"a" + b")" * 33 + b'"}',
    b'{"type": "string", "pattern": "' + b"(?:" * 3000 + b")" * 3000 + b'"}',
    b'{"$defs": {' + b", ".join(b'"%d": {"items": {"$ref": "#/$defs/%d"}}' % (i, i + 1) for i in range(40))
    + b', "40": {"type": "frob"}}, "$ref": "#/$defs/0"}',
    b'{"$defs": {' + b", ".join(b'"%d": {"items": {"$ref": "#/$defs/%d"}}' % (i, i + 1) for i in range(30))
    + b', "30": {"type": "frob"}}, "$ref": "#/$defs/0"}',
    json.dumps({"type": "object", "properties": dict(
        [("p%d" % i, {"type": "string", "format": "date"}) for i in range(63)]
        + [("n", {"properties": {"a": {"type": "string", "pattern": "^a"}, "b": {"type": "string", "pattern": "^b"}}})])}).encode(),
]


def schema_bytes(s):
    return json.dumps(s).encode() if not isinstance(s, (bytes, bytearray)) else bytes(s)


# ---------------------------------------------------------------------------
# a validator of the supported subset (independent of the matcher)
# ---------------------------------------------------------------------------
FMT_RE = {k.decode(): v.decode() for k, v in R.FORMATS.items()}


def validate(v, s, root):
    if "$ref" in s:
        r = s["$ref"]
        if r == "#":
            return validate(v, root, root)
        kind, name = r[2:].split("/", 1)
        return validate(v, root[kind][name], root)
    if "allOf" in s:
        return validate(v, s["allOf"][0], root)
    for k in ("anyOf", "oneOf"):
        if k in s:
            return any(validate(v, b, root) for b in s[k])
    if "enum" in s:
        return any(v == e and type(v) is type(e) for e in s["enum"])
    if "const" in s:
        return v == s["const"] and type(v) is type(s["const"])
    t = s.get("type")
    if t is None:
        t = "object" if "properties" in s else "array" if "items" in s else None
        if t is None:
            return True
    ts = t if isinstance(t, list) else [t]
    return any(validate_t(v, x, s, root) for x in ts)


def validate_t(v, t, s, root):
    if t == "object":
        if not isinstance(v, dict):
            return False
        props = s.get("properties") or {}
        if not props:
            return s.get("additionalProperties", True) is not False or v == {}
        for k in s.get("required", []):
            if k not in v:
                return False
        order = [k for k in props]
        last = -1
        for k, x in v.items():
            if k not in props:
                return False
            if order.index(k) <= last:
                return False
            last = order.index(k)
            if not validate(x, props[k], root):
                return False
        return True
    if t == "array":
        if not isinstance(v, list):
            return False
        if len(v) < s.get("minItems", 0) or len(v) > s.get("maxItems", 1 << 40):
            return False
        return all(validate(x, s.get("items", {}), root) for x in v)
    if t == "string":
        if not isinstance(v, str):
            return False
        n = len(v)
        if n < s.get("minLength", 0) or n > s.get("maxLength", 1 << 40):
            return False
        p = s.get("pattern")
        if p is None and "format" in s:
            p = FMT_RE[s["format"]]
        if p is not None and not re.search(p, v, re.ASCII):
            return False
        return True
    if t in ("number", "integer"):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        if t == "integer" and not isinstance(v, int):
            return False
        if "minimum" in s and v < s["minimum"]:
            return False
        if "maximum" in s and v > s["maximum"]:
            return False
        if "exclusiveMinimum" in s and v <= s["exclusiveMinimum"]:
            return False
        if "exclusiveMaximum" in s and v >= s["exclusiveMaximum"]:
            return False
        return True
    if t == "boolean":
        return isinstance(v, bool)
    return v is None


# ---------------------------------------------------------------------------
def bench(args, b):
    """mask times on a real vocabulary: the walk of a typical reply, token by
    token (the longest token the grammar allows next)"""
    import time
    t0 = time.monotonic()
    voc, extra = vocab_from_model(args.vocab_from)
    t1 = time.monotonic()
    if b.vocab(voc, extra) != 0:
        print("FAIL vocab")
        return 1
    t2 = time.monotonic()
    print("vocabulary: %d tokens (read %.0f ms), tables %.1f ms" % (len(voc.toks), (t1 - t0) * 1e3, (t2 - t1) * 1e3))
    import test_structured as S
    byid = {}
    for i, t in enumerate(voc.toks):
        if t and i not in voc.eos and not (t.startswith(b"<|") and t.endswith(b"|>")):
            byid.setdefault(t, i)
    maxlen = max(len(t) for t in byid)
    invoice = {"invoice_number": "INV-20931", "date": "2026-03-14", "vendor": "ACME Industrial Supply Co.",
               "customer": "Northwind Traders", "currency": "USD", "line_items": [
                   {"sku": "BR-220", "description": "Ball bearing 22mm", "quantity": 40, "unit_price": 3.1,
                    "amount": 124.0},
                   {"sku": "HX-018", "description": "Hex bolt M8 (box of 100)", "quantity": 3,
                    "unit_price": 18.5, "amount": 55.5}],
               "subtotal": 262.0, "tax": 22.93, "total": 284.93, "paid": False}
    claim = {"policy_number": "HP-4471902", "claimant": {"name": "Maria Gonzalez", "phone": "415-555-0143"},
             "date_of_loss": "2026-01-22", "peril": "water", "estimated_cost": 7850.0, "deductible": 1000,
             "injuries": False, "summary": "A burst pipe under the kitchen sink flooded the kitchen."}
    for name, kind, schema, value in (("invoice", 2, S.INVOICE_SCHEMA, invoice),
                                      ("claim", 2, S.CLAIM_SCHEMA, claim),
                                      ("json_object", 1, None, invoice)):
        src = schema_bytes(schema) if schema else b""
        err = b.compile(kind, src)
        if err:
            print("FAIL %s refused: %s" % (name, err))
            return 1
        b.reset()
        text = json.dumps(value, indent=2).encode()
        pos, times, instr = 0, {False: [], True: []}, False
        while pos < len(text):
            r = b.req(b"T", struct.pack("<I", args.bench))
            ns = struct.unpack("<Q", r)[0] / args.bench
            times[instr].append(ns)
            for n in range(min(maxlen, len(text) - pos), 0, -1):
                tid = byid.get(text[pos:pos + n])
                if tid is not None and b.check(tid):
                    break
            else:
                print("FAIL %s: no token at %r" % (name, text[pos:pos + 20]))
                return 1
            b.accept(tid)
            for c in text[pos:pos + n]:              # in a string after this token?
                if c == 0x22:
                    instr = not instr
            pos += n
        allt = times[False] + times[True]
        print("%-12s %3d tokens: mask %6.1f us mean, %6.1f us max; structure %6.1f us (%d), in strings %6.1f us (%d)"
              % (name, len(allt), sum(allt) / len(allt) / 1e3, max(allt) / 1e3,
                 sum(times[False]) / max(1, len(times[False])) / 1e3, len(times[False]),
                 sum(times[True]) / max(1, len(times[True])) / 1e3, len(times[True])))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", required=True, help="test binary (repeat for each)")
    ap.add_argument("--run", action="append", default=[], help="runner for the matching --bin ('' = none)")
    ap.add_argument("--walks", type=int, default=6, help="random walks per schema")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--vocab-from", default="", help="a .gguf file: its vocabulary instead of the synthetic one")
    ap.add_argument("--bench", type=int, default=0, help="time the mask (N repeats per step) on --vocab-from")
    args = ap.parse_args()
    if args.bench:
        if not args.vocab_from:
            ap.error("--bench needs --vocab-from")
        run = args.run[0] if args.run else ""
        b = Bin(run.split() + [args.bin[0]] if run else [args.bin[0]])
        rc = bench(args, b)
        b.close()
        sys.exit(rc)

    rng = random.Random(args.seed)
    voc, extra = vocab_from_model(args.vocab_from) if args.vocab_from else synth_vocab(rng)
    bins = []
    for i, b in enumerate(args.bin):
        run = args.run[i] if i < len(args.run) else ""
        bins.append(Bin(run.split() + [b] if run else [b]))
    fails = 0

    def fail(msg):
        nonlocal fails
        fails += 1
        print("FAIL " + msg)

    for b in bins:
        if b.vocab(voc, extra) != 0:
            fail("vocab")
    # vocabulary: eligible ids as the reference counts them (the empty mask
    # of a dead grammar would hide nothing: check via a json_object mask)
    # ---- compile errors ----
    nerr = 0
    for src in INVALID:
        try:
            R.compile_schema(2, src)
            want = None
        except R.SchemaError as e:
            want = str(e)
        got = [b.compile(2, src) for b in bins]
        for g in got:
            if g != want:
                fail("schema %r: engine %r, reference %r" % (src[:80], g, want))
        if want is not None:
            nerr += 1
    print("ok   %d refused schemas, messages equal" % nerr)
    big = b'{"type": "string", "description": "' + b"x" * 16400 + b'"}'
    for b in bins:
        if b.compile(2, big) != "schema too large (at most 16384 bytes)":
            fail("schema over 16384 bytes")

    # ---- texts and walks ----
    schemas = [(2, schema_bytes(s), s) for s in VALID] + [(1, b"", {"type": "object"})]
    for kind, src, sobj in schemas:
        try:
            root = R.compile_schema(kind, src)
        except R.SchemaError as e:
            fail("valid schema refused by the reference: %s: %s" % (src[:80], e))
            continue
        for b in bins:
            g = b.compile(kind, src)
            if g is not None:
                fail("schema %r refused: %s" % (src[:80], g))
        m = R.Matcher(root)
        # random walks
        for w in range(args.walks):
            m.reset()
            for b in bins:
                b.reset()
            text = b""
            steps = 0
            raw0 = None
            while steps < args.steps:
                want, wfin = R.mask_brute(m, voc)
                answers = []
                for b in bins:
                    ids, fin, raw = b.mask(len(voc.toks))
                    answers.append(raw)
                    if ids != want or fin != wfin:
                        fail("%s walk %d step %d after %r: mask differs: extra %s missing %s fin %d/%d" % (
                            src[:60], w, steps, text[-40:], sorted(ids - want)[:10], sorted(want - ids)[:10], fin, wfin))
                        steps = args.steps
                        break
                if len(set(answers)) > 1:
                    fail("binaries disagree on a mask")
                if steps >= args.steps:
                    break
                # check: a sample of ids, allowed and not
                for tid in rng.sample(range(len(voc.toks)), 20) + list(want)[:5]:
                    wc = R.check_token(m, voc, tid)
                    for b in bins:
                        if b.check(tid) != wc:
                            fail("check %d after %r" % (tid, text[-30:]))
                # prefer ending once the value can end, half of the time
                ch = sorted(want)
                if wfin and rng.random() < 0.5:
                    tid = voc.eos[0]
                else:
                    tid = rng.choice(ch)
                if tid in voc.eos:
                    break
                R.accept_token(m, voc, tid)
                for b in bins:
                    if b.accept(tid) != 0:
                        fail("accept %d refused" % tid)
                text += voc.toks[tid]
                steps += 1
            if m.done or (m.can_finish() and steps < args.steps):
                try:
                    v = json.loads(text.decode("utf-8"))
                except Exception as e:
                    fail("%s: output does not parse: %r (%s)" % (src[:60], text[:200], e))
                    continue
                if not validate(v, sobj, sobj):
                    fail("%s: output fails the schema: %r" % (src[:60], text[:200]))
        # feeding texts byte by byte: random prefixes of a walk's text
        for b in bins:
            b.reset()
        m.reset()
        for t in [text, text[:-1] + b"x", b" " * 30 + b"{}", b"\xff", b"{\"" + b"a" * 5]:
            m.reset()
            k = m.feed_bytes(t)
            want = (k, int(m.done), int(m.can_finish()))
            for b in bins:
                b.reset()
                got = b.feed(t)
                if got != want:
                    fail("%s feed %r: %s, reference %s" % (src[:50], t[:40], got, want))
        print("ok   %-70s" % src[:70].decode("latin1"))
    for b in bins:
        b.close()
    print("%d failures" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

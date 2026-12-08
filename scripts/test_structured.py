#!/usr/bin/env python3
"""Structured output end to end on a real model (docs/STRUCTURED.md).

  server  the Go front end driving the engine: document field extraction
          (invoices, claims) with response_format json_schema and json_object,
          greedy and sampled, plain and streamed. Every reply must parse and
          satisfy its schema (scripts/test_jgram.py's validator), a stream
          must carry the same text as the plain reply, a refused schema must be
          a 400, and the replies must be the same bytes at every thread count
          given (exact mode). --out writes one sha256 per reply, for comparing
          machines (x86 against ARM).
  perf    the engine alone over the worker protocol: decode time per token
          without a grammar, with one on the greedy path (the argmax checked,
          the mask only on a miss) and with sampling (the full mask every
          token); and the one-time vocabulary tables (first request).

Usage:
  test_structured.py server --engine build/asm-llm --server build/server/server \\
      --model models/qwen3-0.6b-q8_0.asmbin [--threads 1,4] [--out hashes.txt]
  test_structured.py perf --engine build/asm-llm --model M [--threads 4] [--tokens 128]
"""

import argparse
import hashlib
import http.client
import json
import os
import shlex
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "aarch64", "tests"))

INVOICE_DOC = """ACME Industrial Supply Co.
1200 Harbor Blvd, Oakland CA 94607

INVOICE  No. INV-20931            Date: 2026-03-14
Bill to: Northwind Traders, 55 Pine St, Seattle WA

  SKU      Description                 Qty   Unit     Amount
  BR-220   Ball bearing 22mm            40    3.10     124.00
  HX-018   Hex bolt M8 (box of 100)      3   18.50      55.50
  GS-905   Gasket set, nitrile           2   41.25      82.50

  Subtotal                                            262.00
  Sales tax 8.75%                                      22.93
  TOTAL DUE (USD)                                     284.93

Terms: Net 30. Payment received: no."""

CLAIM_DOC = """CLAIM FORM - Homeowner policy HP-4471902
Claimant: Maria Gonzalez, phone 415-555-0143
Date of loss: 2026-01-22. Reported: 2026-01-24.
Description: A burst pipe under the kitchen sink flooded the kitchen and the
hallway. Cabinets and the hardwood floor were damaged. A plumber (Rapid Rooter)
repaired the pipe the same day.
Estimated repair cost: $7,850.00. Deductible: $1,000.
Police report: not applicable. Injuries: none."""

INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string", "maxLength": 20},
        "date": {"type": "string", "format": "date"},
        "vendor": {"type": "string", "maxLength": 60},
        "customer": {"type": "string", "maxLength": 60},
        "currency": {"enum": ["USD", "EUR", "GBP", "other"]},
        "line_items": {
            "type": "array", "maxItems": 10,
            "items": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string", "pattern": "^[A-Z]{2}-[0-9]{3}$"},
                    "description": {"type": "string", "maxLength": 60},
                    "quantity": {"type": "integer", "minimum": 0},
                    "unit_price": {"type": "number", "minimum": 0},
                    "amount": {"type": "number", "minimum": 0},
                },
                "required": ["sku", "quantity", "amount"],
                "additionalProperties": False,
            },
        },
        "subtotal": {"type": "number"},
        "tax": {"type": "number"},
        "total": {"type": "number"},
        "paid": {"type": "boolean"},
    },
    "required": ["invoice_number", "date", "vendor", "currency", "line_items", "total", "paid"],
    "additionalProperties": False,
}

CLAIM_SCHEMA = {
    "$defs": {"money": {"type": "number", "minimum": 0, "maximum": 10000000}},
    "type": "object",
    "properties": {
        "policy_number": {"type": "string", "pattern": "^[A-Z]{2}-[0-9]{7}$"},
        "claimant": {"type": "object", "properties": {
            "name": {"type": "string", "maxLength": 60},
            "phone": {"type": ["string", "null"], "pattern": "^[0-9]{3}-[0-9]{3}-[0-9]{4}$"}},
            "required": ["name", "phone"], "additionalProperties": False},
        "date_of_loss": {"type": "string", "format": "date"},
        "peril": {"enum": ["water", "fire", "theft", "wind", "other"]},
        "estimated_cost": {"$ref": "#/$defs/money"},
        "deductible": {"$ref": "#/$defs/money"},
        "injuries": {"type": "boolean"},
        "summary": {"type": "string", "maxLength": 200},
    },
    "required": ["policy_number", "claimant", "date_of_loss", "peril", "estimated_cost", "injuries"],
    "additionalProperties": False,
}


def rf(name, schema):
    return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}


def msgs(doc, what):
    return [{"role": "system", "content": "You extract fields from documents. Answer with JSON only."},
            {"role": "user", "content": "Extract the %s fields from this document.\n\n%s" % (what, doc)}]


CASES = [
    ("invoice", {"messages": msgs(INVOICE_DOC, "invoice"), "max_tokens": 400,
                 "response_format": rf("invoice", INVOICE_SCHEMA)}, INVOICE_SCHEMA),
    ("claim", {"messages": msgs(CLAIM_DOC, "insurance claim"), "max_tokens": 300,
               "response_format": rf("claim", CLAIM_SCHEMA)}, CLAIM_SCHEMA),
    ("claim, sampled", {"messages": msgs(CLAIM_DOC, "insurance claim"), "max_tokens": 300,
                        "temperature": 0.8, "seed": 42, "response_format": rf("claim", CLAIM_SCHEMA)},
     CLAIM_SCHEMA),
    ("invoice, json_object", {"messages": msgs(INVOICE_DOC, "invoice number, date and total"),
                              "max_tokens": 200, "response_format": {"type": "json_object"}}, None),
]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def post(port, body, timeout=900):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def sse_text(data):
    text, finish = "", None
    for ev in data.decode().split("\n\n"):
        if not ev or ev == "data: [DONE]":
            continue
        j = json.loads(ev[6:])
        for ch in j.get("choices", []):
            text += ch["delta"].get("content", "")
            finish = ch["finish_reason"] or finish
    return text, finish


def start_server(a, threads, port):
    cmd = [a.server, "--listen", "127.0.0.1:%d" % port, "--engine", a.engine, "--model", a.model,
           "--threads", str(threads), "--slots", "1", "-exact"]
    if a.run:
        cmd += ["--engine-run", a.run]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    end = time.time() + 300
    while time.time() < end:
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            c.request("GET", "/readyz")
            if c.getresponse().status == 200:
                return p
        except OSError:
            pass
        time.sleep(0.3)
    p.kill()
    raise RuntimeError("server did not become ready")


def cmd_server(a):
    from test_jgram import validate
    fails = 0
    runs = {}
    for t in [int(x) for x in a.threads.split(",")]:
        port = free_port()
        srv = start_server(a, t, port)
        out = {}
        try:
            for name, body, schema in CASES:
                t0 = time.time()
                st, data = post(port, body)
                dt = time.time() - t0
                if st != 200:
                    print("FAIL t=%d %s: status %d %s" % (t, name, st, data[:300]))
                    fails += 1
                    continue
                j = json.loads(data)
                text = j["choices"][0]["message"]["content"]
                fin = j["choices"][0]["finish_reason"]
                ok, why = True, ""
                try:
                    v = json.loads(text)
                except ValueError as e:
                    ok, why = False, "does not parse: %s" % e
                else:
                    if schema is not None and not validate(v, schema, schema):
                        ok, why = False, "does not satisfy the schema"
                    if schema is None and not isinstance(v, dict):
                        ok, why = False, "not an object"
                if fin != "stop":
                    ok, why = False, "finish_reason %s" % fin
                sb = dict(body, stream=True)
                st2, data2 = post(port, sb)
                stext, sfin = sse_text(data2) if st2 == 200 else (None, None)
                if (stext, sfin) != (text, fin):
                    ok, why = False, why + " stream differs"
                n = j["usage"]["completion_tokens"]
                print("%s t=%d %-22s %3d tokens %5.1fs  %s" % ("ok  " if ok else "FAIL", t, name, n, dt,
                                                               text if ok or len(text) < 400 else text[:400]))
                if not ok:
                    print("     %s" % why)
                fails += not ok
                out[name] = text
            bad = {"messages": [{"role": "user", "content": "x"}],
                   "response_format": rf("x", {"type": "object", "properties": {"a": {"type": "string",
                                                                                        "pattern": "a(?=b)"}}})}
            for stream in (False, True):
                st, data = post(port, dict(bad, stream=stream))
                e = json.loads(data).get("error", {}) if st == 400 else {}
                ok = st == 400 and e.get("code") == "invalid_schema" and e.get("param") == "response_format"
                print("%s t=%d refused schema%s -> %d %s" % ("ok  " if ok else "FAIL", t,
                                                             ", stream" if stream else "", st, e.get("message")))
                fails += not ok
        finally:
            srv.terminate()
            srv.wait()
        runs[t] = out
    ts = sorted(runs)
    for t in ts[1:]:
        ok = runs[t] == runs[ts[0]]
        print("%s replies at %d threads == at %d threads" % ("ok  " if ok else "FAIL", t, ts[0]))
        fails += not ok
    if a.out:
        with open(a.out, "w") as f:
            for name, _, _ in CASES:
                if name in runs[ts[0]]:
                    f.write("%s  %s\n" % (hashlib.sha256(runs[ts[0]][name].encode()).hexdigest(), name))
    print("test_structured: %s" % ("%d failure(s)" % fails if fails else "all passed"))
    return fails


def cmd_perf(a):
    import worker_test as W

    class Cfg:
        pass
    cfg = Cfg()
    cfg.run = shlex.split(a.run)
    cfg.bin = os.path.abspath(a.engine)
    cfg.models = os.path.dirname(os.path.abspath(a.model))
    cfg.threads = a.threads
    cfg.timeout = 1800.0
    cfg.engine_args = shlex.split(a.engine_args)
    model = os.path.basename(a.model)
    w = W.Worker(cfg, model).start()
    segs = W.template_segments(("Extract the invoice fields from this document.\n\n" + INVOICE_DOC).encode())
    schema = json.dumps(INVOICE_SCHEMA, separators=(",", ":")).encode()
    N = a.tokens

    def run(tag, **kw):
        best = None
        for i in range(a.reps):
            r = w.request(segs, max_tokens=N, timeout=1800, **kw)
            assert r["kind"] == "done", r
            per = r["decode_ns"] / max(1, r["n_gen"] - 1) / 1e6
            best = per if best is None else min(best, per)
            if i == 0:
                first = r
        print("  %-34s %4d tokens  %7.3f ms/token (best of %d)" % (tag, first["n_gen"], best, a.reps))
        return best, first

    # the first grammar request builds the vocabulary tables: time it once
    w.request(segs, max_tokens=1, timeout=600)
    t0 = time.monotonic()
    r = w.request(segs, max_tokens=1, grammar=(2, schema), timeout=600)
    t1 = time.monotonic()
    r2 = w.request(segs, max_tokens=1, grammar=(2, schema), timeout=600)
    t2 = time.monotonic()
    print("  one-token requests with a schema: the first %.1f ms (it builds the vocabulary tables), the next %.1f ms"
          % ((t1 - t0) * 1e3, (t2 - t1) * 1e3))
    base, _ = run("no grammar, greedy")
    sbase, _ = run("no grammar, sampled", temp=0.8, top_p=0.95, seed=7)
    g, gr = run("json_schema, greedy", grammar=(2, schema))
    s, sr = run("json_schema, sampled (full mask)", temp=0.8, top_p=0.95, seed=7, grammar=(2, schema))
    o, _ = run("json_object, sampled (full mask)", temp=0.8, top_p=0.95, seed=7, grammar=(1, b""))
    print("  overhead per token: greedy %+.3f ms, sampled %+.3f ms (json_object %+.3f ms)"
          % (g - base, s - sbase, o - sbase))
    w.stop()
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["server", "perf"])
    ap.add_argument("--engine", required=True)
    ap.add_argument("--server")
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", default="", help="runner prefix for the engine, e.g. 'qemu-aarch64 -cpu max'")
    ap.add_argument("--threads", default="1,4")
    ap.add_argument("--out", default="")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--engine-args", default="")
    a = ap.parse_args()
    if a.mode == "server":
        if not a.server:
            ap.error("server needs --server")
        sys.exit(1 if cmd_server(a) else 0)
    a.threads = int(a.threads.split(",")[-1])
    sys.exit(cmd_perf(a))


if __name__ == "__main__":
    main()

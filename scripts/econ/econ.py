#!/usr/bin/env python3
"""econ.py -- replay the fixed workload against a running endpoint and print
requests/s, latency and cost per million requests. Driven by run.sh; see
there for the options. Standard library only (Python 3.8+).
"""
import argparse
import http.client
import json
import os
import platform
import re
import ssl
import sys
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
WORKLOADS = ("decide", "embed", "chat")
QUESTION = "Which queue should handle this ticket?"
DECIDE_SYSTEM = ("You route support tickets for a {desk}. Tickets often contain background details, "
                 "pleasantries and things the sender already tried; route each ticket by what the "
                 "sender is actually asking for.")
SYSTEM = ("You route help desk tickets. Reply with exactly one queue name from this list and "
          "nothing else: {queues}.")


def load_jsonl(name):
    with open(os.path.join(CORPUS, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def manifest():
    out = {}
    with open(os.path.join(CORPUS, "MANIFEST")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            h, n = line.split()
            out[n] = h
    return out


def norm(s):
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split()


def match_queue(text, queues):
    """The queue a chat answer names: the first queue whose words appear, in
    order, at the start of the answer, else anywhere in it; None if none."""
    words = norm(text)
    joined = " " + " ".join(words) + " "
    best = None
    for q in sorted(queues, key=len, reverse=True):
        qn = " " + " ".join(norm(q)) + " "
        if joined.startswith(qn):
            return q
        pos = joined.find(qn)
        if pos >= 0 and (best is None or pos < best[0]):
            best = (pos, q)
    return best[1] if best else None


class Client:
    """One persistent HTTP/1.1 connection per worker thread."""

    def __init__(self, url, token, timeout):
        u = urllib.parse.urlsplit(url)
        self.https = u.scheme == "https"
        self.host = u.hostname
        self.port = u.port or (443 if self.https else 80)
        self.base = u.path.rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if token:
            self.headers["Authorization"] = "Bearer " + token
        self.timeout = timeout
        self.conn = None

    def _connect(self):
        if self.https:
            self.conn = http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout,
                                                    context=ssl.create_default_context())
        else:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def post(self, path, body):
        data = json.dumps(body).encode()
        for attempt in (0, 1):
            if self.conn is None:
                self._connect()
            try:
                self.conn.request("POST", self.base + path, body=data, headers=self.headers)
                r = self.conn.getresponse()
                raw = r.read()
                if r.getheader("Connection", "").lower() == "close":
                    self.conn.close()
                    self.conn = None
                return r.status, raw
            except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
                # a kept-alive connection the server closed; retry once on a new one
                self.conn.close()
                self.conn = None
                if attempt:
                    raise
            except Exception:
                if self.conn:
                    self.conn.close()
                self.conn = None
                raise
        raise RuntimeError("unreachable")


def build_request(a, wl, item):
    """-> (path, body, label or None)"""
    if wl == "decide":
        body = {"messages": [{"role": "system", "content": DECIDE_SYSTEM.format(desk=item["desk"])},
                             {"role": "user", "content": item["text"]}],
                "questions": [{"id": "queue", "prompt": QUESTION, "options": item["queues"]}]}
        if a.model:
            body["model"] = a.model
        return "/v1/decide", body, item["label"]
    if wl == "embed":
        body = {"input": [item["text"]]}
        if a.model:
            body["model"] = a.model
        return "/v1/embeddings", body, None
    body = {"messages": [{"role": "system", "content": SYSTEM.format(queues=", ".join(item["queues"]))},
                         {"role": "user", "content": item["text"]}],
            "temperature": 0, "max_tokens": a.max_tokens}
    if a.model:
        body["model"] = a.model
    if a.extra_body:
        body.update(a.extra_body)
    return "/v1/chat/completions", body, item["label"]


def parse_answer(wl, raw, item):
    """-> (prompt_tokens, completion_tokens, predicted label or None)"""
    d = json.loads(raw)
    u = d.get("usage") or {}
    pt, ct = u.get("prompt_tokens"), u.get("completion_tokens")
    if wl == "decide":
        return pt, 0, d["decisions"][0]["choice"]
    if wl == "embed":
        if not d.get("data") or not d["data"][0].get("embedding"):
            raise ValueError("no embedding in the answer")
        return pt, 0, None
    msg = d["choices"][0]["message"].get("content") or ""
    msg = re.sub(r"(?s)<think>.*?</think>", "", msg)
    return pt, ct, match_queue(msg, item["queues"])


def run_phase(a, wl, items, start_index, count, conc, record):
    lock = threading.Lock()
    nxt = [0]
    results = []

    def worker():
        cl = Client(a.url, a.token, a.timeout)
        while True:
            with lock:
                k = nxt[0]
                if k >= count:
                    return
                nxt[0] += 1
            item = items[(start_index + k) % len(items)]
            path, body, label = build_request(a, wl, item)
            t0 = time.perf_counter()
            res = {"i": start_index + k, "id": item["id"], "ok": False}
            try:
                status, raw = cl.post(path, body)
                res["ms"] = (time.perf_counter() - t0) * 1000.0
                res["status"] = status
                if status == 200:
                    pt, ct, pred = parse_answer(wl, raw, item)
                    res.update(ok=True, prompt_tokens=pt, completion_tokens=ct)
                    if label is not None:
                        res["correct"] = pred == label
                else:
                    res["error"] = raw[:300].decode("utf-8", "replace")
            except Exception as e:  # noqa: BLE001 -- every failure is counted, none stops the run
                res["ms"] = (time.perf_counter() - t0) * 1000.0
                res["error"] = f"{type(e).__name__}: {e}"[:300]
            if record:
                with lock:
                    results.append(res)
                    if a.progress and len(results) % a.progress == 0:
                        print(f"  {wl} c={conc}: {len(results)}/{count}", file=sys.stderr)
            elif not res["ok"] and a.verbose:
                print(f"  warmup error: {res.get('error')}", file=sys.stderr)

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(conc)]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return results, time.perf_counter() - t0


def pct(sorted_vals, p):
    """Nearest-rank percentile."""
    if not sorted_vals:
        return None
    k = max(0, min(len(sorted_vals) - 1, int(-(-p * len(sorted_vals) // 100)) - 1))
    return sorted_vals[k]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(a, wl, conc, results, wall):
    ok = [r for r in results if r["ok"]]
    lat = sorted(r["ms"] for r in ok)
    rps = len(ok) / wall if wall > 0 else 0.0
    s = {"workload": wl, "concurrency": conc, "requests": len(results), "ok": len(ok),
         "errors": len(results) - len(ok), "wall_s": round(wall, 3), "requests_per_s": round(rps, 3),
         "p50_ms": round(pct(lat, 50), 1) if lat else None, "p95_ms": round(pct(lat, 95), 1) if lat else None,
         "mean_prompt_tokens": None, "mean_completion_tokens": None, "accuracy": None,
         "cost_per_million_usd": None, "api_cost_per_million_usd": None}
    mp, mc = mean(r.get("prompt_tokens") for r in ok), mean(r.get("completion_tokens") for r in ok)
    s["mean_prompt_tokens"] = round(mp, 1) if mp is not None else None
    s["mean_completion_tokens"] = round(mc, 1) if mc is not None else None
    graded = [r for r in ok if "correct" in r]
    if graded:
        s["accuracy"] = round(sum(r["correct"] for r in graded) / len(graded), 4)
    if a.price_per_hour is not None and rps > 0:
        s["cost_per_million_usd"] = round(a.price_per_hour / (rps * 3600.0) * 1e6, 4)
    if (a.price_in is not None or a.price_out is not None) and ok and wl != "decide":
        s["api_cost_per_million_usd"] = round((mp or 0) * (a.price_in or 0) + (mc or 0) * (a.price_out or 0), 4)
    errs = {}
    for r in results:
        if not r["ok"]:
            key = f"{r.get('status', '-')}: {r.get('error', '')[:120]}"
            errs[key] = errs.get(key, 0) + 1
    s["error_kinds"] = errs
    return s


def fmt(v, spec="{:.1f}"):
    return "-" if v is None else spec.format(v)


def table(a, rows):
    hdr = ["workload", "conc", "ok/req", "req/s", "p50 ms", "p95 ms", "prompt tok", "accuracy", "$/M req"]
    if a.price_in is not None or a.price_out is not None:
        hdr.append("API $/M req")
    lines = [hdr]
    for s in rows:
        line = [s["workload"], str(s["concurrency"]), f"{s['ok']}/{s['requests']}", fmt(s["requests_per_s"], "{:.2f}"),
                fmt(s["p50_ms"]), fmt(s["p95_ms"]), fmt(s["mean_prompt_tokens"]),
                fmt(s["accuracy"], "{:.1%}"), fmt(s["cost_per_million_usd"], "{:,.2f}")]
        if len(hdr) > 9:
            line.append(fmt(s["api_cost_per_million_usd"], "{:,.2f}"))
        lines.append(line)
    w = [max(len(l[i]) for l in lines) for i in range(len(hdr))]
    out = []
    for n, l in enumerate(lines):
        out.append("  ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(l)))
        if n == 0:
            out.append("  ".join("-" * x for x in w))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(prog="run.sh", description="Replay the fixed workload against a running endpoint.")
    ap.add_argument("--url", default=os.environ.get("TIE_URL", "http://127.0.0.1:8080"),
                    help="base URL, without /v1 (env TIE_URL; default http://127.0.0.1:8080)")
    ap.add_argument("--token-env", default="TIE_TOKEN",
                    help="environment variable holding the bearer token (default TIE_TOKEN; empty: none)")
    ap.add_argument("--workload", default="decide",
                    help="comma-separated: decide, embed, chat (default decide)")
    ap.add_argument("--concurrency", default="1,4", help="comma-separated client counts (default 1,4)")
    ap.add_argument("--requests", type=int, default=200, help="measured requests per workload and concurrency")
    ap.add_argument("--warmup", type=int, default=-1, help="unmeasured requests first (default: 2 x concurrency)")
    ap.add_argument("--price-per-hour", type=float, default=None, help="USD per hour of the machine serving it")
    ap.add_argument("--price-in", type=float, default=None, help="API price, USD per million input tokens")
    ap.add_argument("--price-out", type=float, default=None, help="API price, USD per million output tokens")
    ap.add_argument("--model", default="", help="model field to send (default: none, the server's model)")
    ap.add_argument("--max-tokens", type=int, default=8, help="chat: max_tokens (default 8)")
    ap.add_argument("--extra-body", default="", help="chat: JSON object merged into every request body")
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds per request (default 300)")
    ap.add_argument("--label", default="", help="free text recorded in the JSON (machine, image, price source)")
    ap.add_argument("--json", default="", help="write the JSON report here ('-': stdout, after the table)")
    ap.add_argument("--progress", type=int, default=0, help="print progress every N requests")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    a.token = os.environ.get(a.token_env, "") if a.token_env else ""
    a.extra_body = json.loads(a.extra_body) if a.extra_body else None
    if a.extra_body is not None and not isinstance(a.extra_body, dict):
        ap.error("--extra-body must be a JSON object")
    wls = [w.strip() for w in a.workload.split(",") if w.strip()]
    for w in wls:
        if w not in WORKLOADS:
            ap.error(f"unknown workload {w!r} (decide, embed, chat)")
    concs = [int(c) for c in a.concurrency.split(",") if c.strip()]
    if not concs or min(concs) < 1 or a.requests < 1:
        ap.error("--concurrency and --requests must be positive")

    man = manifest()
    tickets, chunks = load_jsonl("tickets-v1.jsonl"), load_jsonl("chunks-v1.jsonl")
    rows, started = [], time.strftime("%Y-%m-%dT%H:%M:%S%z")
    for wl in wls:
        items = chunks if wl == "embed" else tickets
        for c in concs:
            # every concurrency measures the same items from the start of the
            # corpus, so its accuracy compares; warmup takes items from the end
            w = a.warmup if a.warmup >= 0 else 2 * c
            print(f"{wl}: concurrency {c}, {w} warmup + {a.requests} measured requests", file=sys.stderr)
            if w:
                run_phase(a, wl, items, len(items) - w, w, c, record=False)
            res, wall = run_phase(a, wl, items, 0, a.requests, c, record=True)
            s = summarize(a, wl, c, res, wall)
            rows.append(s)
            for k, n in s["error_kinds"].items():
                print(f"  {n} failed: {k}", file=sys.stderr)

    print()
    print(table(a, rows))
    if a.price_per_hour is not None:
        print(f"\n$/M req = {a.price_per_hour} USD/hour / (req/s x 3600) x 1,000,000, at the measured req/s.")
    if a.price_in is not None or a.price_out is not None:
        print(f"API $/M req = mean tokens x ({a.price_in or 0} in, {a.price_out or 0} out) USD per million tokens.")
    report = {
        "tool": "scripts/econ/run.sh", "corpus": {"version": 1, "sha256": man},
        "url": a.url, "label": a.label, "started": started, "client": platform.platform(),
        "settings": {"requests": a.requests, "warmup": a.warmup, "price_per_hour": a.price_per_hour,
                     "price_in": a.price_in, "price_out": a.price_out, "model": a.model,
                     "max_tokens": a.max_tokens, "extra_body": a.extra_body,
                     "decide_system": DECIDE_SYSTEM, "decide_question": QUESTION},
        "results": rows,
    }
    if a.json == "-":
        print(json.dumps(report, indent=2))
    elif a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print(f"\nJSON: {a.json}")
    return 0 if all(r["errors"] == 0 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
worker_test.py -- tests for asm-llm --worker (framed stdin/stdout protocol,
specified in aarch64/DESIGN.md "Worker mode"). Python 3 stdlib only.

Runs either engine, the A64 port or the x86-64 build (natively, or under
--run "qemu-aarch64 -cpu max" / "qemu-x86_64 -cpu max"), on the synthetic
models of gen_synth_model.py and checks the worker against the binary's own
CLI and --chat REPL (make test-worker-a64, make test-worker-x86):

  ready      READY frame fields
  single     reset + chat segment == single-shot `-p` (greedy and seeded
             sampling, think on/off, ASCII and UTF-8); token segment ==
             `--tokens`; raw text segment == `--raw`; the front end's
             segment template == the chat segment
  session    several requests in one process; reset after other requests
             gives the fresh result; same seed twice -> same tokens
  continue   continue (no reset) == --chat REPL multi-turn, per turn, incl.
             the REPL's automatic KV reset when the context fills up
  limits     max_tokens 0 / 8192 / 8193, context full stop (== CLI -c),
             prompt longer than the context, token id range, empty prompt,
             NUL in chat text
  cancel     CANCEL between tokens, during prefill, while idle; EOF during
             generation; unexpected frame during generation
  errors     non-fatal (unknown type, reserved bits, bad fields) and fatal
             (bad version, oversized, truncated) framing errors
  score      SCORE frames: per-candidate log-probabilities against the CLI's
             --dump-all-logits of the same token sequences (candidates of one
             and of several tokens, groups over one prefix), the number of
             forward passes, repeatability, text candidates, errors, cancel
  logprobs   GENERATE with LOGPROBS (a LOGPROBS frame before every TOKEN: the
             token's log-probability and the top_n ids) and with BIAS, against
             the CLI's logits; their errors
  point      POINT frames (final-norm hidden vectors at marked tokens of a
             prefix + groups): the LM head applied to each vector against
             the CLI's logits for the same token sequence, pass counts,
             repeatability, text segments, errors, cancel
  grammar    GENERATE with GRAMMAR (structured output): the reply parses and
             follows the schema, every token is one scripts/jgram_ref.py
             allows, the LOGPROBS of refused ids are -inf, greedy replies
             equal with and without the mask path, the same at -t 1, a
             refused schema's ERROR 14 message is the reference's, errors
             of the block; --grammar-out writes the ids (x86 vs ARM)
  fuzz       random malformed / truncated / oversized / mutated frames; the
             process must answer with ERROR/DONE frames or exit 0 or 5,
             never die by a signal or hang

Usage:
  worker_test.py --bin build/a64/asm-llm|build/asm-llm --models DIR [--run RUNNER]
                 [--group NAME[,NAME]] [--fuzz-iters N] [--seed N] [-t N]
                 [--score-out FILE] [--point-out FILE]
"""

import array
import math
import argparse
import json
import os
import random
import re
import select
import shlex
import struct
import subprocess
import sys
import tempfile
import time

VERSION = 1
T_GENERATE, T_CANCEL, T_SCORE, T_POINT = 0x01, 0x02, 0x03, 0x04
T_READY, T_TOKEN, T_DONE, T_ERROR, T_SCORED, T_LOGPROBS, T_HIDDEN = 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87
F_RESET, F_THINK, F_SEED, F_LOGPROBS, F_BIAS, F_GRAMMAR = 1, 2, 4, 8, 16, 32
F_UNASSIGNED = 1 << 31                          # a GENERATE flag bit kept unassigned (always ERROR 5)
SEG_TOKENS, SEG_TEXT, SEG_CHAT, SEG_GROUP, SEG_CAND, SEG_MARK = 1, 2, 3, 4, 5, 6
S_EOS, S_MAX, S_CTX, S_CANCEL, S_ERROR, S_SCORED, S_POINTED = 1, 2, 3, 4, 5, 6, 7
D_CTX_RESET, D_KV_DISCARDED = 1, 2
(E_FRAME, E_VERSION, E_TOO_LARGE, E_TYPE, E_FIELD, E_SEGMENT, E_TOKEN,
 E_PROMPT_LEN, E_EMPTY, E_PROTOCOL, E_TRUNCATED) = range(1, 12)
EXIT_WORKER = 5
MAX_PAYLOAD = 1 << 20  # largest frame the engine reads (W_MAX_REQUEST)
# Qwen3 ids (.asmbin v1 / v2). --arch qwen35 replaces VOCAB, EOS and the
# model names and fills MODEL_IDS from the fixtures' models.json: a v3 model
# has its own ids, and its READY frame carries them.
IM_START, IM_END, USER, ASSISTANT, NL, NL2 = 151644, 151645, 872, 77091, 198, 271
THINK_START, THINK_END = 151667, 151668
VOCAB = 151936
EOS = (151645, 151643)
MODEL_IDS = {}   # model file -> ids (v3 fixtures)

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FAIL", msg, flush=True)
    return cond


# ---------------------------------------------------------------- framing --

def frame(ftype, payload=b"", version=VERSION, reserved=0, length=None):
    n = len(payload) if length is None else length
    return struct.pack("<IBBH", n, version, ftype, reserved) + payload


def seg_tokens(ids):
    return struct.pack("<II", SEG_TOKENS, len(ids)) + struct.pack("<%dI" % len(ids), *ids)


def seg_text(b):
    return struct.pack("<II", SEG_TEXT, len(b)) + b


def seg_chat(b):
    return struct.pack("<II", SEG_CHAT, len(b)) + b


def generate_payload(segments, max_tokens=16, temp=0.0, top_p=0.95, seed=None,
                     reset=True, think=False, flags=None, reserved=0, nseg=None, top_n=None, bias=None,
                     grammar=None):
    """top_n: LOGPROBS with that many top ids; bias: [(token id, bias)];
    grammar: (kind, schema bytes), or raw block bytes."""
    if flags is None:
        flags = ((F_RESET if reset else 0) | (F_THINK if think else 0) | (F_SEED if seed is not None else 0) |
                 (F_LOGPROBS if top_n is not None else 0) | (F_BIAS if bias is not None else 0) |
                 (F_GRAMMAR if grammar is not None else 0))
    hdr = struct.pack("<IIffQII", flags, max_tokens, temp, top_p, seed or 0,
                      len(segments) if nseg is None else nseg, reserved or top_n or 0)
    tail = b""
    if bias is not None:
        tail = struct.pack("<I", len(bias)) + b"".join(struct.pack("<If", t, b) for t, b in bias)
    if isinstance(grammar, (bytes, bytearray)):
        tail += grammar
    elif grammar is not None:
        tail += struct.pack("<II", grammar[0], len(grammar[1])) + grammar[1]
    return hdr + b"".join(segments) + tail


def score_payload(prefix, groups, think=False, flags=None, nseg=None, reserved=0):
    """SCORE payload. prefix: segments; groups: [(segments, [candidate segments, ...])]."""
    segs = list(prefix)
    for own, cands in groups:
        segs.append(struct.pack("<II", SEG_GROUP, 0))
        segs += own
        for c in cands:
            segs.append(struct.pack("<II", SEG_CAND, 0))
            segs += c
    if flags is None:
        flags = F_THINK if think else 0
    return struct.pack("<IIQ", flags, len(segs) if nseg is None else nseg, reserved) + b"".join(segs)


def template_segments(text, think=False, model=None):
    """The HTTP front end's single-user-turn template (server/template.go).
    A v3 model: its own ids, and thinking appends "<think>\\n"."""
    i = MODEL_IDS.get(model)
    if i:
        tail = [i["im_end"], i["nl"], i["im_start"], i["assistant"], i["nl"]]
        tail += [i["think_start"], i["nl"]] if think else [i["think_start"], i["nl2"], i["think_end"], i["nl2"]]
        return [seg_tokens([i["im_start"], i["user"], i["nl"]]), seg_text(text), seg_tokens(tail)]
    tail = [IM_END, NL, IM_START, ASSISTANT, NL]
    if not think:
        tail += [THINK_START, NL2, THINK_END, NL2]
    return [seg_tokens([IM_START, USER, NL]), seg_text(text), seg_tokens(tail)]


def point_payload(prefix, groups, flags=0, nseg=None, reserved=0):
    """POINT payload. prefix: segments; groups: [[segments, ...], ...]: a MARK
    follows every element of a group (the hidden vector of its last token)."""
    segs = list(prefix)
    for parts in groups:
        segs.append(struct.pack("<II", SEG_GROUP, 0))
        for part in parts:
            segs += part
            segs.append(struct.pack("<II", SEG_MARK, 0))
    return struct.pack("<IIQ", flags, len(segs) if nseg is None else nseg, reserved) + b"".join(segs)


class Worker:
    def __init__(self, cfg, model, ctx=None, threads=None):
        self.cfg = cfg
        argv = cfg.run + [cfg.bin, "-m", model, "-t", str(threads or cfg.threads)] + cfg.engine_args
        if ctx:
            argv += ["-c", str(ctx)]
        argv.append("--worker")
        self.errf = tempfile.TemporaryFile()
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.errf, cwd=cfg.models)
        self.buf = b""
        self.ready = None

    def send(self, data):
        try:
            self.p.stdin.write(data)
            self.p.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            return False

    def close_stdin(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass

    def _fill(self, deadline):
        fd = self.p.stdout.fileno()
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("worker timed out")
            r, _, _ = select.select([fd], [], [], left)
            if r:
                chunk = os.read(fd, 65536)
                if not chunk:
                    return False
                self.buf += chunk
                return True

    def read_frame(self, timeout=None):
        """-> (type, payload) or None on EOF. Validates the header."""
        deadline = time.monotonic() + (timeout or self.cfg.timeout)
        while len(self.buf) < 8:
            if not self._fill(deadline):
                if self.buf:
                    raise AssertionError("partial frame header at EOF")
                return None
        n, ver, ftype, res = struct.unpack("<IBBH", self.buf[:8])
        if ver != VERSION or res != 0 or ftype not in (T_READY, T_TOKEN, T_DONE, T_ERROR, T_SCORED, T_LOGPROBS,
                                                      T_HIDDEN):
            raise AssertionError("bad frame from worker: %r" % self.buf[:8])
        while len(self.buf) < 8 + n:
            if not self._fill(deadline):
                raise AssertionError("partial frame at EOF")
        payload = self.buf[8:8 + n]
        self.buf = self.buf[8 + n:]
        return ftype, payload

    def start(self):
        f = self.read_frame()
        if f is None or f[0] != T_READY:
            raise AssertionError("no READY frame (got %r)" % (f,))
        if len(f[1]) not in (36, 76):
            raise AssertionError("READY payload of %d bytes" % len(f[1]))
        v = struct.unpack("<9I", f[1][:36])
        self.ready = dict(version=v[0], vocab=v[1], max_seq=v[2], max_prompt=v[3], max_gen=v[4],
                          eos1=v[5], eos2=v[6], threads=v[7], pool=v[8])
        # v3 models: template ids, sampling limit, "<think>\n" flag
        self.ready["ids"] = struct.unpack("<10I", f[1][36:]) if len(f[1]) == 76 else None
        return self

    def result(self, timeout=None, on_token=None):
        """Read frames of one request -> dict(kind='done'|'error'|'eof', ...)."""
        toks, data, scores, raw, lps, hid, tbytes = [], b"", [], b"", [], [], []
        while True:
            f = self.read_frame(timeout)
            if f is None:
                return dict(kind="eof", ids=toks, text=data)
            ftype, p = f
            if ftype == T_SCORED:
                if len(p) != 24:
                    raise AssertionError("SCORED length %d" % len(p))
                scores.append(struct.unpack("<IIIId", p))
                raw += p
            elif ftype == T_HIDDEN:
                if len(p) < 16:
                    raise AssertionError("HIDDEN length %d" % len(p))
                g, m, dim, pos = struct.unpack("<IIII", p[:16])
                if len(p) != 16 + 4 * dim:
                    raise AssertionError("HIDDEN of %d bytes for dim %d" % (len(p), dim))
                hid.append((g, m, pos, p[16:]))
                raw += p
            elif ftype == T_LOGPROBS:
                if len(lps) != len(toks):
                    raise AssertionError("two LOGPROBS frames for one TOKEN")
                lp, n, zero = struct.unpack("<dII", p[:16])
                top, o = [], 16
                for _ in range(n):
                    tid, nb, tlp = struct.unpack("<IId", p[o:o + 16])
                    top.append((tid, tlp, p[o + 16:o + 16 + nb]))
                    o += 16 + nb
                if o != len(p) or zero:
                    raise AssertionError("LOGPROBS frame of %d bytes, parsed %d" % (len(p), o))
                lps.append((lp, top))
                raw += p
            elif ftype == T_TOKEN:
                tid, nb = struct.unpack("<II", p[:8])
                if len(p) != 8 + nb:
                    raise AssertionError("TOKEN length mismatch")
                if lps and len(lps) != len(toks) + 1:
                    raise AssertionError("TOKEN without its LOGPROBS frame")
                toks.append(tid)
                tbytes.append(p[8:])
                data += p[8:]
                if on_token:
                    on_token(len(toks))
            elif ftype == T_DONE:
                if len(p) != 40:
                    raise AssertionError("DONE length %d" % len(p))
                stop, flags, npr, ngen, pre, dec, pos, mseq = struct.unpack("<IIIIQQII", p)
                if ngen != len(toks) + len(scores) + len(hid):
                    raise AssertionError("DONE n_gen %d != %d TOKEN / SCORED / HIDDEN frames"
                                         % (ngen, len(toks) + len(scores) + len(hid)))
                if lps and len(lps) != len(toks):
                    raise AssertionError("%d LOGPROBS frames for %d tokens" % (len(lps), len(toks)))
                return dict(kind="done", ids=toks, text=data, scores=scores, raw=raw, lps=lps, hidden=hid, stop=stop,
                            flags=flags, n_prompt=npr, tok_bytes=tbytes,
                            n_gen=ngen, prefill_ns=pre, decode_ns=dec, pos=pos, max_seq=mseq)
            elif ftype == T_ERROR:
                code, ln = struct.unpack("<II", p[:8])
                if len(p) != 8 + ln:
                    raise AssertionError("ERROR length mismatch")
                return dict(kind="error", code=code, msg=p[8:].decode(), ids=toks, text=data)
            else:
                raise AssertionError("unexpected frame type 0x%x" % ftype)

    def request(self, segments, **kw):
        timeout = kw.pop("timeout", None)
        if not self.send(frame(T_GENERATE, generate_payload(segments, **kw))):
            return dict(kind="eof", ids=[], text=b"")
        return self.result(timeout)

    def score(self, prefix, groups, **kw):
        timeout = kw.pop("timeout", None)
        if not self.send(frame(T_SCORE, score_payload(prefix, groups, **kw))):
            return dict(kind="eof", ids=[], text=b"")
        return self.result(timeout)

    def point(self, prefix, groups, **kw):
        timeout = kw.pop("timeout", None)
        if not self.send(frame(T_POINT, point_payload(prefix, groups, **kw))):
            return dict(kind="eof", ids=[], text=b"")
        return self.result(timeout)

    def wait(self, timeout=None):
        try:
            return self.p.wait(timeout or self.cfg.timeout)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
            raise AssertionError("worker did not exit")

    def stop(self):
        self.close_stdin()
        rc = self.wait()
        self.errf.close()
        return rc


# ------------------------------------------------------------- reference --

GEN_RE = re.compile(rb"^GEN_TOKENS:([0-9,]*)$", re.M)
PROMPT_RE = re.compile(rb"^PROMPT_TOKENS:([0-9,]*)$", re.M)
CTX_RE = re.compile(rb"\) ctx=([0-9]+)/([0-9]+)$", re.M)


def ids_of(m):
    return [int(x) for x in m.split(b",")] if m else []


def cli(cfg, model, args, stdin=b""):
    argv = cfg.run + [cfg.bin, "-m", model, "-t", str(cfg.threads), "--print-tokens"] + cfg.engine_args + args
    p = subprocess.run(argv, input=stdin, capture_output=True, cwd=cfg.models, timeout=cfg.timeout)
    if p.returncode != 0:
        raise AssertionError("CLI %r exited %d: %r" % (args, p.returncode, p.stderr[-300:]))
    return dict(stdout=p.stdout, gens=[ids_of(m) for m in GEN_RE.findall(p.stderr)],
                prompts=[ids_of(m) for m in PROMPT_RE.findall(p.stderr)],
                ctx=[(int(a), int(b)) for a, b in CTX_RE.findall(p.stderr)],
                resets=p.stderr.count(b"[chat] context full"))


def sampling_args(temp, top_p, seed):
    a = []
    if temp:
        a += ["--temp", repr(temp), "--topp", repr(top_p)]
    if seed is not None:
        a += ["--seed", str(seed)]
    return a


# ----------------------------------------------------------------- groups --

S1, S2, S3 = "synth-s1-v2.asmbin", "synth-s2-v1.asmbin", "synth-s3-v2.asmbin"
PROMPTS = [
    b"Hello!",
    b"What is the capital of France?",
    "Объясни, как работает стек вызовов.".encode(),
    "emoji \U0001F600 and CJK 中文, tab\tend".encode(),
]


def g_ready(cfg):
    w = Worker(cfg, S1).start()
    r = w.ready
    check(r["version"] == 1 and r["vocab"] == VOCAB and r["max_seq"] == 512, "ready fields %r" % r)
    check(r["max_prompt"] == 8192 and r["max_gen"] == 8192, "ready limits %r" % r)
    check((r["eos1"], r["eos2"]) == EOS, "ready eos %r" % r)
    i = MODEL_IDS.get(S1)
    want = None if not i else tuple(i[k] for k in ("im_start", "im_end", "think_start", "think_end", "user",
                                                   "assistant", "nl", "nl2", "argmax_limit")) + (1,)
    check(r["ids"] == want, "ready template ids %r, expected %r" % (r["ids"], want))
    check(r["threads"] == r["pool"] == cfg.threads, "ready threads %r" % r)
    check(w.stop() == 0, "clean EOF exit")
    # both fields are the pool size: -t clamped to 64, -t 0 = automatic (>= 1)
    w = Worker(cfg, S1, threads=100).start()
    check(w.ready["threads"] == w.ready["pool"] == 64, "ready threads with -t 100: %r" % w.ready)
    check(w.stop() == 0, "clean EOF exit (-t 100)")
    w = Worker(cfg, S1, threads="0").start()
    check(w.ready["threads"] == w.ready["pool"] >= 1, "ready threads with -t 0: %r" % w.ready)
    check(w.stop() == 0, "clean EOF exit (-t 0)")
    w = Worker(cfg, S1, ctx=100).start()
    check(w.ready["max_seq"] == 100, "ready max_seq with -c 100")
    check(w.stop() == 0, "clean EOF exit (-c)")


def g_single(cfg):
    for model in (S1, S2):
        w = Worker(cfg, model).start()
        for i, text in enumerate(PROMPTS):
            for temp, top_p, seed, think in ((0.0, 0.95, None, False), (0.8, 0.9, 1000 + i, False),
                                             (0.0, 0.95, None, True), (1.3, 1.0, 7, True)):
                n = 24
                ref = cli(cfg, model, ["-p", text.decode(), "-n", str(n)] + sampling_args(temp, top_p, seed)
                          + (["--think"] if think else []))
                kw = dict(max_tokens=n, temp=temp, top_p=top_p, seed=seed if seed is not None else 42,
                          think=think)
                tag = "%s %r t=%s think=%d" % (model, text[:12], temp, think)
                r = w.request([seg_chat(text)], **kw)
                check(r["kind"] == "done", "single chat %s: %r" % (tag, r.get("msg")))
                check(r["ids"] == ref["gens"][0], "single chat ids %s" % tag)
                check(r["text"] + b"\n" == ref["stdout"], "single chat bytes %s" % tag)
                check(r["n_prompt"] == len(ref["prompts"][0]), "single n_prompt %s" % tag)
                exp_stop = S_EOS if len(r["ids"]) < n else S_MAX
                check(r["stop"] == exp_stop, "single stop %s: %d" % (tag, r["stop"]))
                t = w.request(template_segments(text, think, model), **kw)
                check(t.get("ids") == ref["gens"][0] and t.get("n_prompt") == r["n_prompt"],
                      "template segments == chat segment %s" % tag)
                k = w.request([seg_tokens(ref["prompts"][0])], **kw)
                check(k.get("ids") == ref["gens"][0], "token segment == chat segment %s" % tag)
            raw = cli(cfg, model, ["-p", text.decode(), "-n", "12", "--raw"])
            r = w.request([seg_text(text)], max_tokens=12)
            check(r.get("ids") == raw["gens"][0] and r.get("n_prompt") == len(raw["prompts"][0]),
                  "raw text segment == --raw (%s %r)" % (model, text[:12]))
            csv = ",".join(str(x) for x in raw["prompts"][0])
            tk = cli(cfg, model, ["--tokens", csv, "-n", "12"])
            r = w.request([seg_tokens(raw["prompts"][0])], max_tokens=12)
            check(r.get("ids") == tk["gens"][0], "token segment == --tokens (%s)" % model)
        check(w.stop() == 0, "single: clean exit")


def g_session(cfg):
    w = Worker(cfg, S1).start()
    a = w.request([seg_chat(b"Write a short poem about the sea.")], max_tokens=20)
    b = w.request([seg_chat(b"Hello!")], max_tokens=20, reset=False)
    c = w.request([seg_chat(b"Numbers: 1 2 3")], max_tokens=20, temp=0.9, seed=5)
    d = w.request([seg_chat(b"Write a short poem about the sea.")], max_tokens=20)
    check(all(x["kind"] == "done" for x in (a, b, c, d)), "session: all done")
    check(a["ids"] == d["ids"], "session: reset after other requests == fresh")
    e = w.request([seg_chat(b"Numbers: 1 2 3")], max_tokens=20, temp=0.9, seed=5)
    check(c["ids"] == e["ids"], "session: same seed -> same tokens")
    f = w.request([seg_chat(b"Numbers: 1 2 3")], max_tokens=20, temp=0.9, seed=6)
    g = w.request([seg_chat(b"Numbers: 1 2 3")], max_tokens=20, temp=0.9, seed=0)
    h = w.request([seg_chat(b"Numbers: 1 2 3")], max_tokens=20, temp=0.9, seed=1)
    check(g["ids"] == h["ids"], "session: seed 0 behaves as 1 (as --seed)")
    check(f["ids"] != c["ids"] or f["ids"] != g["ids"], "session: different seeds differ")
    check(w.stop() == 0, "session: clean exit")


def g_continue(cfg):
    turns = [b"Hello!", b"What is the capital of France?", "Как дела?".encode(), b"Thanks."]
    cases = [(S1, None, 0.0, 0.95, None, 16), (S1, None, 0.7, 0.9, 99, 16), (S2, None, 0.0, 0.95, None, 40),
             # small context: the REPL resets the KV cache when pos + n + 64 >= max_seq
             (S1, 150, 0.0, 0.95, None, 40), (S1, 150, 0.9, 0.95, 3, 40)]
    for model, ctx, temp, top_p, seed, n in cases:
        tag = "%s ctx=%s t=%s" % (model, ctx, temp)
        args = ["--chat", "-n", str(n)] + sampling_args(temp, top_p, seed) + (["-c", str(ctx)] if ctx else [])
        ref = cli(cfg, model, args, stdin=b"\n".join(turns) + b"\n")
        check(len(ref["gens"]) == len(turns), "REPL turn count %s" % tag)
        w = Worker(cfg, model, ctx=ctx).start()
        resets = 0
        for i, t in enumerate(turns):
            kw = dict(max_tokens=n, temp=temp, top_p=top_p, reset=(i == 0))
            if i == 0:
                kw["seed"] = seed if seed is not None else 42
            r = w.request([seg_chat(t)], **kw)
            check(r["kind"] == "done", "continue %s turn %d" % (tag, i))
            check(r["ids"] == ref["gens"][i], "continue == REPL %s turn %d" % (tag, i))
            check(r["pos"] == ref["ctx"][i][0] and r["max_seq"] == ref["ctx"][i][1],
                  "continue ctx pos %s turn %d: %d vs %r" % (tag, i, r["pos"], ref["ctx"][i]))
            resets += bool(r["flags"] & D_CTX_RESET)
        check(resets == ref["resets"], "continue %s: %d KV resets vs REPL %d" % (tag, resets, ref["resets"]))
        if ctx:
            check(resets > 0, "continue %s: small context exercised the reset" % tag)
        check(w.stop() == 0, "continue: clean exit")


def g_limits(cfg):
    w = Worker(cfg, S1).start()
    r = w.request([seg_chat(b"Hello!")], max_tokens=0)
    ref = cli(cfg, S1, ["-p", "Hello!", "-n", "0"])
    check(r["kind"] == "done" and r["n_gen"] == 0 and r["stop"] == S_MAX and ref["gens"][0] == [],
          "max_tokens 0")
    r = w.request([seg_chat(b"Hello!")], max_tokens=8193)
    check(r["kind"] == "error" and r["code"] == E_FIELD, "max_tokens 8193 rejected")
    r = w.request([seg_tokens([1] * 512)], max_tokens=0)
    check(r["kind"] == "done" and r["n_prompt"] == 512, "prompt == max_seq accepted")
    r = w.request([seg_tokens([1] * 513)], max_tokens=1)
    check(r["kind"] == "error" and r["code"] == E_PROMPT_LEN, "prompt > max_seq rejected")
    r = w.request([seg_tokens([VOCAB - 1, 5])], max_tokens=1)
    check(r["kind"] == "done", "token id vocab-1 accepted")
    for bad in (VOCAB, 0xFFFFFFFF):
        r = w.request([seg_tokens([5, bad])], max_tokens=1)
        check(r["kind"] == "error" and r["code"] == E_TOKEN, "token id %d rejected" % bad)
    r = w.request([seg_text(b"")], max_tokens=1)
    check(r["kind"] == "error" and r["code"] == E_EMPTY, "empty prompt rejected")
    r = w.request([seg_tokens([])], max_tokens=1)
    check(r["kind"] == "error" and r["code"] == E_EMPTY, "empty token list rejected")
    r = w.request([seg_chat(b"a\x00b")], max_tokens=1)
    check(r["kind"] == "error" and r["code"] == E_FIELD, "NUL in chat text rejected")
    r = w.request([seg_text(b"a\x00b")], max_tokens=1)
    check(r["kind"] == "done", "NUL in raw text accepted (encoded as a byte)")
    r = w.request([seg_text(b"x" * 8192)], max_tokens=0)
    check(r["kind"] == "error" and r["code"] == E_PROMPT_LEN, "raw text over max_seq rejected")
    r = w.request([seg_text(b"x" * 8193)], max_tokens=0)
    check(r["kind"] == "error" and r["code"] == E_PROMPT_LEN, "raw text of more bytes than the prompt buffer rejected")
    r = w.request([seg_chat(b"x" * 8177)], max_tokens=0)
    check(r["kind"] == "error" and r["code"] == E_PROMPT_LEN, "chat text over the template reserve rejected")
    r = w.request([seg_tokens([1] * 8000), seg_tokens([1] * 193)], max_tokens=0)
    check(r["kind"] == "error" and r["code"] == E_PROMPT_LEN, "token segments over the prompt buffer")
    for t, p in ((-0.1, 0.9), (float("nan"), 0.9), (101.0, 0.9), (float("inf"), 0.9),
                 (0.5, 0.0), (0.5, 1.01), (0.5, float("nan")), (0.5, -1.0)):
        r = w.request([seg_chat(b"Hi")], max_tokens=1, temp=t, top_p=p)
        check(r["kind"] == "error" and r["code"] == E_FIELD, "temp=%r top_p=%r rejected" % (t, p))
    r = w.request([seg_chat(b"Hi")], max_tokens=4, temp=100.0, top_p=1.0, seed=3)
    check(r["kind"] == "done", "temp 100 / top_p 1 accepted")
    check(w.stop() == 0, "limits: clean exit")

    # context full: decode stops at max_seq, same as the CLI with the same -c
    ctx = 40
    ref = cli(cfg, S1, ["-p", "Hello!", "-n", "200", "-c", str(ctx)])
    w = Worker(cfg, S1, ctx=ctx).start()
    r = w.request([seg_chat(b"Hello!")], max_tokens=200)
    check(r["kind"] == "done" and r["stop"] == S_CTX, "context full stop (%r)" % r.get("stop"))
    check(r["ids"] == ref["gens"][0], "context full == CLI -c %d" % ctx)
    check(r["n_prompt"] + r["n_gen"] == ctx + 1, "context full: prompt + generated == ctx + 1 "
          "(the last token is emitted, not fed)")
    r = w.request([seg_chat(b"Hello!")], max_tokens=200)
    check(r["ids"] == ref["gens"][0], "after context full, reset works")
    check(w.stop() == 0, "context: clean exit")


def g_cancel(cfg):
    w = Worker(cfg, S3).start()
    fresh = w.request([seg_chat(b"Hello!")], max_tokens=10)
    # between tokens: cancel after the first TOKEN frame
    w.send(frame(T_GENERATE, generate_payload([seg_chat(b"Hello!")], max_tokens=8192)))
    sent = []

    def on_tok(n):
        if n == 1 and not sent:
            sent.append(w.send(frame(T_CANCEL)))
    r = w.result(on_token=on_tok)
    check(r["kind"] == "done" and r["stop"] == S_CANCEL and r["n_gen"] < 8192,
          "cancel between tokens (%r, n_gen=%r)" % (r.get("stop"), r.get("n_gen")))
    check(not r["flags"] & D_KV_DISCARDED, "cancel during decode keeps the KV cache consistent")
    after = w.request([seg_chat(b"Hello!")], max_tokens=10)
    check(after["ids"] == fresh["ids"], "request after cancel == fresh")
    # continue after a decode cancel == continue after the same tokens hit max_tokens
    k = r["n_gen"]
    w.request([seg_chat(b"Hello!")], max_tokens=k)
    c1 = w.request([seg_chat(b"Next.")], max_tokens=8, reset=False)
    w.send(frame(T_GENERATE, generate_payload([seg_chat(b"Hello!")], max_tokens=8192)))
    sent.clear()

    def on_tok_k(n):
        if n == k and not sent:
            sent.append(w.send(frame(T_CANCEL)))
    r2 = w.result(on_token=on_tok_k)
    if r2["n_gen"] == k:
        c2 = w.request([seg_chat(b"Next.")], max_tokens=8, reset=False)
        check(c2["ids"] == c1["ids"], "continue after cancel at k tokens == after max_tokens k")
    # idle cancel is ignored
    w.send(frame(T_CANCEL))
    r = w.request([seg_chat(b"Hello!")], max_tokens=10)
    check(r["ids"] == fresh["ids"], "idle CANCEL ignored")
    # during prefill: long prompt, cancel right away
    w.send(frame(T_GENERATE, generate_payload([seg_tokens([7] * 2000)], max_tokens=4)) + frame(T_CANCEL))
    r = w.result()
    if not check(r["kind"] == "done" and r["stop"] == S_CANCEL, "cancel during prefill (%r)" % (r,)):
        return
    if r["n_gen"] == 0 and r["n_prompt"] < 2000:
        check(r["flags"] & D_KV_DISCARDED and r["pos"] == 0, "prefill cancel discards the KV cache")
    else:
        print("  note: prefill finished before the cancel was seen (n_prompt=%d)" % r["n_prompt"])
    r = w.request([seg_chat(b"Hello!")], max_tokens=10)
    check(r["ids"] == fresh["ids"], "request after prefill cancel == fresh")
    # unexpected frame during generation: DONE(error), ERROR(protocol), exit 5
    w.send(frame(T_GENERATE, generate_payload([seg_chat(b"Hello!")], max_tokens=8192)))
    sent.clear()

    def on_tok2(n):
        if n == 1 and not sent:
            sent.append(w.send(frame(T_GENERATE, generate_payload([seg_chat(b"x")]))))
    r = w.result(on_token=on_tok2)
    check(r["kind"] == "done" and r["stop"] == S_ERROR, "frame during generation -> DONE(error)")
    e = w.result()
    check(e["kind"] == "error" and e["code"] == E_PROTOCOL, "then ERROR(protocol)")
    check(w.wait() == EXIT_WORKER, "then exit %d" % EXIT_WORKER)
    # EOF during generation: DONE(cancelled), exit 0
    w = Worker(cfg, S3).start()
    w.send(frame(T_GENERATE, generate_payload([seg_chat(b"Hello!")], max_tokens=8192)))
    sent.clear()

    def on_tok3(n):
        if n == 1 and not sent:
            sent.append(1)
            w.close_stdin()
    r = w.result(on_token=on_tok3)
    check(r["kind"] == "done" and r["stop"] == S_CANCEL, "EOF during generation -> DONE(cancelled)")
    check(w.wait() == 0, "EOF during generation -> exit 0")


def g_errors(cfg):
    w = Worker(cfg, S1).start()
    good = generate_payload([seg_chat(b"Hello!")], max_tokens=6)
    ref = w.request([seg_chat(b"Hello!")], max_tokens=6)
    nonfatal = [
        ("unknown type", frame(0x07, b"abc"), E_TYPE),
        ("engine-side type", frame(T_DONE, b""), E_TYPE),
        ("reserved header bits", frame(T_GENERATE, good, reserved=1), E_FRAME),
        ("cancel with payload", frame(T_CANCEL, b"x"), E_FRAME),
        ("short payload", frame(T_GENERATE, good[:31]), E_FIELD),
        ("unknown flags", frame(T_GENERATE, generate_payload([seg_chat(b"x")], flags=F_UNASSIGNED)), E_FIELD),
        ("unknown flag before the blocks", frame(T_GENERATE, generate_payload([seg_chat(b"x")],
                                                  flags=F_BIAS | F_GRAMMAR | F_UNASSIGNED)), E_FIELD),
        ("reserved field", frame(T_GENERATE, generate_payload([seg_chat(b"x")], reserved=1)), E_FIELD),
        ("zero segments", frame(T_GENERATE, generate_payload([], nseg=0)), E_SEGMENT),
        ("too many segments", frame(T_GENERATE, generate_payload([seg_chat(b"x")], nseg=4097)), E_SEGMENT),
        ("segment count > present", frame(T_GENERATE, generate_payload([seg_chat(b"x")], nseg=2)), E_SEGMENT),
        ("trailing bytes", frame(T_GENERATE, good + b"\0"), E_SEGMENT),
        ("segment overruns", frame(T_GENERATE, good[:-1]), E_SEGMENT),
        ("unknown segment kind", frame(T_GENERATE, generate_payload([struct.pack("<II", 9, 0)])), E_SEGMENT),
        ("huge token count", frame(T_GENERATE, generate_payload([struct.pack("<II", 1, 0x40000001)])), E_SEGMENT),
        ("huge text length", frame(T_GENERATE, generate_payload([struct.pack("<II", 2, 0xFFFFFFFF)])), E_SEGMENT),
        ("token count past payload", frame(T_GENERATE, generate_payload([struct.pack("<II", 1, 3) + b"\0" * 8])), E_SEGMENT),
    ]
    for name, data, code in nonfatal:
        w.send(data)
        r = w.result()
        check(r["kind"] == "error" and r["code"] == code, "%s -> ERROR %d (%r)" % (name, code, r))
    r = w.request([seg_chat(b"Hello!")], max_tokens=6)
    check(r["ids"] == ref["ids"], "still serving after non-fatal errors")
    check(w.stop() == 0, "errors: clean exit")

    fatal = [
        ("bad version", frame(T_GENERATE, good, version=2), E_VERSION),
        ("oversized", frame(T_GENERATE, b"", length=MAX_PAYLOAD + 1), E_TOO_LARGE),
        ("length 4 GiB", frame(T_GENERATE, b"", length=0xFFFFFFFF), E_TOO_LARGE),
        ("truncated payload", frame(T_GENERATE, good[:10], length=len(good)), E_TRUNCATED),
        ("truncated header", b"\x05\x00\x00", E_TRUNCATED),
    ]
    for name, data, code in fatal:
        w = Worker(cfg, S1).start()
        w.send(data)
        w.close_stdin()
        r = w.result()
        check(r["kind"] == "error" and r["code"] == code, "%s -> ERROR %d (%r)" % (name, code, r))
        check(w.wait() == EXIT_WORKER, "%s -> exit %d" % (name, EXIT_WORKER))
    # maximum payload size is accepted as a frame (then rejected as a request)
    w = Worker(cfg, S1).start()
    big = generate_payload([seg_text(b"y" * (MAX_PAYLOAD - 40))], max_tokens=0)
    check(len(big) == MAX_PAYLOAD, "payload size %d" % len(big))
    w.send(frame(T_GENERATE, big))
    r = w.result()
    check(r["kind"] == "error" and r["code"] == E_PROMPT_LEN, "max-size frame -> prompt too long")
    check(w.stop() == 0, "max-size frame: clean exit")


def mutate(rng, base):
    b = bytearray(base)
    for _ in range(rng.randint(1, 6)):
        op = rng.randrange(6)
        if op == 0 and b:
            b[rng.randrange(len(b))] = rng.randrange(256)
        elif op == 1 and b:
            i = rng.randrange(len(b))
            del b[i:i + rng.randint(1, 16)]
        elif op == 2:
            i = rng.randrange(len(b) + 1)
            b[i:i] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 16)))
        elif op == 3 and len(b) >= 4:
            i = rng.randrange(0, len(b) - 3)
            struct.pack_into("<I", b, i, rng.choice([0, 1, 2, 3, 0x7FFFFFFF, 0xFFFFFFFF, 8192, 8193,
                                                    65536, VOCAB, VOCAB - 1, rng.randrange(1 << 32)]))
        elif op == 4:
            b = b[:rng.randrange(len(b) + 1)]
        else:
            b += bytes(rng.randrange(256) for _ in range(rng.randint(1, 8)))
    return bytes(b)


GRAMMARS = [
    (2, {"type": "object", "properties": {
        "invoice_number": {"type": "string", "maxLength": 8}, "date": {"type": "string", "format": "date"},
        "currency": {"enum": ["USD", "EUR", "GBP"]},
        "lines": {"type": "array", "maxItems": 2, "items": {"type": "object", "properties": {
            "description": {"type": "string", "maxLength": 6}, "amount": {"type": "number", "minimum": 0, "maximum": 999}},
            "required": ["description", "amount"], "additionalProperties": False}},
        "total": {"type": "number", "exclusiveMinimum": 0}, "paid": {"type": "boolean"},
        "notes": {"type": ["string", "null"], "maxLength": 3}},
        "required": ["invoice_number", "date", "currency", "lines", "total", "paid", "notes"]}),
    (2, {"enum": ["red", "green", "blue", 42, None]}),
    (2, {"type": "integer", "minimum": -40, "maximum": 1200}),
    (2, {"type": "array", "items": {"type": "string", "pattern": "^[a-z]{1,4}$"}, "minItems": 1, "maxItems": 3}),
    (1, None),
]


def g_grammar(cfg):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
    import jgram_ref as R
    import test_jgram as T
    w = Worker(cfg, S1).start()
    out = []
    eos = (w.ready["eos1"], w.ready["eos2"])
    prompt = [seg_chat(b"Extract the invoice: ACME-1, 2024-03-05, 3 widgets at 4.50 USD")]

    def replay(root, r, tag, lps=None):
        """every token one the reference allows; the LOGPROBS of refused ids -inf"""
        m = R.Matcher(root)
        o = 0
        for i, tid in enumerate(r["ids"]):
            if lps is not None:
                for t2, lp, tb in lps[i][1]:
                    if t2 in eos:
                        ok = m.can_finish()
                    elif not tb:
                        continue
                    else:
                        snap = m.snapshot()
                        ok = m.feed_bytes(tb) == len(tb)
                        m.restore(snap)
                    if ok != (lp != float("-inf")):
                        check(False, "%s step %d: id %d %r logprob %r, the grammar %s it" % (
                            tag, i, t2, tb, lp, "allows" if ok else "refuses"))
                        return False
            tb = r["toks"][i]
            if m.feed_bytes(tb) != len(tb):
                check(False, "%s: token %d %r refused by the reference after %r" % (tag, i, tb, r["text"][:o]))
                return False
            o += len(tb)
        if r["stop"] == S_EOS and not m.can_finish():
            check(False, "%s: ended before the value is complete: %r" % (tag, r["text"]))
            return False
        return True

    def run(wk, kind, src, **kw):
        return wk.request(prompt, grammar=(kind, src), **kw)

    for kind, schema in GRAMMARS:
        src = json.dumps(schema).encode() if schema is not None else b""
        root = R.compile_schema(kind, src)
        sobj = schema if schema is not None else {"type": "object"}
        for kw in (dict(), dict(temp=0.9, seed=3), dict(temp=1.3, top_p=0.85, seed=17)):
            tag = "%s %s" % (src[:40], kw)
            r = run(w, kind, src, max_tokens=500, **kw)
            if not check(r["kind"] == "done", "%s: %r" % (tag, r)):
                continue
            r["toks"] = r["tok_bytes"]
            out.append(r["ids"])
            if kind == 1 and r["stop"] != S_EOS:      # any object: unbounded, a prefix of one
                replay(root, r, tag)
                continue
            if not check(r["stop"] == S_EOS, "%s: stop %d after %d tokens" % (tag, r["stop"], len(r["ids"]))):
                continue
            try:
                v = json.loads(r["text"].decode("utf-8"))
            except Exception as e:
                check(False, "%s: reply does not parse: %r (%s)" % (tag, r["text"][:200], e))
                continue
            check(T.validate(v, sobj, sobj), "%s: reply does not follow the schema: %r" % (tag, r["text"][:200]))
            replay(root, r, tag)
            # with LOGPROBS the mask is applied at every step: greedy gives the same ids
            r2 = run(w, kind, src, max_tokens=500, top_n=20, **kw)
            if check(r2["kind"] == "done", "%s logprobs: %r" % (tag, r2)):
                r2["toks"] = r2["tok_bytes"]
                check(r2["ids"] == r["ids"], "%s: ids differ with LOGPROBS" % tag)
                replay(root, r2, tag + " logprobs", r2["lps"])
    # one thread: the same ids
    w1 = Worker(cfg, S1, threads=1).start()
    for kind, schema in GRAMMARS[:2]:
        src = json.dumps(schema).encode() if schema is not None else b""
        a = run(w, kind, src, max_tokens=500, temp=0.9, seed=3)
        b = run(w1, kind, src, max_tokens=500, temp=0.9, seed=3)
        check(a["ids"] == b["ids"], "-t 1: ids differ for %s" % src[:40])
    check(w1.stop() == 0, "worker -t 1 exit")
    # errors of the block; the worker serves on
    for raw, code in ((struct.pack("<II", 3, 0), E_FIELD), (struct.pack("<II", 1, 1) + b"x", E_FIELD),
                      (struct.pack("<II", 2, 50) + b"{}", E_SEGMENT), (struct.pack("<I", 2), E_SEGMENT),
                      (struct.pack("<II", 2, 2) + b"{}" + b"z", E_SEGMENT)):
        r = w.request(prompt, grammar=raw, max_tokens=4)
        check(r["kind"] == "error" and r["code"] == code, "grammar block %r: %r" % (raw[:12], r))
    for src in (b'{"type": "strin"}', b'{"properties": {"a": {"type": "string", "pattern": "(a"}}}', b"[", b'{"$ref": "#/x"}'):
        try:
            R.compile_schema(2, src)
            want = None
        except R.SchemaError as e:
            want = str(e)
        r = run(w, 2, src, max_tokens=4)
        check(r["kind"] == "error" and r["code"] == 14 and r["msg"] == want[:239],
              "schema %r: %r, want %r" % (src, r, want))
    fresh = w.request(prompt, max_tokens=12)
    w2 = Worker(cfg, S1).start()
    ref = w2.request(prompt, max_tokens=12)
    check(fresh["ids"] == ref["ids"], "a plain request after grammar requests differs from a fresh one")
    check(w2.stop() == 0, "worker exit")
    check(w.stop() == 0, "worker exit")
    if cfg.grammar_out:
        with open(cfg.grammar_out, "w") as f:
            for ids in out:
                f.write(",".join(map(str, ids)) + "\n")


def g_fuzz(cfg):
    rng = random.Random(cfg.seed)
    bases = [
        generate_payload([seg_chat(b"Hello!")], max_tokens=3),
        generate_payload(template_segments(b"Hi there"), max_tokens=3, temp=0.7, seed=9),
        generate_payload([seg_tokens([1, 2, 3, 151644]), seg_text(b"abc")], max_tokens=2, reset=False),
        generate_payload([seg_text("ü".encode() * 5), seg_chat(b"x")], max_tokens=1, think=True),
        generate_payload([seg_chat(b"Hello!")], max_tokens=2, top_n=3, bias=[(5, 1.0), (6, -2.0)]),
    ]
    sbases = [
        score_payload([seg_tokens([1, 2, 3])], [([], [[seg_tokens([4])], [seg_text(b"ab")]])]),
        score_payload([seg_chat(b"Hi")], [([seg_text(b"x")], [[seg_tokens([5, 6])]]), ([seg_tokens([7])], [[seg_tokens([8])]])],
                      think=True),
    ]
    pbases = [
        point_payload([seg_tokens([1, 2, 3])], [[[seg_tokens([4])], [seg_text(b"ab")]]]),
        point_payload([seg_text(b"Hi")], [[[seg_text(b"x")], [seg_tokens([5, 6])]], [[seg_tokens([7])]]]),
    ]
    w = None
    stats = dict(frames=0, errors=0, done=0, exits=0, fatal=0)
    for i in range(cfg.fuzz_iters):
        if w is None:
            w = Worker(cfg, S1, ctx=rng.choice([None, 64, 300])).start()
        kind = rng.random()
        if kind < 0.50:      # well-framed, mutated payload
            data = frame(T_GENERATE, mutate(rng, rng.choice(bases)))
        elif kind < 0.62:
            data = frame(T_SCORE, mutate(rng, rng.choice(sbases)))
        elif kind < 0.70:
            data = frame(T_POINT, mutate(rng, rng.choice(pbases)))
        elif kind < 0.80:    # mutated header type / reserved, payload intact
            p = rng.choice(bases)
            data = frame(rng.choice([0, 2, 3, 0x81, 0x84, 0xFF, T_GENERATE]), p,
                         reserved=rng.choice([0, 0, 1, 0x8000]))
        elif kind < 0.90:    # length field lies (fatal or desync)
            p = rng.choice(bases)
            data = frame(T_GENERATE, p, length=rng.choice([0, len(p) - 1, len(p) + 1, len(p) + 7,
                                                           MAX_PAYLOAD + 1, 0xFFFFFFFF]))
        else:                # garbage bytes
            data = bytes(rng.randrange(256) for _ in range(rng.randint(1, 64)))
        stats["frames"] += 1
        ok = w.send(data)
        close = rng.random() < 0.05
        if close or not ok:
            w.close_stdin()
        # read until the request is answered, the process exits, or nothing more comes
        alive = True
        while True:
            try:
                r = w.result(timeout=cfg.fuzz_quiet if not close else cfg.timeout)
            except TimeoutError:
                break        # waiting for more bytes (length lied upwards): fine
            if r["kind"] == "eof":
                alive = False
                break
            stats["errors" if r["kind"] == "error" else "done"] += 1
            if r["kind"] == "error" and r["code"] in (E_VERSION, E_TOO_LARGE, E_TRUNCATED, E_PROTOCOL):
                stats["fatal"] += 1
        if alive and (close or rng.random() < 0.1):
            w.close_stdin()
            alive = False
        if not alive:
            rc = w.wait()
            stats["exits"] += 1
            if not check(rc in (0, EXIT_WORKER), "fuzz iter %d: exit status %d (signal if < 0), "
                         "input %s" % (i, rc, data.hex())):
                break
            w = None
    if w is not None:
        w.close_stdin()
        rc = w.wait()
        check(rc in (0, EXIT_WORKER), "fuzz final exit %d" % rc)
    print("  fuzz: %(frames)d inputs, %(errors)d ERROR, %(done)d DONE, %(fatal)d fatal, "
          "%(exits)d process exits" % stats)


def ref_logprobs(cfg, model, seq, limit):
    """ln softmax over ids < limit at every position of seq, from the CLI's
    --dump-all-logits -> function (position, token) -> float."""
    fd, path = tempfile.mkstemp(suffix=".logits")
    os.close(fd)
    try:
        cli(cfg, model, ["--tokens", ",".join(map(str, seq)), "-n", "1", "--dump-all-logits", path])
        a = array.array("f")
        with open(path, "rb") as f:
            a.frombytes(f.read())
    finally:
        os.unlink(path)
    if sys.byteorder != "little":
        a.byteswap()
    v = len(a) // len(seq)
    if len(a) != v * len(seq) or v < limit:
        raise AssertionError("dump of %d floats for %d positions" % (len(a), len(seq)))
    lse = []
    for i in range(len(seq)):
        row = a[i * v:i * v + limit]
        m = max(row)
        lse.append(m + math.log(math.fsum(math.exp(x - m) for x in row)))
    return lambda pos, tok: a[pos * v + tok] - lse[pos]


SCORE_TOL = 2e-4      # the engine's softmax is float32 with a polynomial exp


def score_case(cfg, w, model, limit, prefix, groups, tag):
    """groups: [(own tokens, [candidate tokens, ...])]. Checks every SCORED
    frame against the CLI reference and the pass count. -> raw SCORED bytes."""
    r = w.score([seg_tokens(prefix)] if prefix else [],
                [([seg_tokens(own)] if own else [], [[seg_tokens(c)] for c in cands]) for own, cands in groups])
    if not check(r["kind"] == "done" and r["stop"] == S_SCORED, "score %s: %r" % (tag, r)):
        return b""
    passes = len(prefix) + sum(len(own) + sum(len(c) - 1 for c in cands) for own, cands in groups)
    check(r["n_prompt"] == passes, "score %s: %d passes, expected %d" % (tag, r["n_prompt"], passes))
    check(r["pos"] == 0 and r["flags"] == 0 and not r["ids"], "score %s: DONE %r" % (tag, r))
    want = [(g, c) for g, (own, cands) in enumerate(groups) for c in range(len(cands))]
    check([(s[0], s[1]) for s in r["scores"]] == want, "score %s: frame order" % tag)
    refs = {}
    for g, c, n, first, lp in r["scores"]:
        own, cands = groups[g]
        cand = cands[c]
        ctx = prefix + own
        seq = tuple(ctx + cand[:-1])
        if seq not in refs:
            refs[seq] = ref_logprobs(cfg, model, list(seq), limit)
        ref = sum(refs[seq](len(ctx) - 1 + j, t) for j, t in enumerate(cand))
        check(n == len(cand) and first == cand[0], "score %s g%d c%d: n %d first %d" % (tag, g, c, n, first))
        check(abs(lp - ref) <= SCORE_TOL * len(cand), "score %s g%d c%d: %.6f, reference %.6f" % (tag, g, c, lp, ref))
        check(lp <= 0.0, "score %s g%d c%d: log-probability %.6f > 0" % (tag, g, c, lp))
    return r["raw"]


def g_score(cfg):
    out = b""
    P = [1000, 2000, 3000, 4000, 5000, 6000, 7000]
    for model in (S1, S2):
        limit = MODEL_IDS[model]["argmax_limit"] if model in MODEL_IDS else VOCAB
        w = Worker(cfg, model).start()
        # candidates of one token: exactly the prompt's passes
        a = score_case(cfg, w, model, limit, P, [([], [[10], [20], [30], [limit - 1]])], model + " single")
        # groups over one prefix, candidates of several tokens
        groups = [([], [[10], [20, 21, 22], [20, 23]]),
                  ([7, 8, 9], [[10], [11, 12]]),
                  ([5], [[40, 41, 42, 43], [10], [40, 41]])]
        b = score_case(cfg, w, model, limit, P, groups, model + " groups")
        # no prefix at all: every group starts at position 0
        c = score_case(cfg, w, model, limit, [], [([900, 901], [[10, 11], [12]]), ([902], [[10], [13, 14, 15]])],
                       model + " no prefix")
        out += a + b + c
        # a group gives the same bytes when it is the only one, and a second time
        b1 = w.score([seg_tokens(P)], [([seg_tokens([7, 8, 9])], [[seg_tokens([10])], [seg_tokens([11, 12])]])])
        check([x[1:] for x in b1.get("scores", [])] == [struct.unpack("<IIIId", b[i * 24:i * 24 + 24])[1:] for i in (3, 4)],
              "score %s: group alone == group among others" % model)
        again = w.score([seg_tokens(P)], [([seg_tokens(o)] if o else [], [[seg_tokens(x)] for x in cs])
                                          for o, cs in groups])
        check(again.get("raw") == b, "score %s: same request twice" % model)
        # generation after a SCORE starts from an empty context, with or without RESET
        g1 = w.request([seg_chat(b"Hello!")], max_tokens=8, reset=False)
        g2 = w.request([seg_chat(b"Hello!")], max_tokens=8)
        ref = cli(cfg, model, ["-p", "Hello!", "-n", "8"])
        check(g1.get("ids") == g2.get("ids") == ref["gens"][0], "score %s: GENERATE after SCORE" % model)
        again = w.score([seg_tokens(P)], [([], [[seg_tokens([10])], [seg_tokens([20])], [seg_tokens([30])],
                                                [seg_tokens([limit - 1])]])])
        check(again.get("raw") == a, "score %s: SCORE after GENERATE" % model)
        # text segments: the tokens the CLI's --raw gives
        tp = cli(cfg, model, ["-p", "Is the sky blue?", "-n", "1", "--raw"])["prompts"][0]
        ty = cli(cfg, model, ["-p", "yes indeed", "-n", "1", "--raw"])["prompts"][0]
        tn = cli(cfg, model, ["-p", "no", "-n", "1", "--raw"])["prompts"][0]
        rt = w.score([seg_text(b"Is the sky blue?")], [([], [[seg_text(b"yes indeed")], [seg_text(b"no")]])])
        rk = w.score([seg_tokens(tp)], [([], [[seg_tokens(ty)], [seg_tokens(tn)]])])
        check(rt.get("kind") == "done" and rt.get("raw") == rk.get("raw") and len(rt.get("scores", [])) == 2,
              "score %s: text segments == their tokens" % model)
        out += rt.get("raw", b"")
        check(w.stop() == 0, "score %s: clean exit" % model)
        # the same bytes at one thread
        w1 = Worker(cfg, model, threads=1).start()
        one = w1.score([seg_tokens(P)], [([seg_tokens(o)] if o else [], [[seg_tokens(x)] for x in cs])
                                         for o, cs in groups])
        check(one.get("raw") == b, "score %s: -t 1 == -t %d" % (model, cfg.threads))
        check(w1.stop() == 0, "score %s: clean exit (-t 1)" % model)

    # errors: the request is rejected and the worker keeps serving
    w = Worker(cfg, S1, ctx=64).start()
    limit = MODEL_IDS[S1]["argmax_limit"] if S1 in MODEL_IDS else VOCAB
    T = seg_tokens
    G, C = struct.pack("<II", SEG_GROUP, 0), struct.pack("<II", SEG_CAND, 0)
    ok = score_payload([T([1, 2])], [([], [[T([3])]])])
    bad = [
        ("short payload", ok[:15], E_FIELD),
        ("unknown flags", score_payload([T([1])], [([], [[T([3])]])], flags=1), E_FIELD),
        ("reserved", score_payload([T([1])], [([], [[T([3])]])], reserved=1), E_FIELD),
        ("zero segments", score_payload([], [], nseg=0), E_SEGMENT),
        ("no group", struct.pack("<IIQ", 0, 1, 0) + T([1, 2]), E_SEGMENT),
        ("candidate before a group", struct.pack("<IIQ", 0, 3, 0) + T([1]) + C + T([2]), E_SEGMENT),
        ("group without candidate", struct.pack("<IIQ", 0, 2, 0) + T([1]) + G, E_SEGMENT),
        ("two groups, first without candidate", struct.pack("<IIQ", 0, 5, 0) + T([1]) + G + G + C + T([2]), E_SEGMENT),
        ("second group adds nothing", score_payload([T([1])], [([], [[T([3])]]), ([], [[T([4])]])]), E_SEGMENT),
        ("marker with data", struct.pack("<IIQ", 0, 4, 0) + T([1]) + struct.pack("<II", SEG_GROUP, 1) + C + T([2]), E_SEGMENT),
        ("unknown kind", struct.pack("<IIQ", 0, 4, 0) + T([1]) + struct.pack("<II", 6, 0) + C + T([2]), E_SEGMENT),
        ("trailing bytes", ok + b"\0", E_SEGMENT),
        ("empty candidate", score_payload([T([1])], [([], [[T([3])], []])]), E_EMPTY),
        ("no prompt", score_payload([], [([], [[T([3])]])]), E_EMPTY),
        ("candidate id past the sampling limit", score_payload([T([1])], [([], [[T([3, limit])]])]), E_TOKEN),
        ("prompt id past the vocabulary", score_payload([T([VOCAB])], [([], [[T([3])]])]), E_TOKEN),
        ("prompt longer than the context", score_payload([T([1] * 60)], [([T([2] * 5)], [[T([3])]])]), E_PROMPT_LEN),
        ("candidate past the context", score_payload([T([1] * 60)], [([T([2] * 4)], [[T([3, 4])]])]), E_PROMPT_LEN),
        ("too many markers", score_payload([T([1])], [([], [[T([3])]] * 1024)]), E_SEGMENT),
    ]
    for name, payload, code in bad:
        w.send(frame(T_SCORE, payload))
        r = w.result()
        check(r["kind"] == "error" and r["code"] == code, "score error: %s -> ERROR %d (%r)" % (name, code, r))
    for mark in (G, C):
        w.send(frame(T_GENERATE, generate_payload([T([1]), mark, T([2])], max_tokens=1)))
        r = w.result()
        check(r["kind"] == "error" and r["code"] == E_SEGMENT, "markers in a GENERATE frame are rejected (%r)" % (r,))
    # the context exactly full, and 1023 markers
    r = w.score([T([1] * 60)], [([T([2] * 4)], [[T([3])], [T([5] * 1)]])])
    check(r["kind"] == "done" and r["n_prompt"] == 64, "score: prompt of exactly the context (%r)" % (r,))
    r = w.score([T([1, 2])], [([], [[T([3])]] * 1023)])
    check(r["kind"] == "done" and len(r["scores"]) == 1023 and r["n_prompt"] == 2 and
          len(set(s[4] for s in r["scores"])) == 1, "score: 1023 candidates in one pass")
    check(w.stop() == 0, "score errors: clean exit")

    # cancel during a SCORE; EOF during a SCORE
    w = Worker(cfg, S3).start()
    long_p = [T([1000 + i for i in range(400)])]
    w.send(frame(T_SCORE, score_payload(long_p, [([], [[T([3, 4, 5])]])])) + frame(T_CANCEL))
    r = w.result()
    check(r["kind"] == "done" and r["stop"] == S_CANCEL and r["flags"] & D_KV_DISCARDED and r["pos"] == 0 and
          r["n_prompt"] < 400, "score: cancel -> %r" % (r,))
    r = w.score([T([1, 2, 3])], [([], [[T([3])]])])
    check(r["kind"] == "done" and r["stop"] == S_SCORED, "score: serving after a cancel")
    w.send(frame(T_SCORE, score_payload(long_p, [([], [[T([3, 4, 5])]])])))
    w.close_stdin()
    r = w.result()
    check(r["kind"] == "done" and r["stop"] == S_CANCEL, "score: EOF -> %r" % (r,))
    check(w.wait() == 0, "score: exit 0 after EOF")
    if cfg.score_out:
        with open(cfg.score_out, "wb") as f:
            f.write(out)
        print("  score: %d SCORED payload bytes -> %s" % (len(out), cfg.score_out))

# ------------------------------------------------------------------ POINT --

POINT_TOL = 1e-4      # of the logit range: the LM head redone in Python on the returned vector


class Embedding:
    """the Q8_0 embedding rows of an .asmbin file (stdlib only)"""

    def __init__(self, path):
        self.f = open(path, "rb")
        h = self.f.read(128)
        self.dim, = struct.unpack_from("<I", h, 8)
        self.vocab, = struct.unpack_from("<I", h, 32)
        flags, = struct.unpack_from("<I", h, 60)
        self.off, = struct.unpack_from("<Q", h, 72)
        self.fp16 = bool(flags & 4)
        self.q8 = not flags & 16
        self.nb = self.dim // 32
        self.stride = self.dim + self.nb * (2 if self.fp16 else 4)

    def row(self, tok):
        self.f.seek(self.off + tok * self.stride)
        b = self.f.read(self.stride)
        return struct.unpack("<%db" % self.dim, b[:self.dim]), struct.unpack("<%d%s" % (self.nb, "e" if self.fp16 else "f"),
                                                                             b[self.dim:])

    def logit(self, vec, tok):
        """row(tok) . vec with the input quantized per block of 32 as the engines do"""
        q, sc = self.row(tok)
        f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
        acc = 0.0
        for b in range(self.nb):
            xb = vec[b * 32:b * 32 + 32]
            amax = max(abs(x) for x in xb)
            if amax == 0:
                continue
            inv = f32(127.0 / amax)
            dot = sum(q[b * 32 + k] * int(round(f32(xb[k] * inv))) for k in range(32))
            acc += dot * f32(sc[b] * f32(amax / 127.0))
        return acc


def ref_logits(cfg, model, seq):
    """the CLI's logits at every position of seq -> (array of floats, vocabulary)"""
    fd, path = tempfile.mkstemp(suffix=".logits")
    os.close(fd)
    try:
        cli(cfg, model, ["--tokens", ",".join(map(str, seq)), "-n", "1", "--dump-all-logits", path])
        a = array.array("f")
        with open(path, "rb") as f:
            a.frombytes(f.read())
    finally:
        os.unlink(path)
    if sys.byteorder != "little":
        a.byteswap()
    return a, len(a) // len(seq)


def point_case(cfg, w, model, emb, prefix, groups, tag, probe):
    """groups: [[token lists]]: a MARK after each list. Every HIDDEN vector,
    pushed through the LM head here, must give the CLI's logits for the row
    (prefix + the group's tokens up to the mark) at the ids in `probe`.
    -> raw HIDDEN bytes."""
    r = w.point([seg_tokens(prefix)] if prefix else [], [[[seg_tokens(part)] for part in parts] for parts in groups])
    if not check(r["kind"] == "done" and r["stop"] == S_POINTED, "point %s: %r" % (tag, r)):
        return b""
    passes = len(prefix) + sum(len(part) for parts in groups for part in parts)
    check(r["n_prompt"] == passes, "point %s: %d passes, expected %d" % (tag, r["n_prompt"], passes))
    check(r["pos"] == 0 and r["flags"] == 0 and not r["ids"], "point %s: DONE %r" % (tag, r))
    want = [(g, m) for g, parts in enumerate(groups) for m in range(len(parts))]
    check([(h[0], h[1]) for h in r["hidden"]] == want, "point %s: frame order" % tag)
    worst = 0.0
    for g, m, pos, raw in r["hidden"]:
        row = prefix + [t for part in groups[g][:m + 1] for t in part]
        check(pos == len(row) - 1, "point %s g%d m%d: position %d, expected %d" % (tag, g, m, pos, len(row) - 1))
        vec = struct.unpack("<%df" % (len(raw) // 4), raw)
        check(len(vec) == emb.dim and all(math.isfinite(x) for x in vec), "point %s g%d m%d: vector" % (tag, g, m))
        if not emb.q8:
            continue
        logits, v = ref_logits(cfg, model, row)
        last = logits[(len(row) - 1) * v:len(row) * v]
        rng = max(last) - min(last)
        for t in probe:
            d = abs(emb.logit(vec, t) - last[t]) / rng
            worst = max(worst, d)
            check(d <= POINT_TOL, "point %s g%d m%d: logit of id %d off by %.2e of the range" % (tag, g, m, t, d))
    print("  point %s: %d vectors, LM head on them within %.1e of the CLI's logit range" % (tag, len(r["hidden"]), worst))
    return r["raw"]


def g_point(cfg):
    out = b""
    P = [1000, 2000, 3000, 4000, 5000, 6000, 7000]
    for model in (S1, S2):
        emb = Embedding(os.path.join(cfg.models, model))
        probe = [0, 1, 17, 255, 1000, 4097, emb.vocab // 2, emb.vocab - 1]
        w = Worker(cfg, model).start()
        check(w.ready["vocab"] == emb.vocab, "point %s: vocabulary" % model)
        # one group, marks inside it and at its end
        a = point_case(cfg, w, model, emb, P, [[[10, 11], [12], [13, 14, 15]]], model + " one group", probe)
        # three groups over one prefix: each restarts after the prefix
        groups = [[[10, 11], [12]], [[7, 8, 9], [20], [21, 22]], [[5]]]
        b = point_case(cfg, w, model, emb, P, groups, model + " groups", probe)
        # no prefix: every group starts at position 0
        c = point_case(cfg, w, model, emb, [], [[[900, 901], [902]], [[903], [904, 905, 906]]], model + " no prefix", probe)
        out += a + b + c
        # a group gives the same bytes alone, and the request a second time
        b1 = w.point([seg_tokens(P)], [[[seg_tokens([7, 8, 9])], [seg_tokens([20])], [seg_tokens([21, 22])]]])
        n = 16 + 4 * emb.dim
        check([h[3] for h in b1.get("hidden", [])] == [b[i * n + 16:(i + 1) * n] for i in (2, 3, 4)],
              "point %s: group alone == group among others" % model)
        again = w.point([seg_tokens(P)], [[[seg_tokens(part)] for part in parts] for parts in groups])
        check(again.get("raw") == b, "point %s: same request twice" % model)
        # a mark splits a token run without changing the passes
        whole = w.point([seg_tokens(P)], [[[seg_tokens([7, 8, 9, 20, 21, 22])]]])
        check(whole.get("kind") == "done" and whole["hidden"][0][3] == b[4 * n + 16:5 * n],
              "point %s: vector at a token does not depend on earlier marks" % model)
        # generation and scoring after a POINT start from an empty context
        g1 = w.request([seg_chat(b"Hello!")], max_tokens=8, reset=False)
        ref = cli(cfg, model, ["-p", "Hello!", "-n", "8"])
        check(g1.get("ids") == ref["gens"][0], "point %s: GENERATE after POINT" % model)
        again = w.point([seg_tokens(P)], [[[seg_tokens([10, 11])], [seg_tokens([12])], [seg_tokens([13, 14, 15])]]])
        check(again.get("raw") == a, "point %s: POINT after GENERATE" % model)
        s1 = w.score([seg_tokens(P)], [([], [[seg_tokens([10])], [seg_tokens([20, 21])]])])
        again = w.point([seg_tokens(P)], [[[seg_tokens(part)] for part in parts] for parts in groups])
        check(s1.get("kind") == "done" and again.get("raw") == b, "point %s: POINT after SCORE" % model)
        # text segments: the tokens the CLI's --raw gives
        tp = cli(cfg, model, ["-p", "Is the sky blue?", "-n", "1", "--raw"])["prompts"][0]
        ty = cli(cfg, model, ["-p", "yes indeed", "-n", "1", "--raw"])["prompts"][0]
        rt = w.point([seg_text(b"Is the sky blue?")], [[[seg_tokens([5]), seg_text(b"yes indeed")], [seg_tokens([6])]]])
        rk = w.point([seg_tokens(tp)], [[[seg_tokens([5] + ty)], [seg_tokens([6])]]])
        check(rt.get("kind") == "done" and rt.get("raw") == rk.get("raw") and len(rt.get("hidden", [])) == 2,
              "point %s: text segments == their tokens" % model)
        out += rt.get("raw", b"")
        check(w.stop() == 0, "point %s: clean exit" % model)
        w1 = Worker(cfg, model, threads=1).start()
        one = w1.point([seg_tokens(P)], [[[seg_tokens(part)] for part in parts] for parts in groups])
        check(one.get("raw") == b, "point %s: -t 1 == -t %d" % (model, cfg.threads))
        check(w1.stop() == 0, "point %s: clean exit (-t 1)" % model)

    # errors: the request is rejected and the worker keeps serving
    w = Worker(cfg, S1, ctx=64).start()
    T = seg_tokens
    G, M, C = (struct.pack("<II", k, 0) for k in (SEG_GROUP, SEG_MARK, SEG_CAND))
    ok = point_payload([T([1, 2])], [[[T([3])]]])
    H = lambda n, body: struct.pack("<IIQ", 0, n, 0) + body
    bad = [
        ("short payload", ok[:15], E_FIELD),
        ("flags", point_payload([T([1])], [[[T([3])]]], flags=1), E_FIELD),
        ("reserved", point_payload([T([1])], [[[T([3])]]], reserved=1), E_FIELD),
        ("zero segments", point_payload([], [], nseg=0), E_SEGMENT),
        ("no group", H(1, T([1, 2])), E_SEGMENT),
        ("mark before a group", H(3, T([1]) + M + G), E_SEGMENT),
        ("group without a mark", H(3, T([1]) + G + T([2])), E_SEGMENT),
        ("mark without a token", H(3, T([1]) + G + M), E_SEGMENT),
        ("two marks at one token", H(5, T([1]) + G + T([2]) + M + M), E_SEGMENT),
        ("tokens after the last mark", H(5, T([1]) + G + T([2]) + M + T([3])), E_SEGMENT),
        ("group ends without a mark", H(7, T([1]) + G + T([2]) + M + T([3]) + G + T([4]) + M), E_SEGMENT),
        ("empty second group", H(6, T([1]) + G + T([2]) + M + G + M), E_SEGMENT),
        ("candidate marker", H(4, T([1]) + G + T([2]) + C), E_SEGMENT),
        ("marker with data", H(4, T([1]) + G + T([2]) + struct.pack("<II", SEG_MARK, 1)), E_SEGMENT),
        ("trailing bytes", ok + b"\0", E_SEGMENT),
        ("id past the vocabulary", point_payload([T([VOCAB])], [[[T([3])]]]), E_TOKEN),
        ("prefix fills the context", point_payload([T([1] * 64)], [[[T([3])]]]), E_PROMPT_LEN),
        ("group past the context", point_payload([T([1] * 60)], [[[T([2] * 5)]]]), E_PROMPT_LEN),
        ("second group past the context", point_payload([T([1] * 60)], [[[T([2])]], [[T([2] * 3)], [T([4, 5])]]]), E_PROMPT_LEN),
        ("too many markers", point_payload([T([1])], [[[T([3])]] * 1024]), E_SEGMENT),
    ]
    for name, payload, code in bad:
        w.send(frame(T_POINT, payload))
        r = w.result()
        check(r["kind"] == "error" and r["code"] == code, "point error: %s -> ERROR %d (%r)" % (name, code, r))
    w.send(frame(T_GENERATE, generate_payload([T([1]), M, T([2])], max_tokens=1)))
    r = w.result()
    check(r["kind"] == "error" and r["code"] == E_SEGMENT, "a MARK in a GENERATE frame is rejected (%r)" % (r,))
    w.send(frame(T_SCORE, H(5, T([1]) + G + C + M + T([3]))))
    r = w.result()
    check(r["kind"] == "error" and r["code"] == E_SEGMENT, "a MARK in a SCORE frame is rejected (%r)" % (r,))
    # the context exactly full; 1023 markers; no prefix
    r = w.point([T([1] * 60)], [[[T([2] * 3)], [T([3])]], [[T([4] * 4)]]])
    check(r["kind"] == "done" and r["n_prompt"] == 68 and [h[2] for h in r["hidden"]] == [62, 63, 63],
          "point: rows of exactly the context (%r)" % ({k: v for k, v in r.items() if k not in ("hidden", "raw")},))
    r = w.point([T([1, 2])], [[[T([3])]] * 60] + [[[T([3])]]] * 481)
    check(r["kind"] == "done" and len(r["hidden"]) == 541 and r["n_prompt"] == 543, "point: 1023 markers")
    check(len(set(h[3] for h in r["hidden"][60:])) == 1, "point: 481 equal groups give equal vectors")
    check(w.stop() == 0, "point errors: clean exit")

    # cancel during a POINT; EOF during a POINT
    w = Worker(cfg, S3).start()
    long_p = [T([1000 + i for i in range(400)])]
    w.send(frame(T_POINT, point_payload(long_p, [[[T([3, 4, 5])]]])) + frame(T_CANCEL))
    r = w.result()
    check(r["kind"] == "done" and r["stop"] == S_CANCEL and r["flags"] & D_KV_DISCARDED and r["pos"] == 0 and
          r["n_prompt"] < 400, "point: cancel -> %r" % (r,))
    r = w.point([T([1, 2, 3])], [[[T([3])]]])
    check(r["kind"] == "done" and r["stop"] == S_POINTED, "point: serving after a cancel")
    w.send(frame(T_POINT, point_payload(long_p, [[[T([3, 4, 5])]]])))
    w.close_stdin()
    r = w.result()
    check(r["kind"] == "done" and r["stop"] == S_CANCEL, "point: EOF -> %r" % (r,))
    check(w.wait() == 0, "point: exit 0 after EOF")
    if cfg.point_out:
        with open(cfg.point_out, "wb") as f:
            f.write(out)
        print("  point: %d HIDDEN payload bytes -> %s" % (len(out), cfg.point_out))


def g_logprobs(cfg):
    out = b""
    for model in (S1, S2):
        limit = MODEL_IDS[model]["argmax_limit"] if model in MODEL_IDS else VOCAB
        w = Worker(cfg, model).start()
        segs = [seg_chat(b"What is the capital of France?")]
        plain = w.request(segs, max_tokens=6)
        prompt = cli(cfg, model, ["-p", "What is the capital of France?", "-n", "1"])["prompts"][0]
        r = w.request(segs, max_tokens=6, top_n=5)
        check(r["kind"] == "done" and r["ids"] == plain["ids"] and r["text"] == plain["text"],
              "logprobs %s: same tokens with LOGPROBS" % model)
        check(len(r.get("lps", [])) == len(r["ids"]) > 0, "logprobs %s: one frame per token" % model)
        out += r.get("raw", b"")
        seq = prompt + r["ids"][:-1]
        ref = ref_logprobs(cfg, model, seq, limit)
        for j, (tok, (lp, top)) in enumerate(zip(r["ids"], r.get("lps", []))):
            pos = len(prompt) - 1 + j
            check(abs(lp - ref(pos, tok)) <= SCORE_TOL, "logprobs %s token %d: %.6f, reference %.6f"
                  % (model, j, lp, ref(pos, tok)))
            want = sorted(range(limit), key=lambda t: (-ref(pos, t), t))[:5]
            check([t[0] for t in top] == want, "logprobs %s token %d: top ids %r, reference %r"
                  % (model, j, [t[0] for t in top], want))
            check(all(abs(t[1] - ref(pos, t[0])) <= SCORE_TOL for t in top), "logprobs %s token %d: top values" % (model, j))
            check(top[0][0] == tok and top[0][1] == lp, "logprobs %s token %d: greedy token is the first of the top" % (model, j))
        # the top entries carry the token text
        one = w.request(segs, max_tokens=6, top_n=1)
        texts = b"".join(t[1][0][2] for t in one.get("lps", []))
        check(one.get("ids") == plain["ids"] and texts == plain["text"], "logprobs %s: top-1 text == output" % model)
        z = w.request(segs, max_tokens=6, top_n=0)
        check(z.get("ids") == plain["ids"] and all(not t[1] for t in z["lps"]) and
              [t[0] for t in z["lps"]] == [t[0] for t in r["lps"]], "logprobs %s: top_n 0" % model)
        t20 = w.request(segs, max_tokens=2, top_n=20)
        check(t20.get("kind") == "done" and all(len(t[1]) == 20 for t in t20["lps"]) and
              all(t[1] == sorted(t[1], key=lambda e: -e[1]) for t in t20["lps"]) and
              [e[:2] for e in t20["lps"][0][1][:5]] == [e[:2] for e in r["lps"][0][1]],
              "logprobs %s: top_n 20, falling order" % model)
        out += t20.get("raw", b"")
        # sampling is not disturbed by the frames
        sa = w.request(segs, max_tokens=8, temp=0.9, top_p=0.9, seed=77)
        sb = w.request(segs, max_tokens=8, temp=0.9, top_p=0.9, seed=77, top_n=3)
        check(sa["ids"] == sb.get("ids") and len(sb.get("lps", [])) == len(sa["ids"]), "logprobs %s: sampled tokens unchanged" % model)
        out += sb.get("raw", b"")
        # a bias of +100 on one id makes it the answer; -100 on the greedy first token removes it
        forced = 4242
        b = w.request(segs, max_tokens=4, bias=[(forced, 100.0)], top_n=2)
        check(b.get("ids") == [forced] * 4, "bias %s: +100 forces the token (%r)" % (model, b.get("ids")))
        first = plain["ids"][0]
        nb = w.request(segs, max_tokens=1, bias=[(first, -100.0)], top_n=2)
        second = r["lps"][0][1][1][0]
        check(nb.get("ids") == [second], "bias %s: -100 on the first choice gives the second (%r, %r)" % (model, nb.get("ids"), second))
        # the frames describe the biased logits: reference with the bias added
        bias = [(first, -3.5), (second, 1.25), (7, 0.5)]
        bb = w.request(segs, max_tokens=1, bias=bias, top_n=4)
        check(bb.get("kind") == "done", "bias %s: request (%r)" % (model, bb))
        if bb.get("lps"):
            pos = len(prompt) - 1
            raw = {t: ref(pos, t) for t in range(limit)}
            for t, v in bias:
                raw[t] += v
            m = max(raw.values())
            z2 = m + math.log(math.fsum(math.exp(x - m) for x in raw.values()))
            lp, top = bb["lps"][0]
            want = sorted(range(limit), key=lambda t: (-raw[t], t))[:4]
            check([t[0] for t in top] == want and bb["ids"] == want[:1], "bias %s: top ids %r, reference %r" % (model, top, want))
            check(all(abs(t[1] - (raw[t[0]] - z2)) <= SCORE_TOL for t in top), "bias %s: top values" % model)
            out += bb.get("raw", b"")
        # no bias left behind
        after = w.request(segs, max_tokens=6)
        check(after.get("ids") == plain["ids"], "bias %s: the next request has none" % model)
        check(w.stop() == 0, "logprobs %s: clean exit" % model)

    w = Worker(cfg, S1).start()
    c = [seg_chat(b"x")]
    nan = struct.unpack("<f", struct.pack("<I", 0x7FC00000))[0]
    blk = lambda n, body: generate_payload(c, max_tokens=1, flags=F_RESET | F_BIAS) + struct.pack("<I", n) + body
    bad = [
        ("top_n 21", generate_payload(c, top_n=21), E_FIELD),
        ("top_n without LOGPROBS", generate_payload(c, reserved=3), E_FIELD),
        ("unknown flag 64", generate_payload(c, flags=64), E_FIELD),
        ("bias: no block", generate_payload(c, flags=F_RESET | F_BIAS), E_SEGMENT),
        ("bias: zero entries", blk(0, b""), E_FIELD),
        ("bias: 1025 entries", blk(1025, struct.pack("<If", 1, 1.0) * 1025), E_FIELD),
        ("bias: short block", blk(2, struct.pack("<If", 1, 1.0)), E_SEGMENT),
        ("bias: trailing bytes", blk(1, struct.pack("<If", 1, 1.0) + b"\0"), E_SEGMENT),
        ("bias: id past the vocabulary", generate_payload(c, bias=[(1, 1.0), (VOCAB, 1.0)]), E_TOKEN),
        ("bias: 100.5", generate_payload(c, bias=[(1, 100.5)]), E_FIELD),
        ("bias: -101", generate_payload(c, bias=[(1, -101.0)]), E_FIELD),
        ("bias: NaN", generate_payload(c, bias=[(1, nan)]), E_FIELD),
        ("bias: infinity", generate_payload(c, bias=[(1, float("inf"))]), E_FIELD),
        ("block without BIAS", generate_payload(c) + struct.pack("<IIf", 1, 1, 1.0), E_SEGMENT),
    ]
    for name, payload, code in bad:
        w.send(frame(T_GENERATE, payload))
        r = w.result()
        check(r["kind"] == "error" and r["code"] == code, "logprobs error: %s -> ERROR %d (%r)" % (name, code, r))
    r = w.request(c, max_tokens=2, bias=[(i, 100.0 if i == 9 else -100.0) for i in range(1024)], top_n=1)
    check(r.get("ids") == [9, 9], "bias: 1024 entries (%r)" % (r.get("ids"),))
    check(w.stop() == 0, "logprobs errors: clean exit")
    if cfg.score_out:
        with open(cfg.score_out, "ab" if "score" in cfg.ran else "wb") as f:
            f.write(out)
        print("  logprobs: %d LOGPROBS payload bytes -> %s" % (len(out), cfg.score_out))


Q4_MODELS = ("synth-q1-q4k.asmbin", "synth-q2-mix0.asmbin", "synth-q0-q40e.asmbin")


def g_q4(cfg):
    """Models with Q4 tensors (.asmbin v3): the worker gives the CLI's tokens."""
    if not all(os.path.exists(os.path.join(cfg.models, m)) for m in Q4_MODELS):
        print("  SKIP q4: no synth-q*.asmbin in %s" % cfg.models)
        return
    for model in Q4_MODELS:
        w = Worker(cfg, model).start()
        check(w.ready["vocab"] == VOCAB and w.ready["max_seq"] == 512, "q4 ready fields %s %r" % (model, w.ready))
        # a Q4 file is version 3 with the Qwen3 header: the short READY frame, no template ids
        check(w.ready["ids"] is None, "q4 READY frame of %s carries template ids" % model)
        for i, text in enumerate(PROMPTS[:2]):
            for temp, top_p, seed in ((0.0, 0.95, None), (0.8, 0.9, 500 + i)):
                ref = cli(cfg, model, ["-p", text.decode(), "-n", "16"] + sampling_args(temp, top_p, seed))
                kw = dict(max_tokens=16, temp=temp, top_p=top_p, seed=seed if seed is not None else 42)
                tag = "%s %r t=%s" % (model, text[:12], temp)
                r = w.request([seg_chat(text)], **kw)
                check(r["kind"] == "done" and r.get("ids") == ref["gens"][0], "q4 chat ids %s" % tag)
                check(r.get("text", b"") + b"\n" == ref["stdout"], "q4 chat bytes %s" % tag)
                k = w.request([seg_tokens(ref["prompts"][0])], **kw)
                check(k.get("ids") == ref["gens"][0], "q4 token segment == chat segment %s" % tag)
        raw = cli(cfg, model, ["-p", "user assistant the and of", "-n", "12", "--raw"])
        r = w.request([seg_text(b"user assistant the and of")], max_tokens=12)
        check(r.get("ids") == raw["gens"][0], "q4 raw text segment == --raw (%s)" % model)
        # two turns without RESET == the REPL
        rep = cli(cfg, model, ["--chat", "-n", "10"], stdin=b"Hello!\nThanks.\n")
        a = w.request([seg_chat(b"Hello!")], max_tokens=10)
        b = w.request([seg_chat(b"Thanks.")], max_tokens=10, reset=False)
        check([a.get("ids"), b.get("ids")] == rep["gens"][:2], "q4 continue == REPL turns (%s)" % model)
        check(w.stop() == 0, "q4: clean exit (%s)" % model)


GROUPS = [("ready", g_ready), ("single", g_single), ("session", g_session), ("continue", g_continue),
          ("limits", g_limits), ("cancel", g_cancel), ("errors", g_errors), ("score", g_score), ("logprobs", g_logprobs),
          ("point", g_point), ("grammar", g_grammar),
          ("fuzz", g_fuzz),
          ("q4", g_q4)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--models", required=True, help="directory with synth-*.asmbin")
    ap.add_argument("--run", default="", help="runner prefix, e.g. 'qemu-aarch64 -cpu max'")
    ap.add_argument("--group", default="", help="comma-separated subset of: " + ",".join(n for n, _ in GROUPS))
    ap.add_argument("-t", "--threads", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--fuzz-iters", type=int, default=400)
    ap.add_argument("--fuzz-quiet", type=float, default=0.5,
                    help="seconds without output after which a fuzz input counts as consumed")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--score-out", default="", help="write the score group's SCORED payloads to this file")
    ap.add_argument("--point-out", default="", help="write the point group's HIDDEN payloads to this file")
    ap.add_argument("--grammar-out", default="", help="write the grammar group's token ids to this file")
    ap.add_argument("--arch", choices=["qwen3", "qwen35"], default="qwen3",
                    help="qwen35: the .asmbin v3 fixtures (gen_synth_model.py --arch qwen35)")
    ap.add_argument("--engine-args", default="",
                    help="extra arguments for every engine run, worker and CLI (e.g. '--q4-kernel q4il')")
    cfg = ap.parse_args()
    if cfg.arch == "qwen35":
        global S1, S2, S3, VOCAB, EOS
        S1, S2, S3 = "synth-q1-v3.asmbin", "synth-q2-v3-fp32.asmbin", "synth-q3-v3.asmbin"
        with open(os.path.join(cfg.models, "models.json")) as f:
            MODEL_IDS.update({m["file"]: m["ids"] for m in json.load(f)["models"]})
        VOCAB = 248320
        EOS = (MODEL_IDS[S1]["im_end"], MODEL_IDS[S1]["endoftext"])
    cfg.run = shlex.split(cfg.run)
    cfg.engine_args = shlex.split(cfg.engine_args)
    cfg.bin = os.path.abspath(cfg.bin)
    cfg.models = os.path.abspath(cfg.models)
    want = set(filter(None, cfg.group.split(",")))
    unknown = want - {n for n, _ in GROUPS}
    if unknown:
        ap.error("unknown group(s): %s" % ", ".join(sorted(unknown)))
    for m in (S1, S2, S3):
        if not os.path.exists(os.path.join(cfg.models, m)):
            ap.error("%s not found in %s (gen_synth_model.py --out DIR)" % (m, cfg.models))
    t0 = time.monotonic()
    cfg.ran = []
    for name, fn in GROUPS:
        if want and name not in want:
            continue
        cfg.ran.append(name)
        n0 = len(FAILS)
        t = time.monotonic()
        print("[%s]" % name, flush=True)
        try:
            fn(cfg)
        except (AssertionError, TimeoutError, subprocess.TimeoutExpired) as e:
            check(False, "%s: %s" % (name, e))
        print("  %s %s (%.1fs)" % ("ok  " if len(FAILS) == n0 else "FAIL", name, time.monotonic() - t),
              flush=True)
    if FAILS:
        print("worker_test: %d failure(s)" % len(FAILS))
        return 1
    print("worker_test: all groups passed (%.1fs)" % (time.monotonic() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())

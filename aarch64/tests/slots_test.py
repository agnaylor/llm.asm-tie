#!/usr/bin/env python3
"""Worker slots (--slots N) against one request at a time.

Requests sent to the slots of one worker, all at once or staggered, must
give what the same requests give one after another on a worker without
--slots: the same TOKEN and LOGPROBS bytes, stop reason and counts. Also:
the READY slots field, CANCEL of one slot (during its prompt and while it
generates) leaving the others alone, a busy slot, a slot number out of
range, SCORE while slots are busy, EOF with slots running, and a model the
slots do not support (one slot). Fast build, il8mmla.

  slots_test.py --bin FAST_BIN --models DIR [--q35-models DIR] [--run "qemu-aarch64 -cpu max"]
"""
import argparse, os, shlex, struct, subprocess, sys, tempfile, time, select

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from worker_test import (frame, generate_payload, score_payload, seg_tokens, seg_text, template_segments,
                         T_GENERATE, T_CANCEL, T_SCORE, T_READY, T_TOKEN, T_DONE, T_ERROR, T_LOGPROBS,
                         S_EOS, S_MAX, S_CANCEL, D_KV_DISCARDED, E_FRAME)

E_BUSY = 13
FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FAIL", msg, flush=True)
    return cond


class SlotWorker:
    def __init__(self, cfg, model, slots=None, threads=2):
        argv = cfg.run + [cfg.bin, "-m", model, "-t", str(threads), "--kernel", "il8mmla", "--worker"]
        if slots is not None:
            argv += ["--slots", str(slots)]
        self.cfg = cfg
        self.errf = tempfile.TemporaryFile()
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errf,
                                  cwd=cfg.models)
        self.buf = b""
        f = self.read()
        assert f and f[0] == T_READY, "no READY"
        self.ready = f[2]

    def send(self, data):
        self.p.stdin.write(data)
        self.p.stdin.flush()

    def read(self, timeout=None):
        """-> (type, slot, payload) or None at EOF"""
        deadline = time.monotonic() + (timeout or self.cfg.timeout)
        fd = self.p.stdout.fileno()
        while True:
            if len(self.buf) >= 8:
                n, ver, t, slot = struct.unpack("<IBBH", self.buf[:8])
                assert ver == 1, "bad version"
                if len(self.buf) >= 8 + n:
                    p = self.buf[8:8 + n]
                    self.buf = self.buf[8 + n:]
                    return t, slot, p
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("worker timed out")
            r, _, _ = select.select([fd], [], [], left)
            if r:
                c = os.read(fd, 65536)
                if not c:
                    return None
                self.buf += c

    def gen(self, slot, segs, **kw):
        self.send(frame(T_GENERATE, generate_payload(segs, **kw), reserved=slot))

    def collect(self, want, on_token=None):
        """Frames until every slot in `want` has its DONE or ERROR -> {slot: result}"""
        res = {s: dict(raw=b"", ids=[]) for s in want}
        left = set(want)
        while left:
            f = self.read()
            assert f is not None, "EOF while slots %s were running" % sorted(left)
            t, s, p = f
            assert s in res, "frame for slot %d" % s
            r = res[s]
            if t in (T_TOKEN, T_LOGPROBS):
                r["raw"] += bytes([t]) + p
                if t == T_TOKEN:
                    r["ids"].append(struct.unpack("<I", p[:4])[0])
                    if on_token:
                        on_token(s, len(r["ids"]))
            elif t == T_DONE:
                stop, flags, npr, ngen, pre, dec, pos, mseq = struct.unpack("<IIIIQQII", p)
                r.update(kind="done", stop=stop, flags=flags, n_prompt=npr, n_gen=ngen, pos=pos)
                left.discard(s)
            elif t == T_ERROR:
                r.update(kind="error", code=struct.unpack("<I", p[:4])[0])
                left.discard(s)
            else:
                raise AssertionError("unexpected frame 0x%x" % t)
        return res

    def stop(self):
        self.p.stdin.close()
        rc = self.p.wait(self.cfg.timeout)
        self.errf.close()
        return rc


def requests():
    """A mix: prompt lengths 1 to ~60 tokens, greedy and seeded sampling,
    logprobs, a bias, max_tokens 0 and a stop at end of text."""
    long_text = b"the quick brown fox jumps over the lazy dog " * 4
    return [
        dict(segs=template_segments(b"Hello there, how are you today?"), max_tokens=12),
        dict(segs=[seg_tokens([1000])], max_tokens=9),
        dict(segs=[seg_text(long_text)], max_tokens=10, temp=0.8, top_p=0.9, seed=7),
        dict(segs=template_segments(b"Count to ten"), max_tokens=8, top_n=3),
        dict(segs=[seg_tokens([5, 6, 7])], max_tokens=7, bias=[(151645, 50.0)]),   # ends at EOS
        dict(segs=[seg_text(b"abc")], max_tokens=0),
        dict(segs=[seg_text(long_text[:50])], max_tokens=11, temp=1.2, top_p=0.5, seed=99, top_n=2),
        dict(segs=template_segments(b"x"), max_tokens=6),
    ]


def reference(cfg, model, reqs):
    w = SlotWorker(cfg, model)
    out = []
    for r in reqs:
        r = dict(r)
        w.gen(0, r.pop("segs"), **r)
        out.append(w.collect([0])[0])
    check(w.stop() == 0, "reference worker exit")
    return out


def same(tag, got, ref):
    for k in ("kind", "raw", "stop", "n_gen", "n_prompt"):
        if not check(got.get(k) == ref.get(k), "%s: %s %r != %r" % (tag, k, got.get(k), ref.get(k))):
            return


# model, (slots, threads) ...: GQA ratios 2, 3 and 2 with head dim 128
EQUAL = [("synth-s1-v2.asmbin", ((4, 2), (8, 3), (16, 1))), ("synth-s2-v1.asmbin", ((3, 2),)),
         ("synth-s5-v2.asmbin", ((5, 4),))]


def g_equal(cfg):
    for model, sets in EQUAL:
        equal_model(cfg, model, sets)


def equal_model(cfg, model, sets):
    reqs = requests()
    ref = reference(cfg, model, reqs)
    if model == EQUAL[0][0]:
        check(any(r.get("stop") == S_EOS for r in ref), "no request ended at EOS")
    for slots, threads in sets:
        w = SlotWorker(cfg, model, slots, threads)
        check(w.ready[-4:] == struct.pack("<I", slots) and len(w.ready) == 40,
              "READY slots field (%d slots)" % slots)
        # all at once, as many as there are slots
        n = min(slots, len(reqs))
        for i in range(n):
            r = dict(reqs[i])
            w.gen(i, r.pop("segs"), **r)
        res = w.collect(list(range(n)))
        for i in range(n):
            same("%s slots %d, together, request %d" % (model, slots, i), res[i], ref[i])
        # staggered: a new request whenever another has sent 3 tokens
        pending = list(range(len(reqs)))
        busy, done = {}, {}
        def start(slot):
            i = pending.pop(0)
            r = dict(reqs[i])
            w.gen(slot, r.pop("segs"), **r)
            busy[slot] = i
        start(0)
        free = list(range(1, slots))
        while busy:
            f = w.read()
            assert f is not None, "EOF"
            t, s, p = f
            d = done.setdefault(busy[s], dict(raw=b"", ids=[]))
            if t in (T_TOKEN, T_LOGPROBS):
                d["raw"] += bytes([t]) + p
                if t == T_TOKEN:
                    d["ids"].append(1)
                    if len(d["ids"]) == 3 and pending and free:
                        start(free.pop(0))
            elif t in (T_DONE, T_ERROR):
                if t == T_DONE:
                    stop, flags, npr, ngen, pre, dec, pos, mseq = struct.unpack("<IIIIQQII", p)
                    d.update(kind="done", stop=stop, n_gen=ngen, n_prompt=npr)
                else:
                    d.update(kind="error")
                del busy[s]
                free.append(s)
                while pending and free and (not busy or len(busy) < 2):
                    start(free.pop(0))
        for i in range(len(reqs)):
            same("%s slots %d, staggered, request %d" % (model, slots, i), done.get(i, {}), ref[i])
        check(w.stop() == 0, "slots %d: exit" % slots)


def g_cancel(cfg):
    model = "synth-s3-v2.asmbin"
    long_text = b"one two three four five six seven eight nine ten " * 20
    ref = reference(cfg, model, [dict(segs=[seg_text(b"hello world")], max_tokens=40)])[0]
    w = SlotWorker(cfg, model, 3)
    w.gen(0, [seg_text(b"hello world")], max_tokens=40)
    w.gen(1, [seg_text(b"hello world")], max_tokens=400)          # cancelled while generating
    w.gen(2, [seg_text(long_text)], max_tokens=5)                 # cancelled during its prompt
    w.send(frame(T_CANCEL, reserved=2))
    sent = []
    def on_tok(s, n):
        if s == 1 and n == 5 and not sent:
            w.send(frame(T_CANCEL, reserved=1))
            sent.append(1)
    res = w.collect([0, 1, 2], on_tok)
    same("cancel: slot 0", res[0], ref)
    check(res[1].get("stop") == S_CANCEL and res[1]["n_gen"] >= 5, "cancel while generating: %r" % res[1].get("stop"))
    r2 = res[2]
    check(r2.get("stop") == S_CANCEL and r2.get("flags") == D_KV_DISCARDED and r2.get("n_gen") == 0
          and r2.get("pos") == 0, "cancel during the prompt: %r" % {k: r2.get(k) for k in ("stop", "flags", "n_gen", "pos")})
    # the slots work after a cancel
    w.gen(2, [seg_text(b"hello world")], max_tokens=40)
    same("after a cancel", w.collect([2])[2], ref)
    # busy slot, slot out of range, SCORE while busy
    w.gen(0, [seg_text(long_text)], max_tokens=30)
    w.gen(0, [seg_text(b"x")], max_tokens=3)
    w.send(frame(T_SCORE, score_payload([seg_text(b"a")], [([], [[seg_tokens([5])]])]), reserved=1))
    w.gen(3, [seg_text(b"x")], max_tokens=3)
    errs, got_done = [], False
    while len(errs) < 3 or not got_done:
        t, s, p = w.read()
        if t == T_ERROR:
            errs.append((s, struct.unpack("<I", p[:4])[0]))
        elif t == T_DONE:
            check(s == 0, "DONE for slot %d" % s)
            got_done = True
    check(sorted(errs) == sorted([(0, E_BUSY), (1, E_BUSY), (0, E_FRAME)]), "errors: %r" % errs)
    # EOF with slots running: DONE (cancelled) for each, exit 0
    w.gen(0, [seg_text(long_text)], max_tokens=300)
    w.gen(1, [seg_text(b"hello")], max_tokens=300)
    w.p.stdin.close()
    stops = {}
    while True:
        f = w.read()
        if f is None:
            break
        if f[0] == T_DONE:
            stops[f[1]] = struct.unpack("<I", f[2][:4])[0]
    check(stops == {0: S_CANCEL, 1: S_CANCEL}, "EOF: %r" % stops)
    check(w.p.wait(cfg.timeout) == 0, "EOF: exit status")


def g_unsupported(cfg):
    # Qwen3.5 (DeltaNet) or Q4 models: one slot; READY still says so
    models = [os.path.join(cfg.models, "synth-q1-q4k.asmbin")]
    if cfg.q35_models:
        models.append(os.path.join(cfg.q35_models, "synth-q1-v3.asmbin"))
    for model in models:
        check(os.path.exists(model), "missing " + model)
        w = SlotWorker(cfg, model, 4)
        check(len(w.ready) in (40, 80) and w.ready[-4:] == struct.pack("<I", 1), "%s: READY slots %r" % (model, w.ready[-4:]))
        w.gen(0, [seg_tokens([5, 6])], max_tokens=3)
        r = w.collect([0])[0]
        check(r.get("kind") == "done", "%s: request" % model)
        w.gen(1, [seg_tokens([5, 6])], max_tokens=3)
        check(w.collect([0])[0].get("code") == E_FRAME, "%s: slot 1 refused" % model)
        check(w.stop() == 0, "%s: exit" % model)


GROUPS = [("equal", g_equal), ("cancel", g_cancel), ("unsupported", g_unsupported)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--group", default="")
    ap.add_argument("--q35-models", default="", help="the Qwen3.5 fixtures (one slot)")
    cfg = ap.parse_args()
    cfg.run = shlex.split(cfg.run)
    cfg.bin = os.path.abspath(cfg.bin)
    cfg.models = os.path.abspath(cfg.models)
    cfg.q35_models = os.path.abspath(cfg.q35_models) if cfg.q35_models else ""
    want = set(filter(None, cfg.group.split(",")))
    t0 = time.monotonic()
    for name, fn in GROUPS:
        if want and name not in want:
            continue
        n0 = len(FAILS)
        t = time.monotonic()
        print("[%s]" % name, flush=True)
        try:
            fn(cfg)
        except (AssertionError, TimeoutError, subprocess.TimeoutExpired, struct.error) as e:
            check(False, "%s: %s" % (name, e))
        print("  %s %s (%.1fs)" % ("ok  " if len(FAILS) == n0 else "FAIL", name, time.monotonic() - t), flush=True)
    if FAILS:
        print("slots_test: %d failure(s)" % len(FAILS))
        return 1
    print("slots_test: all groups passed (%.1fs)" % (time.monotonic() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Worker slots (--slots N) against one request at a time.

Requests sent to the slots of one worker, all at once or staggered, must
give what the same requests give one after another on a worker without
--slots: the same TOKEN and LOGPROBS bytes, stop reason and counts. Also:
the READY slots field, CANCEL of one slot (during its prompt and while it
generates) leaving the others alone, a busy slot, a slot number out of
range, SCORE while slots are busy, EOF with slots running, and a model the
slots do not support (one slot). Group `long`: prompts and replies past 512
positions (chunked attention), 16 requests on 16 slots, and joins while
others read long prompts. Group `real` (with --real-model): a real model.
Group `decide` (an engine whose READY has feature bit 0): SCORE and POINT in
slots beside generating ones, together and staggered, against the same
requests on a worker without --slots (the same SCORED and HIDDEN bytes and
DONE counts), and CANCEL, busy slots and EOF while they run.
ARM: any mode (--engine-args) and kernel (--kernel). x86: --kernel "" (the default build).

  slots_test.py --bin FAST_BIN --models DIR [--q35-models DIR] [--run "qemu-aarch64 -cpu max"]
  slots_test.py --bin build/asm-llm --kernel "" --models DIR [--q35-bin build/asm-llm-qwen35 --q35-models DIR]
"""
import argparse, os, random, shlex, struct, subprocess, sys, tempfile, time, select

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from worker_test import (frame, generate_payload, score_payload, point_payload, seg_tokens, seg_text, seg_chat,
                         template_segments, mutate, T_GENERATE, T_CANCEL, T_SCORE, T_POINT, T_READY, T_TOKEN,
                         T_DONE, T_ERROR, T_LOGPROBS, T_SCORED, T_HIDDEN, S_EOS, S_MAX, S_CANCEL, S_SCORED,
                         S_POINTED, D_KV_DISCARDED, E_FRAME, EXIT_WORKER)

E_BUSY = 13
FEAT_SCORE_IN_SLOT = 1
FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FAIL", msg, flush=True)
    return cond


class SlotWorker:
    def __init__(self, cfg, model, slots=None, threads=2, binary=None, extra=()):
        argv = cfg.run + [binary or cfg.bin, "-m", model, "-t", str(threads)]
        if cfg.kernel:
            argv += ["--kernel", cfg.kernel]
        argv += shlex.split(cfg.engine_args) + list(extra) + ["--worker"]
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
        # 36 / 76 bytes, + u32 slots with --slots, + u32 features with more than one
        n = len(self.ready)
        self.features = struct.unpack("<I", self.ready[-4:])[0] if n in (44, 84) else 0
        self.slots = struct.unpack("<I", self.ready[(-8 if n in (44, 84) else -4):][:4])[0] if n in (40, 44, 80, 84) else 1

    def scores_in_slot(self):
        return self.slots > 1 and self.features & FEAT_SCORE_IN_SLOT != 0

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


def reference(cfg, model, reqs, extra=()):
    w = SlotWorker(cfg, model, extra=extra)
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
        check(w.slots == slots and len(w.ready) in (40, 44), "READY slots field (%d slots)" % slots)
        check(len(w.ready) == 40 or w.features == FEAT_SCORE_IN_SLOT, "READY features %#x" % w.features)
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
    # busy slot, slot out of range, SCORE while busy: refused, or run in its
    # own slot by an engine that says so in READY (then a SCORE for the busy
    # slot is refused)
    in_slot = w.scores_in_slot()
    w.gen(0, [seg_text(long_text)], max_tokens=30)
    w.gen(0, [seg_text(b"x")], max_tokens=3)
    w.send(frame(T_SCORE, score_payload([seg_text(b"a")], [([], [[seg_tokens([5])]])]), reserved=1))
    if in_slot:
        w.send(frame(T_SCORE, score_payload([seg_text(b"a")], [([], [[seg_tokens([5])]])]), reserved=0))
    w.gen(3, [seg_text(b"x")], max_tokens=3)
    errs, dones, scored = [], set(), 0
    want_dones = {0, 1} if in_slot else {0}
    want_errs = [(0, E_BUSY), (0, E_BUSY), (0, E_FRAME)] if in_slot else [(0, E_BUSY), (1, E_BUSY), (0, E_FRAME)]
    while len(errs) < 3 or dones != want_dones:
        t, s, p = w.read()
        if t == T_ERROR:
            errs.append((s, struct.unpack("<I", p[:4])[0]))
        elif t == T_DONE:
            check(s in want_dones, "DONE for slot %d" % s)
            check(s != 1 or struct.unpack("<I", p[:4])[0] == S_SCORED, "SCORE in slot 1: DONE %r" % p[:4])
            dones.add(s)
        elif t == T_SCORED:
            check(s == 1, "SCORED for slot %d" % s)
            scored += 1
    check(sorted(errs) == sorted(want_errs), "errors: %r" % errs)
    check(scored == (1 if in_slot else 0), "SCORED frames: %d" % scored)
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
    models = [(os.path.join(cfg.models, "synth-q1-q4k.asmbin"), cfg.bin)]
    if cfg.q35_models:
        models.append((os.path.join(cfg.q35_models, "synth-q1-v3.asmbin"), cfg.q35_bin or cfg.bin))
    for model, binary in models:
        check(os.path.exists(model), "missing " + model)
        w = SlotWorker(cfg, model, 4, binary=binary)
        check(len(w.ready) in (40, 80) and w.ready[-4:] == struct.pack("<I", 1), "%s: READY slots %r" % (model, w.ready[-4:]))
        w.gen(0, [seg_tokens([5, 6])], max_tokens=3)
        r = w.collect([0])[0]
        check(r.get("kind") == "done", "%s: request" % model)
        w.gen(1, [seg_tokens([5, 6])], max_tokens=3)
        check(w.collect([0])[0].get("code") == E_FRAME, "%s: slot 1 refused" % model)
        check(w.stop() == 0, "%s: exit" % model)


def run_mixed(cfg, w, reqs, slots, start_after):
    """Requests in order onto free slots; another starts whenever a running
    one has sent start_after tokens, or when none runs -> {request: result}"""
    pending = list(range(len(reqs)))
    busy, done, free = {}, {}, list(range(slots))
    def start():
        s, i = free.pop(0), pending.pop(0)
        r = dict(reqs[i])
        w.gen(s, r.pop("segs"), **r)
        busy[s] = i
    start()
    while busy:
        f = w.read()
        assert f is not None, "EOF"
        t, s, p = f
        d = done.setdefault(busy[s], dict(raw=b"", ids=[]))
        if t in (T_TOKEN, T_LOGPROBS):
            d["raw"] += bytes([t]) + p
            if t == T_TOKEN:
                d["ids"].append(1)
                if len(d["ids"]) == start_after and pending and free:
                    start()
        elif t in (T_DONE, T_ERROR):
            if t == T_DONE:
                stop, flags, npr, ngen, pre, dec, pos, mseq = struct.unpack("<IIIIQQII", p)
                d.update(kind="done", stop=stop, n_gen=ngen, n_prompt=npr, pos=pos)
            else:
                d.update(kind="error")
            del busy[s]
            free.append(s)
            if pending and not busy:
                start()
    return done


def g_long(cfg):
    # synth-s3 (context 4096, GQA ratio 1) and synth-s1 (ratio 2): prompts
    # of 1 to ~900 tokens, replies that cross position 512, 16 at once
    words = b"alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
    for model, ctx in (("synth-s3-v2.asmbin", "4096"), ("synth-s1-v2.asmbin", "512")):
        n = 16 if model.startswith("synth-s3") else 6
        reqs = []
        for i in range(n):
            text = words * (1 + (i * 7) % 13) if model.startswith("synth-s3") else words * (1 + i)
            text = text[: 30 + (i * 397) % 2600] if model.startswith("synth-s3") else text[: 20 + 40 * i]
            kw = dict(max_tokens=(20 + i * 37) % 160 + 5)
            if i % 3 == 1:
                kw.update(temp=0.9, top_p=0.8, seed=1000 + i)
            if i % 5 == 2:
                kw.update(top_n=2)
            segs = [seg_text(text)] if i % 4 else [seg_tokens([5 + i])]
            reqs.append(dict(segs=segs, **kw))
        if model.startswith("synth-s3"):
            # a long prompt that ends past 512, and a reply that crosses it
            reqs.append(dict(segs=[seg_text(words * 40)], max_tokens=40))
            reqs.append(dict(segs=[seg_text(words * 9)], max_tokens=200))
        else:
            reqs.append(dict(segs=[seg_text(words * 5)], max_tokens=600))   # context full
        extra = ("-c", ctx)
        ref = reference(cfg, model, reqs, extra)
        if model.startswith("synth-s3"):
            check(any(r["n_prompt"] + r["n_gen"] > 600 for r in ref), "%s: no request past 512" % model)
        else:
            check(any(r.get("stop") == 3 for r in ref), "%s: no request filled the context" % model)
        for slots, threads in ((16, 2), (3, 1)):
            w = SlotWorker(cfg, model, slots, threads, extra=extra)
            n = min(slots, len(reqs))
            for i in range(n):
                r = dict(reqs[i])
                w.gen(i, r.pop("segs"), **r)
            res = w.collect(list(range(n)))
            for i in range(n):
                same("%s slots %d, together, request %d" % (model, slots, i), res[i], ref[i])
            done = run_mixed(cfg, w, reqs, slots, 2)
            for i in range(len(reqs)):
                same("%s slots %d, joining, request %d" % (model, slots, i), done.get(i, {}), ref[i])
            check(w.stop() == 0, "%s slots %d: exit" % (model, slots))


def g_real(cfg):
    if not cfg.real_model:
        print("  (no --real-model)")
        return
    reqs = requests()
    reqs.append(dict(segs=template_segments(b"Write a short poem about the sea."), max_tokens=30))
    reqs.append(dict(segs=template_segments(b"What is 17 times 23? " * 30), max_tokens=10))
    extra = ("-c", "2048")
    ref = reference(cfg, cfg.real_model, reqs, extra)
    w = SlotWorker(cfg, cfg.real_model, 4, 2, extra=extra)
    done = run_mixed(cfg, w, reqs, 4, 3)
    for i in range(len(reqs)):
        same("real model, 4 slots, request %d" % i, done.get(i, {}), ref[i])
    check(w.stop() == 0, "real model: exit")


def exclusive_run(w, ftype, payload, slot):
    """SCORE or POINT on a slot -> (frames for it in order, DONE payload)"""
    w.send(frame(ftype, payload, reserved=slot))
    got = []
    while True:
        t, s, p = w.read()
        check(s == slot, "frame for slot %d, sent on %d" % (s, slot))
        if t in (T_DONE, T_ERROR):
            return got, (t, p[:16])
        got.append((t, p))


def g_exclusive(cfg):
    """SCORE and POINT on a slot other than 0, with the slots free: the same
    bytes as a worker without --slots, every frame carrying that slot; then
    a GENERATE on another slot works. CANCEL of a long SCORE on its own slot
    ends it (stop 4)."""
    model = "synth-s1-v2.asmbin"
    sp = score_payload([seg_text(b"the quick brown")], [([seg_tokens([7])], [[seg_tokens([4])], [seg_text(b"ab")]]),
                                                        ([], [[seg_tokens([9, 10, 11])]])])
    pp = point_payload([seg_tokens([1, 2, 3])], [[[seg_tokens([4])], [seg_text(b"ab")]], [[seg_tokens([7, 8])]]])
    ref = SlotWorker(cfg, model)
    want_s = exclusive_run(ref, T_SCORE, sp, 0)
    want_p = exclusive_run(ref, T_POINT, pp, 0)
    gref = reference(cfg, model, [dict(segs=[seg_text(b"hello world")], max_tokens=12)])[0]
    check(ref.stop() == 0, "exclusive: reference exit")
    w = SlotWorker(cfg, model, 3)
    check(exclusive_run(w, T_SCORE, sp, 2) == want_s, "SCORE on slot 2 != without slots")
    check(exclusive_run(w, T_POINT, pp, 1) == want_p, "POINT on slot 1 != without slots")
    w.gen(1, [seg_text(b"hello world")], max_tokens=12)
    same("GENERATE after SCORE and POINT", w.collect([1])[1], gref)
    long_cands = [[seg_tokens([5 + (i % 50)] * 30)] for i in range(30)]
    w.send(frame(T_SCORE, score_payload([seg_text(b"x" * 100)], [([], long_cands)]), reserved=2))
    w.send(frame(T_CANCEL, reserved=2))
    got, (t, p) = [], (None, b"")
    while True:
        t, s, p = w.read()
        check(s == 2, "SCORE cancel: frame for slot %d" % s)
        if t in (T_DONE, T_ERROR):
            break
    check(t == T_DONE and struct.unpack("<I", p[:4])[0] == S_CANCEL, "SCORE on slot 2 cancelled: %r" % ((t, p[:8]),))
    check(w.stop() == 0, "exclusive: exit")


WORDS = b"alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "


def decisions(long_prefix=WORDS * 6):
    """SCORE and POINT requests of every shape -> [(frame type, payload)]:
    prefixes long enough for prompt chunks, none, a first group that adds no
    tokens (its logits from the prefix's last pass), candidates of one and of
    several tokens, marks one token apart and many tokens apart."""
    lp = long_prefix
    return [
        (T_SCORE, score_payload([seg_text(b"the quick brown")],
                                [([seg_tokens([7])], [[seg_tokens([4])], [seg_text(b"ab")]]),
                                 ([seg_tokens([8])], [[seg_tokens([9, 10, 11])]])])),
        (T_SCORE, score_payload([seg_text(lp)],
                                [([seg_text(WORDS)], [[seg_tokens([5, 6, 7, 8, 9])], [seg_tokens([1000])],
                                                      [seg_text(b" lambda mu")]]),
                                 ([seg_tokens([42] * 40)], [[seg_tokens([3] * 6)], [seg_tokens([11])]]),
                                 ([seg_tokens([77])], [[seg_tokens([12, 13])]])])),
        (T_SCORE, score_payload([], [([seg_text(lp)], [[seg_tokens([5])], [seg_tokens([6, 7, 8])]])])),
        (T_SCORE, score_payload([seg_text(lp)], [([], [[seg_tokens([5])], [seg_tokens([6, 7])]]),
                                                 ([seg_text(b"x y")], [[seg_tokens([9])]])])),
        (T_POINT, point_payload([seg_tokens([1, 2, 3])], [[[seg_tokens([4])], [seg_text(b"ab")]],
                                                          [[seg_tokens([7, 8])]]])),
        (T_POINT, point_payload([seg_text(lp)], [[[seg_text(WORDS)], [seg_tokens([5])], [seg_tokens([9] * 30)]],
                                                 [[seg_tokens([6, 7])], [seg_text(WORDS * 2)]]])),
        (T_POINT, point_payload([], [[[seg_text(lp)], [seg_tokens([8, 9])]]])),
    ]


def decision_refs(cfg, model, decs, extra=()):
    """Each SCORE / POINT alone on a worker without --slots -> [result]"""
    w = SlotWorker(cfg, model, extra=extra)
    out = []
    for ftype, payload in decs:
        frames, (t, p) = exclusive_run(w, ftype, payload, 0)
        check(t == T_DONE, "decision reference %d: ERROR %r" % (len(out), p))
        out.append(dict(kind="done" if t == T_DONE else "error", frames=frames, done=p))
    check(w.stop() == 0, "decision reference worker exit")
    return out


def run_items(w, items, slots, start_after=2, together=False, lead=0):
    """Items, ("gen", request) or ("dec", (frame type, payload)), in order
    onto free slots -> {item: result}. The first `lead` items (GENERATEs)
    start at once and the others wait until each of them has sent a token,
    then as many start as there are free slots; after that one starts
    (all, with together) whenever a GENERATE has sent start_after tokens, a
    SCORE or POINT has sent its first frame, or an item ends."""
    pending = list(range(len(items)))
    busy, res, free = {}, {}, list(range(slots))

    def start():
        s, i = free.pop(0), pending.pop(0)
        kind, req = items[i]
        if kind == "gen":
            r = dict(req)
            w.gen(s, r.pop("segs"), **r)
        else:
            w.send(frame(req[0], req[1], reserved=s))
        busy[s] = i
        res[i] = dict(raw=b"", ids=[], frames=[])

    def fill(all_free):
        while pending and free:
            start()
            if not all_free:
                break

    for _ in range(lead):
        start()
    waiting = lead > 0
    if not waiting:
        fill(together)
    while busy:
        f = w.read()
        assert f is not None, "EOF"
        t, s, p = f
        assert s in busy, "frame 0x%x for idle slot %d" % (t, s)
        d = res[busy[s]]
        trigger = False
        if t in (T_TOKEN, T_LOGPROBS):
            d["raw"] += bytes([t]) + p
            if t == T_TOKEN:
                d["ids"].append(struct.unpack("<I", p[:4])[0])
                trigger = len(d["ids"]) == start_after
        elif t in (T_SCORED, T_HIDDEN):
            d["frames"].append((t, p))
            trigger = len(d["frames"]) == 1
        elif t in (T_DONE, T_ERROR):
            if t == T_DONE:
                stop, flags, npr, ngen, pre, dec, pos, mseq = struct.unpack("<IIIIQQII", p)
                d.update(kind="done", stop=stop, flags=flags, n_gen=ngen, n_prompt=npr, pos=pos, done=p[:16])
            else:
                d.update(kind="error", code=struct.unpack("<I", p[:4])[0], done=p[:16])
            del busy[s]
            free.append(s)
            trigger = True
        else:
            raise AssertionError("unexpected frame 0x%x" % t)
        if waiting:
            if all(res[j]["ids"] or res[j].get("kind") for j in range(lead)):
                waiting = False
                fill(True)
        elif trigger or not busy:
            fill(together)
    return res


def same_item(tag, item, got, ref):
    if item[0] == "gen":
        same(tag, got, ref)
        return
    for k in ("kind", "frames", "done"):
        if not check(got.get(k) == ref.get(k), "%s: %s differs (%d / %d frames, DONE %r / %r)" % (
                tag, k, len(got.get("frames", [])), len(ref.get("frames", [])),
                got.get("done", b"").hex(), ref.get("done", b"").hex())):
            return
    want = S_SCORED if item[1][0] == T_SCORE else S_POINTED
    check(got.get("stop") == want and got.get("pos") == 0, "%s: stop %r pos %r" % (tag, got.get("stop"), got.get("pos")))


def mix_case(cfg, model, gens, decs, cases, extra=()):
    """gens + decs against their references in each (slots, threads, how)"""
    gref = reference(cfg, model, gens, extra)
    dref = decision_refs(cfg, model, decs, extra)
    for slots, threads, how in cases:
        w = SlotWorker(cfg, model, slots, threads, extra=extra)
        if not check(w.scores_in_slot(), "%s: READY features %#x" % (model, w.features)):
            w.stop()
            return
        if how == "beside":      # two long GENERATEs first, the decisions while they run
            items = [("gen", g) for g in gens] + [("dec", d) for d in decs]
            res = run_items(w, items, slots, lead=len(gens))
        elif how == "staggered":  # GENERATEs and decisions interleaved
            items = []
            for i in range(max(len(gens), len(decs))):
                items += [("gen", gens[i])] if i < len(gens) else []
                items += [("dec", decs[i])] if i < len(decs) else []
            res = run_items(w, items, slots, start_after=2)
        else:                     # decisions only, all at once
            items = [("dec", d) for d in decs]
            res = run_items(w, items, slots, together=True)
        for i, it in enumerate(items):
            ref = gref[gens.index(it[1])] if it[0] == "gen" else dref[decs.index(it[1])]
            same_item("%s slots %d, %s, %s %d" % (model, slots, how, it[0], i), it, res.get(i, {}), ref)
        check(w.stop() == 0, "%s slots %d %s: exit" % (model, slots, how))


def g_decide(cfg):
    """SCORE and POINT in slots beside generating ones: the bytes of the same
    request on a worker without --slots; CANCEL of one in its slot (during
    its prefix, between candidates, between marks) leaving the others alone;
    busy slots; EOF while one runs."""
    probe = SlotWorker(cfg, "synth-s1-v2.asmbin", 2)
    in_slot = probe.scores_in_slot()
    probe.stop()
    if not in_slot:
        print("  (engine runs SCORE and POINT only alone: READY features %#x)" % probe.features)
        return
    gens = [dict(segs=[seg_text(b"hello world")], max_tokens=40),
            dict(segs=template_segments(b"Count to ten"), max_tokens=30, temp=0.8, top_p=0.9, seed=3, top_n=2),
            dict(segs=[seg_tokens([5, 6, 7])], max_tokens=12)]
    decs = decisions()
    mix_case(cfg, "synth-s1-v2.asmbin", gens[:2], decs, ((6, 2, "beside"), (4, 1, "staggered"), (3, 2, "together")))
    mix_case(cfg, "synth-s2-v1.asmbin", gens[:2], decs[:2] + decs[4:6], ((4, 3, "staggered"),))
    # past 512 positions (chunked attention): long prefixes beside long GENERATEs
    long_decs = decisions(WORDS * 70)
    long_gens = [dict(segs=[seg_text(WORDS * 50)], max_tokens=60), dict(segs=[seg_tokens([9])], max_tokens=200)]
    mix_case(cfg, "synth-s3-v2.asmbin", long_gens, [long_decs[1], long_decs[5]], ((4, 2, "beside"),), ("-c", "4096"))

    # CANCEL in its slot while another generates
    model, extra = "synth-s3-v2.asmbin", ("-c", "4096")
    many_cands = score_payload([seg_text(WORDS)], [([seg_tokens([7])], [[seg_tokens([5 + i] * 8)] for i in range(40)])])
    many_marks = point_payload([seg_text(WORDS)], [[[seg_tokens([5 + i] * 6)] for i in range(60)]])
    long_score = score_payload([seg_text(WORDS * 70)], [([], [[seg_tokens([5])]])])
    short = decisions()
    gref = reference(cfg, model, [gens[0]], extra)[0]
    dref = decision_refs(cfg, model, [short[0], short[4]], extra)
    w = SlotWorker(cfg, model, 4, 2, extra=extra)
    w.gen(0, gens[0]["segs"], max_tokens=40)
    w.send(frame(T_SCORE, long_score, reserved=3))          # during its prefix
    w.send(frame(T_CANCEL, reserved=3))
    w.send(frame(T_SCORE, many_cands, reserved=2))          # after its first SCORED
    w.send(frame(T_POINT, many_marks, reserved=1))          # after its first HIDDEN
    res = {s: dict(raw=b"", frames=[]) for s in range(4)}
    left, sent = {0, 1, 2, 3}, set()
    while left:
        t, s, p = w.read()
        r = res[s]
        if t in (T_TOKEN, T_LOGPROBS):
            r["raw"] += bytes([t]) + p
        elif t in (T_SCORED, T_HIDDEN):
            r["frames"].append(t)
            if s not in sent:
                w.send(frame(T_CANCEL, reserved=s))
                sent.add(s)
        elif t == T_DONE:
            stop, flags, npr, ngen, pre, dec, pos, mseq = struct.unpack("<IIIIQQII", p)
            r.update(kind="done", stop=stop, flags=flags, n_gen=ngen, n_prompt=npr, pos=pos)
            left.discard(s)
        else:
            check(False, "cancel: frame 0x%x for slot %d" % (t, s))
            left.discard(s)
    same("decision cancel: slot 0", res[0], gref)
    for s, total, what in ((3, 1, "SCORE during its prefix"), (2, 40, "SCORE between candidates"),
                           (1, 60, "POINT between marks")):
        r = res[s]
        n = len(r["frames"])
        lo = 0 if s == 3 else 1
        check(r.get("stop") == S_CANCEL and r.get("flags") == D_KV_DISCARDED and r.get("pos") == 0
              and lo <= n < total and r.get("n_gen") == n,
              "cancel %s: %r, %d frames" % (what, {k: r.get(k) for k in ("stop", "flags", "pos", "n_gen")}, n))
    check(res[3]["frames"] == [], "cancel during the prefix: %d frames" % len(res[3]["frames"]))
    # the cancelled slots answer the next ones as before
    frames, done = exclusive_run(w, T_SCORE, short[0][1], 3)
    check(frames == dref[0]["frames"] and done[1] == dref[0]["done"], "SCORE on slot 3 after a cancel")
    frames, done = exclusive_run(w, T_POINT, short[4][1], 2)
    check(frames == dref[1]["frames"] and done[1] == dref[1]["done"], "POINT on slot 2 after a cancel")
    # busy: a SCORE or a GENERATE for a slot with a SCORE running; CANCEL of
    # an idle slot; then EOF while the SCORE runs
    w.send(frame(T_SCORE, long_score, reserved=1))
    w.send(frame(T_SCORE, short[0][1], reserved=1))
    w.gen(1, [seg_text(b"x")], max_tokens=3)
    w.send(frame(T_POINT, short[4][1], reserved=1))
    w.send(frame(T_CANCEL, reserved=3))
    errs = []
    while len(errs) < 3:
        t, s, p = w.read()
        check(t == T_ERROR and s == 1, "busy: frame 0x%x for slot %d" % (t, s))
        if t == T_ERROR:
            errs.append(struct.unpack("<I", p[:4])[0])
    check(errs == [E_BUSY] * 3, "busy: errors %r" % errs)
    w.p.stdin.close()
    stops = {}
    while True:
        f = w.read()
        if f is None:
            break
        if f[0] == T_DONE:
            stops[f[1]] = struct.unpack("<I", f[2][:4])[0]
    check(stops == {1: S_CANCEL}, "EOF during a SCORE: %r" % stops)
    check(w.p.wait(cfg.timeout) == 0, "EOF during a SCORE: exit status")


def g_fuzz(cfg):
    """Mutated GENERATE / SCORE / POINT frames, CANCELs, slot numbers in and
    out of range, lying lengths and garbage, sent to a 4-slot worker without
    waiting for answers: every frame it sends must be well formed and name
    one of its slots, it must exit 0 or 5, and at EOF (exit 0) no request
    may be left without its DONE or ERROR."""
    rng = random.Random(cfg.seed)
    model = "synth-s1-v2.asmbin"
    gbases = [
        generate_payload([seg_chat(b"Hello!")], max_tokens=3),
        generate_payload(template_segments(b"Hi there"), max_tokens=12, temp=0.7, seed=9),
        generate_payload([seg_tokens([1, 2, 3, 151644]), seg_text(b"abc" * 30)], max_tokens=20),
        generate_payload([seg_text("\u00fc".encode() * 5), seg_chat(b"x")], max_tokens=1, think=True),
        generate_payload([seg_chat(b"Hello!")], max_tokens=6, top_n=3, bias=[(5, 1.0), (6, -2.0)]),
        generate_payload([seg_text(b"abc")], max_tokens=0),
    ]
    sbases = [score_payload([seg_tokens([1, 2, 3])], [([], [[seg_tokens([4])], [seg_text(b"ab")]])])]
    pbases = [point_payload([seg_tokens([1, 2, 3])], [[[seg_tokens([4])], [seg_text(b"ab")]]])]
    types = (T_READY, T_TOKEN, T_DONE, T_ERROR, T_SCORED, T_LOGPROBS, T_HIDDEN)
    w, last, stats = None, {}, dict(frames=0, done=0, errors=0, exits=0)

    def drain(timeout):
        while True:
            try:
                f = w.read(timeout=timeout)
            except TimeoutError:
                return True
            if f is None:
                return False
            t, slot, p = f
            if not check(t in types and slot < 4, "fuzz: frame type 0x%x slot %d" % (t, slot)):
                return False
            last[slot] = t
            if t == T_DONE:
                stats["done"] += 1
            elif t == T_ERROR:
                stats["errors"] += 1

    for i in range(cfg.fuzz_iters):
        if w is None:
            w = SlotWorker(cfg, model, 4, 2, extra=("-c", rng.choice(["64", "300", "512"])))
            last = {}
        slot = rng.choice([0, 1, 2, 3, 3, 4, 0x8000])
        k = rng.random()
        if k < 0.40:
            p = rng.choice(gbases)
            data = frame(T_GENERATE, mutate(rng, p) if rng.random() < 0.5 else p, reserved=slot)
        elif k < 0.55:
            data = frame(T_CANCEL, reserved=slot)
        elif k < 0.65:
            data = frame(rng.choice([T_SCORE, T_POINT]), mutate(rng, rng.choice(sbases + pbases)), reserved=slot)
        elif k < 0.75:
            data = frame(rng.choice([0, 2, 3, 0x81, 0xFF]), rng.choice(gbases), reserved=slot)
        elif k < 0.85:
            p = rng.choice(gbases)
            data = frame(T_GENERATE, p, reserved=slot, length=rng.choice([0, len(p) - 1, len(p) + 1, 65537]))
        else:
            data = bytes(rng.randrange(256) for _ in range(rng.randint(1, 48)))
        try:
            w.send(data)
            alive = drain(0.05 if rng.random() < 0.8 else 0.5)
        except (BrokenPipeError, OSError):
            alive = False
        if alive and rng.random() < 0.04:
            w.p.stdin.close()
            alive = drain(cfg.timeout)
        if not alive:
            try:
                w.p.stdin.close()
            except OSError:
                pass
            try:
                while w.read(timeout=cfg.timeout) is not None:
                    pass
            except (AssertionError, TimeoutError):
                pass
            rc = w.p.wait(cfg.timeout)
            stats["exits"] += 1
            if not check(rc in (0, EXIT_WORKER), "fuzz iter %d: exit status %d, input %s" % (i, rc, data.hex())):
                break
            if rc == 0:
                hanging = [s for s, t in last.items() if t in (T_TOKEN, T_LOGPROBS)]
                check(not hanging, "fuzz iter %d: EOF left slots %r without DONE" % (i, hanging))
            w.errf.close()
            w = None
    if w is not None:
        w.p.stdin.close()
        drain(cfg.timeout)
        check(w.p.wait(cfg.timeout) == 0, "fuzz: final exit")
        hanging = [s for s, t in last.items() if t in (T_TOKEN, T_LOGPROBS)]
        check(not hanging, "fuzz: EOF left slots %r without DONE" % hanging)
    print("  fuzz: %d inputs, %d DONE, %d ERROR, %d process exits" % (cfg.fuzz_iters, stats["done"],
                                                                     stats["errors"], stats["exits"]))


GROUPS = [("equal", g_equal), ("cancel", g_cancel), ("unsupported", g_unsupported), ("long", g_long),
          ("real", g_real), ("exclusive", g_exclusive), ("decide", g_decide), ("fuzz", g_fuzz)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--group", default="")
    ap.add_argument("--q35-models", default="", help="the Qwen3.5 fixtures (one slot)")
    ap.add_argument("--q35-bin", default="", help="binary for the Qwen3.5 fixtures (x86: the qwen35 build)")
    ap.add_argument("--kernel", default="il8mmla", help='--kernel for the engine; "" for none (x86)')
    ap.add_argument("--engine-args", default="", help='more engine arguments for every worker (x86: "--fast-prompt")')
    ap.add_argument("--real-model", default="", help="a real Qwen3 Q8_0 .asmbin for group real")
    ap.add_argument("--fuzz-iters", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    cfg = ap.parse_args()
    cfg.run = shlex.split(cfg.run)
    cfg.bin = os.path.abspath(cfg.bin)
    cfg.models = os.path.abspath(cfg.models)
    cfg.q35_models = os.path.abspath(cfg.q35_models) if cfg.q35_models else ""
    cfg.q35_bin = os.path.abspath(cfg.q35_bin) if cfg.q35_bin else ""
    cfg.real_model = os.path.abspath(cfg.real_model) if cfg.real_model else ""
    if cfg.kernel == "il8mmla":
        probe = subprocess.run(cfg.run + [cfg.bin, "--kernel", "il8mmla", "-m", "/nonexistent"],
                               capture_output=True)
        if b"i8mm" in probe.stderr:
            print("SKIP  il8mmla (CPU without i8mm): every group with the kernel the binary picks")
            cfg.kernel = ""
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

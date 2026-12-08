#!/usr/bin/env python3
"""Speculative decoding (SPEC frames, aarch64/DESIGN.md "Speculative
decoding"): greedy generation that verifies a draft's tokens must give the
target's own tokens.

For every prompt the target alone (GENERATE, temperature 0) and the target
verifying a draft model's tokens (SPEC) must emit the same token ids and stop
for the same reason. --perturb N also replaces every N-th draft token, so
that verify passes end at every place in a run of drafts (with --draft equal
to --target every other draft is accepted). --pmin P: the draft stops at a
token it gives a probability below P. Prints speed and acceptance.

  spec_test.py --engine ENGINE --target T --draft D [--threads N] [-k K]
               [--max N] [--engine-args ARGS] [--draft-engine ENGINE2]
               [--perturb N] [--pmin P] [--reps N] [--prompt TEXT ...]
               [--run 'qemu-aarch64 -cpu max'] [--ids-out FILE] [--adapt]
"""
import argparse, struct, subprocess, sys, time

T_GEN, T_CANCEL, T_SPEC = 1, 2, 5
T_READY, T_TOKEN, T_DONE, T_ERROR, T_SPECD = 0x81, 0x82, 0x83, 0x84, 0x88
SEG_TOKENS, SEG_TEXT, SEG_CHAT = 1, 2, 3
F_RESET, F_THINK, F_PROMPT, F_DRAFT = 1, 2, 4, 8

PROMPTS = [
    "Explain how a CPU cache works in 3 concise sentences.",
    "Extract the names and ages as JSON: Alice is 31, Bob is 27 and Carol turned 45 last week.",
    "List five uses of copper, one per line.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Summarize: The meeting moved to Thursday at 3pm because the projector in room B is broken.",
    "What is the capital of Australia? Answer in one word.",
]


class Worker:
    def __init__(self, engine, model, threads, extra, run=()):
        cmd = list(run) + [engine, "-m", model, "--worker"] + extra
        if threads:
            cmd += ["-t", str(threads)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        typ, pl = self.read()
        if typ != T_READY:
            raise SystemExit("no READY from %s" % model)
        self.ready = struct.unpack_from("<9I", pl)

    def send(self, typ, payload):
        self.p.stdin.write(struct.pack("<IBBH", len(payload), 1, typ, 0) + payload)
        self.p.stdin.flush()

    def read(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            raise SystemExit("worker closed its output")
        n, ver, typ, _ = struct.unpack("<IBBH", h)
        return typ, self.p.stdout.read(n)

    def close(self):
        self.p.stdin.close()
        return self.p.wait(timeout=60)


def segs_bytes(segs):
    b = b""
    for kind, data in segs:
        if kind == SEG_TOKENS:
            b += struct.pack("<II", kind, len(data)) + b"".join(struct.pack("<I", t) for t in data)
        else:
            b += struct.pack("<II", kind, len(data)) + data
    return b


def generate(w, segs, max_tokens):
    pl = struct.pack("<IIffQII", F_RESET, max_tokens, 0.0, 1.0, 0, len(segs), 0) + segs_bytes(segs)
    w.send(T_GEN, pl)
    toks, first = [], None
    while True:
        typ, p = w.read()
        if typ == T_TOKEN:
            toks.append(struct.unpack_from("<I", p)[0])
            if first is None:
                first = time.monotonic()
        elif typ == T_DONE:
            d = struct.unpack_from("<IIII", p)
            return toks, d[0], first or time.monotonic(), time.monotonic()
        else:
            raise SystemExit("GENERATE: frame %#x %r" % (typ, p))


def spec(w, flags, max_tokens, keep, segs, pmin=0.0):
    pl = struct.pack("<IIIfQII", flags, max_tokens, keep, pmin, 0, len(segs), 0) + segs_bytes(segs)
    w.send(T_SPEC, pl)
    toks = []
    while True:
        typ, p = w.read()
        if typ == T_TOKEN:
            toks.append(struct.unpack_from("<I", p)[0])
        elif typ == T_SPECD:
            stop, nout, acc, pos, pend, ngen = struct.unpack_from("<6I", p)
            ids = list(struct.unpack_from("<%dI" % ((len(p) - 24) // 4), p, 24))
            if flags & F_DRAFT == 0 and nout != len(toks):
                raise SystemExit("SPECD says %d tokens, %d TOKEN frames" % (nout, len(toks)))
            return toks, stop, nout, acc, pos, pend, ids
        elif typ == T_ERROR:
            code, n = struct.unpack_from("<II", p)
            raise SystemExit("SPEC error %d: %s" % (code, p[8:8 + n].decode()))
        else:
            raise SystemExit("SPEC: frame %#x" % typ)


class Adapt:
    """server/spec.go adaptK: drafts per round by measured time per token."""
    CANDS = [0, 1, 2, 3, 4, 6, 8, 12, 15]

    def __init__(self):
        self.cost, self.n, self.round, self.every, self.best, self.up = {}, {}, 0, 0, None, False
        self.trial, self.left, self.next = 0, 0, 0

    def pick(self, kmax):
        c = [k for k in self.CANDS if k <= kmax]
        if c[-1] != kmax:
            c.append(kmax)
        for k in c:
            if self.n.get(k, 0) < 2:
                return k
        if self.left:
            self.left -= 1
            return self.trial
        best = min(range(len(c)), key=lambda i: (self.cost[c[i]], i))
        if self.every == 0 or c[best] != self.best:
            self.every, self.best = 8, c[best]
        self.round += 1
        if self.round >= self.every:
            self.round = 0
            self.every = min(2 * self.every, 128)
            self.next += 1
            nxt = (best + 1 + self.next % (len(c) - 1)) % len(c)
            self.trial, self.left = c[nxt], 2
            return self.trial
        return c[best]

    def record(self, k, dt, emitted):
        if emitted < 1:
            return
        x = dt / emitted
        self.cost[k] = x if k not in self.cost else 0.8 * self.cost[k] + 0.2 * x
        self.n[k] = self.n.get(k, 0) + 1


def spec_generate_adapt(tw, dw, segs, max_tokens, kmax_cfg, ad, pmin=0.0):
    """The server's loop: the draft reads lazily, k chosen per round."""
    out, rounds, proposed, accepted = [], 0, 0, 0
    toks, stop, _, kmax, tpos, pend, _ = spec(tw, F_RESET | F_PROMPT, max_tokens, 0, segs)
    first = time.monotonic()
    out += toks
    if stop:
        return out, stop, first, time.monotonic(), 0, 0, 0
    p0, kmax, dpos = tpos, min(kmax_cfg, kmax), None
    while True:
        k = ad.pick(kmax) if kmax else 0
        t0 = time.monotonic()
        ids, steady = [], k == 0
        if k:
            if dpos is None:
                _, _, _, _, dpos, _, ids = spec(dw, F_RESET | F_PROMPT | F_DRAFT, k, 0,
                                                segs + [(SEG_TOKENS, out[:tpos - p0 + 1])], pmin)
            else:
                keep = min(dpos, tpos)
                steady = tpos - keep < 2
                _, _, _, _, dpos, _, ids = spec(dw, F_DRAFT, k, keep, [(SEG_TOKENS, out[keep - p0: tpos - p0 + 1])], pmin)
        rounds += 1
        proposed += len(ids)
        toks, stop, nout, acc, tpos, pend, _ = spec(tw, 0, 0, 0, [(SEG_TOKENS, ids)])
        accepted += acc
        out += toks
        if stop:
            break
        if kmax and steady:
            ad.record(k, time.monotonic() - t0, nout)
    return out, stop, first, time.monotonic(), rounds, proposed, accepted


def spec_generate(tw, dw, segs, max_tokens, k, perturb=0, pmin=0.0):
    out, rounds, proposed, accepted = [], 0, 0, 0
    toks, stop, _, kmax, tpos, pend, _ = spec(tw, F_RESET | F_PROMPT, max_tokens, 0, segs)
    first = time.monotonic()
    out += toks
    if stop:
        return out, stop, first, time.monotonic(), 0, 0, 0
    p0 = tpos
    k = min(k, kmax)  # 0: the target cannot check drafts (it generates alone)
    ids, dpos = [], 0
    if k:
        _, _, _, _, dpos, _, ids = spec(dw, F_RESET | F_PROMPT | F_DRAFT, k, 0, segs + [(SEG_TOKENS, [pend])], pmin)
    while True:
        rounds += 1
        if perturb:
            ids = [(t + 1) % 256 if (rounds + i) % perturb == 0 else t for i, t in enumerate(ids)]
        proposed += len(ids)
        toks, stop, nout, acc, tpos, pend, _ = spec(tw, 0, 0, 0, [(SEG_TOKENS, ids)])
        if nout != acc + 1 and not stop:
            raise SystemExit("emitted %d with %d accepted" % (nout, acc))
        accepted += acc
        out += toks
        if stop:
            break
        if tpos != p0 + len(out) - 1 or pend != out[-1]:
            raise SystemExit("target position %d / pending %d after %d tokens" % (tpos, pend, len(out)))
        if not k:
            continue
        keep = min(dpos, tpos)
        feed = out[keep - p0: tpos - p0 + 1]
        _, _, _, _, dpos, _, ids = spec(dw, F_DRAFT, k, keep, [(SEG_TOKENS, feed)], pmin)
    return out, stop, first, time.monotonic(), rounds, proposed, accepted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--draft-engine")
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("-k", type=int, default=4)
    ap.add_argument("--max", type=int, default=128)
    ap.add_argument("--engine-args", default="")
    ap.add_argument("--run", default="", help="runner prefix, e.g. 'qemu-aarch64 -cpu max'")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--perturb", type=int, default=0)
    ap.add_argument("--pmin", type=float, default=0.0)
    ap.add_argument("--adapt", action="store_true", help="pick k per round by measured time (as the server)")
    ap.add_argument("--prompt", action="append")
    ap.add_argument("--ids-out", help="write the token ids of every answer (one line per prompt) here")
    a = ap.parse_args()
    extra = a.engine_args.split()
    run = a.run.split()
    tw = Worker(a.engine, a.target, a.threads, extra, run)
    dw = Worker(a.draft_engine or a.engine, a.draft, a.threads, extra, run)
    prompts = a.prompt or PROMPTS
    fails = 0
    ad = Adapt()
    ids_lines = []
    tot = {"alone": 0.0, "spec": 0.0, "n": 0, "prop": 0, "acc": 0}
    for pr in prompts:
        segs = [(SEG_CHAT, pr.encode())]
        da_l, ds_l = [], []
        for _ in range(a.reps):
            ta, sa, fa, ea = generate(tw, segs, a.max)
            if a.adapt:
                ts, ss, fs, es, rounds, prop, acc = spec_generate_adapt(tw, dw, segs, a.max, a.k, ad, a.pmin)
            else:
                ts, ss, fs, es, rounds, prop, acc = spec_generate(tw, dw, segs, a.max, a.k, a.perturb, a.pmin)
            da_l.append(ea - fa)
            ds_l.append(es - fs)
            if ta != ts or sa != ss:
                break
        da, ds = sorted(da_l)[len(da_l) // 2], sorted(ds_l)[len(ds_l) // 2]
        same = ta == ts and sa == ss
        ids_lines.append("%d:%s" % (sa, ",".join(map(str, ta))))
        if not same:
            fails += 1
            i = next((j for j in range(min(len(ta), len(ts))) if ta[j] != ts[j]), min(len(ta), len(ts)))
            print("MISMATCH at token %d: alone %s (stop %d) spec %s (stop %d)" % (i, ta[i:i + 4], sa, ts[i:i + 4], ss))
        n = max(len(ta) - 1, 1)
        print("%-4s n=%3d stop=%d alone %7.2f tok/s  spec %7.2f tok/s  x%.2f  rounds %d accept %d/%d (%.0f%%)  | %s" % (
            "ok" if same else "FAIL", len(ta), sa, n / da, n / ds, da / ds, rounds, acc, prop,
            100.0 * acc / max(prop, 1), pr[:40]), flush=True)
        tot["alone"] += da
        tot["spec"] += ds
        tot["n"] += n
        tot["prop"] += prop
        tot["acc"] += acc
    print("TOTAL alone %.2f tok/s spec %.2f tok/s x%.2f accept %.1f%% %s" % (
        tot["n"] / tot["alone"], tot["n"] / tot["spec"], tot["alone"] / tot["spec"],
        100.0 * tot["acc"] / max(tot["prop"], 1), "PASS" if fails == 0 else "FAIL (%d)" % fails))
    if a.ids_out:
        with open(a.ids_out, "w") as f:
            f.write("\n".join(ids_lines) + "\n")
    if tw.close() != 0 or dw.close() != 0:
        print("worker exit status not 0")
        fails += 1
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

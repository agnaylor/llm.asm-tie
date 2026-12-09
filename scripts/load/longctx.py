#!/usr/bin/env python3
"""longctx.py -- long-context speed, memory and retrieval through the worker.

    longctx.py curve  --bin ENGINE --model FILE -c CTX [--depths 4096,16384,...]
    longctx.py needle --bin ENGINE --model FILE -c CTX --tokens N [--at 0.1,0.5,0.9]

Talks to `asm-llm --worker` (aarch64/DESIGN.md, "Worker mode") on its stdin
and stdout, so it measures what the server runs. Python 3 stdlib only.

curve: one conversation filled with text to each depth in turn. Each depth
is reached with GENERATE requests without RESET (--step tokens each, or one),
the last of which writes --gen tokens; DONE frames give the prompt tokens
read, their time and the decode time at that depth. VmHWM of the engine
process is read after each depth. Prompt tok/s of a depth is the speed of
reading the text added since the last one (each position attends to all
before it).

needle: one request (RESET) per position: a chat turn holding about --tokens
tokens of text with a sentence carrying a code at --at of the way through,
then a question about the code; the answer is checked for the code.

The text is --text (default: this repository's docs/*.md, repeated). Extra
engine arguments go after `--`, e.g. `-- --kv q8 --exact`.
"""
import argparse
import glob
import json
import os
import random
import struct
import subprocess
import sys
import time

T_GENERATE = 0x01
T_READY, T_TOKEN, T_DONE, T_ERROR = 0x81, 0x82, 0x83, 0x84
F_RESET = 1
SEG_TOKENS, SEG_TEXT = 1, 2
QWEN3 = dict(im_start=151644, im_end=151645, think_start=151667, think_end=151668, user=872,
             assistant=77091, nl=198, nl2=271)


class Worker:
    def __init__(self, argv):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.ready = self.read_ready()

    def read(self, n):
        b = b""
        while len(b) < n:
            c = self.p.stdout.read(n - len(b))
            if not c:
                raise EOFError("engine closed its output (exit %s)" % self.p.poll())
            b += c
        return b

    def frame(self):
        n, _, t, _ = struct.unpack("<IBBH", self.read(8))
        return t, self.read(n)

    def read_ready(self):
        t, p = self.frame()
        assert t == T_READY, t
        u = struct.unpack("<%dI" % (len(p) // 4), p)
        r = dict(vocab=u[1], max_seq=u[2], max_prompt=u[3], threads=u[7], ids=dict(QWEN3))
        if len(p) in (76, 80, 84):  # .asmbin v3 / Qwen3.5 GGUF: the template ids follow
            r["ids"] = dict(im_start=u[9], im_end=u[10], think_start=u[11], think_end=u[12], user=u[13],
                            assistant=u[14], nl=u[15], nl2=u[16])
        return r

    def generate(self, segs, max_tokens, reset):
        pay = struct.pack("<IIffQII", F_RESET if reset else 0, max_tokens, 0.0, 1.0, 0, len(segs), 0) + b"".join(segs)
        self.p.stdin.write(struct.pack("<IBBH", len(pay), 1, T_GENERATE, 0) + pay)
        self.p.stdin.flush()
        out = b""
        while True:
            t, p = self.frame()
            if t == T_TOKEN:
                n = struct.unpack_from("<I", p, 4)[0]
                out += p[8:8 + n]
            elif t == T_DONE:
                s, f, npr, ngen, pre, dec, pos, ms = struct.unpack("<IIIIQQII", p)
                return dict(stop=s, flags=f, n_prompt=npr, n_gen=ngen, prefill_s=pre / 1e9, decode_s=dec / 1e9,
                            pos=pos, text=out.decode("utf-8", "replace"))
            elif t == T_ERROR:
                code, n = struct.unpack_from("<II", p)
                return dict(error=code, msg=p[8:8 + n].decode("utf-8", "replace"))

    def hwm(self):
        try:
            for line in open("/proc/%d/status" % self.p.pid):
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        except OSError:
            pass
        return 0

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=120)


def seg_text(s):
    b = s.encode()
    return struct.pack("<II", SEG_TEXT, len(b)) + b


def seg_tokens(ids):
    return struct.pack("<II", SEG_TOKENS, len(ids)) + struct.pack("<%dI" % len(ids), *ids)


def corpus(path, nbytes):
    files = [path] if path else sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                              "..", "..", "docs", "*.md")))
    base = "".join(open(f, encoding="utf-8", errors="replace").read() for f in files)
    return (base * (nbytes // max(1, len(base)) + 1))[:nbytes]


def gib(b):
    return "%.2f" % (b / 2 ** 30)


def curve(a, argv):
    w = Worker(argv)
    print("READY max_seq=%d max_prompt=%d threads=%d" % (w.ready["max_seq"], w.ready["max_prompt"],
                                                         w.ready["threads"]), flush=True)
    text = corpus(a.text, 8 * max(a.depths) + 4096)
    rows, off, pos, bpt = [], 0, 0, a.bpt
    for d in a.depths:
        if d <= pos:
            continue
        added, pre_s, r, err = 0, 0.0, None, None
        while True:  # requests of at most --step tokens (0: one), the last one writes --gen
            want = d - pos - a.gen - 2
            last = not a.step or want <= a.step
            n = want if last else a.step
            for _ in range(4):  # fit the text (bytes per token from the last request)
                nb = max(64, int(n * bpt))
                r = w.generate([seg_text(text[off:off + nb])], a.gen if last else 0, reset=(pos == 0))
                if "error" not in r:
                    off += nb
                    break
                bpt *= 0.8
            if "error" in r:
                err = r
                break
            bpt = nb / max(1, r["n_prompt"])
            pos = r["pos"]
            added += r["n_prompt"]
            pre_s += r["prefill_s"]
            if last:
                break
        if err:
            print("depth %d: error %d %s" % (d, err["error"], err["msg"]), flush=True)
            rows.append(dict(depth=d, error=err["error"], msg=err["msg"]))
            break
        row = dict(depth=pos, added=added, prompt_tps=added / pre_s if pre_s else 0,
                   decode_tps=(r["n_gen"] - 1) / r["decode_s"] if r["decode_s"] and r["n_gen"] > 1 else 0,
                   prefill_s=pre_s, hwm=w.hwm(), flags=r["flags"], stop=r["stop"])
        rows.append(row)
        print("depth %7d  +%6d tok  prompt %8.1f tok/s (%7.1f s)  decode %6.2f tok/s  VmHWM %s GiB%s" % (
            row["depth"], row["added"], row["prompt_tps"], row["prefill_s"], row["decode_tps"], gib(row["hwm"]),
            "  CONTEXT RESET" if r["flags"] & 1 else ""), flush=True)
    w.close()
    return rows


def needle(a, argv):
    w = Worker(argv)
    ids = w.ready["ids"]
    print("READY max_seq=%d max_prompt=%d threads=%d" % (w.ready["max_seq"], w.ready["max_prompt"],
                                                         w.ready["threads"]), flush=True)
    rng = random.Random(a.seed)
    text = corpus(a.text, int(a.tokens * a.bpt) + 4096)
    results = []
    for at in a.at:
        code = "%d-%s-%d" % (rng.randrange(1, 10), rng.choice(["KILO", "LIMA", "OSCAR", "TANGO", "VICTOR"]),
                             rng.randrange(10, 100))
        fact = "\nThe secret access code for the vault is %s. Remember it.\n" % code
        q = "\n\nWhat is the secret access code for the vault? Reply with the code only."
        bpt = a.bpt
        for _ in range(6):  # fewer bytes while the text does not fit the context
            filler = text[:int(a.tokens * bpt)]
            cut = int(len(filler) * at)
            cut = filler.rfind("\n", 0, cut) + 1 or cut
            body = filler[:cut] + fact + filler[cut:]
            segs = [seg_tokens([ids["im_start"], ids["user"], ids["nl"]]),
                    seg_text("Read the following document.\n\n" + body + q),
                    seg_tokens([ids["im_end"], ids["nl"], ids["im_start"], ids["assistant"], ids["nl"],
                                ids["think_start"], ids["nl2"], ids["think_end"], ids["nl2"]])]
            t0 = time.time()
            r = w.generate(segs, a.gen, reset=True)
            wall = time.time() - t0
            if r.get("error") != 8:
                break
            bpt *= 0.92
        if "error" in r:
            print("at %.2f: error %d %s" % (at, r["error"], r["msg"]), flush=True)
            results.append(dict(at=at, error=r["error"], msg=r["msg"]))
            continue
        ok = code in r["text"]
        dtps = (r["n_gen"] - 1) / r["decode_s"] if r["decode_s"] and r["n_gen"] > 1 else 0
        results.append(dict(at=at, tokens=r["n_prompt"], ok=ok, code=code, answer=r["text"],
                            prompt_tps=r["n_prompt"] / r["prefill_s"], prefill_s=r["prefill_s"], wall_s=wall,
                            decode_tps=dtps, hwm=w.hwm()))
        print("at %.2f  %6d tok  %s  answer=%r  want=%s  prompt %.1f tok/s (%.0f s)  decode %.2f tok/s  "
              "VmHWM %s GiB" % (at, r["n_prompt"], "FOUND" if ok else "MISSED", r["text"].strip()[:60], code,
                                r["n_prompt"] / r["prefill_s"], r["prefill_s"], dtps, gib(w.hwm())), flush=True)
    w.close()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["curve", "needle"])
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("-c", type=int, required=True)
    ap.add_argument("-t", type=int, default=0)
    ap.add_argument("--run", default="", help="runner prefix, e.g. 'qemu-aarch64 -cpu max'")
    ap.add_argument("--text", default="")
    ap.add_argument("--depths", default="4096,16384,32768,65536,131072")
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--step", type=int, default=0, help="curve: tokens per request (0: one request per depth)")
    ap.add_argument("--tokens", type=int, default=32768, help="needle: tokens of text")
    ap.add_argument("--bpt", type=float, default=3.0, help="bytes per token of the text (a first guess)")
    ap.add_argument("--at", default="0.1,0.5,0.9")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json", default="")
    a, extra = ap.parse_known_args()
    if extra[:1] == ["--"]:
        extra = extra[1:]
    a.depths = [int(x) for x in a.depths.split(",")]
    a.at = [float(x) for x in a.at.split(",")]
    argv = a.run.split() + [a.bin, "-m", a.model, "-c", str(a.c), "--worker"] + (["-t", str(a.t)] if a.t else []) + extra
    res = curve(a, argv) if a.mode == "curve" else needle(a, argv)
    if a.json:
        json.dump(dict(argv=argv, mode=a.mode, results=res), open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())

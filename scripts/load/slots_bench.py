#!/usr/bin/env python3
"""slots_bench.py -- aggregate decode tok/s of engine binaries with worker
slots, straight over the worker protocol (no server), A/B interleaved.

For each round, each slot count N and each binary: one worker
(`--worker --slots N`, a plain worker for N = 1) gets N GENERATE requests at
once, distinct token prompts of PROMPT tokens, greedy, MAX_TOKENS each with
the end tokens banned so every request runs to its length. The rate counts
the tokens generated once every slot has its first token, over the time from
then to the last DONE: decode of N sequences side by side, without prompt
reading. Rounds alternate the order of the binaries; medians at the end.

  slots_bench.py --model M.asmbin --bin base=OLD/asm-llm --bin new=NEW/asm-llm \\
      [--slots 1,4,8,16] [--threads T] [--rounds 5] [--max-tokens 128] \\
      [--prompt 16] [--taskset CPUS] [--csv out.csv]
"""
import argparse, os, statistics, struct, subprocess, sys, time, select

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "aarch64", "tests"))
from worker_test import frame, generate_payload, seg_tokens, T_GENERATE, T_READY, T_TOKEN, T_DONE, T_ERROR

END_TOKENS = (151643, 151645)


def run(a, binary, n):
    argv = (["taskset", "-c", a.taskset] if a.taskset else []) + [binary, "-m", a.model, "--worker"]
    if a.threads:
        argv += ["-t", str(a.threads)]
    if n > 1:
        argv += ["--slots", str(n)]
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    buf = b""
    fd = p.stdout.fileno()

    def read():
        nonlocal buf
        while True:
            if len(buf) >= 8:
                ln, _, t, s = struct.unpack("<IBBH", buf[:8])
                if len(buf) >= 8 + ln:
                    pl = buf[8:8 + ln]
                    buf = buf[8 + ln:]
                    return t, s, pl
            r, _, _ = select.select([fd], [], [], a.timeout)
            if not r:
                raise TimeoutError("worker timed out")
            c = os.read(fd, 65536)
            if not c:
                raise EOFError("worker exited")
            buf += c

    t, _, pl = read()
    assert t == T_READY, "no READY"
    if n > 1:
        got = struct.unpack("<I", pl[-4:])[0]
        assert got == n, "worker reports %d slots, not %d" % (got, n)
    bias = [(tok, -100.0) for tok in END_TOKENS]  # |bias| <= 100
    data = b""
    for s in range(n):
        toks = [1000 + 37 * s + i for i in range(a.prompt)]
        data += frame(T_GENERATE, generate_payload([seg_tokens(toks)], max_tokens=a.max_tokens, bias=bias),
                      reserved=s)
    p.stdin.write(data)
    p.stdin.flush()
    first, count, left = {}, [0] * n, set(range(n))
    base = t_last = None
    while left:
        t, s, pl = read()
        now = time.monotonic()
        if t == T_TOKEN:
            count[s] += 1
            if s not in first:
                first[s] = now
                if len(first) == n:
                    base = sum(count)
        elif t == T_DONE:
            left.discard(s)
            t_last = now
        elif t == T_ERROR:
            raise RuntimeError("slot %d: ERROR %d" % (s, struct.unpack("<I", pl[:4])[0]))
    p.stdin.close()
    p.wait(60)
    t0 = max(first.values())
    total = sum(count)
    return (total - base) / (t_last - t0), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bin", action="append", required=True, help="NAME=PATH, repeat")
    ap.add_argument("--slots", default="1,4,8")
    ap.add_argument("--threads", type=int, default=0, help="-t for the engine (default: its own)")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--prompt", type=int, default=16)
    ap.add_argument("--taskset", default="", help="CPU list for the engine")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    bins = [b.split("=", 1) for b in a.bin]
    slots = [int(x) for x in a.slots.split(",")]
    rows = []
    res = {(name, n): [] for name, _ in bins for n in slots}
    for r in range(a.rounds):
        for n in slots:
            for name, b in (bins if r % 2 == 0 else bins[::-1]):
                rate, total = run(a, b, n)
                res[(name, n)].append(rate)
                rows.append((r, n, name, rate, total))
                print("round %d  slots %2d  %-10s %8.2f tok/s  (%d tokens)" % (r, n, name, rate, total), flush=True)
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("round,slots,bin,tok_s,tokens\n")
            for row in rows:
                f.write("%d,%d,%s,%.3f,%d\n" % row)
    print("median aggregate decode tok/s over %d rounds:" % a.rounds)
    print("  slots  " + "  ".join("%10s" % name for name, _ in bins))
    for n in slots:
        print("  %5d  " % n + "  ".join("%10.2f" % statistics.median(res[(name, n)]) for name, _ in bins))


if __name__ == "__main__":
    main()

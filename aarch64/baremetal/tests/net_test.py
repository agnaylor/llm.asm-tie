#!/usr/bin/env python3
"""net_test.py -- the network stack's keyed numbers and what it accepts
from the wire, on the wire of tcp_test.py (this script is the network).

  siphash  the test image (BM_SELFTEST) prints SipHash-2-4 of the reference
           vectors (key 00..0f, messages of 0 to 63 bytes); each must equal
           this script's SipHash, which reproduces the paper's example
  isn      initial sequence numbers of 64 connections from one peer, ports
           in a row: all different, no constant step, every bit set in
           about half; the same peer and port again a moment later: a
           number a little ahead of the first (RFC 6528's clock); twice on
           a CPU without RNDR (the fallback secret), where two boots must
           not give the same numbers for the same peer and port
  flood    40 handshakes nobody finishes (more than the records), then a
           client: answered through a SYN cookie; made-up cookies and a
           cookie brought back on another port are refused; the peer's MSS
           comes back with the cookie; 3000 SYNs, then a client gets in

    net_test.py --efi build/a64/bm/echo/BOOTAA64.EFI --selftest-efi build/a64/bm/selftest/BOOTAA64.EFI [case ...]
    net_test.py --arch x86 --efi ... --selftest-efi ... [case ...]
"""
import argparse, os, re, struct, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bm_test
import tcp_test
from tcp_test import ACK, RST, SYN, Conn, Net, T

NO_RNDR_CPU = {"a64": "neoverse-n1", "x86": "SandyBridge"}


def siphash24(key, msg):
    """Reference SipHash-2-4 (Aumasson, Bernstein)."""
    M = 0xFFFFFFFFFFFFFFFF
    rotl = lambda x, b: ((x << b) | (x >> (64 - b))) & M
    k0, k1 = struct.unpack("<QQ", key)
    v = [k0 ^ 0x736f6d6570736575, k1 ^ 0x646f72616e646f6d, k0 ^ 0x6c7967656e657261, k1 ^ 0x7465646279746573]

    def rnd():
        v[0] = (v[0] + v[1]) & M; v[1] = rotl(v[1], 13); v[1] ^= v[0]; v[0] = rotl(v[0], 32)
        v[2] = (v[2] + v[3]) & M; v[3] = rotl(v[3], 16); v[3] ^= v[2]
        v[0] = (v[0] + v[3]) & M; v[3] = rotl(v[3], 21); v[3] ^= v[0]
        v[2] = (v[2] + v[1]) & M; v[1] = rotl(v[1], 17); v[1] ^= v[2]; v[2] = rotl(v[2], 32)

    n = len(msg) // 8 * 8
    for i in range(0, n, 8):
        m = struct.unpack("<Q", msg[i:i + 8])[0]
        v[3] ^= m; rnd(); rnd(); v[0] ^= m
    b = (len(msg) & 0xFF) << 56
    for i, c in enumerate(msg[n:]):
        b |= c << (8 * i)
    v[3] ^= b; rnd(); rnd(); v[0] ^= b
    v[2] ^= 0xFF
    for _ in range(4):
        rnd()
    return v[0] ^ v[1] ^ v[2] ^ v[3]


def boot(args, efi=None, cpu="max", cfg=tcp_test.CFG):
    net = Net()
    a = argparse.Namespace(**vars(args))
    if efi:
        a.efi = efi
    kw = {"cpu": cpu}
    m = bm_test.Machine(a, cfg, args.smp, None, "virt",
                        netdev="socket,id=n0,udp=127.0.0.1:%d,localaddr=127.0.0.1:%d" % (net.port, net.qemu_port), **kw)
    return net, m


def case_siphash(args, t):
    key = bytes(range(16))
    ok = siphash24(key, bytes(range(15))) == 0xa129ca6149be45e5
    t.check(ok, "this script's SipHash-2-4 gives the paper's example (15 bytes: a129ca6149be45e5)")
    a = argparse.Namespace(**vars(args))
    a.efi = args.selftest_efi
    m = bm_test.Machine(a, "mode=console\nprompt=hi\nselftest=siphash\n", 1)
    try:
        log = m.wait_exit()
    finally:
        m.close()
    got = {int(n): int(h, 16) for n, h in re.findall(rb"siphash (\d+) (?:0x)?([0-9a-f]+)", log)}
    bad = [n for n in range(64) if got.get(n) != siphash24(key, bytes(range(n)))]
    t.check(len(got) == 64 and not bad, "the image's SipHash-2-4 on the 64 reference vectors%s"
            % ("" if not bad else ": wrong for lengths %s" % bad[:8]))


def isns(t, ports):
    out = []
    for p in ports:
        c = Conn(t.net, p)
        c.syn()
        s = c.synack(1.0)
        if not s:
            return None
        out.append(s.seq)
        t.net.send(p, c.iss + 1, 0, RST)       # give the record back
    return out


def judge_isns(t, label, seqs):
    if not t.check(seqs is not None and len(seqs) == 64, "%s: 64 SYN-ACKs" % label):
        return False
    steps = {(b - a) & 0xFFFFFFFF for a, b in zip(seqs, seqs[1:])}
    bits = [sum((s >> i) & 1 for s in seqs) for i in range(32)]
    ok = len(set(seqs)) == 64 and len(steps) > 60 and all(12 <= b <= 52 for b in bits)
    t.check(ok, "%s: all different, %d distinct steps, each bit set in %d to %d of 64"
            % (label, len(steps), min(bits), max(bits)))
    return ok


def case_isn(args, t):
    for cpu, label in (("max", "RNDR" if args.arch == "a64" else "RDSEED / RDRAND"),
                       (NO_RNDR_CPU[args.arch], "no RNDR" if args.arch == "a64" else "no RDSEED or RDRAND")):
        if cpu is None:
            continue
        firsts = []
        for n in range(2 if label.startswith("no ") else 1):
            net, m = boot(args, cpu=cpu)
            t.net = net
            try:
                log = m.wait_for(b"http: listening")
                src = re.search(rb"net: keys from ([^\n]*)", log)
                t.check(src is not None, "%s: console says where the keys came from: %s"
                        % (label, src.group(1).decode() if src else "nothing"))
                if net.arp() is None:
                    t.check(False, "%s: ARP answered" % label)
                    continue
                seqs = isns(t, range(30000, 30064))
                judge_isns(t, "%s boot %d" % (label, n + 1), seqs)
                if seqs is None:
                    continue
                firsts.append(seqs[0])
                t0 = time.time()
                again = isns(t, [30000])
                dt = time.time() - t0 + 1.0
                if again:
                    d = (again[0] - seqs[0]) & 0xFFFFFFFF
                    t.check(0 < d < 250000 * (dt + 60), "%s: the same peer and port again: %d ahead (the 4 us clock)" % (label, d))
                t.healthy("%s: ISNs" % label)
            finally:
                m.close()
        if len(firsts) == 2:
            d = (firsts[1] - firsts[0]) & 0xFFFFFFFF
            d = min(d, 2 ** 32 - d)
            t.check(d > 2 ** 24, "%s: two boots give unrelated numbers for the same peer and port (%d apart)" % (label, d))


def cookie_get(t, c, path="/healthz", tries=6):
    """Finish a handshake whose SYN-ACK may carry a cookie, send a request
    (again each second, as a client's retransmission would, while the image
    waits for a record to free) -> the answer's bytes, or None."""
    c.ack()
    for _ in range(tries):
        c.net.send(c.port, c.snd, c.rcv, ACK | tcp_test.PSH, tcp_test.request(path))
        c.pump(1.0)
        if c.data:
            c.snd = (c.snd + len(tcp_test.request(path))) & 0xFFFFFFFF
            c.pump(2.0)
            return c.data
    return None


def case_flood(args, t):
    net, m = boot(args)
    t.net = net
    try:
        m.wait_for(b"http: listening")
        if not t.check(net.arp() is not None, "flood: ARP answered"):
            return
        before = tcp_test.counters(net, t.port())
        # every record in a handshake nobody finishes, and more
        half = [Conn(net, p) for p in range(40000, 40040)]
        for c in half:
            c.syn()
        time.sleep(0.2)
        net.drain()
        c = Conn(net, t.port())
        c.syn()
        sa = c.synack(1.0)
        body = cookie_get(t, c) if sa else None
        t.check(body is not None and body.endswith(b"ok\n"),
                "40 half-open handshakes, then a client: SYN-ACK, request answered (%s)" % (body and body[-20:]))
        for h in half:                          # free their records: the counters'
            net.send(h.port, h.iss + 1, 0, RST)   # own request needs no cookie
        time.sleep(0.2)
        net.drain()
        n = tcp_test.counters(net, t.port())
        t.check(n and n["tcp_syn_cookies_sent"] > before["tcp_syn_cookies_sent"]
                and n["tcp_syn_cookies_accepted"] > before["tcp_syn_cookies_accepted"],
                "cookies sent %d, accepted %d" % (n and n["tcp_syn_cookies_sent"], n and n["tcp_syn_cookies_accepted"]))
        # an ACK with a made-up cookie: RST, no connection
        for h in half:
            h.syn()
        time.sleep(0.2)
        for _ in range(3):
            for c in half:
                c.syn()                         # keep the table full
            p = t.port()
            net.send(p, 12345, 0x5EED5EED, ACK)
            s = net.recv(p, 1.0)
            t.check(s is not None and s.flags & RST, "a made-up cookie is refused with RST (%r)" % s)
        # a real cookie, brought back on another port
        a = Conn(net, t.port())
        a.syn()
        sa = a.synack(1.0)
        p = t.port()
        if sa:
            net.send(p, a.iss + 1, sa.seq + 1, ACK)
            s = net.recv(p, 1.0)
            t.check(s is not None and s.flags & RST, "a cookie brought back from another port is refused (%r)" % s)
        for h in half:
            net.send(h.port, h.iss + 1, 0, RST)
        time.sleep(0.2)
        net.drain()
        n2 = tcp_test.counters(net, t.port())
        t.check(n2 and n2["tcp_syn_cookies_accepted"] == n["tcp_syn_cookies_accepted"],
                "no connection came of them (accepted still %d)" % (n2 and n2["tcp_syn_cookies_accepted"]))
        # the peer's MSS travels in the cookie
        for c in half:
            c.syn()
        q = Conn(net, t.port())
        net.send(q.port, q.iss, 0, SYN, mss=1000)
        sa = q.synack(1.0)
        sizes = []
        if sa:
            q.ack()
            req = tcp_test.request("/v1/internal/boot")
            for _ in range(6):
                net.send(q.port, q.snd, q.rcv, ACK | tcp_test.PSH, req)
                s = net.recv(q.port, 1.0)
                if s and s.data:
                    sizes.append(len(s.data))
                    q.rcv = (s.seq + len(s.data)) & 0xFFFFFFFF
                    q.snd = (q.snd + len(req)) & 0xFFFFFFFF
                    q.ack()
                    while True:
                        s = net.recv(q.port, 1.0)
                        if s is None or s.flags & (RST | tcp_test.FIN):
                            break
                        if s.data:
                            sizes.append(len(s.data))
                            q.rcv = (s.seq + len(s.data)) & 0xFFFFFFFF
                            q.ack()
                    break
        t.check(sizes and max(sizes) <= 536 and sum(sizes) > 536,
                "MSS 1000 through a cookie: segments of at most 536 bytes (%s)" % (sizes[:6],))
        # a flood: 3000 SYNs from as many ports, nobody answers
        syn0 = tcp_test.counters(net, t.port())["tcp_syn"]
        t0 = time.time()
        for i, p in enumerate(range(41000, 44000)):
            net.send(p, p * 7919, 0, SYN)
            if i % 50 == 49:
                time.sleep(0.02)                # at a pace the card's queue takes
        sent = time.time() - t0
        c = Conn(net, t.port())
        t1 = time.time()
        for tries in range(1, 9):               # a client's SYN, again each second
            c.syn()
            sa = c.synack(1.0)
            if sa:
                break
        body = cookie_get(t, c, tries=10) if sa else None
        t.check(body is not None and body.endswith(b"ok\n"),
                "3000 SYNs in %.1f s, then a client gets in (%d SYN%s, %.1f s)"
                % (sent, tries, "s" if tries > 1 else "", time.time() - t1))
        net.drain()
        t.healthy("flood", limit=1.0)
        n = tcp_test.counters(net, t.port())
        t.check(n and n["tcp_syn"] - syn0 >= 2500, "the image saw %d of the 3000 SYNs" % (n and n["tcp_syn"] - syn0))
        print("     counters: %s" % {k: n[k] for k in n if k.startswith("tcp_")} if n else "")
        if b"*** " in m.serial():
            t.check(False, "the machine reported a fault")
    finally:
        m.close()


CASES = [("siphash", case_siphash), ("isn", case_isn), ("flood", case_flood)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--efi", required=True)
    ap.add_argument("--selftest-efi", required=True)
    ap.add_argument("--qemu")
    bm_test.add_arch_args(ap)
    ap.add_argument("--mem", default="1G")
    ap.add_argument("--smp", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("cases", nargs="*", help="default: all (%s)" % " ".join(n for n, _ in CASES))
    args = ap.parse_args()
    bm_test.fix_arch_args(args)
    t = T(None)
    for name, fn in CASES:
        if args.cases and name not in args.cases:
            continue
        print("-- %s" % name, flush=True)
        fn(args, t)
    print("net: %s" % ("all passed" if not t.fails else "%d FAILED" % t.fails))
    sys.exit(1 if t.fails else 0)


if __name__ == "__main__":
    main()

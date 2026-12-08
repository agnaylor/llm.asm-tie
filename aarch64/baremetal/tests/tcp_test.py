#!/usr/bin/env python3
"""tcp_test.py -- the bare-metal image's TCP against a peer that misbehaves.

The echo image boots under QEMU with its virtio-net card on a UDP socket
(-netdev socket,udp=...): every Ethernet frame is one datagram, so this script
is the whole network. It speaks ARP, IPv4 and TCP by hand and loses, repeats
and reorders segments where a real network or client might: a SYN-ACK that
never arrives, a SYN sent twice, a SYN answered with RST (a port scan), SYNs
nobody follows up, a port used again while the old connection lingers, a
client that resets instead of closing, connections one after another. After
every case an ordinary request has to be answered at once and the image's
counters (/v1/internal/boot, "nic") have to add up.

    tcp_test.py --efi build/a64/bm/echo/BOOTAA64.EFI [case ...]
    tcp_test.py --arch x86 --efi build/x86/bm/echo/BOOTX64.EFI [case ...]
"""
import argparse, json, os, socket, struct, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bm_test

FIN, SYN, RST, PSH, ACK = 1, 2, 4, 8, 16
MY_MAC = bytes.fromhex("5254009a0001")
MY_IP = socket.inet_aton("10.0.2.2")
IMG_IP = socket.inet_aton("10.0.2.15")
PORT = 8080
CFG = "mode=server\nport=8080\nmodel=LLM.CFG\nip=10.0.2.15/24\ngw=10.0.2.2\n"


def csum(data):
    if len(data) & 1:
        data += b"\0"
    s = sum(struct.unpack("!%dH" % (len(data) // 2), data))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return ~s & 0xFFFF


class Seg:
    def __init__(self, sport, dport, seq, ack, flags, win, data, opts):
        self.sport, self.dport, self.seq, self.ack = sport, dport, seq, ack
        self.flags, self.win, self.data, self.opts = flags, win, data, opts

    def __repr__(self):
        names = "".join(c for c, b in zip("FSRPA", (FIN, SYN, RST, PSH, ACK)) if self.flags & b)
        return "<%d>%d %s seq %d ack %d len %d>" % (self.sport, self.dport, names, self.seq, self.ack, len(self.data))


class Net:
    """The wire: one UDP socket to QEMU."""

    def __init__(self):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.bind(("127.0.0.1", 0))
        self.port = self.s.getsockname()[1]
        self.qemu_port = bm_test.free_port()
        self.img_mac = None
        self.backlog = []
        self.sent = self.rcvd = 0

    def frame(self, timeout):
        self.s.settimeout(max(timeout, 0.001))
        try:
            f = self.s.recv(4096)
        except socket.timeout:
            return None
        self.rcvd += 1
        return f

    def send_frame(self, f):
        self.sent += 1
        self.s.sendto(f.ljust(60, b"\0"), ("127.0.0.1", self.qemu_port))

    def arp(self, timeout=2.0):
        """Ask for the image's Ethernet address -> seconds until the answer."""
        req = b"\xff" * 6 + MY_MAC + b"\x08\x06" + struct.pack("!HHBBH", 1, 0x0800, 6, 4, 1) + \
            MY_MAC + MY_IP + b"\0" * 6 + IMG_IP
        t0 = time.time()
        self.send_frame(req)
        while time.time() - t0 < timeout:
            f = self.frame(t0 + timeout - time.time())
            if f and f[12:14] == b"\x08\x06" and f[20:22] == b"\x00\x02" and f[28:32] == IMG_IP:
                self.img_mac = f[22:28]
                return time.time() - t0
        return None

    def send(self, sport, seq, ack, flags, data=b"", win=65535, mss=1460, dport=PORT, bad_sum=False, opts=None,
             src=None):
        """A segment from `src` (default MY_IP; another address comes through us as its router)."""
        src = src or MY_IP
        if opts is None:
            opts = struct.pack("!BBH", 2, 4, mss) if flags & SYN else b""
        tcp = struct.pack("!HHIIBBHHH", sport, dport, seq & 0xFFFFFFFF, ack & 0xFFFFFFFF,
                          (5 + len(opts) // 4) << 4, flags, win, 0, 0) + opts + data
        pseudo = src + IMG_IP + struct.pack("!BBH", 0, 6, len(tcp))
        c = csum(pseudo + tcp) ^ (0x5555 if bad_sum else 0)
        tcp = tcp[:16] + struct.pack("!H", c) + tcp[18:]
        ip = struct.pack("!BBHHHBBH", 0x45, 0, 20 + len(tcp), 0, 0x4000, 64, 6, 0) + src + IMG_IP
        ip = ip[:10] + struct.pack("!H", csum(ip)) + ip[12:]
        self.send_frame(self.img_mac + MY_MAC + b"\x08\x00" + ip + tcp)

    def parse(self, f):
        if f[12:14] != b"\x08\x00" or f[23] != 6:
            return None
        ihl = (f[14] & 15) * 4
        total = struct.unpack("!H", f[16:18])[0]
        tcp = f[14 + ihl:14 + total]
        sport, dport, seq, ack, off, flags, win = struct.unpack("!HHIIBBH", tcp[:16])
        pseudo = f[26:34] + struct.pack("!BBH", 0, 6, len(tcp))
        if csum(pseudo + tcp) != 0:
            raise RuntimeError("the image sent a TCP segment with a bad checksum")
        hl = (off >> 4) * 4
        return Seg(sport, dport, seq, ack, flags, win, tcp[hl:], tcp[20:hl])

    def recv(self, port, timeout=1.0):
        """Next segment the image sends to our `port`; others are kept."""
        for i, s in enumerate(self.backlog):
            if s.dport == port:
                return self.backlog.pop(i)
        end = time.time() + timeout
        while time.time() < end:
            f = self.frame(end - time.time())
            if f is None:
                break
            s = self.parse(f)
            if s is None:
                continue
            if s.dport == port:
                return s
            self.backlog.append(s)
        return None

    def drain(self):
        """Forget everything received so far."""
        while self.frame(0.05) is not None:
            pass
        self.backlog = []

    def quiet(self, port, seconds):
        """Everything the image sends to `port` within `seconds`."""
        out, end = [], time.time() + seconds
        while time.time() < end:
            s = self.recv(port, end - time.time())
            if s:
                out.append(s)
        return out


class Conn:
    """A client connection driven by hand."""

    def __init__(self, net, port, isn=None, src=None):
        self.net, self.port, self.src = net, port, src
        self.iss = isn if isn is not None else (port * 2654435761 + int(time.time() * 1000)) & 0xFFFFFFFF
        self.snd = self.iss
        self.rcv = 0
        self.data = b""
        self.fin = False
        self.reset = False

    def syn(self):
        self.net.send(self.port, self.iss, 0, SYN, src=self.src)

    def synack(self, timeout=1.0):
        """Wait for the SYN-ACK of our SYN (not answered here)."""
        end = time.time() + timeout
        while time.time() < end:
            s = self.net.recv(self.port, end - time.time())
            if s and s.flags & (SYN | ACK) == SYN | ACK and s.ack == (self.iss + 1) & 0xFFFFFFFF:
                self.rcv = (s.seq + 1) & 0xFFFFFFFF
                self.snd = (self.iss + 1) & 0xFFFFFFFF
                return s
            if s and s.flags & RST:
                self.reset = True
                return None
        return None

    def ack(self):
        self.net.send(self.port, self.snd, self.rcv, ACK, src=self.src)

    def open(self, timeout=1.0):
        self.syn()
        if not self.synack(timeout):
            return False
        self.ack()
        return True

    def write(self, data, flags=ACK | PSH):
        self.net.send(self.port, self.snd, self.rcv, flags, data, src=self.src)
        self.snd = (self.snd + len(data)) & 0xFFFFFFFF

    def pump(self, timeout=2.0, ack=True):
        """Take segments until the image's FIN, a reset or the timeout."""
        end = time.time() + timeout
        while time.time() < end and not self.fin and not self.reset:
            s = self.net.recv(self.port, end - time.time())
            if s is None:
                break
            if s.flags & RST:
                self.reset = True
                break
            if s.flags & SYN:
                continue
            if s.seq == self.rcv:
                self.data += s.data
                self.rcv = (self.rcv + len(s.data)) & 0xFFFFFFFF
                if s.flags & FIN:
                    self.rcv = (self.rcv + 1) & 0xFFFFFFFF
                    self.fin = True
            if ack and (s.data or s.flags & FIN):
                self.ack()

    def close(self):
        """Our FIN; wait for its acknowledgement."""
        self.net.send(self.port, self.snd, self.rcv, FIN | ACK, src=self.src)
        self.snd = (self.snd + 1) & 0xFFFFFFFF
        end = time.time() + 1.0
        while time.time() < end:
            s = self.net.recv(self.port, end - time.time())
            if s and s.flags & ACK and s.ack == self.snd:
                return True
        return False

    def rst(self):
        self.net.send(self.port, self.snd, 0, RST, src=self.src)


def request(path="/healthz"):
    return ("GET %s HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n" % path).encode()


def get(net, port, path="/healthz", timeout=2.0):
    """A whole well-behaved exchange -> (seconds, body) or (seconds, None)."""
    t0 = time.time()
    c = Conn(net, port)
    if not c.open(timeout):
        return time.time() - t0, None
    c.write(request(path))
    c.pump(timeout)
    if not c.fin:
        return time.time() - t0, None
    c.close()
    head, _, body = c.data.partition(b"\r\n\r\n")
    if not head.startswith(b"HTTP/1.1 200"):
        return time.time() - t0, None
    return time.time() - t0, body


def counters(net, port):
    _, body = get(net, port, "/v1/internal/boot")
    return json.loads(body)["nic"] if body else None


class T:
    def __init__(self, net):
        self.net = net
        self.fails = 0
        self.next_port = 20000

    def port(self):
        self.next_port += 1
        return self.next_port

    def check(self, ok, what):
        print("%s %s" % ("ok  " if ok else "FAIL", what), flush=True)
        self.fails += not ok
        return ok

    def healthy(self, what, limit=0.5):
        """An ordinary request must be answered now."""
        dt, body = get(self.net, self.port(), timeout=3.0)
        return self.check(body == b"ok\n" and dt < limit, "%s: a request afterwards is answered (%.3f s)" % (what, dt))


def case_arp(t):
    worst = 0
    for _ in range(20):
        dt = t.net.arp()
        if dt is None:
            return t.check(False, "ARP request answered")
        worst = max(worst, dt)
    t.check(worst < 0.2, "20 ARP requests answered, slowest %.3f s" % worst)


def case_plain(t):
    worst, n = 0, 400
    for i in range(n):
        dt, body = get(t.net, t.port())
        if body != b"ok\n":
            return t.check(False, "request %d of %d on connections of their own: none (%.3f s)" % (i, n, dt))
        worst = max(worst, dt)
    t.check(worst < 0.5, "%d requests on connections of their own, slowest %.3f s" % (n, worst))


def case_synack_lost(t):
    """The SYN-ACK is lost: the image has to send it again by itself."""
    c = Conn(t.net, t.port())
    c.syn()
    first = c.synack(1.0)
    t0 = time.time()
    again = c.synack(1.5)
    dt = time.time() - t0
    if not t.check(bool(first and again) and again.seq == first.seq, "SYN-ACK sent again after %.2f s without an answer" % dt):
        return
    c.ack()
    c.write(request())
    c.pump()
    t.check(c.fin and c.data.endswith(b"ok\n"), "answer on the connection whose first SYN-ACK was lost")
    c.close()
    t.healthy("lost SYN-ACK")


def case_syn_twice(t):
    """The client's SYN arrives twice (its retransmission crossed the SYN-ACK)."""
    c = Conn(t.net, t.port())
    c.syn()
    c.syn()
    a = c.synack(1.0)
    b = c.synack(1.0)
    ok = bool(a and b) and a.seq == b.seq
    c.ack()
    c.write(request())
    c.pump()
    t.check(ok and c.fin and c.data.endswith(b"ok\n"), "SYN twice: the same SYN-ACK twice, then the answer")
    c.close()
    # the handshake's ACK lost: the request itself completes it
    c = Conn(t.net, t.port())
    c.syn()
    c.synack(1.0)
    c.write(request())
    c.pump()
    t.check(c.fin and c.data.endswith(b"ok\n"), "handshake ACK lost: the request completes the handshake")
    c.close()
    t.healthy("SYN twice")


def case_scan(t):
    """SYN, SYN-ACK, RST: what a port scanner does. More of them than records."""
    for _ in range(20):
        c = Conn(t.net, t.port())
        c.syn()
        if not c.synack(1.0):
            return t.check(False, "SYN of scan answered")
        c.rst()
    t.net.send(t.port(), 1, 0, SYN, bad_sum=True)
    t.healthy("20 connections reset after the SYN-ACK")
    n = counters(t.net, t.port())
    t.check(n and n["tcp_table_full"] == 0, "no SYN found the table full")


def case_half_open(t):
    """SYNs nobody follows up (spoofed, or the SYN-ACK cannot get back)."""
    ports = [t.port() for _ in range(12)]
    for p in ports:
        Conn(t.net, p).syn()
    time.sleep(0.7)                             # their SYN-ACKs have been sent a second time
    t.healthy("12 SYNs without a follow-up, 0.7 s later")
    # the abandoned ones are given up; nothing is left behind
    time.sleep(16.5)
    t.net.drain()
    time.sleep(8.5)                             # longer than the longest gap between two SYN-ACKs
    late = sum(len(t.net.quiet(p, 0)) + len([s for s in t.net.backlog if s.dport == p]) for p in ports)
    t.net.drain()
    t.check(late == 0, "abandoned SYNs are no longer answered after 17 s")
    t.healthy("abandoned SYNs given up")


def case_reuse(t):
    """The same port again while the image still holds the old connection."""
    # closed by the image, our FIN never sent: the record lingers
    p = t.port()
    c = Conn(t.net, p)
    c.open()
    c.write(request())
    c.pump()
    ok = c.fin
    c2 = Conn(t.net, p, isn=(c.snd + 100000) & 0xFFFFFFFF)
    t0 = time.time()
    got = c2.open(1.0)
    if got:
        c2.write(request())
        c2.pump()
        c2.close()
    t.check(ok and got and c2.data.endswith(b"ok\n"),
            "port used again 0 s after an answer whose close we never finished (%.3f s)" % (time.time() - t0))
    # an older sequence number than the lingering connection's
    p = t.port()
    c = Conn(t.net, p)
    c.open()
    c.write(request())
    c.pump()
    c2 = Conn(t.net, p, isn=(c.iss - 5000000) & 0xFFFFFFFF)
    t0 = time.time()
    got = c2.open(1.0)
    if got:
        c2.write(request())
        c2.pump()
        c2.close()
    t.check(got and c2.data.endswith(b"ok\n"),
            "the same with a lower initial sequence number (%.3f s)" % (time.time() - t0))
    # the port of a connection that is still open and unanswered: the image
    # must say so (an ACK) rather than stay silent, and a reset then frees it
    p = t.port()
    c = Conn(t.net, p)
    c.open()
    c.write(b"GET /healthz HT")
    t.net.quiet(p, 0.2)
    c2 = Conn(t.net, p, isn=(c.snd + 100000) & 0xFFFFFFFF)
    c2.syn()
    s = t.net.recv(p, 1.0)
    ok = s is not None and s.flags == ACK and s.ack == c.snd
    t.check(ok, "SYN on an open connection is answered with an ACK of the old one (%r)" % s)
    if ok:
        t.net.send(p, s.ack, 0, RST)
        time.sleep(0.05)
        got = c2.open(1.0)
        if got:
            c2.write(request())
            c2.pump()
            c2.close()
        t.check(got and c2.data.endswith(b"ok\n"), "after the client's reset the port connects again")
    # a delayed copy of the original SYN must not disturb the connection
    p = t.port()
    c = Conn(t.net, p)
    c.open()
    c.write(b"GET /healthz HT")
    t.net.quiet(p, 0.2)
    c.syn()
    t.net.quiet(p, 0.2)
    c.write(b"TP/1.1\r\n\r\n")
    c.pump()
    t.check(c.fin and c.data.endswith(b"ok\n"), "a late copy of the SYN leaves the connection alone")
    c.close()
    t.healthy("port reuse")


def case_client_resets(t):
    """A client that resets instead of closing (unread answer, as urllib after a 401)."""
    for i in range(40):
        c = Conn(t.net, t.port())
        if not c.open():
            return t.check(False, "connection %d before a reset" % i)
        c.write(request("/v1/nothing-here"))
        s = t.net.recv(c.port, 1.0)             # first segment of the answer
        if i % 2:
            c.rst()                             # in sequence
        else:
            t.net.send(c.port, c.snd, 0, RST)
            t.net.send(c.port, c.snd + 7, 0, RST)   # and one that is not
        dt, body = get(t.net, t.port())
        if body != b"ok\n" or dt > 0.5:
            return t.check(False, "request right after reset %d: %.3f s" % (i, dt))
    t.check(True, "40 times: answer reset by the client, next request answered at once")
    # leaves without a word after the request, eight of them (once as many as
    # there were records): a second later a new connection is answered
    for _ in range(8):
        c = Conn(t.net, t.port())
        c.open()
        c.write(request())
    time.sleep(1.2)
    t.healthy("8 clients that vanished after their request, 1.2 s later")


def case_burst(t):
    """More SYNs at once than there are records: the rest get in on their retries."""
    conns = [Conn(t.net, t.port()) for _ in range(24)]
    for c in conns:
        c.syn()
    done, t0 = 0, time.time()
    pending = list(conns)
    while pending and time.time() - t0 < 6:
        for c in list(pending):
            if c.rcv == 0:
                if c.synack(0.02):
                    c.ack()
                    c.write(request())
                continue
            c.pump(0.02)
            if c.fin:
                c.close()
                pending.remove(c)
                done += 1
        for c in pending:                        # the client's own retries, a second apart
            if c.rcv == 0 and time.time() - t0 > 1.0 + getattr(c, "again", 0):
                c.again = getattr(c, "again", 0) + 1
                c.syn()
    t.check(done == len(conns), "24 connections opened at once: %d answered within %.1f s" % (done, time.time() - t0))
    t.healthy("burst")


def case_busy(t):
    """While the engine answers one request: SYNs are answered, so are the
    requests on them, and the card is looked at all the while."""
    body = json.dumps({"messages": [{"role": "user", "content": "word " * 12}], "max_tokens": 400}).encode()
    a = Conn(t.net, t.port())
    a.open()
    a.write(b"POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n"
            b"Content-Length: %d\r\n\r\n" % len(body) + body)
    t0 = time.time()
    worst, n = 0, 0
    others = []
    while time.time() - t0 < 60 and not a.fin:
        a.pump(0.05)
        if a.fin or len(others) >= 6:
            continue
        c = Conn(t.net, t.port())
        t1 = time.time()
        c.syn()
        if not c.synack(3.0):
            return t.check(False, "SYN during the answer: no SYN-ACK in 3 s")
        worst = max(worst, time.time() - t1)
        c.ack()
        c.write(request())
        others.append(c)
    took = time.time() - t0
    a.close()
    ok = a.fin and b" 200 " in a.data[:16]
    for c in others:
        c.pump(3.0)
        ok = ok and c.fin and c.data.endswith(b"ok\n")
        c.close()
    if not ok:
        print("     answer: %r" % a.data[:300])
    t.check(ok and others, "chat answer in %.1f s; %d connections opened meanwhile (slowest SYN-ACK %.3f s) answered"
            % (took, len(others), worst))
    n = counters(t.net, t.port())
    t.check(n and n["poll_gap_max_ms"] < 1000, "longest time the card went unpolled: %s ms" % (n and n["poll_gap_max_ms"]))
    t.healthy("busy engine")


CASES = [("arp", case_arp), ("plain", case_plain), ("synack-lost", case_synack_lost),
         ("syn-twice", case_syn_twice), ("scan", case_scan), ("half-open", case_half_open),
         ("reuse", case_reuse), ("client-resets", case_client_resets), ("burst", case_burst),
         ("busy", case_busy)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--efi", required=True)
    ap.add_argument("--qemu", help="default qemu-system-aarch64, or qemu-system-x86_64 with --arch x86")
    bm_test.add_arch_args(ap)
    ap.add_argument("--mem", default="1G")
    ap.add_argument("--smp", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--model", help=".asmbin for an image with the real engine (the busy case needs it)")
    ap.add_argument("--keep-going", action="store_true", help="run the remaining cases after a failure")
    ap.add_argument("cases", nargs="*", help="default: all (%s)" % " ".join(n for n, _ in CASES))
    args = ap.parse_args()
    bm_test.fix_arch_args(args)
    net = Net()
    cfg = CFG.replace("model=LLM.CFG", "model=model.bin\nthreads=1") if args.model else CFG
    m = bm_test.Machine(args, cfg, args.smp, args.model, "virt",
                        netdev="socket,id=n0,udp=127.0.0.1:%d,localaddr=127.0.0.1:%d" % (net.port, net.qemu_port))
    t = T(net)
    try:
        m.wait_for(b"http: listening")
        if net.arp() is None:
            sys.exit("FAIL: no ARP answer from the image")
        for name, fn in CASES:
            if args.cases and name not in args.cases:
                continue
            if fn is case_busy and not args.model:
                continue
            print("-- %s" % name, flush=True)
            before = t.fails
            fn(t)
            if t.fails != before and not args.keep_going:
                break
        n = counters(net, t.port())
        print("the image's counters: %s" % json.dumps(n))
        if b"*** " in m.serial():
            t.check(False, "the machine reported a fault")
    finally:
        m.close()
    print("tcp: %s" % ("all passed" if not t.fails else "%d FAILED" % t.fails))
    sys.exit(1 if t.fails else 0)


if __name__ == "__main__":
    main()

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
           a CPU without RNDR (the fallback secret), where two boots'
           numbers for the same peer and ports must not move together
  flood    40 handshakes nobody finishes (more than the records), then a
           client: answered through a SYN cookie; made-up cookies and a
           cookie brought back on another port are refused; the peer's MSS
           comes back with the cookie; 3000 SYNs, then a client gets in
  cookie_data  every record held, then a client as Python's http.client on
           Linux: SYN with Linux options, ACK, header block and body in
           three segments; none may draw a RST (the body's sequence number
           is not the one the cookie was made with), a data segment that
           acknowledges no cookie still does; once a record frees, the
           request sent again is answered through the cookie
  peer     the TCP per-peer cap, at the image's default (16) and with
           tcp_peer_conns=8 in LLM.CFG: one address opens 4 more connections
           than the cap and holds them: the cap's worth are answered, the other
           SYNs get nothing (no RST, no cookie); another address is answered at
           once without a cookie; once one of the first address's connections
           ends, its next SYN is answered; with every record held by full
           shares, one more address still gets in through a SYN cookie
  dhcp     OFFERs with another xid, another chaddr or no server id get no
           REQUEST; an ACK or NAK from another server, an ACK for another
           chaddr, change nothing; the real OFFER and ACK bind the address
  arp      the metadata client's ARP for the gateway: replies naming someone
           else as target, gratuitous ones, replies from another address or
           naming a group address are not taken; the real one is, and replies
           after it (gratuitous or not) do not move the gateway

    net_test.py --efi build/a64/bm/echo/BOOTAA64.EFI --selftest-efi build/a64/bm/selftest/BOOTAA64.EFI [case ...]
    net_test.py --arch x86 --efi ... --selftest-efi ... [case ...]
"""
import argparse, json, os, re, struct, sys, time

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


def boot(args, efi=None, cpu="max", cfg=tcp_test.CFG, tcp_peer_conns=32):
    net = Net()
    a = argparse.Namespace(**vars(args))
    if efi:
        a.efi = efi
    kw = {"cpu": cpu, "tcp_peer_conns": tcp_peer_conns}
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
        boots = []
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
                t0 = time.time()
                seqs = isns(t, range(30000, 30064))
                swept = time.time() - t0
                judge_isns(t, "%s boot %d" % (label, n + 1), seqs)
                if seqs is None:
                    continue
                boots.append((seqs, swept))
                t0 = time.time()
                again = isns(t, [30000])
                dt = time.time() - t0 + 1.0
                if again:
                    d = (again[0] - seqs[0]) & 0xFFFFFFFF
                    t.check(0 < d < 250000 * (dt + 60), "%s: the same peer and port again: %d ahead (the 4 us clock)" % (label, d))
                t.healthy("%s: ISNs" % label)
            finally:
                m.close()
        if len(boots) == 2:
            t.check(*boots_unrelated(label, *boots))


def boots_unrelated(label, boot1, boot2):
    """Two boots' ISNs for the same peer and ports 30000-30063. Under one key,
    port i's two numbers differ by the clock between the boots plus how far
    each boot's clock moved during its own sweep: every port's difference is
    port 30000's give or take 250000 per second of the sweeps (as measured).
    Under unrelated keys each port's difference is its own random number,
    within that window of port 30000's with a chance of about w / 2^31. A
    single port pair is not enough: two random numbers fall within 2^24 of
    each other once in 128 boots."""
    (s1, e1), (s2, e2) = boot1, boot2
    w = int(250000 * (e1 + e2 + 1))             # the 4 us clock, a second to spare
    diffs = [(b - a) & 0xFFFFFFFF for a, b in zip(s1, s2)]
    near = 0
    for d in diffs[1:]:
        x = (d - diffs[0]) & 0xFFFFFFFF
        near += min(x, 2 ** 32 - x) <= w
    # one key: all 63 near; unrelated keys: about 63 * w / 2^31 (here well under 1)
    return (near < len(diffs) // 2,
            "%s: two boots give unrelated numbers for the same peer and port "
            "(%d of %d ports' differences within %d of the first's)" % (label, near, len(diffs) - 1, w))


def cookie_get(t, c, path="/healthz", tries=6):
    """Finish a handshake whose SYN-ACK may carry a cookie, send a request
    (again each second, as a client's retransmission would, while the image
    waits for a record to free) -> the answer's bytes, or None."""
    c.ack()
    for _ in range(tries):
        c.net.send(c.port, c.snd, c.rcv, ACK | tcp_test.PSH, tcp_test.request(path), src=c.src)
        c.pump(1.0)
        if c.data:
            c.snd = (c.snd + len(tcp_test.request(path))) & 0xFFFFFFFF
            c.pump(2.0)
            return c.data
    return None


def mss_through_cookie(t, half):
    """Every record in a handshake (`half`), then a client whose SYN says MSS
    1000 and gets a cookie: its request, again each second until the image
    acknowledges it (a record frees once a handshake's SYN-ACK has gone out
    again). The acknowledgement may come alone, the answer after it ->
    (the answer's segment sizes, the counters once `half` is let go)."""
    net = t.net
    for c in half:
        c.syn()
    q = Conn(net, t.port())
    net.send(q.port, q.iss, 0, SYN, mss=1000)
    sizes = []
    if q.synack(1.0):
        q.ack()
        req = tcp_test.request("/v1/internal/boot")
        acked, again, end = False, 0, time.time() + 10
        while time.time() < end:
            if not acked and time.time() >= again:
                net.send(q.port, q.snd, q.rcv, ACK | tcp_test.PSH, req)
                again = time.time() + 1.0
            s = net.recv(q.port, 2.0 if sizes else 0.1)
            if s is None:
                if sizes:
                    break                       # the answer is over
                continue
            if s.flags & RST:
                break
            if not acked and (s.ack - q.snd) & 0xFFFFFFFF == len(req):
                acked = True
                q.snd = (q.snd + len(req)) & 0xFFFFFFFF
            if s.data:
                sizes.append(len(s.data))
                q.rcv = (s.seq + len(s.data)) & 0xFFFFFFFF
                q.ack()
            if s.flags & tcp_test.FIN:
                break
    for h in half:
        net.send(h.port, h.iss + 1, 0, RST)
    time.sleep(0.2)
    net.drain()
    return sizes, tcp_test.counters(net, t.port())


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
        accepted = n2 and n2["tcp_syn_cookies_accepted"]
        for _ in range(3):
            sizes, n3 = mss_through_cookie(t, half)
            took = n3 and n3["tcp_syn_cookies_accepted"] - accepted
            accepted = n3 and n3["tcp_syn_cookies_accepted"]
            if took or not sizes or max(sizes) <= 536:
                break
            # a record of its own (a handshake's SYN-ACK went out again before
            # the client's SYN came, and that handshake gave way): not this case
            print("     MSS 1000: answered from a record, not a cookie (%s); again" % (sizes[:6],))
        t.check(took == 1 and sizes and max(sizes) <= 536 and sum(sizes) > 536,
                "MSS 1000 through a cookie: segments of at most 536 bytes (%s, cookies accepted %s)"
                % (sizes[:6], took))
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


# ---- DHCP and ARP: this script is the network's server and gateway ----
BCAST = b"\xff" * 6
SERVER_MAC = bytes.fromhex("525400aa0001")
ROGUE_MAC = bytes.fromhex("525400bb0002")


def ip_udp(src, dst, sport, dport, payload):
    udp = struct.pack("!HHHH", sport, dport, 8 + len(payload), 0) + payload
    ip = struct.pack("!BBHHHBBH", 0x45, 0, 20 + len(udp), 0, 0, 64, 17, 0) + src + dst
    ip = ip[:10] + struct.pack("!H", tcp_test.csum(ip)) + ip[12:]
    return ip + udp


def bootp(op_type, xid, chaddr, yiaddr, server=None, extra=b""):
    m = struct.pack("!BBBBIHH", 2, 1, 6, 0, xid, 0, 0) + b"\0" * 4 + yiaddr + b"\0" * 8
    m += chaddr + b"\0" * 10 + b"\0" * 192 + bytes.fromhex("63825363")
    m += bytes([53, 1, op_type])
    if server:
        m += bytes([54, 4]) + server
    m += bytes([1, 4]) + socket_aton("255.255.255.0") + bytes([3, 4]) + socket_aton("10.0.2.2")
    m += bytes([51, 4]) + struct.pack("!I", 3600) + extra + b"\xff"
    return m


def socket_aton(a):
    import socket
    return socket.inet_aton(a)


def dhcp_frames(net, timeout, until=None):
    """DHCP messages the image broadcasts within `timeout` (or up to the first
    of type `until`) -> list of (type, xid, chaddr, options)."""
    out, end = [], time.time() + timeout
    while time.time() < end:
        f = net.frame(end - time.time())
        if not f or f[12:14] != b"\x08\x00" or f[23] != 17:
            continue
        ihl = (f[14] & 15) * 4
        udp = f[14 + ihl:]
        if struct.unpack("!H", udp[2:4])[0] != 67:
            continue
        b = udp[8:]
        net.img_mac = f[6:12]
        opts, i = {}, 240
        while i + 1 < len(b) and b[i] != 255:
            if b[i] == 0:
                i += 1
                continue
            opts[b[i]] = b[i + 2:i + 2 + b[i + 1]]
            i += 2 + b[i + 1]
        out.append((opts.get(53, b"\0")[0], struct.unpack("!I", b[4:8])[0], b[28:34], opts))
        if until is not None and out[-1][0] == until:
            break
    return out


def send_dhcp(net, msg, src_mac=SERVER_MAC, server_ip="10.0.2.2"):
    net.send_frame(BCAST + src_mac + b"\x08\x00" +
                   ip_udp(socket_aton(server_ip), b"\xff" * 4, 67, 68, msg))


def arp_for(net, ip, timeout=1.0):
    """Does the image answer ARP for `ip`?"""
    req = BCAST + tcp_test.MY_MAC + b"\x08\x06" + struct.pack("!HHBBH", 1, 0x0800, 6, 4, 1) + \
        tcp_test.MY_MAC + tcp_test.MY_IP + b"\0" * 6 + socket_aton(ip)
    net.send_frame(req)
    end = time.time() + timeout
    while time.time() < end:
        f = net.frame(end - time.time())
        if f and f[12:14] == b"\x08\x06" and f[20:22] == b"\x00\x02" and f[28:32] == socket_aton(ip):
            return True
    return False


def case_dhcp(args, t):
    cfg = "mode=server\nport=8080\nmodel=LLM.CFG\n"
    net, m = boot(args, cfg=cfg)
    t.net = net
    S1, S2 = socket_aton("10.0.2.2"), socket_aton("10.0.2.3")
    GOOD, BAD = socket_aton("10.0.2.15"), socket_aton("10.0.2.99")
    try:
        d = [x for x in dhcp_frames(net, 60, until=1) if x[0] == 1]
        if not t.check(bool(d), "dhcp: a DISCOVER"):
            return
        _, xid, mac, _ = d[0]
        t.check(mac == net.img_mac, "dhcp: chaddr is the card's address")
        def requests(seconds):
            return [x for x in dhcp_frames(net, seconds, until=3) if x[0] == 3]
        # OFFERs that are not for us
        send_dhcp(net, bootp(2, xid ^ 1, mac, BAD, S2), ROGUE_MAC, "10.0.2.3")
        send_dhcp(net, bootp(2, xid, ROGUE_MAC, BAD, S2), ROGUE_MAC, "10.0.2.3")
        send_dhcp(net, bootp(2, xid, mac, BAD, None), ROGUE_MAC, "10.0.2.3")
        r = requests(1.5)
        t.check(not r, "dhcp: OFFERs with another xid, another chaddr, no server id: no REQUEST (%d)" % len(r))
        # the real OFFER
        send_dhcp(net, bootp(2, xid, mac, GOOD, S1))
        r = requests(1.5)
        ok = bool(r) and r[0][3].get(54) == S1 and r[0][3].get(50) == GOOD
        t.check(ok, "dhcp: the real OFFER gets a REQUEST naming its server and address")
        # an ACK and a NAK from another server, an ACK for another chaddr
        # (a NAK it took would bring a DISCOVER at once; its own timer would
        # after 2 s, so the real ACK follows within one second)
        send_dhcp(net, bootp(5, xid, mac, BAD, S2), ROGUE_MAC, "10.0.2.3")
        send_dhcp(net, bootp(6, xid, mac, BAD, S2), ROGUE_MAC, "10.0.2.3")
        send_dhcp(net, bootp(5, xid, ROGUE_MAC, BAD, S1))
        got = dhcp_frames(net, 0.4)
        t.check(not [x for x in got if x[0] == 1], "dhcp: a NAK from another server does not start over (no DISCOVER)")
        t.check(not arp_for(net, "10.0.2.99", 0.3), "dhcp: an ACK from another server or for another chaddr binds nothing")
        # the real ACK
        send_dhcp(net, bootp(5, xid, mac, GOOD, S1))
        m.wait_for(b"http: listening")
        t.check(b"net: address 10.0.2.15" in m.serial(), "dhcp: bound to the address of the real ACK")
        t.check(arp_for(net, "10.0.2.15"), "dhcp: ARP answered for it")
        if b"*** " in m.serial():
            t.check(False, "the machine reported a fault")
    finally:
        m.close()


def arp_reply(net, sender_mac, sender_ip, eth_dst, target_mac, target_ip):
    return eth_dst + sender_mac + b"\x08\x06" + struct.pack("!HHBBH", 1, 0x0800, 6, 4, 2) + \
        sender_mac + socket_aton(sender_ip) + target_mac + target_ip


def case_arp(args, t):
    """The metadata client's next hop (the gateway, 10.0.2.2) by ARP."""
    cfg = tcp_test.CFG + "metadata=aws\nmetadata_addr=169.254.169.254\n"
    net, m = boot(args, cfg=cfg)
    t.net = net
    GW1, GW2 = tcp_test.MY_MAC, ROGUE_MAC
    try:
        img = None
        end = time.time() + 60
        while time.time() < end and img is None:   # the image's request for the gateway
            f = net.frame(end - time.time())
            if f and f[12:14] == b"\x08\x06" and f[20:22] == b"\x00\x01" and f[38:42] == socket_aton("10.0.2.2"):
                img = f[6:12]
        if not t.check(img is not None, "arp: the image asks for the gateway"):
            return
        net.img_mac = img
        ip = tcp_test.IMG_IP
        # replies it must not take: naming someone else as target, gratuitous (broadcast,
        # target the gateway itself), from another address, naming a group address
        net.send_frame(arp_reply(net, GW2, "10.0.2.2", img, ROGUE_MAC, ip))
        net.send_frame(arp_reply(net, GW2, "10.0.2.2", BCAST, BCAST, socket_aton("10.0.2.2")))
        net.send_frame(arp_reply(net, GW2, "10.0.2.9", img, img, ip))
        net.send_frame(arp_reply(net, bytes.fromhex("010000000001"), "10.0.2.2", img, img, ip))
        time.sleep(0.3)
        # the real reply
        net.send_frame(arp_reply(net, GW1, "10.0.2.2", img, img, ip))
        dsts = []
        spoofed = False
        end = time.time() + 12
        while time.time() < end:
            f = net.frame(end - time.time())
            if f is None:
                continue
            if f[12:14] == b"\x08\x00" and f[23] == 6 and f[30:34] == socket_aton("169.254.169.254"):
                dsts.append(f[0:6])
                if not spoofed:                 # resolved: now claim the gateway moved
                    net.send_frame(arp_reply(net, GW2, "10.0.2.2", img, img, ip))
                    net.send_frame(arp_reply(net, GW2, "10.0.2.2", BCAST, BCAST, socket_aton("10.0.2.2")))
                    spoofed = True
            if b"http: listening" in m.serial():
                break
        t.check(len(dsts) >= 2 and all(d == GW1 for d in dsts),
                "arp: every segment to the metadata service goes to the gateway's real address (%d segments: %s)"
                % (len(dsts), sorted({d.hex() for d in dsts})))
        m.wait_for(b"http: listening")
        if b"*** " in m.serial():
            t.check(False, "the machine reported a fault")
    finally:
        m.close()


def linux_syn_opts():
    """What a Linux client's SYN carries: MSS, SACK permitted, timestamps, window scale."""
    return struct.pack("!BBHBBBBIIBBBB", 2, 4, 1460, 4, 2, 8, 10,
                       int(time.time() * 1000) & 0xFFFFFFFF, 0, 1, 3, 3, 7)


def case_cookie_data(args, t):
    net, m = boot(args)
    t.net = net
    held = []
    try:
        m.wait_for(b"http: listening")
        if not t.check(net.arp() is not None, "cookie_data: ARP answered"):
            return
        before = tcp_test.counters(net, t.port())
        # every record held by a connection that has sent no request yet
        for p in range(45000, 45000 + 64):
            c = Conn(net, p)
            c.syn()
            s = c.synack(1.0)
            if s is None:
                break
            c.ack()
            held.append(c)
            time.sleep(0.01)
            if len(held) >= 32:
                break
        net.drain()
        # a client as Python's http.client is one on Linux: options in its SYN, then
        # the ACK, the header block and the body as three segments sent at once
        c = Conn(net, t.port())
        net.send(c.port, c.iss, 0, SYN, opts=linux_syn_opts())
        sa = c.synack(1.0)
        if not t.check(sa is not None, "a SYN with Linux options while every record is held: SYN-ACK"):
            return
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).encode()
        head = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n"
                b"Content-Length: %d\r\nConnection: close\r\n\r\n" % len(body))
        c.ack()
        net.send(c.port, c.snd, c.rcv, ACK | tcp_test.PSH, head)
        net.send(c.port, c.snd + len(head), c.rcv, ACK | tcp_test.PSH, body)
        got = net.quiet(c.port, 1.0)
        t.check(not any(s.flags & RST for s in got),
                "no record free: the cookie's ACK, header and body segments get no RST (%s)" % got[:3])
        # a data segment whose acknowledgement is no cookie of now is still refused
        # (the real cookie with its time slot moved by 16)
        p = t.port()
        net.send(p, 777, (sa.seq ^ 0x80) + 1, ACK | tcp_test.PSH, head)
        s = net.recv(p, 1.0)
        t.check(s is not None and s.flags & RST, "a data segment acknowledging no cookie is refused with RST (%r)" % s)
        # a record frees; the client sends again from its first unacknowledged byte
        h = held.pop()
        net.send(h.port, h.snd, 0, RST)
        time.sleep(0.2)
        data = b""
        for _ in range(6):
            net.send(c.port, c.snd, c.rcv, ACK | tcp_test.PSH, head + body)
            c.pump(1.0)
            if c.data:
                c.snd = (c.snd + len(head) + len(body)) & 0xFFFFFFFF
                c.pump(2.0)
                data = c.data
                break
        t.check(data.startswith(b"HTTP/1.1 200") and c.fin and not c.reset,
                "then the request sent again is answered through the cookie (%r)" % data[:40])
        for h in held:
            net.send(h.port, h.snd, 0, RST)
        held = []
        time.sleep(0.2)
        net.drain()
        n = tcp_test.counters(net, t.port())
        t.check(n and n["tcp_syn_cookies_accepted"] > before["tcp_syn_cookies_accepted"],
                "cookies sent %d, accepted %d" % (n and n["tcp_syn_cookies_sent"], n and n["tcp_syn_cookies_accepted"]))
        t.healthy("cookie_data", limit=1.0)
        if b"*** " in m.serial():
            t.check(False, "the machine reported a fault")
    finally:
        for h in held:
            net.send(h.port, h.snd, 0, RST)
        m.close()


def peer_ip(n):
    """An address off the image's subnet; it comes through this script as the router."""
    return socket_aton("192.0.2.%d" % n)


def get_from(t, src, path="/healthz", timeout=2.0):
    """tcp_test.get from address `src` -> (seconds, body or None)."""
    t0 = time.time()
    c = Conn(t.net, t.port(), src=src)
    if not c.open(timeout):
        return time.time() - t0, None
    c.write(tcp_test.request(path))
    c.pump(timeout)
    if not c.fin:
        return time.time() - t0, None
    c.close()
    head, _, body = c.data.partition(b"\r\n\r\n")
    return time.time() - t0, body if head.startswith(b"HTTP/1.1 200") else None


def counters_from(t, src):
    _, body = get_from(t, src, "/v1/internal/boot")
    return json.loads(body)["nic"] if body else None


def hold(t, src, n, ports):
    """Up to n connections from `src`, handshakes finished, no request ->
    (held connections, SYNs that got no answer)."""
    held, silent = [], 0
    for _ in range(n):
        c = Conn(t.net, next(ports), src=src)
        c.syn()
        if c.synack(1.0):
            c.ack()
            held.append(c)
        elif not c.reset:
            silent += 1
    return held, silent


def peer_case(args, t, label, cfg_extra, cap):
    """The TCP per-peer cap of `cap` records (the image's default, or set by
    `cfg_extra` in LLM.CFG): one address holds cap + 4 connections, the rest
    see the cap work, then 32 / cap addresses fill every record and one more
    gets in through a SYN cookie."""
    net, m = boot(args, cfg=tcp_test.CFG + cfg_extra, tcp_peer_conns=None)
    t.net = net
    held = []
    ports = iter(range(46000, 48000))
    A, B = tcp_test.MY_IP, peer_ip(7)
    try:
        log = m.wait_for(b"http: listening")
        t.check(b"tcp: per-peer cap %d connections per client address" % cap in log,
                "%s: console says the cap is %d" % (label, cap))
        if not t.check(net.arp() is not None, "%s: ARP answered" % label):
            return
        before = counters_from(t, B)
        mine, silent = hold(t, A, cap + 4, ports)
        held += mine
        t.check(len(mine) == cap and silent == 4,
                "%s: one address, %d connections held: %d answered, %d SYNs without an answer (want %d and 4)"
                % (label, cap + 4, len(mine), silent, cap))
        dt, body = get_from(t, B)
        t.check(body == b"ok\n" and dt < 1.0, "%s: another address is answered at once (%.3f s)" % (label, dt))
        n = counters_from(t, B)
        t.check(n and n["tcp_peer_full"] - before["tcp_peer_full"] >= 4
                and n["tcp_syn_cookies_sent"] == before["tcp_syn_cookies_sent"],
                "%s: counted as tcp_peer_full (%s), no SYN cookie sent (%s)" %
                (label, n and n["tcp_peer_full"] - before["tcp_peer_full"],
                 n and n["tcp_syn_cookies_sent"] - before["tcp_syn_cookies_sent"]))
        gone = mine.pop()
        held.remove(gone)
        gone.rst()
        time.sleep(0.2)
        dt, body = get_from(t, A)
        t.check(body == b"ok\n", "%s: one of them ends: the address's next connection is answered (%.3f s)" % (label, dt))
        more, _ = hold(t, A, 1, ports)
        held += more
        for k in range(32 // cap - 1):          # more addresses' full shares: every record held
            more, _ = hold(t, peer_ip(11 + k), cap, ports)
            held += more
        t.check(len(held) == 32, "%s: %d addresses hold %d records" % (label, 32 // cap, len(held)))
        net.drain()
        c = Conn(net, t.port(), src=peer_ip(60))
        c.syn()
        sa = c.synack(1.0)
        n1 = counters_from(t, B)                # waits as a cookie peer: nothing frees
        if sa:
            held.pop().rst()                    # until a connection ends
            time.sleep(0.2)
        body = cookie_get(t, c) if sa else None
        t.check(body is not None and body.endswith(b"ok\n") and n1 is None,
                "%s: every record held: one more address gets a SYN cookie, and in once a record frees (%s)"
                % (label, body and body[-20:]))
        for h in held:
            h.rst()
        held = []
        time.sleep(0.2)
        net.drain()
        n2 = counters_from(t, B)
        t.check(n2 and n2["tcp_syn_cookies_accepted"] > n["tcp_syn_cookies_accepted"],
                "%s: cookies accepted %s" % (label, n2 and n2["tcp_syn_cookies_accepted"] - n["tcp_syn_cookies_accepted"]))
        t.healthy(label, limit=1.0)
        if b"*** " in m.serial():
            t.check(False, "the machine reported a fault")
    finally:
        for h in held:
            h.rst()
        m.close()


def case_peer(args, t):
    peer_case(args, t, "peer (default)", "", 16)
    peer_case(args, t, "peer (tcp_peer_conns=8)", "tcp_peer_conns=8\n", 8)

CASES = [("siphash", case_siphash), ("isn", case_isn), ("flood", case_flood),
         ("cookie_data", case_cookie_data), ("peer", case_peer), ("dhcp", case_dhcp), ("arp", case_arp)]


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

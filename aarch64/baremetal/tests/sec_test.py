#!/usr/bin/env python3
"""sec_test.py -- the bare-metal image against a hostile peer.

Same wire as tcp_test.py (the image's virtio-net card on a UDP socket, this
script is the whole network). Cases:

  token_empty  `token=` with nothing after it: the image must not say a token
               is required while serving everyone, and the power routes must
               stay closed (own boot)
  path_log     control characters in the request path never reach the console
  slowloris    a request sent a byte at a time is dropped at the read deadline
               and does not keep its connection record
  slow_reader  a client that takes its answer a byte at a time is dropped;
               other requests are answered again afterwards
  linger       a closed connection whose peer acknowledges a byte at a time
               gives its record back
  malformed    truncated and inconsistent Ethernet / ARP / IPv4 / TCP headers,
               options that run past the header, fragments, bad lengths
  http         malformed request lines, headers, lengths and JSON bodies
  fuzz         seeded random frames, segments, requests and JSON bodies for
               --seconds; the image must report no fault and answer afterwards

    sec_test.py --efi build/a64/bm/echo/BOOTAA64.EFI [case ...]
    sec_test.py --arch x86 --efi build/x86/bm/echo/BOOTX64.EFI [case ...]
"""
import argparse, json, os, random, socket, struct, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bm_test
import tcp_test
from tcp_test import ACK, FIN, PSH, RST, SYN, MY_MAC, MY_IP, IMG_IP, PORT, Conn, Net, T, csum, get

CFG = tcp_test.CFG


def ip_frame(net, proto, payload, src=MY_IP, dst=IMG_IP, vihl=0x45, total=None, frag=0x4000,
             opts=b"", bad_sum=False):
    total = 20 + len(opts) + len(payload) if total is None else total
    ip = struct.pack("!BBHHHBBH", vihl, 0, total & 0xFFFF, 1, frag, 64, proto, 0) + src + dst + opts
    c = csum(ip) ^ (0x1111 if bad_sum else 0)
    ip = ip[:10] + struct.pack("!H", c) + ip[12:]
    return net.img_mac + MY_MAC + b"\x08\x00" + ip + payload


def tcp_seg(sport, dport, seq, ack, flags, data=b"", win=65535, opts=b"", off=None, src=MY_IP, fix_sum=True):
    off = (5 + len(opts) // 4) if off is None else off
    tcp = struct.pack("!HHIIBBHHH", sport, dport, seq & 0xFFFFFFFF, ack & 0xFFFFFFFF,
                      (off & 15) << 4, flags, win, 0, 0) + opts + data
    if fix_sum:
        pseudo = src + IMG_IP + struct.pack("!BBH", 0, 6, len(tcp))
        tcp = tcp[:16] + struct.pack("!H", csum(pseudo + tcp)) + tcp[18:]
    return tcp


def send_all(net, c, raw, timeout=20.0):
    """Send `raw` a few segments at a time, again where the image did not
    acknowledge them (a burst can overrun the card's queue) -> True if all of
    it was acknowledged. Whatever the image sends meanwhile is kept for pump."""
    base, acked, end = c.snd, 0, time.time() + timeout
    keep = []
    while acked < len(raw) and time.time() < end and not c.reset:
        for i in range(acked, min(acked + 8 * 1400, len(raw)), 1400):
            net.send(c.port, base + i, c.rcv, ACK | PSH, raw[i:i + 1400])
        t1 = time.time() + 0.3
        while time.time() < t1:
            s = net.recv(c.port, max(t1 - time.time(), 0.001))
            if s is None:
                break
            if s.flags & RST:
                c.reset = True
                break
            if s.data or s.flags & FIN:
                keep.append(s)
            a = (s.ack - base) & 0xFFFFFFFF
            if s.flags & ACK and acked < a <= len(raw):
                acked = a
                if acked >= min(acked + 8 * 1400, len(raw)):
                    break
    c.snd = (base + acked) & 0xFFFFFFFF
    net.backlog = keep + net.backlog
    return acked == len(raw)


def exchange(net, port, raw, timeout=3.0):
    """Send `raw` on a new connection -> everything the image answered, or None."""
    c = Conn(net, port)
    if not c.open(timeout):
        return None
    if len(raw) <= 1400:
        c.write(raw)
    else:
        send_all(net, c, raw)
    c.pump(timeout)
    if c.fin:
        c.close()
    else:
        c.rst()
    return c.data


def status(data):
    if not data or not data.startswith(b"HTTP/1.1 "):
        return 0
    return int(data[9:12])


def post_raw(body, path="/v1/chat/completions", extra=b""):
    return b"POST " + path.encode() + b" HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n" + extra + \
        b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body


def no_fault(t, m, what):
    return t.check(b"*** " not in m.serial() and m.proc.poll() is None, "%s: no fault on the console" % what)


# ---------------------------------------------------------------- cases ----

def case_path_log(t, m):
    marker = b"power: forged-line"
    for path in (b"/x\n" + marker, b"/x\x1b[2J" + marker, b"/x\x00" + marker, b"/x\x7f" + marker, b"/\xff\xfe"):
        d = exchange(t.net, t.port(), b"GET " + path + b" HTTP/1.1\r\nHost: t\r\n\r\n")
        t.check(status(d) == 400, "path %r is refused with 400 (got %d)" % (path[:8], status(d)))
    time.sleep(0.3)
    s = m.serial()
    s = s[s.find(b"http: listening"):]              # (the firmware clears the screen before that)
    t.check(b"\n" + marker not in s and b"\x1b[2J" not in s and b"\x00" + marker not in s,
            "no byte of those paths reached the console")
    t.healthy("path_log")


def case_slowloris(t, m):
    """One byte every 3 s keeps the peer 'seen'; the request must still end at the deadline."""
    conns = []
    for _ in range(8):                              # (before SYN cookies: every record)
        c = Conn(t.net, t.port())
        if not c.open():
            t.check(False, "slowloris: connection opened")
            return
        c.write(b"GET /healthz HTTP/1.1\r\n")
        conns.append(c)
    t0 = time.time()
    dropped = None
    text = b"X-Pad: " + b"a" * 200
    i = 0
    while time.time() - t0 < 50:
        for c in conns:
            c.write(text[i % len(text):i % len(text) + 1])
        i += 1
        end = time.time() + 3
        while time.time() < end:
            for c in conns:
                s = t.net.recv(c.port, 0.05)
                if s and s.flags & RST:
                    c.reset = True
        if all(c.reset for c in conns):
            dropped = time.time() - t0
            break
    t.check(dropped is not None and dropped < 45,
            "8 trickling connections are reset at the read deadline (%s)" %
            ("%.0f s" % dropped if dropped else "still open after 50 s"))
    for c in conns:
        if not c.reset:
            c.rst()
    time.sleep(0.2)
    t.net.drain()
    t.healthy("slowloris", limit=1.0)


def big_request(n):
    text = ("line of the big message. " * (n // 25 + 1))[:n]
    return post_raw(json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": 32768}).encode())


def case_slow_reader(t, m):
    """The answer is taken one byte per probe; the image may not wait for ever."""
    c = Conn(t.net, t.port())
    if not c.open():
        return t.check(False, "slow_reader: connection opened")
    if not send_all(t.net, c, big_request(150000)):
        return t.check(False, "slow_reader: request sent")
    t0 = time.time()
    got = 0
    while time.time() - t0 < 60 and not c.reset:
        s = t.net.recv(c.port, 0.5)
        if s is None:
            continue
        if s.flags & RST:
            c.reset = True
            break
        if s.seq == c.rcv and s.data:               # take one byte, close the window
            c.rcv = (c.rcv + 1) & 0xFFFFFFFF
            got += 1
        t.net.send(c.port, c.snd, c.rcv, ACK, win=0)
    dt = time.time() - t0
    t.check(c.reset and dt < 40, "a reader taking one byte per probe is reset (%s, %d bytes taken)" %
            ("%.0f s" % dt if c.reset else "not within 60 s", got))
    dt, body = get(t.net, t.port(), timeout=2.0)    # before we let go of it ourselves
    t.check(body == b"ok\n", "another request is answered by then (%s)" % ("%.3f s" % dt if body else "no answer in 2 s"))
    if not c.reset:
        c.rst()
    time.sleep(0.2)
    t.net.drain()
    t.healthy("slow_reader", limit=1.0)


def case_linger(t, m):
    """After the image's close: acknowledge one byte per retransmission, for ever."""
    held = []
    for _ in range(8):
        c = Conn(t.net, t.port())
        if not c.open():
            return t.check(False, "linger: connection opened")
        c.write(tcp_test.request("/v1/internal/boot"))
        held.append(c)
    t0 = time.time()
    while time.time() - t0 < 40 and not all(c.reset for c in held):
        for c in held:
            if c.reset:
                continue
            s = t.net.recv(c.port, 0.05)
            if s is None:
                continue
            if s.flags & RST:
                c.reset = True
            elif s.seq == c.rcv and s.data:
                c.rcv = (c.rcv + 1) & 0xFFFFFFFF
                t.net.send(c.port, c.snd, c.rcv, ACK, win=0)
            else:
                t.net.send(c.port, c.snd, c.rcv, ACK, win=0)
    dt = time.time() - t0
    n = sum(c.reset for c in held)
    t.check(n == 8 and dt < 30, "8 closed connections with a trickling peer are given up (%d of 8 after %.0f s)" % (n, dt))
    for c in held:
        if not c.reset:
            c.rst()
    time.sleep(0.2)
    t.net.drain()
    t.healthy("linger", limit=1.0)


def case_malformed(t, m):
    net = t.net
    mac = net.img_mac
    frames = []
    # Ethernet: runts and unknown types
    for n in (0, 1, 13, 14, 15, 33, 34):
        frames.append((mac + MY_MAC + b"\x08\x00" + b"\x45" * 64)[:n])
    frames.append(mac + MY_MAC + b"\x86\xdd" + os.urandom(60))
    # ARP: short, wrong sizes, wrong opcode
    arp = struct.pack("!HHBBH", 1, 0x0800, 6, 4, 1) + MY_MAC + MY_IP + b"\0" * 6 + IMG_IP
    for n in (8, 20, 27):
        frames.append(b"\xff" * 6 + MY_MAC + b"\x08\x06" + arp[:n])
    frames.append(b"\xff" * 6 + MY_MAC + b"\x08\x06" + struct.pack("!HHBBH", 1, 0x0800, 255, 255, 1) + arp[8:])
    # IPv4: header lengths, total lengths, fragments, options, checksums
    syn = tcp_seg(30001, PORT, 1, 0, SYN, opts=struct.pack("!BBH", 2, 4, 1460))
    for vihl in (0x40, 0x41, 0x44, 0x4F, 0x65, 0x05):
        frames.append(ip_frame(net, 6, syn, vihl=vihl))
    for total in (0, 19, 20, 21, 39, 0xFFFF, 1501, 9000):
        frames.append(ip_frame(net, 6, syn, total=total))
    for frag in (0x2000, 0x0001, 0x3FFF, 0x1FFF, 0x2001):
        frames.append(ip_frame(net, 6, syn, frag=frag))
    frames.append(ip_frame(net, 6, syn, opts=b"\x07\x27\x04" + b"\0" * 37, vihl=0x4F))
    frames.append(ip_frame(net, 6, syn, opts=b"\x44\xff\xff\xff", vihl=0x46))
    frames.append(ip_frame(net, 6, syn, bad_sum=True))
    frames.append(ip_frame(net, 6, syn, dst=b"\xff\xff\xff\xff"))
    frames.append(ip_frame(net, 6, syn, src=IMG_IP))
    frames.append(ip_frame(net, 6, syn, src=b"\xff\xff\xff\xff"))
    frames.append(ip_frame(net, 6, syn, src=b"\0\0\0\0"))
    frames.append(ip_frame(net, 1, b"\x08\x00" + os.urandom(6)))
    frames.append(ip_frame(net, 1, b"\x08"))
    frames.append(ip_frame(net, 1, b"\x08\x00\x00\x00" + b"p" * 1472))
    frames.append(ip_frame(net, 17, struct.pack("!HHHH", 67, 68, 8, 0)))
    frames.append(ip_frame(net, 17, struct.pack("!HHHH", 67, 68, 0xFFFF, 0) + b"\x02" + os.urandom(300)))
    frames.append(ip_frame(net, 17, b"\0\x43\0\x44"))
    frames.append(ip_frame(net, 255, os.urandom(40)))
    # TCP: data offsets, options past the header, flag mixes, short headers
    for off in (0, 1, 4, 6, 15):
        frames.append(ip_frame(net, 6, tcp_seg(30002, PORT, 1, 0, SYN, off=off)))
    for opts in (b"\x02\x04", b"\x02", b"\x02\x00\x00\x00", b"\x02\x01\x00\x00", b"\x03\xff\x00\x00",
                 b"\x01" * 40, b"\x02\x04\xff\xff" * 10, b"\x08\x0a" + b"\0" * 8 + b"\x02\x04",
                 b"\x01\x01\x01\x02", b"\x02\x04\x00\x00", b"\x02\x04\x00\x01"):
        o = opts.ljust((len(opts) + 3) & ~3, b"\x02" if opts.endswith(b"\x02") else b"\0")
        frames.append(ip_frame(net, 6, tcp_seg(30003, PORT, 7, 0, SYN, opts=o)))
    for flags in (0, FIN, SYN | FIN, SYN | RST, SYN | FIN | RST | PSH | ACK | 0x20, RST, RST | ACK, 0xFF, PSH, ACK):
        frames.append(ip_frame(net, 6, tcp_seg(30004, PORT, 9, 9, flags, data=b"GET / HTTP/1.1\r\n\r\n")))
    for n in (0, 1, 8, 19):
        frames.append(ip_frame(net, 6, tcp_seg(30005, PORT, 1, 0, SYN)[:n]))
    frames.append(ip_frame(net, 6, tcp_seg(30006, PORT, 1, 0, SYN, fix_sum=False)))
    for f in frames:
        net.send_frame(f)
        net.frame(0.01)
    time.sleep(0.5)
    net.drain()
    no_fault(t, m, "%d malformed frames" % len(frames))
    t.healthy("malformed", limit=1.0)

    # an open connection: sequence numbers and acknowledgements far off, data past
    # the window, overlapping and repeated segments, a FIN in the middle, then RSTs
    c = Conn(net, t.port())
    if not c.open():
        return t.check(False, "malformed: connection opened")
    for seq_off, ack_off, flags, data in (
            (0x7FFFFFFF, 0, ACK | PSH, b"x" * 100), (-1000, 0, ACK | PSH, b"y" * 2000),
            (0, 0x7FFFFFFF, ACK, b""), (0, -5, ACK, b""), (0, 100000, ACK, b""),
            (5, 0, ACK | PSH, b"gap"), (0, 0, ACK | PSH | 0x20, b"GET /hea"), (-4, 0, ACK | PSH, b"/heaXlthz"),
            (100, 0, FIN | ACK, b""), (1, 0, RST, b""), (-1, 0, RST, b""), (70000, 0, RST | ACK, b"")):
        seg = tcp_seg(c.port, PORT, c.snd + seq_off, c.rcv + ack_off, flags, data=data)
        net.send_frame(ip_frame(net, 6, seg))
        net.frame(0.02)
    c.snd = (c.snd + 8) & 0xFFFFFFFF                # "GET /hea" was taken in sequence
    c.write(b"lthz HTTP/1.1\r\n\r\n")
    c.pump(3.0)
    t.check(c.fin and b"\r\n\r\nok\n" in c.data, "a connection that saw stray segments still answers its request")
    if c.fin:
        c.close()
    # 64 kB windows of data nobody asked for, to the limit of the receive buffer and past it
    c = Conn(net, t.port())
    if c.open():
        junk = b"J" * 1400
        for _ in range(820):                        # 1148 kB against a 1088 kB buffer
            c.write(junk)
            net.frame(0.0)
        c.pump(3.0)
        t.check(status(c.data) in (431, 400, 413) or c.reset,
                "a header block larger than the receive buffer is refused (%d%s)" %
                (status(c.data), ", reset" if c.reset else ""))
        if not c.reset:
            c.rst()
    time.sleep(0.2)
    net.drain()
    no_fault(t, m, "stray segments")
    t.healthy("malformed", limit=1.0)


HTTP_BAD = [
    b"", b"\r\n\r\n", b"\n\n\r\n\r\n", b"GET\r\n\r\n", b"GET \r\n\r\n", b"G" * 9 + b" / HTTP/1.1\r\n\r\n",
    b"GET /" + b"a" * 300 + b" HTTP/1.1\r\n\r\n", b"GET /healthz" + b"z" * 60 + b" HTTP/1.1\r\n\r\n",
    b"GET /healthz\r\n\r\n", b"GET  /healthz HTTP/1.1\r\n\r\n", b" GET /healthz HTTP/1.1\r\n\r\n",
    b"GET /healthz HTTP/1.1\r\nContent-Length: 99999999999999999999999999\r\n\r\n",
    b"GET /healthz HTTP/1.1\r\nContent-Length: -1\r\n\r\n",
    b"GET /healthz HTTP/1.1\r\nContent-Length: 18446744073709551615\r\n\r\n",
    b"GET /healthz HTTP/1.1\r\nContent-Length: 18446744073709551616\r\n\r\n",
    b"GET /healthz HTTP/1.1\r\nContent-Length: 1114112\r\n\r\n",
    b"GET /healthz HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 0\r\n\r\n",
    b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n",
    b"POST /v1/chat/completions HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 10\r\n\r\n",
    b"GET /healthz HTTP/1.1\r\n" + b"X: y\r\n" * 2800 + b"\r\n",
    b"GET /healthz HTTP/1.1\r\nAuthorization:\r\n\r\n", b"GET /v1/models HTTP/1.1\r\nAuthorization: Bearer\r\n\r\n",
    b"GET /v1/models HTTP/1.1\r\nAuthorization: Bearer " + b"A" * 9000 + b"\r\n\r\n",
    b"GET /v1/models HTTP/1.1\r\nAUTHORIZATION:\t \tBearer x\r\n\r\n",
    b"GET /v1/\x00models HTTP/1.1\r\n\r\n", b"GET /v1/internal/power/eventx HTTP/1.1\r\n\r\n",
    b"POST /v1/internal/poweroff HTTP/1.1\r\n\r\n", b"POST /v1/internal/reboot HTTP/1.1\r\nContent-Length: 0\r\n\r\n",
    b"DELETE /v1/internal/poweroff HTTP/1.1\r\n\r\n", b"GET /v1/internal/poweroff HTTP/1.1\r\n\r\n",
    b"GET /healthz?" + b"q" * 5000 + b" HTTP/1.1\r\n\r\n", b"GET http://x/healthz HTTP/1.1\r\n\r\n",
    b"GET /healthz HTTP/1.1\r\n" + b"A" * 16400,
    b"content-length: 4\r\n\r\nGET /healthz HTTP/1.1\r\n\r\n",
]

JSON_BAD = [
    b"", b"{", b"}", b"[]", b"null", b"{}", b'{"messages":', b'{"messages":[', b'{"messages":[{', b'{"messages":[{}]}',
    b'{"messages":[{"role":"user"}]}', b'{"messages":[{"role":"user","content":null}]}',
    b'{"messages":[{"role":"user","content":5}]}', b'{"messages":[{"role":"user","content":"a\\', b'{"messages":[{"role":"user","content":"\\u',
    b'{"messages":[{"role":"user","content":"\\ud83d"}]}', b'{"messages":[{"role":"user","content":"\\ud83d\\u0041"}]}',
    b'{"messages":[{"role":"user","content":"\\ud83d\\ude00\\udc00\\uffff\\u0000"}]}',
    b'{"messages":[{"role":"user","content":"\\ud83d\\u"}]}', b'{"messages":[{"role":"user","content":"\\uzzzz"}]}',
    b'{"messages":[{"role":"user","content":[]}]}', b'{"messages":[{"role":"user","content":[{}]}]}',
    b'{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"},{"text":"c","type":"text"}]}]}',
    b'{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image"}]}]}',
    b'{"messages":[{"role":"user","content":"a","content":"b","role":"x","role":"user"}]}',
    b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}', b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":-1}',
    b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":99999999999999999999999999999999}',
    b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":1e3}', b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":1.0}',
    b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":' + b"9" * 5000 + b"}",
    b'{"messages":[{"role":"user","content":"hi"}],"temperature":1e999999999}', b'{"messages":[{"role":"user","content":"hi"}],"temperature":-1e-999999999}',
    b'{"messages":[{"role":"user","content":"hi"}],"temperature":0.' + b"3" * 3000 + b"e" + b"9" * 3000 + b"}",
    b'{"messages":[{"role":"user","content":"hi"}],"top_p":0}', b'{"messages":[{"role":"user","content":"hi"}],"top_p":1e-400}',
    b'{"messages":[{"role":"user","content":"hi"}],"seed":-9223372036854775809,"n":2}',
    b'{"messages":[{"role":"user","content":"hi"}],"stream":tru}', b'{"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":1}}',
    b'{"messages":[{"role":"user","content":"hi"}],"x":' + b"[" * 60000 + b"]" * 60000 + b"}",
    b'{"messages":[{"role":"user","content":"hi"}],"x":' + b"[" * 60000 + b"}",
    b'{"messages":[{"role":"user","content":"hi"}],"x":{"a":]}}', b'{"messages":[{"role":"user","content":"hi"}],"x":"\\"]}"}',
    b'{"messages":[' + b'{"role":"user","content":"a"},' * 256 + b'{"role":"user","content":"a"}]}',
    b'{"messages":[' + b'{"role":"assistant","content":"</think>"},' * 255 + b'{"role":"user","content":"a"}]}',
    b'{"messages":[{"role":"assistant","content":"</think"},{"role":"assistant","content":"<think></think>\\n\\n\\n"},{"role":"user","content":"a"}]}',
    b'{"messages":[{"role":"user","content":"' + b"<" * 200000 + b'"}],"max_tokens":32768}',
    b'{"messages":[{"role":"user","content":"' + b"\xff" * 200000 + b'"}],"max_tokens":32768}',
    b'{"messages":[{"role":"user","content":"' + b"\xe2\x80\xa8" * 60000 + b'"}],"max_tokens":32768,"stream":true}',
    b'{"messages":[{"role":"user","content":"' + b"\\u2028" * 40000 + b'"}],"max_tokens":32768}',
    b'{"model":"' + b"m" * 100000 + b'","messages":[{"role":"user","content":"hi"}]}',
    b'\xef\xbb\xbf{"messages":[{"role":"user","content":"hi"}]}', b'{"messages":[{"role":"user","content":"hi"}]}x',
    b' \t\r\n{ "messages" : [ { "role" : "user" , "content" : "hi" } ] , "think" : null , "stop" : [] } \n',
]


def case_http(t, m):
    for i, raw in enumerate(HTTP_BAD):
        d = exchange(t.net, t.port(), raw, timeout=1.5)
        if b"*** " in m.serial():
            return t.check(False, "request %d (%r...) faulted the machine" % (i, raw[:40]))
    t.check(True, "%d malformed requests" % len(HTTP_BAD))
    codes = {}
    for i, body in enumerate(JSON_BAD):
        d = exchange(t.net, t.port(), post_raw(body), timeout=6.0)
        st = status(d)
        codes[st] = codes.get(st, 0) + 1
        if st == 200:
            head, _, payload = d.partition(b"\r\n\r\n")
            if b"text/event-stream" not in head:
                try:
                    json.loads(payload)
                except ValueError:
                    t.check(False, "body %d: the 200 answer is not JSON" % i)
        if st not in (200, 400, 404, 413) or b"*** " in m.serial():
            return t.check(False, "body %d (%r...): status %d" % (i, body[:50], st))
    t.check(True, "%d odd JSON bodies: statuses %s" % (len(JSON_BAD), json.dumps(codes, sort_keys=True)))
    st = status(exchange(t.net, t.port(), b"POST /v1/internal/poweroff HTTP/1.1\r\n\r\n"))
    t.check(st == 403, "poweroff without a configured token is refused (%d)" % st)
    no_fault(t, m, "http")
    t.healthy("http", limit=1.0)


def mutate(rng, b):
    b = bytearray(b)
    for _ in range(rng.randint(1, 6)):
        k = rng.randint(0, 7)
        pos = rng.randrange(len(b) + 1)
        if k == 0 and b:
            b[rng.randrange(len(b))] = rng.randrange(256)
        elif k == 1 and b:
            b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
        elif k == 2 and b:
            del b[pos:pos + rng.randint(1, 20)]
        elif k == 3:
            b[pos:pos] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 12)))
        elif k == 4:
            b[pos:pos] = rng.choice([b'"', b"\\", b"\\u", b"\\ud83d", b"{", b"}", b"[", b"]", b",", b":", b"\r\n", b"\r\n\r\n",
                                     b"null", b"true", b"-", b"1e", b"9" * 30, b"\x00", b"\xff", b" ", b"</think>"])
        elif k == 5 and b:
            a = rng.randrange(len(b))
            b[pos:pos] = b[a:a + rng.randint(1, 200)]
        elif k == 6 and b:
            del b[rng.randrange(len(b)):]
        elif k == 7:
            b[pos:pos] = rng.choice([b"[", b"{", b'{"a":', b"\\"]) * rng.randint(1, 3000)
    return bytes(b)


def case_fuzz(t, m):
    rng = random.Random(t.seed)
    net = t.net
    good_bodies = [b for b in JSON_BAD if b.startswith(b'{"messages":[{"role"') and len(b) < 400]
    good_reqs = [r for r in HTTP_BAD if len(r) < 400] + [tcp_test.request(p) for p in
                                                         ("/healthz", "/readyz", "/v1/models", "/v1/internal/boot",
                                                          "/v1/internal/power", "/nothing")]
    end = time.time() + t.seconds
    n_frames = n_reqs = 0
    last = None
    while time.time() < end:
        kind = rng.randrange(10)
        if kind < 3:                                # raw frames: mutated SYNs, segments, ARP, ICMP, UDP
            for _ in range(rng.randint(1, 30)):
                sport = rng.choice([30100, 30101, rng.randrange(65536)])
                base = rng.choice([
                    ip_frame(net, 6, tcp_seg(sport, PORT, rng.getrandbits(32), rng.getrandbits(32), rng.randrange(256),
                                             data=os.urandom(rng.randrange(60)),
                                             opts=bytes(rng.randrange(256) for _ in range(4 * rng.randrange(11))))),
                    ip_frame(net, 6, tcp_seg(sport, PORT, rng.getrandbits(32), 0, SYN, opts=struct.pack("!BBH", 2, 4, rng.randrange(65536)))),
                    ip_frame(net, 1, b"\x08\x00\x00\x00" + os.urandom(rng.randrange(1400))),
                    ip_frame(net, 17, struct.pack("!HHHH", 67, 68, 308, 0) + b"\x02\x01\x06\x00" + os.urandom(300)),
                    b"\xff" * 6 + MY_MAC + b"\x08\x06" + struct.pack("!HHBBH", 1, 0x0800, 6, 4, 1) + MY_MAC + MY_IP + b"\0" * 6 + IMG_IP,
                ])
                f = base if rng.randrange(3) == 0 else mutate(rng, base)
                last = ("frame", f)
                net.send_frame(f[:1514])
                n_frames += 1
            net.frame(0.0)
        elif kind < 6:                              # a connection that goes wrong part of the way
            c = Conn(net, t.port())
            if c.open(1.0):
                raw = mutate(rng, rng.choice(good_reqs))
                last = ("request", raw)
                cut = rng.randrange(len(raw) + 1)
                c.write(raw[:cut])
                for _ in range(rng.randint(0, 6)):
                    seg = tcp_seg(c.port, PORT, c.snd + rng.choice([0, 0, 1, -1, rng.getrandbits(31)]),
                                  c.rcv + rng.choice([0, 0, 1, -1, rng.getrandbits(31)]),
                                  rng.choice([ACK, ACK | PSH, FIN | ACK, RST, SYN, rng.randrange(256)]),
                                  data=os.urandom(rng.randrange(40)), win=rng.choice([0, 1, 65535, rng.randrange(65536)]))
                    net.send_frame(ip_frame(net, 6, seg))
                c.write(raw[cut:])
                c.pump(0.3)
                c.rst()
                n_reqs += 1
        else:                                       # a whole request with a mutated body or head
            if rng.randrange(2):
                raw = post_raw(mutate(rng, rng.choice(good_bodies)))
            else:
                raw = mutate(rng, post_raw(rng.choice(good_bodies)))
            last = ("request", raw)
            exchange(net, t.port(), raw, timeout=1.0)
            n_reqs += 1
        if b"*** " in m.serial() or m.proc.poll() is not None:
            break
    net.drain()
    ok = no_fault(t, m, "fuzz seed %d: %d frames, %d requests in %d s" % (t.seed, n_frames, n_reqs, t.seconds))
    if not ok and last and t.save:
        with open(t.save, "wb") as f:
            f.write(last[1])
        print("last input (%s) saved to %s; console:\n%s" % (last[0], t.save, m.serial().decode("latin1")[-1500:]))
    if ok:
        time.sleep(6)                               # closed connections of the fuzz run out
        net.drain()
        t.healthy("fuzz", limit=1.0)


def token_empty(args):
    """Own boot: LLM.CFG with `token=` and nothing after it."""
    net = Net()
    m = bm_test.Machine(args, CFG + "token=\n", 1, None, "virt",
                        netdev="socket,id=n0,udp=127.0.0.1:%d,localaddr=127.0.0.1:%d" % (net.port, net.qemu_port))
    t = T(net)
    try:
        s = m.wait_for(b"http: listening")
        if net.arp() is None:
            sys.exit("FAIL: no ARP answer from the image")
        line = s[s.find(b"http: listening"):].split(b"\n")[0]
        d = exchange(net, t.port(), tcp_test.request("/v1/models"))
        open_api = status(d) == 200
        t.check(open_api == (b"token required" not in line),
                "`token=` empty: the console line and the API agree (models -> %d, %r)" % (status(d), line.decode("latin1").strip()))
        d = exchange(net, t.port(), b"POST /v1/internal/reboot HTTP/1.1\r\nHost: t\r\n\r\n")
        time.sleep(1.0)
        t.check(status(d) in (401, 403) and b"reboot requested" not in m.serial(),
                "`token=` empty: POST /v1/internal/reboot is refused (%d)" % status(d))
    finally:
        m.close()
    return t.fails


CASES = [("path_log", case_path_log), ("malformed", case_malformed), ("http", case_http),
         ("slowloris", case_slowloris), ("slow_reader", case_slow_reader), ("linger", case_linger),
         ("fuzz", case_fuzz)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--efi", required=True)
    ap.add_argument("--qemu", help="default qemu-system-aarch64, or qemu-system-x86_64 with --arch x86")
    bm_test.add_arch_args(ap)
    ap.add_argument("--mem", default="1G")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seconds", type=int, default=20, help="length of the fuzz case")
    ap.add_argument("--save", help="file for the last input of a fuzz run that ends in a fault")
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("cases", nargs="*", help="default: all (token_empty %s)" % " ".join(n for n, _ in CASES))
    args = ap.parse_args()
    bm_test.fix_arch_args(args)
    fails = 0
    if not args.cases or "token_empty" in args.cases:
        print("-- token_empty", flush=True)
        fails += token_empty(args)
    rest = [c for c in CASES if not args.cases or c[0] in args.cases]
    if rest and not (fails and not args.keep_going):
        net = Net()
        m = bm_test.Machine(args, CFG, 1, None, "virt",
                            netdev="socket,id=n0,udp=127.0.0.1:%d,localaddr=127.0.0.1:%d" % (net.port, net.qemu_port))
        t = T(net)
        t.seed, t.seconds, t.save = args.seed, args.seconds, args.save
        try:
            m.wait_for(b"http: listening")
            if net.arp() is None:
                sys.exit("FAIL: no ARP answer from the image")
            for name, fn in rest:
                print("-- %s" % name, flush=True)
                before = t.fails
                fn(t, m)
                if t.fails != before and not args.keep_going:
                    break
            if b"*** " in m.serial():
                t.check(False, "the machine reported a fault")
                print(m.serial().decode("latin1")[-1500:])
        finally:
            m.close()
        fails += t.fails
    print("sec: %s" % ("all passed" if not fails else "%d FAILED" % fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

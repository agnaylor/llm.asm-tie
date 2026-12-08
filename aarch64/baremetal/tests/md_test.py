#!/usr/bin/env python3
"""md_test.py -- the bearer token from the instance metadata service.

The echo image boots under QEMU with user networking. LLM.CFG names the cloud
(metadata=aws|azure|gcp, as the network card would on the cloud) and points
the client at a stand-in metadata service on the host (metadata_addr=
10.0.2.2:PORT; QEMU's user network takes 10.0.2.2 to the host's 127.0.0.1).
The stand-in checks each cloud's paths and headers the way the real service
does and answers with the user data of the case. Every case then checks which
bearer token the API takes, that /healthz stays open, what the console says,
and that the token never appears on the console. The TCP_CASES then set the
TCP per-peer cap through TIE_TCP_PEER_CONNS and TIE_ALLOW_UNPROTECTED_TCP in
the user data and through LLM.CFG, and check what the console and /readyz
say and, held from this host's one address, what the cap does.

    md_test.py --efi build/a64/bm/echo/BOOTAA64.EFI [case ...]
    md_test.py --arch x86 --efi build/x86/bm/echo/BOOTX64.EFI [case ...]
"""
import argparse, base64, http.client, http.server, os, socket, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bm_test

SESSION = "AQAEAEs3ssion-t0ken=="


class Meta:
    """What the stand-in answers, and what it was asked."""
    cloud = "aws"
    userdata = None         # bytes; None: the instance has none
    chunked = False
    v1 = False              # AWS: IMDSv1 allowed (the PUT is refused)
    raw = False             # Azure: user data not base64 encoded
    status = 0              # every GET answered with this status
    asked = []


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def answer(self, code, body=b""):
        self.send_response(code)
        if Meta.chunked and code == 200:
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for i in range(0, len(body), 7000):
                part = body[i:i + 7000]
                self.wfile.write(b"%x;ext=1\r\n%s\r\n" % (len(part), part))
            self.wfile.write(b"0\r\n\r\n")
        else:
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        self.close_connection = True

    def do_PUT(self):
        Meta.asked.append(("PUT", self.path, dict(self.headers)))
        if Meta.cloud != "aws" or self.path != "/latest/api/token":
            return self.answer(404)
        if Meta.v1:
            return self.answer(403)
        ttl = self.headers.get("X-aws-ec2-metadata-token-ttl-seconds", "")
        if not ttl.isdigit() or not 1 <= int(ttl) <= 21600 or "X-Forwarded-For" in self.headers:
            return self.answer(400)
        self.answer(200, SESSION.encode())

    def do_GET(self):
        Meta.asked.append(("GET", self.path, dict(self.headers)))
        if Meta.status:
            return self.answer(Meta.status, b"oops")
        ud = Meta.userdata
        if Meta.cloud == "aws":
            if self.path != "/latest/user-data":
                return self.answer(404)
            if not Meta.v1 and self.headers.get("X-aws-ec2-metadata-token") != SESSION:
                return self.answer(401)
            return self.answer(404) if ud is None else self.answer(200, ud)
        if Meta.cloud == "azure":
            if self.path != "/metadata/instance/compute/userData?api-version=2021-01-01&format=text" or \
                    self.headers.get("Metadata") != "true":
                return self.answer(400)
            return self.answer(200, (ud if Meta.raw else base64.b64encode(ud)) if ud else b"")
        if self.path != "/computeMetadata/v1/instance/attributes/user-data" or \
                self.headers.get("Metadata-Flavor") != "Google":
            return self.answer(403)
        return self.answer(404) if ud is None else self.answer(200, ud)


def get(port, path, token=None, method="GET"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    h = {"Authorization": "Bearer " + token} if token is not None else {}
    c.request(method, path, headers=h)
    r = c.getresponse()
    r.read()
    c.close()
    return r.status


# (name, LLM.CFG lines, stand-in settings, console text, tokens that work,
#  tokens that do not)
CASES = [
    ("aws", "metadata=aws\n",
     dict(cloud="aws", userdata=b"#!/bin/sh\necho hello\nTIE_TOKEN=tok-aws-1\r\nTIE_OTHER=x\n"),
     "metadata: token from the AWS user data (", ["tok-aws-1"], [None, "tok-aws", "tok-aws-12", ""]),
    ("aws_v1", "metadata=aws\n",
     dict(cloud="aws", v1=True, userdata=b"TIE_TOKEN=tok-v1\n"),
     "metadata: token from the AWS user data; without an IMDSv2 session", ["tok-v1"], [None]),
    ("azure_wins", "metadata=azure\ntoken=disk-tok\n",
     dict(cloud="azure", userdata=b"# comment\nTIE_TOKEN=tok-azure-2\n"),
     "metadata: token from the Azure user data", ["tok-azure-2"], [None, "disk-tok"]),
    ("gcp_chunked_big", "metadata=gcp\n",
     dict(cloud="gcp", chunked=True,
          userdata=b"".join(b"# padding line %05d ................................\n" % i for i in range(2000))
          + b"TIE_TOKEN=tok-gcp-3  \nTAIL=1"),
     "metadata: token from the Google Cloud user data", ["tok-gcp-3"], [None, "tok-gcp-3  "]),
    ("gcp_none_disk", "metadata=gcp\ntoken=disk-tok\n", dict(cloud="gcp", userdata=None),
     "metadata: no TIE_TOKEN in the Google Cloud user data; the token= of LLM.CFG is used",
     ["disk-tok"], [None]),
    ("aws_none", "metadata=aws\n", dict(cloud="aws", userdata=b"#cloud-config\nruncmd: []\n"),
     "metadata: no TIE_TOKEN in the AWS user data; no token= in LLM.CFG: every /v1/ request is refused",
     [], [None, "", "x"]),
    ("azure_empty", "metadata=azure\n", dict(cloud="azure", userdata=None),
     "metadata: no TIE_TOKEN in the Azure user data; no token= in LLM.CFG", [], [None, "x"]),
    ("unreachable_disk", "metadata=aws\ntoken=disk-tok\n", dict(cloud="aws", userdata=b"TIE_TOKEN=nope\n"),
     "metadata: nothing from the AWS metadata service (no HTTP answer); the token= of LLM.CFG is used",
     ["disk-tok"], [None, "nope"]),
    ("silent_disk", "metadata=gcp\ntoken=disk-tok\n", dict(cloud="gcp", userdata=b"TIE_TOKEN=nope\n"),
     "metadata: nothing from the Google Cloud metadata service (no HTTP answer); the token= of LLM.CFG is used",
     ["disk-tok"], [None, "nope"]),
    ("no_arp", "metadata=azure\n", dict(cloud="azure", userdata=b"TIE_TOKEN=nope\n"),
     "metadata: nothing from the Azure metadata service (no ARP answer from the next hop); no token= in "
     "LLM.CFG: every /v1/ request is refused", [], [None, "nope"]),
    ("too_big", "metadata=gcp\ntoken=disk-tok\n",
     dict(cloud="gcp", userdata=b"#" * 300000 + b"\nTIE_TOKEN=nope\n"),
     "metadata: nothing from the Google Cloud metadata service (answer larger than 256 KiB); the token= of "
     "LLM.CFG is used", ["disk-tok"], [None, "nope"]),
    ("azure_not_b64", "metadata=azure\n", dict(cloud="azure", raw=True, userdata=b"TIE_TOKEN=nope\n"),
     "metadata: nothing from the Azure metadata service (user data not base64); no token= in LLM.CFG",
     [], [None, "nope"]),
    ("status_500", "metadata=gcp\n", dict(cloud="gcp", userdata=b"TIE_TOKEN=nope\n", status=500),
     "metadata: nothing from the Google Cloud metadata service (HTTP status 500); no token= in LLM.CFG",
     [], [None, "nope"]),
    ("bad_token", "metadata=gcp\ntoken=disk-tok\n", dict(cloud="gcp", userdata=b"TIE_TOKEN=has space\n"),
     "metadata: TIE_TOKEN in the Google Cloud user data is not 1 to 256 printable characters",
     [], [None, "has space", "has", "disk-tok"]),
    ("empty_token", "metadata=aws\n", dict(cloud="aws", userdata=b"TIE_TOKEN=\n"),
     "is not 1 to 256 printable characters", [], [None, ""]),
    ("off", "metadata=off\n", dict(cloud="aws", userdata=b"TIE_TOKEN=unused\n"), None, [None], []),
    ("virtio_auto", "", dict(cloud="aws", userdata=b"TIE_TOKEN=unused\n"), None, [None], []),
]


silent = socket.socket()
silent.bind(("127.0.0.1", 0))
silent.listen(16)


def run_case(args, mport, case):
    name, cfg_extra, meta, said, good, bad = case
    Meta.cloud, Meta.userdata = meta["cloud"], meta.get("userdata")
    Meta.chunked, Meta.v1 = meta.get("chunked", False), meta.get("v1", False)
    Meta.raw, Meta.status = meta.get("raw", False), meta.get("status", 0)
    Meta.asked = []
    addr = "10.0.2.2:%d" % mport
    if name.startswith("unreachable"):          # nobody listens: connection refused
        addr = "10.0.2.2:%d" % bm_test.free_port()
    elif name.startswith("silent"):             # accepts, never answers
        addr = "10.0.2.2:%d" % silent.getsockname()[1]
    elif name == "no_arp":                      # on the subnet, nobody there
        addr = "10.0.2.77:80"
    fails = 0
    port = bm_test.free_port()
    cfg = "mode=server\nport=8080\nmodel=LLM.CFG\n" + cfg_extra
    if "metadata=" in cfg_extra:
        cfg += "metadata_addr=%s\n" % addr
    m = bm_test.Machine(args, cfg, 1, None, "virt", net_port=port)

    def check(ok, what):
        nonlocal fails
        print("%s %s: %s" % ("ok  " if ok else "FAIL", name, what))
        fails += not ok

    try:
        s = m.wait_for(b"http: listening").decode("latin1")
        line = [x for x in s.splitlines() if x.startswith("metadata:")]
        if said:
            check(line and said in line[0], "console: %r" % (line[0].strip() if line else None))
        else:
            check(not line and not Meta.asked, "no metadata lookup (%d requests)" % len(Meta.asked))
        for t in good:
            st = get(port, "/v1/models", t)
            check(st == 200, "/v1/models with %s -> %d" % ("no token" if t is None else "the right token", st))
        for t in bad:
            st = get(port, "/v1/models", t)
            check(st == 401, "/v1/models with %r -> %d" % (t, st))
        st = get(port, "/healthz")
        check(st == 200, "/healthz open -> %d" % st)
        if not good:
            st = get(port, "/v1/internal/poweroff", "x", "POST")
            check(st == 401, "poweroff refused -> %d" % st)
        if name == "aws":
            seq = [(a[0], a[1]) for a in Meta.asked]
            check(seq == [("PUT", "/latest/api/token"), ("GET", "/latest/user-data")] and
                  Meta.asked[1][2].get("X-aws-ec2-metadata-token") == SESSION,
                  "IMDSv2: PUT then GET with the session token (%s)" % seq)
        con = m.serial()
        leaked = [t for t in set(good + bad + [SESSION, "unused", "nope", "disk-tok"])
                  if t and len(t) >= 4 and t.encode() in con]
        check(not leaked and b"*** " not in con, "console shows no token and no fault %s" % leaked)
    finally:
        m.close()
    return fails


# The TCP per-peer cap from the user data and from LLM.CFG: (name, LLM.CFG
# lines, user data or None (no metadata lookup), console lines, the cap
# /readyz reports, its body, what to try: a cap N held from this host (every
# connection through QEMU's user network comes from one address) or "off")
TCP_CASES = [
    ("tcp_userdata_8", "metadata=aws\n", b"TIE_TOKEN=tok-1\nTIE_TCP_PEER_CONNS=8\r\n",
     ["tcp: per-peer cap 8 connections per client address"], "8", b"ready\n", 8),
    ("tcp_userdata_off", "metadata=aws\ntcp_peer_conns=4\n", b"TIE_ALLOW_UNPROTECTED_TCP=1\n",
     ["WARNING: TCP PER-PEER CAP OFF"], "off", b"ready; tcp per-peer cap off\n", "off"),
    ("tcp_userdata_invalid", "metadata=aws\ntcp_peer_conns=8\n", b"TIE_TCP_PEER_CONNS=99\n",
     ["tcp: TIE_TCP_PEER_CONNS in the user data is not 1 to 32: ignored",
      "tcp: per-peer cap 8 connections"], "8", b"ready\n", None),
    ("tcp_userdata_wins", "metadata=gcp\nallow_unprotected_tcp=1\n", b"TIE_ALLOW_UNPROTECTED_TCP=0\n",
     ["tcp: per-peer cap 16 connections"], "16", b"ready\n", None),
    ("tcp_cfg_invalid", "tcp_peer_conns=0\n", None,
     ["tcp: tcp_peer_conns= in LLM.CFG is not 1 to 32: the default is kept",
      "tcp: per-peer cap 16 connections"], "16", b"ready\n", None),
    ("tcp_cfg_off", "allow_unprotected_tcp=1\n", None,
     ["WARNING: TCP PER-PEER CAP OFF"], "off", b"ready; tcp per-peer cap off\n", None),
]


def answered(port, timeout):
    """GET /healthz on a connection of its own -> True if answered in time."""
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        c.request("GET", "/healthz")
        ok = c.getresponse().read() == b"ok\n"
        c.close()
        return ok
    except (OSError, http.client.HTTPException):
        return False


def run_tcp(args, mport, case):
    name, cfg_extra, userdata, said, cap, body, behave = case
    Meta.cloud = "gcp" if "metadata=gcp" in cfg_extra else "aws"
    Meta.userdata, Meta.chunked, Meta.v1, Meta.raw, Meta.status, Meta.asked = userdata, False, False, False, 0, []
    fails = 0
    port = bm_test.free_port()
    cfg = "mode=server\nport=8080\nmodel=LLM.CFG\n" + cfg_extra
    if "metadata=" in cfg_extra:
        cfg += "metadata_addr=10.0.2.2:%d\n" % mport
    m = bm_test.Machine(args, cfg, 1, None, "virt", net_port=port, tcp_peer_conns=None)

    def check(ok, what):
        nonlocal fails
        print("%s %s: %s" % ("ok  " if ok else "FAIL", name, what))
        fails += not ok

    idle = []
    try:
        con = m.wait_for(b"http: listening").decode("latin1")
        for line in said:
            check(line in con, "console: %r" % line)
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request("GET", "/readyz")
        r = c.getresponse()
        got = r.read()
        c.close()
        check(r.status == 200 and got == body and r.getheader("X-TIE-TCP-Peer-Cap") == cap,
              "/readyz %d %r, X-TIE-TCP-Peer-Cap %r" % (r.status, got, r.getheader("X-TIE-TCP-Peer-Cap")))
        if behave is not None:
            n = 12 if behave == "off" else behave
            for _ in range(n):                  # connections that send nothing (the
                idle.append(socket.create_connection(("127.0.0.1", port)))  # image waits 30 s)
            time.sleep(1.0)
            if behave == "off":
                check(answered(port, 3), "%d connections held from one address, one more is answered" % n)
            else:
                check(not answered(port, 2), "%d connections held from one address, one more is not answered" % n)
                idle.pop().close()
                check(answered(port, 12), "one of them closed: a new connection is answered")
        check(b"*** " not in m.serial(), "no fault")
    finally:
        for sk in idle:
            sk.close()
        m.close()
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--efi", required=True)
    ap.add_argument("--qemu", help="default qemu-system-aarch64, or qemu-system-x86_64 with --arch x86")
    ap.add_argument("--mem", default="512M")
    bm_test.add_arch_args(ap)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("cases", nargs="*")
    args = ap.parse_args()
    bm_test.fix_arch_args(args)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    fails = 0
    for c in CASES:
        if not args.cases or c[0] in args.cases:
            fails += run_case(args, srv.server_address[1], c)
    for c in TCP_CASES:
        if not args.cases or c[0] in args.cases:
            fails += run_tcp(args, srv.server_address[1], c)
    srv.shutdown()
    print("md_test: %s" % ("all passed" if not fails else "%d FAILED" % fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

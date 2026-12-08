#!/usr/bin/env python3
"""
boot_test.py -- boot the x86-64 bare-metal image (BOOTX64.EFI) under
qemu-system-x86_64 (q35, OVMF) and check what it says on the serial console
(python3 stdlib only).

Each case builds a disk image with its own LLM.CFG (aarch64/baremetal/
mkimage.sh, BOOT_NAME=BOOTX64.EFI), boots it with the model-free engine and
checks, in order: the firmware-console lines (banner, ACPI, leaving boot
services), the platform's own console (clock, local APIC, cores started,
platform line, the pool check, the engine line), the answer, the exit line,
and that the machine powered itself off (QEMU exits by itself).

QEMU here is TCG (emulation): this checks behaviour, not speed.
"""

import argparse
import os
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time

ANSI = re.compile(rb"\x1b\[[0-9;?=]*[a-zA-Z]")


def clean(raw):
    return ANSI.sub(b"", raw).replace(b"\r", b"").decode("utf-8", "replace")


class Boot:
    def __init__(self, args, cfg, smp=4, mem="1G", payload=None, stdin=False, cpu="max", netdev=None,
                 nicdev="virtio-net-pci", machine="q35"):
        self.args = args
        self.dir = tempfile.mkdtemp(prefix="bmx-")
        cfgf = os.path.join(self.dir, "llm.cfg")
        with open(cfgf, "w") as f:
            f.write(cfg)
        self.img = os.path.join(self.dir, "disk.img")
        cmd = ["sh", args.mkimage, self.img, args.efi, cfgf]
        if payload:
            cmd += [payload, "MODEL.BIN"]
        env = dict(os.environ, BOOT_NAME="BOOTX64.EFI")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, env=env)
        vars_src = os.path.join(os.path.dirname(args.fw), os.path.basename(args.fw).replace("CODE", "VARS"))
        self.vars = os.path.join(self.dir, "vars.fd")
        shutil.copy(vars_src, self.vars)
        self.log = os.path.join(self.dir, "serial.log")
        q = shlex.split(args.qemu) + ["-M", machine, "-cpu", cpu, "-smp", str(smp), "-m", mem,
             "-drive", "if=pflash,format=raw,readonly=on,file=" + args.fw,
             "-drive", "if=pflash,format=raw,file=" + self.vars,
             "-drive", "if=none,file=%s,format=raw,id=d0" % self.img,
             "-device", "nvme,drive=d0,serial=bm0,bootindex=0",
             "-display", "none", "-monitor", "none", "-no-reboot"]
        if netdev:          # a virtio-net card on the given backend (id n0)
            q += ["-netdev", netdev, "-device", nicdev + ",netdev=n0"]
        else:
            q += ["-nic", "none"]
        if stdin:
            q += ["-serial", "stdio"]
            self.p = subprocess.Popen(q, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL)
            os.set_blocking(self.p.stdout.fileno(), False)
            self.buf = b""
        else:
            q += ["-serial", "file:" + self.log]
            self.p = subprocess.Popen(q, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL)
            self.buf = None

    def text(self):
        if self.buf is not None:
            try:
                chunk = self.p.stdout.read()
                if chunk:
                    self.buf += chunk
            except (BlockingIOError, TypeError):
                pass
            return clean(self.buf)
        try:
            with open(self.log, "rb") as f:
                return clean(f.read())
        except FileNotFoundError:
            return ""

    def wait_for(self, marker, timeout):
        end = time.time() + timeout
        while time.time() < end:
            if marker in self.text():
                return True
            if self.p.poll() is not None:
                return marker in self.text()
            time.sleep(0.2)
        return False

    def send(self, data):
        self.p.stdin.write(data)
        self.p.stdin.flush()

    def wait_exit(self, timeout):
        try:
            self.p.wait(timeout)
            return True
        except subprocess.TimeoutExpired:
            return False

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()
        shutil.rmtree(self.dir, ignore_errors=True)


# ---- the wire for the network cases: QEMU's virtio-net card on a UDP socket
# (-netdev socket,udp=...), one Ethernet frame per datagram ----
MY_MAC = bytes.fromhex("020000000002")
MY_IP = socket.inet_aton("10.0.2.2")
IMG_IP = socket.inet_aton("10.0.2.15")
NET_CFG = "mode=server\nip=10.0.2.15/24\ngw=10.0.2.2\n"


def csum(data):
    if len(data) % 2:
        data += b"\0"
    s = sum(struct.unpack("!%dH" % (len(data) // 2), data))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return ~s & 0xFFFF


class Wire:
    def __init__(self):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.bind(("127.0.0.1", 0))
        self.port = self.s.getsockname()[1]
        q = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        q.bind(("127.0.0.1", 0))
        self.qemu_port = q.getsockname()[1]
        q.close()
        self.img_mac = None

    def netdev(self):
        return "socket,id=n0,udp=127.0.0.1:%d,localaddr=127.0.0.1:%d" % (self.port, self.qemu_port)

    def send(self, f):
        self.s.sendto(f.ljust(60, b"\0"), ("127.0.0.1", self.qemu_port))

    def frames(self, timeout):
        end = time.time() + timeout
        while True:
            left = end - time.time()
            if left <= 0:
                return
            self.s.settimeout(left)
            try:
                yield self.s.recv(4096)
            except socket.timeout:
                return

    def arp(self, target=IMG_IP, timeout=2.0):
        req = b"\xff" * 6 + MY_MAC + b"\x08\x06" + struct.pack("!HHBBH", 1, 0x0800, 6, 4, 1) + \
            MY_MAC + MY_IP + b"\0" * 6 + target
        self.send(req)
        for f in self.frames(timeout):
            if f[12:14] == b"\x08\x06" and f[20:22] == b"\x00\x02" and f[28:32] == target \
                    and f[0:6] == MY_MAC and f[32:38] == MY_MAC and f[38:42] == MY_IP:
                self.img_mac = f[22:28]
                return f
        return None

    def ping(self, ident, seq, payload, bad_ip_sum=False, timeout=2.0):
        """an echo request -> the reply frame, checked, or None"""
        icmp = struct.pack("!BBHHH", 8, 0, 0, ident, seq) + payload
        icmp = icmp[:2] + struct.pack("!H", csum(icmp)) + icmp[4:]
        ip = struct.pack("!BBHHHBBH", 0x45, 0, 20 + len(icmp), seq, 0x4000, 64, 1, 0) + MY_IP + IMG_IP
        c = csum(ip) ^ (0x0101 if bad_ip_sum else 0)
        ip = ip[:10] + struct.pack("!H", c) + ip[12:]
        self.send(self.img_mac + MY_MAC + b"\x08\x00" + ip + icmp)
        for f in self.frames(timeout):
            if f[12:14] != b"\x08\x00" or f[23] != 1:
                continue
            ihl = (f[14] & 15) * 4
            total = struct.unpack("!H", f[16:18])[0]
            ipf, rep = f[14:14 + ihl], f[14 + ihl:14 + total]
            if rep[0] != 0 or struct.unpack("!HH", rep[4:8]) != (ident, seq):
                continue
            ok = (f[0:6] == MY_MAC and f[6:12] == self.img_mac and ipf[12:16] == IMG_IP
                  and ipf[16:20] == MY_IP and csum(ipf) == 0 and csum(rep) == 0 and rep[8:] == payload)
            return f if ok else b"bad"
        return None


FAILS = []


def check(name, ok, info=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, (": " + info) if info and not ok else ""))
    if not ok:
        FAILS.append(name)


def in_order(text, markers):
    """index of the first marker missing (in order), or -1"""
    pos = 0
    for i, m in enumerate(markers):
        j = text.find(m, pos)
        if j < 0:
            return i
        pos = j + len(m)
    return -1


def clock_sources(text):
    m = re.search(r"sources kHz:([^\n]*)", text)
    if not m:
        return {}
    w = m.group(1).split()
    return {w[i]: int(w[i + 1]) for i in range(0, len(w) - 1, 2)}


def boot_case(args, name, cfg, smp=4, mem="1G", payload=None, want=(), has=(), cpu="max", skip_if=None):
    b = Boot(args, cfg, smp=smp, mem=mem, payload=payload, cpu=cpu)
    try:
        exited = b.wait_exit(args.timeout)
        text = b.text()
        if args.verbose:
            print(text)
        base = ["llm.asm bare metal (UEFI, x86-64)", "acpi: RSDP ", "MADT cpus %d" % smp,
                "leaving boot services", "mmu: identity map of ", "clock: TSC ", "cpu: local APIC "]
        if smp > 1:
            base.append("cpu: %d of %d cores started" % (smp, smp))
        base += ["platform: x86-64, %d cpus" % smp,
                 "echo: pool check passed, %d of %d cores took part" % (smp, smp),
                 "engine: echo, context 262144, threads %d" % smp]
        miss = in_order(text, base + list(want) + ["[exit 0]"])
        allm = base + list(want) + ["[exit 0]"]
        check(name + ": serial console", miss < 0,
              "missing %r\n--- serial ---\n%s" % (allm[miss] if miss >= 0 else "", text[-3000:]))
        for h in has:
            if skip_if and skip_if in text:
                print("skip %s: says %r (%s)" % (name, h, skip_if))
                continue
            check(name + ": says %r" % h, h in text, text[-2000:])
        check(name + ": powered off by itself", exited and b.p.returncode == 0,
              "exited=%s rc=%s" % (exited, b.p.returncode))
        check(name + ": no exception", "*** exception" not in text and "*** fatal" not in text,
              text[-1500:])
        return text
    finally:
        b.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--efi", required=True)
    ap.add_argument("--fw", required=True, help="OVMF code image (the VARS file beside it is copied)")
    ap.add_argument("--mkimage", required=True)
    ap.add_argument("--qemu", default="qemu-system-x86_64")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("cases", nargs="*")
    args = ap.parse_args()
    run = set(args.cases)

    def want(c):
        return not run or c in run

    prompt = "mode=console\nprompt=Hello from the x86 image, pool and all!\n"
    answer = ["[generate]\nHELLO FROM THE X86 IMAGE, POOL AND ALL!\n[done status=0 stop=1 prompt=39 completion=3]"]

    if want("smp"):
        for n in (1, 2, 4):
            boot_case(args, "smp %d" % n, prompt, smp=n, want=answer)
    if want("clocks"):
        # trace=1: every clock reference is measured, so they can be compared.
        # Under TCG the guest's TSC is the emulator's, which a busy host can
        # throw off for a whole measurement (more so on a loaded host): up to five boots.
        for attempt in range(5):
            text = boot_case(args, "trace=1 (boot %d)" % (attempt + 1), prompt + "trace=1\n", smp=2, want=answer)
            src = clock_sources(text)
            measured = {k: v for k, v in src.items() if k in ("hpet", "pmtimer", "pit")}
            lo, hi = min(measured.values() or [0]), max(measured.values() or [0])
            agree = len(measured) >= 2 and hi <= lo * 1.02
            print("     sources kHz: %s" % src)
            if agree:
                break
        check("trace=1: hpet / pmtimer / pit agree within 2%", agree, str(src))
    if want("x2apic"):
        boot_case(args, "x2apic=1", prompt + "x2apic=1\n", smp=4, has=["cpu: local APIC x2APIC"], want=answer,
                  cpu="max,+x2apic", skip_if="this CPU has no x2APIC")
    if want("payload"):
        d = tempfile.mkdtemp(prefix="bmx-p-")
        try:
            p = os.path.join(d, "payload.bin")
            with open(p, "wb") as f:
                f.write(os.urandom(3 * 1048576 + 123))
            boot_case(args, "payload whole in memory", prompt, smp=2, payload=p,
                      has=["payload 3145851 bytes"], want=answer)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    if want("highmem"):
        boot_case(args, "5 GiB of RAM (map past 4 GiB)", prompt, smp=2, mem="5G", want=answer,
                  has=["mmu: identity map of 7168 MiB"])  # q35: 2 GiB below 4 GiB, 3 above
    if want("clock"):
        boot_case(args, "clock=pmtimer", prompt + "clock=pmtimer\n", smp=1, has=["kHz from pmtimer"], want=answer)
        boot_case(args, "clock=pit", prompt + "clock=pit\n", smp=1, has=["kHz from pit"], want=answer)
    if want("maxtokens"):
        boot_case(args, "max_tokens=2", prompt + "max_tokens=2\n", smp=2,
                  want=["[generate]\nHELLO FROM THE X86 IMAGE, POOL A\n[done status=0 stop=2 prompt=39 completion=2]"])
    if want("dhcp"):
        # QEMU's user network has a DHCP server (10.0.2.2 hands out 10.0.2.15);
        # the transitional card QEMU gives by default, then a modern-only one,
        # a legacy-only one (the legacy transport), and the i440FX machine
        # (no MCFG table: configuration through ports 0xCF8 / 0xCFC) with
        # each transport. On a machine whose ACPI tables say "Google" the
        # token is asked of Google's metadata service; metadata_addr= points
        # that boot at an address on the user network where nothing answers,
        # since a CI runner on a cloud VM has a service of its own at
        # 169.254.169.254 that QEMU's user network reaches.
        for name, dev, mach, seen, *extra in (
                ("dhcp", "virtio-net-pci", "q35", "common configuration at"),
                ("dhcp, modern-only card", "virtio-net-pci,disable-legacy=on", "q35", "common configuration at"),
                ("dhcp, legacy-only card", "virtio-net-pci,disable-modern=on", "q35", "legacy transport at port"),
                ("dhcp, i440FX machine", "virtio-net-pci", "pc", "common configuration at"),
                ("dhcp, i440FX machine, legacy-only card", "virtio-net-pci,disable-modern=on", "pc",
                 "legacy transport at port"),
                ("dhcp, Google's ACPI OEM id", "virtio-net-pci,disable-modern=on", "pc,x-oem-id=Google",
                 "metadata: nothing from the Google Cloud metadata service (no ARP answer", "metadata_addr=10.0.2.9\n")):
            b = Boot(args, "trace=1\n" + "".join(extra), smp=2, stdin=True, netdev="user,id=n0", nicdev=dev,
                     machine=mach)
            try:
                ok = b.wait_for("http: listening", args.timeout)
                t = b.text()
                check(name + ": address from the DHCP server", ok and
                      "net: address 10.0.2.15 mask 255.255.255.0 gateway 10.0.2.2" in t
                      and "dhcp: message type 5 for 10.0.2.15" in t and seen in t, t[-2500:])
                if mach.startswith("pc"):
                    check(name + ": bus 0 through the ports", "pci: no MCFG table; bus 0 through ports" in t, t[-2500:])
                b.send(b"\x04")
                check(name + ": Ctrl-D powers off", b.wait_exit(60) and b.p.returncode == 0, b.text()[-500:])
                if args.verbose:
                    print(b.text())
            finally:
                b.close()
    if want("ping"):
        # a peer on a QEMU socket network: ARP, echo requests of several sizes,
        # one with a broken IP checksum (dropped), ARP for another address
        w = Wire()
        b = Boot(args, NET_CFG, smp=2, stdin=True, netdev=w.netdev(), nicdev="virtio-net-pci,disable-legacy=on")
        try:
            ok = b.wait_for("http: listening", args.timeout)
            check("ping: static address up", ok and "net: address 10.0.2.15 mask 255.255.255.0 gateway 10.0.2.2"
                  in b.text(), b.text()[-2000:])
            check("ping: ARP request answered", w.arp() is not None, b.text()[-500:])
            if w.img_mac:
                for i, size in enumerate((0, 56, 1000, 1372)):
                    payload = bytes((i * 7 + k) & 0xFF for k in range(size))
                    r = w.ping(0x4242, i + 1, payload)
                    check("ping: %d-byte echo answered, checksums and payload right" % size,
                          r not in (None, b"bad"), repr(r)[:200])
                check("ping: a broken IP checksum gets no answer",
                      w.ping(0x4242, 50, b"x" * 32, bad_ip_sum=True, timeout=1.0) is None)
                check("ping: ARP for another address gets no answer",
                      w.arp(socket.inet_aton("10.0.2.16"), timeout=1.0) is None)
                r = w.ping(0x4242, 51, b"after" * 8)
                check("ping: still answering after them", r not in (None, b"bad"), repr(r)[:200])
            b.send(b"\x04")
            check("ping: Ctrl-D powers off", b.wait_exit(60) and b.p.returncode == 0, b.text()[-500:])
            if args.verbose:
                print(b.text())
        finally:
            b.close()
            w.s.close()
    if want("repl"):
        # server mode without a network card: boot summary, then the console prompt
        b = Boot(args, "", smp=2, stdin=True)
        try:
            ok = b.wait_for("> ", args.timeout)
            text = b.text()
            check("server mode falls back to the console", ok and "net: no supported network card" in text and "no network: serial console" in text
                  and "boot ms since entry: " in text, text[-2000:])
            b.send(b"two lines\r")
            ok = b.wait_for("[done status=0 stop=1 prompt=9 completion=1]\n> ", 60)
            check("console: one line answered", ok and "TWO LINES" in b.text(), b.text()[-1500:])
            b.send(b"\x04")
            exited = b.wait_exit(60)
            check("console: Ctrl-D powers off", exited and b.p.returncode == 0 and "[exit 0]" in b.text(),
                  b.text()[-800:])
            if args.verbose:
                print(b.text())
        finally:
            b.close()

    print("%d failed" % len(FAILS) if FAILS else "all passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

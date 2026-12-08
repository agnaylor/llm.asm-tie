#!/usr/bin/env python3
"""wx_test.py -- the memory protection of the bare-metal image, by faults
made on purpose.

Boots the test image (the platform built with BM_SELFTEST, echo engine) once
per case with selftest=NAME in LLM.CFG (platform/selftest.s) and reads the
fault the image reports:

  none                code and constants readable, data, heap and stack
                      writable: no fault, the console prompt is answered
  write_text          store into the code           permission fault, write
  write_rodata        store into the constants      permission fault, write
  exec_data           branch into bss               instruction fetch refused
  exec_heap           branch into plat_alloc memory instruction fetch refused
  exec_stack          branch into the stack         instruction fetch refused
  stack_overflow      recursion on the main stack   unmapped guard page
  stack_overflow_cpu  the same on a second core     unmapped guard page

The faulting address the image reports must be the one the case named.

Then the image without memory protection (PROT_CASES): selftest=
no_page_tables makes mmu_init act as if there were no memory for its page
tables, and on x86 selftest=no_nx as if the CPU had no NX (a CPU really
without it, -cpu max,-nx, too). The image must refuse to serve, unless
TIE_ALLOW_UNPROTECTED_MEMORY=1 is in the user data (served by a stand-in metadata
service, md_test.py) or allow_unprotected_memory=1 in LLM.CFG; allowed, it warns
on the console and /readyz names what is missing.

    wx_test.py --efi build/a64/bm/selftest/BOOTAA64.EFI [--machine "virt;virt,virtualization=on"] [case ...]
    wx_test.py --arch x86 --efi build/x86/bm/selftest/BOOTX64.EFI [case ...]
"""
import argparse, http.client, http.server, os, re, sys, threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bm_test
import md_test

CASES = ["none", "write_text", "write_rodata", "exec_data", "exec_heap", "exec_stack",
         "stack_overflow", "stack_overflow_cpu"]
GUARD_LINE = b"a stack overflowed its guard page"


def fault_a64(log):
    m = re.search(rb"\*\*\* exception: esr=(?:0x)?([0-9a-f]+) far=(?:0x)?([0-9a-f]+)", log)
    return (int(m.group(1), 16), int(m.group(2), 16)) if m else None


def fault_x86(log):
    m = re.search(rb"\*\*\* exception: vector (\d+) error (?:0x)?([0-9a-f]+) cr2 (?:0x)?([0-9a-f]+)", log)
    return (int(m.group(1)), int(m.group(2), 16), int(m.group(3), 16)) if m else None


def judge(arch, case, log):
    """-> (ok, what was seen)"""
    said = re.search(rb"selftest: \S+ at (?:0x)?([0-9a-f]+)", log)
    addr = int(said.group(1), 16) if said else None
    if case == "none":
        ok = b"selftest: none passed" in log and b"*** " not in log and b"[exit 0]" in log
        return ok, "no fault" if ok else "unexpected: " + log.decode("latin1")[-600:]
    if arch == "a64":
        f = fault_a64(log)
        if not f:
            return False, "no exception report: " + log.decode("latin1")[-600:]
        esr, far = f
        ec, fsc, wnr = esr >> 26, esr & 0x3F, (esr >> 6) & 1
        seen = "esr=%#x (class %#x, status %#x) far=%#x" % (esr, ec, fsc, far)
        if case.startswith("write_"):
            ok = ec == 0x25 and (fsc & 0x3C) == 0x0C and wnr == 1 and far == addr
        elif case.startswith("exec_"):
            ok = ec == 0x21 and (fsc & 0x3C) == 0x0C and far == addr
        else:
            ok = ec == 0x25 and (fsc & 0x3C) == 0x04 and GUARD_LINE in log
    else:
        f = fault_x86(log)
        if not f:
            return False, "no exception report: " + log.decode("latin1")[-600:]
        vec, err, cr2 = f
        seen = "vector %d error %#x cr2=%#x" % (vec, err, cr2)
        if case.startswith("write_"):     # present, write
            ok = vec == 14 and (err & 3) == 3 and cr2 == addr
        elif case.startswith("exec_"):    # present, instruction fetch
            ok = vec == 14 and (err & 0x11) == 0x11 and cr2 == addr
        else:                             # not present
            ok = vec == 14 and (err & 1) == 0 and GUARD_LINE in log
    return ok, seen + ("" if addr is None else " (case named %#x)" % addr)


# (name, selftest= case or None, LLM.CFG lines, user data or None (no metadata
#  lookup: console mode), served, x86 only, QEMU -cpu)
PROT_CASES = [
    ("protected", None, "", b"TIE_TOKEN=t0k3n-1\n", True, False, "max"),
    ("refuse_no_page_tables", "no_page_tables", "", None, False, False, "max"),
    ("allow_no_page_tables_cfg", "no_page_tables", "allow_unprotected_memory=1\n", None, True, False, "max"),
    ("allow_no_page_tables_userdata", "no_page_tables", "", b"TIE_TOKEN=t0k3n-1\nTIE_ALLOW_UNPROTECTED_MEMORY=1 \r\n", True, False, "max"),
    ("refuse_no_page_tables_userdata", "no_page_tables", "", b"TIE_TOKEN=t0k3n-1\n", False, False, "max"),
    ("refuse_userdata_wins", "no_page_tables", "allow_unprotected_memory=1\n", b"TIE_ALLOW_UNPROTECTED_MEMORY=yes\n", False, False, "max"),
    ("refuse_no_nx", "no_nx", "", None, False, True, "max"),
    ("allow_no_nx_userdata", "no_nx", "", b"TIE_ALLOW_UNPROTECTED_MEMORY=1\n", True, True, "max"),
    ("refuse_cpu_without_nx", None, "", None, False, True, "max,-nx"),
    ("allow_cpu_without_nx_cfg", None, "allow_unprotected_memory=1\n", None, True, True, "max,-nx"),
]
REFUSED = b"error: refusing to serve without memory protection ("
WARNED = b"WARNING: SERVING WITHOUT MEMORY PROTECTION ("


def readyz(port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", "/readyz")
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, body


def run_prot(args, mport, case):
    """-> (ok, what was seen)"""
    name, st, extra, userdata, served, _, cpu = case
    missing = {"no_page_tables": b"no page tables", "no_nx": b"no NX"}.get(st, b"no NX" if "-nx" in cpu else None)
    cfg = "onexit=poweroff\nmodel=LLM.CFG\n" + extra + ("selftest=%s\n" % st if st else "")
    port = None
    if userdata is None:
        cfg = "mode=console\nprompt=hi\n" + cfg
    else:
        md_test.Meta.cloud, md_test.Meta.userdata, md_test.Meta.asked = "aws", userdata, []
        port = bm_test.free_port()
        cfg = "mode=server\nport=8080\nmetadata=aws\nmetadata_addr=10.0.2.2:%d\n" % mport + cfg
    m = bm_test.Machine(args, cfg, 1, None, "virt", net_port=port, cpu=cpu)
    try:
        if served and port:
            log = m.wait_for(b"http: listening")
            status, body = readyz(port)
            want = b"ready\n" if missing is None else b"ready; no memory protection: " + missing + b"\n"
            ok = status == 200 and body == want
            seen = "/readyz %d %r" % (status, body)
            log = m.serial()
        else:
            try:
                log = m.wait_exit()
            except RuntimeError as e:
                log = str(e).encode()
            seen = ""
            ok = True
        if missing is None:
            ok = ok and WARNED not in log and REFUSED not in log
        elif served:
            ok = ok and WARNED + missing + b")" in log and REFUSED not in log
            if not port:
                ok = ok and b"[exit 0]" in log
        else:
            ok = ok and REFUSED + missing + b")" in log and b"[exit 3]" in log and \
                b"http: listening" not in log and WARNED not in log
        ok = ok and b"*** " not in log and b"t0k3n-1" not in log
        if not ok or not seen:
            tail = [l for l in log.decode("latin1").splitlines() if "memory protection" in l or "[exit" in l]
            seen = (seen + " " if seen else "") + "; ".join(x.strip() for x in tail)
        return ok, seen
    finally:
        m.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--efi", required=True)
    ap.add_argument("--qemu")
    ap.add_argument("--mem", default="1G")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--smp", type=int, default=2)
    ap.add_argument("--machine", default="virt", help="ARM: ';'-separated QEMU machines")
    ap.add_argument("cases", nargs="*")
    bm_test.add_arch_args(ap)
    args = ap.parse_args()
    bm_test.fix_arch_args(args)
    machines = [None] if args.arch == "x86" else args.machine.split(";")
    fails = 0
    for mach in machines:
        for case in [c for c in args.cases if c not in [p[0] for p in PROT_CASES]] if args.cases else CASES:
            cfg = "mode=console\nprompt=hi\nonexit=poweroff\nselftest=%s\n" % case
            kw = {} if mach is None else {"machine": mach}
            m = bm_test.Machine(args, cfg, args.smp, timeout=args.timeout, **kw)
            try:
                log = m.wait_exit()
            except RuntimeError as e:
                log = str(e).encode()
            finally:
                m.close()
            ok, seen = judge(args.arch, case, log)
            name = case if mach is None else "%s [%s]" % (case, mach)
            print("%s %s: %s" % ("ok  " if ok else "FAIL", name, seen))
            fails += not ok
    prot = [c for c in PROT_CASES if (not args.cases or c[0] in args.cases) and (args.arch == "x86" or not c[5])]
    if prot:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), md_test.H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        for c in prot:
            ok, seen = run_prot(args, srv.server_address[1], c)
            print("%s %s: %s" % ("ok  " if ok else "FAIL", c[0], seen))
            fails += not ok
        srv.shutdown()
    print("all passed" if not fails else "%d FAILED" % fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

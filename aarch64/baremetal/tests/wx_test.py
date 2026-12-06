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

    wx_test.py --efi build/a64/bm/selftest/BOOTAA64.EFI [--machine "virt;virt,virtualization=on"] [case ...]
    wx_test.py --arch x86 --efi build/x86/bm/selftest/BOOTX64.EFI [case ...]
"""
import argparse, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bm_test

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
        for case in args.cases or CASES:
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
    print("all passed" if not fails else "%d FAILED" % fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

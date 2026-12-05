#!/usr/bin/env python3
"""
plant_bugs.py -- build tp_stress against deliberately broken copies of
aarch64/threads.s, to check that the stress driver (and its watchdog) catch
each class of thread-pool bug.

  plant_bugs.py --list
  plant_bugs.py --build --src aarch64/threads.s --out build/a64/plant \
      --as "<as + flags>" --ld "<ld + flags>" --objs "<tp_stress.o and kernels>"
      [--only name,name]
  plant_bugs.py --run --out build/a64/plant [--runner "qemu-aarch64"] [--seconds 10]
      [--only name,name]

Each bug is a list of exact (old, new) text replacements; a replacement that
does not match exactly once is an error (the patch table must track the
source). Every copy is assembled with A64_TP_DEBUG=1 plus the bug's extra
defsyms: the bugs in the shared claim word (tp_run_claims, tp_wait_rows) are
built with A64_POOL=0, those in the per-thread ranges (tp_work, tpc_claim,
tp_wait_pool, the default) and in the code both share without it; the bugs
in a sleep or wake path with A64_SPIN_LIMIT=2, so that almost every wait
takes it. "pure ordering" bugs only remove a barrier or weaken an acquire /
release: under qemu on an x86 host they cannot fail (the host gives TSO and
turns every LSE atomic into a full barrier); on real ARM they may.

--run runs each built copy with its arguments: a logic bug must be caught
(tp_stress exits non-zero: mismatch, late write, watchdog), a control must
pass; an ordering bug is reported either way. Exit 1 if an expectation fails.
"""
import argparse
import os
import shlex
import subprocess
import sys

POOL0 = ["A64_POOL=0"]                 # the shared claim word instead of per-thread ranges
TINY = ["A64_SPIN_LIMIT=2"]             # (nearly) every wait sleeps: the futex paths
ARGS = "-t 8"
FUTEX_ARGS = "-t 33 -z small -p 200 -P 3 -r 40"
PUBLISH_POOL = "        ldaddal w10, w11, [x9]                  // publish G (release: fields, inputs)\n        .endif\n"
CLAIM_DONE_ADD = "        ldaddal x10, x11, [x9]                  // release: this chunk is written\n"

BUGS = {
    # --- pure ordering (expected to pass under qemu) ---
    "b1a_no_dmb_worker_sleep": dict(kind="ordering", desc="no dmb between waiters++ and gen re-read",
        defs=TINY, args=FUTEX_ARGS,
        patches=[("        .endif\n        dmb     ish\n        ldar    w0, [x20]\n",
                  "        .endif\n        ldar    w0, [x20]\n")]),
    "b1b_no_dmb_main_publish": dict(kind="ordering", desc="no dmb between gen publish and the waiters read",
        defs=TINY, args=FUTEX_ARGS,
        patches=[(PUBLISH_POOL + "        dmb     ish                             // Dekker side B (worker sleep)\n",
                  PUBLISH_POOL)]),
    "b6_no_dmb_join_completer": dict(kind="ordering", desc="no dmb before the completer reads JOIN_WAIT",
        defs=TINY, args=FUTEX_ARGS,
        patches=[(".Lw_signal_join:\n        dmb     ish\n", ".Lw_signal_join:\n")]),
    "b7_no_dmb_join_main": dict(kind="ordering", desc="no dmb between JOIN_WAIT=1 and the completion re-read (every join)",
        defs=TINY, args=FUTEX_ARGS,
        patches=[("        swpal   w12, w12, [x15]\n        .endif\n        dmb     ish\n",
                  "        swpal   w12, w12, [x15]\n        .endif\n", 3)]),
    "p6_done_plain_store": dict(kind="ordering", desc="a worker reports its rows with str instead of stlr",
        patches=[("        stlr    x0, [x25]                       // release: its rows are written\n",
                  "        str     x0, [x25]                       // BUG: plain store\n")]),
    "p7_wait_pool_no_acquire": dict(kind="ordering", desc="no dmb ishld after the reported rows add up to M",
        patches=[("        dmb     ishld                           // acquire: the slots' rows\n", "")]),
    "b14_publish_plain_store": dict(kind="ordering", desc="claim word published with str instead of stlr",
        defs=POOL0, patches=[("        stlr    x12, [x11]                      // CLAIM_WORD (offset 0)",
                  "        str     x12, [x11]                      // BUG: plain store")]),
    "b15_fields_before_casal": dict(kind="ordering+logic",
        desc="job fields read before the claiming casal (may see the next job's fields)",
        defs=POOL0, patches=[("""        mov     x22, #A64_ATTN_CHUNK
        tbnz    x10, #CW_TYPE_BIT, 3f""", """        ldr     x6, [x19, #CTL_W]               // BUG: fields before the casal
        ldr     x7, [x19, #CTL_OUT]
        mov     x22, #A64_ATTN_CHUNK
        tbnz    x10, #CW_TYPE_BIT, 3f"""),
                 ("""        ldr     x0, [x19, #CTL_W]               // job fields: AFTER the casal
        ldr     x1, [x19, #CTL_X]
        ldr     x2, [x19, #CTL_OUT]""", """        mov     x0, x6
        ldr     x1, [x19, #CTL_X]
        mov     x2, x7""")]),
    # --- the bug found on Apple M5 hardware (fix 1), reintroduced ---
    "b13_claim_trusts_ctl_M": dict(kind="ordering+logic",
        desc="claimant takes M (and so the chunk) from tp_ctl instead of the claim word, "
             "and the word is published with a plain store (pre-fix protocol)",
        defs=POOL0, patches=[("        ldr     x26, [x19, #CTL_N]              // constant while the pool runs\n",
                  "        ldr     x26, [x19, #CTL_N]              // constant while the pool runs\n"
                  "        ldr     x21, [x19, #CTL_M]              // BUG: M from tp_ctl (plain load)\n"),
                 ("        ubfx    x21, x10, #CW_M_SHIFT, #24      // M of this job\n", ""),
                 ("        stlr    x12, [x11]                      // CLAIM_WORD (offset 0)",
                  "        str     x12, [x11]                      // BUG: plain store")]),
    "b13w_claim_trusts_ctl_M_widened": dict(kind="ordering+logic (window widened for qemu)",
        desc="b13 plus a delay between main's job-field stores and the claim-word store, "
             "so a late worker sees the new M with the old claim word even on a TSO host",
        defs=POOL0, patches="b13+delay"),
    "b13w_fixed_widened": dict(kind="control (must pass)",
        desc="the FIXED protocol with the same widening delay: shows the delay alone does not fail",
        defs=POOL0, patches="delay"),
    # --- logic bugs (must be caught under qemu) ---
    "b2_main_skips_join": dict(kind="logic", desc="main does not wait for the other claimants",
        defs=POOL0, patches=[("        mov     x0, x22\n        bl      tp_wait_rows                    // every claimed chunk completed\n",
                  "        // BUG: no join\n")]),
    "b3b_chunk_run_twice": dict(kind="logic", desc="a chunk is recomputed after it was reported done",
        defs=POOL0, patches=[(CLAIM_DONE_ADD + """        .endif
        add     x11, x11, x10
        cmp     x11, x21
        b.ne    1b""", CLAIM_DONE_ADD + """        .endif
        ldr     x0, [x19, #CTL_W]               // BUG: run the chunk again
        ldr     x1, [x19, #CTL_X]
        ldr     x2, [x19, #CTL_OUT]
        ldr     x3, [x19, #CTL_K]
        mov     x4, x23
        mov     x5, x24
        cbz     x3, 51f
        bl      matmul_q8_0_range
        b       52f
51:     mov     x3, x23
        mov     x4, x24
        bl      gqa_attn_range
52:     b       1b""")]),
    "b4_lost_completion_job50": dict(kind="logic", desc="completion of generation 50 is never counted",
        defs=POOL0, patches=[("        ldaddal x10, x11, [x9]                  // release: this chunk is written",
                  "        cmp     w20, #50                        // BUG\n        b.eq    1b\n"
                  "        ldaddal x10, x11, [x9]")]),
    "b5_no_join_wake": dict(kind="logic", desc="completer bumps JOIN_WORD but never calls FUTEX_WAKE",
        defs=TINY, args=FUTEX_ARGS, patches=[("""        mov     x0, x11
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     w2, #1                          // only the main thread waits here
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     x8, #SYS_futex
        svc     #0
1:      ret""", """1:      ret                                     // BUG: no FUTEX_WAKE""")]),
    "b8_join_no_recheck": dict(kind="logic", desc="main sleeps in the join without re-checking completion",
        defs=POOL0 + TINY, args=FUTEX_ARGS, patches=[("""        dmb     ish
        ldar    x12, [x11]
        cmp     x12, x6
        b.eq    5f
        mov     x0, x16""", """        dmb     ish                             // BUG: no re-check
        mov     x0, x16""")]),
    "b9_claim_no_tag_check": dict(kind="harmless",
        desc="claim word tag not checked (only an early exit: DESIGN.md, ordering argument 2)",
        defs=POOL0, patches=[("""        lsr     x11, x10, #CW_TAG_SHIFT
        cmp     w11, w20
        b.ne    9f                              // another job: ours is over
""", "")]),
    "b10_count_before_compute": dict(kind="logic", desc="rows reported done before they are computed",
        defs=POOL0, patches=[("        mov     x23, x12                        // lo\n",
                  """        mov     x23, x12                        // lo
        add     x24, x12, x22                   // BUG: count first
        cmp     x24, x21
        csel    x24, x21, x24, hi
        ADDR    x9, tp_claim
        add     x9, x9, #CLAIM_DONE
        sub     x10, x24, x23
        ldaddal x10, x11, [x9]
"""),
                 (CLAIM_DONE_ADD, "        mov     x10, #0\n        ldaddal x10, x11, [x9]\n")]),
    "b12_ack_latched_gen": dict(kind="logic", desc="shutdown ack uses the generation just read, not G_s",
        defs=TINY, args="-t 33 -z small -r 5", patches=[("        mov     w0, w9\n        DBG_ST  x19, ST_EXITED, x16, x17\n",
                  "        DBG_ST  x19, ST_EXITED, x16, x17        // BUG: ack with w0\n")]),
    # --- logic bugs in the per-thread ranges (the default pool) ---
    "p1_wait_pool_no_wait": dict(kind="logic", desc="the caller returns after its own range, without the rows of the others",
        patches=[(".Lwp_scan:\n        bl      .Lwp_sum\n        cmp     x22, x21\n        b.hs    .Lwp_done\n",
                  ".Lwp_scan:\n        bl      .Lwp_sum\n        b       .Lwp_done                       // BUG\n")]),
    "p2_sum_recounts_slot": dict(kind="logic", desc="a reported slot is added again on every pass",
        patches=[("        orr     x23, x23, x13\n", "")]),
    "p3_claim_takes_stale_range": dict(kind="logic", desc="a range word of an earlier job is taken as this job's",
        patches=[("        b.gt    8f\n        b.lt    5f\n", "        b.gt    8f\n")]),
    "p4_claim_ignores_cas": dict(kind="logic", desc="a chunk is taken even when the casal on its range word failed",
        patches=[("        cmp     x15, x10\n        mov     x10, x15\n        b.ne    1b\n"
                  "        // the bounds came from fields read before the claim",
                  "        mov     x10, x15                        // BUG: no check\n"
                  "        // the bounds came from fields read before the claim")]),
    "p5_claim_no_dgen_check": dict(kind="ordering+logic",
        desc="no check that the descriptor is still the job's after a claim (a late thread may use the next job's fields)",
        patches=[("        dmb     ishld\n        add     x11, x19, #CTL_DGEN\n        ldar    w11, [x11]\n"
                  "        cmp     w11, w20\n        b.ne    8f\n", "")]),
    "p8_wait_pool_no_recheck": dict(kind="logic", desc="the caller sleeps in the join without re-adding the rows",
        defs=TINY, args="-t 3 -z small",                   # few threads: the last report races the sleep
        patches=[("        bl      .Lwp_sum\n        ldr     x5, [sp], #16\n        cmp     x22, x21\n        b.hs    5f\n",
                  "        ldr     x5, [sp], #16                   // BUG: no re-check\n")]),
    # --- static partition mode ---
    "b2s_static_skip_join_tid1": dict(kind="logic", desc="static mode: main never waits for tid 1",
        defs=["A64_STATIC_PARTITION=1"],
        patches=[("""        ADDR    x9, tp_done_arr
        mov     x10, #1
1:
        cmp     x10, x7""", """        ADDR    x9, tp_done_arr
        mov     x10, #2                         // BUG
1:
        cmp     x10, x7""")]),
}


DELAY = ("        ADDR    x11, tp_claim\n        str     xzr, [x11, #CLAIM_DONE]\n",
         "        ADDR    x11, tp_claim\n        str     xzr, [x11, #CLAIM_DONE]\n"
         "        mov     x13, #3000                      // WIDEN: delay before the claim word\n"
         "91:     subs    x13, x13, #1\n        b.ne    91b\n")


def patch_list(bug):
    p = bug["patches"]
    if p == "b13+delay":
        return BUGS["b13_claim_trusts_ctl_M"]["patches"] + [DELAY]
    if p == "delay":
        return [DELAY]
    return p


def patched(src, bug):
    s = src
    for p in patch_list(bug):
        old, new = p[0], p[1]
        cnt = p[2] if len(p) > 2 else 1
        n = s.count(old)
        if n != cnt:
            raise SystemExit(f"patch does not apply ({n} matches, want {cnt}):\n{old}")
        s = s.replace(old, new)
    return s


def expect(bug):
    """'caught', 'pass' or None (reported only)"""
    k = bug["kind"]
    return "caught" if k.startswith("logic") else "pass" if k.startswith(("control", "harmless")) else None


def run(a, names):
    bad = []
    for n in names:
        bug = BUGS[n]
        cmd = shlex.split(a.runner) + [os.path.join(a.out, n, "tp_stress")] + \
            shlex.split(bug.get("args", ARGS)) + ["-s", str(a.seconds)]
        try:
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=a.seconds + 60)
            rc, tail = p.returncode, (p.stdout + p.stderr).decode(errors="replace").strip().splitlines()
        except subprocess.TimeoutExpired:
            rc, tail = "timeout", []
        caught = rc != 0
        want = expect(bug)
        ok = want is None or (want == "caught") == caught
        if not ok:
            bad.append(n)
        why = next((l for l in tail if "mismatch" in l or "watchdog" in l or "late" in l), tail[-1] if tail else "")
        print("%s  %-34s %-6s rc %-4s [%s] %s" % ("ok  " if ok else "FAIL", n, "caught" if caught else "passed",
                                                 rc, bug["kind"], why[:120]), flush=True)
    print("plant_bugs: %s" % ("every expectation met" if not bad else "FAILED: " + ", ".join(bad)))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--src", default="aarch64/threads.s")
    ap.add_argument("--out", default="build/a64/plant")
    ap.add_argument("--as", dest="asm", default="aarch64-linux-gnu-as -march=armv8.2-a+dotprod+lse -Iaarch64")
    ap.add_argument("--ld", default="aarch64-linux-gnu-ld -static -z noexecstack")
    ap.add_argument("--objs", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--runner", default="")
    ap.add_argument("--seconds", type=int, default=10)
    a = ap.parse_args()
    names = [n for n in a.only.split(",") if n] or list(BUGS)
    if a.run:
        return run(a, names)
    if a.list or not a.build:
        for k, v in BUGS.items():
            print(f"{k:28s} [{v['kind']}] {v['desc']}")
        return
    src = open(a.src).read()
    for n in names:
        bug = BUGS[n]
        d = os.path.join(a.out, n)
        os.makedirs(d, exist_ok=True)
        sp = os.path.join(d, "threads.s")
        s = patched(src, bug)
        if not os.path.exists(sp) or open(sp).read() != s:
            open(sp, "w").write(s)
        obj = os.path.join(d, "threads.o")
        defs = ["A64_TP_DEBUG=1"] + bug.get("defs", [])
        cmd = shlex.split(a.asm) + sum([["--defsym", x] for x in defs], []) + [sp, "-o", obj]
        subprocess.run(cmd, check=True)
        objs = shlex.split(a.objs)
        cmd = shlex.split(a.ld) + [objs[0], obj] + objs[1:] + ["-o", os.path.join(d, "tp_stress")]
        subprocess.run(cmd, check=True)
        print(f"plant: {d}/tp_stress  [{bug['kind']}] {bug['desc']}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())

// ============================================================================
// smp.s -- secondary cores, events, and a parallel-for pool.
//
// CPUs come from the ACPI MADT (GICC entries); they are started with PSCI
// CPU_ON through the conduit named in the FADT (HVC or SMC). A started core
// copies the boot core's translation and control registers, takes its own
// kernel stack and runs one function at a time (plat_cpu_start); between
// functions it parks in WFE. No interrupts, no scheduler: one job per core.
//
//   plat_ncpus()                 usable cores, the boot core included
//   plat_cpu_start(fn, arg)      run fn(arg) on a free core -> cpu index or -1
//   plat_cpu_park()              (on a secondary) drop the current job, park
//   plat_event_seq/wait/wake     sleep until someone signals (WFE / SEV)
//   plat_parallel_for(fn, arg, n)  fn(arg, i, worker) for i in 0..n-1 on all
//                                free cores plus the caller; returns when done
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .text
        .global cpu_init, cpu_discover, plat_ncpus, plat_cpu_start, plat_cpu_park
        .global plat_event_seq, plat_event_wait, plat_event_wake
        .global plat_parallel_for, plat_cpu_self

// cpu_init(): the boot core's record becomes its per-CPU pointer; the cores
// are counted (again: the tables have not changed).
        .type cpu_init, %function
cpu_init:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      cpu_discover
        ADRL    x9, g_cpus
        msr     tpidr_el1, x9
        ldp     x29, x30, [sp], #16
        ret
        .size cpu_init, . - cpu_init

// cpu_discover(): fill g_cpus from the MADT, pick the PSCI conduit from the
// FADT. Reads tables and writes globals only, so efi.s can call it before
// ExitBootServices (plat_ncpus for the engine's load step).
        .type cpu_discover, %function
cpu_discover:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADRL    x19, g_cpus
        mrs     x9, mpidr_el1
        ldr     x10, =0xFF00FFFFFF
        and     x20, x9, x10                    // boot core's affinity
        str     x20, [x19, #CPU_MPIDR]
        mov     w9, #CPU_RUN
        str     w9, [x19, #CPU_STATE]
        mov     x9, #1
        STG     x9, g_ncpus

        movz    w0, #0x4146
        movk    w0, #0x5043, lsl #16            // "FACP"
        bl      acpi_find
        cbz     x0, 9f
        ldrh    w9, [x0, #129]                  // ARM boot architecture flags
        tbz     w9, #0, 9f                      // no PSCI: single core
        ubfx    w9, w9, #1, #1                  // 1 = HVC
        STG     w9, g_psci_hvc
        mov     w9, #1
        STG     w9, g_psci_ok

        movz    w0, #0x5041
        movk    w0, #0x4349, lsl #16            // "APIC" (MADT)
        bl      acpi_find
        cbz     x0, 9f
        ldr     w9, [x0, #4]
        add     x9, x0, x9                      // end
        add     x10, x0, #44                    // first entry
        mov     x11, #1                         // cpus so far
1:      add     x12, x10, #2
        cmp     x12, x9
        b.hi    8f
        ldrb    w12, [x10]                      // type
        ldrb    w13, [x10, #1]                  // length
        cbz     w13, 8f
        cmp     w12, #0x0B                      // GICC
        b.ne    2f
        ldr     w14, [x10, #12]                 // flags
        tbz     w14, #0, 2f                     // not enabled
        ldr     x14, [x10, #68]                 // MPIDR
        cmp     x14, x20
        b.eq    2f
        cmp     x11, #MAX_CPUS
        b.hs    2f
        mov     x15, #CPU_SIZE
        madd    x15, x11, x15, x19
        str     x14, [x15, #CPU_MPIDR]
        str     x11, [x15, #CPU_INDEX]
        add     x11, x11, #1
2:      add     x10, x10, x13
        b       1b
8:      STG     x11, g_ncpus
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size cpu_discover, . - cpu_discover
        .ltorg

plat_ncpus:
        LDG     x0, g_ncpus
        ret

// plat_cpu_self() -> x0 = index of the calling core
plat_cpu_self:
        mrs     x0, tpidr_el1
        ldr     x0, [x0, #CPU_INDEX]
        ret

// ----------------------------------------------------------------------------
// plat_cpu_start(x0 = fn, x1 = arg) -> x0 = cpu index, or -1 if no core is free
// ----------------------------------------------------------------------------
        .type plat_cpu_start, %function
plat_cpu_start:
        ENTER
        mov     x19, x0
        mov     x20, x1
        ADRL    x21, g_cpu_lock
        mov     w9, #1
1:      swpal   w9, w10, [x21]
        cbnz    w10, 1b
        ADRL    x22, g_cpus
        LDG     x23, g_ncpus
        mov     x24, #1
2:      cmp     x24, x23
        b.hs    .Lcs_none
        mov     x9, #CPU_SIZE
        madd    x25, x24, x9, x22
        add     x10, x25, #CPU_STATE
        ldar    w9, [x10]
        cmp     w9, #CPU_PARKED
        b.eq    .Lcs_parked
        cmp     w9, #CPU_OFF
        b.eq    .Lcs_off
3:      add     x24, x24, #1
        b       2b
.Lcs_parked:
        stp     x19, x20, [x25, #CPU_FN]
        mov     w9, #CPU_RUN
        str     w9, [x25, #CPU_STATE]
        add     x10, x25, #CPU_SEQ
        mov     w9, #1
        ldaddal w9, w11, [x10]
        sev
        b       .Lcs_ok
.Lcs_off:
        ldr     x9, [x25, #CPU_KSTACK]
        cbnz    x9, 4f
        mov     x0, #ESTACK_SIZE
        bl      plat_stack_alloc
        cbz     x0, .Lcs_none
        add     x0, x0, #ESTACK_SIZE
        str     x0, [x25, #CPU_ESTACK]
        mov     x0, #KSTACK_SIZE
        bl      plat_stack_alloc
        cbz     x0, .Lcs_none
        add     x0, x0, #KSTACK_SIZE
        str     x0, [x25, #CPU_KSTACK]
4:      stp     x19, x20, [x25, #CPU_FN]
        mov     w9, #CPU_RUN
        str     w9, [x25, #CPU_STATE]
        ADRL    x9, g_sysregs                   // the new core reads these with
        dc      cvac, x9                        // its caches off: write them back
        add     x9, x9, #40
        dc      cvac, x9
        dsb     ish
        ldr     x0, =0xC4000003                 // CPU_ON
        ldr     x1, [x25, #CPU_MPIDR]
        ADRL    x2, secondary_entry
        mov     x3, x25
        bl      psci_call
        cbz     w0, .Lcs_ok
        mov     w9, #CPU_DEAD                   // would not start: never retried
        str     w9, [x25, #CPU_STATE]
        b       3b
.Lcs_ok:
        mov     x0, x24
        b       5f
.Lcs_none:
        mov     x0, #-1
5:      stlr    wzr, [x21]
        LEAVE
        .size plat_cpu_start, . - plat_cpu_start
        .ltorg

// ----------------------------------------------------------------------------
// secondary_entry: PSCI enters here with the MMU off, x0 = this core's record.
// ----------------------------------------------------------------------------
        .type secondary_entry, %function
secondary_entry:
        msr     daifset, #0xF
        adrp    x12, g_sysregs
        add     x12, x12, :lo12:g_sysregs
        adrp    x13, vectors
        add     x13, x13, :lo12:vectors
        mrs     x9, CurrentEL
        cmp     x9, #(2 << 2)
        b.eq    1f
        ldr     x9, [x12, #24]
        msr     mair_el1, x9
        ldr     x9, [x12, #8]
        msr     tcr_el1, x9
        ldr     x9, [x12, #16]
        msr     ttbr0_el1, x9
        ldr     x9, [x12, #32]
        msr     cpacr_el1, x9
        msr     vbar_el1, x13
        isb
        tlbi    vmalle1
        dsb     nsh
        isb
        ldr     x9, [x12, #0]
        msr     sctlr_el1, x9
        b       2f
1:      ldr     x9, [x12, #40]
        msr     hcr_el2, x9
        ldr     x9, [x12, #32]
        msr     cptr_el2, x9
        ldr     x9, [x12, #24]
        msr     mair_el2, x9
        ldr     x9, [x12, #8]
        msr     tcr_el2, x9
        ldr     x9, [x12, #16]
        msr     ttbr0_el2, x9
        msr     vbar_el2, x13
        isb
        tlbi    alle2
        dsb     nsh
        isb
        ldr     x9, [x12, #0]
        msr     sctlr_el2, x9
2:      isb
        msr     tpidr_el1, x0
        msr     spsel, #1
        ldr     x9, [x0, #CPU_KSTACK]
        mov     sp, x9
        msr     fpcr, xzr
        msr     fpsr, xzr
        mov     x19, x0
.Lsec_run:
        mov     x29, #0
        ldp     x9, x0, [x19, #CPU_FN]
        blr     x9
        // fall through: the job returned
plat_cpu_park:
        mrs     x19, tpidr_el1
        ldr     x9, [x19, #CPU_KSTACK]
        mov     sp, x9
        add     x10, x19, #CPU_SEQ
        ldar    w20, [x10]
        add     x11, x19, #CPU_STATE
        mov     w9, #CPU_PARKED
        stlr    w9, [x11]
3:      wfe
        ldar    w9, [x10]
        cmp     w9, w20
        b.eq    3b
        b       .Lsec_run
        .size secondary_entry, . - secondary_entry

// ---- events: a global sequence number, WFE to sleep, SEV to wake ----------
plat_event_seq:
        ADRL    x9, g_event_seq
        ldar    w0, [x9]
        ret

// plat_event_wait(w0 = sequence read earlier): returns once it has moved
plat_event_wait:
        ADRL    x9, g_event_seq
1:      ldar    w10, [x9]
        cmp     w10, w0
        b.ne    2f
        wfe
        b       1b
2:      ret

plat_event_wake:
        ADRL    x9, g_event_seq
        mov     w10, #1
        ldaddal w10, w11, [x9]
        sev
        ret

// ----------------------------------------------------------------------------
// plat_parallel_for(x0 = fn, x1 = arg, x2 = n)
// fn(arg, index, worker) runs once for every index in 0..n-1; worker is 0 for
// the caller and 1.. for pool cores. The pool takes every core that is free
// at the first call. One caller at a time.
// Job word: generation << 32 | next index; claims are compare-and-swap on the
// whole word, so a core late for an old job cannot claim from a new one.
// ----------------------------------------------------------------------------
        .equ    PF_WORD,        0
        .equ    PF_DONE,        8
        .equ    PF_FN,          16
        .equ    PF_ARG,         24
        .equ    PF_N,           32

        .type plat_parallel_for, %function
plat_parallel_for:
        ENTER
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        cbz     x21, 9f
        ADRL    x22, g_pf
        LDG     w9, g_pf_started
        cbnz    w9, 2f
        mov     w9, #1
        STG     w9, g_pf_started
        mov     x23, #1
1:      ADRL    x0, pf_worker
        mov     x1, x23
        bl      plat_cpu_start
        tbnz    x0, #63, 2f
        add     x23, x23, #1
        b       1b
2:      stp     x19, x20, [x22, #PF_FN]
        str     x21, [x22, #PF_N]
        str     xzr, [x22, #PF_DONE]
        ldr     x9, [x22, #PF_WORD]
        lsr     x9, x9, #32
        add     x9, x9, #1
        lsl     x9, x9, #32                     // next generation, index 0
        stlr    x9, [x22]
        bl      plat_event_wake
        mov     x0, #0
        bl      pf_claim
3:      add     x9, x22, #PF_DONE               // wait for the other cores
        ldar    x10, [x9]
        cmp     x10, x21
        b.hs    9f
        isb
        b       3b
9:      LEAVE
        .size plat_parallel_for, . - plat_parallel_for

// pf_claim(x0 = worker id): run indices of the current job until none is left
        .type pf_claim, %function
pf_claim:
        ENTER
        mov     x19, x0
        ADRL    x20, g_pf
1:      ldar    x21, [x20]                      // generation | next
        ldp     x22, x23, [x20, #PF_FN]
        ldr     x24, [x20, #PF_N]
        and     x25, x21, #0xFFFFFFFF
        cmp     x25, x24
        b.hs    9f
        add     x9, x21, #1
        mov     x10, x21
        casal   x10, x9, [x20]
        cmp     x10, x21
        b.ne    1b
        mov     x0, x23
        mov     x1, x25
        mov     x2, x19
        blr     x22
        add     x9, x20, #PF_DONE
        mov     x10, #1
        ldaddal x10, x11, [x9]
        b       1b
9:      LEAVE
        .size pf_claim, . - pf_claim

// pool core: wait for a new generation, claim, repeat
        .type pf_worker, %function
pf_worker:
        mov     x19, x0
        ADRL    x20, g_pf
        mov     x21, #0                         // generation served last
1:      bl      plat_event_seq
        mov     w22, w0
        ldar    x9, [x20]
        lsr     x9, x9, #32
        cmp     x9, x21
        b.ne    2f
        mov     w0, w22
        bl      plat_event_wait
        b       1b
2:      mov     x21, x9
        mov     x0, x19
        bl      pf_claim
        b       1b
        .size pf_worker, . - pf_worker

        .bss
        .balign 64
        .global g_cpus, g_ncpus
g_pf:           .skip 64
g_event_seq:    .quad 0
g_cpu_lock:     .quad 0
g_ncpus:        .quad 0
g_psci_ok:      .quad 0
g_pf_started:   .quad 0
        .balign 64
g_cpus:         .skip MAX_CPUS * CPU_SIZE

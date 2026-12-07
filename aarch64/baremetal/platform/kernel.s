// ============================================================================
// kernel.s -- the platform after ExitBootServices: exception vectors, memory,
// clock, power, and kernel_main.
//
// The machine stays at the exception level the firmware used: EL1 (virtual
// machine) or EL2 (bare metal, or QEMU with virtualization=on), with an
// identity map of its own (mmu.s). Interrupts stay masked for good;
// everything is polled. Only EfiConventionalMemory is handed out, so the
// firmware's runtime data and the ACPI tables are never overwritten.
//
// Platform code runs on SP_ELx. Engines that run guest code with its own
// stack (SPSel = 0) get its synchronous exceptions through plat_set_trap_hook.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    MAX_REGIONS,    32
        .equ    REG_BASE,       0
        .equ    REG_END,        8
        .equ    REG_CUR,        16
        .equ    REG_SIZE,       24

        .text
        .global kernel_main, plat_alloc, plat_free, plat_clock_ns, plat_unix_time
        .global plat_exit, plat_set_trap_hook, plat_frame_resume, plat_mem_total
        .global psci_call, plat_fatal

// ----------------------------------------------------------------------------
// Exception vectors. Only "synchronous, current EL, SP0" can be legitimate
// (guest code of an engine); everything else is a fault in the platform.
// ----------------------------------------------------------------------------
        .balign 2048
        .global vectors
vectors:
        b       trap_sync_sp0                   // 0x000 current EL, SP0: sync
        .balign 128
        b       trap_bad                        // irq
        .balign 128
        b       trap_bad                        // fiq
        .balign 128
        b       trap_bad                        // serror
        .balign 128
        b       trap_sync_spx                   // 0x200 current EL, SPx: sync
        .balign 128
        b       trap_bad
        .balign 128
        b       trap_bad
        .balign 128
        b       trap_bad
        .balign 128
        b       trap_bad                        // 0x400 lower EL, AArch64
        .balign 128
        b       trap_bad
        .balign 128
        b       trap_bad
        .balign 128
        b       trap_bad
        .balign 128
        b       trap_bad                        // 0x600 lower EL, AArch32
        .balign 128
        b       trap_bad
        .balign 128
        b       trap_bad
        .balign 128
        b       trap_bad
        .balign 128

.macro  SAVE_FRAME
        sub     sp, sp, #FR_SIZE
        stp     x0, x1, [sp, #0]
        stp     x2, x3, [sp, #16]
        stp     x4, x5, [sp, #32]
        stp     x6, x7, [sp, #48]
        stp     x8, x9, [sp, #64]
        stp     x10, x11, [sp, #80]
        stp     x12, x13, [sp, #96]
        stp     x14, x15, [sp, #112]
        stp     x16, x17, [sp, #128]
        stp     x18, x19, [sp, #144]
        stp     x20, x21, [sp, #160]
        stp     x22, x23, [sp, #176]
        stp     x24, x25, [sp, #192]
        stp     x26, x27, [sp, #208]
        stp     x28, x29, [sp, #224]
        str     x30, [sp, #240]
        adrp    x9, g_el2
        ldrb    w9, [x9, :lo12:g_el2]
        cbnz    w9, 1f
        mrs     x10, elr_el1
        mrs     x11, spsr_el1
        mrs     x12, esr_el1
        mrs     x14, far_el1
        b       2f
1:      mrs     x10, elr_el2
        mrs     x11, spsr_el2
        mrs     x12, esr_el2
        mrs     x14, far_el2
2:      mrs     x13, sp_el0
        stp     x10, x11, [sp, #FR_ELR]
        str     x13, [sp, #FR_SP]
.endm

// A synchronous fault of the platform itself. If plat_probe32 is reading a
// device register that may not exist, resume at its failure exit. Any other
// is fatal, and may be a stack that ran into its guard page: the report is
// made on this core's exception stack (CPU_ESTACK), without touching SP
// first. TPIDRRO_EL0 holds x16 meanwhile (nothing here runs at EL0).
trap_sync_spx:
        msr     tpidrro_el0, x16
        adrp    x16, g_probe_fix
        ldr     x16, [x16, :lo12:g_probe_fix]
        cbz     x16, 3f
        mrs     x16, tpidrro_el0
        stp     x16, x17, [sp, #-16]!
        adrp    x16, g_probe_fix
        ldr     x17, [x16, :lo12:g_probe_fix]
        b       1f
3:      mrs     x16, tpidr_el1                  // this core's record
        ldr     x16, [x16, #CPU_ESTACK]
        cbz     x16, 4f
        mov     sp, x16
4:      mrs     x16, tpidrro_el0
        b       trap_bad
1:      str     xzr, [x16, :lo12:g_probe_fix]
        add     sp, sp, #16
        adrp    x16, g_el2
        ldrb    w16, [x16, :lo12:g_el2]
        cbnz    w16, 2f
        msr     elr_el1, x17
        eret
2:      msr     elr_el2, x17
        eret

// plat_probe32(x0 = address) -> x0 = the 32-bit value there, x1 = 0; or
// x1 = 1 if the read faulted. Clobbers x16, x17.
        .global plat_probe32
        .type plat_probe32, %function
plat_probe32:
        adr     x17, 1f
        STG     x17, g_probe_fix
        ldr     w0, [x0]
        STG     xzr, g_probe_fix
        mov     x1, #0
        ret
1:      mov     x0, #0
        mov     x1, #1
        ret
        .size plat_probe32, . - plat_probe32

trap_sync_sp0:
        SAVE_FRAME
        lsr     x13, x12, #26
        cmp     x13, #0x15                      // SVC from AArch64
        b.ne    trap_fatal
        LDG     x9, g_trap_hook
        cbz     x9, trap_fatal
        mov     x0, sp
        blr     x9                              // hook(frame); may not return
        mov     x0, sp
        // fall through

// plat_frame_resume(x0 = frame): load the frame and return into it.
// The frame must sit at the top of the kernel stack it was saved on.
plat_frame_resume:
        mov     sp, x0
        ldp     x10, x11, [sp, #FR_ELR]
        ldr     x13, [sp, #FR_SP]
        msr     sp_el0, x13
        adrp    x9, g_el2
        ldrb    w9, [x9, :lo12:g_el2]
        cbnz    w9, 1f
        msr     elr_el1, x10
        msr     spsr_el1, x11
        b       2f
1:      msr     elr_el2, x10
        msr     spsr_el2, x11
2:      ldp     x0, x1, [sp, #0]
        ldp     x2, x3, [sp, #16]
        ldp     x4, x5, [sp, #32]
        ldp     x6, x7, [sp, #48]
        ldp     x8, x9, [sp, #64]
        ldp     x10, x11, [sp, #80]
        ldp     x12, x13, [sp, #96]
        ldp     x14, x15, [sp, #112]
        ldp     x16, x17, [sp, #128]
        ldp     x18, x19, [sp, #144]
        ldp     x20, x21, [sp, #160]
        ldp     x22, x23, [sp, #176]
        ldp     x24, x25, [sp, #192]
        ldp     x26, x27, [sp, #208]
        ldp     x28, x29, [sp, #224]
        ldr     x30, [sp, #240]
        add     sp, sp, #FR_SIZE
        eret

trap_bad:
        SAVE_FRAME
trap_fatal:                                     // x12 = ESR, x14 = FAR, sp = frame
        mov     x19, sp
        mov     x20, x12
        mov     x21, x14
        KPUTS   "\n*** exception: esr="
        mov     x0, x20
        bl      kputx
        KPUTS   " far="
        mov     x0, x21
        bl      kputx
        KPUTS   "\n    pc="
        ldr     x0, [x19, #FR_ELR]
        bl      kputx
        KPUTS   " (image+"
        ldr     x0, [x19, #FR_ELR]
        ADRL    x9, _image_base
        sub     x0, x0, x9
        bl      kputx
        KPUTS   ") lr="
        ldr     x0, [x19, #240]
        ADRL    x9, _image_base
        sub     x0, x0, x9
        bl      kputx
        KPUTS   " sp="
        ldr     x0, [x19, #FR_SP]
        bl      kputx
        KPUTS   " spsr="
        ldr     x0, [x19, #FR_SPSR]
        bl      kputx
        KPUTS   "\n"
        mov     x0, x21
        bl      plat_in_stack_arena
        cbz     x0, 1f
        KPUTS   "    far is an unmapped page of the stack arena: a stack overflowed its guard page\n"
1:      mov     x0, #70
        b       plat_exit

// plat_fatal(x0 = message): print and stop the machine.
plat_fatal:
        mov     x19, x0
        KPUTS   "\n*** fatal: "
        mov     x0, x19
        bl      kputs
        KPUTS   "\n"
        mov     x0, #71
        b       plat_exit

// plat_set_trap_hook(x0 = fn(frame))
plat_set_trap_hook:
        STG     x0, g_trap_hook
        ret

// ----------------------------------------------------------------------------
// kernel_main: entered from efi_entry right after ExitBootServices, still on
// the firmware's stack.
// ----------------------------------------------------------------------------
        .type kernel_main, %function
kernel_main:
        msr     daifset, #0xF
        ADRL    x9, g_cpus                      // the boot core's record (trap_sync_spx)
        msr     tpidr_el1, x9
        mrs     x9, CurrentEL
        lsr     x9, x9, #2
        cmp     x9, #2
        cset    w10, eq
        ADRL    x11, g_el2
        strb    w10, [x11]
        ADRL    x12, g_sysregs                  // copied to the other cores
        ADRL    x13, vectors
        cbnz    w10, 1f
        mrs     x9, sctlr_el1
        str     x9, [x12, #0]
        mrs     x9, tcr_el1
        str     x9, [x12, #8]
        mrs     x9, ttbr0_el1
        str     x9, [x12, #16]
        mrs     x9, mair_el1
        str     x9, [x12, #24]
        mrs     x9, cpacr_el1
        orr     x9, x9, #(3 << 20)              // FP/SIMD not trapped
        msr     cpacr_el1, x9
        str     x9, [x12, #32]
        msr     vbar_el1, x13
        b       2f
1:      mrs     x9, sctlr_el2
        str     x9, [x12, #0]
        mrs     x9, tcr_el2
        str     x9, [x12, #8]
        mrs     x9, ttbr0_el2
        str     x9, [x12, #16]
        mrs     x9, mair_el2
        str     x9, [x12, #24]
        mrs     x9, cptr_el2
        str     x9, [x12, #32]
        mrs     x9, hcr_el2
        str     x9, [x12, #40]
        msr     vbar_el2, x13
2:      isb
        msr     fpcr, xzr

        bl      con_init
        bl      mem_init
        bl      mmu_init
        STG     x0, g_mmu_fw
        mov     w0, #MEM_PT
        bl      boot_mem_mark
        ADRL    x9, g_arena
        ldp     x10, x1, [x9]
        sub     x1, x1, x10
        mov     w0, #MEM_PT
        bl      boot_mem_less
        mov     x0, #ESTACK_SIZE
        bl      plat_stack_alloc
        cbz     x0, 3f
        add     x0, x0, #ESTACK_SIZE
        ADRL    x9, g_cpus
        str     x0, [x9, #CPU_ESTACK]
        mov     x0, #MAIN_STACK_SIZE
        bl      plat_stack_alloc
        cbz     x0, 3f
        add     x0, x0, #MAIN_STACK_SIZE
        msr     spsel, #1
        mov     sp, x0
        mov     x29, #0
        bl      cpu_init
        bl      power_init
        mov     w0, #BOOT_PLATFORM
        bl      boot_mark
        bl      plat_main                       // main.s, does not return
        mov     x0, #0
        b       plat_exit
3:      ADRL    x0, s_no_mem
        b       plat_fatal
        .size kernel_main, . - kernel_main

// ----------------------------------------------------------------------------
// mem_init: free regions = EfiConventionalMemory (type 7) of at least 1 MiB.
// ----------------------------------------------------------------------------
        .type mem_init, %function
mem_init:
        ADRL    x9, g_mmap_buf
        LDG     x10, g_mmap_size
        add     x10, x9, x10
        LDG     x11, g_mmap_desc_size
        ADRL    x12, g_regions
        mov     x13, #0                         // regions
        mov     x14, #0                         // total bytes
        cbz     x11, 3f
1:      add     x15, x9, x11
        cmp     x15, x10
        b.hi    3f
        ldr     w16, [x9]
        cmp     w16, #7
        b.ne    2f
        ldr     x16, [x9, #8]                   // PhysicalStart
        ldr     x17, [x9, #24]                  // NumberOfPages
        lsl     x17, x17, #12
        cmp     x17, #0x100000
        b.lo    2f
        cmp     x13, #MAX_REGIONS
        b.hs    2f
        add     x14, x14, x17
        add     x17, x16, x17
        cbnz    x16, 11f
        add     x16, x16, #0x1000               // never hand out address 0
11:     str     x16, [x12, #REG_BASE]
        str     x17, [x12, #REG_END]
        str     x16, [x12, #REG_CUR]
        add     x12, x12, #REG_SIZE
        add     x13, x13, #1
2:      mov     x9, x15
        b       1b
3:      STG     x13, g_nregions
        STG     x14, g_mem_total
        ret
        .size mem_init, . - mem_init

// plat_mem_total() -> x0 = bytes of free memory found at boot
plat_mem_total:
        LDG     x0, g_mem_total
        ret

// ----------------------------------------------------------------------------
// plat_alloc(x0 = bytes) -> x0 = zeroed block (4 KiB aligned; 2 MiB aligned
// from 2 MiB up), or 0. Bump allocation, first region that fits.
// ----------------------------------------------------------------------------
        .type plat_alloc, %function
plat_alloc:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        add     x0, x0, #0xFFF
        and     x19, x0, #~0xFFF                // size
        mov     x1, #0xFFF
        mov     x2, #0x1FFFFF
        cmp     x19, #0x200000
        csel    x1, x2, x1, hs                  // alignment mask
        add     x19, x19, x1                    // the size a multiple of it too: blocks
        bic     x19, x19, x1                    // follow each other with no gap between
        ADRL    x9, g_mem_lock
        mov     w10, #1
1:      swpal   w10, w11, [x9]
        cbnz    w11, 1b
        mov     x20, #0
        LDG     x13, g_mem_cap                  // while the engine starts: no further
        cbz     x13, 20f
        LDG     x14, g_mem_used
        add     x14, x14, x19
        cmp     x14, x13
        b.hi    41f
20:     ADRL    x12, g_regions
        LDG     x13, g_nregions
2:      cbz     x13, 4f
        ldr     x14, [x12, #REG_CUR]
        add     x14, x14, x1
        bic     x14, x14, x1
        add     x15, x14, x19
        ldr     x16, [x12, #REG_END]
        cmp     x15, x16
        b.hi    3f
        str     x15, [x12, #REG_CUR]
        mov     x20, x14
        b       4f
3:      add     x12, x12, #REG_SIZE
        sub     x13, x13, #1
        b       2b
4:      cbz     x20, 41f
        ADRL    x12, g_mem_used
        ldr     x13, [x12]
        add     x13, x13, x19
        str     x13, [x12]
41:     stlr    wzr, [x9]
        cbz     x20, 5f
        mov     x0, x20
        mov     w1, #0
        mov     x2, x19
        bl      k_memset
5:      mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size plat_alloc, . - plat_alloc

// plat_free(x0 = block, x1 = bytes): gives memory back only when the block is
// the most recent allocation of its region (enough for start-up scratch; a
// run of blocks freed newest first all comes back, as they have no gaps).
// A stack from the arena goes to plat_stack_free.
        .type plat_free, %function
plat_free:
        ADRL    x9, g_arena
        ldp     x10, x11, [x9]
        cmp     x0, x10
        ccmp    x0, x11, #2, hs
        b.lo    plat_stack_free
        add     x1, x1, #0xFFF
        and     x1, x1, #~0xFFF
        cmp     x1, #0x200000                   // as plat_alloc rounded it
        b.lo    0f
        mov     x3, #0x1FFFFF
        add     x1, x1, x3
        bic     x1, x1, x3
0:
        add     x2, x0, x1
        ADRL    x9, g_mem_lock
        mov     w10, #1
1:      swpal   w10, w11, [x9]
        cbnz    w11, 1b
        ADRL    x12, g_regions
        LDG     x13, g_nregions
2:      cbz     x13, 4f
        ldr     x14, [x12, #REG_CUR]
        cmp     x14, x2
        b.ne    3f
        ldr     x15, [x12, #REG_BASE]
        cmp     x0, x15
        b.lo    3f
        str     x0, [x12, #REG_CUR]
        ADRL    x12, g_mem_used
        ldr     x13, [x12]
        sub     x13, x13, x1
        str     x13, [x12]
        b       4f
3:      add     x12, x12, #REG_SIZE
        sub     x13, x13, #1
        b       2b
4:      stlr    wzr, [x9]
        ret
        .size plat_free, . - plat_free

// plat_clock_ns() -> x0 = monotonic nanoseconds. Clobbers x9-x12.
        .type plat_clock_ns, %function
plat_clock_ns:
        mrs     x9, cntvct_el0
        mrs     x10, cntfrq_el0
        ldr     x11, =1000000000
        udiv    x12, x9, x10                    // seconds
        msub    x9, x12, x10, x9                // remaining ticks
        mul     x0, x12, x11
        mul     x9, x9, x11
        udiv    x9, x9, x10
        add     x0, x0, x9
        ret
        .size plat_clock_ns, . - plat_clock_ns

// plat_unix_time() -> x0 = seconds since 1970 (0-based if the firmware had no clock)
        .type plat_unix_time, %function
plat_unix_time:
        mrs     x9, cntvct_el0
        LDG     x10, g_epoch_cnt
        sub     x9, x9, x10
        mrs     x10, cntfrq_el0
        udiv    x9, x9, x10
        LDG     x0, g_epoch_base
        add     x0, x0, x9
        ret
        .size plat_unix_time, . - plat_unix_time
        .ltorg

// psci_call(x0 = function, x1..x3 = arguments) -> x0. Clobbers x0-x17.
        .type psci_call, %function
psci_call:
        LDG     w9, g_psci_hvc
        cbz     w9, 1f
        hvc     #0
        ret
1:      smc     #0
        ret
        .size psci_call, . - psci_call

// plat_exit(x0 = code): print the exit line, then power off, reboot or halt
// (LLM.CFG onexit=, default poweroff). Does not return.
        .type plat_exit, %function
plat_exit:
        mov     x19, x0
        KPUTS   "\n[exit "
        mov     x0, x19
        bl      kputu
        KPUTS   "]\n"
        ADRL    x9, g_cfg
        ldr     x20, [x9, #CFG_ONEXIT]
        cbz     x20, 2f
        ldrb    w9, [x20]
        cmp     w9, #'h'
        b.eq    3f
        cmp     w9, #'r'
        b.ne    2f
        ldr     x0, =0x84000009                 // SYSTEM_RESET
        bl      psci_call
        b       3f
2:      ldr     x0, =0x84000008                 // SYSTEM_OFF
        bl      psci_call
3:      wfi
        b       3b
        .size plat_exit, . - plat_exit
        .ltorg

        .section .rodata
s_no_mem:       .asciz "no memory for the platform stack"

        .bss
        .balign 16
        .global g_el2, g_sysregs, g_psci_hvc
g_el2:          .quad 0
g_sysregs:      .skip 48
g_trap_hook:    .quad 0
g_probe_fix:    .quad 0                         // plat_probe32: where a fault resumes
        .global g_mmu_fw
g_mmu_fw:       .quad 0                         // 1: still on the firmware's page tables
g_psci_hvc:     .quad 0
g_mem_lock:     .quad 0
g_nregions:     .quad 0
g_mem_total:    .quad 0
        .global g_mem_used, g_mem_cap
g_mem_used:     .quad 0                         // bytes handed out and not given back
g_mem_cap:      .quad 0                         // g_mem_used may not pass this (0: no limit)
g_regions:      .skip MAX_REGIONS * REG_SIZE

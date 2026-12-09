// ============================================================================
// linux_abi.s -- run a static Linux AArch64 program as a guest of the platform.
//
// This is the engine-side half of the syscall seam: the inference engine in
// aarch64/*.s is a Linux program (argv on the stack, raw `svc #0`), and its
// objects are linked into the bare-metal image. The guest runs on
// its own stacks with SPSel = 0; every `svc` traps to la_trap, which serves
// the system calls the engine uses on top of the platform (plat_* services):
//
//   read write close fstat openat   files registered with la_add_file, fd 0/1
//                                   through the guest_stdin/stdout/poll hooks
//   mmap munmap madvise             plat_alloc / plat_free (thread stacks:
//                                   plat_stack_alloc, with a guard page)
//   clone exit                      one core per thread (plat_cpu_start)
//   futex                           plat_event_wait / plat_event_wake
//   clock_gettime sched_getaffinity ppoll exit_group; anything else: -ENOSYS
//
// la_start(argc, argv) prepares the guest; la_resume() runs it until it blocks
// reading fd 0 (returns 0), exits (returns 1), or polls fd 0 and the adapter
// wants the platform to run first (returns 2). The adapter that owns fd 0/1
// provides guest_stdin(buf, n) -> bytes or -1 to block, guest_stdout(buf, n)
// and guest_poll() -> 0/1, or 2: yield, then ask again.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    GUEST_STACK,    1048576
        .equ    TRAP_STACK,     65536
        // the size of the engine's thread stacks (WORKER_STACK_SIZE of
        // aarch64/constants.inc): an anonymous mmap of exactly this size comes
        // from plat_stack_alloc, with a guard page below it
        .equ    LA_WORKER_STACK, 0x50000
        .equ    LA_MAX_FILES,   4
        .equ    LA_MAX_FDS,     8
        .equ    FPSAVE,         32 * 16 + 16
        .equ    CTX_SAVE,       96 + 64         // x19..x30, d8..d15

        .text
        .global la_start, la_resume, la_add_file, g_la_exit_code
        .global la_hwcap2, la_midr

// la_hwcap2() -> x0 = the guest's AT_HWCAP2: i8mm (bit 13), and for the
// startup line bf16 (14) and sve2 (1). Leaf; clobbers x9, x10.
la_hwcap2:
        mov     x0, #0
        mrs     x10, id_aa64isar1_el1
        ubfx    x9, x10, #52, #4                // I8MM
        cbz     x9, 1f
        orr     x0, x0, #(1 << 13)
1:      ubfx    x9, x10, #44, #4                // BF16
        cbz     x9, 2f
        orr     x0, x0, #(1 << 14)
2:      mrs     x10, id_aa64pfr0_el1
        ubfx    x9, x10, #32, #4                // SVE
        cbz     x9, 3f
        mrs     x10, s3_0_c0_c4_4               // ID_AA64ZFR0_EL1
        ubfx    x9, x10, #0, #4                 // SVEver: SVE2 and later
        cbz     x9, 3f
        orr     x0, x0, #(1 << 1)
3:      ret

// la_midr() -> x0 = MIDR_EL1 as the text of the /sys file the engine reads
// ("0x" + 16 hex digits + newline, NUL-terminated). Leaf; clobbers x9-x13.
la_midr:
        ADRL    x0, g_la_midr
        mov     w9, #'0'
        strb    w9, [x0]
        mov     w9, #'x'
        strb    w9, [x0, #1]
        mrs     x10, midr_el1
        mov     w11, #60
        add     x12, x0, #2
1:      lsr     x9, x10, x11
        and     w9, w9, #15
        cmp     w9, #10
        add     w13, w9, #'0'
        add     w9, w9, #'a' - 10
        csel    w9, w13, w9, lo
        strb    w9, [x12], #1
        subs    w11, w11, #4
        b.pl    1b
        mov     w9, #'\n'
        strb    w9, [x12]
        strb    wzr, [x12, #1]
        ret

// la_add_file(x0 = name, x1 = data, x2 = length): the guest can open it by name
la_add_file:
        ADRL    x9, g_la_files
        LDG     x10, g_la_nfiles
        cmp     x10, #LA_MAX_FILES
        b.hs    1f
        mov     x11, #24
        madd    x9, x10, x11, x9
        stp     x0, x1, [x9]
        str     x2, [x9, #16]
        add     x10, x10, #1
        STG     x10, g_la_nfiles
1:      ret

// ----------------------------------------------------------------------------
// la_start(x0 = argc, x1 = argv): build the Linux process stack
// (argc, argv, NULL, envp NULL, auxv) and the first frame. -> x0 = 0 or -1
// ----------------------------------------------------------------------------
        .type la_start, %function
la_start:
        ENTER
        mov     x19, x0
        mov     x20, x1
        // /sys file the engine reads the CPU model from
        bl      la_midr
        mov     x1, x0
        ADRL    x0, s_midr_path
        mov     x2, #19
        bl      la_add_file

        mov     x0, #TRAP_STACK
        bl      plat_stack_alloc
        cbz     x0, 9f
        add     x22, x0, #TRAP_STACK            // trap stack top
        mov     x0, #GUEST_STACK
        bl      plat_stack_alloc
        cbz     x0, 9f
        add     x23, x0, #GUEST_STACK
        // words: argc + argv[argc] + NULL + NULL + 4 auxv pairs
        add     x9, x19, #3 + 8
        add     x9, x9, #1
        bic     x9, x9, #1                      // even count keeps sp 16-aligned
        sub     x23, x23, x9, lsl #3
        mov     x10, x23
        str     x19, [x10], #8
        mov     x11, #0
2:      cmp     x11, x19
        b.hs    3f
        ldr     x12, [x20, x11, lsl #3]
        str     x12, [x10], #8
        add     x11, x11, #1
        b       2b
3:      stp     xzr, xzr, [x10], #16            // argv end, envp end
        // AT_HWCAP: fp, asimd, atomics (LSE), asimddp, sve; AT_HWCAP2: la_hwcap2
        mov     x12, #3
        mrs     x13, id_aa64isar0_el1
        ubfx    x14, x13, #20, #4
        cmp     x14, #2
        b.lo    4f
        orr     x12, x12, #(1 << 8)
4:      ubfx    x14, x13, #44, #4
        cbz     x14, 5f
        orr     x12, x12, #(1 << 20)
5:      mrs     x13, id_aa64pfr0_el1
        ubfx    x14, x13, #32, #4
        cbz     x14, 51f
        orr     x12, x12, #(1 << 22)
51:     mov     x14, #16
        stp     x14, x12, [x10], #16
        mov     x15, x10
        bl      la_hwcap2
        mov     x10, x15
        mov     x14, #26
        stp     x14, x0, [x10], #16
        mov     x14, #6                         // AT_PAGESZ
        mov     x12, #4096
        stp     x14, x12, [x10], #16
        stp     xzr, xzr, [x10]                 // AT_NULL

        sub     x24, x22, #FR_SIZE              // first frame (zeroed memory)
        ADRL    x9, _start
        str     x9, [x24, #FR_ELR]
        LDG     w9, g_el2
        mov     x10, #0x3C4                     // EL1t, DAIF masked
        mov     x11, #0x3C8                     // EL2t
        cmp     w9, #0
        csel    x10, x11, x10, ne
        str     x10, [x24, #FR_SPSR]
        str     x23, [x24, #FR_SP]
        STG     x24, g_la_guest_ksp
        mov     w9, #1
        STG     w9, g_la_fresh
        ADRL    x0, la_trap
        bl      plat_set_trap_hook
        mov     x0, #0
        b       10f
9:      mov     x0, #-1
10:     LEAVE
        .size la_start, . - la_start

// ----------------------------------------------------------------------------
// la_resume() -> x0 = 0: the guest waits for input on fd 0; 1: it has exited.
// Called on the platform stack; the guest continues on its trap stack.
// ----------------------------------------------------------------------------
        .type la_resume, %function
la_resume:
        LDG     w9, g_la_dead
        cbz     w9, 1f
        mov     x0, #1
        ret
1:      sub     sp, sp, #CTX_SAVE
        stp     x19, x20, [sp, #0]
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        stp     x27, x28, [sp, #64]
        stp     x29, x30, [sp, #80]
        stp     d8, d9, [sp, #96]
        stp     d10, d11, [sp, #112]
        stp     d12, d13, [sp, #128]
        stp     d14, d15, [sp, #144]
        mov     x9, sp
        STG     x9, g_la_plat_sp
        LDG     x0, g_la_guest_ksp
        LDG     w9, g_la_fresh
        cbz     w9, 2f
        STG     wzr, g_la_fresh
        b       plat_frame_resume               // first entry: x0 = frame
2:      mov     sp, x0                          // back into la_yield
        ldp     x19, x20, [sp, #0]
        ldp     x21, x22, [sp, #16]
        ldp     x23, x24, [sp, #32]
        ldp     x25, x26, [sp, #48]
        ldp     x27, x28, [sp, #64]
        ldp     x29, x30, [sp, #80]
        add     sp, sp, #96
        ret
        .size la_resume, . - la_resume

// la_yield(x0 = value la_resume returns): from the trap stack back to the
// platform. Returns when la_resume is called again.
        .type la_yield, %function
la_yield:
        sub     sp, sp, #96
        stp     x19, x20, [sp, #0]
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        stp     x27, x28, [sp, #64]
        stp     x29, x30, [sp, #80]
        mov     x9, sp
        STG     x9, g_la_guest_ksp
        LDG     x9, g_la_plat_sp
        mov     sp, x9
        ldp     x19, x20, [sp, #0]
        ldp     x21, x22, [sp, #16]
        ldp     x23, x24, [sp, #32]
        ldp     x25, x26, [sp, #48]
        ldp     x27, x28, [sp, #64]
        ldp     x29, x30, [sp, #80]
        ldp     d8, d9, [sp, #96]
        ldp     d10, d11, [sp, #112]
        ldp     d12, d13, [sp, #128]
        ldp     d14, d15, [sp, #144]
        add     sp, sp, #CTX_SAVE
        ret
        .size la_yield, . - la_yield

// ----------------------------------------------------------------------------
// la_trap(x0 = frame): one system call. Linux keeps every register but x0.
// ----------------------------------------------------------------------------
        .type la_trap, %function
la_trap:
        ENTER
        mov     x19, x0
        ldr     x8, [x19, #64]
        ldp     x0, x1, [x19, #0]
        ldp     x2, x3, [x19, #16]
        ldp     x4, x5, [x19, #32]
        cmp     x8, #98
        b.eq    .Lfutex
        cmp     x8, #63
        b.eq    .Lread
        cmp     x8, #64
        b.eq    .Lwrite
        cmp     x8, #73
        b.eq    .Lppoll
        cmp     x8, #113
        b.eq    .Lclock
        cmp     x8, #222
        b.eq    .Lmmap
        cmp     x8, #215
        b.eq    .Lmunmap
        cmp     x8, #233
        b.eq    .Lzero                          // madvise: advisory
        cmp     x8, #56
        b.eq    .Lopenat
        cmp     x8, #57
        b.eq    .Lclose
        cmp     x8, #80
        b.eq    .Lfstat
        cmp     x8, #220
        b.eq    .Lclone
        cmp     x8, #93
        b.eq    .Lexit
        cmp     x8, #94
        b.eq    .Lexit_group
        cmp     x8, #123
        b.eq    .Laffinity
        mov     x0, #-ENOSYS
        b       .Lret
.Lzero: mov     x0, #0
.Lret:  str     x0, [x19, #0]
        LEAVE

.Lfutex:                                        // (uaddr, op, val, ...)
        and     w1, w1, #0x7F
        cbnz    w1, 1f
        mov     x20, x0
        mov     w21, w2
        bl      plat_event_seq                  // before the compare: no lost wake
        ldr     w9, [x20]
        cmp     w9, w21
        b.eq    2f
        mov     x0, #-EAGAIN
        b       .Lret
2:      bl      plat_event_wait
        b       .Lzero
1:      bl      plat_event_wake
        b       .Lzero

.Lread:                                         // (fd, buf, n)
        cbnz    x0, .Lread_file
        mov     x20, x1
        mov     x21, x2
        bl      fp_save
3:      mov     x0, x20
        mov     x1, x21
        bl      guest_stdin
        cmn     x0, #1
        b.ne    4f
        mov     x0, #0
        bl      la_yield                        // idle until the adapter has input
        b       3b
4:      mov     x20, x0
        bl      fp_restore
        mov     x0, x20
        b       .Lret
.Lread_file:
        sub     x9, x0, #3
        cmp     x9, #LA_MAX_FDS
        b.hs    .Lebadf
        ADRL    x10, g_la_fds
        add     x10, x10, x9, lsl #5
        ldp     x11, x12, [x10]                 // data, length
        ldr     x13, [x10, #16]                 // position
        cbz     x11, .Lebadf
        sub     x14, x12, x13
        cmp     x2, x14
        csel    x20, x2, x14, lo                // bytes to give
        add     x14, x13, x20
        str     x14, [x10, #16]
        mov     x0, x1
        add     x1, x11, x13
        mov     x2, x20
        bl      k_memcpy
        mov     x0, x20
        b       .Lret
.Lebadf:
        mov     x0, #-EBADF
        b       .Lret

.Lwrite:                                        // (fd, buf, n)
        mov     x20, x2
        cmp     x0, #1
        b.ne    5f
        bl      fp_save
        ldp     x0, x1, [x19, #8]
        bl      guest_stdout
        bl      fp_restore
        mov     x0, x20
        b       .Lret
5:      mov     x0, x1                          // fd 2 (and others): the console
        mov     x1, x2
        bl      kwrite
        mov     x0, x20
        b       .Lret

.Lppoll:                                        // (fds, nfds, ...): fd 0 only
        mov     x20, x0
        cmp     x1, #1
        b.ne    .Lzero
        ldr     w9, [x20]
        cbnz    w9, .Lzero
        bl      fp_save
1:      bl      guest_poll
        cmp     x0, #2                          // 2: let the platform run first
        b.ne    2f
        bl      la_yield                        // la_resume returns 2
        b       1b
2:      mov     x21, x0
        bl      fp_restore
        cbz     x21, .Lzero
        mov     w9, #1                          // POLLIN
        strh    w9, [x20, #6]
        mov     x0, #1
        b       .Lret

.Lclock:                                        // (clock, timespec)
        mov     x20, x1
        bl      plat_clock_ns
        ldr     x9, =1000000000
        udiv    x10, x0, x9
        msub    x11, x10, x9, x0
        stp     x10, x11, [x20]
        b       .Lzero

.Lmmap:                                         // (addr, len, prot, flags, fd, off)
        cmn     w4, #1
        b.ne    6f
        mov     x0, x1
        cmp     x1, #LA_WORKER_STACK            // a thread stack: with a guard page
        b.ne    5f
        bl      plat_stack_alloc
        cbnz    x0, .Lret
        mov     x0, #-ENOMEM
        b       .Lret
5:      bl      plat_alloc
        cbnz    x0, .Lret
        mov     x0, #-ENOMEM
        b       .Lret
6:      sub     x9, x4, #3
        cmp     x9, #LA_MAX_FDS
        b.hs    .Lebadf
        ADRL    x10, g_la_fds
        add     x10, x10, x9, lsl #5
        ldr     x0, [x10]                       // the file is already in memory
        cbz     x0, .Lebadf
        b       .Lret

.Lmunmap:                                       // (addr, len): files stay
        ADRL    x9, g_la_files
        LDG     x10, g_la_nfiles
7:      cbz     x10, 8f
        ldp     x11, x12, [x9, #8]
        add     x12, x11, x12
        cmp     x0, x11
        ccmp    x0, x12, #2, hs
        b.lo    .Lzero
        add     x9, x9, #24
        sub     x10, x10, #1
        b       7b
8:      bl      plat_free
        b       .Lzero

.Lopenat:                                       // (dirfd, path, flags, mode)
        tst     x2, #3
        b.eq    9f
        mov     x0, #-EROFS
        b       .Lret
9:      mov     x20, x1
        ADRL    x21, g_la_files
        LDG     x22, g_la_nfiles
10:     cbz     x22, 13f
        ldr     x0, [x21]
        mov     x1, x20
        bl      k_strcaseeq
        cbnz    x0, 11f
        add     x21, x21, #24
        sub     x22, x22, #1
        b       10b
11:     ADRL    x9, g_la_fds
        mov     x10, #0
12:     cmp     x10, #LA_MAX_FDS
        b.hs    13f
        add     x11, x9, x10, lsl #5
        ldr     x12, [x11]
        cbz     x12, 14f
        add     x10, x10, #1
        b       12b
14:     ldp     x12, x13, [x21, #8]
        stp     x12, x13, [x11]
        str     xzr, [x11, #16]
        add     x0, x10, #3
        b       .Lret
13:     mov     x0, #-ENOENT
        b       .Lret

.Lclose:
        sub     x9, x0, #3
        cmp     x9, #LA_MAX_FDS
        b.hs    .Lzero
        ADRL    x10, g_la_fds
        add     x10, x10, x9, lsl #5
        str     xzr, [x10]
        b       .Lzero

.Lfstat:                                        // (fd, struct stat *)
        sub     x9, x0, #3
        cmp     x9, #LA_MAX_FDS
        b.hs    .Lebadf
        ADRL    x10, g_la_fds
        add     x10, x10, x9, lsl #5
        ldp     x11, x21, [x10]
        cbz     x11, .Lebadf
        mov     x20, x1
        mov     x0, x1
        mov     w1, #0
        mov     x2, #128
        bl      k_memset
        mov     w9, #0x8124                     // S_IFREG | 0444
        str     w9, [x20, #16]
        str     x21, [x20, #48]                 // st_size
        b       .Lzero

.Laffinity:                                     // (pid, len, mask)
        cmp     x1, #8
        b.hs    15f
        mov     x0, #-EINVAL
        b       .Lret
15:     mov     x20, x2
        bl      plat_ncpus
        mov     x9, #-1
        cmp     x0, #64
        b.hs    16f
        mov     x9, #1
        lsl     x9, x9, x0
        sub     x9, x9, #1
16:     str     x9, [x20]
        mov     x0, #8
        b       .Lret

.Lclone:                                        // (flags, stack, ...)
        ADRL    x20, g_la_clone_busy
        mov     w9, #1
17:     swpal   w9, w10, [x20]                  // one child in flight at a time
        cbnz    w10, 17b
        ADRL    x0, g_la_clone_frame
        mov     x1, x19
        mov     x2, #FR_SIZE
        bl      k_memcpy
        ADRL    x1, g_la_clone_frame
        str     xzr, [x1, #0]                   // the child sees clone() = 0
        ldr     x9, [x19, #8]
        str     x9, [x1, #FR_SP]                // on its new stack
        ADRL    x0, la_thread
        bl      plat_cpu_start
        tbz     x0, #63, 18f
        stlr    wzr, [x20]
        mov     x0, #-EAGAIN
        b       .Lret
18:     add     x0, x0, #1000                   // thread id
        b       .Lret

.Lexit:                                         // this thread only
        b       plat_cpu_park

.Lexit_group:
        STG     x0, g_la_exit_code
        mov     w9, #1
        STG     w9, g_la_dead
        mov     x0, #1
        bl      la_yield
        b       plat_fatal_resumed
        .size la_trap, . - la_trap
        .ltorg

plat_fatal_resumed:
        ADRL    x0, s_resumed
        b       plat_fatal

// la_thread(x0 = &g_la_clone_frame): first code of a cloned thread, on its
// core's kernel stack.
        .type la_thread, %function
la_thread:
        mov     x1, x0
        sub     sp, sp, #FR_SIZE
        mov     x0, sp
        mov     x2, #FR_SIZE
        bl      k_memcpy
        ADRL    x9, g_la_clone_busy
        stlr    wzr, [x9]
        mov     x0, sp
        b       plat_frame_resume
        .size la_thread, . - la_thread

// The guest's SIMD registers survive a system call on Linux, so they are
// saved around hooks that run platform code. Stored below the caller's frame.
fp_save:
        ADRL    x9, g_la_fpsave
        stp     q0, q1, [x9, #0]
        stp     q2, q3, [x9, #32]
        stp     q4, q5, [x9, #64]
        stp     q6, q7, [x9, #96]
        stp     q8, q9, [x9, #128]
        stp     q10, q11, [x9, #160]
        stp     q12, q13, [x9, #192]
        stp     q14, q15, [x9, #224]
        stp     q16, q17, [x9, #256]
        stp     q18, q19, [x9, #288]
        stp     q20, q21, [x9, #320]
        stp     q22, q23, [x9, #352]
        stp     q24, q25, [x9, #384]
        stp     q26, q27, [x9, #416]
        stp     q28, q29, [x9, #448]
        stp     q30, q31, [x9, #480]
        mrs     x10, fpcr
        mrs     x11, fpsr
        add     x9, x9, #512
        stp     x10, x11, [x9]
        ret
fp_restore:
        ADRL    x9, g_la_fpsave
        ldp     q0, q1, [x9, #0]
        ldp     q2, q3, [x9, #32]
        ldp     q4, q5, [x9, #64]
        ldp     q6, q7, [x9, #96]
        ldp     q8, q9, [x9, #128]
        ldp     q10, q11, [x9, #160]
        ldp     q12, q13, [x9, #192]
        ldp     q14, q15, [x9, #224]
        ldp     q16, q17, [x9, #256]
        ldp     q18, q19, [x9, #288]
        ldp     q20, q21, [x9, #320]
        ldp     q22, q23, [x9, #352]
        ldp     q24, q25, [x9, #384]
        ldp     q26, q27, [x9, #416]
        ldp     q28, q29, [x9, #448]
        ldp     q30, q31, [x9, #480]
        add     x9, x9, #512
        ldp     x10, x11, [x9]
        msr     fpcr, x10
        msr     fpsr, x11
        ret

        .section .rodata
s_midr_path:    .asciz "/sys/devices/system/cpu/cpu0/regs/identification/midr_el1"
s_resumed:      .asciz "guest resumed after exit"

        .bss
        .balign 16
g_la_fpsave:    .skip FPSAVE                    // fd 0/1 are used by one thread
g_la_clone_frame: .skip FR_SIZE
g_la_files:     .skip LA_MAX_FILES * 24         // name, data, length
g_la_fds:       .skip LA_MAX_FDS * 32           // data, length, position
g_la_nfiles:    .quad 0
g_la_plat_sp:   .quad 0
g_la_guest_ksp: .quad 0
g_la_exit_code: .quad 0
g_la_fresh:     .quad 0
g_la_dead:      .quad 0
g_la_clone_busy: .quad 0
g_la_midr:      .skip 32

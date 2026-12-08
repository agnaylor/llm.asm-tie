// ============================================================================
// selftest.s -- faults on purpose, to show that the memory protection of
// mmu.s holds. Only in the test image (BM_SELFTEST, make
// test-baremetal-wx-a64); the release images do not contain it.
//
// LLM.CFG selftest=NAME, run by plat_main before anything else:
//   none                 reads code and constants, writes data, heap and
//                        stack; prints "selftest: none passed" and goes on
//   write_text           a store into the code             -> permission fault
//   write_rodata         a store into the constants        -> permission fault
//   exec_data            a branch into bss                 -> instruction abort
//   exec_heap            a branch into plat_alloc memory   -> instruction abort
//   exec_stack           a branch into the stack           -> instruction abort
//   stack_overflow       unbounded recursion on the main stack  -> guard page
//   stack_overflow_cpu   the same on a second core
// Each prints "selftest: NAME at ADDRESS" first; the fault's report follows.
//   no_page_tables       mmu_init acts as if there were no memory for the
//                        page tables (mmu.s); the run goes on as it would
//                        then (main.s refuses to serve unless allowed)
//   siphash              SipHash-2-4 of the reference vectors (key 00..0f,
//                        messages 00, 00 01, ... of 0 to 63 bytes): one line
//                        "siphash LEN HASH" each, then power-off
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    RET_INSN,       0xd65f03c0

        .text
        .global selftest_run

// selftest_run(x0 = name)
        .type selftest_run, %function
selftest_run:
        ENTER   16
        mov     x19, x0
        ADRL    x20, st_names
        mov     x21, #0
1:      ldr     x1, [x20, x21, lsl #3]
        cbz     x1, .Lunknown
        mov     x0, x19
        bl      k_streq
        cbnz    x0, 2f
        add     x21, x21, #1
        b       1b
2:      ADRL    x9, st_funcs
        ldr     x9, [x9, x21, lsl #3]
        blr     x9
        LEAVE   16
.Lunknown:
        KPUTS   "selftest: unknown case\n"
        mov     x0, #2
        bl      plat_exit

// "selftest: NAME at ADDRESS\n"; x0 = name, x1 = address. Keeps x1 in x22.
st_say:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x22, x23, [sp, #16]
        mov     x22, x1
        mov     x23, x0
        KPUTS   "selftest: "
        mov     x0, x23
        bl      kputs
        KPUTS   " at "
        mov     x0, x22
        bl      kputx
        KPUTS   "\n"
        mov     x1, x22
        ldp     x22, x23, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

st_nothing:
        ret

st_none:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        ADRL    x9, selftest_run                // read code
        ldr     x10, [x9]
        ADRL    x9, st_ro                       // read constants
        ldr     x10, [x9]
        ADRL    x9, st_buf                      // write bss
        str     x10, [x9]
        str     x10, [sp, #16]                  // write stack
        mov     x0, #4096                       // write heap
        bl      plat_alloc
        cbz     x0, 1f
        str     x10, [x0]
1:      KPUTS   "selftest: none passed\n"
        ldp     x29, x30, [sp], #48
        ret

st_write_text:
        ADRL    x0, n_write_text
        ADRL    x1, selftest_run
        bl      st_say
        str     xzr, [x1]
        b       st_survived

st_write_rodata:
        ADRL    x0, n_write_rodata
        ADRL    x1, st_ro
        bl      st_say
        str     xzr, [x1]
        b       st_survived

// st_exec(x1 = buffer): put a RET there, make it visible to instruction
// fetch, branch to it
st_exec:
        mov     w9, #(RET_INSN & 0xFFFF)
        movk    w9, #(RET_INSN >> 16), lsl #16
        str     w9, [x1]
        dc      cvau, x1
        dsb     ish
        ic      ivau, x1
        dsb     ish
        isb
        blr     x1
        b       st_survived

st_exec_data:
        ADRL    x0, n_exec_data
        ADRL    x1, st_buf
        bl      st_say
        b       st_exec

st_exec_heap:
        mov     x0, #4096
        bl      plat_alloc
        mov     x1, x0
        ADRL    x0, n_exec_heap
        bl      st_say
        b       st_exec

st_exec_stack:
        sub     sp, sp, #64
        add     x1, sp, #16
        ADRL    x0, n_exec_stack
        bl      st_say
        b       st_exec

st_overflow:
        ADRL    x0, n_overflow
        mov     x1, sp
        bl      st_say
        b       st_recurse

st_overflow_cpu:
        ADRL    x0, st_overflow_core
        mov     x1, #0
        bl      plat_cpu_start
        tbnz    x0, #63, 1f
2:      wfe                                     // the other core's fault stops the machine
        b       2b
1:      KPUTS   "selftest: no second core\n"
        mov     x0, #2
        bl      plat_exit

st_overflow_core:
        ADRL    x0, n_overflow_cpu
        mov     x1, sp
        bl      st_say
        b       st_recurse

// a frame of 1 KiB per call, written, for ever
st_recurse:
        stp     x29, x30, [sp, #-16]!
        sub     sp, sp, #1024
        str     xzr, [sp]
        bl      st_recurse
        add     sp, sp, #1024
        ldp     x29, x30, [sp], #16
        ret

st_siphash:
        ENTER
        mov     x19, #0
1:      ADRL    x0, st_sipkey
        ADRL    x1, st_sipmsg
        mov     x2, x19
        bl      siphash24
        mov     x20, x0
        KPUTS   "siphash "
        mov     x0, x19
        bl      kputu
        KPUTS   " "
        mov     x0, x20
        bl      kputx
        KPUTS   "\n"
        add     x19, x19, #1
        cmp     x19, #64
        b.lo    1b
        mov     x0, #0
        bl      plat_exit

st_survived:
        KPUTS   "selftest: no fault\n"
        mov     x0, #3
        bl      plat_exit

        .section .rodata
        .balign 8
st_ro:          .quad 0x5354524f
n_none:         .asciz "none"
n_write_text:   .asciz "write_text"
n_write_rodata: .asciz "write_rodata"
n_exec_data:    .asciz "exec_data"
n_exec_heap:    .asciz "exec_heap"
n_exec_stack:   .asciz "exec_stack"
n_overflow:     .asciz "stack_overflow"
n_overflow_cpu: .asciz "stack_overflow_cpu"
n_siphash:      .asciz "siphash"
n_nopt:         .asciz "no_page_tables"
        .balign 8
st_sipkey:      .byte 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
st_sipmsg:
        .irp i, 0, 1, 2, 3, 4, 5, 6, 7
        .byte \i*8+0, \i*8+1, \i*8+2, \i*8+3, \i*8+4, \i*8+5, \i*8+6, \i*8+7
        .endr

        .section .data
        .balign 8
st_names:       .quad n_none, n_write_text, n_write_rodata, n_exec_data, n_exec_heap
                .quad n_exec_stack, n_overflow, n_overflow_cpu, n_siphash, n_nopt, 0
st_funcs:       .quad st_none, st_write_text, st_write_rodata, st_exec_data, st_exec_heap
                .quad st_exec_stack, st_overflow, st_overflow_cpu, st_siphash, st_nothing

        .bss
        .balign 64
st_buf:         .skip 64

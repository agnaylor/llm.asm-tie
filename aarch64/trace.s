// ============================================================================
// trace.s -- prompt-chunk timing trace (the A64_TRACE build only:
// `make inference-a64-trace` -> build/a64/trace/asm-llm; DESIGN.md
// "Prompt-chunk trace build"). No other build links this file, and threads.s,
// transformer.s and main.s reference it only under `.ifdef A64_TRACE`.
//
// Per prompt chunk (each tfb_prefill), on stderr:
//   [trace] chunk=C pos=P n=N wall_us=W serial_us=S
//   [trace] chunk=C <kind> jobs=J wall_us=W busy_us=b0,b1,.. wait_us=w0,.. rows=r0,..
// one line per kind that ran: the four layer matmuls (qkv, o, gateup, down),
// attn, and the per-sequence phases (ph_in .. ph_res_fin). wall_us is the
// main thread's time from the job's dispatch to its join, summed over the
// chunk's jobs of that kind; per thread (tid 0 = the main thread) busy_us is
// the time inside its claimed chunks, wait_us = wall_us - busy_us (spinning,
// sleeping, waking, claiming, idle), rows the rows (matmul) or items (phase,
// attention) it computed. serial_us is the main thread's serial part
// (embedding rows and RoPE tables). The same lines with chunk=all follow the
// prompt (CLI runs). Times are integer microseconds from cntvct_el0.
// Startup line: MIDR_EL1 as sysfs gives it, i8mm, the Q8 kernel, the pool
// size, the timer frequency, how prompt chunks run (batched: q8b_range;
// plain: one vector at a time; off) and whether the weights block was asked
// for huge pages for the Q8_0 matrices (q8_weights_thp).
// ============================================================================

        .include "constants.inc"

        .global trc_kind
        .global trc_thr
        .global trc_wall
        .global trc_pairs
        .global trc_init
        .global trc_chunk_begin
        .global trc_chunk_end
        .global trc_summary

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

        .equ    TRC_BUF_SZ, 32768
        .equ    TRC_FLUSH_AT, 24576
        .equ    TT_CHUNKS, 0                    // trc_tot: chunks, tokens, wall ticks
        .equ    TT_TOKENS, 8
        .equ    TT_WALL, 16

        .text
// ----------------------------------------------------------------------------
// Output buffer: tb_s (x0 string), tb_u (x0 decimal), tb_c (w0 byte) append
// at trc_bp (leaves, clobber x9-x14); tb_flush writes it to stderr.
// ----------------------------------------------------------------------------
        .type tb_s, %function
tb_s:
        ADDR    x9, trc_bp
        ldr     x10, [x9]
1:
        ldrb    w11, [x0], #1
        cbz     w11, 2f
        strb    w11, [x10], #1
        b       1b
2:
        str     x10, [x9]
        ret
        .size tb_s, . - tb_s

        .type tb_c, %function
tb_c:
        ADDR    x9, trc_bp
        ldr     x10, [x9]
        strb    w0, [x10], #1
        str     x10, [x9]
        ret
        .size tb_c, . - tb_c

        .type tb_u, %function
tb_u:
        ADDR    x9, trc_dig
        add     x9, x9, #24                     // digits backwards from here
        mov     x10, x9
        mov     x11, #10
1:
        udiv    x12, x0, x11
        msub    x13, x12, x11, x0
        add     w13, w13, #'0'
        strb    w13, [x10, #-1]!
        mov     x0, x12
        cbnz    x0, 1b
        ADDR    x12, trc_bp
        ldr     x13, [x12]
2:
        ldrb    w14, [x10], #1
        strb    w14, [x13], #1
        cmp     x10, x9
        b.lo    2b
        str     x13, [x12]
        ret
        .size tb_u, . - tb_u

        .type tb_flush, %function
tb_flush:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x9, trc_bp
        ldr     x10, [x9]
        ADDR    x1, trc_buf
        str     x1, [x9]
        sub     x2, x10, x1
        cbz     x2, 1f
        mov     x0, #2
        bl      sys_write_all
1:
        ldp     x29, x30, [sp], #16
        ret
        .size tb_flush, . - tb_flush

// newline; flush when the buffer is getting full (non-leaf)
        .type tb_nl, %function
tb_nl:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     w0, #'\n'
        bl      tb_c
        ADDR    x9, trc_bp
        ldr     x10, [x9]
        ADDR    x11, trc_buf
        sub     x10, x10, x11
        cmp     x10, #TRC_FLUSH_AT
        b.lo    1f
        bl      tb_flush
1:
        ldp     x29, x30, [sp], #16
        ret
        .size tb_nl, . - tb_nl

// x0 ticks -> x0 microseconds (leaf; clobbers x9)
        .type trc_us, %function
trc_us:
        movz    x9, #0x4240
        movk    x9, #0xF, lsl #16               // 1000000
        mul     x0, x0, x9
        ADDR    x9, trc_hz
        ldr     x9, [x9]
        udiv    x0, x0, x9
        ret
        .size trc_us, . - trc_us

// ----------------------------------------------------------------------------
// trc_init(x0 pool threads, x1 hwcap2): timer frequency; startup line.
// ----------------------------------------------------------------------------
        .type trc_init, %function
trc_init:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]             // MIDR text at sp+48 .. sp+111
        mov     x19, x0
        mov     x20, x1
        mrs     x9, cntfrq_el0
        ADDR    x10, trc_hz
        str     x9, [x10]
        ADDR    x9, trc_bp
        ADDR    x10, trc_buf
        str     x10, [x9]
        ADDR    x0, s_head
        bl      tb_s
        ADDR    x0, s_midr
        bl      tb_s
        strb    wzr, [sp, #48]
        ADDR    x0, s_midr_path
        bl      sys_openat_ro
        mov     x21, x0
        tbnz    x21, #63, 3f
        add     x1, sp, #48
        mov     x2, #63
        mov     x8, #SYS_read
        svc     #0
        mov     x22, x0
        mov     x0, x21
        bl      sys_close
        cmp     x22, #0
        csel    x22, x22, xzr, gt
        add     x9, sp, #48
        strb    wzr, [x9, x22]
1:                                              // cut at the first blank / newline
        ldrb    w10, [x9]
        cmp     w10, #' '
        b.ls    2f
        add     x9, x9, #1
        b       1b
2:
        strb    wzr, [x9]
3:
        ldrb    w9, [sp, #48]
        add     x0, sp, #48
        cbnz    w9, 4f
        ADDR    x0, s_unread
4:
        bl      tb_s
        ADDR    x0, s_i8mm
        bl      tb_s
        ubfx    x0, x20, #13, #1                // HWCAP2_I8MM
        bl      tb_u
        ADDR    x0, s_kernel
        bl      tb_s
        bl      q8_kernel_name
        cbnz    x0, 5f
        ADDR    x0, s_dash
5:
        bl      tb_s
        ADDR    x0, s_threads
        bl      tb_s
        mov     x0, x19
        bl      tb_u
        ADDR    x0, s_hz
        bl      tb_s
        ADDR    x9, trc_hz
        ldr     x0, [x9]
        bl      tb_u
        ADDR    x0, s_pfmm
        bl      tb_s
        ADDR    x21, s_off                      // prompt chunks: q8b_range or not
        ADDR    x9, tfb_pf_max
        ldr     x9, [x9]
        cbz     x9, 6f
        bl      q8b_pf_batched
        ADDR    x21, s_plain
        cbz     x0, 6f
        ADDR    x21, s_batched
6:
        mov     x0, x21
        bl      tb_s
        ADDR    x0, s_hp
        bl      tb_s
        bl      q8_weights_thp                  // huge pages asked for the weights
        bl      tb_u
        ADDR    x0, s_pairs
        bl      tb_s
        ADDR    x9, trc_pairs
        ldr     x0, [x9]
        bl      tb_u
        bl      tb_nl
        bl      tb_flush
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret
        .size trc_init, . - trc_init

// ----------------------------------------------------------------------------
// trc_chunk_begin(): zero the chunk's counters, note the start time. Main
// thread, between jobs (workers write their slots only inside a job).
// ----------------------------------------------------------------------------
        .type trc_chunk_begin, %function
trc_chunk_begin:
        ADDR    x9, trc_thr
        mov     x10, #(TRC_MAXT << TRC_THR_SHIFT) / 16
1:
        stp     xzr, xzr, [x9], #16
        subs    x10, x10, #1
        b.ne    1b
        ADDR    x9, trc_wall
        mov     x10, #(TRC_KINDS * 2 * 8) / 16
2:
        stp     xzr, xzr, [x9], #16
        subs    x10, x10, #1
        b.ne    2b
        mrs     x9, cntvct_el0
        ADDR    x10, trc_cstart
        str     x9, [x10]
        ret
        .size trc_chunk_begin, . - trc_chunk_begin

// ----------------------------------------------------------------------------
// trc_chunk_end(x0 pos, x1 n): print the chunk's lines, add them to the totals.
// ----------------------------------------------------------------------------
        .type trc_chunk_end, %function
trc_chunk_end:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mrs     x9, cntvct_el0
        ADDR    x10, trc_cstart
        ldr     x10, [x10]
        sub     x21, x9, x10                    // chunk wall ticks
        ADDR    x0, s_head
        bl      tb_s
        ADDR    x0, s_chunk
        bl      tb_s
        ADDR    x22, trc_tot
        ldr     x0, [x22, #TT_CHUNKS]
        bl      tb_u
        ADDR    x0, s_pos
        bl      tb_s
        mov     x0, x19
        bl      tb_u
        ADDR    x0, s_n
        bl      tb_s
        mov     x0, x20
        bl      tb_u
        ADDR    x0, s_wall
        bl      tb_s
        mov     x0, x21
        bl      trc_us
        bl      tb_u
        ADDR    x0, s_serial
        bl      tb_s
        ADDR    x9, trc_wall
        ldr     x0, [x9, #(TRC_K_SERIAL * 8)]
        bl      trc_us
        bl      tb_u
        bl      tb_nl
        ldr     x9, [x22, #TT_CHUNKS]           // totals
        add     x9, x9, #1
        str     x9, [x22, #TT_CHUNKS]
        ldr     x9, [x22, #TT_TOKENS]
        add     x9, x9, x20
        str     x9, [x22, #TT_TOKENS]
        ldr     x9, [x22, #TT_WALL]
        add     x9, x9, x21
        str     x9, [x22, #TT_WALL]
        ADDR    x0, trc_thr
        ADDR    x1, trc_wall
        mov     x2, #0                          // label: this chunk's number
        bl      trc_kinds
        ADDR    x9, trc_thr                     // add into the totals
        ADDR    x10, trc_tthr
        mov     x11, #(TRC_MAXT << TRC_THR_SHIFT) / 8
1:
        ldr     x12, [x9], #8
        ldr     x13, [x10]
        add     x13, x13, x12
        str     x13, [x10], #8
        subs    x11, x11, #1
        b.ne    1b
        ADDR    x9, trc_wall
        ADDR    x10, trc_twall
        mov     x11, #(TRC_KINDS * 2)
2:
        ldr     x12, [x9], #8
        ldr     x13, [x10]
        add     x13, x13, x12
        str     x13, [x10], #8
        subs    x11, x11, #1
        b.ne    2b
        bl      tb_flush
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size trc_chunk_end, . - trc_chunk_end

// ----------------------------------------------------------------------------
// trc_summary(): the totals over every chunk so far (chunk=all). No chunk: nothing.
// ----------------------------------------------------------------------------
        .type trc_summary, %function
trc_summary:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x19, trc_tot
        ldr     x9, [x19, #TT_CHUNKS]
        cbz     x9, 9f
        ADDR    x0, s_head
        bl      tb_s
        ADDR    x0, s_all
        bl      tb_s
        ldr     x0, [x19, #TT_CHUNKS]
        bl      tb_u
        ADDR    x0, s_tokens
        bl      tb_s
        ldr     x0, [x19, #TT_TOKENS]
        bl      tb_u
        ADDR    x0, s_wall
        bl      tb_s
        ldr     x0, [x19, #TT_WALL]
        bl      trc_us
        bl      tb_u
        ADDR    x0, s_serial
        bl      tb_s
        ADDR    x9, trc_twall
        ldr     x0, [x9, #(TRC_K_SERIAL * 8)]
        bl      trc_us
        bl      tb_u
        bl      tb_nl
        ADDR    x0, trc_tthr
        ADDR    x1, trc_twall
        mov     x2, #1                          // label: all
        bl      trc_kinds
        bl      tb_flush
9:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size trc_summary, . - trc_summary

// ----------------------------------------------------------------------------
// trc_kinds(x0 per-thread base, x1 wall/jobs base, x2 0: chunk number
// (trc_tot chunks), 1: "all"): one line per kind with jobs, kinds below
// TRC_K_SERIAL; threads 0 .. pool size - 1.
// ----------------------------------------------------------------------------
        .type trc_kinds, %function
trc_kinds:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0                         // per-thread base
        mov     x20, x1                         // wall[16], jobs[16]
        mov     x21, x2
        bl      tp_get_nthreads
        cmp     x0, #TRC_MAXT
        mov     x9, #TRC_MAXT
        csel    x22, x0, x9, ls                 // threads
        mov     x23, #0                         // kind
1:
        add     x9, x20, #(TRC_KINDS * 8)
        ldr     x9, [x9, x23, lsl #3]
        cbz     x9, 8f                          // no job of this kind
        ADDR    x0, s_head
        bl      tb_s
        ADDR    x0, s_chunk
        bl      tb_s
        cbz     x21, 2f
        ADDR    x0, s_allw
        bl      tb_s
        b       3f
2:
        ADDR    x9, trc_tot
        ldr     x0, [x9, #TT_CHUNKS]
        sub     x0, x0, #1                      // trc_chunk_end counted it already
        bl      tb_u
3:
        mov     w0, #' '
        bl      tb_c
        ADDR    x9, trc_knames
        ldr     x0, [x9, x23, lsl #3]
        bl      tb_s
        ADDR    x0, s_jobs
        bl      tb_s
        add     x9, x20, #(TRC_KINDS * 8)
        ldr     x0, [x9, x23, lsl #3]
        bl      tb_u
        ADDR    x0, s_wall
        bl      tb_s
        ldr     x0, [x20, x23, lsl #3]
        bl      trc_us
        mov     x24, x0                         // wall us
        bl      tb_u
        // busy_us=, wait_us=, rows= lists over the threads
        mov     x25, #0                         // list
4:
        ADDR    x9, trc_lnames
        ldr     x0, [x9, x25, lsl #3]
        bl      tb_s
        mov     x26, #0                         // tid
5:
        cbz     x26, 6f
        mov     w0, #','
        bl      tb_c
6:
        add     x9, x19, x26, lsl #TRC_THR_SHIFT
        add     x9, x9, x23, lsl #3
        cmp     x25, #2
        b.eq    61f
        ldr     x0, [x9]
        bl      trc_us
        cmp     x25, #1
        b.ne    62f
        subs    x0, x24, x0                     // wait = wall - busy (>= 0)
        csel    x0, x0, xzr, hs
        b       62f
61:
        ldr     x0, [x9, #TRC_ROWS]
62:
        bl      tb_u
        add     x26, x26, #1
        cmp     x26, x22
        b.lo    5b
        add     x25, x25, #1
        cmp     x25, #3
        b.lo    4b
        bl      tb_nl
8:
        add     x23, x23, #1
        cmp     x23, #TRC_K_SERIAL
        b.lo    1b
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size trc_kinds, . - trc_kinds

        .section .rodata
        .balign 8
trc_knames:                                     // by TRC_K_* (constants.inc)
        .quad   kn_qkv, kn_o, kn_gu, kn_down, kn_lm, kn_attn
        .quad   kn_ph0, kn_ph1, kn_ph2, kn_ph3, kn_ph4, kn_ph5, kn_ph6, kn_dn
trc_lnames:
        .quad   s_busy, s_waitl, s_rows
kn_qkv:  .asciz "qkv"
kn_o:    .asciz "o"
kn_gu:   .asciz "gateup"
kn_down: .asciz "down"
kn_lm:   .asciz "lm"
kn_attn: .asciz "attn"
kn_ph0:  .asciz "ph_in"
kn_ph1:  .asciz "ph_qk"
kn_ph2:  .asciz "ph_ao"
kn_ph3:  .asciz "ph_post"
kn_ph4:  .asciz "ph_silu"
kn_ph5:  .asciz "ph_res_in"
kn_ph6:  .asciz "ph_res_fin"
kn_dn:   .asciz "dn"
s_head:  .asciz "[trace] "
s_midr:  .asciz "midr="
s_unread: .asciz "unreadable"
s_i8mm:  .asciz " i8mm="
s_kernel: .asciz " kernel="
s_dash:  .asciz "-"
s_threads: .asciz " threads="
s_hz:    .asciz " tick_hz="
s_pairs: .asciz " phase_pairs="
s_pfmm:  .asciz " prompt_matmul="
s_hp:    .asciz " weights_thp="
s_off:   .asciz "off"
s_plain: .asciz "plain"
s_batched: .asciz "batched"
s_chunk: .asciz "chunk="
s_all:   .asciz "chunk=all chunks="
s_allw:  .asciz "all"
s_tokens: .asciz " tokens="
s_pos:   .asciz " pos="
s_n:     .asciz " n="
s_wall:  .asciz " wall_us="
s_serial: .asciz " serial_us="
s_jobs:  .asciz " jobs="
s_busy:  .asciz " busy_us="
s_waitl: .asciz " wait_us="
s_rows:  .asciz " rows="
s_midr_path:
        .asciz  "/sys/devices/system/cpu/cpu0/regs/identification/midr_el1"

        .data
        .balign 128
trc_kind:                                       // main writes, workers read in a job
        .quad   TRC_K_NONE                      // +0 kind of the running job
        .quad   0                               // +8 its start (main)
        .balign 128
trc_pairs: .quad 0                              // --trace-phase-pairs

        .bss
        .balign 256
trc_thr:   .skip TRC_MAXT << TRC_THR_SHIFT     // per chunk: per tid busy[16], rows[16]
trc_tthr:  .skip TRC_MAXT << TRC_THR_SHIFT     // totals
        .balign 128
trc_wall:  .skip TRC_KINDS * 2 * 8              // per chunk: wall[16], jobs[16] (main)
trc_twall: .skip TRC_KINDS * 2 * 8              // totals
trc_tot:   .skip 24
trc_cstart: .skip 8
trc_hz:    .skip 8
trc_bp:    .skip 8
trc_dig:   .skip 24
        .balign 64
trc_buf:   .skip TRC_BUF_SZ

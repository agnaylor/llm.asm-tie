// ============================================================================
// jgram_test.s -- the grammar code (jgram.s) on its own, driven over
// stdin / stdout by scripts/test_jgram.py. Requests: u8 op, u32 length,
// payload; every request but 'Q' gets an answer: u32 length, payload.
//   V  vocabulary: u32 n, sample_n, eos1, eos2, 4 excluded ids, then n x
//      {u16 length, bytes}                        -> u32 status
//   C  u32 kind, schema text                      -> u32 status, message
//   F  bytes                                      -> u32 accepted, done, can end
//   R  back to the start                          -> (nothing)
//   M  the mask                                   -> u32 can end, the bits
//   K  u32 id: jg_check                           -> u32
//   A  u32 id: jg_accept                          -> u32
//   T  u32 n: the mask n times                    -> u64 nanoseconds
//   Q  exit
// ============================================================================

        .arch   armv8-a
        .text
        .global _start

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

        .equ    RX_MAX,         8388608

// read_n(x0 = buffer, x1 = bytes): all of them, or exit 0 at EOF
read_n:
        mov     x9, x0
        mov     x10, x1
1:      cbz     x10, 3f
        mov     x0, #0
        mov     x1, x9
        mov     x2, x10
        mov     x8, #63                         // read
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x9, x9, x0
        sub     x10, x10, x0
        b       1b
2:      mov     x0, #0
        mov     x8, #93                         // exit
        svc     #0
3:      ret

// write_n(x0 = buffer, x1 = bytes)
write_n:
        mov     x9, x0
        mov     x10, x1
1:      cbz     x10, 2f
        mov     x0, #1
        mov     x1, x9
        mov     x2, x10
        mov     x8, #64                         // write
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x9, x9, x0
        sub     x10, x10, x0
        b       1b
2:      ret

// reply(x0 = payload, x1 = length)
reply:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        ADDR    x9, hdr
        str     w1, [x9]
        mov     x0, x9
        mov     x1, #4
        bl      write_n
        ldp     x0, x1, [sp, #16]
        bl      write_n
        ldp     x29, x30, [sp], #32
        ret

_start:
        bl      jg_new
        ADDR    x9, arena
        str     x0, [x9]
.Lloop:
        ADDR    x0, hdr
        mov     x1, #5
        bl      read_n
        ADDR    x9, hdr
        ldrb    w19, [x9]                       // op
        ldur    w20, [x9, #1]                   // length
        ADDR    x0, rx
        mov     x1, x20
        bl      read_n
        ADDR    x21, rx
        ADDR    x9, arena
        ldr     x22, [x9]
        cmp     w19, #'Q'
        b.eq    .Lquit
        cmp     w19, #'V'
        b.eq    .Lvocab
        cmp     w19, #'C'
        b.eq    .Lcompile
        cmp     w19, #'F'
        b.eq    .Lfeed
        cmp     w19, #'R'
        b.eq    .Lreset
        cmp     w19, #'M'
        b.eq    .Lmask
        cmp     w19, #'K'
        b.eq    .Lcheck
        cmp     w19, #'A'
        b.eq    .Laccept
        cmp     w19, #'T'
        b.eq    .Ltime
        b       .Lquit

.Lvocab:
        ldr     w23, [x21]                      // n
        ADDR    x24, jv
        ADDR    x9, offs
        str     x9, [x24, #0]
        ADDR    x9, bytes
        str     x9, [x24, #8]
        str     x23, [x24, #16]
        ldr     w9, [x21, #4]
        str     x9, [x24, #24]
        ldr     w9, [x21, #8]
        str     x9, [x24, #32]
        ldr     w9, [x21, #12]
        str     x9, [x24, #40]
        mov     x10, #0
1:      add     x11, x21, #16
        ldr     w9, [x11, x10, lsl #2]
        add     x11, x24, #48
        str     x9, [x11, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #4
        b.lo    1b
        add     x9, x21, #32                    // tokens
        ADDR    x10, offs
        ADDR    x11, bytes
        mov     x12, #0                         // bytes so far
        mov     x13, #0                         // id
2:      cmp     x13, x23
        b.hs    4f
        str     w12, [x10, x13, lsl #2]
        ldrh    w14, [x9], #2
3:      cbz     w14, 31f
        ldrb    w15, [x9], #1
        strb    w15, [x11, x12]
        add     x12, x12, #1
        sub     w14, w14, #1
        b       3b
31:     add     x13, x13, #1
        b       2b
4:      str     w12, [x10, x13, lsl #2]
        mov     x0, x24
        bl      jg_vocab
        ADDR    x9, out
        str     w0, [x9]
        mov     x0, x9
        mov     x1, #4
        bl      reply
        b       .Lloop

.Lcompile:
        mov     x0, x22
        ldr     w1, [x21]
        add     x2, x21, #4
        sub     x3, x20, #4
        bl      jg_compile
        ADDR    x9, out
        mov     w10, #0
        cbz     x0, 2f
        mov     w10, #1
2:      str     w10, [x9]
        mov     x11, #4
        cbz     w10, 3f
        add     x12, x22, #1536                 // JG_ERR
1:      ldrb    w13, [x12], #1
        cbz     w13, 3f
        strb    w13, [x9, x11]
        add     x11, x11, #1
        b       1b
3:      mov     x0, x9
        mov     x1, x11
        bl      reply
        b       .Lloop

.Lfeed:
        mov     x0, x22
        mov     x1, x21
        mov     x2, x20
        bl      jg_feed_bytes
        ADDR    x23, out
        str     w0, [x23]
        ldr     w9, [x22, #8]                   // H_DONE
        str     w9, [x23, #4]
        mov     x0, x22
        bl      jg_can_finish
        str     w0, [x23, #8]
        mov     x0, x23
        mov     x1, #12
        bl      reply
        b       .Lloop

.Lreset:
        mov     x0, x22
        bl      jg_reset
        ADDR    x0, out
        mov     x1, #0
        bl      reply
        b       .Lloop

.Lmask:
        mov     x0, x22
        ADDR    x1, out
        add     x1, x1, #8
        bl      jg_mask
        ADDR    x9, out
        str     w0, [x9, #4]
        ADDR    x10, jv
        ldr     x10, [x10, #16]
        add     x10, x10, #63
        lsr     x10, x10, #6
        lsl     x10, x10, #3
        add     x1, x10, #4
        add     x0, x9, #4
        bl      reply
        b       .Lloop

.Ltime:
        ldr     w23, [x21]
        bl      now_ns
        mov     x24, x0
1:      cbz     w23, 2f
        mov     x0, x22
        ADDR    x1, out
        add     x1, x1, #8
        bl      jg_mask
        sub     w23, w23, #1
        b       1b
2:      bl      now_ns
        sub     x0, x0, x24
        ADDR    x9, out
        str     x0, [x9]
        mov     x0, x9
        mov     x1, #8
        bl      reply
        b       .Lloop

// now_ns() -> x0: CLOCK_MONOTONIC in nanoseconds
now_ns:
        sub     sp, sp, #16
        mov     x0, #1
        mov     x1, sp
        mov     x8, #113                        // clock_gettime
        svc     #0
        ldp     x0, x1, [sp]
        ldr     x9, =1000000000
        madd    x0, x0, x9, x1
        add     sp, sp, #16
        ret
        .ltorg

.Lcheck:
        mov     x0, x22
        ldr     w1, [x21]
        bl      jg_check
        b       .Lone
.Laccept:
        mov     x0, x22
        ldr     w1, [x21]
        bl      jg_accept
.Lone:
        ADDR    x9, out
        str     w0, [x9]
        mov     x0, x9
        mov     x1, #4
        bl      reply
        b       .Lloop

.Lquit:
        mov     x0, #0
        mov     x8, #93
        svc     #0

        .bss
        .balign 16
hdr:    .skip   16
arena:  .skip   8
jv:     .skip   80
        .balign 16
out:    .skip   65536
rx:     .skip   RX_MAX
offs:   .skip   2097152
bytes:  .skip   8388608

// ============================================================================
// kt_q4kq.s -- driver for q4kb_quant / q4kq_range (q4kb_test.py --bin kt_q4kq).
// stdin: u64 K, u64 M, u64 B, M rows of a Q4_K matrix in the file layout
// (K/2 code bytes, K/256 headers of 16 bytes), B x K f32 activations.
// stdout: B x M f32, vector after vector (q4kb_range on the q4il copy).
// Linked with the run-time selection build's matmul.o (q4_repack_rows_k,
// q4kb_*). Exit 0, or 1 on a short input.
// ============================================================================
        .arch   armv8.2-a
        .include "constants.inc"
        .equ    KT_IN_MAX, 8 << 20

        .text
        .global _start
_start:
        adrp    x19, kt_in
        add     x19, x19, :lo12:kt_in
        mov     x20, #0                         // bytes read
1:
        mov     x0, #0
        add     x1, x19, x20
        mov     x2, #KT_IN_MAX
        sub     x2, x2, x20
        mov     x8, #SYS_read
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x20, x20, x0
        b       1b
2:
        cmp     x20, #24
        b.lo    90f
        ldp     x21, x22, [x19]                 // K, M
        ldr     x23, [x19, #16]                 // B
        add     x24, x19, #24                   // W
        lsr     x9, x21, #1
        add     x9, x9, x21, lsr #4             // row stride
        mul     x9, x9, x22
        add     x25, x24, x9                    // X
        // q4il copy of the matrix
        mov     x0, x24
        mov     x1, #0
        mov     x2, x22
        mov     x3, x21
        adrp    x4, kt_copy
        add     x4, x4, :lo12:kt_copy
        mov     x5, #0
        bl      q4_repack_rows_k
        // inputs
        mov     x26, #0
3:
        cmp     x26, x23
        b.hs    4f
        mul     x0, x26, x21
        add     x0, x25, x0, lsl #2
        mov     x1, x21
        mov     x2, x26
        mov     x3, x23
        bl      q4kb_quant
        add     x26, x26, #1
        b       3b
4:
        adrp    x9, q8b_n
        str     x23, [x9, :lo12:q8b_n]
        adrp    x10, q8b_out
        add     x10, x10, :lo12:q8b_out
        adrp    x11, kt_out
        add     x11, x11, :lo12:kt_out
        mov     x26, #0
5:
        cmp     x26, x23
        b.hs    6f
        mul     x12, x26, x22
        add     x12, x11, x12, lsl #2
        str     x12, [x10, x26, lsl #3]
        add     x26, x26, #1
        b       5b
6:
        adrp    x0, kt_copy
        add     x0, x0, :lo12:kt_copy
        mov     x3, x21
        mov     x4, #0
        mov     x5, x22
        bl      q4kq_range
        mov     x0, #1
        adrp    x1, kt_out
        add     x1, x1, :lo12:kt_out
        mul     x2, x22, x23
        lsl     x2, x2, #2
        mov     x8, #SYS_write
        svc     #0
        mov     x0, #0
        mov     x8, #SYS_exit
        svc     #0
90:
        mov     x0, #1
        mov     x8, #SYS_exit
        svc     #0

        .bss
        .balign 64
kt_in:   .skip  KT_IN_MAX
kt_copy: .skip  4 << 20
kt_out:  .skip  1 << 20

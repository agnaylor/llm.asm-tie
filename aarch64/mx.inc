// ============================================================================
// mx.inc -- MXFP4 weights (GGUF type 39, gpt-oss's experts), included by
// matmul.s in every build. Weight type 5 (matmul_set_wq4).
//
// Row layout (gguf.s gg_mx_rows: the file's blocks, codes and scale bytes
// apart), K values per row, K % 32 == 0:
//   [K/32 blocks of 16 code bytes][K/32 E8M0 scale bytes], stride K/2 + K/32.
//   Block b's byte j holds weight 32b+j in its low nibble and 32b+16+j in its
//   high nibble (the GGUF block's order). w = v(code) * d, with v the doubled
//   E2M1 values {0, 1, 2, 3, 4, 6, 8, 12, -0, -1, .., -12} and d = 2^(e - 128)
//   for the scale byte e (llama.cpp's GGML_E8M0_TO_FP32_HALF: the float32
//   with bits (e - 1) << 23, or 0x00200000 << e for e < 2), exact in float32
//   for every e.
//
// Arithmetic: the exact one of the Q8_0 kernels (A5, docs/VERIFICATION.md):
// per block the exact int total T_b = sum v(code) * xq; per 128-weight group
// F.lane[b % 4] += float(T_b) * fl(d_b * xs_b) (fused), tail blocks into t
// (fused, in order); row = ((F0 + F1) + (F2 + F3)) + t. One kernel for every
// build and mode, the same bytes on both engines (shared/mx.inc).
//
// mxf4_range (x0 W, x2 out, x3 K, x4 r0, x5 r1) on q8_xq / q8_xs, and
// mxf4_range_x with x7 = codes, x8 = scales of the vector (q8b_plain). Leaf;
// clobbers x0-x17, v0-v7, v16-v29 (v30, v31 untouched: the ARMv8.0 build's
// Q8DOT scratch).
// ============================================================================
        .equ    MXB_TILE, 16                    // mxf4_batch: rows per tile, the widest row
        .equ    MXB_MAXK, 4096
        .type mxf4_dispatch, %function
mxf4_dispatch:
        .if     Q8B_PLAIN
        adrp    x17, q8b_n
        ldr     x17, [x17, :lo12:q8b_n]
        cbz     x17, mxf4_range
        mov     x9, #MXB_MAXK
        cmp     x3, x9
        b.ls    mxf4_batch
        adr     x1, mxf4_range_x                // (wider rows: the one-vector kernel per tile)
        b       q8b_plain
        .endif
        .size mxf4_dispatch, . - mxf4_dispatch

        .if     Q8B_PLAIN
// ----------------------------------------------------------------------------
// mxf4_batch (x0 W, x3 K <= MXB_MAXK, x4 r0, x5 r1): a prompt chunk's rows
// [r0, r1) for every vector s < q8b_n (q8b_px / q8b_ps, out q8b_out[s]).
// Tiles of MXB_TILE rows: each row's codes are looked up once into int8
// values and its scale bytes decoded once into float32 (on the stack), then
// every vector runs the A5 steps on them: the integer totals, d * xs and the
// fused multiply-adds of mxf4_range, in its order, so each output is the
// bytes of mxf4_range on that vector alone. Clobbers x0-x17, v0-v7, v16-v29.
// ----------------------------------------------------------------------------
        .type mxf4_batch, %function
mxf4_batch:
        cmp     x4, x5
        b.hs    9f
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x20, x0                         // W
        mov     x21, x3                         // K
        mov     x22, x4                         // tile start
        mov     x23, x5                         // r1
        lsr     x24, x3, #1
        add     x24, x24, x3, lsr #5            // row stride K/2 + K/32
        adrp    x25, q8b_n
        ldr     x25, [x25, :lo12:q8b_n]         // B
        add     x26, x3, x3, lsr #3             // a decoded row: K int8, K/32 floats
        lsl     x9, x26, #4                     // MXB_TILE rows
        sub     x19, sp, x9
        and     x19, x19, #~63
        mov     sp, x19                         // the tile buffer
        adrp    x9, mxf4_kv
        ldr     q29, [x9, :lo12:mxf4_kv]
        movi    v28.16b, #0x0F
1:
        add     x27, x22, #MXB_TILE             // tile end
        cmp     x27, x23
        csel    x27, x23, x27, hi
        // decode rows [x22, x27) into the buffer
        madd    x10, x22, x24, x20              // the tile's first row
        mov     x11, x19
        mov     x28, x22
2:
        mov     x12, x10                        // codes
        add     x15, x10, x21, lsr #1           // scale bytes
        mov     x13, x11                        // int8 values
        add     x14, x11, x21                   // floats d
        lsr     x16, x21, #5                    // blocks
3:
        ldr     q0, [x12], #16
        and     v1.16b, v0.16b, v28.16b
        ushr    v2.16b, v0.16b, #4
        tbl     v1.16b, {v29.16b}, v1.16b
        tbl     v2.16b, {v29.16b}, v2.16b
        stp     q1, q2, [x13], #32
        ldrb    w0, [x15], #1                   // e -> d, as mxf4_range's tail
        lsl     w1, w0, #23
        sub     w1, w1, #0x800, lsl #12         // (e - 1) << 23
        mov     w2, #0x200000
        lsl     w2, w2, w0                      // 0x00200000 << e
        cmp     w0, #2
        csel    w1, w1, w2, hs
        str     w1, [x14], #4
        subs    x16, x16, #1
        b.ne    3b
        add     x10, x10, x24
        add     x11, x11, x26
        add     x28, x28, #1
        cmp     x28, x27
        b.lo    2b
        // every vector over the tile's rows
        mov     x28, #0                         // s
4:
        adrp    x7, q8b_px
        add     x7, x7, :lo12:q8b_px
        madd    x7, x28, x21, x7                // the vector's codes
        adrp    x8, q8b_ps
        add     x8, x8, :lo12:q8b_ps
        lsr     x9, x21, #3
        madd    x8, x28, x9, x8                 // its scales
        adrp    x9, q8b_out
        add     x9, x9, :lo12:q8b_out
        ldr     x2, [x9, x28, lsl #3]
        add     x2, x2, x22, lsl #2             // out row x22
        mov     x11, x19                        // decoded row
        sub     x6, x27, x22                    // rows
        and     x9, x21, #~127                  // weights in whole groups
        movz    w16, #0x7FC0, lsl #16
        movz    w17, #0xFFC0, lsl #16
5:
        movi    v16.2d, #0                      // F
        movi    v17.2d, #0                      // t
        mov     x12, x11                        // int8 values
        add     x14, x11, x21                   // floats d
        mov     x13, x7
        mov     x15, x8
        mov     x10, #0
        cbz     x9, 7f
6:
        ldp     q0, q1, [x12], #32
        ldp     q2, q3, [x12], #32
        ldp     q4, q5, [x12], #32
        ldp     q6, q7, [x12], #32
        ldp     q18, q19, [x13], #32
        ldp     q24, q25, [x13], #32
        ldp     q26, q27, [x13], #32
        ldp     q28, q29, [x13], #32
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        Q8DOT   v20, v0, v18
        Q8DOT   v20, v1, v19
        Q8DOT   v21, v2, v24
        Q8DOT   v21, v3, v25
        Q8DOT   v22, v4, v26
        Q8DOT   v22, v5, v27
        Q8DOT   v23, v6, v28
        Q8DOT   v23, v7, v29
        addp    v20.4s, v20.4s, v21.4s
        addp    v22.4s, v22.4s, v23.4s
        addp    v20.4s, v20.4s, v22.4s          // [T0 T1 T2 T3]
        scvtf   v20.4s, v20.4s
        ldr     q24, [x14], #16                 // 4 d
        ldr     q25, [x15], #16                 // 4 xs
        fmul    v24.4s, v24.4s, v25.4s
        fmla    v16.4s, v20.4s, v24.4s
        add     x10, x10, #128
        cmp     x10, x9
        b.lo    6b
7:
        cmp     x10, x21                        // tail blocks into t
        b.hs    8f
        ldp     q0, q1, [x12], #32
        ldp     q18, q19, [x13], #32
        movi    v20.4s, #0
        Q8DOT   v20, v0, v18
        Q8DOT   v20, v1, v19
        addv    s20, v20.4s
        scvtf   s20, s20
        ldr     s24, [x14], #4
        ldr     s25, [x15], #4
        fmul    s24, s24, s25
        fmadd   s17, s20, s24, s17
        add     x10, x10, #32
        b       7b
8:
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        fadd    s16, s16, s17
        fmov    w12, s16
        cmp     w12, w16
        csel    w12, w17, w12, eq
        str     w12, [x2], #4
        add     x11, x11, x26
        subs    x6, x6, #1
        b.ne    5b
        add     x28, x28, #1
        cmp     x28, x25
        b.lo    4b
        adrp    x9, mxf4_kv                     // (v28 / v29 for the next tile's lookups)
        ldr     q29, [x9, :lo12:mxf4_kv]
        movi    v28.16b, #0x0F
        mov     x22, x27
        cmp     x22, x23
        b.lo    1b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
9:
        ret
        .size mxf4_batch, . - mxf4_batch
        .endif

// one block's codes v<c> against the activations at [x13, #off] -> int lanes in acc
.macro  MXBLK c, off, acc
        ldp     q4, q5, [x13, #\off]
        and     v18.16b, v\c\().16b, v28.16b
        ushr    v19.16b, v\c\().16b, #4
        tbl     v18.16b, {v29.16b}, v18.16b
        tbl     v19.16b, {v29.16b}, v19.16b
        movi    \acc\().4s, #0
        Q8DOT   \acc, v18, v4
        Q8DOT   \acc, v19, v5
.endm

        .type mxf4_range, %function
mxf4_range:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
mxf4_range_x:
        subs    x6, x5, x4                      // rows
        b.le    9f
        add     x2, x2, x4, lsl #2
        lsr     x5, x3, #1                      // code bytes of a row
        add     x5, x5, x3, lsr #5              // row stride K/2 + K/32
        madd    x11, x4, x5, x0                 // row r0
        and     x9, x3, #~127                   // weights in whole groups
        adrp    x16, mxf4_kv
        ldr     q29, [x16, :lo12:mxf4_kv]       // the 16 doubled E2M1 values
        movi    v28.16b, #0x0F
        movi    v26.4s, #0x20, lsl #16          // 0x00200000: 2^-128
        movi    v27.4s, #0x80, lsl #16          // 0x00800000: 1 << 23
        movz    w16, #0x7FC0, lsl #16           // A64 default NaN
        movz    w17, #0xFFC0, lsl #16           // x86 default NaN
1:
        add     x15, x11, x3, lsr #1            // the row's scale bytes
        movi    v16.2d, #0                      // F
        movi    v17.2d, #0                      // t
        mov     x12, x11                        // codes
        mov     x13, x7                         // activations
        mov     x4, #0                          // block
        mov     x10, #0                         // weights done
        cbz     x9, 3f
2:
        prfm    pldl1keep, [x12, #256]
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x12], #64
        MXBLK   0, 0, v20
        MXBLK   1, 32, v21
        MXBLK   2, 64, v22
        MXBLK   3, 96, v23
        add     x13, x13, #128
        addp    v20.4s, v20.4s, v21.4s
        addp    v22.4s, v22.4s, v23.4s
        addp    v20.4s, v20.4s, v22.4s          // [T0 T1 T2 T3]
        scvtf   v20.4s, v20.4s
        ldr     s24, [x15, x4]                  // 4 scale bytes e
        uxtl    v24.8h, v24.8b
        uxtl    v24.4s, v24.4h
        shl     v25.4s, v24.4s, #23
        movi    v19.4s, #0x01, lsl #24          // 2 << 23
        cmhs    v18.4s, v25.4s, v19.4s          // e >= 2
        sub     v25.4s, v25.4s, v27.4s          // (e - 1) << 23
        ushl    v24.4s, v26.4s, v24.4s          // 0x00200000 << e
        bif     v25.16b, v24.16b, v18.16b       // d
        add     x14, x8, x4, lsl #2
        ldr     q24, [x14]                      // 4 xs
        fmul    v24.4s, v25.4s, v24.4s
        fmla    v16.4s, v20.4s, v24.4s
        add     x4, x4, #4
        add     x10, x10, #128
        cmp     x10, x9
        b.lo    2b
3:
        cmp     x10, x3
        b.hs    4f
        ldr     q0, [x12], #16
        MXBLK   0, 0, v20
        add     x13, x13, #32
        addv    s20, v20.4s
        scvtf   s20, s20
        ldrb    w14, [x15, x4]                  // e
        lsl     w0, w14, #23
        sub     w0, w0, #0x800, lsl #12         // (e - 1) << 23
        mov     w1, #0x200000
        lsl     w1, w1, w14                     // 0x00200000 << e
        cmp     w14, #2
        csel    w0, w0, w1, hs
        fmov    s24, w0
        ldr     s25, [x8, x4, lsl #2]
        fmul    s24, s24, s25
        fmadd   s17, s20, s24, s17
        add     x4, x4, #1
        add     x10, x10, #32
        b       3b
4:
        faddp   v16.4s, v16.4s, v16.4s          // F0+F1, F2+F3
        faddp   s16, v16.2s                     // (F0+F1)+(F2+F3)
        fadd    s16, s16, s17                   // + t
        fmov    w12, s16
        cmp     w12, w16
        csel    w12, w17, w12, eq
        str     w12, [x2], #4
        add     x11, x11, x5
        subs    x6, x6, #1
        b.ne    1b
9:
        ret
        .size mxf4_range, . - mxf4_range

        .section .rodata
        .balign 16
mxf4_kv:
        .byte   0, 1, 2, 3, 4, 6, 8, 12, 0, 0xFF, 0xFE, 0xFD, 0xFC, 0xFA, 0xF8, 0xF4
        .text

// ============================================================================
// q4kq8.inc -- q4kq_range's arithmetic (q4kp.inc: per-256 activations, the
// fast prompt-chunk arithmetic for Q4_K) on the q4il copy, with sdot, 8
// vectors per load of the weights (run-time selection build; included by
// matmul.s after q4kp.inc).
//
// q4kq_range takes a pair of vectors per pass, each code vector meeting
// replicated 8-byte activation groups (two rows per vector, addp after).
// Here the 4 rows sit in the lanes (q4il's sdot by element): a 16-byte
// activation load of q4kb_px holds 8 columns of both vectors of a pair, so
// .4b[0..1] serve t0 and .4b[2..3] t1, and 4 pairs share every code vector
// load and nibble split. Per (row, vector) and super-block the integer sums
// sum_j sc_j * T_j and sum_j m_j * S_j are exact (any order), then the float
// steps are q4kq_range's: fmla(F, float(acc), fl(d * xs)), fmls(F,
// float(min), fl(dmin * xs)). Same bytes as q4kq / q4kb / q4kp / x86 q4kf.
// The min sums are made before a super-block's codes (kept on the stack).
// Fewer than 4 pairs left: the others repeat pair P (not stored).
// q4kq8_range(x0 copy base (group 0), x3 K, x4 r0, x5 r1), r0 < r1, for the
// q8b_n vectors of q4kb_quant. Saves x19-x28, d8-d15.
// The scales of a tile are decoded once for all its batches into a table on
// the stack (sc_j and m_j widened, d and dmin as floats: 288 B per group and
// super-block).
// ============================================================================

        .equ    Q4KQ8_TG, 4                     // groups of 4 rows per tile
        .equ    Q4KQ8_PTR, 176                  // frame: px / ps / pb pointers of the 4 pairs
        .equ    Q4KQ8_SCR, 288                  // frame: 8 x 16 B (min sums, then rows)
        .equ    Q4KQ8_FRAME, Q4KQ8_SCR + 128

        .type q4kq8_range, %function
q4kq8_range:
        lsr     x9, x3, #8
        mov     x10, #288
        mul     x10, x9, x10                    // table bytes per group
        lsl     x12, x10, #2                    // Q4KQ8_TG groups
        add     x12, x12, #32                   // + header
        sub     sp, sp, x12
        sub     sp, sp, #Q4KQ8_FRAME
        stp     x29, x30, [sp]
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8, d9, [sp, #96]
        stp     d10, d11, [sp, #112]
        stp     d12, d13, [sp, #128]
        stp     d14, d15, [sp, #144]
        add     x9, sp, #Q4KQ8_FRAME
        str     x12, [x9]                       // bytes
        add     x11, x9, #32
        stp     x10, x11, [x9, #16]             // per group, base
        mov     x19, x0                         // copy base
        mov     x20, x3                         // K
        mov     x21, x4                         // r0
        mov     x22, x5                         // r1
        adrp    x23, q8b_n
        ldr     x23, [x23, :lo12:q8b_n]         // B
        add     x9, x23, #1
        lsr     x9, x9, #1
        str     x9, [sp, #168]                  // pairs
        add     x24, x3, x3, lsl #2
        add     x24, x24, x3, lsl #5
        lsr     x24, x24, #4                    // group stride = K/256 * 592
        lsr     x28, x4, #2                     // tile's first group
        add     x26, x5, #3
        lsr     x26, x26, #2                    // g_end
10:
        add     x9, x28, #Q4KQ8_TG
        cmp     x9, x26
        csel    x9, x26, x9, hi
        str     x9, [sp, #160]                  // tile end
        mov     x27, #0                         // first pair of the batch
        // the scales of the tile, once for all its batches: groups x28 .. tile end
        add     x10, sp, #Q4KQ8_FRAME
        ldr     x10, [x10, #24]
        ldr     x9, [sp, #160]
        mov     x11, x28
20:
        madd    x12, x11, x24, x19
        mov     x13, x20
21:
        ldr     q0, [x12]                       // fp16 d rows 0..3, dmin rows 0..3
        fcvtl   v1.4s, v0.4h
        fcvtl2  v2.4s, v0.8h
        stp     q1, q2, [x10, #256]
        ldr     q0, [x12, #144]
        uxtl    v1.8h, v0.8b                    // sc of sub-blocks 0, 1
        uxtl2   v2.8h, v0.16b                   // m
        uxtl    v3.4s, v1.4h
        uxtl2   v4.4s, v1.8h
        stp     q3, q4, [x10, #0]
        uxtl    v3.4s, v2.4h
        uxtl2   v4.4s, v2.8h
        stp     q3, q4, [x10, #128]
        ldr     q0, [x12, #288]
        uxtl    v1.8h, v0.8b                    // sc of sub-blocks 2, 3
        uxtl2   v2.8h, v0.16b                   // m
        uxtl    v3.4s, v1.4h
        uxtl2   v4.4s, v1.8h
        stp     q3, q4, [x10, #32]
        uxtl    v3.4s, v2.4h
        uxtl2   v4.4s, v2.8h
        stp     q3, q4, [x10, #160]
        ldr     q0, [x12, #432]
        uxtl    v1.8h, v0.8b                    // sc of sub-blocks 4, 5
        uxtl2   v2.8h, v0.16b                   // m
        uxtl    v3.4s, v1.4h
        uxtl2   v4.4s, v1.8h
        stp     q3, q4, [x10, #64]
        uxtl    v3.4s, v2.4h
        uxtl2   v4.4s, v2.8h
        stp     q3, q4, [x10, #192]
        ldr     q0, [x12, #576]
        uxtl    v1.8h, v0.8b                    // sc of sub-blocks 6, 7
        uxtl2   v2.8h, v0.16b                   // m
        uxtl    v3.4s, v1.4h
        uxtl2   v4.4s, v1.8h
        stp     q3, q4, [x10, #96]
        uxtl    v3.4s, v2.4h
        uxtl2   v4.4s, v2.8h
        stp     q3, q4, [x10, #224]
        add     x10, x10, #288
        add     x12, x12, #592
        subs    x13, x13, #256
        b.hi    21b
        add     x11, x11, #1
        cmp     x11, x9
        b.lo    20b
11:
        adrp    x0, q4kb_px
        add     x0, x0, :lo12:q4kb_px
        adrp    x1, q4kb_ps
        add     x1, x1, :lo12:q4kb_ps
        adrp    x2, q4kb_pb
        add     x2, x2, :lo12:q4kb_pb
        lsl     x3, x20, #1                     // pair code stride = 2K
        lsr     x13, x20, #4                    // pair scale stride = K/16
        lsr     x14, x20, #1                    // pair sum stride = K/2
        ldr     x15, [sp, #168]
        add     x4, sp, #Q4KQ8_PTR
        mov     x5, #0
12:
        add     x6, x27, x5
        cmp     x6, x15
        csel    x6, x27, x6, hs
        madd    x7, x6, x3, x0
        str     x7, [x4, x5, lsl #3]
        madd    x7, x6, x13, x1
        add     x8, x4, #32
        str     x7, [x8, x5, lsl #3]
        madd    x7, x6, x14, x2
        add     x8, x4, #64
        str     x7, [x8, x5, lsl #3]
        add     x5, x5, #1
        cmp     x5, #4
        b.lo    12b
        mov     x25, x28                        // group
13:
        add     x12, sp, #Q4KQ8_FRAME
        ldp     x30, x12, [x12, #16]
        sub     x17, x25, x28
        madd    x30, x17, x30, x12              // the table of the group
        add     x12, sp, #Q4KQ8_PTR
        ldp     x0, x1, [x12]
        ldp     x2, x3, [x12, #16]
        ldp     x4, x5, [x12, #32]
        ldp     x6, x7, [x12, #48]
        ldp     x8, x9, [x12, #64]
        ldp     x10, x11, [x12, #80]
        madd    x16, x25, x24, x19
        mov     x17, x20
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
1:
        movi    v8.4s, #0
        movi    v9.4s, #0
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        ldp     q0, q1, [x30, #128]               // m of sub-blocks 0, 1
        ldp     q4, q5, [x8, #0]
        mla     v8.4s, v0.4s, v4.s[0]
        mla     v9.4s, v0.4s, v4.s[1]
        mla     v8.4s, v1.4s, v5.s[0]
        mla     v9.4s, v1.4s, v5.s[1]
        ldp     q6, q7, [x9, #0]
        mla     v10.4s, v0.4s, v6.s[0]
        mla     v11.4s, v0.4s, v6.s[1]
        mla     v10.4s, v1.4s, v7.s[0]
        mla     v11.4s, v1.4s, v7.s[1]
        ldp     q4, q5, [x10, #0]
        mla     v12.4s, v0.4s, v4.s[0]
        mla     v13.4s, v0.4s, v4.s[1]
        mla     v12.4s, v1.4s, v5.s[0]
        mla     v13.4s, v1.4s, v5.s[1]
        ldp     q6, q7, [x11, #0]
        mla     v14.4s, v0.4s, v6.s[0]
        mla     v15.4s, v0.4s, v6.s[1]
        mla     v14.4s, v1.4s, v7.s[0]
        mla     v15.4s, v1.4s, v7.s[1]
        ldp     q0, q1, [x30, #160]               // m of sub-blocks 2, 3
        ldp     q4, q5, [x8, #32]
        mla     v8.4s, v0.4s, v4.s[0]
        mla     v9.4s, v0.4s, v4.s[1]
        mla     v8.4s, v1.4s, v5.s[0]
        mla     v9.4s, v1.4s, v5.s[1]
        ldp     q6, q7, [x9, #32]
        mla     v10.4s, v0.4s, v6.s[0]
        mla     v11.4s, v0.4s, v6.s[1]
        mla     v10.4s, v1.4s, v7.s[0]
        mla     v11.4s, v1.4s, v7.s[1]
        ldp     q4, q5, [x10, #32]
        mla     v12.4s, v0.4s, v4.s[0]
        mla     v13.4s, v0.4s, v4.s[1]
        mla     v12.4s, v1.4s, v5.s[0]
        mla     v13.4s, v1.4s, v5.s[1]
        ldp     q6, q7, [x11, #32]
        mla     v14.4s, v0.4s, v6.s[0]
        mla     v15.4s, v0.4s, v6.s[1]
        mla     v14.4s, v1.4s, v7.s[0]
        mla     v15.4s, v1.4s, v7.s[1]
        ldp     q0, q1, [x30, #192]               // m of sub-blocks 4, 5
        ldp     q4, q5, [x8, #64]
        mla     v8.4s, v0.4s, v4.s[0]
        mla     v9.4s, v0.4s, v4.s[1]
        mla     v8.4s, v1.4s, v5.s[0]
        mla     v9.4s, v1.4s, v5.s[1]
        ldp     q6, q7, [x9, #64]
        mla     v10.4s, v0.4s, v6.s[0]
        mla     v11.4s, v0.4s, v6.s[1]
        mla     v10.4s, v1.4s, v7.s[0]
        mla     v11.4s, v1.4s, v7.s[1]
        ldp     q4, q5, [x10, #64]
        mla     v12.4s, v0.4s, v4.s[0]
        mla     v13.4s, v0.4s, v4.s[1]
        mla     v12.4s, v1.4s, v5.s[0]
        mla     v13.4s, v1.4s, v5.s[1]
        ldp     q6, q7, [x11, #64]
        mla     v14.4s, v0.4s, v6.s[0]
        mla     v15.4s, v0.4s, v6.s[1]
        mla     v14.4s, v1.4s, v7.s[0]
        mla     v15.4s, v1.4s, v7.s[1]
        ldp     q0, q1, [x30, #224]               // m of sub-blocks 6, 7
        ldp     q4, q5, [x8, #96]
        mla     v8.4s, v0.4s, v4.s[0]
        mla     v9.4s, v0.4s, v4.s[1]
        mla     v8.4s, v1.4s, v5.s[0]
        mla     v9.4s, v1.4s, v5.s[1]
        ldp     q6, q7, [x9, #96]
        mla     v10.4s, v0.4s, v6.s[0]
        mla     v11.4s, v0.4s, v6.s[1]
        mla     v10.4s, v1.4s, v7.s[0]
        mla     v11.4s, v1.4s, v7.s[1]
        ldp     q4, q5, [x10, #96]
        mla     v12.4s, v0.4s, v4.s[0]
        mla     v13.4s, v0.4s, v4.s[1]
        mla     v12.4s, v1.4s, v5.s[0]
        mla     v13.4s, v1.4s, v5.s[1]
        ldp     q6, q7, [x11, #96]
        mla     v14.4s, v0.4s, v6.s[0]
        mla     v15.4s, v0.4s, v6.s[1]
        mla     v14.4s, v1.4s, v7.s[0]
        mla     v15.4s, v1.4s, v7.s[1]
        add     x12, sp, #Q4KQ8_SCR
        stp     q8, q9, [x12, #0]
        stp     q10, q11, [x12, #32]
        stp     q12, q13, [x12, #64]
        stp     q14, q15, [x12, #96]
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v2.16b, #0x0F
        movi    v8.4s, #0
        movi    v9.4s, #0
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        ldr     q4, [x0, #0]
        ldr     q5, [x1, #0]
        ldr     q6, [x2, #0]
        ldr     q7, [x3, #0]
        ldr     q0, [x16, #16]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #32]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #16]
        ldr     q5, [x1, #16]
        ldr     q6, [x2, #16]
        ldr     q7, [x3, #16]
        ldr     q0, [x16, #48]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #64]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #32]
        ldr     q5, [x1, #32]
        ldr     q6, [x2, #32]
        ldr     q7, [x3, #32]
        ldr     q0, [x16, #80]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #96]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #48]
        ldr     q5, [x1, #48]
        ldr     q6, [x2, #48]
        ldr     q7, [x3, #48]
        ldr     q0, [x16, #112]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #128]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q3, [x30, #0]                  // sc of sub-block 0
        mla     v16.4s, v8.4s, v3.4s
        mla     v17.4s, v9.4s, v3.4s
        mla     v18.4s, v10.4s, v3.4s
        mla     v19.4s, v11.4s, v3.4s
        mla     v20.4s, v12.4s, v3.4s
        mla     v21.4s, v13.4s, v3.4s
        mla     v22.4s, v14.4s, v3.4s
        mla     v23.4s, v15.4s, v3.4s
        movi    v8.4s, #0
        movi    v9.4s, #0
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        ldr     q4, [x0, #64]
        ldr     q5, [x1, #64]
        ldr     q6, [x2, #64]
        ldr     q7, [x3, #64]
        ldr     q0, [x16, #16]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #32]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #80]
        ldr     q5, [x1, #80]
        ldr     q6, [x2, #80]
        ldr     q7, [x3, #80]
        ldr     q0, [x16, #48]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #64]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #96]
        ldr     q5, [x1, #96]
        ldr     q6, [x2, #96]
        ldr     q7, [x3, #96]
        ldr     q0, [x16, #80]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #96]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #112]
        ldr     q5, [x1, #112]
        ldr     q6, [x2, #112]
        ldr     q7, [x3, #112]
        ldr     q0, [x16, #112]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #128]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q3, [x30, #16]                  // sc of sub-block 1
        mla     v16.4s, v8.4s, v3.4s
        mla     v17.4s, v9.4s, v3.4s
        mla     v18.4s, v10.4s, v3.4s
        mla     v19.4s, v11.4s, v3.4s
        mla     v20.4s, v12.4s, v3.4s
        mla     v21.4s, v13.4s, v3.4s
        mla     v22.4s, v14.4s, v3.4s
        mla     v23.4s, v15.4s, v3.4s
        movi    v8.4s, #0
        movi    v9.4s, #0
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        ldr     q4, [x0, #128]
        ldr     q5, [x1, #128]
        ldr     q6, [x2, #128]
        ldr     q7, [x3, #128]
        ldr     q0, [x16, #160]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #176]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #144]
        ldr     q5, [x1, #144]
        ldr     q6, [x2, #144]
        ldr     q7, [x3, #144]
        ldr     q0, [x16, #192]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #208]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #160]
        ldr     q5, [x1, #160]
        ldr     q6, [x2, #160]
        ldr     q7, [x3, #160]
        ldr     q0, [x16, #224]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #240]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #176]
        ldr     q5, [x1, #176]
        ldr     q6, [x2, #176]
        ldr     q7, [x3, #176]
        ldr     q0, [x16, #256]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #272]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q3, [x30, #32]                  // sc of sub-block 2
        mla     v16.4s, v8.4s, v3.4s
        mla     v17.4s, v9.4s, v3.4s
        mla     v18.4s, v10.4s, v3.4s
        mla     v19.4s, v11.4s, v3.4s
        mla     v20.4s, v12.4s, v3.4s
        mla     v21.4s, v13.4s, v3.4s
        mla     v22.4s, v14.4s, v3.4s
        mla     v23.4s, v15.4s, v3.4s
        movi    v8.4s, #0
        movi    v9.4s, #0
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        ldr     q4, [x0, #192]
        ldr     q5, [x1, #192]
        ldr     q6, [x2, #192]
        ldr     q7, [x3, #192]
        ldr     q0, [x16, #160]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #176]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #208]
        ldr     q5, [x1, #208]
        ldr     q6, [x2, #208]
        ldr     q7, [x3, #208]
        ldr     q0, [x16, #192]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #208]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #224]
        ldr     q5, [x1, #224]
        ldr     q6, [x2, #224]
        ldr     q7, [x3, #224]
        ldr     q0, [x16, #224]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #240]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #240]
        ldr     q5, [x1, #240]
        ldr     q6, [x2, #240]
        ldr     q7, [x3, #240]
        ldr     q0, [x16, #256]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #272]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q3, [x30, #48]                  // sc of sub-block 3
        mla     v16.4s, v8.4s, v3.4s
        mla     v17.4s, v9.4s, v3.4s
        mla     v18.4s, v10.4s, v3.4s
        mla     v19.4s, v11.4s, v3.4s
        mla     v20.4s, v12.4s, v3.4s
        mla     v21.4s, v13.4s, v3.4s
        mla     v22.4s, v14.4s, v3.4s
        mla     v23.4s, v15.4s, v3.4s
        movi    v8.4s, #0
        movi    v9.4s, #0
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        ldr     q4, [x0, #256]
        ldr     q5, [x1, #256]
        ldr     q6, [x2, #256]
        ldr     q7, [x3, #256]
        ldr     q0, [x16, #304]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #320]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #272]
        ldr     q5, [x1, #272]
        ldr     q6, [x2, #272]
        ldr     q7, [x3, #272]
        ldr     q0, [x16, #336]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #352]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #288]
        ldr     q5, [x1, #288]
        ldr     q6, [x2, #288]
        ldr     q7, [x3, #288]
        ldr     q0, [x16, #368]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #384]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #304]
        ldr     q5, [x1, #304]
        ldr     q6, [x2, #304]
        ldr     q7, [x3, #304]
        ldr     q0, [x16, #400]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #416]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q3, [x30, #64]                  // sc of sub-block 4
        mla     v16.4s, v8.4s, v3.4s
        mla     v17.4s, v9.4s, v3.4s
        mla     v18.4s, v10.4s, v3.4s
        mla     v19.4s, v11.4s, v3.4s
        mla     v20.4s, v12.4s, v3.4s
        mla     v21.4s, v13.4s, v3.4s
        mla     v22.4s, v14.4s, v3.4s
        mla     v23.4s, v15.4s, v3.4s
        movi    v8.4s, #0
        movi    v9.4s, #0
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        ldr     q4, [x0, #320]
        ldr     q5, [x1, #320]
        ldr     q6, [x2, #320]
        ldr     q7, [x3, #320]
        ldr     q0, [x16, #304]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #320]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #336]
        ldr     q5, [x1, #336]
        ldr     q6, [x2, #336]
        ldr     q7, [x3, #336]
        ldr     q0, [x16, #336]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #352]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #352]
        ldr     q5, [x1, #352]
        ldr     q6, [x2, #352]
        ldr     q7, [x3, #352]
        ldr     q0, [x16, #368]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #384]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #368]
        ldr     q5, [x1, #368]
        ldr     q6, [x2, #368]
        ldr     q7, [x3, #368]
        ldr     q0, [x16, #400]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #416]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q3, [x30, #80]                  // sc of sub-block 5
        mla     v16.4s, v8.4s, v3.4s
        mla     v17.4s, v9.4s, v3.4s
        mla     v18.4s, v10.4s, v3.4s
        mla     v19.4s, v11.4s, v3.4s
        mla     v20.4s, v12.4s, v3.4s
        mla     v21.4s, v13.4s, v3.4s
        mla     v22.4s, v14.4s, v3.4s
        mla     v23.4s, v15.4s, v3.4s
        movi    v8.4s, #0
        movi    v9.4s, #0
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        ldr     q4, [x0, #384]
        ldr     q5, [x1, #384]
        ldr     q6, [x2, #384]
        ldr     q7, [x3, #384]
        ldr     q0, [x16, #448]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #464]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #400]
        ldr     q5, [x1, #400]
        ldr     q6, [x2, #400]
        ldr     q7, [x3, #400]
        ldr     q0, [x16, #480]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #496]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #416]
        ldr     q5, [x1, #416]
        ldr     q6, [x2, #416]
        ldr     q7, [x3, #416]
        ldr     q0, [x16, #512]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #528]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #432]
        ldr     q5, [x1, #432]
        ldr     q6, [x2, #432]
        ldr     q7, [x3, #432]
        ldr     q0, [x16, #544]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #560]
        and     v1.16b, v0.16b, v2.16b
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q3, [x30, #96]                  // sc of sub-block 6
        mla     v16.4s, v8.4s, v3.4s
        mla     v17.4s, v9.4s, v3.4s
        mla     v18.4s, v10.4s, v3.4s
        mla     v19.4s, v11.4s, v3.4s
        mla     v20.4s, v12.4s, v3.4s
        mla     v21.4s, v13.4s, v3.4s
        mla     v22.4s, v14.4s, v3.4s
        mla     v23.4s, v15.4s, v3.4s
        movi    v8.4s, #0
        movi    v9.4s, #0
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        ldr     q4, [x0, #448]
        ldr     q5, [x1, #448]
        ldr     q6, [x2, #448]
        ldr     q7, [x3, #448]
        ldr     q0, [x16, #448]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #464]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #464]
        ldr     q5, [x1, #464]
        ldr     q6, [x2, #464]
        ldr     q7, [x3, #464]
        ldr     q0, [x16, #480]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #496]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #480]
        ldr     q5, [x1, #480]
        ldr     q6, [x2, #480]
        ldr     q7, [x3, #480]
        ldr     q0, [x16, #512]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #528]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q4, [x0, #496]
        ldr     q5, [x1, #496]
        ldr     q6, [x2, #496]
        ldr     q7, [x3, #496]
        ldr     q0, [x16, #544]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[0]
        sdot    v9.4s, v1.16b, v4.4b[2]
        sdot    v10.4s, v1.16b, v5.4b[0]
        sdot    v11.4s, v1.16b, v5.4b[2]
        sdot    v12.4s, v1.16b, v6.4b[0]
        sdot    v13.4s, v1.16b, v6.4b[2]
        sdot    v14.4s, v1.16b, v7.4b[0]
        sdot    v15.4s, v1.16b, v7.4b[2]
        ldr     q0, [x16, #560]
        ushr    v1.16b, v0.16b, #4
        sdot    v8.4s, v1.16b, v4.4b[1]
        sdot    v9.4s, v1.16b, v4.4b[3]
        sdot    v10.4s, v1.16b, v5.4b[1]
        sdot    v11.4s, v1.16b, v5.4b[3]
        sdot    v12.4s, v1.16b, v6.4b[1]
        sdot    v13.4s, v1.16b, v6.4b[3]
        sdot    v14.4s, v1.16b, v7.4b[1]
        sdot    v15.4s, v1.16b, v7.4b[3]
        ldr     q3, [x30, #112]                  // sc of sub-block 7
        mla     v16.4s, v8.4s, v3.4s
        mla     v17.4s, v9.4s, v3.4s
        mla     v18.4s, v10.4s, v3.4s
        mla     v19.4s, v11.4s, v3.4s
        mla     v20.4s, v12.4s, v3.4s
        mla     v21.4s, v13.4s, v3.4s
        mla     v22.4s, v14.4s, v3.4s
        mla     v23.4s, v15.4s, v3.4s
        ldp     q0, q1, [x30, #256]             // d, dmin rows 0..3
        ldr     q4, [x4]                // xs t0, t1, t0, t1
        ldr     q5, [x5]                // xs t0, t1, t0, t1
        ldr     q6, [x6]                // xs t0, t1, t0, t1
        ldr     q7, [x7]                // xs t0, t1, t0, t1
        ldp     q8, q9, [x12, #0]
        ldp     q10, q11, [x12, #32]
        ldp     q12, q13, [x12, #64]
        ldp     q14, q15, [x12, #96]
        fmul    v2.4s, v0.4s, v4.s[0]
        scvtf   v16.4s, v16.4s
        fmla    v24.4s, v16.4s, v2.4s
        fmul    v3.4s, v1.4s, v4.s[0]
        scvtf   v8.4s, v8.4s
        fmls    v24.4s, v8.4s, v3.4s
        fmul    v2.4s, v0.4s, v4.s[1]
        scvtf   v17.4s, v17.4s
        fmla    v25.4s, v17.4s, v2.4s
        fmul    v3.4s, v1.4s, v4.s[1]
        scvtf   v9.4s, v9.4s
        fmls    v25.4s, v9.4s, v3.4s
        fmul    v2.4s, v0.4s, v5.s[0]
        scvtf   v18.4s, v18.4s
        fmla    v26.4s, v18.4s, v2.4s
        fmul    v3.4s, v1.4s, v5.s[0]
        scvtf   v10.4s, v10.4s
        fmls    v26.4s, v10.4s, v3.4s
        fmul    v2.4s, v0.4s, v5.s[1]
        scvtf   v19.4s, v19.4s
        fmla    v27.4s, v19.4s, v2.4s
        fmul    v3.4s, v1.4s, v5.s[1]
        scvtf   v11.4s, v11.4s
        fmls    v27.4s, v11.4s, v3.4s
        fmul    v2.4s, v0.4s, v6.s[0]
        scvtf   v20.4s, v20.4s
        fmla    v28.4s, v20.4s, v2.4s
        fmul    v3.4s, v1.4s, v6.s[0]
        scvtf   v12.4s, v12.4s
        fmls    v28.4s, v12.4s, v3.4s
        fmul    v2.4s, v0.4s, v6.s[1]
        scvtf   v21.4s, v21.4s
        fmla    v29.4s, v21.4s, v2.4s
        fmul    v3.4s, v1.4s, v6.s[1]
        scvtf   v13.4s, v13.4s
        fmls    v29.4s, v13.4s, v3.4s
        fmul    v2.4s, v0.4s, v7.s[0]
        scvtf   v22.4s, v22.4s
        fmla    v30.4s, v22.4s, v2.4s
        fmul    v3.4s, v1.4s, v7.s[0]
        scvtf   v14.4s, v14.4s
        fmls    v30.4s, v14.4s, v3.4s
        fmul    v2.4s, v0.4s, v7.s[1]
        scvtf   v23.4s, v23.4s
        fmla    v31.4s, v23.4s, v2.4s
        fmul    v3.4s, v1.4s, v7.s[1]
        scvtf   v15.4s, v15.4s
        fmls    v31.4s, v15.4s, v3.4s
        add     x16, x16, #592
        add     x30, x30, #288
        add     x0, x0, #512
        add     x4, x4, #16
        add     x8, x8, #128
        add     x1, x1, #512
        add     x5, x5, #16
        add     x9, x9, #128
        add     x2, x2, #512
        add     x6, x6, #16
        add     x10, x10, #128
        add     x3, x3, #512
        add     x7, x7, #16
        add     x11, x11, #128
        subs    x17, x17, #256
        b.hi    1b
        add     x12, sp, #Q4KQ8_SCR
        stp     q24, q25, [x12, #0]
        stp     q26, q27, [x12, #32]
        stp     q28, q29, [x12, #64]
        stp     q30, q31, [x12, #96]
        movz    w9, #0x7FC0, lsl #16
        dup     v30.4s, w9
        movz    w9, #0xFFC0, lsl #16
        dup     v31.4s, w9
        ldr     x13, [sp, #168]                 // pairs
        lsl     x10, x25, #2                    // first row of the group
        mov     x12, #0                         // n
5:
        lsr     x14, x12, #1
        add     x14, x14, x27                   // pair
        cmp     x14, x13
        b.hs    8f
        and     x15, x12, #1
        add     x14, x15, x14, lsl #1           // vector
        cmp     x14, x23
        b.hs    8f
        add     x11, sp, #Q4KQ8_SCR
        ldr     q16, [x11, x12, lsl #4]
        cmeq    v29.4s, v16.4s, v30.4s          // A64 default NaN -> the x86 one
        bit     v16.16b, v31.16b, v29.16b
        adrp    x9, q8b_out
        add     x9, x9, :lo12:q8b_out
        ldr     x2, [x9, x14, lsl #3]
        add     x11, x2, x10, lsl #2
        cmp     x10, x21
        b.lo    6f
        add     x14, x10, #4
        cmp     x14, x22
        b.hi    6f
        str     q16, [x11]
        b       8f
6:
        add     x14, x10, #0
        cmp     x14, x21
        b.lo    7f
        cmp     x14, x22
        b.hs    7f
        add     x15, x11, #0
        st1     {v16.s}[0], [x15]
7:
        add     x14, x10, #1
        cmp     x14, x21
        b.lo    7f
        cmp     x14, x22
        b.hs    7f
        add     x15, x11, #4
        st1     {v16.s}[1], [x15]
7:
        add     x14, x10, #2
        cmp     x14, x21
        b.lo    7f
        cmp     x14, x22
        b.hs    7f
        add     x15, x11, #8
        st1     {v16.s}[2], [x15]
7:
        add     x14, x10, #3
        cmp     x14, x21
        b.lo    7f
        cmp     x14, x22
        b.hs    7f
        add     x15, x11, #12
        st1     {v16.s}[3], [x15]
7:
8:
        add     x12, x12, #1
        cmp     x12, #8
        b.lo    5b
        add     x25, x25, #1
        ldr     x9, [sp, #160]
        cmp     x25, x9
        b.lo    13b
        add     x27, x27, #4
        ldr     x9, [sp, #168]
        cmp     x27, x9
        b.lo    11b
        ldr     x28, [sp, #160]
        cmp     x28, x26
        b.lo    10b
        ldp     d14, d15, [sp, #144]
        ldp     d12, d13, [sp, #128]
        ldp     d10, d11, [sp, #112]
        ldp     d8, d9, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        ldr     x10, [sp, #Q4KQ8_FRAME]
        add     sp, sp, #Q4KQ8_FRAME
        add     sp, sp, x10
        ret
        .size q4kq8_range, . - q4kq8_range

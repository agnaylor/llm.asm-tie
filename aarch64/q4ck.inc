// ============================================================================
// q4ck.inc -- prompt chunks against Q4_K matrices on the q4il copy in the
// Q4-A5 arithmetic (q4i_range_k's per-row sequence), 8 tokens per load of the
// weights (run-time selection build; included by matmul.s after q4il.inc).
// See DESIGN.md "Prompt chunks with Q4 matrices".
//
// q4i_range_k keeps F0..F3 and G0..G3 for one token; one more token would not
// fit the register file. But the chains are independent: F_c only sees the
// sub-blocks j with j % 4 = c (in a super-block c and c + 4: pairs c/2 and
// c/2 + 2, one nibble). So a pass per c walks the group's super-blocks with
// one accumulator per token, and 8 tokens share every code vector load and
// nibble split; a lighter pass per c does the G_c chains (scale bytes only).
// Per (row, token) every F_c and G_c gets the same operations in the same
// order as in q4i_range_k (fmul(fmul(float(sc), d), xs_j), scvtf, fmla;
// fmla(fmul(float(m), dmin), xsum_j)), and the row is ((F0 + F1) + (F2 + F3))
// - ((G0 + G1) + (G2 + G3)) with the NaN mapping: the bytes of one token at a
// time. Fewer than 8 tokens left: the others repeat token s (not stored).
//
// Tiles of Q4CK_TG groups (64 rows): a batch's activations stay in cache for
// the tile's groups. Instructions per pair and token: about 40 (q4i_range_k
// 64). q4ck_range(x0 copy base (group 0), x3 K, x4 r0, x5 r1), r0 < r1, for
// the q8b_n vectors of q8b_quant_plain. Saves x19-x28, d8-d15.
// ============================================================================

        .equ    Q4CK_TG, 16                     // groups of 4 rows per tile
        .equ    Q4CK_PTR, 176                   // frame: codes / xs / xsum pointers of the batch
        .equ    Q4CK_SCR, 384                   // frame: F0..F3, G0..G3 per token (128 B)
        .equ    Q4CK_FRAME, Q4CK_SCR + 8 * 128

        .type q4ck_range, %function
q4ck_range:
        sub     sp, sp, #Q4CK_FRAME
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
        mov     x19, x0                         // copy base
        mov     x20, x3                         // K
        mov     x21, x4                         // r0
        mov     x22, x5                         // r1
        adrp    x23, q8b_n
        ldr     x23, [x23, :lo12:q8b_n]         // B
        add     x24, x3, x3, lsl #2
        add     x24, x24, x3, lsl #5
        lsr     x24, x24, #4                    // group stride = K/256 * 592
        lsr     x28, x4, #2                     // tile's first group
        add     x26, x5, #3
        lsr     x26, x26, #2                    // g_end
10:
        add     x9, x28, #Q4CK_TG
        cmp     x9, x26
        csel    x9, x26, x9, hi
        str     x9, [sp, #160]                  // tile end
        mov     x27, #0                         // s
11:
        // pointers of tokens s .. s+7 (past B: token s again)
        adrp    x0, q8b_px
        add     x0, x0, :lo12:q8b_px
        adrp    x1, q8b_ps
        add     x1, x1, :lo12:q8b_ps
        adrp    x2, q8b_pxsum
        add     x2, x2, :lo12:q8b_pxsum
        lsr     x3, x20, #3                     // scale bytes per vector
        add     x4, sp, #Q4CK_PTR
        mov     x5, #0
12:
        add     x6, x27, x5
        cmp     x6, x23
        csel    x6, x27, x6, hs
        madd    x7, x6, x20, x0
        str     x7, [x4, x5, lsl #3]
        madd    x7, x6, x3, x1
        add     x8, x4, #64
        str     x7, [x8, x5, lsl #3]
        madd    x7, x6, x3, x2
        add     x8, x4, #128
        str     x7, [x8, x5, lsl #3]
        add     x5, x5, #1
        cmp     x5, #8
        b.lo    12b
        mov     x25, x28                        // group
13:
        movi    v2.16b, #0x0F

        // F0: sub-blocks 0 and 4 of every super-block
        ldp     x0, x1, [sp, #176]
        ldp     x2, x3, [sp, #192]
        ldp     x4, x5, [sp, #208]
        ldp     x6, x7, [sp, #224]
        ldp     x8, x9, [sp, #240]
        ldp     x10, x11, [sp, #256]
        ldp     x12, x13, [sp, #272]
        ldp     x14, x15, [sp, #288]
        madd    x16, x25, x24, x19
        mov     x17, x20
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
1:
        ldr     d6, [x16]
        fcvtl   v6.4s, v6.4h                    // d, rows 0..3
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        ldr     q8, [x0, #0]
        ldr     q9, [x1, #0]
        ldr     q10, [x2, #0]
        ldr     q11, [x3, #0]
        ldr     q12, [x4, #0]
        ldr     q13, [x5, #0]
        ldr     q14, [x6, #0]
        ldr     q15, [x7, #0]
        ldr     q0, [x16, #16]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #32]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #48]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #64]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     q8, [x0, #16]
        ldr     q9, [x1, #16]
        ldr     q10, [x2, #16]
        ldr     q11, [x3, #16]
        ldr     q12, [x4, #16]
        ldr     q13, [x5, #16]
        ldr     q14, [x6, #16]
        ldr     q15, [x7, #16]
        ldr     q0, [x16, #80]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #96]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #112]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #128]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     s3, [x16, #144]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        ldr     s4, [x8, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v5.4s
        ldr     s7, [x9, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v1.4s
        ldr     s4, [x10, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v5.4s
        ldr     s7, [x11, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v1.4s
        ldr     s4, [x12, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v5.4s
        ldr     s7, [x13, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v1.4s
        ldr     s4, [x14, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v5.4s
        ldr     s7, [x15, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v1.4s
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        ldr     q8, [x0, #128]
        ldr     q9, [x1, #128]
        ldr     q10, [x2, #128]
        ldr     q11, [x3, #128]
        ldr     q12, [x4, #128]
        ldr     q13, [x5, #128]
        ldr     q14, [x6, #128]
        ldr     q15, [x7, #128]
        ldr     q0, [x16, #304]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #320]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #336]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #352]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     q8, [x0, #144]
        ldr     q9, [x1, #144]
        ldr     q10, [x2, #144]
        ldr     q11, [x3, #144]
        ldr     q12, [x4, #144]
        ldr     q13, [x5, #144]
        ldr     q14, [x6, #144]
        ldr     q15, [x7, #144]
        ldr     q0, [x16, #368]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #384]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #400]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #416]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     s3, [x16, #432]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        ldr     s4, [x8, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v5.4s
        ldr     s7, [x9, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v1.4s
        ldr     s4, [x10, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v5.4s
        ldr     s7, [x11, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v1.4s
        ldr     s4, [x12, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v5.4s
        ldr     s7, [x13, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v1.4s
        ldr     s4, [x14, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v5.4s
        ldr     s7, [x15, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v1.4s
        add     x0, x0, #256
        add     x8, x8, #32
        add     x1, x1, #256
        add     x9, x9, #32
        add     x2, x2, #256
        add     x10, x10, #32
        add     x3, x3, #256
        add     x11, x11, #32
        add     x4, x4, #256
        add     x12, x12, #32
        add     x5, x5, #256
        add     x13, x13, #32
        add     x6, x6, #256
        add     x14, x14, #32
        add     x7, x7, #256
        add     x15, x15, #32
        add     x16, x16, #592
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CK_SCR
        str     q16, [x9, #0]
        str     q17, [x9, #128]
        str     q18, [x9, #256]
        str     q19, [x9, #384]
        str     q20, [x9, #512]
        str     q21, [x9, #640]
        str     q22, [x9, #768]
        str     q23, [x9, #896]
        // F1: sub-blocks 1 and 5 of every super-block
        ldp     x0, x1, [sp, #176]
        ldp     x2, x3, [sp, #192]
        ldp     x4, x5, [sp, #208]
        ldp     x6, x7, [sp, #224]
        ldp     x8, x9, [sp, #240]
        ldp     x10, x11, [sp, #256]
        ldp     x12, x13, [sp, #272]
        ldp     x14, x15, [sp, #288]
        add     x0, x0, #32
        add     x8, x8, #4
        add     x1, x1, #32
        add     x9, x9, #4
        add     x2, x2, #32
        add     x10, x10, #4
        add     x3, x3, #32
        add     x11, x11, #4
        add     x4, x4, #32
        add     x12, x12, #4
        add     x5, x5, #32
        add     x13, x13, #4
        add     x6, x6, #32
        add     x14, x14, #4
        add     x7, x7, #32
        add     x15, x15, #4
        madd    x16, x25, x24, x19
        mov     x17, x20
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
1:
        ldr     d6, [x16]
        fcvtl   v6.4s, v6.4h                    // d, rows 0..3
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        ldr     q8, [x0, #0]
        ldr     q9, [x1, #0]
        ldr     q10, [x2, #0]
        ldr     q11, [x3, #0]
        ldr     q12, [x4, #0]
        ldr     q13, [x5, #0]
        ldr     q14, [x6, #0]
        ldr     q15, [x7, #0]
        ldr     q0, [x16, #16]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #32]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #48]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #64]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     q8, [x0, #16]
        ldr     q9, [x1, #16]
        ldr     q10, [x2, #16]
        ldr     q11, [x3, #16]
        ldr     q12, [x4, #16]
        ldr     q13, [x5, #16]
        ldr     q14, [x6, #16]
        ldr     q15, [x7, #16]
        ldr     q0, [x16, #80]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #96]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #112]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #128]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     s3, [x16, #148]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        ldr     s4, [x8, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v5.4s
        ldr     s7, [x9, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v1.4s
        ldr     s4, [x10, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v5.4s
        ldr     s7, [x11, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v1.4s
        ldr     s4, [x12, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v5.4s
        ldr     s7, [x13, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v1.4s
        ldr     s4, [x14, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v5.4s
        ldr     s7, [x15, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v1.4s
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        ldr     q8, [x0, #128]
        ldr     q9, [x1, #128]
        ldr     q10, [x2, #128]
        ldr     q11, [x3, #128]
        ldr     q12, [x4, #128]
        ldr     q13, [x5, #128]
        ldr     q14, [x6, #128]
        ldr     q15, [x7, #128]
        ldr     q0, [x16, #304]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #320]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #336]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #352]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     q8, [x0, #144]
        ldr     q9, [x1, #144]
        ldr     q10, [x2, #144]
        ldr     q11, [x3, #144]
        ldr     q12, [x4, #144]
        ldr     q13, [x5, #144]
        ldr     q14, [x6, #144]
        ldr     q15, [x7, #144]
        ldr     q0, [x16, #368]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #384]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #400]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #416]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     s3, [x16, #436]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        ldr     s4, [x8, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v5.4s
        ldr     s7, [x9, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v1.4s
        ldr     s4, [x10, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v5.4s
        ldr     s7, [x11, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v1.4s
        ldr     s4, [x12, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v5.4s
        ldr     s7, [x13, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v1.4s
        ldr     s4, [x14, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v5.4s
        ldr     s7, [x15, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v1.4s
        add     x0, x0, #256
        add     x8, x8, #32
        add     x1, x1, #256
        add     x9, x9, #32
        add     x2, x2, #256
        add     x10, x10, #32
        add     x3, x3, #256
        add     x11, x11, #32
        add     x4, x4, #256
        add     x12, x12, #32
        add     x5, x5, #256
        add     x13, x13, #32
        add     x6, x6, #256
        add     x14, x14, #32
        add     x7, x7, #256
        add     x15, x15, #32
        add     x16, x16, #592
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CK_SCR
        str     q16, [x9, #16]
        str     q17, [x9, #144]
        str     q18, [x9, #272]
        str     q19, [x9, #400]
        str     q20, [x9, #528]
        str     q21, [x9, #656]
        str     q22, [x9, #784]
        str     q23, [x9, #912]
        // F2: sub-blocks 2 and 6 of every super-block
        ldp     x0, x1, [sp, #176]
        ldp     x2, x3, [sp, #192]
        ldp     x4, x5, [sp, #208]
        ldp     x6, x7, [sp, #224]
        ldp     x8, x9, [sp, #240]
        ldp     x10, x11, [sp, #256]
        ldp     x12, x13, [sp, #272]
        ldp     x14, x15, [sp, #288]
        add     x0, x0, #64
        add     x8, x8, #8
        add     x1, x1, #64
        add     x9, x9, #8
        add     x2, x2, #64
        add     x10, x10, #8
        add     x3, x3, #64
        add     x11, x11, #8
        add     x4, x4, #64
        add     x12, x12, #8
        add     x5, x5, #64
        add     x13, x13, #8
        add     x6, x6, #64
        add     x14, x14, #8
        add     x7, x7, #64
        add     x15, x15, #8
        madd    x16, x25, x24, x19
        mov     x17, x20
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
1:
        ldr     d6, [x16]
        fcvtl   v6.4s, v6.4h                    // d, rows 0..3
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        ldr     q8, [x0, #0]
        ldr     q9, [x1, #0]
        ldr     q10, [x2, #0]
        ldr     q11, [x3, #0]
        ldr     q12, [x4, #0]
        ldr     q13, [x5, #0]
        ldr     q14, [x6, #0]
        ldr     q15, [x7, #0]
        ldr     q0, [x16, #160]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #176]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #192]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #208]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     q8, [x0, #16]
        ldr     q9, [x1, #16]
        ldr     q10, [x2, #16]
        ldr     q11, [x3, #16]
        ldr     q12, [x4, #16]
        ldr     q13, [x5, #16]
        ldr     q14, [x6, #16]
        ldr     q15, [x7, #16]
        ldr     q0, [x16, #224]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #240]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #256]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #272]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     s3, [x16, #288]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        ldr     s4, [x8, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v5.4s
        ldr     s7, [x9, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v1.4s
        ldr     s4, [x10, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v5.4s
        ldr     s7, [x11, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v1.4s
        ldr     s4, [x12, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v5.4s
        ldr     s7, [x13, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v1.4s
        ldr     s4, [x14, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v5.4s
        ldr     s7, [x15, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v1.4s
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        ldr     q8, [x0, #128]
        ldr     q9, [x1, #128]
        ldr     q10, [x2, #128]
        ldr     q11, [x3, #128]
        ldr     q12, [x4, #128]
        ldr     q13, [x5, #128]
        ldr     q14, [x6, #128]
        ldr     q15, [x7, #128]
        ldr     q0, [x16, #448]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #464]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #480]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #496]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     q8, [x0, #144]
        ldr     q9, [x1, #144]
        ldr     q10, [x2, #144]
        ldr     q11, [x3, #144]
        ldr     q12, [x4, #144]
        ldr     q13, [x5, #144]
        ldr     q14, [x6, #144]
        ldr     q15, [x7, #144]
        ldr     q0, [x16, #512]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #528]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #544]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #560]
        and     v1.16b, v0.16b, v2.16b
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     s3, [x16, #576]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        ldr     s4, [x8, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v5.4s
        ldr     s7, [x9, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v1.4s
        ldr     s4, [x10, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v5.4s
        ldr     s7, [x11, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v1.4s
        ldr     s4, [x12, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v5.4s
        ldr     s7, [x13, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v1.4s
        ldr     s4, [x14, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v5.4s
        ldr     s7, [x15, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v1.4s
        add     x0, x0, #256
        add     x8, x8, #32
        add     x1, x1, #256
        add     x9, x9, #32
        add     x2, x2, #256
        add     x10, x10, #32
        add     x3, x3, #256
        add     x11, x11, #32
        add     x4, x4, #256
        add     x12, x12, #32
        add     x5, x5, #256
        add     x13, x13, #32
        add     x6, x6, #256
        add     x14, x14, #32
        add     x7, x7, #256
        add     x15, x15, #32
        add     x16, x16, #592
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CK_SCR
        str     q16, [x9, #32]
        str     q17, [x9, #160]
        str     q18, [x9, #288]
        str     q19, [x9, #416]
        str     q20, [x9, #544]
        str     q21, [x9, #672]
        str     q22, [x9, #800]
        str     q23, [x9, #928]
        // F3: sub-blocks 3 and 7 of every super-block
        ldp     x0, x1, [sp, #176]
        ldp     x2, x3, [sp, #192]
        ldp     x4, x5, [sp, #208]
        ldp     x6, x7, [sp, #224]
        ldp     x8, x9, [sp, #240]
        ldp     x10, x11, [sp, #256]
        ldp     x12, x13, [sp, #272]
        ldp     x14, x15, [sp, #288]
        add     x0, x0, #96
        add     x8, x8, #12
        add     x1, x1, #96
        add     x9, x9, #12
        add     x2, x2, #96
        add     x10, x10, #12
        add     x3, x3, #96
        add     x11, x11, #12
        add     x4, x4, #96
        add     x12, x12, #12
        add     x5, x5, #96
        add     x13, x13, #12
        add     x6, x6, #96
        add     x14, x14, #12
        add     x7, x7, #96
        add     x15, x15, #12
        madd    x16, x25, x24, x19
        mov     x17, x20
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
1:
        ldr     d6, [x16]
        fcvtl   v6.4s, v6.4h                    // d, rows 0..3
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        ldr     q8, [x0, #0]
        ldr     q9, [x1, #0]
        ldr     q10, [x2, #0]
        ldr     q11, [x3, #0]
        ldr     q12, [x4, #0]
        ldr     q13, [x5, #0]
        ldr     q14, [x6, #0]
        ldr     q15, [x7, #0]
        ldr     q0, [x16, #160]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #176]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #192]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #208]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     q8, [x0, #16]
        ldr     q9, [x1, #16]
        ldr     q10, [x2, #16]
        ldr     q11, [x3, #16]
        ldr     q12, [x4, #16]
        ldr     q13, [x5, #16]
        ldr     q14, [x6, #16]
        ldr     q15, [x7, #16]
        ldr     q0, [x16, #224]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #240]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #256]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #272]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     s3, [x16, #292]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        ldr     s4, [x8, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v5.4s
        ldr     s7, [x9, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v1.4s
        ldr     s4, [x10, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v5.4s
        ldr     s7, [x11, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v1.4s
        ldr     s4, [x12, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v5.4s
        ldr     s7, [x13, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v1.4s
        ldr     s4, [x14, #0]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v5.4s
        ldr     s7, [x15, #0]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v1.4s
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        ldr     q8, [x0, #128]
        ldr     q9, [x1, #128]
        ldr     q10, [x2, #128]
        ldr     q11, [x3, #128]
        ldr     q12, [x4, #128]
        ldr     q13, [x5, #128]
        ldr     q14, [x6, #128]
        ldr     q15, [x7, #128]
        ldr     q0, [x16, #448]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #464]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #480]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #496]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     q8, [x0, #144]
        ldr     q9, [x1, #144]
        ldr     q10, [x2, #144]
        ldr     q11, [x3, #144]
        ldr     q12, [x4, #144]
        ldr     q13, [x5, #144]
        ldr     q14, [x6, #144]
        ldr     q15, [x7, #144]
        ldr     q0, [x16, #512]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[0]
        sdot    v25.4s, v1.16b, v9.4b[0]
        sdot    v26.4s, v1.16b, v10.4b[0]
        sdot    v27.4s, v1.16b, v11.4b[0]
        sdot    v28.4s, v1.16b, v12.4b[0]
        sdot    v29.4s, v1.16b, v13.4b[0]
        sdot    v30.4s, v1.16b, v14.4b[0]
        sdot    v31.4s, v1.16b, v15.4b[0]
        ldr     q0, [x16, #528]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[1]
        sdot    v25.4s, v1.16b, v9.4b[1]
        sdot    v26.4s, v1.16b, v10.4b[1]
        sdot    v27.4s, v1.16b, v11.4b[1]
        sdot    v28.4s, v1.16b, v12.4b[1]
        sdot    v29.4s, v1.16b, v13.4b[1]
        sdot    v30.4s, v1.16b, v14.4b[1]
        sdot    v31.4s, v1.16b, v15.4b[1]
        ldr     q0, [x16, #544]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[2]
        sdot    v25.4s, v1.16b, v9.4b[2]
        sdot    v26.4s, v1.16b, v10.4b[2]
        sdot    v27.4s, v1.16b, v11.4b[2]
        sdot    v28.4s, v1.16b, v12.4b[2]
        sdot    v29.4s, v1.16b, v13.4b[2]
        sdot    v30.4s, v1.16b, v14.4b[2]
        sdot    v31.4s, v1.16b, v15.4b[2]
        ldr     q0, [x16, #560]
        ushr    v1.16b, v0.16b, #4
        sdot    v24.4s, v1.16b, v8.4b[3]
        sdot    v25.4s, v1.16b, v9.4b[3]
        sdot    v26.4s, v1.16b, v10.4b[3]
        sdot    v27.4s, v1.16b, v11.4b[3]
        sdot    v28.4s, v1.16b, v12.4b[3]
        sdot    v29.4s, v1.16b, v13.4b[3]
        sdot    v30.4s, v1.16b, v14.4b[3]
        sdot    v31.4s, v1.16b, v15.4b[3]
        ldr     s3, [x16, #580]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        ldr     s4, [x8, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v5.4s
        ldr     s7, [x9, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v1.4s
        ldr     s4, [x10, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v5.4s
        ldr     s7, [x11, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v1.4s
        ldr     s4, [x12, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v5.4s
        ldr     s7, [x13, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v1.4s
        ldr     s4, [x14, #16]
        fmul    v5.4s, v3.4s, v4.s[0]          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v5.4s
        ldr     s7, [x15, #16]
        fmul    v1.4s, v3.4s, v7.s[0]          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v1.4s
        add     x0, x0, #256
        add     x8, x8, #32
        add     x1, x1, #256
        add     x9, x9, #32
        add     x2, x2, #256
        add     x10, x10, #32
        add     x3, x3, #256
        add     x11, x11, #32
        add     x4, x4, #256
        add     x12, x12, #32
        add     x5, x5, #256
        add     x13, x13, #32
        add     x6, x6, #256
        add     x14, x14, #32
        add     x7, x7, #256
        add     x15, x15, #32
        add     x16, x16, #592
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CK_SCR
        str     q16, [x9, #48]
        str     q17, [x9, #176]
        str     q18, [x9, #304]
        str     q19, [x9, #432]
        str     q20, [x9, #560]
        str     q21, [x9, #688]
        str     q22, [x9, #816]
        str     q23, [x9, #944]
        // G0
        ldp     x0, x1, [sp, #304]
        ldp     x2, x3, [sp, #320]
        ldp     x4, x5, [sp, #336]
        ldp     x6, x7, [sp, #352]
        madd    x16, x25, x24, x19
        mov     x17, x20
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
1:
        ldr     d6, [x16, #8]
        fcvtl   v6.4s, v6.4h                    // dmin, rows 0..3
        ldr     s3, [x16, #152]          // m of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // m * dmin
        ldr     s4, [x0, #0]
        fmla    v16.4s, v3.4s, v4.s[0]
        ldr     s5, [x1, #0]
        fmla    v17.4s, v3.4s, v5.s[0]
        ldr     s7, [x2, #0]
        fmla    v18.4s, v3.4s, v7.s[0]
        ldr     s0, [x3, #0]
        fmla    v19.4s, v3.4s, v0.s[0]
        ldr     s4, [x4, #0]
        fmla    v20.4s, v3.4s, v4.s[0]
        ldr     s5, [x5, #0]
        fmla    v21.4s, v3.4s, v5.s[0]
        ldr     s7, [x6, #0]
        fmla    v22.4s, v3.4s, v7.s[0]
        ldr     s0, [x7, #0]
        fmla    v23.4s, v3.4s, v0.s[0]
        ldr     s3, [x16, #440]          // m of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // m * dmin
        ldr     s4, [x0, #16]
        fmla    v16.4s, v3.4s, v4.s[0]
        ldr     s5, [x1, #16]
        fmla    v17.4s, v3.4s, v5.s[0]
        ldr     s7, [x2, #16]
        fmla    v18.4s, v3.4s, v7.s[0]
        ldr     s0, [x3, #16]
        fmla    v19.4s, v3.4s, v0.s[0]
        ldr     s4, [x4, #16]
        fmla    v20.4s, v3.4s, v4.s[0]
        ldr     s5, [x5, #16]
        fmla    v21.4s, v3.4s, v5.s[0]
        ldr     s7, [x6, #16]
        fmla    v22.4s, v3.4s, v7.s[0]
        ldr     s0, [x7, #16]
        fmla    v23.4s, v3.4s, v0.s[0]
        add     x0, x0, #32
        add     x1, x1, #32
        add     x2, x2, #32
        add     x3, x3, #32
        add     x4, x4, #32
        add     x5, x5, #32
        add     x6, x6, #32
        add     x7, x7, #32
        add     x16, x16, #592
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CK_SCR
        str     q16, [x9, #64]
        str     q17, [x9, #192]
        str     q18, [x9, #320]
        str     q19, [x9, #448]
        str     q20, [x9, #576]
        str     q21, [x9, #704]
        str     q22, [x9, #832]
        str     q23, [x9, #960]
        // G1
        ldp     x0, x1, [sp, #304]
        ldp     x2, x3, [sp, #320]
        ldp     x4, x5, [sp, #336]
        ldp     x6, x7, [sp, #352]
        add     x0, x0, #4
        add     x1, x1, #4
        add     x2, x2, #4
        add     x3, x3, #4
        add     x4, x4, #4
        add     x5, x5, #4
        add     x6, x6, #4
        add     x7, x7, #4
        madd    x16, x25, x24, x19
        mov     x17, x20
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
1:
        ldr     d6, [x16, #8]
        fcvtl   v6.4s, v6.4h                    // dmin, rows 0..3
        ldr     s3, [x16, #156]          // m of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // m * dmin
        ldr     s4, [x0, #0]
        fmla    v16.4s, v3.4s, v4.s[0]
        ldr     s5, [x1, #0]
        fmla    v17.4s, v3.4s, v5.s[0]
        ldr     s7, [x2, #0]
        fmla    v18.4s, v3.4s, v7.s[0]
        ldr     s0, [x3, #0]
        fmla    v19.4s, v3.4s, v0.s[0]
        ldr     s4, [x4, #0]
        fmla    v20.4s, v3.4s, v4.s[0]
        ldr     s5, [x5, #0]
        fmla    v21.4s, v3.4s, v5.s[0]
        ldr     s7, [x6, #0]
        fmla    v22.4s, v3.4s, v7.s[0]
        ldr     s0, [x7, #0]
        fmla    v23.4s, v3.4s, v0.s[0]
        ldr     s3, [x16, #444]          // m of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // m * dmin
        ldr     s4, [x0, #16]
        fmla    v16.4s, v3.4s, v4.s[0]
        ldr     s5, [x1, #16]
        fmla    v17.4s, v3.4s, v5.s[0]
        ldr     s7, [x2, #16]
        fmla    v18.4s, v3.4s, v7.s[0]
        ldr     s0, [x3, #16]
        fmla    v19.4s, v3.4s, v0.s[0]
        ldr     s4, [x4, #16]
        fmla    v20.4s, v3.4s, v4.s[0]
        ldr     s5, [x5, #16]
        fmla    v21.4s, v3.4s, v5.s[0]
        ldr     s7, [x6, #16]
        fmla    v22.4s, v3.4s, v7.s[0]
        ldr     s0, [x7, #16]
        fmla    v23.4s, v3.4s, v0.s[0]
        add     x0, x0, #32
        add     x1, x1, #32
        add     x2, x2, #32
        add     x3, x3, #32
        add     x4, x4, #32
        add     x5, x5, #32
        add     x6, x6, #32
        add     x7, x7, #32
        add     x16, x16, #592
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CK_SCR
        str     q16, [x9, #80]
        str     q17, [x9, #208]
        str     q18, [x9, #336]
        str     q19, [x9, #464]
        str     q20, [x9, #592]
        str     q21, [x9, #720]
        str     q22, [x9, #848]
        str     q23, [x9, #976]
        // G2
        ldp     x0, x1, [sp, #304]
        ldp     x2, x3, [sp, #320]
        ldp     x4, x5, [sp, #336]
        ldp     x6, x7, [sp, #352]
        add     x0, x0, #8
        add     x1, x1, #8
        add     x2, x2, #8
        add     x3, x3, #8
        add     x4, x4, #8
        add     x5, x5, #8
        add     x6, x6, #8
        add     x7, x7, #8
        madd    x16, x25, x24, x19
        mov     x17, x20
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
1:
        ldr     d6, [x16, #8]
        fcvtl   v6.4s, v6.4h                    // dmin, rows 0..3
        ldr     s3, [x16, #296]          // m of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // m * dmin
        ldr     s4, [x0, #0]
        fmla    v16.4s, v3.4s, v4.s[0]
        ldr     s5, [x1, #0]
        fmla    v17.4s, v3.4s, v5.s[0]
        ldr     s7, [x2, #0]
        fmla    v18.4s, v3.4s, v7.s[0]
        ldr     s0, [x3, #0]
        fmla    v19.4s, v3.4s, v0.s[0]
        ldr     s4, [x4, #0]
        fmla    v20.4s, v3.4s, v4.s[0]
        ldr     s5, [x5, #0]
        fmla    v21.4s, v3.4s, v5.s[0]
        ldr     s7, [x6, #0]
        fmla    v22.4s, v3.4s, v7.s[0]
        ldr     s0, [x7, #0]
        fmla    v23.4s, v3.4s, v0.s[0]
        ldr     s3, [x16, #584]          // m of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // m * dmin
        ldr     s4, [x0, #16]
        fmla    v16.4s, v3.4s, v4.s[0]
        ldr     s5, [x1, #16]
        fmla    v17.4s, v3.4s, v5.s[0]
        ldr     s7, [x2, #16]
        fmla    v18.4s, v3.4s, v7.s[0]
        ldr     s0, [x3, #16]
        fmla    v19.4s, v3.4s, v0.s[0]
        ldr     s4, [x4, #16]
        fmla    v20.4s, v3.4s, v4.s[0]
        ldr     s5, [x5, #16]
        fmla    v21.4s, v3.4s, v5.s[0]
        ldr     s7, [x6, #16]
        fmla    v22.4s, v3.4s, v7.s[0]
        ldr     s0, [x7, #16]
        fmla    v23.4s, v3.4s, v0.s[0]
        add     x0, x0, #32
        add     x1, x1, #32
        add     x2, x2, #32
        add     x3, x3, #32
        add     x4, x4, #32
        add     x5, x5, #32
        add     x6, x6, #32
        add     x7, x7, #32
        add     x16, x16, #592
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CK_SCR
        str     q16, [x9, #96]
        str     q17, [x9, #224]
        str     q18, [x9, #352]
        str     q19, [x9, #480]
        str     q20, [x9, #608]
        str     q21, [x9, #736]
        str     q22, [x9, #864]
        str     q23, [x9, #992]
        // G3
        ldp     x0, x1, [sp, #304]
        ldp     x2, x3, [sp, #320]
        ldp     x4, x5, [sp, #336]
        ldp     x6, x7, [sp, #352]
        add     x0, x0, #12
        add     x1, x1, #12
        add     x2, x2, #12
        add     x3, x3, #12
        add     x4, x4, #12
        add     x5, x5, #12
        add     x6, x6, #12
        add     x7, x7, #12
        madd    x16, x25, x24, x19
        mov     x17, x20
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
1:
        ldr     d6, [x16, #8]
        fcvtl   v6.4s, v6.4h                    // dmin, rows 0..3
        ldr     s3, [x16, #300]          // m of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // m * dmin
        ldr     s4, [x0, #0]
        fmla    v16.4s, v3.4s, v4.s[0]
        ldr     s5, [x1, #0]
        fmla    v17.4s, v3.4s, v5.s[0]
        ldr     s7, [x2, #0]
        fmla    v18.4s, v3.4s, v7.s[0]
        ldr     s0, [x3, #0]
        fmla    v19.4s, v3.4s, v0.s[0]
        ldr     s4, [x4, #0]
        fmla    v20.4s, v3.4s, v4.s[0]
        ldr     s5, [x5, #0]
        fmla    v21.4s, v3.4s, v5.s[0]
        ldr     s7, [x6, #0]
        fmla    v22.4s, v3.4s, v7.s[0]
        ldr     s0, [x7, #0]
        fmla    v23.4s, v3.4s, v0.s[0]
        ldr     s3, [x16, #588]          // m of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // m * dmin
        ldr     s4, [x0, #16]
        fmla    v16.4s, v3.4s, v4.s[0]
        ldr     s5, [x1, #16]
        fmla    v17.4s, v3.4s, v5.s[0]
        ldr     s7, [x2, #16]
        fmla    v18.4s, v3.4s, v7.s[0]
        ldr     s0, [x3, #16]
        fmla    v19.4s, v3.4s, v0.s[0]
        ldr     s4, [x4, #16]
        fmla    v20.4s, v3.4s, v4.s[0]
        ldr     s5, [x5, #16]
        fmla    v21.4s, v3.4s, v5.s[0]
        ldr     s7, [x6, #16]
        fmla    v22.4s, v3.4s, v7.s[0]
        ldr     s0, [x7, #16]
        fmla    v23.4s, v3.4s, v0.s[0]
        add     x0, x0, #32
        add     x1, x1, #32
        add     x2, x2, #32
        add     x3, x3, #32
        add     x4, x4, #32
        add     x5, x5, #32
        add     x6, x6, #32
        add     x7, x7, #32
        add     x16, x16, #592
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CK_SCR
        str     q16, [x9, #112]
        str     q17, [x9, #240]
        str     q18, [x9, #368]
        str     q19, [x9, #496]
        str     q20, [x9, #624]
        str     q21, [x9, #752]
        str     q22, [x9, #880]
        str     q23, [x9, #1008]
        // rows: ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3)), NaN mapping
        movz    w9, #0x7FC0, lsl #16
        dup     v30.4s, w9
        movz    w9, #0xFFC0, lsl #16
        dup     v31.4s, w9
        sub     x13, x23, x27
        cmp     x13, #8
        mov     x9, #8
        csel    x13, x9, x13, hi                // tokens of the batch
        lsl     x10, x25, #2                    // first row of the group
        mov     x12, #0
5:
        add     x11, sp, #Q4CK_SCR
        add     x11, x11, x12, lsl #7
        ldp     q16, q17, [x11]
        ldp     q18, q19, [x11, #32]
        ldp     q20, q21, [x11, #64]
        ldp     q22, q23, [x11, #96]
        fadd    v16.4s, v16.4s, v17.4s
        fadd    v18.4s, v18.4s, v19.4s
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v20.4s, v20.4s, v21.4s
        fadd    v22.4s, v22.4s, v23.4s
        fadd    v20.4s, v20.4s, v22.4s
        fsub    v16.4s, v16.4s, v20.4s
        cmeq    v29.4s, v16.4s, v30.4s          // A64 default NaN -> the x86 one
        bit     v16.16b, v31.16b, v29.16b
        adrp    x9, q8b_out
        add     x9, x9, :lo12:q8b_out
        add     x14, x27, x12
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
        cmp     x12, x13
        b.lo    5b
        add     x25, x25, #1
        ldr     x9, [sp, #160]
        cmp     x25, x9
        b.lo    13b
        add     x27, x27, #8
        cmp     x27, x23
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
        add     sp, sp, #Q4CK_FRAME
        ret
        .size q4ck_range, . - q4ck_range

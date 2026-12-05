// ============================================================================
// q4cm.inc -- q4cm_range's arithmetic (exact Q4-A5, q4i_range_k's per-row
// sequence) with smmla, for CPUs with i8mm (run-time selection build;
// included by matmul.s after q4ck.inc). See DESIGN.md "Prompt chunks with Q4
// matrices".
//
// The passes are q4cm_range's: one per c for the F_c chains (sub-blocks c and
// c + 4 of every super-block), one per c for the G_c chains, 8 tokens per
// load of the weights. In an F pass the 8 tokens are 4 pairs of the pair
// layout q8b_quant_q4 writes for il8mmla (q8b_qx / q8b_qs), and each 8-column
// chunk of a sub-block is 2 code vectors (rows 0,1 and 2,3: zip of q4il's
// 4-byte row groups, one nibble) against 4 pair vectors: 8 smmla give the
// exact integer totals T_j of the 4 rows x 8 tokens, lanes [r t0, r t1,
// r+1 t0, r+1 t1]. Per (row, token) the float steps are q4ck's: S_j =
// fmul(fmul(float(sc), d), xs_j), fmla(F_c, scvtf(T_j), S_j); F_c is then
// stored per token as q4ck stores it, and the G passes and the row sums are
// q4ck's: the same bytes. Fewer than 4 pairs left: the others repeat pair
// s/2 (not stored). Loop instructions per pair and token: about 37 (q4ck 45).
// q4cm_range(x0 copy base (group 0), x3 K, x4 r0, x5 r1), r0 < r1, for the
// q8b_n vectors of q8b_quant_q4 (q8b_q4p). Saves x19-x28, d8-d15.
// ============================================================================

        .equ    Q4CM_PTR, 176                   // frame: pair codes / pair xs / xsum pointers
        .equ    Q4CM_SCR, 384                   // frame: F0..F3, G0..G3 per token (128 B)
        .equ    Q4CM_FRAME, Q4CM_SCR + 8 * 128

        .type q4cm_range, %function
q4cm_range:
        sub     sp, sp, #Q4CM_FRAME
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
        // pointers of pairs s/2 .. s/2+3 (past the last: pair s/2 again)
        // and of the xsum of tokens s .. s+7 (past B: token s again)
        adrp    x0, q8b_qx
        add     x0, x0, :lo12:q8b_qx
        adrp    x1, q8b_qs
        add     x1, x1, :lo12:q8b_qs
        adrp    x2, q8b_pxsum
        add     x2, x2, :lo12:q8b_pxsum
        lsr     x3, x20, #3                     // xsum bytes per vector
        add     x4, sp, #Q4CM_PTR
        lsl     x10, x20, #1                    // pair code stride 2K
        lsr     x11, x20, #2                    // pair scale stride K/4
        add     x12, x23, #1
        lsr     x12, x12, #1                    // pairs
        lsr     x13, x27, #1                    // pair s/2
        mov     x5, #0
12:
        add     x6, x13, x5
        cmp     x6, x12
        csel    x6, x13, x6, hs
        madd    x7, x6, x10, x0
        str     x7, [x4, x5, lsl #3]
        madd    x7, x6, x11, x1
        add     x8, x4, #32
        str     x7, [x8, x5, lsl #3]
        add     x5, x5, #1
        cmp     x5, #4
        b.lo    12b
        mov     x5, #0
14:
        add     x6, x27, x5
        cmp     x6, x23
        csel    x6, x27, x6, hs
        madd    x7, x6, x3, x2
        add     x8, x4, #128
        str     x7, [x8, x5, lsl #3]
        add     x5, x5, #1
        cmp     x5, #8
        b.lo    14b
        mov     x25, x28                        // group
13:
        movi    v2.16b, #0x0F

        // F0: sub-blocks 0 and 4 of every super-block
        ldp     x0, x1, [sp, #176]
        ldp     x2, x3, [sp, #192]
        ldp     x4, x5, [sp, #208]
        ldp     x6, x7, [sp, #224]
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
        ldp     q0, q1, [x16, #16]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #0]
        ldr     q9, [x1, #0]
        ldr     q10, [x2, #0]
        ldr     q11, [x3, #0]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #48]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #16]
        ldr     q9, [x1, #16]
        ldr     q10, [x2, #16]
        ldr     q11, [x3, #16]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #80]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #32]
        ldr     q9, [x1, #32]
        ldr     q10, [x2, #32]
        ldr     q11, [x3, #32]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #112]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #48]
        ldr     q9, [x1, #48]
        ldr     q10, [x2, #48]
        ldr     q11, [x3, #48]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldr     s3, [x16, #144]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        zip1    v12.4s, v3.4s, v3.4s            // r0 r0 r1 r1
        zip2    v13.4s, v3.4s, v3.4s            // r2 r2 r3 r3
        ldr     d14, [x4, #0]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v15.4s
        ldr     d14, [x5, #0]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v15.4s
        ldr     d14, [x6, #0]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v15.4s
        ldr     d14, [x7, #0]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v15.4s
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        ldp     q0, q1, [x16, #304]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #256]
        ldr     q9, [x1, #256]
        ldr     q10, [x2, #256]
        ldr     q11, [x3, #256]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #336]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #272]
        ldr     q9, [x1, #272]
        ldr     q10, [x2, #272]
        ldr     q11, [x3, #272]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #368]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #288]
        ldr     q9, [x1, #288]
        ldr     q10, [x2, #288]
        ldr     q11, [x3, #288]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #400]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #304]
        ldr     q9, [x1, #304]
        ldr     q10, [x2, #304]
        ldr     q11, [x3, #304]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldr     s3, [x16, #432]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        zip1    v12.4s, v3.4s, v3.4s            // r0 r0 r1 r1
        zip2    v13.4s, v3.4s, v3.4s            // r2 r2 r3 r3
        ldr     d14, [x4, #32]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v15.4s
        ldr     d14, [x5, #32]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v15.4s
        ldr     d14, [x6, #32]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v15.4s
        ldr     d14, [x7, #32]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v15.4s
        add     x0, x0, #512
        add     x4, x4, #64
        add     x1, x1, #512
        add     x5, x5, #64
        add     x2, x2, #512
        add     x6, x6, #64
        add     x3, x3, #512
        add     x7, x7, #64
        add     x16, x16, #592
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CM_SCR
        uzp1    v0.4s, v16.4s, v17.4s     // token 0, rows 0..3
        uzp2    v1.4s, v16.4s, v17.4s     // token 1
        str     q0, [x9, #0]
        str     q1, [x9, #128]
        uzp1    v0.4s, v18.4s, v19.4s     // token 2, rows 0..3
        uzp2    v1.4s, v18.4s, v19.4s     // token 3
        str     q0, [x9, #256]
        str     q1, [x9, #384]
        uzp1    v0.4s, v20.4s, v21.4s     // token 4, rows 0..3
        uzp2    v1.4s, v20.4s, v21.4s     // token 5
        str     q0, [x9, #512]
        str     q1, [x9, #640]
        uzp1    v0.4s, v22.4s, v23.4s     // token 6, rows 0..3
        uzp2    v1.4s, v22.4s, v23.4s     // token 7
        str     q0, [x9, #768]
        str     q1, [x9, #896]
        // F1: sub-blocks 1 and 5 of every super-block
        ldp     x0, x1, [sp, #176]
        ldp     x2, x3, [sp, #192]
        ldp     x4, x5, [sp, #208]
        ldp     x6, x7, [sp, #224]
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
        ldp     q0, q1, [x16, #16]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #64]
        ldr     q9, [x1, #64]
        ldr     q10, [x2, #64]
        ldr     q11, [x3, #64]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #48]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #80]
        ldr     q9, [x1, #80]
        ldr     q10, [x2, #80]
        ldr     q11, [x3, #80]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #80]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #96]
        ldr     q9, [x1, #96]
        ldr     q10, [x2, #96]
        ldr     q11, [x3, #96]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #112]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #112]
        ldr     q9, [x1, #112]
        ldr     q10, [x2, #112]
        ldr     q11, [x3, #112]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldr     s3, [x16, #148]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        zip1    v12.4s, v3.4s, v3.4s            // r0 r0 r1 r1
        zip2    v13.4s, v3.4s, v3.4s            // r2 r2 r3 r3
        ldr     d14, [x4, #8]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v15.4s
        ldr     d14, [x5, #8]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v15.4s
        ldr     d14, [x6, #8]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v15.4s
        ldr     d14, [x7, #8]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v15.4s
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        ldp     q0, q1, [x16, #304]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #320]
        ldr     q9, [x1, #320]
        ldr     q10, [x2, #320]
        ldr     q11, [x3, #320]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #336]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #336]
        ldr     q9, [x1, #336]
        ldr     q10, [x2, #336]
        ldr     q11, [x3, #336]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #368]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #352]
        ldr     q9, [x1, #352]
        ldr     q10, [x2, #352]
        ldr     q11, [x3, #352]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #400]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #368]
        ldr     q9, [x1, #368]
        ldr     q10, [x2, #368]
        ldr     q11, [x3, #368]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldr     s3, [x16, #436]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        zip1    v12.4s, v3.4s, v3.4s            // r0 r0 r1 r1
        zip2    v13.4s, v3.4s, v3.4s            // r2 r2 r3 r3
        ldr     d14, [x4, #40]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v15.4s
        ldr     d14, [x5, #40]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v15.4s
        ldr     d14, [x6, #40]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v15.4s
        ldr     d14, [x7, #40]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v15.4s
        add     x0, x0, #512
        add     x4, x4, #64
        add     x1, x1, #512
        add     x5, x5, #64
        add     x2, x2, #512
        add     x6, x6, #64
        add     x3, x3, #512
        add     x7, x7, #64
        add     x16, x16, #592
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CM_SCR
        uzp1    v0.4s, v16.4s, v17.4s     // token 0, rows 0..3
        uzp2    v1.4s, v16.4s, v17.4s     // token 1
        str     q0, [x9, #16]
        str     q1, [x9, #144]
        uzp1    v0.4s, v18.4s, v19.4s     // token 2, rows 0..3
        uzp2    v1.4s, v18.4s, v19.4s     // token 3
        str     q0, [x9, #272]
        str     q1, [x9, #400]
        uzp1    v0.4s, v20.4s, v21.4s     // token 4, rows 0..3
        uzp2    v1.4s, v20.4s, v21.4s     // token 5
        str     q0, [x9, #528]
        str     q1, [x9, #656]
        uzp1    v0.4s, v22.4s, v23.4s     // token 6, rows 0..3
        uzp2    v1.4s, v22.4s, v23.4s     // token 7
        str     q0, [x9, #784]
        str     q1, [x9, #912]
        // F2: sub-blocks 2 and 6 of every super-block
        ldp     x0, x1, [sp, #176]
        ldp     x2, x3, [sp, #192]
        ldp     x4, x5, [sp, #208]
        ldp     x6, x7, [sp, #224]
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
        ldp     q0, q1, [x16, #160]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #128]
        ldr     q9, [x1, #128]
        ldr     q10, [x2, #128]
        ldr     q11, [x3, #128]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #192]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #144]
        ldr     q9, [x1, #144]
        ldr     q10, [x2, #144]
        ldr     q11, [x3, #144]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #224]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #160]
        ldr     q9, [x1, #160]
        ldr     q10, [x2, #160]
        ldr     q11, [x3, #160]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #256]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #176]
        ldr     q9, [x1, #176]
        ldr     q10, [x2, #176]
        ldr     q11, [x3, #176]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldr     s3, [x16, #288]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        zip1    v12.4s, v3.4s, v3.4s            // r0 r0 r1 r1
        zip2    v13.4s, v3.4s, v3.4s            // r2 r2 r3 r3
        ldr     d14, [x4, #16]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v15.4s
        ldr     d14, [x5, #16]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v15.4s
        ldr     d14, [x6, #16]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v15.4s
        ldr     d14, [x7, #16]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v15.4s
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        ldp     q0, q1, [x16, #448]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #384]
        ldr     q9, [x1, #384]
        ldr     q10, [x2, #384]
        ldr     q11, [x3, #384]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #480]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #400]
        ldr     q9, [x1, #400]
        ldr     q10, [x2, #400]
        ldr     q11, [x3, #400]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #512]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #416]
        ldr     q9, [x1, #416]
        ldr     q10, [x2, #416]
        ldr     q11, [x3, #416]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #544]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v4.16b, v2.16b
        and     v5.16b, v5.16b, v2.16b
        ldr     q8, [x0, #432]
        ldr     q9, [x1, #432]
        ldr     q10, [x2, #432]
        ldr     q11, [x3, #432]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldr     s3, [x16, #576]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        zip1    v12.4s, v3.4s, v3.4s            // r0 r0 r1 r1
        zip2    v13.4s, v3.4s, v3.4s            // r2 r2 r3 r3
        ldr     d14, [x4, #48]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v15.4s
        ldr     d14, [x5, #48]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v15.4s
        ldr     d14, [x6, #48]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v15.4s
        ldr     d14, [x7, #48]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v15.4s
        add     x0, x0, #512
        add     x4, x4, #64
        add     x1, x1, #512
        add     x5, x5, #64
        add     x2, x2, #512
        add     x6, x6, #64
        add     x3, x3, #512
        add     x7, x7, #64
        add     x16, x16, #592
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CM_SCR
        uzp1    v0.4s, v16.4s, v17.4s     // token 0, rows 0..3
        uzp2    v1.4s, v16.4s, v17.4s     // token 1
        str     q0, [x9, #32]
        str     q1, [x9, #160]
        uzp1    v0.4s, v18.4s, v19.4s     // token 2, rows 0..3
        uzp2    v1.4s, v18.4s, v19.4s     // token 3
        str     q0, [x9, #288]
        str     q1, [x9, #416]
        uzp1    v0.4s, v20.4s, v21.4s     // token 4, rows 0..3
        uzp2    v1.4s, v20.4s, v21.4s     // token 5
        str     q0, [x9, #544]
        str     q1, [x9, #672]
        uzp1    v0.4s, v22.4s, v23.4s     // token 6, rows 0..3
        uzp2    v1.4s, v22.4s, v23.4s     // token 7
        str     q0, [x9, #800]
        str     q1, [x9, #928]
        // F3: sub-blocks 3 and 7 of every super-block
        ldp     x0, x1, [sp, #176]
        ldp     x2, x3, [sp, #192]
        ldp     x4, x5, [sp, #208]
        ldp     x6, x7, [sp, #224]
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
        ldp     q0, q1, [x16, #160]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #192]
        ldr     q9, [x1, #192]
        ldr     q10, [x2, #192]
        ldr     q11, [x3, #192]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #192]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #208]
        ldr     q9, [x1, #208]
        ldr     q10, [x2, #208]
        ldr     q11, [x3, #208]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #224]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #224]
        ldr     q9, [x1, #224]
        ldr     q10, [x2, #224]
        ldr     q11, [x3, #224]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #256]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #240]
        ldr     q9, [x1, #240]
        ldr     q10, [x2, #240]
        ldr     q11, [x3, #240]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldr     s3, [x16, #292]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        zip1    v12.4s, v3.4s, v3.4s            // r0 r0 r1 r1
        zip2    v13.4s, v3.4s, v3.4s            // r2 r2 r3 r3
        ldr     d14, [x4, #24]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v15.4s
        ldr     d14, [x5, #24]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v15.4s
        ldr     d14, [x6, #24]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v15.4s
        ldr     d14, [x7, #24]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v15.4s
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        ldp     q0, q1, [x16, #448]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #448]
        ldr     q9, [x1, #448]
        ldr     q10, [x2, #448]
        ldr     q11, [x3, #448]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #480]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #464]
        ldr     q9, [x1, #464]
        ldr     q10, [x2, #464]
        ldr     q11, [x3, #464]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #512]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #480]
        ldr     q9, [x1, #480]
        ldr     q10, [x2, #480]
        ldr     q11, [x3, #480]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldp     q0, q1, [x16, #544]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2,3
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        ldr     q8, [x0, #496]
        ldr     q9, [x1, #496]
        ldr     q10, [x2, #496]
        ldr     q11, [x3, #496]
        smmla   v24.4s, v4.16b, v8.16b
        smmla   v25.4s, v5.16b, v8.16b
        smmla   v26.4s, v4.16b, v9.16b
        smmla   v27.4s, v5.16b, v9.16b
        smmla   v28.4s, v4.16b, v10.16b
        smmla   v29.4s, v5.16b, v10.16b
        smmla   v30.4s, v4.16b, v11.16b
        smmla   v31.4s, v5.16b, v11.16b
        ldr     s3, [x16, #580]          // sc of the sub-block, rows 0..3
        uxtl    v3.8h, v3.8b
        uxtl    v3.4s, v3.4h
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v6.4s             // sc * d
        zip1    v12.4s, v3.4s, v3.4s            // r0 r0 r1 r1
        zip2    v13.4s, v3.4s, v3.4s            // r2 r2 r3 r3
        ldr     d14, [x4, #56]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v24.4s, v24.4s
        fmla    v16.4s, v24.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v25.4s, v25.4s
        fmla    v17.4s, v25.4s, v15.4s
        ldr     d14, [x5, #56]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v26.4s, v26.4s
        fmla    v18.4s, v26.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v27.4s, v27.4s
        fmla    v19.4s, v27.4s, v15.4s
        ldr     d14, [x6, #56]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v28.4s, v28.4s
        fmla    v20.4s, v28.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v29.4s, v29.4s
        fmla    v21.4s, v29.4s, v15.4s
        ldr     d14, [x7, #56]
        dup     v14.2d, v14.d[0]                // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s          // * xs_j
        scvtf   v30.4s, v30.4s
        fmla    v22.4s, v30.4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s          // * xs_j
        scvtf   v31.4s, v31.4s
        fmla    v23.4s, v31.4s, v15.4s
        add     x0, x0, #512
        add     x4, x4, #64
        add     x1, x1, #512
        add     x5, x5, #64
        add     x2, x2, #512
        add     x6, x6, #64
        add     x3, x3, #512
        add     x7, x7, #64
        add     x16, x16, #592
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CM_SCR
        uzp1    v0.4s, v16.4s, v17.4s     // token 0, rows 0..3
        uzp2    v1.4s, v16.4s, v17.4s     // token 1
        str     q0, [x9, #48]
        str     q1, [x9, #176]
        uzp1    v0.4s, v18.4s, v19.4s     // token 2, rows 0..3
        uzp2    v1.4s, v18.4s, v19.4s     // token 3
        str     q0, [x9, #304]
        str     q1, [x9, #432]
        uzp1    v0.4s, v20.4s, v21.4s     // token 4, rows 0..3
        uzp2    v1.4s, v20.4s, v21.4s     // token 5
        str     q0, [x9, #560]
        str     q1, [x9, #688]
        uzp1    v0.4s, v22.4s, v23.4s     // token 6, rows 0..3
        uzp2    v1.4s, v22.4s, v23.4s     // token 7
        str     q0, [x9, #816]
        str     q1, [x9, #944]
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
        add     x9, sp, #Q4CM_SCR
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
        add     x9, sp, #Q4CM_SCR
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
        add     x9, sp, #Q4CM_SCR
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
        add     x9, sp, #Q4CM_SCR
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
        add     x11, sp, #Q4CM_SCR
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
        add     sp, sp, #Q4CM_FRAME
        ret
        .size q4cm_range, . - q4cm_range

// ============================================================================
// q4kpm.inc -- q4kb_range's kernel (smmla, 4 rows x 4 vectors per tile) on
// the file layout, for i8mm CPUs that keep it (--fast-prompt, and the Q4
// selections that make no q4il copy). Included by matmul.s after q4kp.inc.
//
// Per super-block the four rows' headers are decoded once into a frame table
// in the order q4kb reads from the copy (sc, m per sub-block pair, rows 0..3;
// d and dmin rows 0..3), and each 8-column chunk of codes is gathered from
// the four rows (8 bytes each). Everything else is q4kb_range's, so the bytes
// are q4kb_range's (and q4kp_range's, x86 q4kf's).
// ============================================================================

        .global q4kpm_range

        .equ    Q4KM_TAB, 0                     // [sc_j r0..3] j = 0..7, [m_j r0..3]
        .equ    Q4KM_DD, 64                     // fp16 d r0..3, dmin r0..3
        .equ    Q4KM_FRAME, 96

// Row r's header at [x13] -> v<v> = [sc_0..7, m_0..7] (bytes). v30 = the
// shift counts 0, -2, .., -14 (int16), v31 = 0x0F bytes. Temps w14, v2-v7.
.macro  Q4KMHDR v
        ldr     d2, [x13, #4]
        ldr     w14, [x13, #12]
        ushr    v3.8b, v2.8b, #4                // m_j low 4 bits
        and     v2.8b, v2.8b, v31.8b            // sc_j low 4 bits
        dup     v4.8h, w14
        lsr     w14, w14, #16
        dup     v5.8h, w14
        ushl    v4.8h, v4.8h, v30.8h            // >> 2j
        ushl    v5.8h, v5.8h, v30.8h
        movi    v6.8h, #3
        and     v4.16b, v4.16b, v6.16b
        and     v5.16b, v5.16b, v6.16b
        shl     v4.8h, v4.8h, #4
        shl     v5.8h, v5.8h, #4
        xtn     v4.8b, v4.8h
        xtn     v5.8b, v5.8h
        orr     v2.8b, v2.8b, v4.8b             // sc_j
        orr     v3.8b, v3.8b, v5.8b             // m_j
        mov     v\v\().d[0], v2.d[0]
        mov     v\v\().d[1], v3.d[0]
.endm

// One chunk (8 columns) of a sub-block pair: the four rows' 8 code bytes at
// offset x15 (then x15 += 8), activations as Q4KBCHUNK.
.macro  Q4KMCHUNK m
        ldr     d2, [x27, x15]
        ldr     d0, [x28, x15]
        ldr     d3, [x2, x15]
        ldr     d1, [x26, x15]
        add     x15, x15, #8
        mov     v2.d[1], v0.d[0]                // rows 0,1: 8 packed bytes each
        mov     v3.d[1], v1.d[0]                // rows 2,3
        and     v4.16b, v2.16b, v31.16b         // low nibbles: sub-block 2p
        and     v5.16b, v3.16b, v31.16b
        ushr    v2.16b, v2.16b, #4              // high nibbles: sub-block 2p+1
        ushr    v3.16b, v3.16b, #4
        ldr     q6, [x16, #(16 * \m)]
        ldr     q7, [x17, #(16 * \m)]
        ldr     q16, [x16, #(64 + 16 * \m)]
        ldr     q17, [x17, #(64 + 16 * \m)]
        smmla   v8.4s, v4.16b, v6.16b
        smmla   v9.4s, v5.16b, v6.16b
        smmla   v10.4s, v4.16b, v7.16b
        smmla   v11.4s, v5.16b, v7.16b
        smmla   v12.4s, v2.16b, v16.16b
        smmla   v13.4s, v3.16b, v16.16b
        smmla   v14.4s, v2.16b, v17.16b
        smmla   v15.4s, v3.16b, v17.16b
.endm

// ----------------------------------------------------------------------------
// q4kpm_range (x0 W (file layout), x3 K, x4 r0, x5 r1): rows [r0, r1) of every
// vector of the chunk (q8b_n, q8b_out). Saves x19-x28, d8-d15. Rows past r1 - 1
// of a 4-row group read row r1 - 1 (not stored).
// ----------------------------------------------------------------------------
        .type q4kpm_range, %function
q4kpm_range:
        cmp     x4, x5
        b.hs    99f
        stp     x19, x20, [sp, #-160]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        stp     x27, x28, [sp, #64]
        stp     d8, d9, [sp, #80]
        stp     d10, d11, [sp, #96]
        stp     d12, d13, [sp, #112]
        stp     d14, d15, [sp, #128]
        sub     sp, sp, #Q4KM_FRAME
        lsr     x9, x3, #8                      // super-blocks
        lsr     x6, x3, #1
        add     x6, x6, x3, lsr #4              // row stride
        lsr     x7, x4, #2                      // g
        add     x8, x5, #3
        lsr     x8, x8, #2                      // g_end
        adrp    x25, q8b_n
        ldr     x25, [x25, :lo12:q8b_n]         // B
        add     x10, x25, #1
        lsr     x10, x10, #1                    // pairs
        movi    v31.16b, #0x0F
        adrp    x12, q4k_sh
        ldr     q30, [x12, :lo12:q4k_sh]        // 0, -2, .., -14 (int16)
1:
        mov     x11, #0                         // pair A
2:
        add     x24, x11, #1                    // pair B (A again past the end)
        cmp     x24, x10
        csel    x24, x11, x24, hs
        lsl     x12, x3, #1                     // pair code stride
        lsr     x13, x3, #4                     // pair scale stride
        lsr     x14, x3, #1                     // pair sum stride
        adrp    x16, q4kb_px
        add     x16, x16, :lo12:q4kb_px
        madd    x17, x24, x12, x16
        madd    x16, x11, x12, x16
        adrp    x19, q4kb_ps
        add     x19, x19, :lo12:q4kb_ps
        madd    x20, x24, x13, x19
        madd    x19, x11, x13, x19
        adrp    x21, q4kb_pb
        add     x21, x21, :lo12:q4kb_pb
        madd    x22, x24, x14, x21
        madd    x21, x11, x14, x21
        // the group's rows (clamped to r1 - 1)
        sub     x14, x5, #1
        lsl     x12, x7, #2
        cmp     x12, x14
        csel    x13, x12, x14, ls
        madd    x27, x13, x6, x0
        add     x12, x12, #1
        cmp     x12, x14
        csel    x13, x12, x14, ls
        madd    x28, x13, x6, x0
        add     x12, x12, #1
        cmp     x12, x14
        csel    x13, x12, x14, ls
        madd    x2, x13, x6, x0
        add     x12, x12, #1
        cmp     x12, x14
        csel    x13, x12, x14, ls
        madd    x26, x13, x6, x0
        movi    v18.4s, #0
        movi    v19.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        mov     x15, #0                         // code offset in the rows
        mov     x23, x9
3:
        // the four headers -> frame table (st4 of the rows' [sc_0..7, m_0..7]:
        // [sc_j r0..3] for j = 0..7, then [m_j r0..3]) and [d r0..3, dmin r0..3]
        lsr     x12, x15, #3
        add     x12, x12, x3, lsr #1            // header offset: K/2 + 16 sb
        add     x13, x27, x12
        ld1     {v0.s}[0], [x13]                // fp16 d, dmin of row 0
        Q4KMHDR 20
        add     x13, x28, x12
        ld1     {v0.s}[1], [x13]
        Q4KMHDR 21
        add     x13, x2, x12
        ld1     {v0.s}[2], [x13]
        Q4KMHDR 22
        add     x13, x26, x12
        ld1     {v0.s}[3], [x13]
        Q4KMHDR 23
        mov     x13, sp
        st4     {v20.16b, v21.16b, v22.16b, v23.16b}, [x13]
        uzp1    v1.8h, v0.8h, v0.8h             // d r0..3
        uzp2    v2.8h, v0.8h, v0.8h             // dmin r0..3
        mov     v1.d[1], v2.d[0]
        str     q1, [sp, #Q4KM_DD]
        movi    v20.4s, #0                      // sum m_j * S_j
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v24.4s, #0                      // sum sc_j * T_j
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        mov     x12, sp                         // table: sub-block pair 0
        mov     x1, #4
4:
        movi    v8.4s, #0
        movi    v9.4s, #0
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        Q4KMCHUNK 0
        Q4KMCHUNK 1
        Q4KMCHUNK 2
        Q4KMCHUNK 3
        ldr     d0, [x12]                       // sc lo, sc hi (rows 0..3)
        ldr     d1, [x12, #32]                  // m lo, m hi
        add     x12, x12, #8
        mov     v0.d[1], v1.d[0]
        uxtl    v1.8h, v0.8b
        uxtl2   v2.8h, v0.16b
        zip1    v3.8h, v1.8h, v1.8h             // sc lo: r0 r0 r1 r1 r2 r2 r3 r3
        uxtl    v4.4s, v3.4h
        uxtl2   v5.4s, v3.8h
        mla     v24.4s, v8.4s, v4.4s
        mla     v25.4s, v9.4s, v5.4s
        mla     v26.4s, v10.4s, v4.4s
        mla     v27.4s, v11.4s, v5.4s
        zip2    v3.8h, v1.8h, v1.8h             // sc hi
        uxtl    v4.4s, v3.4h
        uxtl2   v5.4s, v3.8h
        mla     v24.4s, v12.4s, v4.4s
        mla     v25.4s, v13.4s, v5.4s
        mla     v26.4s, v14.4s, v4.4s
        mla     v27.4s, v15.4s, v5.4s
        ldp     q6, q7, [x21], #32              // S of pair A: low, high
        ldp     q16, q17, [x22], #32            // pair B
        zip1    v3.8h, v2.8h, v2.8h             // m lo
        uxtl    v4.4s, v3.4h
        uxtl2   v5.4s, v3.8h
        mla     v20.4s, v4.4s, v6.4s
        mla     v21.4s, v5.4s, v6.4s
        mla     v22.4s, v4.4s, v16.4s
        mla     v23.4s, v5.4s, v16.4s
        zip2    v3.8h, v2.8h, v2.8h             // m hi
        uxtl    v4.4s, v3.4h
        uxtl2   v5.4s, v3.8h
        mla     v20.4s, v4.4s, v7.4s
        mla     v21.4s, v5.4s, v7.4s
        mla     v22.4s, v4.4s, v17.4s
        mla     v23.4s, v5.4s, v17.4s
        add     x16, x16, #128
        add     x17, x17, #128
        subs    x1, x1, #1
        b.ne    4b

        ldr     q0, [sp, #Q4KM_DD]              // fp16 d rows 0..3, dmin rows 0..3
        fcvtl   v1.4s, v0.4h
        fcvtl2  v2.4s, v0.8h
        zip1    v3.4s, v1.4s, v1.4s             // d: r0 r0 r1 r1
        zip2    v4.4s, v1.4s, v1.4s             // d: r2 r2 r3 r3
        zip1    v5.4s, v2.4s, v2.4s             // dmin
        zip2    v6.4s, v2.4s, v2.4s
        ldr     q7, [x19], #16                  // xs of pair A: t0 t1 t0 t1
        ldr     q16, [x20], #16                 // pair B
        fmul    v8.4s, v3.4s, v7.4s
        fmul    v9.4s, v4.4s, v7.4s
        fmul    v10.4s, v3.4s, v16.4s
        fmul    v11.4s, v4.4s, v16.4s
        scvtf   v24.4s, v24.4s
        scvtf   v25.4s, v25.4s
        scvtf   v26.4s, v26.4s
        scvtf   v27.4s, v27.4s
        fmla    v18.4s, v24.4s, v8.4s
        fmla    v19.4s, v25.4s, v9.4s
        fmla    v28.4s, v26.4s, v10.4s
        fmla    v29.4s, v27.4s, v11.4s
        fmul    v8.4s, v5.4s, v7.4s
        fmul    v9.4s, v6.4s, v7.4s
        fmul    v10.4s, v5.4s, v16.4s
        fmul    v11.4s, v6.4s, v16.4s
        scvtf   v20.4s, v20.4s
        scvtf   v21.4s, v21.4s
        scvtf   v22.4s, v22.4s
        scvtf   v23.4s, v23.4s
        fmls    v18.4s, v20.4s, v8.4s
        fmls    v19.4s, v21.4s, v9.4s
        fmls    v28.4s, v22.4s, v10.4s
        fmls    v29.4s, v23.4s, v11.4s
        subs    x23, x23, #1
        b.ne    3b

        uzp1    v0.4s, v18.4s, v19.4s           // A t0, rows 0..3
        uzp2    v1.4s, v18.4s, v19.4s           // A t1
        uzp1    v2.4s, v28.4s, v29.4s           // B t0
        uzp2    v3.4s, v28.4s, v29.4s           // B t1
        movz    w1, #0x7FC0, lsl #16
        dup     v6.4s, w1
        movz    w1, #0xFFC0, lsl #16
        dup     v7.4s, w1
        Q4KBNAN 0
        Q4KBNAN 1
        Q4KBNAN 2
        Q4KBNAN 3
        lsl     x1, x11, #1
        Q4KBST  0
        lsl     x1, x11, #1
        add     x1, x1, #1
        Q4KBST  1
        cmp     x24, x11
        b.eq    5f
        lsl     x1, x24, #1
        Q4KBST  2
        lsl     x1, x24, #1
        add     x1, x1, #1
        Q4KBST  3
5:
        add     x11, x11, #2
        cmp     x11, x10
        b.lo    2b
        add     x7, x7, #1
        cmp     x7, x8
        b.lo    1b
        add     sp, sp, #Q4KM_FRAME
        ldp     d14, d15, [sp, #128]
        ldp     d12, d13, [sp, #112]
        ldp     d10, d11, [sp, #96]
        ldp     d8, d9, [sp, #80]
        ldp     x27, x28, [sp, #64]
        ldp     x25, x26, [sp, #48]
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #160
99:
        ret
        .size q4kpm_range, . - q4kpm_range

// ============================================================================
// q4kb.inc -- prompt chunks against Q4_K matrices with i8mm (run-time
// selection build; included by matmul.s after q4il.inc). See DESIGN.md
// "Prompt chunks with Q4_K matrices (q4kb)".
//
// While q4kb_on is set (q8b_pf_q4: i8mm, the q4il copies, Q4_K weights, no
// --no-q4k-batch), q8b_quant also quantizes each input of a chunk with one
// scale per 256 values (q4kb_quant, llama.cpp's q8_K shape), and
// matmul_q8_0_range sends every registered Q4_K matrix to q4kb_range: 4 rows
// x 4 vectors per tile, the 4-bit codes unpacked once and used for four
// vectors, smmla for the code x activation totals, the 6-bit scales and mins
// applied in integer arithmetic per super-block:
//
//   row = sum over super-blocks of
//         float(sum_j sc_j * T_j) * fl(d * xs)  (fmla)
//       - float(sum_j m_j * S_j)  * fl(dmin * xs) (fmls)
//
// T_j = sum of the sub-block's unsigned codes times the activation codes,
// S_j = sum of its activation codes, xs = the super-block's activation scale.
// Every (row, vector) runs that sequence on its own, so the bytes do not
// depend on the tile, the thread count or the chunk. They differ from the
// one-vector kernels' (other activation scales), as llama.cpp's do.
//
// Activation layout per pair of vectors (t0, t1), as q8b_quant's:
//   q4kb_px: per 32-column block [t0 c0|t1 c0][t0 c1|t1 c1][t0 c2|t1 c2]
//            [t0 c3|t1 c3] (64 bytes; c = 8 columns), the smmla operands
//   q4kb_ps: per super-block [xs_t0, xs_t1, xs_t0, xs_t1] (f32)
//   q4kb_pb: per block [S_t0, S_t1, S_t0, S_t1] (i32)
// An odd B pairs its last vector with itself. A group's scales are widened
// once for all its pairs (576 B per super-block on the stack).
// ============================================================================

        .global q4kb_on
        .global q4kb_mm
        .global q4kb_i8
        .global q4kb_range
        .global q4kb_quant

// ----------------------------------------------------------------------------
// q4kb_quant(x0 const float *x, x1 K, x2 s, x3 B): vector s into its half of
// pair s / 2 (both halves for the last vector of an odd B). K not a multiple
// of 256: nothing. Thread-safe for distinct s. Clobbers x0, x4-x17, v0-v7,
// v16-v31.
// ----------------------------------------------------------------------------
        .type q4kb_quant, %function
q4kb_quant:
        tst     x1, #255
        b.ne    9f
        lsr     x10, x1, #8                     // super-blocks
        lsr     x4, x2, #1                      // pair
        lsl     x11, x1, #1                     // pair code stride = 2K
        adrp    x12, q4kb_px
        add     x12, x12, :lo12:q4kb_px
        madd    x11, x4, x11, x12               // pair codes
        lsr     x12, x1, #4                     // pair scale stride = K/16
        adrp    x13, q4kb_ps
        add     x13, x13, :lo12:q4kb_ps
        madd    x12, x4, x12, x13               // pair scales
        lsr     x13, x1, #1                     // pair sum stride = K/2
        adrp    x14, q4kb_pb
        add     x14, x14, :lo12:q4kb_pb
        madd    x13, x4, x13, x14               // pair sums
        and     x4, x2, #1                      // half
        add     x5, x2, #1                      // both halves: last of an odd B
        cmp     x5, x3
        cset    x5, eq
        tst     x3, #1
        csel    x5, x5, xzr, ne
        adrp    x14, .Lq4kbc
        add     x14, x14, :lo12:.Lq4kbc
        ldr     s25, [x14, #0]                  // 1/127
        ldr     s26, [x14, #4]                  // 127.0
        movi    v27.16b, #0x81                  // int8 -127
        movi    v28.4s, #0x4F, lsl #24          // 2^31
        movi    v29.4s, #0x80, lsl #24
        mov     x9, #0                          // super-block
1:
        cmp     x9, x10
        b.hs    9f
        mov     x14, x0
        movi    v24.4s, #0                      // max |x| over 256 values
        mov     x15, #8
2:
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x14], #64
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x14], #64
        fabs    v16.4s, v0.4s
        fabs    v17.4s, v1.4s
        fabs    v18.4s, v2.4s
        fabs    v19.4s, v3.4s
        fabs    v20.4s, v4.4s
        fabs    v21.4s, v5.4s
        fabs    v22.4s, v6.4s
        fabs    v23.4s, v7.4s
        MAXSEL  v16, v17, v30
        MAXSEL  v18, v19, v30
        MAXSEL  v20, v21, v30
        MAXSEL  v22, v23, v30
        MAXSEL  v16, v18, v30
        MAXSEL  v20, v22, v30
        MAXSEL  v16, v20, v30
        MAXSEL  v24, v16, v30
        subs    x15, x15, #1
        b.ne    2b
        ext     v17.16b, v24.16b, v24.16b, #8
        MAXSEL  v24, v17, v30
        mov     s17, v24.s[1]
        fcmp    s24, s17
        fcsel   s24, s24, s17, gt               // max |x|
        fmul    s31, s24, s25                   // xs
        movi    d30, #0
        fcmp    s24, #0.0
        b.le    3f
        fdiv    s30, s26, s24                   // 127 / max
3:
        add     x15, x12, x9, lsl #4            // this super-block's scales
        str     s31, [x15, x4, lsl #2]
        add     x16, x15, #8
        str     s31, [x16, x4, lsl #2]
        cbz     x5, 4f
        dup     v31.4s, v31.s[0]                // odd B: all four lanes
        str     q31, [x15]
4:
        mov     x15, #0                         // block of the super-block
5:
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
        fmul    v0.4s, v0.4s, v30.s[0]
        fmul    v1.4s, v1.4s, v30.s[0]
        fmul    v2.4s, v2.4s, v30.s[0]
        fmul    v3.4s, v3.4s, v30.s[0]
        fmul    v4.4s, v4.4s, v30.s[0]
        fmul    v5.4s, v5.4s, v30.s[0]
        fmul    v6.4s, v6.4s, v30.s[0]
        fmul    v7.4s, v7.4s, v30.s[0]
        CVT_X86 v16, v0
        CVT_X86 v17, v1
        CVT_X86 v18, v2
        CVT_X86 v19, v3
        CVT_X86 v20, v4
        CVT_X86 v21, v5
        CVT_X86 v22, v6
        CVT_X86 v23, v7
        sqxtn   v0.4h, v16.4s
        sqxtn2  v0.8h, v17.4s
        sqxtn   v1.4h, v18.4s
        sqxtn2  v1.8h, v19.4s
        sqxtn   v2.4h, v20.4s
        sqxtn2  v2.8h, v21.4s
        sqxtn   v3.4h, v22.4s
        sqxtn2  v3.8h, v23.4s
        sqxtn   v4.8b, v0.8h
        sqxtn2  v4.16b, v1.8h
        sqxtn   v5.8b, v2.8h
        sqxtn2  v5.16b, v3.8h
        smax    v4.16b, v4.16b, v27.16b
        smax    v5.16b, v5.16b, v27.16b
        add     x16, x15, x9, lsl #3            // block index in the row
        add     x6, x11, x16, lsl #6            // block in the pair
        add     x7, x6, x4, lsl #3              // this half
        st1     {v4.d}[0], [x7]
        add     x17, x7, #16
        st1     {v4.d}[1], [x17]
        add     x17, x7, #32
        st1     {v5.d}[0], [x17]
        add     x17, x7, #48
        st1     {v5.d}[1], [x17]
        saddlv  h6, v4.16b                      // S = sum of the 32 codes
        saddlv  h7, v5.16b
        smov    w17, v6.h[0]
        smov    w8, v7.h[0]
        add     w17, w17, w8
        add     x7, x13, x16, lsl #4            // this block's sums
        str     w17, [x7, x4, lsl #2]
        add     x8, x7, #8
        str     w17, [x8, x4, lsl #2]
        cbz     x5, 6f
        add     x17, x6, #8                     // odd B: the other half too
        st1     {v4.d}[0], [x17]
        add     x17, x6, #24
        st1     {v4.d}[1], [x17]
        add     x17, x6, #40
        st1     {v5.d}[0], [x17]
        add     x17, x6, #56
        st1     {v5.d}[1], [x17]
        ldr     w17, [x7, x4, lsl #2]
        dup     v6.4s, w17
        str     q6, [x7]
6:
        add     x15, x15, #1
        cmp     x15, #8
        b.lo    5b
        add     x9, x9, #1
        b       1b
9:
        ret
        .size q4kb_quant, . - q4kb_quant

// Store v<v> (rows 4g..4g+3 of vector t = x1) to q8b_out[t] within [r0, r1)
// if t < B (x25). x7 = g, x4 r0, x5 r1. Clobbers x1, x2, x26.
.macro  Q4KBST v
        cmp     x1, x25
        b.hs    89f
        adrp    x2, q8b_out
        add     x2, x2, :lo12:q8b_out
        ldr     x2, [x2, x1, lsl #3]
        lsl     x26, x7, #2                     // first row
        add     x2, x2, x26, lsl #2
        cmp     x26, x4
        b.lo    81f
        add     x1, x26, #4
        cmp     x1, x5
        b.hi    81f
        str     q\v, [x2]
        b       89f
81:
        .irp    l, 0, 1, 2, 3
        add     x1, x26, #\l
        cmp     x1, x4
        b.lo    82f
        cmp     x1, x5
        b.hs    82f
        add     x1, x2, #(4 * \l)
        st1     {v\v\().s}[\l], [x1]
82:
        .endr
89:
.endm

// A64 default NaN -> the x86 one (v6 / v7 hold them; v16 scratch).
.macro  Q4KBNAN v
        cmeq    v16.4s, v\v\().4s, v6.4s
        bit     v\v\().16b, v7.16b, v16.16b
.endm

// One chunk (8 columns) of a pair: code vectors 2m, 2m+1 at x15, the low
// sub-block's activations at x16 / x17 (+16m), the high one's at +64.
.macro  Q4KBCHUNK m
        ldp     q0, q1, [x15, #(32 * \m)]
        zip1    v2.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v3.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v2.16b, v31.16b         // low nibbles: sub-block 2p
        and     v5.16b, v3.16b, v31.16b
        ushr    v2.16b, v2.16b, #4              // high nibbles: sub-block 2p+1
        ushr    v3.16b, v3.16b, #4
        ldr     q6, [x16, #(16 * \m)]
        ldr     q7, [x17, #(16 * \m)]
        ldr     q16, [x16, #(64 + 16 * \m)]
        ldr     q17, [x17, #(64 + 16 * \m)]
        smmla   v8.4s, v4.16b, v6.16b           // low: rows 0,1 x pair A
        smmla   v9.4s, v5.16b, v6.16b           // low: rows 2,3 x A
        smmla   v10.4s, v4.16b, v7.16b          // low: rows 0,1 x B
        smmla   v11.4s, v5.16b, v7.16b          // low: rows 2,3 x B
        smmla   v12.4s, v2.16b, v16.16b         // high: rows 0,1 x A
        smmla   v13.4s, v3.16b, v16.16b
        smmla   v14.4s, v2.16b, v17.16b
        smmla   v15.4s, v3.16b, v17.16b
.endm

// ----------------------------------------------------------------------------
// q4kb_range (x0 q4il copy (group 0), x3 K, x4 r0, x5 r1): rows [r0, r1) of
// every vector of the chunk (q8b_n, q8b_out). Saves x19-x26, d8-d15.
// F (per super-block, per (row, vector)): pair A v18 (rows 0,1) v19 (rows
// 2,3), pair B v28 / v29; lanes [r t0, r t1, r+1 t0, r+1 t1].
// ----------------------------------------------------------------------------
        .type q4kb_range, %function
q4kb_range:
        cmp     x4, x5
        b.hs    99f
        stp     x19, x20, [sp, #-128]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        stp     d8, d9, [sp, #64]
        stp     d10, d11, [sp, #80]
        stp     d12, d13, [sp, #96]
        stp     d14, d15, [sp, #112]
        lsr     x9, x3, #8                      // super-blocks
        mov     x6, #592
        mul     x6, x9, x6                      // group stride
        lsr     x7, x4, #2                      // g
        add     x8, x5, #3
        lsr     x8, x8, #2                      // g_end
        adrp    x25, q8b_n
        ldr     x25, [x25, :lo12:q8b_n]         // B
        add     x10, x25, #1
        lsr     x10, x10, #1                    // pairs
        lsl     x12, x3, #1                     // pair code stride
        lsr     x13, x3, #4                     // pair scale stride
        lsr     x14, x3, #1                     // pair sum stride
        movi    v31.16b, #0x0F
        mov     x1, #576
        mul     x1, x9, x1
        sub     sp, sp, x1                      // the group's scale table
1:
        // the group's scales, once for all its vector pairs
        madd    x2, x7, x6, x0
        mov     x26, sp
        mov     x1, x9
71:
        ldr     q0, [x2], #16                   // fp16 d rows 0..3, dmin rows 0..3
        fcvtl   v1.4s, v0.4h
        fcvtl2  v2.4s, v0.8h
        zip1    v3.4s, v1.4s, v1.4s             // d: r0 r0 r1 r1
        zip2    v4.4s, v1.4s, v1.4s             // d: r2 r2 r3 r3
        zip1    v5.4s, v2.4s, v2.4s             // dmin
        zip2    v6.4s, v2.4s, v2.4s
        stp     q3, q4, [x26], #32
        stp     q5, q6, [x26], #32
        mov     x13, #4
72:
        ldr     q0, [x2, #128]                  // sc lo, sc hi, m lo, m hi (rows 0..3)
        uxtl    v1.8h, v0.8b
        uxtl2   v2.8h, v0.16b
        zip1    v3.8h, v1.8h, v1.8h             // sc lo: r0 r0 r1 r1 r2 r2 r3 r3
        uxtl    v4.4s, v3.4h
        uxtl2   v5.4s, v3.8h
        stp     q4, q5, [x26], #32
        zip2    v3.8h, v1.8h, v1.8h             // sc hi
        uxtl    v4.4s, v3.4h
        uxtl2   v5.4s, v3.8h
        stp     q4, q5, [x26], #32
        zip1    v3.8h, v2.8h, v2.8h             // m lo
        uxtl    v4.4s, v3.4h
        uxtl2   v5.4s, v3.8h
        stp     q4, q5, [x26], #32
        zip2    v3.8h, v2.8h, v2.8h             // m hi
        uxtl    v4.4s, v3.4h
        uxtl2   v5.4s, v3.8h
        stp     q4, q5, [x26], #32
        add     x2, x2, #144
        subs    x13, x13, #1
        b.ne    72b
        subs    x1, x1, #1
        b.ne    71b
        lsr     x13, x3, #4                     // pair scale stride
        mov     x11, #0                         // pair A
2:
        mov     x26, sp
        add     x24, x11, #1                    // pair B (A again past the end)
        cmp     x24, x10
        csel    x24, x11, x24, hs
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
        madd    x15, x7, x6, x0                 // group
        movi    v18.4s, #0
        movi    v19.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        mov     x23, x9
3:
        mov     x2, x26                         // super-block's table: d, dmin
        add     x26, x26, #64
        add     x15, x15, #16
        movi    v20.4s, #0                      // sum m_j * S_j
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v24.4s, #0                      // sum sc_j * T_j
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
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
        Q4KBCHUNK 0
        Q4KBCHUNK 1
        Q4KBCHUNK 2
        Q4KBCHUNK 3
        ldp     q4, q5, [x26]                   // sc lo: r0 r0 r1 r1, r2 r2 r3 r3
        mla     v24.4s, v8.4s, v4.4s
        mla     v25.4s, v9.4s, v5.4s
        mla     v26.4s, v10.4s, v4.4s
        mla     v27.4s, v11.4s, v5.4s
        ldp     q4, q5, [x26, #32]              // sc hi
        mla     v24.4s, v12.4s, v4.4s
        mla     v25.4s, v13.4s, v5.4s
        mla     v26.4s, v14.4s, v4.4s
        mla     v27.4s, v15.4s, v5.4s
        ldp     q6, q7, [x21], #32              // S of pair A: low, high
        ldp     q16, q17, [x22], #32            // pair B
        ldp     q4, q5, [x26, #64]              // m lo
        mla     v20.4s, v4.4s, v6.4s
        mla     v21.4s, v5.4s, v6.4s
        mla     v22.4s, v4.4s, v16.4s
        mla     v23.4s, v5.4s, v16.4s
        ldp     q4, q5, [x26, #96]              // m hi
        add     x26, x26, #128
        mla     v20.4s, v4.4s, v7.4s
        mla     v21.4s, v5.4s, v7.4s
        mla     v22.4s, v4.4s, v17.4s
        mla     v23.4s, v5.4s, v17.4s
        add     x15, x15, #144
        add     x16, x16, #128
        add     x17, x17, #128
        subs    x1, x1, #1
        b.ne    4b

        ldp     q3, q4, [x2]                    // d: r0 r0 r1 r1, r2 r2 r3 r3
        ldp     q5, q6, [x2, #32]               // dmin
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
        mov     x1, #576
        mul     x1, x9, x1
        add     sp, sp, x1
        ldp     d14, d15, [sp, #112]
        ldp     d12, d13, [sp, #96]
        ldp     d10, d11, [sp, #80]
        ldp     d8, d9, [sp, #64]
        ldp     x25, x26, [sp, #48]
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #128
99:
        ret
        .size q4kb_range, . - q4kb_range

        .section .rodata
        .balign 4
.Lq4kbc:
        .word   0x3C010204                      // 1/127
        .word   0x42FE0000                      // 127.0
        .text

        .bss
        .balign 64
q4kb_px: .skip  (Q8B_MAX / 2) * (Q8_MAX_K / 32) * 64
q4kb_ps: .skip  (Q8B_MAX / 2) * (Q8_MAX_K / 256) * 16
q4kb_pb: .skip  (Q8B_MAX / 2) * (Q8_MAX_K / 32) * 16
        .balign 8
q4kb_on: .skip  8
q4kb_mm: .skip  8
q4kb_i8: .skip  8
        .text

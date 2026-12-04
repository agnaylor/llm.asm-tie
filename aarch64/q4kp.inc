// ============================================================================
// q4kp.inc -- prompt chunks against Q4_K matrices on the file layout, with
// sdot (run-time selection build; included by matmul.s after q4kb.inc). See
// DESIGN.md "Prompt chunks with Q4_K matrices (q4kb)".
//
// The same arithmetic as q4kb_range, on the inputs q4kb_quant writes (one
// scale per 256 values), for the cases q4kb_range does not cover: no i8mm
// (Graviton2), and no q4il copy (--fast-prompt keeps the file layout; so do
// the CPUs whose Q4 kernel selection reads it). Per (row, vector), with T_j
// the sub-block's unsigned codes times the activation codes and S_j the sum
// of its activation codes, per super-block:
//
//   F = fma(F,  float(sum_j sc_j * T_j), fl(d * xs))
//   F = fma(F, -float(sum_j m_j * S_j),  fl(dmin * xs))
//
// The integer sums are exact, so their order does not matter: the bytes are
// q4kb_range's and x86 q4kf's, whatever the CPU, tile, thread count or chunk.
//
// One row and one pair of vectors at a time: the row's codes are unpacked
// once per pair; the pair's activations are read with ld2 (q4kb_px holds the
// two vectors' 8-byte column groups alternately).
// ============================================================================

        .global q4kp_range

// One sub-block: code vectors v<c0> / v<c1> (columns 0..15 / 16..31) against
// the activation block at x24 (post-incremented by 64): t0 into v<a>, t1 into v<b>.
// Temps v4-v7.
.macro  Q4KPSUB a, b, c0, c1
        ld2     {v4.2d, v5.2d}, [x24], #32      // t0 / t1, columns 0..15
        ld2     {v6.2d, v7.2d}, [x24], #32      // columns 16..31
        movi    v\a\().4s, #0
        movi    v\b\().4s, #0
        Q4DOT   v\a, v\c0, v4
        Q4DOT   v\a, v\c1, v6
        Q4DOT   v\b, v\c0, v5
        Q4DOT   v\b, v\c1, v7
.endm

// One code group (32 bytes at x22, then x22 += 32): sub-block 2g (low
// nibbles) into v<a0> / v<b0>, sub-block 2g+1 (high) into v<a1> / v<b1>.
.macro  Q4KPGRP a0, a1, b0, b1
        ldp     q0, q1, [x22], #32
        ushr    v2.16b, v0.16b, #4
        ushr    v3.16b, v1.16b, #4
        and     v0.16b, v0.16b, v30.16b
        and     v1.16b, v1.16b, v30.16b
        Q4KPSUB \a0, \b0, 0, 1
        Q4KPSUB \a1, \b1, 2, 3
.endm

// Half h of a super-block (sub-blocks 4h..4h+3): ACC t0 v24 += T * sc,
// t1 v25 += T * sc.
.macro  Q4KPHALF h
        Q4KPGRP 16, 17, 20, 21
        Q4KPGRP 18, 19, 22, 23
        addp    v16.4s, v16.4s, v17.4s
        addp    v18.4s, v18.4s, v19.4s
        addp    v16.4s, v16.4s, v18.4s          // T t0, sub-blocks 4h..4h+3
        addp    v20.4s, v20.4s, v21.4s
        addp    v22.4s, v22.4s, v23.4s
        addp    v20.4s, v20.4s, v22.4s          // T t1
        ldr     q17, [x1, #(16 * \h)]           // sc
        mla     v24.4s, v16.4s, v17.4s
        mla     v25.4s, v20.4s, v17.4s
.endm

// A64 default NaN in s<n> -> the x86 one (w26 / w2). Clobbers w8.
.macro  Q4KPNAN n
        fmov    w8, s\n
        cmp     w8, w26
        csel    w8, w2, w8, eq
        fmov    s\n, w8
.endm

// ----------------------------------------------------------------------------
// q4kp_range (x0 W (file layout), x3 K, x4 r0, x5 r1): rows [r0, r1) of every
// vector of the chunk (q8b_n, q8b_out). Saves x19-x26; uses v0-v7, v16-v31
// (v28 / v29: Q4DOT scratch without dotprod).
// Frame (x1): sc_0..3, sc_4..7 (int32), then d, dmin (f32).
// ----------------------------------------------------------------------------
        .type q4kp_range, %function
q4kp_range:
        cmp     x4, x5
        b.hs    99f
        stp     x19, x20, [sp, #-112]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        add     x1, sp, #64                     // frame
        lsr     x10, x3, #1                     // code bytes per row
        add     x6, x10, x3, lsr #4             // row stride
        lsr     x9, x3, #8                      // super-blocks
        adrp    x25, q8b_n
        ldr     x25, [x25, :lo12:q8b_n]         // B
        add     x11, x25, #1
        lsr     x11, x11, #1                    // pairs
        movi    v30.16b, #0x0F
        adrp    x12, q4k_sh
        ldr     q31, [x12, :lo12:q4k_sh]        // 0, -2, .., -14 (int16)
        movz    w26, #0x7FC0, lsl #16           // A64 default NaN
        movz    w2, #0xFFC0, lsl #16            // x86 default NaN
        mov     x7, x4                          // row
1:
        madd    x15, x7, x6, x0                 // the row's codes
        add     x19, x15, x10                   // its headers
        mov     x12, #0                         // pair
2:
        lsl     x13, x3, #1
        adrp    x16, q4kb_px
        add     x16, x16, :lo12:q4kb_px
        madd    x24, x12, x13, x16              // pair codes
        lsr     x13, x3, #4
        adrp    x17, q4kb_ps
        add     x17, x17, :lo12:q4kb_ps
        madd    x17, x12, x13, x17              // pair scales
        lsr     x13, x3, #1
        adrp    x20, q4kb_pb
        add     x20, x20, :lo12:q4kb_pb
        madd    x20, x12, x13, x20              // pair sums
        mov     x22, x15
        mov     x23, x19
        movi    v26.4s, #0                      // F t0
        movi    v27.4s, #0                      // F t1
        mov     x21, x9
3:
        // header: sc_j, m_j (0..63), d, dmin
        ldr     h0, [x23]
        ldr     h1, [x23, #2]
        ldr     d2, [x23, #4]
        ldr     w8, [x23, #12]
        add     x23, x23, #16
        fcvt    s0, h0
        fcvt    s1, h1
        stp     s0, s1, [x1, #32]
        ushr    v3.8b, v2.8b, #4                // m_j low 4 bits
        and     v2.8b, v2.8b, v30.8b            // sc_j low 4 bits
        uxtl    v2.8h, v2.8b
        uxtl    v3.8h, v3.8b
        dup     v4.8h, w8
        lsr     w8, w8, #16
        dup     v5.8h, w8
        ushl    v4.8h, v4.8h, v31.8h            // >> 2j
        ushl    v5.8h, v5.8h, v31.8h
        movi    v6.8h, #3
        and     v4.16b, v4.16b, v6.16b
        and     v5.16b, v5.16b, v6.16b
        shl     v4.8h, v4.8h, #4
        shl     v5.8h, v5.8h, #4
        orr     v2.16b, v2.16b, v4.16b          // sc_j
        orr     v3.16b, v3.16b, v5.16b          // m_j
        uxtl    v16.4s, v2.4h
        uxtl2   v17.4s, v2.8h
        stp     q16, q17, [x1]
        uxtl    v6.4s, v3.4h
        uxtl2   v7.4s, v3.8h
        // MIN = sum_j m_j * S_j: blocks [S t0, S t1, S t0, S t1]
        ld4     {v16.4s, v17.4s, v18.4s, v19.4s}, [x20], #64
        ld4     {v20.4s, v21.4s, v22.4s, v23.4s}, [x20], #64
        mul     v22.4s, v6.4s, v16.4s
        mla     v22.4s, v7.4s, v20.4s
        mul     v23.4s, v6.4s, v17.4s
        mla     v23.4s, v7.4s, v21.4s
        addv    s22, v22.4s
        addv    s23, v23.4s
        fmov    w13, s22
        fmov    w14, s23
        // ACC = sum_j sc_j * T_j
        movi    v24.4s, #0
        movi    v25.4s, #0
        Q4KPHALF 0
        Q4KPHALF 1
        addv    s24, v24.4s
        addv    s25, v25.4s
        scvtf   s24, s24
        scvtf   s25, s25
        ldr     d0, [x17], #16                  // xs t0, xs t1
        ldp     s2, s3, [x1, #32]               // d, dmin
        fmul    s4, s2, v0.s[0]
        fmul    s5, s2, v0.s[1]
        fmadd   s26, s24, s4, s26
        fmadd   s27, s25, s5, s27
        fmov    s6, w13
        fmov    s7, w14
        scvtf   s6, s6
        scvtf   s7, s7
        fmul    s4, s3, v0.s[0]
        fmul    s5, s3, v0.s[1]
        fmsub   s26, s6, s4, s26
        fmsub   s27, s7, s5, s27
        subs    x21, x21, #1
        b.ne    3b

        Q4KPNAN 26
        Q4KPNAN 27
        adrp    x16, q8b_out
        add     x16, x16, :lo12:q8b_out
        lsl     x13, x12, #1                    // t0
        ldr     x8, [x16, x13, lsl #3]
        str     s26, [x8, x7, lsl #2]
        add     x13, x13, #1                    // t1
        cmp     x13, x25
        b.hs    5f
        ldr     x8, [x16, x13, lsl #3]
        str     s27, [x8, x7, lsl #2]
5:
        add     x12, x12, #1
        cmp     x12, x11
        b.lo    2b
        add     x7, x7, #1
        cmp     x7, x5
        b.lo    1b
        ldp     x25, x26, [sp, #48]
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #112
99:
        ret
        .size q4kp_range, . - q4kp_range

// ============================================================================
// q4kq_range: the same arithmetic with sdot on the q4il copy (CPUs without
// i8mm whose Q4 selection makes the copies: Neoverse N1). Per 4-row group and
// super-block the copy holds an fp16 header (d rows 0..3, dmin rows 0..3),
// then per sub-block pair 2p, 2p+1: 4 chunks of 32 code bytes (chunk m:
// columns 8m..8m+7, rows 0..3, 4 bytes then 4 bytes per row) and 16 bytes of
// decoded scales (sc 2p rows 0..3, sc 2p+1, m 2p, m 2p+1); see q4kb.inc.
// Each code vector (rows 0,1 or 2,3, 8 packed bytes each) meets an 8-byte
// activation group replicated (ld1r), so lanes 0+1 / 2+3 are the two rows'
// partial totals; addp folds them to rows 0..3.
// ============================================================================

        .global q4kq_range

// Chunk m of a sub-block pair: codes at [x15, #32m], activations of the low
// sub-block at x16 + 16m (t0, then t1 at +8), the high one's at +64.
.macro  Q4KQCHUNK m
        ldp     q0, q1, [x15, #(32 * \m)]
        zip1    v2.4s, v0.4s, v1.4s             // rows 0,1: 8 packed bytes each
        zip2    v3.4s, v0.4s, v1.4s             // rows 2,3
        and     v4.16b, v2.16b, v30.16b         // low nibbles: sub-block 2p
        and     v5.16b, v3.16b, v30.16b
        ushr    v6.16b, v2.16b, #4              // high nibbles: sub-block 2p+1
        ushr    v7.16b, v3.16b, #4
        add     x2, x16, #(16 * \m)
        ld1r    {v16.2d}, [x2]                  // t0, low
        add     x2, x2, #8
        ld1r    {v17.2d}, [x2]                  // t1, low
        add     x2, x2, #56
        ld1r    {v18.2d}, [x2]                  // t0, high
        add     x2, x2, #8
        ld1r    {v19.2d}, [x2]                  // t1, high
        Q4DOT   v8, v4, v16
        Q4DOT   v9, v5, v16
        Q4DOT   v10, v4, v17
        Q4DOT   v11, v5, v17
        Q4DOT   v12, v6, v18
        Q4DOT   v13, v7, v18
        Q4DOT   v14, v6, v19
        Q4DOT   v15, v7, v19
.endm

// A64 default NaN -> the x86 one in v<v> (v26 / v27 hold them; v31 scratch).
.macro  Q4KQNAN v
        cmeq    v31.4s, v\v\().4s, v26.4s
        bit     v\v\().16b, v27.16b, v31.16b
.endm

// ----------------------------------------------------------------------------
// q4kq_range (x0 q4il copy (group 0), x3 K, x4 r0, x5 r1): rows [r0, r1) of
// every vector of the chunk. Saves x19-x26, d8-d15. Per 4-row group and pair
// of vectors: ACC v20 / v21, MIN v22 / v23, F v24 / v25 (t0 / t1, lane r =
// row 4g + r).
// ----------------------------------------------------------------------------
        .type q4kq_range, %function
q4kq_range:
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
        movi    v30.16b, #0x0F
1:
        mov     x11, #0                         // pair
2:
        lsl     x12, x3, #1
        adrp    x16, q4kb_px
        add     x16, x16, :lo12:q4kb_px
        madd    x16, x11, x12, x16              // pair codes
        lsr     x12, x3, #4
        adrp    x19, q4kb_ps
        add     x19, x19, :lo12:q4kb_ps
        madd    x19, x11, x12, x19              // pair scales
        lsr     x12, x3, #1
        adrp    x21, q4kb_pb
        add     x21, x21, :lo12:q4kb_pb
        madd    x21, x11, x12, x21              // pair sums
        madd    x15, x7, x6, x0                 // group
        movi    v24.4s, #0
        movi    v25.4s, #0
        mov     x23, x9
3:
        mov     x22, x15                        // super-block header
        add     x15, x15, #16
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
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
        Q4KQCHUNK 0
        Q4KQCHUNK 1
        Q4KQCHUNK 2
        Q4KQCHUNK 3
        addp    v8.4s, v8.4s, v9.4s             // T t0 low, rows 0..3
        addp    v10.4s, v10.4s, v11.4s          // T t1 low
        addp    v12.4s, v12.4s, v13.4s          // T t0 high
        addp    v14.4s, v14.4s, v15.4s          // T t1 high
        ldr     q26, [x15, #128]                // sc lo, sc hi, m lo, m hi (rows 0..3)
        uxtl    v27.8h, v26.8b
        uxtl    v0.4s, v27.4h                   // sc 2p
        uxtl2   v1.4s, v27.8h                   // sc 2p+1
        mla     v20.4s, v8.4s, v0.4s
        mla     v21.4s, v10.4s, v0.4s
        mla     v20.4s, v12.4s, v1.4s
        mla     v21.4s, v14.4s, v1.4s
        uxtl2   v27.8h, v26.16b
        uxtl    v0.4s, v27.4h                   // m 2p
        uxtl2   v1.4s, v27.8h                   // m 2p+1
        ldp     q2, q3, [x21], #32              // S blocks 2p, 2p+1: [t0, t1, t0, t1]
        mla     v22.4s, v0.4s, v2.s[0]
        mla     v23.4s, v0.4s, v2.s[1]
        mla     v22.4s, v1.4s, v3.s[0]
        mla     v23.4s, v1.4s, v3.s[1]
        add     x15, x15, #144
        add     x16, x16, #128
        subs    x1, x1, #1
        b.ne    4b

        ldr     q0, [x22]                       // fp16 d rows 0..3, dmin rows 0..3
        fcvtl   v1.4s, v0.4h                    // d
        fcvtl2  v2.4s, v0.8h                    // dmin
        ldr     q3, [x19], #16                  // xs t0, xs t1, t0, t1
        fmul    v4.4s, v1.4s, v3.s[0]
        fmul    v5.4s, v1.4s, v3.s[1]
        scvtf   v20.4s, v20.4s
        scvtf   v21.4s, v21.4s
        fmla    v24.4s, v20.4s, v4.4s
        fmla    v25.4s, v21.4s, v5.4s
        fmul    v4.4s, v2.4s, v3.s[0]
        fmul    v5.4s, v2.4s, v3.s[1]
        scvtf   v22.4s, v22.4s
        scvtf   v23.4s, v23.4s
        fmls    v24.4s, v22.4s, v4.4s
        fmls    v25.4s, v23.4s, v5.4s
        subs    x23, x23, #1
        b.ne    3b

        movz    w1, #0x7FC0, lsl #16
        dup     v26.4s, w1
        movz    w1, #0xFFC0, lsl #16
        dup     v27.4s, w1
        Q4KQNAN 24
        Q4KQNAN 25
        lsl     x1, x11, #1
        Q4KBST  24
        lsl     x1, x11, #1
        add     x1, x1, #1
        Q4KBST  25
        add     x11, x11, #1
        cmp     x11, x10
        b.lo    2b
        add     x7, x7, #1
        cmp     x7, x8
        b.lo    1b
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
        .size q4kq_range, . - q4kq_range

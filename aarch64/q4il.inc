// ============================================================================
// q4il.inc -- row-interleaved copies of Q4_0 / Q4_K matrices and their kernels
// (kernel "q4il" of the run-time selection build; included by matmul.s after
// q8il.inc; see DESIGN.md "Q4 weights").
//
// The file keeps a row's scales after all of its codes (two streams per row,
// one of them restarting every row). The copy made at load time puts 4 rows
// side by side with every block's scale data right behind its codes, so a
// thread reads one sequential stream per group of 4 rows.
//
// "Pair" p of a group of 4 rows = weights 64p .. 64p+63 of each row (the
// file's 32-byte packed group: low nibbles = block 2p, high nibbles = 2p+1):
//   +0    128 B  codes: packed bytes 4k..4k+3 (k = 0..7) of row r at 16k + 4r
//   +128   16 B  scale data of the pair's two blocks for the 4 rows
// Q4_0: scale data = 8 fp16: block 2p rows 0..3, then block 2p+1 rows 0..3.
//   Group = K/64 pairs of 144 B = 4 * row_stride: the copy has the file's size.
// Q4_K: super-block (256 weights) = 16 B [fp16 d rows 0..3][fp16 dmin rows
//   0..3], then its 4 pairs; scale data of a pair = [sc of sub-block 2p rows
//   0..3][sc of 2p+1 rows 0..3][m of 2p rows 0..3][m of 2p+1 rows 0..3], one
//   byte each (the 6-bit values unpacked). Super-block = 592 B against 576 B
//   in the file: the copy is 2.8% larger than the file's matrix.
// M is padded to a multiple of 4 with zero rows (outputs discarded).
//
// Arithmetic = Q4-A5 (q4.inc): the 4 rows sit in the 4 lanes and every lane
// runs the plain fast kernel's per-row operation sequence: identical bytes.
// Instructions per pair (4 rows x 64 weights): Q4_0 55, Q4_K 64, i.e. 6.9 and
// 8.0 per 32 weights of a row (Q8 il16sdot: 6.5 per 32 weights, at twice the
// bytes). An earlier version with 16-byte row chunks, one accumulator per
// row and block and an addp tree took 72 and 84.
// ============================================================================

        .global q4_repack_rows_k                // kt_q4kb
        .equ    Q4I_PAIR, 144
        .equ    Q4I_SBK, 592                    // Q4_K super-block: 16 + 4 * 144

// One 16-byte code vector of the pair at x15: 4 packed bytes of each of the 4
// rows = weights 4k..4k+3 of block 2p (low nibbles) and of block 2p+1 (high
// nibbles). The indexed sdot multiplies every row's 4 bytes with the same 4
// activations, so the row totals accumulate directly in the 4 lanes:
// v16 += low . xa.4b[i], v20 += high . xb.4b[i]. v31 = 0x0F.
.macro  Q4IV off, xa, xb, i
        ldr     q4, [x15, #\off]
        and     v6.16b, v4.16b, v31.16b
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v6.16b, v\xa\().4b[\i]
        sdot    v20.4s, v4.16b, v\xb\().4b[\i]
.endm

// Unsigned-code totals of one pair for the 4 rows: v16 = block 2p (lane =
// row), v20 = block 2p+1. Loads the pair's 64 activations from [x13], #64.
.macro  Q4IT
        ldp     q0, q1, [x13], #32
        ldp     q2, q3, [x13], #32
        movi    v16.4s, #0
        movi    v20.4s, #0
        Q4IV    0, 0, 2, 0
        Q4IV    16, 0, 2, 1
        Q4IV    32, 0, 2, 2
        Q4IV    48, 0, 2, 3
        Q4IV    64, 1, 3, 0
        Q4IV    80, 1, 3, 1
        Q4IV    96, 1, 3, 2
        Q4IV    112, 1, 3, 3
.endm

// Q4_0 pair: fa += float(T_2p) * (ws * xs[2p]), fb += float(T_2p+1) * (..)
// x14 = xs ptr, x11 = xi8 ptr (both advanced by 2 blocks), x15 pair ptr.
.macro  Q4IPAIR0 fa, fb
        Q4IT
        ld1r    {v4.4s}, [x11], #4
        ld1r    {v5.4s}, [x11], #4
        sub     v16.4s, v16.4s, v4.4s           // - 8 * sum(xq) of the block
        sub     v20.4s, v20.4s, v5.4s
        ldr     q6, [x15, #128]
        add     x15, x15, #Q4I_PAIR
        fcvtl   v7.4s, v6.4h                    // ws of block 2p, rows 0..3
        fcvtl2  v6.4s, v6.8h                    // ws of block 2p+1
        ld1r    {v4.4s}, [x14], #4
        ld1r    {v5.4s}, [x14], #4
        fmul    v7.4s, v7.4s, v4.4s
        fmul    v6.4s, v6.4s, v5.4s
        scvtf   v16.4s, v16.4s
        scvtf   v20.4s, v20.4s
        fmla    v\fa\().4s, v16.4s, v7.4s
        fmla    v\fb\().4s, v20.4s, v6.4s
.endm

// Q4_K pair, sub-blocks la / lb of the current half super-block: v12 = d,
// v13 = dmin (rows), v<xs> = 4 xs, v<xsum> = 4 xsum of the half.
.macro  Q4IPAIRK fa, fb, ga, gb, xs, xsum, la, lb
        Q4IT
        ldr     q6, [x15, #128]
        add     x15, x15, #Q4I_PAIR
        uxtl    v7.8h, v6.8b                    // sc: sub-block 2p rows, 2p+1 rows
        uxtl2   v6.8h, v6.16b                   // m likewise
        uxtl    v4.4s, v7.4h
        uxtl2   v5.4s, v7.8h
        ucvtf   v4.4s, v4.4s
        ucvtf   v5.4s, v5.4s
        fmul    v4.4s, v4.4s, v12.4s            // sc * d
        fmul    v5.4s, v5.4s, v12.4s
        fmul    v4.4s, v4.4s, v\xs\().s[\la]    // * xs_j
        fmul    v5.4s, v5.4s, v\xs\().s[\lb]
        scvtf   v16.4s, v16.4s
        scvtf   v20.4s, v20.4s
        fmla    v\fa\().4s, v16.4s, v4.4s
        fmla    v\fb\().4s, v20.4s, v5.4s
        uxtl    v4.4s, v6.4h
        uxtl2   v5.4s, v6.8h
        ucvtf   v4.4s, v4.4s
        ucvtf   v5.4s, v5.4s
        fmul    v4.4s, v4.4s, v13.4s            // m * dmin
        fmul    v5.4s, v5.4s, v13.4s
        fmla    v\ga\().4s, v4.4s, v\xsum\().s[\la]
        fmla    v\gb\().4s, v5.4s, v\xsum\().s[\lb]
.endm

// Store the 4 row results in v24 for the group whose first row is 4 * x1:
// rows inside [x4, x5) only. A64 default NaN -> the x86 one first.
// Clobbers x13-x15, x17, v4, v5.
.macro  Q4ISTORE
        movz    w13, #0x7FC0, lsl #16
        dup     v4.4s, w13
        movz    w13, #0xFFC0, lsl #16
        dup     v5.4s, w13
        cmeq    v4.4s, v24.4s, v4.4s
        bit     v24.16b, v5.16b, v4.16b
        lsl     x13, x1, #2                     // first row of the group
        add     x14, x2, x13, lsl #2
        cmp     x13, x4
        b.lo    6f
        add     x15, x13, #4
        cmp     x15, x5
        b.hi    6f
        str     q24, [x14]
        b       7f
6:
        Q4ILANE 0
        Q4ILANE 1
        Q4ILANE 2
        Q4ILANE 3
7:
.endm

.macro  Q4ILANE l
        add     x15, x13, #\l
        cmp     x15, x4
        b.lo    8f
        cmp     x15, x5
        b.hs    8f
        add     x17, x14, #(4 * \l)
        st1     {v24.s}[\l], [x17]
8:
.endm

// ----------------------------------------------------------------------------
// q4i_range_0 (x0 = interleaved base (group 0), x2 out, x3 K, x4 r0, x5 r1),
// r0 < r1. Q4_0. Leaf; clobbers x0-x17, v0-v7, v16-v31.
// F0..F3 = v24..v27, t = v28. q4i_range_0_x / q4i_range_k_x: prompt chunks
// (q8b_plain), x7 / x8 / x16 / x17 as q4.inc's _x entries.
// ----------------------------------------------------------------------------
        .type q4i_range_0, %function
q4i_range_0:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
        adrp    x17, q8_xi8
        add     x17, x17, :lo12:q8_xi8
q4i_range_0_x:
        mov     x16, x17                        // xi8
        and     x9, x3, #~127
        movi    v31.16b, #0x0F
        add     x10, x3, x3, lsl #3
        lsr     x10, x10, #2                    // group stride = K/64 * 144
        lsr     x1, x4, #2                      // g
        add     x6, x5, #3
        lsr     x6, x6, #2                      // g_end
        madd    x12, x1, x10, x0                // group ptr
1:
        mov     x13, x7
        mov     x14, x8
        mov     x11, x16
        mov     x15, x12
        movi    v24.2d, #0
        movi    v25.2d, #0
        movi    v26.2d, #0
        movi    v27.2d, #0
        movi    v28.2d, #0
        mov     x17, x9
        cbz     x17, 3f
2:
        Q4IPAIR0 24, 25
        Q4IPAIR0 26, 27
        subs    x17, x17, #128
        b.ne    2b
3:
        cmp     x9, x3
        b.hs    5f
        Q4IPAIR0 28, 28                         // 64-weight tail into t, in order
5:
        fadd    v24.4s, v24.4s, v25.4s
        fadd    v26.4s, v26.4s, v27.4s
        fadd    v24.4s, v24.4s, v26.4s
        fadd    v24.4s, v24.4s, v28.4s
        Q4ISTORE
        add     x12, x12, x10
        add     x1, x1, #1
        cmp     x1, x6
        b.lo    1b
        ret
        .size q4i_range_0, . - q4i_range_0

// ----------------------------------------------------------------------------
// q4i_range_k: same interface, Q4_K. Saves d8-d15.
// F0..F3 = v24..v27, G0..G3 = v8..v11, d = v12, dmin = v13, xs = v14 / v15,
// xsum = v29 / v30.
// ----------------------------------------------------------------------------
        .type q4i_range_k, %function
q4i_range_k:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
        adrp    x16, q8_xsum
        add     x16, x16, :lo12:q8_xsum
q4i_range_k_x:
        stp     d8, d9, [sp, #-64]!
        stp     d10, d11, [sp, #16]
        stp     d12, d13, [sp, #32]
        stp     d14, d15, [sp, #48]
        movi    v31.16b, #0x0F
        add     x10, x3, x3, lsl #2
        add     x10, x10, x3, lsl #5
        lsr     x10, x10, #4                    // group stride = K/256 * 592
        lsr     x1, x4, #2
        add     x6, x5, #3
        lsr     x6, x6, #2
        madd    x12, x1, x10, x0
1:
        mov     x13, x7
        mov     x14, x8
        mov     x11, x16
        mov     x15, x12
        movi    v24.2d, #0
        movi    v25.2d, #0
        movi    v26.2d, #0
        movi    v27.2d, #0
        movi    v8.2d, #0
        movi    v9.2d, #0
        movi    v10.2d, #0
        movi    v11.2d, #0
        mov     x17, x3
2:
        ldr     q4, [x15], #16
        fcvtl   v12.4s, v4.4h                   // d, rows 0..3
        fcvtl2  v13.4s, v4.8h                   // dmin
        ldp     q14, q15, [x14], #32
        ldp     q29, q30, [x11], #32
        Q4IPAIRK 24, 25, 8, 9, 14, 29, 0, 1
        Q4IPAIRK 26, 27, 10, 11, 14, 29, 2, 3
        Q4IPAIRK 24, 25, 8, 9, 15, 30, 0, 1
        Q4IPAIRK 26, 27, 10, 11, 15, 30, 2, 3
        subs    x17, x17, #256
        b.hi    2b

        fadd    v24.4s, v24.4s, v25.4s
        fadd    v26.4s, v26.4s, v27.4s
        fadd    v24.4s, v24.4s, v26.4s
        fadd    v8.4s, v8.4s, v9.4s
        fadd    v10.4s, v10.4s, v11.4s
        fadd    v8.4s, v8.4s, v10.4s
        fsub    v24.4s, v24.4s, v8.4s
        Q4ISTORE
        add     x12, x12, x10
        add     x1, x1, #1
        cmp     x1, x6
        b.lo    1b
        ldp     d14, d15, [sp, #48]
        ldp     d12, d13, [sp, #32]
        ldp     d10, d11, [sp, #16]
        ldp     d8, d9, [sp], #64
        ret
        .size q4i_range_k, . - q4i_range_k

// Copy one row's 32 packed bytes at [x14] into the pair at x15 (row slot x13):
// bytes 4k..4k+3 to 16k + 4r. Clobbers x6, x11, x17.
.macro  Q4RPCODES
        add     x6, x15, x13, lsl #2
        ldp     w17, w11, [x14]
        str     w17, [x6]
        str     w11, [x6, #16]
        ldp     w17, w11, [x14, #8]
        str     w17, [x6, #32]
        str     w11, [x6, #48]
        ldp     w17, w11, [x14, #16]
        str     w17, [x6, #64]
        str     w11, [x6, #80]
        ldp     w17, w11, [x14, #24]
        str     w17, [x6, #96]
        str     w11, [x6, #112]
.endm

// ----------------------------------------------------------------------------
// q4_repack_rows_0 / q4_repack_rows_k (x0 W, x1 row_lo, x2 row_hi, x3 K,
// x4 dst, x5 g0): rows [row_lo, row_hi) of the plain matrix W into the
// interleaved buffer dst whose first group is g0 (as q8_repack_rows). Leaf.
// ----------------------------------------------------------------------------
        .type q4_repack_rows_0, %function
q4_repack_rows_0:
        lsr     x8, x3, #1
        add     x8, x8, x3, lsr #4              // row stride
        lsl     x9, x8, #2                      // group stride
        lsr     x10, x3, #6                     // pairs
1:
        cmp     x1, x2
        b.hs    9f
        madd    x11, x1, x8, x0                 // src row
        lsr     x12, x1, #2
        sub     x12, x12, x5
        madd    x15, x12, x9, x4                // group base -> pair ptr
        and     x13, x1, #3                     // r
        mov     x14, x11                        // codes
        add     x7, x11, x3, lsr #1             // scales
        mov     x16, x10
2:
        Q4RPCODES
        add     x6, x15, x13, lsl #1
        ldrh    w17, [x7], #2
        strh    w17, [x6, #128]                 // block 2p
        ldrh    w17, [x7], #2
        strh    w17, [x6, #136]                 // block 2p+1
        add     x14, x14, #32
        add     x15, x15, #Q4I_PAIR
        subs    x16, x16, #1
        b.ne    2b
        add     x1, x1, #1
        b       1b
9:
        ret
        .size q4_repack_rows_0, . - q4_repack_rows_0

        .type q4_repack_rows_k, %function
q4_repack_rows_k:
        stp     x19, x20, [sp, #-16]!
        lsr     x8, x3, #1
        add     x8, x8, x3, lsr #4              // row stride
        add     x9, x3, x3, lsl #2
        add     x9, x9, x3, lsl #5
        lsr     x9, x9, #4                      // group stride = K/256 * 592
        lsr     x10, x3, #8                     // super-blocks
1:
        cmp     x1, x2
        b.hs    9f
        madd    x11, x1, x8, x0                 // src row
        lsr     x12, x1, #2
        sub     x12, x12, x5
        madd    x15, x12, x9, x4                // group base -> super-block ptr
        and     x13, x1, #3                     // r
        mov     x14, x11                        // codes
        add     x7, x11, x3, lsr #1             // headers
        mov     x16, x10
2:
        add     x6, x15, x13, lsl #1
        ldrh    w17, [x7]
        strh    w17, [x6]                       // d
        ldrh    w17, [x7, #2]
        strh    w17, [x6, #8]                   // dmin
        ldr     x19, [x7, #4]                   // 8 x (sc_lo | m_lo << 4)
        ldr     w20, [x7, #12]                  // high bits: sc at 2j, m at 16 + 2j
        add     x7, x7, #16
        add     x15, x15, #16
        mov     x12, #4                         // pairs of the super-block
3:
        Q4RPCODES
        add     x6, x15, x13
        and     w17, w19, #15                   // sub-block 2p
        ubfx    w11, w20, #0, #2
        orr     w17, w17, w11, lsl #4
        strb    w17, [x6, #128]                 // sc
        ubfx    w17, w19, #4, #4
        ubfx    w11, w20, #16, #2
        orr     w17, w17, w11, lsl #4
        strb    w17, [x6, #136]                 // m
        ubfx    w17, w19, #8, #4                // sub-block 2p+1
        ubfx    w11, w20, #2, #2
        orr     w17, w17, w11, lsl #4
        strb    w17, [x6, #132]
        ubfx    w17, w19, #12, #4
        ubfx    w11, w20, #18, #2
        orr     w17, w17, w11, lsl #4
        strb    w17, [x6, #140]
        lsr     x19, x19, #16                   // next two sub-blocks
        ubfx    w11, w20, #20, #12              // m high bits, shifted by 4
        ubfx    w20, w20, #4, #12               // sc high bits, shifted by 4
        orr     w20, w20, w11, lsl #16
        add     x14, x14, #32
        add     x15, x15, #Q4I_PAIR
        subs    x12, x12, #1
        b.ne    3b
        subs    x16, x16, #1
        b.ne    2b
        add     x1, x1, #1
        b       1b
9:
        ldp     x19, x20, [sp], #16
        ret
        .size q4_repack_rows_k, . - q4_repack_rows_k

// ----------------------------------------------------------------------------
// q4_unpack_row_0(x0 interleaved base, x1 row, x2 K, x3 dst): the reverse of
// q4_repack_rows_0 for one row (token lookups in an interleaved Q4_0
// embedding): K/2 code bytes, then K/32 fp16 scales. Leaf; clobbers x6-x17.
// ----------------------------------------------------------------------------
        .type q4_unpack_row_0, %function
q4_unpack_row_0:
        lsr     x8, x2, #1
        add     x8, x8, x2, lsr #4              // row stride
        lsl     x9, x8, #2                      // group stride
        lsr     x10, x2, #6                     // pairs
        lsr     x12, x1, #2
        madd    x15, x12, x9, x0                // group base -> pair ptr
        and     x13, x1, #3                     // r
        mov     x14, x3                         // codes
        add     x7, x3, x2, lsr #1              // scales
1:
        add     x6, x15, x13, lsl #2
        ldr     w17, [x6]
        ldr     w11, [x6, #16]
        stp     w17, w11, [x14]
        ldr     w17, [x6, #32]
        ldr     w11, [x6, #48]
        stp     w17, w11, [x14, #8]
        ldr     w17, [x6, #64]
        ldr     w11, [x6, #80]
        stp     w17, w11, [x14, #16]
        ldr     w17, [x6, #96]
        ldr     w11, [x6, #112]
        stp     w17, w11, [x14, #24]
        add     x6, x15, x13, lsl #1
        ldrh    w17, [x6, #128]                 // block 2p
        strh    w17, [x7], #2
        ldrh    w17, [x6, #136]                 // block 2p+1
        strh    w17, [x7], #2
        add     x14, x14, #32
        add     x15, x15, #Q4I_PAIR
        subs    x10, x10, #1
        b.ne    1b
        ret
        .size q4_unpack_row_0, . - q4_unpack_row_0

// ----------------------------------------------------------------------------
// q4_unpack_row_k(x0 interleaved base, x1 row, x2 K, x3 dst): the reverse of
// q4_repack_rows_k for one row (token lookups in an interleaved Q4_K
// embedding: Gemma 4): the row in the plain layout, K/2 code bytes, then per
// super-block {d, dmin, 8 x (sc low 4 bits | m low 4 bits << 4), u32 of the
// high bits: sc j at 2j, m j at 16 + 2j}. Leaf; clobbers x3, x6-x17.
// ----------------------------------------------------------------------------
        .type q4_unpack_row_k, %function
q4_unpack_row_k:
        add     x9, x2, x2, lsl #2
        add     x9, x9, x2, lsl #5
        lsr     x9, x9, #4                      // group stride = K/256 * 592
        lsr     x10, x2, #8                     // super-blocks
        lsr     x12, x1, #2
        madd    x15, x12, x9, x0                // group base -> super-block ptr
        and     x13, x1, #3                     // r
        mov     x14, x3                         // codes
        add     x7, x3, x2, lsr #1              // headers
1:
        add     x6, x15, x13, lsl #1
        ldrh    w17, [x6]
        strh    w17, [x7]                       // d
        ldrh    w17, [x6, #8]
        strh    w17, [x7, #2]                   // dmin
        add     x15, x15, #16
        mov     w16, #0                         // high bits
        mov     x12, #0                         // pair p: sub-blocks 2p, 2p+1
2:
        add     x6, x15, x13, lsl #2
        ldr     w17, [x6]
        ldr     w11, [x6, #16]
        stp     w17, w11, [x14]
        ldr     w17, [x6, #32]
        ldr     w11, [x6, #48]
        stp     w17, w11, [x14, #8]
        ldr     w17, [x6, #64]
        ldr     w11, [x6, #80]
        stp     w17, w11, [x14, #16]
        ldr     w17, [x6, #96]
        ldr     w11, [x6, #112]
        stp     w17, w11, [x14, #24]
        add     x6, x15, x13
        add     x9, x7, x12, lsl #1
        lsl     w3, w12, #2                     // 2j for j = 2p
        ldrb    w17, [x6, #128]                 // sc 2p
        ldrb    w11, [x6, #136]                 // m 2p
        and     w8, w17, #15
        bfi     w8, w11, #4, #4
        strb    w8, [x9, #4]
        lsr     w17, w17, #4
        lsr     w11, w11, #4
        orr     w17, w17, w11, lsl #16
        lsl     w17, w17, w3
        orr     w16, w16, w17
        add     w3, w3, #2                      // j = 2p + 1
        ldrb    w17, [x6, #132]                 // sc 2p+1
        ldrb    w11, [x6, #140]                 // m 2p+1
        and     w8, w17, #15
        bfi     w8, w11, #4, #4
        strb    w8, [x9, #5]
        lsr     w17, w17, #4
        lsr     w11, w11, #4
        orr     w17, w17, w11, lsl #16
        lsl     w17, w17, w3
        orr     w16, w16, w17
        add     x14, x14, #32
        add     x15, x15, #Q4I_PAIR
        add     x12, x12, #1
        cmp     x12, #4
        b.lo    2b
        str     w16, [x7, #12]
        add     x7, x7, #16
        subs    x10, x10, #1
        b.ne    1b
        ret
        .size q4_unpack_row_k, . - q4_unpack_row_k

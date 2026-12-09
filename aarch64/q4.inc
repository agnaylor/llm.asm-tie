// ============================================================================
// q4.inc -- 4-bit weights (.asmbin v3: Q4_0 and Q4_K), included by matmul.s in
// every build. Format and arithmetic: DESIGN.md "Q4 weights".
//
// Row layouts (file; fp16 scales only), K values per row:
//   Q4_0 (wtype 1): [K/2 packed codes][K/32 fp16 block scales], K % 64 == 0.
//     Packed group g (32 bytes) holds weights 64g .. 64g+63: byte j has weight
//     64g+j in its low nibble and weight 64g+32+j in its high nibble.
//     w = (code - 8) * d.
//   Q4_K (wtype 2): [K/2 packed codes, same order][K/256 x 16-byte headers],
//     K % 256 == 0. Header of super-block s (8 sub-blocks of 32 weights):
//     fp16 d, fp16 dmin, 8 bytes (sc_j & 15) | (m_j & 15) << 4, u32 with bits
//     2j..2j+1 = sc_j >> 4 and bits 16+2j..17+2j = m_j >> 4.
//     w = d*sc_j*q - dmin*m_j with q the unsigned code.
//   Row stride K/2 + K/16 for both.
//
// Activations are the Q8_0 blocks of quantize_x_q8_0 (q8_xq, q8_xs), plus
// q8_xsum[b] = fl(float(sum of block b's codes) * xs[b]) for the Q4_K min term
// and q8_xi8[b] = 8 * that integer sum for the Q4_0 offset.
//
// Kernels (same interface as matmul_q8_0_range: x0 W, x1 unused, x2 out,
// x3 K, x4 r0, x5 r1; leaf; clobber x0-x17, v0-v7, v16-v31):
//   Every build: matmul_q4_0_range / matmul_q4k_range are the plain kernels
//                (one row at a time on the file layout), arithmetic Q4-A5,
//                the exact arithmetic (docs/VERIFICATION.md), as on x86:
//     Q4_0: per 32-weight block an exact int total T_b = sum (code-8) * xq,
//           computed as sum code*xq - q8_xi8[b]; F[b % 4] += float(T_b) *
//           fl(ws_b * xs_b) (fused) for the blocks of whole 128-weight
//           groups, the two blocks of a 64-weight tail into t in order;
//           result ((F0+F1)+(F2+F3)) + t.
//     Q4_K: per sub-block j: S_j = fl(fl(float(sc_j) * d) * xs_j),
//           F[j % 4] += float(T_j) * S_j (fused, T_j = sum q * xq);
//           G[j % 4] += fl(float(m_j) * dmin) * q8_xsum[j] (fused);
//           result ((F0+F1)+(F2+F3)) - ((G0+G1)+(G2+G3)).
//   The interleaved kernels of the run-time selection build (q4il.inc) run the
//   same per-row operation sequence, so they give the same bytes.
// matmul_q8_0_range dispatches here while matmul_set_wq4(1 | 2) is in effect.
// Each kernel has an _x entry for prompt chunks (q8b_plain, matmul.s): the
// same kernel on the activations of one vector of the chunk, x7 = codes, x8 =
// scales, x16 = its q8_xsum, x17 = its q8_xi8, instead of q8_xq .. q8_xi8.
// ============================================================================

        .global matmul_set_wq4
        .global dequant_row_q4_0
        .global matmul_q4_0_range
        .global matmul_q4k_range

// ----------------------------------------------------------------------------
// void matmul_set_wq4(uint64 wtype): 0 = Q8_0, 1 = Q4_0, 2 = Q4_K weights for
// the following matmul_q8_0_range calls on every thread (the caller sets it
// before publishing the job to the pool). Leaf; clobbers x9.
// ----------------------------------------------------------------------------
        .type matmul_set_wq4, %function
matmul_set_wq4:
        adrp    x9, q8_wtype
        str     w0, [x9, :lo12:q8_wtype]
        ret
        .size matmul_set_wq4, . - matmul_set_wq4

// 16 int8 (v<s>) * scale v<sc>.s[0] -> 16 floats at [x1, #off]. Temps v16-v21.
.macro  Q4DQ16 s, sc, off
        sxtl    v16.8h, v\s\().8b
        sxtl2   v17.8h, v\s\().16b
        sxtl    v18.4s, v16.4h
        sxtl2   v19.4s, v16.8h
        sxtl    v20.4s, v17.4h
        sxtl2   v21.4s, v17.8h
        scvtf   v18.4s, v18.4s
        scvtf   v19.4s, v19.4s
        scvtf   v20.4s, v20.4s
        scvtf   v21.4s, v21.4s
        fmul    v18.4s, v18.4s, v\sc\().s[0]
        fmul    v19.4s, v19.4s, v\sc\().s[0]
        fmul    v20.4s, v20.4s, v\sc\().s[0]
        fmul    v21.4s, v21.4s, v\sc\().s[0]
        stp     q18, q19, [x1, #\off]
        stp     q20, q21, [x1, #(\off + 32)]
.endm

// ----------------------------------------------------------------------------
// void dequant_row_q4_0(const void *row_ptr, float *out, uint64 K)
// x0 = row (Q4_0 layout), x1 = out, x2 = K (multiple of 64). Embedding lookup
// when the tied embedding is Q4_0. out[i] = float(code_i - 8) * d_block.
// ----------------------------------------------------------------------------
        .type dequant_row_q4_0, %function
dequant_row_q4_0:
        add     x9, x0, x2, lsr #1              // scales = row + K/2
        lsr     x10, x2, #6                     // groups = K / 64
        movi    v30.16b, #0x0F
        movi    v31.16b, #8
        cbz     x10, 2f
1:
        ldp     q0, q1, [x0], #32
        ushr    v2.16b, v0.16b, #4              // high nibbles: block 2g+1
        ushr    v3.16b, v1.16b, #4
        and     v0.16b, v0.16b, v30.16b         // low nibbles: block 2g
        and     v1.16b, v1.16b, v30.16b
        sub     v0.16b, v0.16b, v31.16b
        sub     v1.16b, v1.16b, v31.16b
        sub     v2.16b, v2.16b, v31.16b
        sub     v3.16b, v3.16b, v31.16b
        ldr     h4, [x9], #2
        ldr     h5, [x9], #2
        fcvt    s4, h4
        fcvt    s5, h5
        Q4DQ16  0, 4, 0
        Q4DQ16  1, 4, 64
        Q4DQ16  2, 5, 128
        Q4DQ16  3, 5, 192
        add     x1, x1, #256
        subs    x10, x10, #1
        b.ne    1b
2:
        ret
        .size dequant_row_q4_0, . - dequant_row_q4_0

// Q4_K super-block header at [x12] -> S (v26 = S0..S3, v27 = S4..S7) with
// S_j = fl(fl(float(sc_j) * d) * xs_j), and the min term
// g0 += fl(float(m_0..3) * dmin) * xsum_0..3, g1 += ... 4..7 (fused).
// x13 = &q8_xs[8 * sb], x17 = &q8_xsum[8 * sb]; v30 = 0x0F bytes, v31 = the
// shift counts 0, -2, .., -14 (int16). Temps w12 (after the loads), v0-v7.
.macro  Q4KHDR g0, g1
        ldr     h0, [x12]
        ldr     h1, [x12, #2]
        ldr     d2, [x12, #4]
        ldr     w12, [x12, #12]
        fcvt    s0, h0                          // d
        fcvt    s1, h1                          // dmin
        ushr    v3.8b, v2.8b, #4                // m_j low 4 bits
        and     v2.8b, v2.8b, v30.8b            // sc_j low 4 bits
        uxtl    v2.8h, v2.8b
        uxtl    v3.8h, v3.8b
        dup     v4.8h, w12
        lsr     w12, w12, #16
        dup     v5.8h, w12
        ushl    v4.8h, v4.8h, v31.8h            // >> 2j
        ushl    v5.8h, v5.8h, v31.8h
        movi    v6.8h, #3
        and     v4.16b, v4.16b, v6.16b
        and     v5.16b, v5.16b, v6.16b
        shl     v4.8h, v4.8h, #4
        shl     v5.8h, v5.8h, #4
        orr     v2.16b, v2.16b, v4.16b          // sc_j, 0..63
        orr     v3.16b, v3.16b, v5.16b          // m_j, 0..63
        uxtl    v26.4s, v2.4h
        uxtl2   v27.4s, v2.8h
        uxtl    v6.4s, v3.4h
        uxtl2   v7.4s, v3.8h
        scvtf   v26.4s, v26.4s
        scvtf   v27.4s, v27.4s
        scvtf   v6.4s, v6.4s
        scvtf   v7.4s, v7.4s
        fmul    v26.4s, v26.4s, v0.s[0]         // sc_j * d
        fmul    v27.4s, v27.4s, v0.s[0]
        ldp     q4, q5, [x13]
        fmul    v26.4s, v26.4s, v4.4s           // * xs_j
        fmul    v27.4s, v27.4s, v5.4s
        fmul    v6.4s, v6.4s, v1.s[0]           // m_j * dmin
        fmul    v7.4s, v7.4s, v1.s[0]
        ldp     q4, q5, [x17]
        fmla    v\g0\().4s, v6.4s, v4.4s
        fmla    v\g1\().4s, v7.4s, v5.4s
.endm

// A64 default NaN -> the x86 one, then store s<n> to [x2], #4. Clobbers w12, w13.
.macro  Q4STORE n
        fmov    w12, s\n
        movz    w13, #0x7FC0, lsl #16
        cmp     w12, w13
        movz    w13, #0xFFC0, lsl #16
        csel    w12, w13, w12, eq
        str     w12, [x2], #4
.endm

        .if     0       // the x86-order kernels, replaced by Q4-A5 in every build
// These kernels keep plain sdot (v28-v31 are temporaries, constants and
// accumulators there); they are not assembled, so sdot is allowed here.
        .ifdef  A64_PORTABLE
        .arch   armv8.2-a+dotprod
        .endif
// ============================ exact (x86 order) =============================

// One 64-weight group: 32 packed bytes at [x12, #poff], activations at
// [x13, #xoff]. Block 0 (low nibbles) -> (a0, a1) * v<s>.s[l0], block 1 (high
// nibbles) -> (b0, b1) * v<s>.s[l1]; (lo, hi) = the two 128-bit halves of the
// x86 ymm accumulator. sub8: codes - 8 (Q4_0) or unsigned (Q4_K).
// v30 = 0x0F bytes, v31 = 8 bytes (sub8 only). Temps v0-v7, v28, v29.
.macro  Q4XGRP sub8, poff, xoff, s, a0, a1, l0, b0, b1, l1
        ldp     q0, q1, [x12, #\poff]
        ushr    v2.16b, v0.16b, #4
        ushr    v3.16b, v1.16b, #4
        and     v0.16b, v0.16b, v30.16b
        and     v1.16b, v1.16b, v30.16b
        .if     \sub8
        sub     v0.16b, v0.16b, v31.16b
        sub     v1.16b, v1.16b, v31.16b
        sub     v2.16b, v2.16b, v31.16b
        sub     v3.16b, v3.16b, v31.16b
        .endif
        ldp     q4, q5, [x13, #\xoff]
        ldp     q6, q7, [x13, #(\xoff + 32)]
        movi    v28.4s, #0
        movi    v29.4s, #0
        sdot    v28.4s, v0.16b, v4.16b          // 4 lanes of 4 products each,
        sdot    v29.4s, v1.16b, v5.16b          // as vpmaddubsw + vpmaddwd
        scvtf   v28.4s, v28.4s
        scvtf   v29.4s, v29.4s
        fmla    v\a0\().4s, v28.4s, v\s\().s[\l0]
        fmla    v\a1\().4s, v29.4s, v\s\().s[\l0]
        movi    v28.4s, #0
        movi    v29.4s, #0
        sdot    v28.4s, v2.16b, v6.16b
        sdot    v29.4s, v3.16b, v7.16b
        scvtf   v28.4s, v28.4s
        scvtf   v29.4s, v29.4s
        fmla    v\b0\().4s, v28.4s, v\s\().s[\l1]
        fmla    v\b1\().4s, v29.4s, v\s\().s[\l1]
.endm

// ----------------------------------------------------------------------------
// matmul_q4_0_range: Q4_0 weights x Q8_0 activations, x86 order.
// acc0..acc3 (x86 ymm0..ymm3) = (v16,v17) (v18,v19) (v20,v21) (v22,v23).
// Per row: 128-weight steps (blocks 0..3 into acc0..acc3), a 64-weight tail
// into acc0 / acc1, then the Q8 reduction.
// ----------------------------------------------------------------------------
        .type matmul_q4_0_range, %function
matmul_q4_0_range:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
matmul_q4_0_range_x:
        subs    x6, x5, x4                      // rows_left
        b.le    9f
        add     x2, x2, x4, lsl #2
        and     x9, x3, #~127                   // K_128
        lsr     x10, x3, #1                     // K/2: scales start inside a row
        add     x1, x10, x3, lsr #4             // row_stride
        madd    x11, x4, x1, x0                 // w_cur
        movi    v30.16b, #0x0F
        movi    v31.16b, #8
1:
        add     x15, x11, x10                   // s_cur (fp16)
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        mov     x14, #0                         // activation offset
        mov     x4, #0                          // fp16 scale offset (xs = 2x)
        mov     x5, #0                          // packed offset
        cbz     x9, 3f
2:
        add     x12, x15, x5
        prfm    pldl1keep, [x12]                // as x86: s_cur + packed offset
        ldr     d24, [x15, x4]                  // 4x fp16 scale_w
        fcvtl   v24.4s, v24.4h
        add     x12, x8, x4, lsl #1
        ldr     q25, [x12]
        fmul    v24.4s, v24.4s, v25.4s
        add     x12, x11, x5
        add     x13, x7, x14
        Q4XGRP  1, 0, 0, 24, 16, 17, 0, 18, 19, 1
        Q4XGRP  1, 32, 64, 24, 20, 21, 2, 22, 23, 3
        add     x14, x14, #128
        add     x4, x4, #8
        add     x5, x5, #64
        cmp     x14, x9
        b.lo    2b
3:
        cmp     x14, x3
        b.hs    4f
        ldr     s24, [x15, x4]                  // 2x fp16 scale_w, rest 0
        fcvtl   v24.4s, v24.4h
        add     x12, x8, x4, lsl #1
        ldr     d25, [x12]
        fmul    v24.4s, v24.4s, v25.4s
        add     x12, x11, x5
        add     x13, x7, x14
        Q4XGRP  1, 0, 0, 24, 16, 17, 0, 18, 19, 1
        add     x14, x14, #64
        add     x4, x4, #4
        add     x5, x5, #32
        b       3b
4:
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v17.4s, v17.4s, v19.4s
        fadd    v20.4s, v20.4s, v22.4s
        fadd    v21.4s, v21.4s, v23.4s
        fadd    v16.4s, v16.4s, v20.4s
        fadd    v17.4s, v17.4s, v21.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   v17.4s, v17.4s, v17.4s
        faddp   s16, v16.2s
        faddp   s17, v17.2s
        fadd    s16, s16, s17
        Q4STORE 16
        add     x11, x11, x1
        subs    x6, x6, #1
        b.ne    1b
9:
        ret
        .size matmul_q4_0_range, . - matmul_q4_0_range

// ----------------------------------------------------------------------------
// matmul_q4k_range: Q4_K weights x Q8_0 activations, x86 order. acc0..acc3 as
// above, min term (x86 ymm12) = (v24, v25). Per super-block: blocks 0..3 into
// acc0..acc3 with S0..S3, blocks 4..7 into acc0..acc3 with S4..S7. Row:
// ((acc0+acc1)+(acc2+acc3)) - min, then the Q8 reduction.
// ----------------------------------------------------------------------------
        .type matmul_q4k_range, %function
matmul_q4k_range:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
        adrp    x16, q8_xsum
        add     x16, x16, :lo12:q8_xsum
matmul_q4k_range_x:
        subs    x6, x5, x4
        b.le    9f
        add     x2, x2, x4, lsl #2
        lsr     x10, x3, #1                     // K/2: headers start
        add     x1, x10, x3, lsr #4             // row_stride
        madd    x11, x4, x1, x0
        movi    v30.16b, #0x0F
        adrp    x12, q4k_sh
        ldr     q31, [x12, :lo12:q4k_sh]
1:
        add     x15, x11, x10                   // super-block headers
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        movi    v24.2d, #0
        movi    v25.2d, #0
        mov     x14, #0                         // activation offset: 0, 256, ..
        mov     x4, #0                          // xs / xsum byte offset: 0, 32, ..
        mov     x5, #0                          // packed offset: 0, 128, ..
2:
        add     x12, x15, x5
        prfm    pldl1keep, [x12]
        prfm    pldl1keep, [x12, #64]
        add     x12, x15, x4, lsr #1            // header: 16 bytes per super-block
        add     x13, x8, x4
        add     x17, x16, x4
        Q4KHDR  24, 25
        add     x12, x11, x5
        add     x13, x7, x14
        Q4XGRP  0, 0, 0, 26, 16, 17, 0, 18, 19, 1
        Q4XGRP  0, 32, 64, 26, 20, 21, 2, 22, 23, 3
        Q4XGRP  0, 64, 128, 27, 16, 17, 0, 18, 19, 1
        Q4XGRP  0, 96, 192, 27, 20, 21, 2, 22, 23, 3
        add     x14, x14, #256
        add     x4, x4, #32
        add     x5, x5, #128
        cmp     x14, x3
        b.lo    2b

        fadd    v16.4s, v16.4s, v18.4s
        fadd    v17.4s, v17.4s, v19.4s
        fadd    v20.4s, v20.4s, v22.4s
        fadd    v21.4s, v21.4s, v23.4s
        fadd    v16.4s, v16.4s, v20.4s
        fadd    v17.4s, v17.4s, v21.4s
        fsub    v16.4s, v16.4s, v24.4s
        fsub    v17.4s, v17.4s, v25.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   v17.4s, v17.4s, v17.4s
        faddp   s16, v16.2s
        faddp   s17, v17.2s
        fadd    s16, s16, s17
        Q4STORE 16
        add     x11, x11, x1
        subs    x6, x6, #1
        b.ne    1b
9:
        ret
        .size matmul_q4k_range, . - matmul_q4k_range

        .ifdef  A64_PORTABLE
        .arch   armv8-a
        .endif
        .else   // !A64_EXACT
// =============================== fast (Q4-A5) ===============================

// Unsigned-code int totals of four blocks -> v20 (lane k = block k): 64 packed
// bytes at [x12, #poff], 128 activations at [x13, #xoff]. v30 = 0x0F bytes.
// Temps v0-v7, v18-v23.
.macro  Q4FHALF poff, xoff
        ldp     q0, q1, [x12, #\poff]
        ldp     q2, q3, [x12, #(\poff + 32)]
        ldp     q4, q5, [x13, #\xoff]
        ldp     q6, q7, [x13, #(\xoff + 32)]
        and     v18.16b, v0.16b, v30.16b
        and     v19.16b, v1.16b, v30.16b
        ushr    v0.16b, v0.16b, #4
        ushr    v1.16b, v1.16b, #4
        movi    v20.4s, #0
        movi    v21.4s, #0
        Q4DOT   v20, v18, v4
        Q4DOT   v20, v19, v5
        Q4DOT   v21, v0, v6
        Q4DOT   v21, v1, v7
        ldp     q4, q5, [x13, #(\xoff + 64)]
        ldp     q6, q7, [x13, #(\xoff + 96)]
        and     v18.16b, v2.16b, v30.16b
        and     v19.16b, v3.16b, v30.16b
        ushr    v2.16b, v2.16b, #4
        ushr    v3.16b, v3.16b, #4
        movi    v22.4s, #0
        movi    v23.4s, #0
        Q4DOT   v22, v18, v4
        Q4DOT   v22, v19, v5
        Q4DOT   v23, v2, v6
        Q4DOT   v23, v3, v7
        addp    v20.4s, v20.4s, v21.4s
        addp    v22.4s, v22.4s, v23.4s
        addp    v20.4s, v20.4s, v22.4s
.endm

// ----------------------------------------------------------------------------
// matmul_q4_0_range (fast): F = v16, t = s17. x15 walks the scales, x16 q8_xi8.
// Prefetch as the x86 kernel (the row's scale area plus the packed offset: one
// row ahead of the codes).
// ----------------------------------------------------------------------------
        .type matmul_q4_0_range, %function
matmul_q4_0_range:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
        adrp    x17, q8_xi8
        add     x17, x17, :lo12:q8_xi8
matmul_q4_0_range_x:
        subs    x6, x5, x4
        b.le    9f
        add     x2, x2, x4, lsl #2
        mov     x16, x17                        // xi8
        and     x9, x3, #~127                   // K_128
        lsr     x10, x3, #1
        add     x1, x10, x3, lsr #4             // row_stride
        madd    x11, x4, x1, x0
        movi    v30.16b, #0x0F
1:
        add     x15, x11, x10                   // scales
        mov     x12, x11                        // codes
        mov     x13, x7                         // xq
        mov     x14, x8                         // xs
        mov     x17, x16                        // xi8
        movi    v16.2d, #0
        movi    v17.2d, #0
        mov     x4, x9
        cbz     x4, 3f
2:
        add     x5, x12, x10
        prfm    pldl1keep, [x5]
        Q4FHALF 0, 0
        ldr     q21, [x17], #16
        sub     v20.4s, v20.4s, v21.4s          // - 8 * sum(xq) per block
        scvtf   v20.4s, v20.4s
        ldr     d24, [x15], #8
        fcvtl   v24.4s, v24.4h
        ldr     q25, [x14], #16
        fmul    v24.4s, v24.4s, v25.4s
        fmla    v16.4s, v20.4s, v24.4s
        add     x12, x12, #64
        add     x13, x13, #128
        subs    x4, x4, #128
        b.ne    2b
3:
        cmp     x9, x3
        b.hs    4f
        // 64-weight tail: its two blocks into t, in order
        ldp     q0, q1, [x12]
        ldp     q4, q5, [x13]
        ldp     q6, q7, [x13, #32]
        and     v18.16b, v0.16b, v30.16b
        and     v19.16b, v1.16b, v30.16b
        ushr    v0.16b, v0.16b, #4
        ushr    v1.16b, v1.16b, #4
        movi    v20.4s, #0
        movi    v21.4s, #0
        Q4DOT   v20, v18, v4
        Q4DOT   v20, v19, v5
        Q4DOT   v21, v0, v6
        Q4DOT   v21, v1, v7
        addv    s20, v20.4s
        addv    s21, v21.4s
        fmov    w4, s20
        fmov    w5, s21
        ldp     w12, w13, [x17]
        sub     w4, w4, w12
        sub     w5, w5, w13
        scvtf   s20, w4
        scvtf   s21, w5
        ldr     h24, [x15]
        ldr     h25, [x15, #2]
        fcvt    s24, h24
        fcvt    s25, h25
        ldp     s22, s23, [x14]
        fmul    s24, s24, s22
        fmul    s25, s25, s23
        fmadd   s17, s20, s24, s17
        fmadd   s17, s21, s25, s17
4:
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        fadd    s16, s16, s17
        Q4STORE 16
        add     x11, x11, x1
        subs    x6, x6, #1
        b.ne    1b
9:
        ret
        .size matmul_q4_0_range, . - matmul_q4_0_range

// ----------------------------------------------------------------------------
// matmul_q4k_range (fast): F = v16, G = v17, S = v26 / v27.
// ----------------------------------------------------------------------------
        .type matmul_q4k_range, %function
matmul_q4k_range:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
        adrp    x16, q8_xsum
        add     x16, x16, :lo12:q8_xsum
matmul_q4k_range_x:
        subs    x6, x5, x4
        b.le    9f
        add     x2, x2, x4, lsl #2
        lsr     x10, x3, #1
        add     x1, x10, x3, lsr #4             // row_stride
        madd    x11, x4, x1, x0
        movi    v30.16b, #0x0F
        adrp    x12, q4k_sh
        ldr     q31, [x12, :lo12:q4k_sh]
1:
        add     x15, x11, x10                   // headers
        mov     x9, x11                         // codes
        mov     x14, x7                         // xq
        mov     x4, #0                          // xs / xsum byte offset
        mov     x5, x3                          // weights left
        movi    v16.2d, #0
        movi    v17.2d, #0
2:
        add     x12, x9, x10
        prfm    pldl1keep, [x12]
        prfm    pldl1keep, [x12, #64]
        mov     x12, x15
        add     x13, x8, x4
        add     x17, x16, x4
        Q4KHDR  17, 17
        mov     x12, x9
        mov     x13, x14
        Q4FHALF 0, 0
        scvtf   v20.4s, v20.4s
        fmla    v16.4s, v20.4s, v26.4s
        Q4FHALF 64, 128
        scvtf   v20.4s, v20.4s
        fmla    v16.4s, v20.4s, v27.4s
        add     x15, x15, #16
        add     x9, x9, #128
        add     x14, x14, #256
        add     x4, x4, #32
        subs    x5, x5, #256
        b.hi    2b

        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        faddp   v17.4s, v17.4s, v17.4s
        faddp   s17, v17.2s
        fsub    s16, s16, s17
        Q4STORE 16
        add     x11, x11, x1
        subs    x6, x6, #1
        b.ne    1b
9:
        ret
        .size matmul_q4k_range, . - matmul_q4k_range

        .endif  // A64_EXACT

// matmul_q8_0_range branches here when q8_wtype != 0 (plain kernels: every
// build except the run-time selection build). w16 = q8_wtype. Prompt chunks
// (q8b_n not 0): the kernel's _x entry through q8b_plain.
        .type q4_plain_dispatch, %function
q4_plain_dispatch:
        cmp     w16, #5
        b.eq    mxf4_dispatch                     // MXFP4 rows (mx.inc)
        cmp     w16, #3
        b.eq    q6_dispatch                     // Q6_K rows (q6k.inc)
        b.hi    q6m_dispatch                    // q | k Q4_K + v Q6_K (q6k.inc)
        .if     Q8B_PLAIN
        adrp    x17, q8b_n
        ldr     x17, [x17, :lo12:q8b_n]
        cbz     x17, 1f
        adr     x1, matmul_q4_0_range_x
        cmp     w16, #2
        b.ne    q8b_plain
        adr     x1, matmul_q4k_range_x
        b       q8b_plain
1:
        .endif
        cmp     w16, #2
        b.eq    matmul_q4k_range
        b       matmul_q4_0_range
        .size q4_plain_dispatch, . - q4_plain_dispatch

        .section .rodata
        .balign 16
q4k_sh: .hword  0, -2, -4, -6, -8, -10, -12, -14
        .text

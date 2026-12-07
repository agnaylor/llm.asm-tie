// ============================================================================
// q6k.inc -- Q6_K rows in fast mode (--fast, --fast-prompt), included by
// matmul.s. The arithmetic of shared/matmul_q6k.inc, the same bytes: per row
// and 32-weight block b of super-block s (b = 8s + i),
//   T_b = sum of x * sc_j * (q - 32) over the block, exact (integer)
//   F[b % 4] += float(T_b) * fl(d_s * xs_b)     (fused, in order of b)
//   out = ((F0 + F1) + (F2 + F3)) + 0
// Rows as the GGUF file has them: K / 256 blocks of 210 bytes (ql[128],
// qh[64], 16 int8 scales, fp16 d).
// ============================================================================


        .ifndef A64_PORTABLE
// Q6SUB i, s: sub-block i (16 weights) of the half in v8-v13 (ql in v8-v11,
// qh in v12-v13) at code offset \xoff: the codes q (0 .. 63) into v14, then
// v\s = sdot(0, q, x). v15, v22 temps; v29 = 0x0F, v30 = 0x30 bytes.
.macro  Q6SUB i, s, xoff
        .if     \i == 0
        and     v14.16b, v8.16b, v29.16b
        shl     v15.16b, v12.16b, #4
        bit     v14.16b, v15.16b, v30.16b
        .elseif \i == 1
        and     v14.16b, v9.16b, v29.16b
        shl     v15.16b, v13.16b, #4
        bit     v14.16b, v15.16b, v30.16b
        .elseif \i == 2
        and     v14.16b, v10.16b, v29.16b
        shl     v15.16b, v12.16b, #2
        bit     v14.16b, v15.16b, v30.16b
        .elseif \i == 3
        and     v14.16b, v11.16b, v29.16b
        shl     v15.16b, v13.16b, #2
        bit     v14.16b, v15.16b, v30.16b
        .elseif \i == 4
        ushr    v14.16b, v8.16b, #4
        bit     v14.16b, v12.16b, v30.16b
        .elseif \i == 5
        ushr    v14.16b, v9.16b, #4
        bit     v14.16b, v13.16b, v30.16b
        .elseif \i == 6
        ushr    v14.16b, v10.16b, #4
        ushr    v15.16b, v12.16b, #2
        bit     v14.16b, v15.16b, v30.16b
        .else
        ushr    v14.16b, v11.16b, #4
        ushr    v15.16b, v13.16b, #2
        bit     v14.16b, v15.16b, v30.16b
        .endif
        ldr     q22, [x13, #\xoff]
        movi    v\s\().2d, #0
        sdot    v\s\().4s, v14.16b, v22.16b
.endm
// Q6HALF h, scA, scB, out: half h (weights 128h .. 128h + 127) of the
// super-block at x12 against the codes at x13: block totals T of blocks
// 4h .. 4h + 3 into v<out>: per sub-block j the sum of q * x, minus 32 S16_j
// (the table at x16), times sc_j; pairs of sub-blocks added.
.macro  Q6HALF h, scA, scB, out
        ldp     q8, q9, [x12, #(64 * \h)]
        ldp     q10, q11, [x12, #(64 * \h + 32)]
        ldp     q12, q13, [x12, #(128 + 32 * \h)]
        Q6SUB   0, 0, (128 * \h)
        Q6SUB   1, 1, (128 * \h + 16)
        Q6SUB   2, 2, (128 * \h + 32)
        Q6SUB   3, 3, (128 * \h + 48)
        Q6SUB   4, 4, (128 * \h + 64)
        Q6SUB   5, 5, (128 * \h + 80)
        Q6SUB   6, 6, (128 * \h + 96)
        Q6SUB   7, 7, (128 * \h + 112)
        addp    v0.4s, v0.4s, v1.4s
        addp    v2.4s, v2.4s, v3.4s
        addp    v4.4s, v4.4s, v5.4s
        addp    v6.4s, v6.4s, v7.4s
        addp    v0.4s, v0.4s, v2.4s             // sub-blocks 8h .. 8h + 3: sum of q * x
        addp    v4.4s, v4.4s, v6.4s             // 8h + 4 .. 8h + 7
        ldp     q1, q3, [x16, #(32 * \h)]       // their 32 * S16
        sub     v0.4s, v0.4s, v1.4s             // sum of (q - 32) * x
        sub     v4.4s, v4.4s, v3.4s
        mul     v0.4s, v0.4s, v\scA\().4s
        mul     v4.4s, v4.4s, v\scB\().4s
        addp    v\out\().4s, v0.4s, v4.4s       // T of blocks 4h .. 4h + 3
.endm

// ----------------------------------------------------------------------------
// q6v_range (x0 W, x2 out, x3 K, x4 r0, x5 r1): one token (q8_xq, q8_xs).
// q6v_range_x: the same on x7 = codes, x8 = block scales. The rows are at
// g_q6w (W may be the Q8_0 rows of the same matrix). Per call, 32 times the
// sum of each 16 activation codes (S16) goes to the stack; per 16 weights,
// sdot of the 6-bit codes with the activation codes; addp folds them per
// sub-block, sc_j scales them, addp gives the block totals.
// Clobbers x0, x1, x6, x9-x17, v0-v7, v16-v31.
// ----------------------------------------------------------------------------
        .type q6v_range, %function
q6v_range:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
q6v_range_x:
        subs    x6, x5, x4
        b.le    9f
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     d8, d9, [sp, #16]
        stp     d10, d11, [sp, #32]
        stp     d12, d13, [sp, #48]
        stp     d14, d15, [sp, #64]
        lsr     x9, x3, #2                      // K / 16 int32: K / 4 bytes
        add     x9, x9, #15
        and     x9, x9, #-16
        sub     sp, sp, x9
        mov     x16, sp
        movi    v29.16b, #1
        mov     x9, #0                          // code offset
        mov     x10, x16
3:
        ldr     q0, [x7, x9]
        movi    v1.2d, #0
        sdot    v1.4s, v0.16b, v29.16b          // sums of 4
        addv    s1, v1.4s                       // sum of 16
        shl     v1.4s, v1.4s, #5                // times 32
        str     s1, [x10], #4
        add     x9, x9, #16
        cmp     x9, x3
        b.lo    3b
        add     x2, x2, x4, lsl #2
        lsr     x10, x3, #8                     // super-blocks per row
        mov     x9, #210
        mul     x1, x10, x9                     // row bytes
        adrp    x0, g_q6w                       // the Q6_K rows (W may be the Q8_0 ones)
        ldr     x0, [x0, :lo12:g_q6w]
        madd    x11, x4, x1, x0                 // row r0
        movi    v29.16b, #0x0F
        movi    v30.16b, #0x30
        mov     x17, x16                        // S16 table
1:
        movi    v28.2d, #0                      // F0..F3
        mov     x12, x11                        // super-block
        mov     x13, x7                         // codes
        mov     x14, x8                         // block scales
        mov     x16, x17
        mov     x15, x10
2:
        ldr     q16, [x12, #192]                // sc[0..15]
        sxtl    v17.8h, v16.8b
        sxtl2   v18.8h, v16.16b
        sxtl    v24.4s, v17.4h                  // sc 0..3
        sxtl2   v25.4s, v17.8h                  // sc 4..7
        sxtl    v26.4s, v18.4h                  // sc 8..11
        sxtl2   v27.4s, v18.8h                  // sc 12..15
        Q6HALF  0, 24, 25, 19                   // T_0 .. T_3
        Q6HALF  1, 26, 27, 20                   // T_4 .. T_7
        scvtf   v19.4s, v19.4s
        scvtf   v20.4s, v20.4s
        ldr     h16, [x12, #208]
        fcvt    s16, h16                        // d
        ldp     q17, q18, [x14]                 // xs of the 8 blocks
        fmul    v17.4s, v17.4s, v16.s[0]        // fl(d * xs_b)
        fmul    v18.4s, v18.4s, v16.s[0]
        fmla    v28.4s, v19.4s, v17.4s          // blocks 8s .. 8s + 3
        fmla    v28.4s, v20.4s, v18.4s          // blocks 8s + 4 .. 8s + 7
        add     x12, x12, #210
        add     x13, x13, #256
        add     x14, x14, #32
        add     x16, x16, #64
        subs    x15, x15, #1
        b.ne    2b
        faddp   v28.4s, v28.4s, v28.4s          // F0 + F1, F2 + F3
        faddp   s28, v28.2s                     // (F0 + F1) + (F2 + F3)
        movi    v16.2d, #0
        fadd    s28, s28, s16                   // + t (0)
        str     s28, [x2], #4
        add     x11, x11, x1
        subs    x6, x6, #1
        b.ne    1b
        mov     sp, x29
        ldp     d14, d15, [sp, #64]
        ldp     d12, d13, [sp, #48]
        ldp     d10, d11, [sp, #32]
        ldp     d8, d9, [sp, #16]
        ldp     x29, x30, [sp], #80
9:
        ret
        .size q6v_range, . - q6v_range

// q6_dispatch (matmul_q8_0_range's arguments, weight type 3): one token:
// q6v_range; several (q8b_n): q6v_range_x per vector through q8b_plain.
        .type q6_dispatch, %function
q6_dispatch:
        .if     Q8B_PLAIN
        adrp    x17, q8b_n
        ldr     x17, [x17, :lo12:q8b_n]
        cbz     x17, q6v_range
        adr     x1, q6v_range_x
        b       q8b_plain
        .else
        b       q6v_range
        .endif
        .size q6_dispatch, . - q6_dispatch

// ----------------------------------------------------------------------------
// Weight type 4 (--fast-native): a q | k | v group whose q and k are Q4_K and
// v is Q6_K in the file (shared/matmul_q6k.inc q6m_range, the same bytes).
// gguf.s keeps a copy for generating: rows below g_q6split are Q4_K rows at
// g_q4mw (matmul_q4k_range), the others Q6_K rows (q6v_range; row r at
// g_q6w + r * row bytes). q6m_range (x2 out, x3 K, x4 r0, x5 r1): one token;
// q6m_range_x: x7 codes, x8 block scales, x16 block sums.
// ----------------------------------------------------------------------------
        .type q6m_range, %function
q6m_range:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
        adrp    x16, q8_xsum
        add     x16, x16, :lo12:q8_xsum
q6m_range_x:
        cmp     x4, x5
        b.hs    9f
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x2
        mov     x20, x3
        mov     x21, x4
        mov     x22, x5
        mov     x23, x7
        mov     x24, x8
        mov     x25, x16
        adrp    x9, g_q6split
        ldr     x26, [x9, :lo12:g_q6split]
        cmp     x21, x26
        b.hs    1f
        adrp    x0, g_q4mw
        ldr     x0, [x0, :lo12:g_q4mw]
        mov     x2, x19
        mov     x3, x20
        mov     x4, x21
        cmp     x22, x26
        csel    x5, x22, x26, lo                // min(r1, split)
        mov     x7, x23
        mov     x8, x24
        mov     x16, x25
        bl      matmul_q4k_range_x
1:
        cmp     x22, x26
        b.ls    2f
        cmp     x21, x26
        csel    x4, x21, x26, hi                // max(r0, split)
        mov     x2, x19
        mov     x3, x20
        mov     x5, x22
        mov     x7, x23
        mov     x8, x24
        bl      q6v_range_x
2:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
9:
        ret
        .size q6m_range, . - q6m_range

// q6m_dispatch (matmul_q8_0_range's arguments, weight type 4): one token:
// q6m_range; several (q8b_n): q6m_range_x per vector through q8b_plain.
        .type q6m_dispatch, %function
q6m_dispatch:
        .if     Q8B_PLAIN
        adrp    x17, q8b_n
        ldr     x17, [x17, :lo12:q8b_n]
        cbz     x17, q6m_range
        adr     x1, q6m_range_x
        b       q8b_plain
        .else
        b       q6m_range
        .endif
        .size q6m_dispatch, . - q6m_dispatch

        .else   // A64_PORTABLE: the ARMv8.0 exact build has no fast modes (no sdot here)
        .type q6v_range, %function
q6v_range:
q6v_range_x:
q6_dispatch:
q6m_range:
q6m_range_x:
q6m_dispatch:
        brk     #0
        .size q6v_range, . - q6v_range
        .endif

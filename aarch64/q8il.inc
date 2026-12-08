// ============================================================================
// q8il.inc -- row-interleaved Q8_0 copy and its kernels (included by matmul.s
// in the tunable fast build with Q8T_REPACK=1, and in the run-time selection
// build, Q8_RTSEL=1, for il16sdot / il8mmla; see DESIGN.md "Interleaved").
//
// Layout of one group of 4 rows (4g .. 4g+3) of a matrix with K columns:
// K/32 blocks of 128 + 4*ss bytes (ss = 2 for fp16 scales, 4 for fp32). Block
// b holds its 128 weight bytes, chunk c (Q8_IL bytes) of row r at
// (c*4 + r) * Q8_IL, then the 4 rows' scales as in the file, row r at
// 128 + r*ss. Scales sit next to their weights, so the kernel reads one
// stream; with the scales after all weights of the group it stalled on the
// scale loads (Neoverse V1, long rows).
// Group stride = 4 * row_stride, i.e. the copy has the same size as the
// original plus zero rows padding M up to a multiple of 4 (outputs of pad rows
// are computed and discarded).
//
// Arithmetic = A5 (V19): per block one exact int total per row, one scvtf, one
// fmla per block into F[b % 4] (tail blocks into t), row result
// ((F0+F1)+(F2+F3)) + t. Here the 4 rows sit in the 4 lanes, so the per-lane
// operation sequence is the same as V19's per row: identical bytes.
// ============================================================================

        .include "constants.inc"
        .if     Q8_MMLA || Q8_RTSEL
        .arch_extension i8mm                    // Q8_RTSEL: smmla only runs with HWCAP2_I8MM
        .endif

        .equ    Q8_TAB_MAX, 1024
        .equ    Q8_MADV_HUGEPAGE, 14            // include/uapi/asm-generic/mman-common.h
        .equ    Q8_SYS_MADVISE, 233             // include/uapi/asm-generic/unistd.h

        .global q8_register

// U (v26) = per-row int totals of one block: x in v0/v1, the block's 128
// weight bytes in v2-v7, v24, v25 (16-byte pieces 0..7).
.macro  QIU
        .if     Q8_IL == 8
        movi    v26.4s, #0                      // rows 0,1
        movi    v27.4s, #0                      // rows 2,3
        .irp    c, 0, 1, 2, 3
        .if     \c == 0
        dup     v28.2d, v0.d[0]
        .elseif \c == 1
        dup     v28.2d, v0.d[1]
        .elseif \c == 2
        dup     v28.2d, v1.d[0]
        .else
        dup     v28.2d, v1.d[1]
        .endif
        .if     \c == 0
        QIDOT   26, 2
        QIDOT   27, 3
        .elseif \c == 1
        QIDOT   26, 4
        QIDOT   27, 5
        .elseif \c == 2
        QIDOT   26, 6
        QIDOT   27, 7
        .else
        QIDOT   26, 24
        QIDOT   27, 25
        .endif
        .endr
        .if     Q8_MMLA
        uzp1    v26.4s, v26.4s, v27.4s          // [r0 r0 r1 r1],[r2 r2 r3 r3] -> [r0 r1 r2 r3]
        .else
        addp    v26.4s, v26.4s, v27.4s
        .endif
        .elseif Q8_IL == 4                      // piece c = 4 bytes of each of the 4 rows
        movi    v26.4s, #0                      // lanes are rows: no reduction
        movi    v27.4s, #0
        sdot    v26.4s, v2.16b, v0.4b[0]
        sdot    v27.4s, v3.16b, v0.4b[1]
        sdot    v26.4s, v4.16b, v0.4b[2]
        sdot    v27.4s, v5.16b, v0.4b[3]
        sdot    v26.4s, v6.16b, v1.4b[0]
        sdot    v27.4s, v7.16b, v1.4b[1]
        sdot    v26.4s, v24.16b, v1.4b[2]
        sdot    v27.4s, v25.16b, v1.4b[3]
        add     v26.4s, v26.4s, v27.4s
        .else
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        .if     Q8_IL == 16                     // piece (c*4 + r)
        sdot    v26.4s, v2.16b, v0.16b
        sdot    v26.4s, v6.16b, v1.16b
        sdot    v27.4s, v3.16b, v0.16b
        sdot    v27.4s, v7.16b, v1.16b
        sdot    v28.4s, v4.16b, v0.16b
        sdot    v28.4s, v24.16b, v1.16b
        sdot    v29.4s, v5.16b, v0.16b
        sdot    v29.4s, v25.16b, v1.16b
        .else                                   // IL 32: piece (r*2 + c)
        sdot    v26.4s, v2.16b, v0.16b
        sdot    v26.4s, v3.16b, v1.16b
        sdot    v27.4s, v4.16b, v0.16b
        sdot    v27.4s, v5.16b, v1.16b
        sdot    v28.4s, v6.16b, v0.16b
        sdot    v28.4s, v7.16b, v1.16b
        sdot    v29.4s, v24.16b, v0.16b
        sdot    v29.4s, v25.16b, v1.16b
        .endif
        addp    v26.4s, v26.4s, v27.4s
        addp    v28.4s, v28.4s, v29.4s
        addp    v26.4s, v26.4s, v28.4s
        .endif
.endm

.macro  QIDOT acc, w
        .if     Q8_MMLA
        smmla   v\acc\().4s, v\w\().16b, v28.16b
        .else
        sdot    v\acc\().4s, v\w\().16b, v28.16b
        .endif
.endm

// One block: G (v<g>) += float(U) * (ws[4 rows] * xs.s[lane])
.macro  QIBLK fp16, g, lane
        ldp     q0, q1, [x13], #32
        ldp     q2, q3, [x15]
        ldp     q4, q5, [x15, #32]
        ldp     q6, q7, [x15, #64]
        ldp     q24, q25, [x15, #96]
        .if     \fp16
        ldr     d21, [x15, #128]
        add     x15, x15, #136
        .else
        ldr     q21, [x15, #128]
        add     x15, x15, #144
        .endif
        QIU
        scvtf   v26.4s, v26.4s
        .if     \fp16
        fcvtl   v21.4s, v21.4h
        .endif
        fmul    v23.4s, v21.4s, v22.s[\lane]
        fmla    v\g\().4s, v26.4s, v23.4s
.endm

// ----------------------------------------------------------------------------
// q8i_range: x0 = interleaved base (group 0), x2 out, x3 K, x4 r0, x5 r1
// (r0 < r1). Leaf; clobbers x0-x17, v0-v7, v16-v31.
// ----------------------------------------------------------------------------
.macro  QIRANGE fp16
        .if     \fp16
        add     x10, x3, x3, lsr #4
        .else
        add     x10, x3, x3, lsr #3
        .endif
        lsl     x10, x10, #2                    // group stride
        lsr     x1, x4, #2                      // g
        add     x6, x5, #3
        lsr     x6, x6, #2                      // g_end
        madd    x12, x1, x10, x0                // group ptr
1:
        mov     x13, x7
        mov     x14, x8
        mov     x15, x12
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        mov     x17, x9
        cbz     x17, 3f
2:
        ldr     q22, [x14], #16
        QIBLK   \fp16, 16, 0
        QIBLK   \fp16, 17, 1
        QIBLK   \fp16, 18, 2
        QIBLK   \fp16, 19, 3
        subs    x17, x17, #128
        b.ne    2b
3:
        sub     x17, x3, x9
        cbz     x17, 5f
4:
        ldr     s22, [x14], #4
        QIBLK   \fp16, 20, 0
        subs    x17, x17, #32
        b.ne    4b
5:
        fadd    v16.4s, v16.4s, v17.4s
        fadd    v18.4s, v18.4s, v19.4s
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v16.4s, v16.4s, v20.4s
        cmeq    v29.4s, v16.4s, v30.4s          // A64 default NaN -> x86's
        bit     v16.16b, v31.16b, v29.16b
        lsl     x13, x1, #2                     // first row of the group
        add     x14, x2, x13, lsl #2
        cmp     x13, x4
        b.lo    6f
        add     x15, x13, #4
        cmp     x15, x5
        b.hi    6f
        str     q16, [x14]
        b       7f
6:
        QILANE  0
        QILANE  1
        QILANE  2
        QILANE  3
7:
        add     x12, x12, x10
        add     x1, x1, #1
        cmp     x1, x6
        b.lo    1b
.endm

// store lane l of v16 if r0 <= first_row + l < r1 (x13 first row, x14 out)
.macro  QILANE l
        add     x15, x13, #\l
        cmp     x15, x4
        b.lo    8f
        cmp     x15, x5
        b.hs    8f
        add     x17, x14, #(4 * \l)
        st1     {v16.s}[\l], [x17]
8:
.endm

// Q8IL_FUNCS sfx: q8i_range<sfx> and q8_repack_rows<sfx> for the current
// Q8_IL / Q8_MMLA (expanded once per interleave in the Q8_RTSEL build).
.macro  Q8IL_FUNCS sfx
        .type q8i_range\sfx, %function
q8i_range\sfx:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
q8i_range\sfx\()_x:                             // x7 codes, x8 scales (q8b_plain)
        and     x9, x3, #~127
        movz    w10, #0x7FC0, lsl #16
        dup     v30.4s, w10
        movz    w10, #0xFFC0, lsl #16
        dup     v31.4s, w10
        adrp    x10, g_fp16_scales
        ldr     w10, [x10, :lo12:g_fp16_scales]
        cbnz    w10, 20f
        QIRANGE 0
        ret
20:
        QIRANGE 1
        ret
        .size q8i_range\sfx, . - q8i_range\sfx

// ----------------------------------------------------------------------------
// q8_repack_rows(x0 W, x1 row_lo, x2 row_hi, x3 K, x4 dst, x5 g0): writes rows
// [row_lo, row_hi) of the plain matrix W into the interleaved buffer dst whose
// first group is g0. Other rows of dst are left as they are (zero). Leaf.
// ----------------------------------------------------------------------------
        .type q8_repack_rows\sfx, %function
q8_repack_rows\sfx:
        adrp    x6, g_fp16_scales
        ldr     w6, [x6, :lo12:g_fp16_scales]
        cmp     w6, #0
        mov     x7, #4
        mov     x8, #2
        csel    x7, x8, x7, ne                  // ss
        lsr     x8, x3, #3
        lsr     x9, x3, #4
        csel    x8, x9, x8, ne
        add     x8, x8, x3                      // row stride
        lsl     x9, x8, #2                      // group stride
        lsr     x10, x3, #5                     // nb
1:
        cmp     x1, x2
        b.hs    9f
        madd    x11, x1, x8, x0                 // src row
        lsr     x12, x1, #2
        sub     x12, x12, x5
        madd    x12, x12, x9, x4                // group base
        and     x13, x1, #3                     // r
        // weights
        mov     x14, x11
        mov     x15, #Q8_IL
        madd    x15, x13, x15, x12              // dst + r*IL
        mov     x16, x10
2:
        .if     Q8_IL == 8
        ldp     x6, x17, [x14]
        str     x6, [x15]
        str     x17, [x15, #32]
        ldp     x6, x17, [x14, #16]
        str     x6, [x15, #64]
        str     x17, [x15, #96]
        .elseif Q8_IL == 4
        .irp    c, 0, 2, 4, 6
        ldp     w6, w17, [x14, #(\c * 4)]
        str     w6, [x15, #(\c * 16)]
        str     w17, [x15, #((\c + 1) * 16)]
        .endr
        .elseif Q8_IL == 16
        ldp     q0, q1, [x14]
        str     q0, [x15]
        str     q1, [x15, #64]
        .else
        ldp     q0, q1, [x14]
        stp     q0, q1, [x15]
        .endif
        add     x14, x14, #32
        add     x15, x15, #128
        add     x15, x15, x7, lsl #2            // block stride 128 + 4*ss
        subs    x16, x16, #1
        b.ne    2b
        // scales
        add     x14, x11, x3                    // src scales
        add     x15, x12, #128
        madd    x15, x13, x7, x15               // dst + 128 + r*ss
        mov     x16, x10
        cmp     x7, #2
        b.ne    4f
3:
        ldrh    w6, [x14], #2
        strh    w6, [x15]
        add     x15, x15, #136
        subs    x16, x16, #1
        b.ne    3b
        b       5f
4:
        ldr     w6, [x14], #4
        str     w6, [x15]
        add     x15, x15, #144
        subs    x16, x16, #1
        b.ne    4b
5:
        add     x1, x1, #1
        b       1b
9:
        ret
        .size q8_repack_rows\sfx, . - q8_repack_rows\sfx

// ----------------------------------------------------------------------------
// q8_unpack_row(x0 interleaved base, x1 row, x2 K, x3 dst): the reverse of
// q8_repack_rows for one row: its K weights and scales as in the file
// (token lookups in an interleaved embedding). Leaf; clobbers x6-x17, v0, v1.
// ----------------------------------------------------------------------------
        .type q8_unpack_row\sfx, %function
q8_unpack_row\sfx:
        adrp    x6, g_fp16_scales
        ldr     w6, [x6, :lo12:g_fp16_scales]
        cmp     w6, #0
        mov     x7, #4
        mov     x8, #2
        csel    x7, x8, x7, ne                  // ss
        lsr     x8, x2, #3
        lsr     x9, x2, #4
        csel    x8, x9, x8, ne
        add     x8, x8, x2                      // row stride
        lsl     x9, x8, #2                      // group stride
        lsr     x10, x2, #5                     // nb
        lsr     x12, x1, #2
        madd    x12, x12, x9, x0                // group base
        and     x13, x1, #3                     // r
        mov     x14, x3
        mov     x15, #Q8_IL
        madd    x15, x13, x15, x12              // src + r*IL
        mov     x16, x10
1:
        .if     Q8_IL == 8
        ldr     x6, [x15]
        ldr     x17, [x15, #32]
        stp     x6, x17, [x14]
        ldr     x6, [x15, #64]
        ldr     x17, [x15, #96]
        stp     x6, x17, [x14, #16]
        .elseif Q8_IL == 4
        .irp    c, 0, 2, 4, 6
        ldr     w6, [x15, #(\c * 16)]
        ldr     w17, [x15, #((\c + 1) * 16)]
        stp     w6, w17, [x14, #(\c * 4)]
        .endr
        .elseif Q8_IL == 16
        ldr     q0, [x15]
        ldr     q1, [x15, #64]
        stp     q0, q1, [x14]
        .else
        ldp     q0, q1, [x15]
        stp     q0, q1, [x14]
        .endif
        add     x14, x14, #32
        add     x15, x15, #128
        add     x15, x15, x7, lsl #2            // block stride 128 + 4*ss
        subs    x16, x16, #1
        b.ne    1b
        add     x14, x3, x2                     // dst scales
        add     x15, x12, #128
        madd    x15, x13, x7, x15               // src + 128 + r*ss
        mov     x16, x10
        cmp     x7, #2
        b.ne    3f
2:
        ldrh    w6, [x15]
        strh    w6, [x14], #2
        add     x15, x15, #136
        subs    x16, x16, #1
        b.ne    2b
        ret
3:
        ldr     w6, [x15]
        str     w6, [x14], #4
        add     x15, x15, #144
        subs    x16, x16, #1
        b.ne    3b
        ret
        .size q8_unpack_row\sfx, . - q8_unpack_row\sfx

.endm

        .if     Q8_RTSEL
        .set    Q8_IL, 16
        .set    Q8_MMLA, 0
        Q8IL_FUNCS _il16
        .set    Q8_IL, 8
        .set    Q8_MMLA, 1
        Q8IL_FUNCS _il8m
        .set    Q8_IL, 4
        .set    Q8_MMLA, 0
        Q8IL_FUNCS _il4
        .else
        Q8IL_FUNCS _t
        .endif

// ----------------------------------------------------------------------------
// q8_row_stride(x0 K, x1 wtype) -> x0: bytes per row in the file. wtype 0:
// Q8_0 (K + K/8 or K + K/16 by g_fp16_scales); 1 / 2: Q4_0 / Q4_K
// (K/2 + K/16). Leaf; clobbers x9.
// q8_group_stride(x0 K, x1 wtype) -> x0: bytes per 4-row group of the
// interleaved copy: 4 * row stride, Q4_K: K/256 * 592 (q4il.inc).
// ----------------------------------------------------------------------------
        .type q8_row_stride, %function
q8_row_stride:
        cbnz    x1, 2f
        adrp    x9, g_fp16_scales
        ldr     w9, [x9, :lo12:g_fp16_scales]
        cbnz    w9, 1f
        add     x0, x0, x0, lsr #3
        ret
1:
        add     x0, x0, x0, lsr #4
        ret
2:
        lsr     x9, x0, #1
        add     x0, x9, x0, lsr #4
        ret
        .size q8_row_stride, . - q8_row_stride

        .type q8_group_stride, %function
q8_group_stride:
        cmp     x1, #2
        b.eq    1f
        mov     x10, x30
        bl      q8_row_stride
        lsl     x0, x0, #2
        ret     x10
1:
        add     x9, x0, x0, lsl #2
        add     x9, x9, x0, lsl #5
        lsr     x0, x9, #4                      // K * 37 / 16
        ret
        .size q8_group_stride, . - q8_group_stride

// ----------------------------------------------------------------------------
// void *q8_register(x0 W, x1 M, x2 K, x3 wtype): interleaved copy of W
// (anonymous mmap, MADV_HUGEPAGE when Q8T_THP=1 and always in the Q8_RTSEL
// build), entered in the lookup table. wtype: 0 Q8_0, 1 Q4_0, 2 Q4_K (the
// tunable repack build knows Q8_0 only). In the Q8_RTSEL build, when the
// kernel selected for that weight type has no repack function (a plain
// kernel: the NUMA copy) it is a plain byte copy of the matrix instead,
// without madvise. Returns the copy or 0 (no memory / table full: matmul
// then uses W directly, same bytes). The table is kept sorted by W.
// Must run before any thread calls matmul_q8_0_range (single-threaded).
// ----------------------------------------------------------------------------
        .type q8_register, %function
q8_register:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0                         // W
        mov     x20, x1                         // M
        mov     x21, x2                         // K
        mov     x25, x3                         // wtype
        adrp    x9, q8_tab_n
        ldr     x9, [x9, :lo12:q8_tab_n]
        cmp     x9, #Q8_TAB_MAX
        b.hs    8f
        .if     Q8_RTSEL
        adrp    x9, q8_rp_fn
        add     x9, x9, :lo12:q8_rp_fn
        ldr     x24, [x9, x25, lsl #3]          // 0: plain copy
        cbnz    x24, 30f
        mov     x0, x21
        mov     x1, x25
        bl      q8_row_stride
        mul     x22, x0, x20                    // size
        b       31f
30:
        .else
        cbnz    x25, 8f                         // Q8_0 only
        .endif
        mov     x0, x21
        mov     x1, x25
        bl      q8_group_stride
        add     x1, x20, #3
        lsr     x1, x1, #2
        mul     x22, x0, x1                     // size
31:
        mov     x0, x22
        bl      sys_mmap_anon
        tbnz    x0, #63, 8f
        mov     x23, x0                         // copy
        .if     Q8_THP
        .if     Q8_RTSEL
        cbz     x24, 32f
        .endif
        mov     x1, x22
        mov     x2, #Q8_MADV_HUGEPAGE
        mov     x8, #Q8_SYS_MADVISE
        svc     #0                              // advisory: result ignored
32:
        .endif
        mov     x0, x19
        mov     x1, #0
        mov     x2, x20
        mov     x3, x21
        mov     x4, x23
        mov     x5, #0
        .if     Q8_RTSEL
        cbz     x24, 33f
        blr     x24                             // the selected kernel's layout
        b       34f
33:
        mov     x1, x22
        bl      q8_copy_plain
34:
        .else
        bl      q8_repack_rows_t
        .endif
        adrp    x9, q8_tab_n                    // insert {W, copy}, sorted by W
        ldr     x10, [x9, :lo12:q8_tab_n]
        adrp    x11, q8_tab
        add     x11, x11, :lo12:q8_tab
        add     x15, x10, #1
35:
        cbz     x10, 36f
        sub     x12, x10, #1
        add     x13, x11, x12, lsl #4
        ldp     x14, x16, [x13]
        cmp     x14, x19
        b.ls    36f
        stp     x14, x16, [x13, #16]
        mov     x10, x12
        b       35b
36:
        add     x13, x11, x10, lsl #4
        stp     x19, x23, [x13]
        str     x15, [x9, :lo12:q8_tab_n]
        mov     x0, x23
        b       9f
8:
        mov     x0, #0
9:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size q8_register, . - q8_register

// ----------------------------------------------------------------------------
// What loader.s needs to put a matrix straight into its kernel's layout.
//
// q8_layout(x0 M, x1 K, x2 wtype) -> x0 = repack function of the kernel
//   selected for that weight type (rows [lo, hi) of a plain matrix into the
//   interleaved one, as q8_repack_rows), or 0: the kernel reads the file
//   layout. With a function: x1 = bytes of the interleaved matrix, x2 = 1 if
//   huge pages are wanted for it. Clobbers x9-x13.
// q8_layout_id() -> x0: names the layouts q8_layout hands out (the selected
//   kernels), so a model loaded earlier is not run with other kernels.
// q8_tab_add(x0 W, x1 copy) -> 0, or -1 (table full): matmul on W uses copy.
// q8_emb_row(x0 W, x1 row, x2 K, x3 wtype, x4 file row stride) -> x0 = that
//   row in the file layout: in place, or, when W is an interleaved matrix
//   (W is in the table and its kernel has a repack function), unpacked into
//   q8_row_tmp. One caller at a time (transformer_forward, token lookup).
// ----------------------------------------------------------------------------
        .global q8_layout
        .global q8_layout_id
        .global q8_tab_add
        .global q8_emb_row
        .type q8_layout, %function
q8_layout:
        .if     Q8_RTSEL
        adrp    x9, q8_rp_fn
        add     x9, x9, :lo12:q8_rp_fn
        ldr     x13, [x9, x2, lsl #3]
        cbz     x13, 8f
        .else
        cbnz    x2, 8f                          // tunable repack build: Q8_0 only
        adrp    x13, q8_repack_rows_t
        add     x13, x13, :lo12:q8_repack_rows_t
        .endif
        mov     x11, x30
        add     x12, x0, #3
        lsr     x12, x12, #2                    // groups
        mov     x0, x1
        mov     x1, x2
        bl      q8_group_stride
        mul     x1, x0, x12
        mov     x0, x13
        mov     x2, #Q8_THP
        .if     Q8_RTSEL
        adrp    x9, q8_numa_on                  // weights across NUMA nodes: 4 KiB
        ldr     x9, [x9, :lo12:q8_numa_on]      // pages (huge pages put each 2 MiB
        cmp     x9, #0                          // on one node; DESIGN.md "NUMA
        csel    x2, x2, xzr, eq                 // weight copy")
        .endif
        ret     x11
8:
        mov     x0, #0
        ret
        .size q8_layout, . - q8_layout

        .type q8_layout_id, %function
q8_layout_id:
        .if     Q8_RTSEL
        adrp    x9, q8_sel_id
        ldr     x0, [x9, :lo12:q8_sel_id]
        adrp    x9, q4_sel_id
        ldr     x9, [x9, :lo12:q4_sel_id]
        orr     x0, x0, x9, lsl #8
        orr     x0, x0, #0x10000
        .else
        mov     x0, #0x20000
        .endif
        ret
        .size q8_layout_id, . - q8_layout_id

        .type q8_tab_add, %function
q8_tab_add:
        adrp    x9, q8_tab_n                    // insert {W, copy}, sorted by W
        ldr     x10, [x9, :lo12:q8_tab_n]
        cmp     x10, #Q8_TAB_MAX
        b.hs    8f
        adrp    x11, q8_tab
        add     x11, x11, :lo12:q8_tab
        add     x15, x10, #1
1:
        cbz     x10, 2f
        sub     x12, x10, #1
        add     x13, x11, x12, lsl #4
        ldp     x14, x16, [x13]
        cmp     x14, x0
        b.ls    2f
        stp     x14, x16, [x13, #16]
        mov     x10, x12
        b       1b
2:
        add     x13, x11, x10, lsl #4
        stp     x0, x1, [x13]
        str     x15, [x9, :lo12:q8_tab_n]
        mov     x0, #0
        ret
8:
        mov     x0, #-1
        ret
        .size q8_tab_add, . - q8_tab_add

        .type q8_emb_row, %function
q8_emb_row:
        adrp    x9, q8_tab_n
        ldr     x9, [x9, :lo12:q8_tab_n]
        adrp    x10, q8_tab
        add     x10, x10, :lo12:q8_tab
1:
        cbz     x9, 8f
        ldp     x11, x12, [x10], #16
        cmp     x11, x0
        b.eq    2f
        sub     x9, x9, #1
        b       1b
2:
        mov     x0, x12                         // the copy
        .if     Q8_RTSEL
        adrp    x9, q8_rp_fn
        add     x9, x9, :lo12:q8_rp_fn
        ldr     x9, [x9, x3, lsl #3]
        adrp    x11, q8_unpack_row_il16
        add     x11, x11, :lo12:q8_unpack_row_il16
        adrp    x10, q8_repack_rows_il16
        add     x10, x10, :lo12:q8_repack_rows_il16
        cmp     x9, x10
        b.eq    3f
        adrp    x11, q8_unpack_row_il8m
        add     x11, x11, :lo12:q8_unpack_row_il8m
        adrp    x10, q8_repack_rows_il8m
        add     x10, x10, :lo12:q8_repack_rows_il8m
        cmp     x9, x10
        b.eq    3f
        adrp    x11, q8_unpack_row_il4
        add     x11, x11, :lo12:q8_unpack_row_il4
        adrp    x10, q8_repack_rows_il4
        add     x10, x10, :lo12:q8_repack_rows_il4
        cmp     x9, x10
        b.eq    3f
        adrp    x11, q4_unpack_row_0
        add     x11, x11, :lo12:q4_unpack_row_0
        adrp    x10, q4_repack_rows_0
        add     x10, x10, :lo12:q4_repack_rows_0
        cmp     x9, x10
        b.eq    3f
        adrp    x11, q4_unpack_row_k
        add     x11, x11, :lo12:q4_unpack_row_k
        adrp    x10, q4_repack_rows_k
        add     x10, x10, :lo12:q4_repack_rows_k
        cmp     x9, x10
        b.ne    8f                              // a plain copy: the file layout
        .else
        adrp    x11, q8_unpack_row_t
        add     x11, x11, :lo12:q8_unpack_row_t
        .endif
3:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        adrp    x3, q8_row_tmp
        add     x3, x3, :lo12:q8_row_tmp
        blr     x11
        adrp    x0, q8_row_tmp
        add     x0, x0, :lo12:q8_row_tmp
        ldp     x29, x30, [sp], #16
        ret
8:
        madd    x0, x1, x4, x0
        ret
        .size q8_emb_row, . - q8_emb_row

        .if     Q8_RTSEL
// ----------------------------------------------------------------------------
// q8_copy_plain(x0 W, x1 bytes, x4 dst): copy the matrix as it is (same
// layout, same row stride). Leaf; clobbers x0, x4, x10, x11, v0-v3.
// ----------------------------------------------------------------------------
        .type q8_copy_plain, %function
q8_copy_plain:
        mov     x10, x1                         // bytes
1:
        cmp     x10, #64
        b.lo    2f
        ldp     q0, q1, [x0]
        ldp     q2, q3, [x0, #32]
        add     x0, x0, #64
        stp     q0, q1, [x4]
        stp     q2, q3, [x4, #32]
        add     x4, x4, #64
        sub     x10, x10, #64
        b       1b
2:
        cbz     x10, 3f
        ldrb    w11, [x0], #1
        strb    w11, [x4], #1
        sub     x10, x10, #1
        b       2b
3:
        ret
        .size q8_copy_plain, . - q8_copy_plain
        .endif

        .if     Q8_REPACK_TEST || Q8_RTSEL
// ----------------------------------------------------------------------------
// q8i_scratch (test builds, and kernel-test drivers of the Q8_RTSEL build after
// q8_kernel_test; single-threaded drivers only): matmul on an
// unregistered W by repacking rows [r0, r1) into a temporary interleaved
// buffer (other rows of the touched groups zero), then the interleaved kernel
// of the current weight type (q8_wtype) on it.
// Same arguments as matmul_q8_0_range, r0 < r1.
// ----------------------------------------------------------------------------
        .type q8i_scratch, %function
q8i_scratch:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0                         // W
        mov     x20, x2                         // out
        mov     x21, x3                         // K
        mov     x22, x4                         // r0
        mov     x23, x5                         // r1
        mov     x27, #0                         // weight type
        .if     Q8_RTSEL
        adrp    x9, q8_wtype
        ldr     w27, [x9, :lo12:q8_wtype]
        .endif
        mov     x0, x21
        mov     x1, x27
        bl      q8_group_stride
        mov     x24, x0                         // group stride
        lsr     x25, x22, #2                    // g0
        add     x9, x23, #3
        lsr     x9, x9, #2
        sub     x9, x9, x25
        mul     x26, x9, x24                    // size
        mov     x0, x26
        bl      sys_mmap_anon
        tbnz    x0, #63, 9f
        mov     x4, x0
        str     x0, [sp, #-16]!
        mov     x0, x19
        mov     x1, x22
        mov     x2, x23
        mov     x3, x21
        mov     x5, x25
        .if     Q8_RTSEL
        adrp    x9, q8_rp_fn
        add     x9, x9, :lo12:q8_rp_fn
        ldr     x9, [x9, x27, lsl #3]
        blr     x9
        .else
        bl      q8_repack_rows_t
        .endif
        ldr     x0, [sp]
        msub    x0, x25, x24, x0                // base of group 0
        mov     x2, x20
        mov     x3, x21
        mov     x4, x22
        mov     x5, x23
        .if     Q8_RTSEL
        adrp    x9, q8_hit_fn
        add     x9, x9, :lo12:q8_hit_fn
        ldr     x9, [x9, x27, lsl #3]
        blr     x9
        .else
        bl      q8i_range_t
        .endif
        ldr     x0, [sp], #16
        mov     x1, x26
        bl      sys_munmap
9:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size q8i_scratch, . - q8i_scratch
        .endif

        .bss
        .balign 16
q8_tab_n:
        .skip   8
q8_tab:
        .skip   (Q8_TAB_MAX * 16)
        .balign 64
q8_row_tmp:                                     // one row in the file layout (q8_emb_row)
        .skip   (MODEL_MAX_K + MODEL_MAX_K / 8 + 64)
        .text

        .if     Q8_RTSEL
// ============================================================================
// Batched decode: B activation vectors against one matrix in the il8mmla
// layout (IL 8). q8b_quant quantizes each input with quantize_x_q8_0's
// arithmetic into its half of a pair; while q8b_n is not 0, matmul_q8_0_range runs
// q8b_range on a registered W instead of the single-vector kernel, writing
// vector b's rows to q8b_out[b]. Per pair and 32-column block, 8 smmla give
// the 4 rows x 2 vectors int totals; then, per vector, the single-vector
// kernel's per-row arithmetic (scvtf, fmul(row scales, x scale), fmla into
// F[block % 4], tail blocks into t, ((F0+F1)+(F2+F3))+t, NaN mapping), so
// each vector's output has the bytes of the single-vector il8mmla kernel.
// Pair layout per block: [b0 c0|b1 c0][b0 c1|b1 c1][b0 c2|b1 c2][b0 c3|b1 c3]
// (64 bytes); scales [xs_b0, xs_b1] (8 bytes). An odd B pairs its last
// vector with itself and stores only the first half.
// ============================================================================
        .equ    Q8B_MAX, TFB_PF_MAX
        .global q8b_n
        .global q8b_out

// one block of a pair: weights at x15 (+stride), pair x at x13 (+64);
// x scales in v<xr>.s[l0] / .s[l1]; accumulators v<f0>, v<f1>
.macro  Q8BP fp16, xr, l0, l1, f0, f1
        ldp     q2, q3, [x15]
        ldp     q4, q5, [x15, #32]
        ldp     q6, q7, [x15, #64]
        ldp     q24, q25, [x15, #96]
        .if     \fp16
        ldr     d21, [x15, #128]
        add     x15, x15, #136
        .else
        ldr     q21, [x15, #128]
        add     x15, x15, #144
        .endif
        ldp     q28, q29, [x13]
        ldp     q30, q31, [x13, #32]
        add     x13, x13, #64
        movi    v26.4s, #0
        movi    v27.4s, #0
        smmla   v26.4s, v2.16b, v28.16b         // rows 0,1 x b0,b1
        smmla   v27.4s, v3.16b, v28.16b         // rows 2,3 x b0,b1
        smmla   v26.4s, v4.16b, v29.16b
        smmla   v27.4s, v5.16b, v29.16b
        smmla   v26.4s, v6.16b, v30.16b
        smmla   v27.4s, v7.16b, v30.16b
        smmla   v26.4s, v24.16b, v31.16b
        smmla   v27.4s, v25.16b, v31.16b
        uzp1    v0.4s, v26.4s, v27.4s           // b0 rows 0..3
        uzp2    v1.4s, v26.4s, v27.4s           // b1 rows 0..3
        scvtf   v0.4s, v0.4s
        scvtf   v1.4s, v1.4s
        .if     \fp16
        fcvtl   v21.4s, v21.4h
        .endif
        fmul    v8.4s, v21.4s, v\xr\().s[\l0]
        fmul    v9.4s, v21.4s, v\xr\().s[\l1]
        fmla    v\f0\().4s, v0.4s, v8.4s
        fmla    v\f1\().4s, v1.4s, v9.4s
.endm

// One block of a 4 x 4 tile: rows 4g..4g+3 x vectors b0, b1 of pair A
// (x13) and b0, b1 of pair B (x9), each weight load used for four vectors.
// Per vector the same arithmetic as Q8BP. x15 weights; v8 weight scales;
// x scales of block j in v<xa> (A) and v<xb> (B), lanes l0 / l1.
// F accumulators: A b0 v<16+j>, A b1 v<20+j>, B b0 v<24+j>, B b1 v<28+j>.
.macro  Q8BQ fp16, xa, xb, l0, l1, fa0, fa1, fb0, fb1
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        .irp    c, 0, 1, 2, 3
        ldp     q4, q5, [x15, #(32 * \c)]
        ldr     q6, [x13, #(16 * \c)]
        ldr     q7, [x9, #(16 * \c)]
        smmla   v0.4s, v4.16b, v6.16b           // rows 0,1 x A
        smmla   v1.4s, v5.16b, v6.16b           // rows 2,3 x A
        smmla   v2.4s, v4.16b, v7.16b           // rows 0,1 x B
        smmla   v3.4s, v5.16b, v7.16b           // rows 2,3 x B
        .endr
        .if     \fp16
        ldr     d8, [x15, #128]
        add     x15, x15, #136
        .else
        ldr     q8, [x15, #128]
        add     x15, x15, #144
        .endif
        add     x13, x13, #64
        add     x9, x9, #64
        uzp1    v4.4s, v0.4s, v1.4s             // A b0 rows 0..3
        uzp2    v5.4s, v0.4s, v1.4s             // A b1
        uzp1    v6.4s, v2.4s, v3.4s             // B b0
        uzp2    v7.4s, v2.4s, v3.4s             // B b1
        scvtf   v4.4s, v4.4s
        scvtf   v5.4s, v5.4s
        scvtf   v6.4s, v6.4s
        scvtf   v7.4s, v7.4s
        .if     \fp16
        fcvtl   v8.4s, v8.4h
        .endif
        fmul    v0.4s, v8.4s, v\xa\().s[\l0]
        fmul    v1.4s, v8.4s, v\xa\().s[\l1]
        fmul    v2.4s, v8.4s, v\xb\().s[\l0]
        fmul    v3.4s, v8.4s, v\xb\().s[\l1]
        fmla    v\fa0\().4s, v4.4s, v0.4s
        fmla    v\fa1\().4s, v5.4s, v1.4s
        fmla    v\fb0\().4s, v6.4s, v2.4s
        fmla    v\fb1\().4s, v7.4s, v3.4s
.endm

// final of one vector: v<f> = ((v<f>+v<f+1>) + (v<f+2>+v<f+3>)) + 0, A64
// default NaN mapped to x86's (v13 zero, v14 / v15 the two NaNs)
.macro  Q8BQFIN f, f1, f2, f3
        fadd    v\f\().4s, v\f\().4s, v\f1\().4s
        fadd    v\f2\().4s, v\f2\().4s, v\f3\().4s
        fadd    v\f\().4s, v\f\().4s, v\f2\().4s
        fadd    v\f\().4s, v\f\().4s, v13.4s
        cmeq    v12.4s, v\f\().4s, v14.4s
        bit     v\f\().16b, v15.16b, v12.16b
.endm

// store v<v> (rows 4g..4g+3 of vector b) to q8b_out[b] within [r0, r1).
// x7 = g, x4 r0, x5 r1, x2 = q8b_out[b]. Clobbers x1, x16, x17.
.macro  Q8BST v
        lsl     x17, x7, #2                     // first row
        add     x16, x2, x17, lsl #2
        cmp     x17, x4
        b.lo    81f
        add     x1, x17, #4
        cmp     x1, x5
        b.hi    81f
        str     q\v, [x16]
        b       89f
81:
        .irp    l, 0, 1, 2, 3
        add     x1, x17, #\l
        cmp     x1, x4
        b.lo    82f
        cmp     x1, x5
        b.hs    82f
        add     x1, x16, #(4 * \l)
        st1     {v\v\().s}[\l], [x1]
82:
        .endr
89:
.endm

// q8b_range (x0 interleaved base, x3 K, x4 r0, x5 r1), r0 < r1. Saves d8-d15.
.macro  Q8BRANGE fp16
        .if     \fp16
        add     x6, x3, x3, lsr #4
        .else
        add     x6, x3, x3, lsr #3
        .endif
        lsl     x6, x6, #2                      // group stride
        lsr     x7, x4, #2                      // g
        add     x8, x5, #3
        lsr     x8, x8, #2                      // g_end
1:
        madd    x17, x7, x6, x0                 // group base
        str     x17, [sp, #Q8B_GBASE]
        mov     x11, #0                         // pair
2:
        ldr     x12, [sp, #Q8B_PAIRS]
        cmp     x11, x12
        b.hs    7f
        add     x16, x11, #1                    // two pairs left and no
        cmp     x16, x12                        // tail blocks: 4 x 4 tiles
        b.hs    30f
        tst     x3, #0x60
        b.ne    30f
        ldr     x15, [sp, #Q8B_GBASE]
        ldr     x16, [sp, #Q8B_PSTRIDE]
        ldr     x13, [sp, #Q8B_PXB]
        madd    x13, x11, x16, x13
        add     x9, x13, x16
        ldr     x16, [sp, #Q8B_SSTRIDE]
        ldr     x14, [sp, #Q8B_PSB]
        madd    x14, x11, x16, x14
        add     x10, x14, x16
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        lsr     x16, x3, #7
31:
        ldp     q9, q10, [x14], #32
        ldp     q11, q12, [x10], #32
        Q8BQ    \fp16, 9, 11, 0, 1, 16, 20, 24, 28
        Q8BQ    \fp16, 9, 11, 2, 3, 17, 21, 25, 29
        Q8BQ    \fp16, 10, 12, 0, 1, 18, 22, 26, 30
        Q8BQ    \fp16, 10, 12, 2, 3, 19, 23, 27, 31
        subs    x16, x16, #1
        b.ne    31b
        movi    v13.4s, #0
        movz    w16, #0x7FC0, lsl #16
        dup     v14.4s, w16
        movz    w16, #0xFFC0, lsl #16
        dup     v15.4s, w16
        Q8BQFIN 16, 17, 18, 19
        Q8BQFIN 20, 21, 22, 23
        Q8BQFIN 24, 25, 26, 27
        Q8BQFIN 28, 29, 30, 31
        adrp    x16, q8b_out
        add     x16, x16, :lo12:q8b_out
        lsl     x17, x11, #1
        ldr     x2, [x16, x17, lsl #3]
        Q8BST   16
        adrp    x16, q8b_out
        add     x16, x16, :lo12:q8b_out
        lsl     x17, x11, #1
        add     x17, x17, #1
        ldr     x2, [x16, x17, lsl #3]
        Q8BST   20
        adrp    x16, q8b_out
        add     x16, x16, :lo12:q8b_out
        lsl     x17, x11, #1
        add     x17, x17, #2
        ldr     x2, [x16, x17, lsl #3]
        Q8BST   24
        adrp    x16, q8b_out
        add     x16, x16, :lo12:q8b_out
        lsl     x17, x11, #1
        add     x17, x17, #3
        ldr     x1, [sp, #Q8B_B]
        cmp     x17, x1
        b.hs    32f
        ldr     x2, [x16, x17, lsl #3]
        Q8BST   28
32:
        add     x11, x11, #2
        b       2b
30:
        ldr     x15, [sp, #Q8B_GBASE]
        ldr     x13, [sp, #Q8B_PSTRIDE]
        ldr     x16, [sp, #Q8B_PXB]
        madd    x13, x11, x13, x16
        ldr     x14, [sp, #Q8B_SSTRIDE]
        ldr     x16, [sp, #Q8B_PSB]
        madd    x14, x11, x14, x16
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        lsr     x16, x3, #7                     // groups of 4 blocks
        cbz     x16, 4f
3:
        ldp     q22, q23, [x14], #32
        Q8BP    \fp16, 22, 0, 1, 10, 14
        Q8BP    \fp16, 22, 2, 3, 11, 15
        Q8BP    \fp16, 23, 0, 1, 12, 16
        Q8BP    \fp16, 23, 2, 3, 13, 17
        subs    x16, x16, #1
        b.ne    3b
4:
        ubfx    x16, x3, #5, #2                 // tail blocks
        cbz     x16, 6f
5:
        ldr     d22, [x14], #8
        Q8BP    \fp16, 22, 0, 1, 18, 19
        subs    x16, x16, #1
        b.ne    5b
6:
        fadd    v10.4s, v10.4s, v11.4s
        fadd    v12.4s, v12.4s, v13.4s
        fadd    v10.4s, v10.4s, v12.4s
        fadd    v10.4s, v10.4s, v18.4s
        fadd    v14.4s, v14.4s, v15.4s
        fadd    v16.4s, v16.4s, v17.4s
        fadd    v14.4s, v14.4s, v16.4s
        fadd    v14.4s, v14.4s, v19.4s
        movz    w16, #0x7FC0, lsl #16
        dup     v30.4s, w16
        movz    w16, #0xFFC0, lsl #16
        dup     v31.4s, w16
        cmeq    v29.4s, v10.4s, v30.4s          // A64 default NaN -> x86's
        bit     v10.16b, v31.16b, v29.16b
        cmeq    v29.4s, v14.4s, v30.4s
        bit     v14.16b, v31.16b, v29.16b
        adrp    x16, q8b_out
        add     x16, x16, :lo12:q8b_out
        lsl     x17, x11, #1                    // b0
        ldr     x2, [x16, x17, lsl #3]
        Q8BST   10
        adrp    x16, q8b_out
        add     x16, x16, :lo12:q8b_out
        lsl     x17, x11, #1
        add     x17, x17, #1                    // b1
        ldr     x1, [sp, #Q8B_B]
        cmp     x17, x1
        b.hs    66f
        ldr     x2, [x16, x17, lsl #3]
        Q8BST   14
66:
        add     x11, x11, #1
        b       2b
7:
        add     x7, x7, #1
        cmp     x7, x8
        b.lo    1b
.endm

        .equ    Q8B_GBASE, 64
        .equ    Q8B_PAIRS, 72
        .equ    Q8B_PSTRIDE, 80
        .equ    Q8B_SSTRIDE, 88
        .equ    Q8B_B, 96
        .equ    Q8B_PXB, 104                    // pair codes / scales base
        .equ    Q8B_PSB, 112
        .equ    Q8B_FRAME, 128

// q8b_range_q4: the same on q8b_qx / q8b_qs (q8b_quant_q4's pair copy of the
// inputs, for the Q8_0 matrices of a model with Q4 matrices).
        .type q8b_range_q4, %function
q8b_range_q4:
        sub     sp, sp, #Q8B_FRAME
        adrp    x16, q8b_qx
        add     x16, x16, :lo12:q8b_qx
        str     x16, [sp, #Q8B_PXB]
        adrp    x16, q8b_qs
        add     x16, x16, :lo12:q8b_qs
        str     x16, [sp, #Q8B_PSB]
        b       1f
        .size q8b_range_q4, . - q8b_range_q4

        .type q8b_range, %function
q8b_range:
        sub     sp, sp, #Q8B_FRAME
        adrp    x16, q8b_px
        add     x16, x16, :lo12:q8b_px
        str     x16, [sp, #Q8B_PXB]
        adrp    x16, q8b_ps
        add     x16, x16, :lo12:q8b_ps
        str     x16, [sp, #Q8B_PSB]
1:
        stp     d8, d9, [sp]
        stp     d10, d11, [sp, #16]
        stp     d12, d13, [sp, #32]
        stp     d14, d15, [sp, #48]
        adrp    x16, q8b_n
        ldr     x1, [x16, :lo12:q8b_n]
        str     x1, [sp, #Q8B_B]
        add     x1, x1, #1
        lsr     x1, x1, #1
        str     x1, [sp, #Q8B_PAIRS]
        lsr     x1, x3, #5                      // nb
        lsl     x16, x1, #6
        str     x16, [sp, #Q8B_PSTRIDE]
        lsl     x16, x1, #3
        str     x16, [sp, #Q8B_SSTRIDE]
        adrp    x16, g_fp16_scales
        ldr     w16, [x16, :lo12:g_fp16_scales]
        cbnz    w16, 20f
        Q8BRANGE 0
        b       21f
20:
        Q8BRANGE 1
21:
        ldp     d8, d9, [sp]
        ldp     d10, d11, [sp, #16]
        ldp     d12, d13, [sp, #32]
        ldp     d14, d15, [sp, #48]
        add     sp, sp, #Q8B_FRAME
        ret
        .size q8b_range, . - q8b_range

// ============================================================================
// q8b4_range: prompt chunks on the il4sdot copy (IL 4). The inputs are
// quantized one vector at a time (q8b_quant_plain: codes of vector s at
// q8b_px + s*K, scales at q8b_ps + s*K/8), as for q8b_plain. Per 4-row group
// the vectors are taken two at a time: each block's 128 weight bytes are
// loaded once and used for both, with sdot by element (lanes are the rows,
// so there is no reduction). Per vector the arithmetic is il4sdot's
// one-vector kernel's (q8i_range_il4): one exact int total per row and block,
// scvtf, fmul(row scales, x scale), fmla into F[block % 4] (tail blocks into
// t), ((F0+F1)+(F2+F3)) + t, the NaN mapping. Each output row therefore has
// the bytes of that kernel for that vector. An odd last vector runs the
// one-vector kernel on the group.
// x0 copy base (group 0), x3 K, x4 r0, x5 r1 (r0 < r1).
// ============================================================================

// One block for vectors a (x at x13, scales in v22) and b (x at x16, scales
// in v15): weights at x15. Accumulators v<fa> / v<fb>.
.macro  Q4B2 fp16, fa, fb, lane
        ldp     q0, q1, [x13], #32
        ldp     q13, q14, [x16], #32
        ldp     q2, q3, [x15]
        ldp     q4, q5, [x15, #32]
        ldp     q6, q7, [x15, #64]
        ldp     q24, q25, [x15, #96]
        .if     \fp16
        ldr     d21, [x15, #128]
        add     x15, x15, #136
        .else
        ldr     q21, [x15, #128]
        add     x15, x15, #144
        .endif
        movi    v26.4s, #0                      // one int total per vector:
        movi    v28.4s, #0                      // eight sdot each, no add
        sdot    v26.4s, v2.16b, v0.4b[0]
        sdot    v28.4s, v2.16b, v13.4b[0]
        sdot    v26.4s, v3.16b, v0.4b[1]
        sdot    v28.4s, v3.16b, v13.4b[1]
        sdot    v26.4s, v4.16b, v0.4b[2]
        sdot    v28.4s, v4.16b, v13.4b[2]
        sdot    v26.4s, v5.16b, v0.4b[3]
        sdot    v28.4s, v5.16b, v13.4b[3]
        sdot    v26.4s, v6.16b, v1.4b[0]
        sdot    v28.4s, v6.16b, v14.4b[0]
        sdot    v26.4s, v7.16b, v1.4b[1]
        sdot    v28.4s, v7.16b, v14.4b[1]
        sdot    v26.4s, v24.16b, v1.4b[2]
        sdot    v28.4s, v24.16b, v14.4b[2]
        sdot    v26.4s, v25.16b, v1.4b[3]
        sdot    v28.4s, v25.16b, v14.4b[3]
        scvtf   v26.4s, v26.4s
        scvtf   v28.4s, v28.4s
        .if     \fp16
        fcvtl   v21.4s, v21.4h
        .endif
        fmul    v23.4s, v21.4s, v22.s[\lane]
        fmla    v\fa\().4s, v26.4s, v23.4s
        fmul    v23.4s, v21.4s, v15.s[\lane]
        fmla    v\fb\().4s, v28.4s, v23.4s
.endm

// store v<v> (rows 4g..4g+3) to x2 for rows in [x21, x22); x10 = 4g
.macro  Q4ST v
        add     x11, x2, x10, lsl #2
        cmp     x10, x21
        b.lo    1f
        add     x12, x10, #4
        cmp     x12, x22
        b.hi    1f
        str     q\v, [x11]
        b       5f
1:
        .irp    l, 0, 1, 2, 3
        add     x12, x10, #\l
        cmp     x12, x21
        b.lo    2f
        cmp     x12, x22
        b.hs    2f
        add     x12, x11, #(4 * \l)
        st1     {v\v\().s}[\l], [x12]
2:
        .endr
5:
.endm

// vectors x27, x27+1 against group x25 (pointer x15)
.macro  Q4PAIR fp16
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v8.2d, #0
        movi    v9.2d, #0
        movi    v10.2d, #0
        movi    v11.2d, #0
        movi    v12.2d, #0
        and     x6, x20, #~127
        cbz     x6, 3f
2:
        ldr     q22, [x14], #16
        ldr     q15, [x17], #16
        Q4B2    \fp16, 16, 8, 0
        Q4B2    \fp16, 17, 9, 1
        Q4B2    \fp16, 18, 10, 2
        Q4B2    \fp16, 19, 11, 3
        subs    x6, x6, #128
        b.ne    2b
3:
        and     x6, x20, #127
        cbz     x6, 5f
4:
        ldr     s22, [x14], #4
        ldr     s15, [x17], #4
        Q4B2    \fp16, 20, 12, 0
        subs    x6, x6, #32
        b.ne    4b
5:
        fadd    v16.4s, v16.4s, v17.4s
        fadd    v18.4s, v18.4s, v19.4s
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v16.4s, v16.4s, v20.4s
        cmeq    v29.4s, v16.4s, v30.4s          // A64 default NaN -> x86's
        bit     v16.16b, v31.16b, v29.16b
        fadd    v8.4s, v8.4s, v9.4s
        fadd    v10.4s, v10.4s, v11.4s
        fadd    v8.4s, v8.4s, v10.4s
        fadd    v8.4s, v8.4s, v12.4s
        cmeq    v29.4s, v8.4s, v30.4s
        bit     v8.16b, v31.16b, v29.16b
.endm

        .type q8b4_range, %function
q8b4_range:
        stp     x29, x30, [sp, #-160]!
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
        adrp    x28, g_fp16_scales
        ldr     w28, [x28, :lo12:g_fp16_scales]
        cmp     w28, #0
        lsr     x24, x3, #3
        lsr     x9, x3, #4
        csel    x24, x9, x24, ne
        add     x24, x24, x3
        lsl     x24, x24, #2                    // group stride
        lsr     x25, x4, #2                     // g
        add     x26, x5, #3
        lsr     x26, x26, #2                    // g_end
10:
        movz    w10, #0x7FC0, lsl #16
        dup     v30.4s, w10
        movz    w10, #0xFFC0, lsl #16
        dup     v31.4s, w10
        mov     x27, #0                         // s
11:
        add     x9, x27, #1
        cmp     x9, x23
        b.hs    14f
        adrp    x13, q8b_px
        add     x13, x13, :lo12:q8b_px
        madd    x13, x27, x20, x13              // codes of s
        add     x16, x13, x20                   // codes of s+1
        lsr     x9, x20, #3
        adrp    x14, q8b_ps
        add     x14, x14, :lo12:q8b_ps
        madd    x14, x27, x9, x14               // scales of s
        add     x17, x14, x9                    // scales of s+1
        madd    x15, x25, x24, x19              // group
        cbnz    w28, 12f
        Q4PAIR  0
        b       13f
12:
        Q4PAIR  1
13:
        lsl     x10, x25, #2                    // first row of the group
        adrp    x9, q8b_out
        add     x9, x9, :lo12:q8b_out
        ldr     x2, [x9, x27, lsl #3]
        Q4ST    16
        adrp    x9, q8b_out
        add     x9, x9, :lo12:q8b_out
        add     x12, x27, #1
        ldr     x2, [x9, x12, lsl #3]
        Q4ST    8
        add     x27, x27, #2
        b       11b
14:
        cmp     x27, x23                        // odd B: the last vector alone
        b.hs    15f
        mov     x0, x19
        adrp    x9, q8b_out
        add     x9, x9, :lo12:q8b_out
        ldr     x2, [x9, x27, lsl #3]
        mov     x3, x20
        lsl     x4, x25, #2
        cmp     x4, x21
        csel    x4, x21, x4, lo                 // max(r0, 4g)
        add     x5, x4, #0
        lsl     x5, x25, #2
        add     x5, x5, #4
        cmp     x5, x22
        csel    x5, x22, x5, hi                 // min(r1, 4g + 4)
        adrp    x7, q8b_px
        add     x7, x7, :lo12:q8b_px
        madd    x7, x27, x20, x7
        lsr     x9, x20, #3
        adrp    x8, q8b_ps
        add     x8, x8, :lo12:q8b_ps
        madd    x8, x27, x9, x8
        bl      q8i_range_il4_x
15:
        add     x25, x25, #1
        cmp     x25, x26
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
        ldp     x29, x30, [sp], #160
        ret
        .size q8b4_range, . - q8b4_range

        .bss
        .balign 64
q8b_px:  .skip   (Q8B_MAX / 2) * (Q8_MAX_K / 32) * 64
q8b_ps:  .skip   (Q8B_MAX / 2) * (Q8_MAX_K / 32) * 8
        .balign 8
        .ifndef A64_DUAL                        // dual build: one copy, mmdual.s
q8b_n:   .skip   8
q8b_out: .skip   Q8B_MAX * 8
        .endif
        .text
        .endif

        .if     Q8_RTSEL
// ----------------------------------------------------------------------------
// q8b_quant(x0 const float *x, x1 K, x2 s, x3 B): quantize_x_q8_0's
// arithmetic for vector s of a batch of B, written straight into its half of
// pair s / 2 in q8b_px / q8b_ps (an odd B's last vector into both halves).
// Thread-safe for distinct s. Clobbers x0, x4-x17, v0-v7, v16-v31.
// ----------------------------------------------------------------------------
        .global q8b_quant
        .type q8b_quant, %function
q8b_quant:
        adrp    x4, q8_hit_xfn                  // 0: il8mmla (q8b_range), else
        ldr     x4, [x4, :lo12:q8_hit_xfn]      // q8b_plain: one vector after
        cbnz    x4, q8b_quant_q4                // the other
        adrp    x6, q8b_px
        add     x6, x6, :lo12:q8b_px
        adrp    x7, q8b_ps
        add     x7, x7, :lo12:q8b_ps
// q8b_quant_pair(x0 x, x1 K, x2 s, x3 B, x6 codes base, x7 scales base): the
// pair layout into the given buffers.
q8b_quant_pair:
        lsr     x10, x1, #5                     // nb
        lsr     x4, x2, #1                      // pair
        lsl     x11, x10, #6
        madd    x11, x4, x11, x6                // pair codes
        lsl     x12, x10, #3
        madd    x12, x4, x12, x7                // pair scales
        and     x4, x2, #1                      // half
        add     x5, x2, #1                      // both halves: last of an odd B
        cmp     x5, x3
        cset    x5, eq
        tst     x3, #1
        csel    x5, x5, xzr, ne
        adrp    x13, .Lq8c
        add     x13, x13, :lo12:.Lq8c
        ldr     s25, [x13, #0]                  // 1/127
        ldr     s26, [x13, #4]                  // 127.0
        movi    v27.16b, #0x81                  // int8 -127
        movi    v28.4s, #0x4F, lsl #24
        movi    v29.4s, #0x80, lsl #24
        mov     x9, #0
1:
        cmp     x9, x10
        b.hs    4f
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
        fabs    v16.4s, v0.4s
        fabs    v17.4s, v1.4s
        fabs    v18.4s, v2.4s
        fabs    v19.4s, v3.4s
        fabs    v20.4s, v4.4s
        fabs    v21.4s, v5.4s
        fabs    v22.4s, v6.4s
        fabs    v23.4s, v7.4s
        MAXSEL  v16, v18, v24
        MAXSEL  v17, v19, v24
        MAXSEL  v20, v22, v24
        MAXSEL  v21, v23, v24
        MAXSEL  v16, v20, v24
        MAXSEL  v17, v21, v24
        MAXSEL  v16, v17, v24
        ext     v17.16b, v16.16b, v16.16b, #8
        MAXSEL  v16, v17, v24
        mov     s17, v16.s[1]
        fcmp    s16, s17
        fcsel   s16, s16, s17, gt               // max_abs
        fmul    s31, s16, s25                   // scale_x
        movi    d30, #0
        fcmp    s16, #0.0
        b.le    2f
        fdiv    s30, s26, s16
2:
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
        add     x14, x11, x9, lsl #6            // block in the pair
        add     x15, x14, x4, lsl #3            // this half
        st1     {v4.d}[0], [x15]
        add     x16, x15, #16
        st1     {v4.d}[1], [x16]
        add     x16, x15, #32
        st1     {v5.d}[0], [x16]
        add     x16, x15, #48
        st1     {v5.d}[1], [x16]
        add     x16, x12, x9, lsl #3
        str     s31, [x16, x4, lsl #2]
        cbz     x5, 3f
        add     x16, x14, #8                    // odd B: the other half too
        st1     {v4.d}[0], [x16]
        add     x16, x14, #24
        st1     {v4.d}[1], [x16]
        add     x16, x14, #40
        st1     {v5.d}[0], [x16]
        add     x16, x14, #56
        st1     {v5.d}[1], [x16]
        add     x16, x12, x9, lsl #3
        str     s31, [x16, #4]
3:
        add     x9, x9, #1
        b       1b
4:
        ret
        .size q8b_quant, . - q8b_quant

// One vector at a time (q8b_quant_plain), with q4kb_on also into the q4kb
// inputs (q4kb_quant), and with q8b_q4p also into the pair layout of
// q8b_qx / q8b_qs (q8b_range_q4 for the Q8_0 matrices on the il8mmla copy).
// Clobbers as q8b_quant.
        .type q8b_quant_q4, %function
q8b_quant_q4:
        adrp    x9, q4kb_on
        ldr     x9, [x9, :lo12:q4kb_on]
        adrp    x10, q8b_q4p
        ldr     x10, [x10, :lo12:q8b_q4p]
        orr     x10, x9, x10
        cbz     x10, q8b_quant_plain
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        stp     x2, x3, [sp, #32]
        bl      q8b_quant_plain
        adrp    x9, q4kb_on
        ldr     x9, [x9, :lo12:q4kb_on]
        cbz     x9, 1f
        ldp     x0, x1, [sp, #16]
        ldp     x2, x3, [sp, #32]
        bl      q4kb_quant
1:
        ldp     x0, x1, [sp, #16]
        ldp     x2, x3, [sp, #32]
        ldp     x29, x30, [sp], #48
        adrp    x9, q8b_q4p
        ldr     x9, [x9, :lo12:q8b_q4p]
        cbz     x9, 2f
        adrp    x6, q8b_qx
        add     x6, x6, :lo12:q8b_qx
        adrp    x7, q8b_qs
        add     x7, x7, :lo12:q8b_qs
        b       q8b_quant_pair
2:
        ret
        .size q8b_quant_q4, . - q8b_quant_q4

        .bss
        .balign 64
q8b_qx:  .skip   Q8B_MAX * Q8_MAX_K
q8b_qs:  .skip   Q8B_MAX * (Q8_MAX_K / 32) * 4
        .balign 8
q8b_q4p: .skip   8
        .text
        .endif

// ============================================================================
// matmul.s -- NEON + dotprod Q8_0 matmul kernels (zero libc), AArch64 port of
// shared/matmul.asm (FAST_Q8=1 path only). Bit-exact with the x86 original.
// Q4_0 / Q4_K weights (.asmbin v3): q4.inc, and q4il.inc in the run-time
// selection build.
//
// Weight layout (per-row split Q8_0, block size = 32):
//   v2 (FP16 scales): row_stride = K + (K >> 4); K int8 weights then K/32 fp16
//   v1 (FP32 scales): row_stride = K + (K >> 3); K int8 weights then K/32 fp32
//
// Functions (AAPCS64; clobber only x0-x17 and v0-v7, v16-v31; never x18):
//   matmul_set_fp16   : (x0 is_fp16)                      -> g_fp16_scales
//   quantize_x_q8_0   : (x0 const float *x, x1 K)         -> q8_xq, q8_xs,
//                                                            q8_xsum, q8_xi8
//   matmul_set_wq4    : (x0 wtype: 0 Q8_0, 1 Q4_0, 2 Q4_K) -> q8_wtype (q4.inc)
//   dequant_row_q8_0  : (x0 const void *row, x1 float *out, x2 K)
//   matmul_q8_0_range : (x0 W, x1 x (unused, as x86), x2 float *out,
//                        x3 K, x4 r0, x5 r1)   reads q8_xq / q8_xs
//   dot_f32_avx2      : (x0 a, x1 b, x2 n) -> s0
//   saxpy_f32_avx2    : (x0 dst, x1 src, x2 n, s0 alpha)
//
// Shared state (file-local symbols, as in x86 -- not exported):
//   g_fp16_scales (u32), q8_xq (Q8_MAX_K int8, 64B aligned),
//   q8_xs (Q8_MAX_K/32 f32, 64B aligned), q8_xsum (f32) and q8_xi8 (int32)
//   per block (Q4 kernels), q8_wtype (u32).
//
// Bit-exactness notes:
//  * x86 int8 dot = vpabsb(x) / vpsignb(w, x) / vpmaddubsw / vpmaddwd(ones):
//    each int32 lane = sum of 4 products |x_i| * psign(w_i, x_i). Plain
//    sdot(w, x) equals that only when w != -128 (vpsignb(-128, x<0) wraps to
//    -128). To be exact for ANY weight byte we compute b = (x<0) ? neg(w) : w
//    (wrapping neg) and sdot(|x|, b). |x| <= 127 because quantize_x_q8_0 never
//    emits -128. No int16 saturation can occur in the x86 path for these
//    ranges (|pair sum| <= 32512), so sdot is exact.
//  * vcvtps2dq returns 0x80000000 for NaN / out-of-range; fcvtns saturates and
//    returns 0 for NaN. quantize mirrors x86 by selecting 0x80000000 wherever
//    !(f < 2^31) (that covers NaN and +overflow; -overflow already agrees).
//  * vmaxps tree mirrored with fcmgt + bif ((a > b) ? a : b), so NaN inputs
//    produce the same max_abs bits as x86.
//  * FP reductions reproduce vaddps / vhaddps / vextractf128 order exactly.
//  * Default NaN: an invalid operation (inf*0, inf-inf) yields 0xFFC00000 on
//    x86 but 0x7FC00000 on A64. With finite inputs that can only happen in the
//    matmul / dot accumulations (overflow); their final scalar is mapped
//    0x7FC00000 -> 0xFFC00000. With finite inputs no other NaN can reach them.
// ============================================================================

// A64_PORTABLE=1: ARMv8.0-A build for CPUs without dotprod (Cortex-A72/A53,
// Raspberry Pi 4 / Radxa ROCK 4D). Q8DOT is sdot written with ARMv8.0
// instructions: d += the four int32 lanes of sdot(a, b), lane for lane, for
// every pair of input bytes (a product is at most 16384 and fits int16; the
// sums are taken in 32 bits). So the exact kernel stays byte-identical to x86
// and each fast kernel gives the bytes of the same kernel in the sdot build.
// Scratch v30/v31: free in the exact kernel and in the fast kernels of one or
// two rows per pass; the four-row kernels keep them live and are refused
// below, as are the run-time selection and repack kernels (sdot / smmla).
// Q4DOT is for the Q4 kernels (the Q4-A5 kernels of every build), which add
// the four lanes up before any float step: only the lane total has to match,
// so both A64_PORTABLE builds run Q4_0 and Q4_K models with the default
// build's bytes.
        .ifdef A64_PORTABLE
        .if     A64_PORTABLE != 1
        .error  "A64_PORTABLE: define it as 1 or not at all"
        .endif
        .arch   armv8-a
        .macro  Q8DOT d, a, b
        smull   v30.8h, \a\().8b, \b\().8b
        smull2  v31.8h, \a\().16b, \b\().16b
        saddlp  v30.4s, v30.8h
        saddlp  v31.4s, v31.8h
        addp    v30.4s, v30.4s, v31.4s
        add     \d\().4s, \d\().4s, v30.4s
        .endm
// Scratch v28/v29 (free in the fast Q4 kernels). Codes are 0..15 and x is in
// [-127, 127]: two products per int16 lane are at most 3810.
        .macro  Q4DOT d, a, b
        movi    v28.16b, #0
        smlal   v28.8h, \a\().8b, \b\().8b
        smlal2  v28.8h, \a\().16b, \b\().16b
        movi    v29.4s, #0
        sadalp  v29.4s, v28.8h
        add     \d\().4s, \d\().4s, v29.4s
        .endm
        .else
        .arch   armv8.2-a+dotprod
        .macro  Q8DOT d, a, b
        sdot    \d\().4s, \a\().16b, \b\().16b
        .endm
        .macro  Q4DOT d, a, b
        sdot    \d\().4s, \a\().16b, \b\().16b
        .endm
        .endif

        .equ    Q8_MAX_K, 32768
        .ifndef TFB_PF_MAX
        .equ    TFB_PF_MAX, 128                 // prompt chunk, = constants.inc
        .endif

        .text

        .global matmul_set_fp16
        .global quantize_x_q8_0
        .global dequant_row_q8_0
        .global matmul_q8_0_range
        .global dot_f32_avx2
        .global saxpy_f32_avx2
        .global dot_f32h_avx2
        .global saxpy_f32h_avx2

// ----------------------------------------------------------------------------
// void matmul_set_fp16(uint64 is_fp16)
// x0 = 0 for v1 FP32 scales, non-zero for v2 FP16 scales. Clobbers x9.
// ----------------------------------------------------------------------------
        .type matmul_set_fp16, %function
matmul_set_fp16:
        cmp     x0, #0
        cset    w0, ne
        adrp    x9, g_fp16_scales
        str     w0, [x9, :lo12:g_fp16_scales]
        ret
        .size matmul_set_fp16, . - matmul_set_fp16

// ----------------------------------------------------------------------------
// void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
// x0 = row_ptr, x1 = out, x2 = K (multiple of 32)
// ----------------------------------------------------------------------------
        .type dequant_row_q8_0, %function
dequant_row_q8_0:
        add     x9, x0, x2                      // scales_ptr = row + K
        lsr     x10, x2, #5                     // nb
        adrp    x11, g_fp16_scales
        ldr     w11, [x11, :lo12:g_fp16_scales]
        mov     x12, #0                         // b
1:
        cmp     x12, x10
        b.hs    4f
        cbnz    w11, 2f
        ldr     s4, [x9, x12, lsl #2]           // v1 fp32 scale[b]
        b       3f
2:
        ldr     h4, [x9, x12, lsl #1]           // v2 fp16 scale[b]
        fcvt    s4, h4
3:
        add     x13, x0, x12, lsl #5            // q
        add     x14, x1, x12, lsl #7            // out
        ldp     q0, q1, [x13]
        sxtl    v2.8h, v0.8b
        sxtl2   v3.8h, v0.16b
        sxtl    v16.4s, v2.4h
        sxtl2   v17.4s, v2.8h
        sxtl    v18.4s, v3.4h
        sxtl2   v19.4s, v3.8h
        sxtl    v2.8h, v1.8b
        sxtl2   v3.8h, v1.16b
        sxtl    v20.4s, v2.4h
        sxtl2   v21.4s, v2.8h
        sxtl    v22.4s, v3.4h
        sxtl2   v23.4s, v3.8h
        scvtf   v16.4s, v16.4s
        scvtf   v17.4s, v17.4s
        scvtf   v18.4s, v18.4s
        scvtf   v19.4s, v19.4s
        scvtf   v20.4s, v20.4s
        scvtf   v21.4s, v21.4s
        scvtf   v22.4s, v22.4s
        scvtf   v23.4s, v23.4s
        fmul    v16.4s, v16.4s, v4.s[0]
        fmul    v17.4s, v17.4s, v4.s[0]
        fmul    v18.4s, v18.4s, v4.s[0]
        fmul    v19.4s, v19.4s, v4.s[0]
        fmul    v20.4s, v20.4s, v4.s[0]
        fmul    v21.4s, v21.4s, v4.s[0]
        fmul    v22.4s, v22.4s, v4.s[0]
        fmul    v23.4s, v23.4s, v4.s[0]
        stp     q16, q17, [x14]
        stp     q18, q19, [x14, #32]
        stp     q20, q21, [x14, #64]
        stp     q22, q23, [x14, #96]
        add     x12, x12, #1
        b       1b
4:
        ret
        .size dequant_row_q8_0, . - dequant_row_q8_0

// a = (a > b) ? a : b      (x86 vmaxps a, a, b), t = temp
.macro  MAXSEL a, b, t
        fcmgt   \t\().4s, \a\().4s, \b\().4s
        bif     \a\().16b, \b\().16b, \t\().16b
.endm

// i = fcvtns(f) with x86 vcvtps2dq indefinite (0x80000000) where !(f < 2^31).
// f is destroyed. v28 = 2^31 (f32), v29 = 0x80000000.
.macro  CVT_X86 i, f
        fcvtns  \i\().4s, \f\().4s
        fcmgt   \f\().4s, v28.4s, \f\().4s
        bif     \i\().16b, v29.16b, \f\().16b
.endm

// ----------------------------------------------------------------------------
// void quantize_x_q8_0(const float *x, uint64 K)
// x0 = x (f32), x1 = K (multiple of 32, <= Q8_MAX_K)
//   q8_xq[0..K-1]  : int8 in [-127, 127]
//   q8_xs[0..K/32] : float32 scale = max_abs * (1/127)
//   q8_xsum[b]     : fl(float(sum of block b's int8 codes) * q8_xs[b]), as
//                    x86 (Q4_K min term). No invalid operation can occur: an
//                    infinite scale means a NaN product for every infinite
//                    element, whose code is -127, so the sum is never 0.
//   q8_xi8[b]      : int32 8 * (sum of block b's codes) (fast Q4_0 kernels)
// Clobbers x4, x5, x9-x17, v0-v7, v16-v30.
//
// QXQ: its body, x0 = x, x10 = nb, codes to x11, scales to x12, the block
// sums (q8_xsum, q8_xi8 above) to x4 and x5. Clobbers as above.
// ----------------------------------------------------------------------------
.macro  QXQ
        adrp    x13, .Lq8c
        add     x13, x13, :lo12:.Lq8c
        ldr     s25, [x13, #0]                  // 1/127
        ldr     s26, [x13, #4]                  // 127.0
        movi    v27.16b, #0x81                  // int8 -127
        movi    v28.4s, #0x4F, lsl #24          // 2^31 = 0x4F000000
        movi    v29.4s, #0x80, lsl #24          // 0x80000000
        mov     x9, #0                          // b
1:
        cmp     x9, x10
        b.hs    4f
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64

        fabs    v16.4s, v0.4s                   // |x| (bitwise, as vandps)
        fabs    v17.4s, v1.4s
        fabs    v18.4s, v2.4s
        fabs    v19.4s, v3.4s
        fabs    v20.4s, v4.4s
        fabs    v21.4s, v5.4s
        fabs    v22.4s, v6.4s
        fabs    v23.4s, v7.4s
        MAXSEL  v16, v18, v24                   // ymm4 = max(|ymm0|, |ymm1|)
        MAXSEL  v17, v19, v24
        MAXSEL  v20, v22, v24                   // ymm6 = max(|ymm2|, |ymm3|)
        MAXSEL  v21, v23, v24
        MAXSEL  v16, v20, v24                   // ymm4 = max(ymm4, ymm6)
        MAXSEL  v17, v21, v24
        MAXSEL  v16, v17, v24                   // xmm4 = max(lo, hi)
        ext     v17.16b, v16.16b, v16.16b, #8   // [l2, l3, ...] (vshufps 0x0E)
        MAXSEL  v16, v17, v24                   // lanes 0,1 = max(l0,l2), max(l1,l3)
        mov     s17, v16.s[1]                   // vshufps 0x01
        fcmp    s16, s17                        // vmaxss
        fcsel   s16, s16, s17, gt               // max_abs

        fmul    s18, s16, s25                   // scale_x = max_abs * (1/127)
        str     s18, [x12, x9, lsl #2]

        movi    d30, #0                         // inv_scale = 0 if !(max_abs > 0)
        fcmp    s16, #0.0
        b.le    2f                              // x86 jbe (incl. unordered)
        fdiv    s30, s26, s16                   // 127 / max_abs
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
        // Saturating narrow int32 -> int16 -> int8 (= vpackssdw/vpacksswb;
        // lanes stay linear so no vpermd fix-up is needed).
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
        smax    v4.16b, v4.16b, v27.16b         // clamp >= -127
        smax    v5.16b, v5.16b, v27.16b
        add     x14, x11, x9, lsl #5
        stp     q4, q5, [x14]
        saddlv  h0, v4.16b                      // block sum of the int8 codes
        saddlv  h1, v5.16b
        smov    w15, v0.h[0]
        smov    w16, v1.h[0]
        add     w15, w15, w16
        lsl     w16, w15, #3
        str     w16, [x5, x9, lsl #2]           // q8_xi8[b]
        scvtf   s0, w15
        ldr     s1, [x12, x9, lsl #2]           // scale_x
        fmul    s0, s0, s1                      // q8_xsum[b] = float(sum) * scale_x
        str     s0, [x4, x9, lsl #2]
        add     x9, x9, #1
        b       1b
4:
.endm

        .type quantize_x_q8_0, %function
quantize_x_q8_0:
        lsr     x10, x1, #5                     // nb
        adrp    x11, q8_xq
        add     x11, x11, :lo12:q8_xq
        adrp    x12, q8_xs
        add     x12, x12, :lo12:q8_xs
        adrp    x4, q8_xsum
        add     x4, x4, :lo12:q8_xsum
        adrp    x5, q8_xi8
        add     x5, x5, :lo12:q8_xi8
        QXQ
        ret
        .size quantize_x_q8_0, . - quantize_x_q8_0

// ----------------------------------------------------------------------------
// Kernel mode (assemble-time, see the Makefile and DESIGN.md "Exact and fast"):
//   A64_EXACT=1  the exact arithmetic (A5BLK below), byte-identical with x86
//   A64_EXACT=0  fast kernel, variant Q8_VARIANT (default 2), further below
// Assembled without --defsym, this file gives the exact kernel.
// ----------------------------------------------------------------------------
        .ifndef A64_EXACT
        .set    A64_EXACT, 1
        .endif
        .set    Q8_REPACK, 0                    // fast tunable only: row-interleaved copy
        .ifndef Q8_RTSEL                        // fast default build: run-time kernel selection
        .set    Q8_RTSEL, 0
        .endif
        .if     Q8_RTSEL && A64_EXACT
        .error  "Q8_RTSEL=1 needs A64_EXACT=0"
        .endif
        // Prompt chunks through q8b_plain (below): the run-time selection
        // build and the exact build (not A64_PORTABLE)
        .set    Q8B_PLAIN, Q8_RTSEL
        .if     A64_EXACT
        .ifndef A64_PORTABLE
        .set    Q8B_PLAIN, 1
        .endif
        .endif

        .if     A64_EXACT

// Exact arithmetic (A5, docs/VERIFICATION.md "What exact means"): one
// 32-byte block's int32 dot lanes into acc (lane total = T_b, exact).
// x13 = xq ptr, x12 = w ptr, off = byte offset. Temps v0-v3.
.macro  A5BLK off, acc
        ldp     q0, q1, [x13, #\off]            // x (int8, never -128)
        ldp     q2, q3, [x12, #\off]            // w (int8)
        movi    \acc\().4s, #0
        Q8DOT   \acc, v2, v0
        Q8DOT   \acc, v3, v1
.endm

// ----------------------------------------------------------------------------
// void matmul_q8_0_range(const void *W, const float *x, float *out,
//                        uint64 K, uint64 r0, uint64 r1)
// x0 = W, x1 = x (unused: activations come from q8_xq/q8_xs), x2 = out,
// x3 = K (multiple of 32, <= Q8_MAX_K), x4 = r0, x5 = r1.
// out[r] for r in [r0, r1); nothing if (int64)(r1 - r0) <= 0.
// acc0..acc3 (x86 ymm0..ymm3) = (v16,v17) (v18,v19) (v20,v21) (v22,v23).
// Per row: 4-block (128 B) groups, then 1-block tail into acc0, then
// ((acc0+acc1)+(acc2+acc3)), hadd x2 within each half, lo + hi.
// While q8b_n is not 0 (prompt chunks): q8b_plain runs q8e_range_x, this
// kernel on x7 = codes / x8 = scales of each vector, per tile of rows.
// ----------------------------------------------------------------------------
        .type matmul_q8_0_range, %function
matmul_q8_0_range:
        adrp    x16, q8_wtype
        ldr     w16, [x16, :lo12:q8_wtype]
        cbnz    w16, q4_plain_dispatch          // Q4_0 / Q4_K weights (q4.inc)
        .if     Q8B_PLAIN
        adrp    x16, q8b_n
        ldr     x16, [x16, :lo12:q8b_n]
        cbz     x16, .Lq8e_one
        adr     x1, q8e_range_x
        b       q8b_plain
.Lq8e_one:
        .endif
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
q8e_range_x:
        subs    x6, x5, x4                      // rows_left
        b.le    9f
        add     x2, x2, x4, lsl #2              // out_ptr = out + r0*4
        and     x9, x3, #~127                   // K_128
        movz    w16, #0x7FC0, lsl #16           // A64 default NaN
        movz    w17, #0xFFC0, lsl #16           // x86 default NaN
        adrp    x10, g_fp16_scales
        ldr     w10, [x10, :lo12:g_fp16_scales]
        add     x5, x3, x3, lsr #3              // row_stride, fp32 scales
        cbz     w10, 0f
        add     x5, x3, x3, lsr #4              // fp16 scales
0:
        madd    x11, x4, x5, x0                 // w_cur = W + r0*row_stride
1:
        add     x15, x11, x3                    // s_cur
        movi    v16.2d, #0                      // F0..F3
        movi    v17.2d, #0                      // t
        mov     x14, #0                         // byte offset
        mov     x4, #0                          // block index
        cbz     x9, 3f
2:
        add     x12, x15, x14                   // prefetch [s_cur + b_q], +64
        prfm    pldl1keep, [x12]
        prfm    pldl1keep, [x12, #64]
        add     x12, x11, x14
        add     x13, x7, x14
        A5BLK   0, v20
        A5BLK   32, v21
        A5BLK   64, v22
        A5BLK   96, v23
        addp    v20.4s, v20.4s, v21.4s
        addp    v22.4s, v22.4s, v23.4s
        addp    v20.4s, v20.4s, v22.4s          // [T0 T1 T2 T3]
        scvtf   v20.4s, v20.4s
        cbz     w10, 5f
        add     x12, x15, x4, lsl #1
        ldr     d24, [x12]                      // 4x fp16 scale_w
        fcvtl   v24.4s, v24.4h
        b       6f
5:      add     x12, x15, x4, lsl #2
        ldr     q24, [x12]                      // 4x fp32 scale_w
6:      add     x12, x8, x4, lsl #2
        ldr     q25, [x12]                      // 4x scale_x
        fmul    v24.4s, v24.4s, v25.4s
        fmla    v16.4s, v20.4s, v24.4s
        add     x14, x14, #128
        add     x4, x4, #4
        cmp     x14, x9
        b.lo    2b
3:
        cmp     x14, x3
        b.hs    4f
        add     x12, x11, x14
        add     x13, x7, x14
        A5BLK   0, v20
        addv    s20, v20.4s
        scvtf   s20, s20
        cbz     w10, 7f
        ldr     h24, [x15, x4, lsl #1]
        fcvt    s24, h24
        b       8f
7:      ldr     s24, [x15, x4, lsl #2]
8:      ldr     s25, [x8, x4, lsl #2]
        fmul    s24, s24, s25
        fmadd   s17, s20, s24, s17
        add     x14, x14, #32
        add     x4, x4, #1
        b       3b
4:
        faddp   v16.4s, v16.4s, v16.4s          // F0+F1, F2+F3
        faddp   s16, v16.2s                     // (F0+F1)+(F2+F3)
        fadd    s16, s16, s17                   // + t
        fmov    w12, s16
        cmp     w12, w16
        csel    w12, w17, w12, eq
        str     w12, [x2], #4
        add     x11, x11, x5
        subs    x6, x6, #1
        b.ne    1b
9:
        ret
        .size matmul_q8_0_range, . - matmul_q8_0_range

        .else   // !A64_EXACT

// ============================================================================
// Fast Q8_0 kernel (A64_EXACT=0).
//
// Contract: weight bytes in [-127, 127] (what the exporter writes). Under that
// contract every variant computes the same exact real number per row, the sum
// over blocks b and lanes of float(int dot) * fl(ws[b] * xs[b]); variants only
// differ in how the int lanes are grouped before conversion and in the order of
// the float additions (see DESIGN.md "Exact and fast kernels" for the bound).
//
// Determinism rule (all variants): the float result of a row depends only on
// that row's bytes and on q8_xq / q8_xs. Rows are never mixed: multi-row passes
// keep independent accumulators per row and run the same per-row instruction
// sequence (same int grouping, same fmla/fadd order, same tail and reduction)
// as the single-row path, which handles leftover rows. Hence the output is
// byte-identical for any partition of [r0, r1).
//
// Arithmetic families (Q8_ARITH):
//   1  x86 order: two int32x4 per 32 B block (sdot without the -128 fix-up),
//      two scvtf, two fmla into lo/hi accumulators. Byte-identical with the
//      exact kernel for in-contract weights.
//   2  one int32x4 per block (both sdots accumulate into it), one scvtf, one
//      fmla by element into acc[b % 4]; tail blocks into acc0; result
//      ((acc0+acc1)+(acc2+acc3)) then faddp, faddp.
//   5  per 128 B group the four block int vectors are reduced with an addp
//      tree to one int32x4 of block totals (lane k = block k), one scvtf, one
//      lane-wise fmla with the four block scales into F. Tail blocks: addv,
//      scvtf, scalar fmadd into t. Result faddp(faddp(F)) + t.
//
// Variants (Q8_VARIANT):
//   1  A1, one row per pass       (plain sdot, x86 order)
//   2  A2, one row per pass       (prefetch as the exact kernel: s_cur + b_q)
//   15 A2, 2 rows per pass sharing each activation load, software prefetch of
//      each row stream 512 B ahead of its weight pointer and of each row's
//      scale area once per pass   (DEFAULT)
//   16 A2, 4 rows per pass, prefetch 256 B ahead
//   19 A5, 4 rows per pass, prefetch 256 B ahead
// Leftover rows of a pass use the one-row path of the same family. Variants of
// one family are byte-identical: {1}, {2, 15, 16}, {19}. Variant numbers are
// those used in the native measurements; the others were measured and removed
// (see DESIGN.md).
//
// Q8_RTSEL=1 (the default fast build): one object holds five A5 kernels and
// matmul_q8_0_range dispatches to the one chosen at startup (q8sel.inc):
//   r1legacy  one row, x86-style prefetch (V2 walk)
//   r1none    one row, no software prefetch
//   r2pf512   two rows, 512 B prefetch per row stream (V15 walk)
//   il16sdot  load-time 4-row interleaved copy, sdot, IL 16 (q8il.inc)
//   il8mmla   same with smmla, IL 8 (only with HWCAP2_I8MM)
// All are A5, so every one gives V19's bytes.
// ============================================================================

        .ifndef Q8_VARIANT
        .set    Q8_VARIANT, 15
        .endif
        .set    Q8_ARITH, 2
        .set    Q8_R, 1
        .set    Q8_PFD, 0                       // multi-row: bytes ahead of each weight pointer
// Memory-walk knobs (only change prefetch / loop shape, never arithmetic).
// The named variants use the values below; Q8_VARIANT 0 takes them from the
// Q8T_* symbols (see "Tunable build" below).
        .set    Q8_PFHINT, 0                    // 0 pldl1keep 1 pldl2keep 2 pldl1strm 3 pldl2strm
        .set    Q8_PFSTEP, 64                   // weight prefetch every 64 B (2 per 128 B) or 128 B
        .set    Q8_UNROLL, 4                    // blocks per inner-loop iteration (4 or 8)
        .set    Q8_N_PFSCALE, 1                 // multi-row: prefetch each row's scales per pass
        .set    Q8_N_PFNEXT, 0                  // multi-row: prefetch start of the next pass's rows
        .set    Q8_R1_LEGACY, 1                 // one-row: x86-style prefetch of s_cur + b_q
        .set    Q8_R1_PFD, 0                    // one-row: software prefetch distance (0 = none)
        .set    Q8_R1_PFSCALE, 0                // one-row: prefetch the row's scales once
        .set    Q8_R1_PFNEXT, 0                 // one-row: prefetch start of the next row
        .set    Q8_PFNEXT_BYTES, 256
        .if     Q8_RTSEL
        .set    Q8_ARITH, 5                     // walks are set per kernel further below
        .set    Q8_IL, 16
        .set    Q8_MMLA, 0
        .set    Q8_THP, 1
        .set    Q8_REPACK_TEST, 0
        .elseif Q8_VARIANT == 0
// Tunable build (make tune-a64): every knob from an assemble-time symbol.
//   Q8T_R 1|2|4 rows per pass       Q8T_ARITH 2|5 (1 at R=1)
//   Q8T_PFD bytes ahead of each row's weight pointer (0 = no software prefetch)
//   Q8T_PFHINT 0 l1keep 1 l2keep 2 l1strm 3 l2strm    Q8T_PFSTEP 64|128
//   Q8T_PFSCALE 0|1 prefetch each row's scale area once per pass
//   Q8T_PFNEXT 0|1 at pass start prefetch Q8T_PFNEXT_BYTES (256) of each row
//                  of the next pass
//   Q8T_LEGACYPF 0|1 x86-style prefetch (s_cur + b_q) in the one-row path
//   Q8T_UNROLL 4|8 blocks per inner-loop iteration (8 = the 128 B group body
//                  twice per iteration, odd group count peeled first)
// At R=1 PFD/PFSCALE/PFNEXT apply to the one-row path. At R>1 the one-row
// path (leftover rows) keeps the named variants' walk (legacy prefetch only)
// unless Q8T_R1_PFD / Q8T_R1_PFSCALE / Q8T_R1_PFNEXT are given. Defaults
// reproduce V2; R=2 PFD=512 PFSCALE=1 is V15, R=4 PFD=256 PFSCALE=1 is V16,
// and that with ARITH=5 is V19 (identical .text; checked by test-tune-a64).
// The hint applies to every software prefetch (weights, scales, next pass),
// not to the legacy one.
        .ifndef Q8T_REPACK
        .set    Q8T_REPACK, 0
        .endif
        .ifndef Q8T_IL
        .set    Q8T_IL, 8
        .endif
        .ifndef Q8T_MMLA
        .set    Q8T_MMLA, 0
        .endif
        .ifndef Q8T_THP
        .set    Q8T_THP, 0
        .endif
        .ifndef Q8T_REPACK_TEST
        .set    Q8T_REPACK_TEST, 0
        .endif
        .if     Q8T_REPACK
        .ifndef Q8T_ARITH
        .set    Q8T_ARITH, 5                    // the interleaved kernels are A5
        .endif
        .if     Q8T_IL != 8 && Q8T_IL != 16 && Q8T_IL != 32
        .error  "Q8T_IL must be 8, 16 or 32"
        .endif
        .if     Q8T_MMLA && Q8T_IL != 8
        .error  "Q8T_MMLA=1 needs Q8T_IL=8"
        .endif
        .endif
        .set    Q8_REPACK, (Q8T_REPACK != 0)
        .set    Q8_IL, Q8T_IL
        .set    Q8_MMLA, (Q8T_MMLA != 0)
        .set    Q8_THP, (Q8T_THP != 0)
        .set    Q8_REPACK_TEST, (Q8T_REPACK_TEST != 0)
        .ifndef Q8T_R
        .set    Q8T_R, 1
        .endif
        .ifndef Q8T_ARITH
        .set    Q8T_ARITH, 2
        .endif
        .if     Q8T_REPACK && Q8T_ARITH != 5
        .error  "Q8T_REPACK=1 needs Q8T_ARITH=5 (the interleaved kernels are A5)"
        .endif
        .ifndef Q8T_PFD
        .set    Q8T_PFD, 0
        .endif
        .ifndef Q8T_PFHINT
        .set    Q8T_PFHINT, 0
        .endif
        .ifndef Q8T_PFSTEP
        .set    Q8T_PFSTEP, 64
        .endif
        .ifndef Q8T_PFSCALE
        .set    Q8T_PFSCALE, 0
        .endif
        .ifndef Q8T_PFNEXT
        .set    Q8T_PFNEXT, 0
        .endif
        .ifndef Q8T_PFNEXT_BYTES
        .set    Q8T_PFNEXT_BYTES, 256
        .endif
        .ifndef Q8T_LEGACYPF
        .set    Q8T_LEGACYPF, 1
        .endif
        .ifndef Q8T_UNROLL
        .set    Q8T_UNROLL, 4
        .endif
        .if     Q8T_R != 1 && Q8T_R != 2 && Q8T_R != 4
        .error  "Q8T_R must be 1, 2 or 4"
        .endif
        .if     Q8T_ARITH != 1 && Q8T_ARITH != 2 && Q8T_ARITH != 5
        .error  "Q8T_ARITH must be 1, 2 or 5"
        .endif
        .if     Q8T_PFD < 0 || Q8T_PFD > 16384 || (Q8T_PFD % 64) != 0
        .error  "Q8T_PFD must be a multiple of 64 in [0, 16384]"
        .endif
        .if     Q8T_PFHINT < 0 || Q8T_PFHINT > 3
        .error  "Q8T_PFHINT must be 0..3"
        .endif
        .if     Q8T_PFSTEP != 64 && Q8T_PFSTEP != 128
        .error  "Q8T_PFSTEP must be 64 or 128"
        .endif
        .if     Q8T_PFNEXT_BYTES < 64 || Q8T_PFNEXT_BYTES > 16384 || (Q8T_PFNEXT_BYTES % 64) != 0
        .error  "Q8T_PFNEXT_BYTES must be a multiple of 64 in [64, 16384]"
        .endif
        .if     Q8T_UNROLL != 4 && Q8T_UNROLL != 8
        .error  "Q8T_UNROLL must be 4 or 8"
        .endif
        .set    Q8_R, Q8T_R
        .set    Q8_ARITH, Q8T_ARITH
        .set    Q8_PFD, Q8T_PFD
        .set    Q8_PFHINT, Q8T_PFHINT
        .set    Q8_PFSTEP, Q8T_PFSTEP
        .set    Q8_UNROLL, Q8T_UNROLL
        .set    Q8_N_PFSCALE, (Q8T_PFSCALE != 0)
        .set    Q8_N_PFNEXT, (Q8T_PFNEXT != 0)
        .set    Q8_R1_LEGACY, (Q8T_LEGACYPF != 0)
        .if     Q8T_R == 1                      // one-row knobs: the pass knobs at R=1,
        .set    Q8_R1_PFD, Q8T_PFD              // the named variants' leftover path at R>1,
        .set    Q8_R1_PFSCALE, (Q8T_PFSCALE != 0)  // unless Q8T_R1_* is given
        .set    Q8_R1_PFNEXT, (Q8T_PFNEXT != 0)
        .endif
        .ifdef  Q8T_R1_PFD
        .if     Q8T_R1_PFD < 0 || Q8T_R1_PFD > 16384 || (Q8T_R1_PFD % 64) != 0
        .error  "Q8T_R1_PFD must be a multiple of 64 in [0, 16384]"
        .endif
        .set    Q8_R1_PFD, Q8T_R1_PFD
        .endif
        .ifdef  Q8T_R1_PFSCALE
        .set    Q8_R1_PFSCALE, (Q8T_R1_PFSCALE != 0)
        .endif
        .ifdef  Q8T_R1_PFNEXT
        .set    Q8_R1_PFNEXT, (Q8T_R1_PFNEXT != 0)
        .endif
        .set    Q8_PFNEXT_BYTES, Q8T_PFNEXT_BYTES
        .elseif Q8_VARIANT == 1
        .set    Q8_ARITH, 1
        .elseif Q8_VARIANT == 2
        .elseif Q8_VARIANT == 15
        .set    Q8_R, 2
        .set    Q8_PFD, 512
        .elseif Q8_VARIANT == 16
        .set    Q8_R, 4
        .set    Q8_PFD, 256
        .elseif Q8_VARIANT == 19
        .set    Q8_ARITH, 5
        .set    Q8_R, 4
        .set    Q8_PFD, 256
        .else
        .error  "unknown Q8_VARIANT"
        .endif
        .if     Q8_R > 1 && Q8_ARITH == 1
        .error  "multi-row passes are only implemented for Q8_ARITH 2 and 5"
        .endif
        .ifdef  A64_PORTABLE
        .if     Q8_RTSEL || Q8_REPACK
        .error  "A64_PORTABLE: the run-time selection and repack kernels need sdot (use Q8_VARIANT 1, 2 or 15)"
        .endif
        .if     Q8_R == 4
        .error  "A64_PORTABLE: the four-row kernels (Q8_VARIANT 16 and 19, Q8T_R=4) keep v30/v31 live, which Q8DOT uses (use Q8_VARIANT 1, 2 or 15)"
        .endif
        .endif
// ---------------------------------------------------------------- helpers ---
// Store s<n> to [x2], #4 with the x86 default-NaN mapping. Clobbers w16, w17.
.macro  FSTORE n
        fmov    w16, s\n
        movz    w17, #0x7FC0, lsl #16
        cmp     w16, w17
        movz    w17, #0xFFC0, lsl #16
        csel    w16, w17, w16, eq
        str     w16, [x2], #4
.endm

// Prefetch [reg, #off] with the Q8_PFHINT hint (off: multiple of 8, >= 0).
.macro  PFW reg, off
        .if     Q8_PFHINT == 0
        prfm    pldl1keep, [\reg, #\off]
        .elseif Q8_PFHINT == 1
        prfm    pldl2keep, [\reg, #\off]
        .elseif Q8_PFHINT == 2
        prfm    pldl1strm, [\reg, #\off]
        .else
        prfm    pldl2strm, [\reg, #\off]
        .endif
.endm

// Software prefetch of one weight stream at reg + pfd (and +64 when the step
// is 64 B); nothing when pfd is 0.
.macro  PFWS reg, pfd
        .if     \pfd
        PFW     \reg, \pfd
        .if     Q8_PFSTEP == 64
        PFW     \reg, (\pfd + 64)
        .endif
        .endif
.endm

// Prefetch the first Q8_PFNEXT_BYTES of n rows starting at t0 (stride x10).
// t0 is advanced.
.macro  PFNEXTROWS t0, n
        .rept   \n
        .set    q8_pfo, 0
        .rept   (Q8_PFNEXT_BYTES / 64)
        PFW     \t0, q8_pfo
        .set    q8_pfo, q8_pfo + 64
        .endr
        add     \t0, \t0, x10
        .endr
.endm

// A2 row reduction: s<a0> = faddp(faddp((a0+a1)+(a2+a3)))
.macro  RED2 a0, a1, a2, a3
        fadd    v\a0\().4s, v\a0\().4s, v\a1\().4s
        fadd    v\a2\().4s, v\a2\().4s, v\a3\().4s
        fadd    v\a0\().4s, v\a0\().4s, v\a2\().4s
        faddp   v\a0\().4s, v\a0\().4s, v\a0\().4s
        faddp   s\a0, v\a0\().2s
.endm

// A5 row reduction: s<f> = faddp(faddp(F)) + s<t>
.macro  RED5 f, t
        faddp   v\f\().4s, v\f\().4s, v\f\().4s
        faddp   s\f, v\f\().2s
        fadd    s\f, s\f, s\t
.endm

// Load x (q<x0>,q<x1>) and w (q<w0>,q<w1>) for one block at byte offset off.
.macro  LDXW off, x0, x1, w0, w1
        ldp     q\x0, q\x1, [x13, #\off]
        ldp     q\w0, q\w1, [x12, #\off]
.endm

// A1 block (x86 order, plain sdot): acc_lo/acc_hi += float(dot) * v<s>.s[lane]
.macro  B1 off, lo, hi, s, lane
        LDXW    \off, 0, 1, 2, 3
        movi    v6.4s, #0
        movi    v7.4s, #0
        Q8DOT   v6, v0, v2
        Q8DOT   v7, v1, v3
        scvtf   v6.4s, v6.4s
        scvtf   v7.4s, v7.4s
        fmla    v\lo\().4s, v6.4s, v\s\().s[\lane]
        fmla    v\hi\().4s, v7.4s, v\s\().s[\lane]
.endm

// A2 block: acc += float(dot_lo + dot_hi) * v<s>.s[lane]. Temps x0,x1,w0,w1,i.
.macro  B2 off, acc, s, lane, x0, x1, w0, w1, i
        LDXW    \off, \x0, \x1, \w0, \w1
        movi    v\i\().4s, #0
        Q8DOT   v\i, v\x0, v\w0
        Q8DOT   v\i, v\x1, v\w1
        scvtf   v\i\().4s, v\i\().4s
        fmla    v\acc\().4s, v\i\().4s, v\s\().s[\lane]
.endm

// A2: four blocks at byte offset base..base+96 with scales v<s>.s[0..3]
.macro  G2 base, s
        B2      (\base + 0),  16, \s, 0, 0, 1, 2, 3, 4
        B2      (\base + 32), 17, \s, 1, 5, 6, 7, 26, 27
        B2      (\base + 64), 18, \s, 2, 0, 1, 2, 3, 4
        B2      (\base + 96), 19, \s, 3, 5, 6, 7, 26, 27
.endm

// A5: int vector of one block into v<i> (x13 / x12 + off)
.macro  B5I off, x0, x1, w0, w1, i
        ldp     q\x0, q\x1, [x13, #\off]
        ldp     q\w0, q\w1, [x12, #\off]
        movi    v\i\().4s, #0
        Q8DOT   v\i, v\x0, v\w0
        Q8DOT   v\i, v\x1, v\w1
.endm

// A5 group tail: lanes of block totals -> F (v<f>) += float(T) * v<s> (lanewise)
// from the four block int vectors i0..i3; t0, t1 temps.
.macro  ADDP4 f, s, i0, i1, i2, i3, t0, t1
        addp    v\t0\().4s, v\i0\().4s, v\i1\().4s
        addp    v\t1\().4s, v\i2\().4s, v\i3\().4s
        addp    v\t0\().4s, v\t0\().4s, v\t1\().4s
        scvtf   v\t0\().4s, v\t0\().4s
        fmla    v\f\().4s, v\t0\().4s, v\s\().4s
.endm

// Load one block scale fl(ws * xs) into s<d> from [ws_reg], [xs_reg] with
// post-increment (t = temp). Same operand order as the vector path (ws * xs).
.macro  SCALE1 fp16, d, t, wsr, xsr
        .if     \fp16
        ldr     h\d, [\wsr], #2
        fcvt    s\d, h\d
        .else
        ldr     s\d, [\wsr], #4
        .endif
        ldr     s\t, [\xsr], #4
        fmul    s\d, s\d, s\t
.endm

// Load four block scales fl(ws * xs) into v<d> from [ws_reg], [xs_reg] with
// post-increment (t = temp).
.macro  SCALE4 fp16, d, t, wsr, xsr
        .if     \fp16
        ldr     d\d, [\wsr], #8
        fcvtl   v\d\().4s, v\d\().4h
        .else
        ldr     q\d, [\wsr], #16
        .endif
        ldr     q\t, [\xsr], #16
        fmul    v\d\().4s, v\d\().4s, v\t\().4s
.endm

// Tail blocks of one row, A2 family: acc0 (v<a>) += float(dot) * scale.
// wr = weight ptr (advanced), sr = scale ptr (advanced), x0 = xq ptr,
// x25 = xs ptr, x26 = remaining bytes (multiple of 32, may be 0).
.macro  TAIL2N fp16, a, wr, sr
        cbz     x26, 51f
50:
        SCALE1  \fp16, 15, 14, \sr, x25
        ldp     q0, q1, [x0], #32
        ldp     q2, q3, [\wr], #32
        movi    v4.4s, #0
        Q8DOT   v4, v0, v2
        Q8DOT   v4, v1, v3
        scvtf   v4.4s, v4.4s
        fmla    v\a\().4s, v4.4s, v15.s[0]
        subs    x26, x26, #32
        b.ne    50b
51:
.endm

// Tail blocks of one row, A5 family: s<t> = fma(float(sum(dot)), scale, s<t>)
// (s<t> must be zeroed by the caller). Registers as TAIL2N.
.macro  TAIL5N fp16, t, wr, sr
        cbz     x26, 51f
50:
        SCALE1  \fp16, 15, 14, \sr, x25
        ldp     q0, q1, [x0], #32
        ldp     q2, q3, [\wr], #32
        movi    v4.4s, #0
        Q8DOT   v4, v0, v2
        Q8DOT   v4, v1, v3
        addv    s4, v4.4s
        scvtf   s4, s4
        fmadd   s\t, s4, s15, s\t
        subs    x26, x26, #32
        b.ne    50b
51:
.endm

// ------------------------------------------------------------- ROW1 --------
// One row at x11 -> [x2], #4. x3 K, x7 q8_xq, x8 q8_xs, x9 K & ~127, x10 stride.
// Clobbers x1, x4, x12-x17, v0-v7, v16-v31.
.macro  ROW1 fp16
        add     x15, x11, x3                    // s_cur
        movi    v16.2d, #0
        movi    v17.2d, #0
        .if     Q8_ARITH == 1 || Q8_ARITH == 2
        movi    v18.2d, #0
        movi    v19.2d, #0
        .endif
        .if     Q8_ARITH == 1
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        .endif

        mov     x14, #0                         // b_q
        mov     x4, #0                          // b_s (scale byte offset)
        .if     Q8_R1_PFSCALE
        PFSCALE \fp16, x15, x16, x17
        .endif
        .if     Q8_R1_PFNEXT
        add     x16, x11, x10
        PFNEXTROWS x16, 1
        .endif
        cbz     x9, 23f
        .if     Q8_UNROLL == 8
        tbz     x9, #7, 21f                     // odd number of 128 B groups: one first
        ROW1G   \fp16
        cmp     x14, x9
        b.hs    23f
        .endif
21:
        ROW1G   \fp16
        .if     Q8_UNROLL == 8
        ROW1G   \fp16
        .endif
        cmp     x14, x9
        b.lo    21b
23:
        ROW1T   \fp16
.endm

// One 128 B group of the one-row path (advances x14, x4).
.macro  ROW1G fp16
        .if     Q8_R1_LEGACY
        add     x12, x15, x14                   // as exact: s_cur + b_q
        prfm    pldl1keep, [x12]
        prfm    pldl1keep, [x12, #64]
        .endif
        .if     \fp16
        ldr     d24, [x15, x4]
        fcvtl   v24.4s, v24.4h
        add     x12, x8, x4, lsl #1
        ldr     q25, [x12]
        .else
        ldr     q24, [x15, x4]
        ldr     q25, [x8, x4]
        .endif
        fmul    v24.4s, v24.4s, v25.4s
        add     x12, x11, x14
        add     x13, x7, x14
        PFWS    x12, Q8_R1_PFD
        .if     Q8_ARITH == 1
        B1      0,  16, 17, 24, 0
        B1      32, 18, 19, 24, 1
        B1      64, 20, 21, 24, 2
        B1      96, 22, 23, 24, 3
        .elseif Q8_ARITH == 2
        G2      0, 24
        .else
        B5I     0,  0, 1, 2, 3, 18
        B5I     32, 4, 5, 6, 7, 19
        B5I     64, 0, 1, 2, 3, 20
        B5I     96, 4, 5, 6, 7, 21
        ADDP4   16, 24, 18, 19, 20, 21, 22, 23
        .endif
        add     x14, x14, #128
        .if     \fp16
        add     x4, x4, #8
        .else
        add     x4, x4, #16
        .endif
.endm

// Tail blocks, reduction and store of the one-row path.
.macro  ROW1T fp16
24:
        cmp     x14, x3
        b.hs    25f
        .if     \fp16
        ldr     h24, [x15, x4]
        fcvt    s24, h24
        add     x12, x8, x4, lsl #1
        ldr     s25, [x12]
        .else
        ldr     s24, [x15, x4]
        ldr     s25, [x8, x4]
        .endif
        fmul    s24, s24, s25
        add     x12, x11, x14
        add     x13, x7, x14
        .if     Q8_ARITH == 1
        B1      0, 16, 17, 24, 0
        .elseif Q8_ARITH == 2
        B2      0, 16, 24, 0, 0, 1, 2, 3, 4
        .else
        B5I     0, 0, 1, 2, 3, 4
        addv    s4, v4.4s
        scvtf   s4, s4
        fmadd   s17, s4, s24, s17
        .endif
        add     x14, x14, #32
        .if     \fp16
        add     x4, x4, #2
        .else
        add     x4, x4, #4
        .endif
        b       24b
25:

        .if     Q8_ARITH == 1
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
        .elseif Q8_ARITH == 2
        RED2    16, 17, 18, 19
        .else
        RED5    16, 17
        .endif
        FSTORE  16
.endm

// ------------------------------------------------------------- ROWN --------
// Q8_R rows at x11 (stride x10) -> [x2], #4 each, in row order.
// Row r: weight ptr W_r = x12+r (x12..x15), scale ptr S_r = x19+r (x19..x22).
// x4 xq ptr, x5 xs ptr, x1 bytes left, x23 = Q8_R * stride. Prefetch: W_r +
// Q8_PFD and +64 per 128 B, each row's scale area at pass start. Tail temps
// x0, x25, x26.
// Uses v0-v31 (callee-saved d8-d15 are saved by the caller).

// A2, one block k for all rows: acc[r][k] += float(dot) * S_r.s[k]
.macro  N2BLK off, lane, a0, a1, a2, a3
        ldp     q0, q1, [x4, #\off]
        ldp     q2, q3, [x12, #\off]
        movi    v4.4s, #0
        Q8DOT   v4, v0, v2
        Q8DOT   v4, v1, v3
        scvtf   v4.4s, v4.4s
        fmla    v\a0\().4s, v4.4s, v8.s[\lane]
        ldp     q5, q6, [x13, #\off]
        movi    v7.4s, #0
        Q8DOT   v7, v0, v5
        Q8DOT   v7, v1, v6
        scvtf   v7.4s, v7.4s
        fmla    v\a1\().4s, v7.4s, v9.s[\lane]
        .if     Q8_R == 4
        ldp     q2, q3, [x14, #\off]
        movi    v12.4s, #0
        Q8DOT   v12, v0, v2
        Q8DOT   v12, v1, v3
        scvtf   v12.4s, v12.4s
        fmla    v\a2\().4s, v12.4s, v10.s[\lane]
        ldp     q5, q6, [x15, #\off]
        movi    v13.4s, #0
        Q8DOT   v13, v0, v5
        Q8DOT   v13, v1, v6
        scvtf   v13.4s, v13.4s
        fmla    v\a3\().4s, v13.4s, v11.s[\lane]
        .endif
.endm

// A5, all four blocks of one row (x for the group already in v0-v7):
// F (v<f>) += float(block totals) * S (lanewise); ws ptr sr; W ptr wr.
.macro  N5ROW fp16, f, wr, sr
        SCALE4  \fp16, 26, 24, \sr, x25         // x25 = copy of the xs ptr
        sub     x25, x25, #16
        ldp     q16, q17, [\wr]
        movi    v18.4s, #0
        Q8DOT   v18, v0, v16
        Q8DOT   v18, v1, v17
        ldp     q12, q13, [\wr, #32]
        movi    v19.4s, #0
        Q8DOT   v19, v2, v12
        Q8DOT   v19, v3, v13
        ldp     q14, q15, [\wr, #64]
        movi    v20.4s, #0
        Q8DOT   v20, v4, v14
        Q8DOT   v20, v5, v15
        ldp     q10, q11, [\wr, #96]
        movi    v21.4s, #0
        Q8DOT   v21, v6, v10
        Q8DOT   v21, v7, v11
        add     \wr, \wr, #128
        ADDP4   \f, 26, 18, 19, 20, 21, 22, 23
.endm

// Once per pass: prefetch the scale area of the row whose scale
// pointer is \sr (K/16 or K/8 bytes, 64 B lines). Temps x0, x26.
.macro  PFSCALE fp16, sr, t0=x0, t1=x26
        mov     \t0, \sr
        .if     \fp16
        lsr     \t1, x3, #4
        .else
        lsr     \t1, x3, #3
        .endif
60:
        PFW     \t0, 0
        add     \t0, \t0, #64
        subs    \t1, \t1, #64
        b.gt    60b
.endm

.macro  ROWN fp16
        mov     x12, x11
        add     x13, x12, x10
        add     x19, x12, x3
        add     x20, x13, x3
        .if     Q8_R == 4
        add     x14, x13, x10
        add     x15, x14, x10
        add     x21, x14, x3
        add     x22, x15, x3
        .endif
        mov     x4, x7
        mov     x5, x8
        mov     x1, x9
        .if     Q8_ARITH == 2
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        .if     Q8_R == 4
        movi    v24.2d, #0
        movi    v25.2d, #0
        movi    v26.2d, #0
        movi    v27.2d, #0
        movi    v28.2d, #0
        movi    v29.2d, #0
        movi    v30.2d, #0
        movi    v31.2d, #0
        .endif
        .else
        movi    v28.2d, #0                      // F0..F3
        movi    v29.2d, #0
        .if     Q8_R == 4
        movi    v30.2d, #0
        movi    v31.2d, #0
        .endif
        .endif
        .if     Q8_N_PFSCALE
        PFSCALE \fp16, x19
        PFSCALE \fp16, x20
        .if     Q8_R == 4
        PFSCALE \fp16, x21
        PFSCALE \fp16, x22
        .endif
        .endif
        .if     Q8_N_PFNEXT
        add     x0, x11, x23
        PFNEXTROWS x0, Q8_R
        .endif
        cbz     x1, 33f
        .if     Q8_UNROLL == 8
        tbz     x1, #7, 31f                     // odd number of 128 B groups: one first
        ROWNG   \fp16
        subs    x1, x1, #128
        b.eq    33f
        .endif
31:
        ROWNG   \fp16
        .if     Q8_UNROLL == 8
        sub     x1, x1, #128
        ROWNG   \fp16
        .endif
        subs    x1, x1, #128
        b.ne    31b
33:
        ROWNE   \fp16
.endm

// One 128 B group of a multi-row pass (advances x12-x15, x4, x5).
.macro  ROWNG fp16
        PFWS    x12, Q8_PFD
        PFWS    x13, Q8_PFD
        .if     Q8_R == 4
        PFWS    x14, Q8_PFD
        PFWS    x15, Q8_PFD
        .endif
        .if     Q8_ARITH == 2
        mov     x25, x5
        SCALE4  \fp16, 8, 14, x19, x25
        mov     x25, x5
        SCALE4  \fp16, 9, 14, x20, x25
        .if     Q8_R == 4
        mov     x25, x5
        SCALE4  \fp16, 10, 14, x21, x25
        mov     x25, x5
        SCALE4  \fp16, 11, 14, x22, x25
        N2BLK   0,  0, 16, 20, 24, 28
        N2BLK   32, 1, 17, 21, 25, 29
        N2BLK   64, 2, 18, 22, 26, 30
        N2BLK   96, 3, 19, 23, 27, 31
        add     x14, x14, #128
        add     x15, x15, #128
        .else
        N2BLK   0,  0, 16, 20, 0, 0
        N2BLK   32, 1, 17, 21, 0, 0
        N2BLK   64, 2, 18, 22, 0, 0
        N2BLK   96, 3, 19, 23, 0, 0
        .endif
        add     x12, x12, #128
        add     x13, x13, #128
        .else
        ldp     q0, q1, [x4]
        ldp     q2, q3, [x4, #32]
        ldp     q4, q5, [x4, #64]
        ldp     q6, q7, [x4, #96]
        mov     x25, x5
        N5ROW   \fp16, 28, x12, x19
        N5ROW   \fp16, 29, x13, x20
        .if     Q8_R == 4
        N5ROW   \fp16, 30, x14, x21
        N5ROW   \fp16, 31, x15, x22
        .endif
        .endif
        add     x4, x4, #128
        add     x5, x5, #16
.endm

// Tails + reductions of a multi-row pass, one row at a time, in row order.
.macro  ROWNE fp16
        .if     Q8_ARITH == 2
        ROWEND2 \fp16, 16, 17, 18, 19, x12, x19
        ROWEND2 \fp16, 20, 21, 22, 23, x13, x20
        .if     Q8_R == 4
        ROWEND2 \fp16, 24, 25, 26, 27, x14, x21
        ROWEND2 \fp16, 28, 29, 30, 31, x15, x22
        .endif
        .else
        ROWEND5 \fp16, 28, x12, x19
        ROWEND5 \fp16, 29, x13, x20
        .if     Q8_R == 4
        ROWEND5 \fp16, 30, x14, x21
        ROWEND5 \fp16, 31, x15, x22
        .endif
        .endif
.endm

.macro  ROWEND2 fp16, a0, a1, a2, a3, wr, sr
        mov     x0, x4
        mov     x25, x5
        sub     x26, x3, x9
        TAIL2N  \fp16, \a0, \wr, \sr
        RED2    \a0, \a1, \a2, \a3
        FSTORE  \a0
.endm

.macro  ROWEND5 fp16, f, wr, sr
        mov     x0, x4
        mov     x25, x5
        sub     x26, x3, x9
        movi    v9.2d, #0
        TAIL5N  \fp16, 9, \wr, \sr
        RED5    \f, 9
        FSTORE  \f
.endm

// ----------------------------------------------------------------------------
// Plain fast kernel body (A2/A5 per Q8_ARITH, walk per the Q8_* knobs as set
// at the point of expansion): same interface and contract as the exact kernel
// (weights in [-127, 127]):
//   (x0 W, x1 x (unused), x2 out, x3 K, x4 r0, x5 r1), reads the activation
// codes at x7 and their scales at x8: Q8XG before it points them at q8_xq /
// q8_xs (a kernel's entry); its _x entry (prompt chunks, q8b_plain) is after.
// ----------------------------------------------------------------------------
.macro  Q8XG
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
.endm

.macro  Q8PLAIN
        subs    x6, x5, x4                      // rows_left
        b.le    9f
        .if     Q8_R > 1
        stp     x19, x20, [sp, #-128]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        stp     d8, d9, [sp, #64]
        stp     d10, d11, [sp, #80]
        stp     d12, d13, [sp, #96]
        stp     d14, d15, [sp, #112]
        .endif
        add     x2, x2, x4, lsl #2              // out_ptr = out + r0*4
        and     x9, x3, #~127                   // K_128
        adrp    x10, g_fp16_scales
        ldr     w10, [x10, :lo12:g_fp16_scales]
        cbnz    w10, 5f

        // ===================== v1 FP32 scales ==========================
        add     x10, x3, x3, lsr #3             // row_stride
        madd    x11, x4, x10, x0                // w_cur = W + r0*row_stride
        .if     Q8_R > 1
        .if     Q8_R == 2
        lsl     x23, x10, #1
        .else
        lsl     x23, x10, #2
        .endif
1:
        cmp     x6, #Q8_R
        b.lt    2f
        ROWN    0
        add     x11, x11, x23
        sub     x6, x6, #Q8_R
        b       1b
2:
        cbz     x6, 8f
        .endif
3:
        ROW1    0
        add     x11, x11, x10
        subs    x6, x6, #1
        b.ne    3b
        b       8f

        // ===================== v2 FP16 scales ==========================
5:
        add     x10, x3, x3, lsr #4             // row_stride
        madd    x11, x4, x10, x0
        .if     Q8_R > 1
        .if     Q8_R == 2
        lsl     x23, x10, #1
        .else
        lsl     x23, x10, #2
        .endif
6:
        cmp     x6, #Q8_R
        b.lt    7f
        ROWN    1
        add     x11, x11, x23
        sub     x6, x6, #Q8_R
        b       6b
7:
        cbz     x6, 8f
        .endif
4:
        ROW1    1
        add     x11, x11, x10
        subs    x6, x6, #1
        b.ne    4b
8:
        .if     Q8_R > 1
        ldp     d14, d15, [sp, #112]
        ldp     d12, d13, [sp, #96]
        ldp     d10, d11, [sp, #80]
        ldp     d8, d9, [sp, #64]
        ldp     x25, x26, [sp, #48]
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #128
        .endif
9:
        ret
.endm

        .if     !Q8_RTSEL
// ----------------------------------------------------------------------------
// void matmul_q8_0_range(const void *W, const float *x, float *out,
//                        uint64 K, uint64 r0, uint64 r1)   -- fast variants
// ----------------------------------------------------------------------------
        .type matmul_q8_0_range, %function
matmul_q8_0_range:
        adrp    x16, q8_wtype
        ldr     w16, [x16, :lo12:q8_wtype]
        cbnz    w16, q4_plain_dispatch          // Q4_0 / Q4_K weights (q4.inc)
        .if     Q8_REPACK
        // W registered by q8_register (model weights, q8_bench)? -> the
        // interleaved copy. Table written before any thread starts, then
        // read-only. Otherwise the plain A5 path below (same bytes).
        subs    x6, x5, x4
        b.le    9f
        adrp    x16, q8_tab_n
        ldr     x17, [x16, :lo12:q8_tab_n]
        adrp    x16, q8_tab
        add     x16, x16, :lo12:q8_tab
        cbz     x17, 91f
90:
        ldp     x6, x7, [x16], #16
        cmp     x6, x0
        b.eq    92f
        subs    x17, x17, #1
        b.ne    90b
91:
        .if     Q8_REPACK_TEST
        b       q8i_scratch                     // test builds: repack on the fly
        .else
        b       93f
        .endif
92:
        mov     x0, x7
        b       q8i_range_t
93:
        .endif
        Q8XG
        Q8PLAIN
        .size matmul_q8_0_range, . - matmul_q8_0_range

        .if     Q8_REPACK
        .include "q8il.inc"
        .endif

        .else   // Q8_RTSEL
// ----------------------------------------------------------------------------
// Run-time kernel selection build. Five A5 kernels with the matmul_q8_0_range
// interface; matmul_q8_0_range (q8sel.inc) dispatches to the chosen one.
// ----------------------------------------------------------------------------
        .set    Q8_R, 1                         // (a) one row, x86-style prefetch (V2 walk)
        .set    Q8_PFD, 0
        .set    Q8_R1_LEGACY, 1
        .type q8k_r1legacy, %function
q8k_r1legacy:
        Q8XG
q8k_r1legacy_x:
        Q8PLAIN
        .size q8k_r1legacy, . - q8k_r1legacy

        .set    Q8_R1_LEGACY, 0                 // (b) one row, no software prefetch
        .type q8k_r1none, %function
q8k_r1none:
        Q8XG
q8k_r1none_x:
        Q8PLAIN
        .size q8k_r1none, . - q8k_r1none

        .set    Q8_R1_LEGACY, 1                 // (c) two rows, 512 B per row stream (V15 walk)
        .set    Q8_R, 2
        .set    Q8_PFD, 512
        .set    Q8_N_PFSCALE, 1
        .type q8k_r2pf512, %function
q8k_r2pf512:
        Q8XG
q8k_r2pf512_x:
        Q8PLAIN
        .size q8k_r2pf512, . - q8k_r2pf512

        .include "q8il.inc"                     // (d) il16sdot, (e) il8mmla, repack, table
        .include "q4il.inc"                     // Q4 interleaved copies and kernels
        .include "q4ck.inc"                     // prompt chunks x Q4_K on the copies, exact
        .include "q4cm.inc"                     // the same with smmla (i8mm)
        .include "q4kb.inc"                     // prompt chunks x Q4_K with i8mm
        .include "q4kp.inc"                     // the same with sdot (file layout, q4il)
        .include "q4kq8.inc"                    // q4kq with 8 vectors per weight load
        .include "q4kpm.inc"                    // the same with smmla on the file layout
        .include "q8sel.inc"                    // selection table, dispatcher
        .endif  // Q8_RTSEL

        .endif  // A64_EXACT

        .if     Q8B_PLAIN
// ============================================================================
// Prompt chunks with a one-vector kernel (every Q8 kernel but il8mmla, the
// exact kernel, and the Q4 kernels): the B inputs are quantized one after the
// other (q8b_quant_plain: quantize_x_q8_0's arithmetic, codes of vector s at
// q8b_px + s*K, scales at q8b_ps + s*K/8, the Q4 kernels' block sums at
// q8b_pxsum / q8b_pxi8 + s*K/8). q8b_plain then walks [r0, r1) in
// tiles of Q8B_TILE rows and runs the kernel's own one-vector range on the
// tile for each vector in turn, so a tile is read from memory once for all B
// and stays in cache for the others. Each output row is that kernel's row
// result for that vector: the bytes of reading the prompt one token at a time.
// ============================================================================
        .equ    Q8B_TILE, 16                    // rows per tile (power of 2)
        .global q8b_quant_plain

// q8b_plain(x0 W as the kernel takes it, x1 kernel entry (x7 codes, x8
// scales, x16 q8_xsum, x17 q8_xi8 of the vector (a Q8 kernel ignores the
// sums), x2 out, x3 K, x4 r0, x5 r1), x3 K, x4 r0, x5 r1): q8b_out[s] rows
// [r0, r1) for s < q8b_n. Clobbers what the kernel clobbers.
        .type q8b_plain, %function
q8b_plain:
        cmp     x4, x5
        b.hs    9f
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0                         // W
        mov     x20, x1                         // kernel
        mov     x21, x3                         // K
        mov     x22, x4                         // tile start
        mov     x23, x5                         // r1
        adrp    x24, q8b_n
        ldr     x24, [x24, :lo12:q8b_n]         // B
        lsr     x25, x3, #3                     // scale bytes per vector
1:
        orr     x26, x22, #(Q8B_TILE - 1)
        add     x26, x26, #1
        cmp     x26, x23
        csel    x26, x23, x26, hi               // tile end
        mov     x27, #0                         // s
2:
        mov     x0, x19
        adrp    x7, q8b_px
        add     x7, x7, :lo12:q8b_px
        madd    x7, x27, x21, x7
        adrp    x8, q8b_ps
        add     x8, x8, :lo12:q8b_ps
        madd    x8, x27, x25, x8
        adrp    x16, q8b_pxsum
        add     x16, x16, :lo12:q8b_pxsum
        madd    x16, x27, x25, x16
        adrp    x17, q8b_pxi8
        add     x17, x17, :lo12:q8b_pxi8
        madd    x17, x27, x25, x17
        adrp    x9, q8b_out
        add     x9, x9, :lo12:q8b_out
        ldr     x2, [x9, x27, lsl #3]
        mov     x3, x21
        mov     x4, x22
        mov     x5, x26
        blr     x20
        add     x27, x27, #1
        cmp     x27, x24
        b.lo    2b
        mov     x22, x26
        cmp     x22, x23
        b.lo    1b
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
9:
        ret
        .size q8b_plain, . - q8b_plain

// q8b_quant_plain(x0 const float *x, x1 K, x2 s): vector s of a batch into
// q8b_px / q8b_ps and its block sums into q8b_pxsum / q8b_pxi8 as above.
// Thread-safe for distinct s. Clobbers x0, x4, x5, x9-x17, v0-v7, v16-v30.
        .type q8b_quant_plain, %function
q8b_quant_plain:
        lsr     x10, x1, #5                     // nb
        adrp    x11, q8b_px
        add     x11, x11, :lo12:q8b_px
        madd    x11, x2, x1, x11
        adrp    x12, q8b_ps
        add     x12, x12, :lo12:q8b_ps
        lsl     x13, x10, #2
        madd    x12, x2, x13, x12
        adrp    x4, q8b_pxsum
        add     x4, x4, :lo12:q8b_pxsum
        madd    x4, x2, x13, x4
        adrp    x5, q8b_pxi8
        add     x5, x5, :lo12:q8b_pxi8
        madd    x5, x2, x13, x5
        QXQ
        ret
        .size q8b_quant_plain, . - q8b_quant_plain

        .if     A64_EXACT
// Exact build: q8b_quant (x0 x, x1 K, x2 s, x3 B) is q8b_quant_plain; prompt
// chunks run (q8b_pf_supported), also with Q4 matrices (q8b_pf_q4), --batch /
// --slots do not (q8b_supported 0, in the stubs below). Buffers as in
// q8il.inc (Q8B_MAX = TFB_PF_MAX vectors).
        .equ    Q8B_MAX, TFB_PF_MAX
        .global q8b_quant
        .global q8b_pf_supported
        .global q8b_pf_q4
        .global q8b_n
        .global q8b_out
        .type q8b_quant, %function
q8b_quant:
        b       q8b_quant_plain
        .size q8b_quant, . - q8b_quant
        .type q8b_pf_supported, %function
q8b_pf_supported:
        .type q8b_pf_q4, %function
q8b_pf_q4:
        mov     x0, #1
        ret
        .size q8b_pf_q4, . - q8b_pf_q4
        .size q8b_pf_supported, . - q8b_pf_supported
        .bss
        .balign 64
q8b_px:  .skip   Q8B_MAX * Q8_MAX_K
q8b_ps:  .skip   Q8B_MAX * (Q8_MAX_K / 32) * 4
        .balign 8
        .ifndef A64_DUAL                        // dual build: one copy, mmdual.s
q8b_n:   .skip   8
q8b_out: .skip   Q8B_MAX * 8
        .endif
        .text
        .endif
        .bss                                    // block sums of each vector (Q4 kernels)
        .balign 64
q8b_pxsum: .skip Q8B_MAX * (Q8_MAX_K / 32) * 4
q8b_pxi8:  .skip Q8B_MAX * (Q8_MAX_K / 32) * 4
        .text
        .endif  // Q8B_PLAIN

        .include "q4.inc"                       // Q4_0 / Q4_K plain kernels, dequant
        .include "q6k.inc"                      // fast mode's Q6_K rows
        .include "mx.inc"                       // MXFP4 rows (gpt-oss experts)

// ----------------------------------------------------------------------------
// One vector of a prompt chunk anywhere in memory (moe.inc's pool jobs over
// experts x row blocks). A vector of K values takes VS(K) = K + 3K/8 bytes:
// codes [K], scales [K/8], block sums [K/8], int8 sums [K/8] (q8_xs, q8_xsum,
// q8_xi8 per block of 32).
//
// q8_quant_to(x0 x, x1 nb, x2 codes, x3 scales, x4 sums, x5 int8 sums):
// blocks [0, nb) of x quantized as quantize_x_q8_0 does (each block on its
// own: blocks b of any vector get its bytes). Thread-safe. Clobbers x0,
// x4, x5, x9-x17, v0-v7, v16-v30.
//
// q8_xfn(w0 weight type) -> x0: the one-vector entry prompt chunks run on a
// matrix outside the copy table (q8b_plain's kernel: x0 W, x2 out, x3 K, x4
// r0, x5 r1; x7 codes, x8 scales, x16 block sums, x17 int8 sums), or 0 where
// this build or mode reads that type's chunks otherwise (q4kb, no q8b_plain).
// Each row it writes is that kernel's row result: the bytes of
// matmul_q8_0_range on one vector. Clobbers x9.
// ----------------------------------------------------------------------------
        .global q8_quant_to
        .global q8_xfn
        .type q8_quant_to, %function
q8_quant_to:
        mov     x10, x1
        mov     x11, x2
        mov     x12, x3
        QXQ
        ret
        .size q8_quant_to, . - q8_quant_to

        .type q8_xfn, %function
q8_xfn:
        .if     Q8B_PLAIN
        cmp     w0, #5                          // MXFP4 rows (mx.inc): every build
        b.ne    0f
        adr     x0, mxf4_range_x
        ret
0:
        .endif
        .if     Q8B_PLAIN && A64_EXACT
        cbz     w0, 1f
        cmp     w0, #2
        b.hi    9f
        b.eq    2f
        adr     x0, matmul_q4_0_range_x
        ret
1:      adr     x0, q8e_range_x
        ret
2:      adr     x0, matmul_q4k_range_x
        ret
        .elseif Q8B_PLAIN
        cmp     w0, #2
        b.hi    9f
        b.ne    1f
        adrp    x9, q4kb_on                     // Q4_K inputs per 256 (q4kb)
        ldr     x9, [x9, :lo12:q4kb_on]
        cbnz    x9, 9f
1:      adrp    x9, q8_miss_xfn
        add     x9, x9, :lo12:q8_miss_xfn
        ldr     x0, [x9, w0, uxtw #3]
        ret
        .endif
9:      mov     x0, #0
        ret
        .size q8_xfn, . - q8_xfn

        .if     !Q8_REPACK && !Q8_RTSEL
// Stubs (every build except the repack and run-time selection builds): callers
// in shared objects (model_init, q8_bench, main) always call these.
        .global q8_register
        .type q8_register, %function
q8_register:
        mov     x0, #0
        ret
        .size q8_register, . - q8_register
// The same for loader.s: every kernel of these builds reads the file layout.
        .global q8_layout
        .global q8_layout_id
        .global q8_tab_add
        .global q8_emb_row
        .type q8_layout, %function
q8_layout:
        .type q8_layout_id, %function
q8_layout_id:
        mov     x0, #0
        ret
        .size q8_layout_id, . - q8_layout_id
        .size q8_layout, . - q8_layout
        .type q8_tab_add, %function
q8_tab_add:
        mov     x0, #-1
        ret
        .size q8_tab_add, . - q8_tab_add
        .type q8_emb_row, %function
q8_emb_row:                                     // (x0 W, x1 row, x2 K, x3 wtype, x4 row stride)
        madd    x0, x1, x4, x0
        ret
        .size q8_emb_row, . - q8_emb_row
        .endif
        .if     !Q8_RTSEL
        .global q8_load_policy
        .type q8_load_policy, %function
q8_load_policy:
        ret
        .size q8_load_policy, . - q8_load_policy
        .endif
        .if     !Q8_RTSEL
// Run-time selection API stubs (q8sel.inc has the real ones).
        .global q8_kernel_lookup
        .global q8_kernel_name_of
        .global q8_rt_init
        .global q8_kernel_name
        .global q8_numa_init
        .global q4_kernel_lookup
        .global q4_kernel_name_of
        .global q4_kernel_name
        .global q4_kernel_set
        .type q8_kernel_lookup, %function
q8_kernel_lookup:                               // -2: no run-time selection here
        .type q4_kernel_lookup, %function
q4_kernel_lookup:
        .type q4_kernel_set, %function
q4_kernel_set:
        mov     x0, #-2
        ret
        .size q4_kernel_set, . - q4_kernel_set
        .size q4_kernel_lookup, . - q4_kernel_lookup
        .size q8_kernel_lookup, . - q8_kernel_lookup
        .type q8_kernel_name_of, %function
q8_kernel_name_of:
        .type q8_kernel_name, %function
q8_kernel_name:                                 // no kernel name in the stats line
        .type q4_kernel_name_of, %function
q4_kernel_name_of:
        .type q4_kernel_name, %function
q4_kernel_name:
        mov     x0, #0
        ret
        .size q4_kernel_name, . - q4_kernel_name
        .size q4_kernel_name_of, . - q4_kernel_name_of
        .size q8_kernel_name, . - q8_kernel_name
        .size q8_kernel_name_of, . - q8_kernel_name_of
        .type q8_rt_init, %function
q8_rt_init:
        mov     x0, #0
        ret
        .size q8_rt_init, . - q8_rt_init
        .global q8_sel_why
        .global q8_sel_hold
        .type q8_sel_why, %function
q8_sel_why:                                     // q8sel.inc Q8_WHY_*: 6, no selection
        mov     x0, #6
        ret
        .size q8_sel_why, . - q8_sel_why
        .type q8_sel_hold, %function
q8_sel_hold:
        ret
        .size q8_sel_hold, . - q8_sel_hold
        .global q8b_pf_batched                  // prompt chunks never run q8b_range here
        .type q8b_pf_batched, %function
q8b_pf_batched:
        mov     x0, #0
        ret
        .size q8b_pf_batched, . - q8b_pf_batched
// Batched decode and prompt chunks: in the exact build (Q8B_PLAIN above: one
// vector at a time, each sequence's bytes), not in the others (q8b_supported,
// q8b_pf_supported and q8b_pf_q4 0). The run-time selection build: q8sel.inc.
        .global q8b_supported
        .type q8b_supported, %function
q8b_supported:
        mov     x0, #Q8B_PLAIN
        ret
        .size q8b_supported, . - q8b_supported
        .if     !Q8B_PLAIN
        .global q8b_quant
        .global q8b_pf_supported
        .global q8b_pf_q4
        .global q8b_n
        .global q8b_out
        .type q8b_pf_supported, %function
q8b_pf_supported:
        .type q8b_pf_q4, %function
q8b_pf_q4:
        .type q8b_quant, %function
q8b_quant:
        mov     x0, #0
        ret
        .size q8b_quant, . - q8b_quant
        .size q8b_pf_q4, . - q8b_pf_q4
        .size q8b_pf_supported, . - q8b_pf_supported
        .bss
        .balign 8
        .ifndef A64_DUAL
q8b_n:   .skip   8
q8b_out: .skip   TFB_PF_MAX * 8          // = Q8B_MAX in q8il.inc
        .endif
        .text
        .endif
        .bss
        .balign 8
        .global q8_prefer_mmla
        .ifndef A64_DUAL
q8_prefer_mmla: .skip 8
        .endif
        .text
        .type q8_numa_init, %function
q8_numa_init:                                   // x0 mode: -1 (auto) -> 0, else 2 (x1, x2 unused)
        cmn     x0, #1
        mov     x0, #0
        mov     x9, #2
        csel    x0, x0, x9, eq
        ret
        .size q8_numa_init, . - q8_numa_init
        .endif

// ----------------------------------------------------------------------------
// float dot_f32_avx2(const float *a, const float *b, uint64 n) -> s0
// x0 = a, x1 = b, x2 = n (multiple of 32). Only s0 is defined on return.
// ----------------------------------------------------------------------------
        .type dot_f32_avx2, %function
dot_f32_avx2:
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        lsl     x2, x2, #2
        mov     x9, #0
1:
        cmp     x9, x2
        b.hs    2f
        add     x10, x0, x9
        add     x11, x1, x9
        ldp     q0, q1, [x10]
        ldp     q2, q3, [x10, #32]
        ldp     q4, q5, [x10, #64]
        ldp     q6, q7, [x10, #96]
        ldp     q24, q25, [x11]
        ldp     q26, q27, [x11, #32]
        ldp     q28, q29, [x11, #64]
        ldp     q30, q31, [x11, #96]
        fmla    v16.4s, v0.4s, v24.4s
        fmla    v17.4s, v1.4s, v25.4s
        fmla    v18.4s, v2.4s, v26.4s
        fmla    v19.4s, v3.4s, v27.4s
        fmla    v20.4s, v4.4s, v28.4s
        fmla    v21.4s, v5.4s, v29.4s
        fmla    v22.4s, v6.4s, v30.4s
        fmla    v23.4s, v7.4s, v31.4s
        add     x9, x9, #128
        b       1b
2:
        fadd    v16.4s, v16.4s, v18.4s          // ymm0 = acc0 + acc1
        fadd    v17.4s, v17.4s, v19.4s
        fadd    v20.4s, v20.4s, v22.4s          // ymm2 = acc2 + acc3
        fadd    v21.4s, v21.4s, v23.4s
        fadd    v16.4s, v16.4s, v20.4s
        fadd    v17.4s, v17.4s, v21.4s
        fadd    v16.4s, v16.4s, v17.4s          // xmm0 = lo + hi
        faddp   v16.4s, v16.4s, v16.4s          // vhaddps
        faddp   s0, v16.2s                      // vhaddps -> lane 0
        fmov    w9, s0
        movz    w10, #0x7FC0, lsl #16
        movz    w11, #0xFFC0, lsl #16
        cmp     w9, w10
        csel    w9, w11, w9, eq                 // default NaN -> x86 default NaN
        fmov    s0, w9
        ret
        .size dot_f32_avx2, . - dot_f32_avx2

// ----------------------------------------------------------------------------
// void saxpy_f32_avx2(float *dst, const float *src, uint64 n, float alpha)
// x0 = dst, x1 = src, x2 = n (multiple of 32), s0 = alpha
// dst[i] += alpha * src[i]   (fused, as vfmadd231ps)
// ----------------------------------------------------------------------------
        .type saxpy_f32_avx2, %function
saxpy_f32_avx2:
        lsl     x2, x2, #2
        mov     x9, #0
1:
        cmp     x9, x2
        b.hs    2f
        add     x10, x0, x9
        add     x11, x1, x9
        ldp     q1, q2, [x10]
        ldp     q3, q4, [x10, #32]
        ldp     q5, q6, [x10, #64]
        ldp     q7, q16, [x10, #96]
        ldp     q24, q25, [x11]
        ldp     q26, q27, [x11, #32]
        ldp     q28, q29, [x11, #64]
        ldp     q30, q31, [x11, #96]
        fmla    v1.4s, v24.4s, v0.s[0]
        fmla    v2.4s, v25.4s, v0.s[0]
        fmla    v3.4s, v26.4s, v0.s[0]
        fmla    v4.4s, v27.4s, v0.s[0]
        fmla    v5.4s, v28.4s, v0.s[0]
        fmla    v6.4s, v29.4s, v0.s[0]
        fmla    v7.4s, v30.4s, v0.s[0]
        fmla    v16.4s, v31.4s, v0.s[0]
        stp     q1, q2, [x10]
        stp     q3, q4, [x10, #32]
        stp     q5, q6, [x10, #64]
        stp     q7, q16, [x10, #96]
        add     x9, x9, #128
        b       1b
2:
        ret
        .size saxpy_f32_avx2, . - saxpy_f32_avx2

// ----------------------------------------------------------------------------
// float dot_f32h_avx2(const float *a, const uint16 *b, uint64 n) -> s0
// void saxpy_f32h_avx2(float *dst, const uint16 *src, uint64 n, float alpha)
// dot_f32_avx2 and saxpy_f32_avx2 with b / src a row of 16-bit floats (the
// KV cache with --kv f16): each value is widened exactly to float32 and goes
// through the same operations in the same order (as x86 vcvtph2ps).
// ----------------------------------------------------------------------------
        .type dot_f32h_avx2, %function
dot_f32h_avx2:
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        lsl     x2, x2, #2
        mov     x9, #0
1:
        cmp     x9, x2
        b.hs    2f
        add     x10, x0, x9
        add     x11, x1, x9, lsr #1
        ldp     q0, q1, [x10]
        ldp     q2, q3, [x10, #32]
        ldp     q4, q5, [x10, #64]
        ldp     q6, q7, [x10, #96]
        ldp     q30, q31, [x11]
        fcvtl   v24.4s, v30.4h
        fcvtl2  v25.4s, v30.8h
        fcvtl   v26.4s, v31.4h
        fcvtl2  v27.4s, v31.8h
        ldp     q30, q31, [x11, #32]
        fcvtl   v28.4s, v30.4h
        fcvtl2  v29.4s, v30.8h
        fcvtl   v30.4s, v31.4h
        fcvtl2  v31.4s, v31.8h
        fmla    v16.4s, v0.4s, v24.4s
        fmla    v17.4s, v1.4s, v25.4s
        fmla    v18.4s, v2.4s, v26.4s
        fmla    v19.4s, v3.4s, v27.4s
        fmla    v20.4s, v4.4s, v28.4s
        fmla    v21.4s, v5.4s, v29.4s
        fmla    v22.4s, v6.4s, v30.4s
        fmla    v23.4s, v7.4s, v31.4s
        add     x9, x9, #128
        b       1b
2:
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v17.4s, v17.4s, v19.4s
        fadd    v20.4s, v20.4s, v22.4s
        fadd    v21.4s, v21.4s, v23.4s
        fadd    v16.4s, v16.4s, v20.4s
        fadd    v17.4s, v17.4s, v21.4s
        fadd    v16.4s, v16.4s, v17.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s0, v16.2s
        fmov    w9, s0
        movz    w10, #0x7FC0, lsl #16
        movz    w11, #0xFFC0, lsl #16
        cmp     w9, w10
        csel    w9, w11, w9, eq
        fmov    s0, w9
        ret
        .size dot_f32h_avx2, . - dot_f32h_avx2

        .type saxpy_f32h_avx2, %function
saxpy_f32h_avx2:
        lsl     x2, x2, #2
        mov     x9, #0
1:
        cmp     x9, x2
        b.hs    2f
        add     x10, x0, x9
        add     x11, x1, x9, lsr #1
        ldp     q1, q2, [x10]
        ldp     q3, q4, [x10, #32]
        ldp     q5, q6, [x10, #64]
        ldp     q7, q16, [x10, #96]
        ldp     q30, q31, [x11]
        fcvtl   v24.4s, v30.4h
        fcvtl2  v25.4s, v30.8h
        fcvtl   v26.4s, v31.4h
        fcvtl2  v27.4s, v31.8h
        ldp     q30, q31, [x11, #32]
        fcvtl   v28.4s, v30.4h
        fcvtl2  v29.4s, v30.8h
        fcvtl   v30.4s, v31.4h
        fcvtl2  v31.4s, v31.8h
        fmla    v1.4s, v24.4s, v0.s[0]
        fmla    v2.4s, v25.4s, v0.s[0]
        fmla    v3.4s, v26.4s, v0.s[0]
        fmla    v4.4s, v27.4s, v0.s[0]
        fmla    v5.4s, v28.4s, v0.s[0]
        fmla    v6.4s, v29.4s, v0.s[0]
        fmla    v7.4s, v30.4s, v0.s[0]
        fmla    v16.4s, v31.4s, v0.s[0]
        stp     q1, q2, [x10]
        stp     q3, q4, [x10, #32]
        stp     q5, q6, [x10, #64]
        stp     q7, q16, [x10, #96]
        add     x9, x9, #128
        b       1b
2:
        ret
        .size saxpy_f32h_avx2, . - saxpy_f32h_avx2

// ============================================================================
        .section .rodata
        .balign 16
.Lq8c:
        .word   0x3C010204              // +0 q8_inv_127 = 1/127
        .word   0x42FE0000              // +4 q8_f127 = 127.0

        .bss
        .balign 64
g_fp16_scales:
        .skip   4
        .balign 64
q8_xq:
        .skip   Q8_MAX_K
        .balign 64
q8_xs:
        .skip   (Q8_MAX_K / 32) * 4
        .balign 64
q8_xsum:
        .skip   (Q8_MAX_K / 32) * 4
        .balign 64
q8_xi8:
        .skip   (Q8_MAX_K / 32) * 4
        .balign 64
q8_wtype:                                       // 0 Q8_0, 1 Q4_0, 2 Q4_K, 3 Q6_K, 4 Q4_K | Q6_K (matmul_set_wq4)
        .skip   4
        .balign 8
        .global q4kb_off
        .ifndef A64_DUAL
q4kb_off:                                       // --no-q4k-batch (q4kb.inc)
        .skip   8
        .comm   g_q6w, 8, 8                     // --fast-native's matmul state (q6k.inc):
        .comm   g_q6nq8, 8, 8                   // defined in transformer.s, common symbols
        .comm   g_q6pf, 8, 8                    // for links without it
        .comm   g_q4mw, 8, 8
        .comm   g_q6split, 8, 8
        .endif

        .text
        .ifndef A64_DUAL
// One-mode build (A64_EXACT=0 or 1; the default build has both, mmdual.s).
// int64 mm_mode_set(x0 mode: -1 default, 0 --exact, 1 --fast, 2 --fast-prompt)
// -> x0 this build's own mode (0 exact, 1 fast) for the default or that mode,
// -1 for any other.
// uint64 mm_prompt(x0 on) -> 0, nothing to switch.
        .global mm_mode_set
        .global mm_prompt
        .type mm_mode_set, %function
mm_mode_set:
        cmn     x0, #1
        b.eq    1f
        cmp     x0, #(1 - A64_EXACT)
        b.eq    1f
        mov     x0, #-1
        ret
1:      mov     x0, #(1 - A64_EXACT)
        ret
        .size mm_mode_set, . - mm_mode_set
        .type mm_prompt, %function
mm_prompt:
        mov     x0, #0
        ret
        .size mm_prompt, . - mm_prompt
        .endif

// uint64 q4kb_hold(x0 v): q4kb_on = v (0: Q4_K prompt chunks on the
// one-vector kernels, the bytes of one token at a time), returning the value
// before; 0 in builds without q4kb. Leaf, clobbers x9, x10.
        .text
        .global q4kb_hold
        .type q4kb_hold, %function
q4kb_hold:
        .if     (A64_EXACT == 0) && Q8_RTSEL
        adrp    x9, q4kb_on
        ldr     x10, [x9, :lo12:q4kb_on]
        str     x0, [x9, :lo12:q4kb_on]
        mov     x0, x10
        .else
        mov     x0, #0
        .endif
        ret
        .size q4kb_hold, . - q4kb_hold

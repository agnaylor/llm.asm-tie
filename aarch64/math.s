// ============================================================================
// math.s -- NEON / scalar-FP math primitives (ZERO libm), AArch64 port of
// shared/math.asm. Bit-exact with the x86 AVX2/FMA original (see DESIGN.md).
//
// Register mapping: an x86 ymm value (8 x f32) is carried as a PAIR of 128-bit
// registers (lo = lanes 0..3, hi = lanes 4..7). Integer args x0..x7, FP args
// v0..v7 (AAPCS64). Exported names are unchanged from x86 on purpose.
//
// Functions (AAPCS64 unless marked NON-STANDARD):
//   fast_expf_avx2   : NON-STANDARD. (v0,v1) -> (v0,v1)  8x f32 exp.
//                      Clobbers ONLY x9, v0-v7, v24-v31 (preserves v8-v23 and
//                      every other GPR; softmax/silu rely on v16-v23).
//   fast_expf_scalar : NON-STANDARD. s0 -> s0 (v0 lanes 0..3 all = result, v1
//                      clobbered). Clobbers ONLY x9, v0-v7, v24-v31.
//   fast_sincos_f64  : NON-STANDARD. d0 -> d0 (sin), d1 (cos).
//                      Clobbers ONLY x9, x10, v0-v5.
//   fast_sincosf     : NON-STANDARD. s0 -> s0 (sin), s1 (cos).
//                      Clobbers ONLY x9, x10, v0-v5 (x29/x30 saved/restored).
//   log_f64          : NON-STANDARD. d0 (> 0) -> d0. Clobbers ONLY x9-x11, v0-v4.
//   exp_f64          : NON-STANDARD. d0 -> d0. Clobbers ONLY x9, x10, v0-v3.
//   init_rope_freqs  : (x0 double *out, x1 head_dim, s0 rope_theta)
//   compute_rope_cs  : (x0 float *cos_out, x1 float *sin_out, x2 const double *inv_freq,
//                       x3 half_dim, x4 pos)
//   rope_apply_avx2  : (x0 float *vec, x1 cos_b, x2 sin_b, x3 n_heads, x4 head_dim)
//   rmsnorm_avx2     : (x0 out, x1 x, x2 w, x3 n, s0 eps)
//   softmax_avx2     : (x0 float *x, x1 n)
//   silu_mul_avx2    : (x0 float *gate_inout, x1 const float *up, x2 n)
//   sigmoid_mul_avx2 : (x0 float *dst_inout, x1 const float *gate, x2 n)  dst *= sigmoid(gate)
//   scale_f32_avx2   : (x0 float *x_inout, x1 n, s0 alpha)
//   conv4_step_avx2  : (x0 float *x_inout, x1 float *state, x2 const float *w, x3 n)
//                      causal depthwise conv, kernel 4, 3-row history
//   deltanet_head_avx2: (x0 S[128][128], x1 q, x2 k, x3 v, x4 o_out, x5 delta_scratch,
//                       s0 dec, s1 beta)  one Gated DeltaNet head step
//   vec_add_avx2     : (x0 float *dst_inout, x1 const float *src, x2 n)
//   argmax_f32       : (x0 const float *x, x1 n) -> x0
//   sample_top_p     : (x0 logits, x1 probs, x2 vocab, s0 temp, s1 topp,
//                       x3 uint64 *rng_state) -> x0
// The AAPCS64 functions clobber only caller-saved registers (x0-x17, v0-v7,
// v16-v31) and never touch x18.
//
// Bit-exactness notes (x86 -> A64):
//   vmaxps/vminps/vmaxss a,b = (a > b) ? a : b / (a < b) ? a : b, i.e. the
//   SECOND operand on NaN or +-0 ties: mirrored with fcmgt + bif/bsl or
//   fcmp + fcsel, never fmax/fmin. vroundps/sd mode 0 -> frintn.
//   vfmadd231/213 -> fmla/fmadd, vfnmadd231 -> fmls/fmsub, separate vmul+vadd
//   stay separate. vcvtsd2si (MXCSR RNE) -> fcvtns, with x86's out-of-range
//   "integer indefinite" (INT64_MIN) mirrored for +overflow (A64 saturates to
//   INT64_MAX, which a rounded double can never legitimately produce).
//   Horizontal sums reproduce vextractf128/vhaddps pairing exactly.
// ============================================================================

        .text

        .global fast_expf_avx2
        .global fast_expf_scalar
        .global fast_sincos_f64
        .global fast_sincosf
        .global log_f64
        .global exp_f64
        .global init_rope_freqs
        .global compute_rope_cs
        .global rope_apply_avx2
        .global rmsnorm_avx2
        .global softmax_avx2
        .global softmax_ml_avx2
        .global silu_mul_avx2
        .global sigmoid_mul_avx2
        .global scale_f32_avx2
        .global conv4_step_avx2
        .global deltanet_head_avx2
        .global ssm_scan_head
        .global relu2_f32
        .global vec_add_avx2
        .global argmax_f32
        .global sample_top_p

// ----------------------------------------------------------------------------
// (v0,v1) = fast_expf_avx2(v0,v1)            [8 x f32, lo = lanes 0..3]
// Clobbers ONLY x9, v0-v7, v24-v31 (v8-v23 preserved for callers!).
// Safe for all inputs: x < -87.33654 (or NaN, -inf) -> +0.0f, x > 88.37626
// clamped. Cody-Waite range reduction + degree-6 Taylor polynomial.
// ----------------------------------------------------------------------------
        .type fast_expf_avx2, %function
fast_expf_avx2:
        adrp    x9, .Lexpc
        add     x9, x9, :lo12:.Lexpc
        ldp     q24, q25, [x9]          // q24 = {lo, hi, log2e, ln2_hi}, q25 = {ln2_lo, c6, c5, c4}
        ldr     q26, [x9, #32]          // q26 = {c3, c2, one, int 127}

        dup     v4.4s, v24.s[0]         // exp_lo
        fcmge   v5.4s, v0.4s, v4.4s     // mask = (x >= exp_lo)  (_CMP_GE_OS: false on NaN)
        fcmge   v6.4s, v1.4s, v4.4s
        fcmgt   v2.4s, v0.4s, v4.4s     // vmaxps x, lo = (x > lo) ? x : lo
        fcmgt   v3.4s, v1.4s, v4.4s
        bif     v0.16b, v4.16b, v2.16b
        bif     v1.16b, v4.16b, v3.16b
        dup     v4.4s, v24.s[1]         // exp_hi
        fcmgt   v2.4s, v4.4s, v0.4s     // vminps x, hi = (x < hi) ? x : hi
        fcmgt   v3.4s, v4.4s, v1.4s
        bif     v0.16b, v4.16b, v2.16b
        bif     v1.16b, v4.16b, v3.16b

        fmul    v2.4s, v0.4s, v24.s[2]  // x * log2e
        fmul    v3.4s, v1.4s, v24.s[2]
        frintn  v2.4s, v2.4s            // k_f = round_nearest_even(x * log2e)
        frintn  v3.4s, v3.4s

        // Cody-Waite: r = (x - k_f*ln2_hi) - k_f*ln2_lo   (both fused, as vfnmadd231ps)
        fmls    v0.4s, v2.4s, v24.s[3]
        fmls    v1.4s, v3.4s, v24.s[3]
        fmls    v0.4s, v2.4s, v25.s[0]
        fmls    v1.4s, v3.4s, v25.s[0]

        // Horner degree-6 (vfmadd213ps p, r, c  ==  t = c; fmla t, p, r)
        dup     v27.4s, v25.s[1]        // p = c6 (lo)
        mov     v28.16b, v27.16b        // p = c6 (hi)
        dup     v29.4s, v25.s[2]        // c5
        mov     v30.16b, v29.16b
        fmla    v29.4s, v27.4s, v0.4s
        fmla    v30.4s, v28.4s, v1.4s
        dup     v27.4s, v25.s[3]        // c4
        mov     v28.16b, v27.16b
        fmla    v27.4s, v29.4s, v0.4s
        fmla    v28.4s, v30.4s, v1.4s
        dup     v29.4s, v26.s[0]        // c3
        mov     v30.16b, v29.16b
        fmla    v29.4s, v27.4s, v0.4s
        fmla    v30.4s, v28.4s, v1.4s
        dup     v27.4s, v26.s[1]        // c2
        mov     v28.16b, v27.16b
        fmla    v27.4s, v29.4s, v0.4s
        fmla    v28.4s, v30.4s, v1.4s
        dup     v29.4s, v26.s[2]        // 1.0
        mov     v30.16b, v29.16b
        fmla    v29.4s, v27.4s, v0.4s
        fmla    v30.4s, v28.4s, v1.4s
        dup     v27.4s, v26.s[2]        // 1.0
        mov     v28.16b, v27.16b
        fmla    v27.4s, v29.4s, v0.4s
        fmla    v28.4s, v30.4s, v1.4s   // poly = (v27, v28)

        // 2^k via exponent field: (k + 127) << 23 ; k = vcvtps2dq(k_f) (exact)
        fcvtns  v2.4s, v2.4s
        fcvtns  v3.4s, v3.4s
        dup     v4.4s, v26.s[3]         // int 127
        add     v2.4s, v2.4s, v4.4s
        add     v3.4s, v3.4s, v4.4s
        shl     v2.4s, v2.4s, #23
        shl     v3.4s, v3.4s, #23
        fmul    v0.4s, v27.4s, v2.4s
        fmul    v1.4s, v28.4s, v3.4s
        and     v0.16b, v0.16b, v5.16b  // flush underflowed lanes to +0.0
        and     v1.16b, v1.16b, v6.16b
        ret
        .size fast_expf_avx2, . - fast_expf_avx2

// ----------------------------------------------------------------------------
// s0 = fast_expf_scalar(s0)
// x86 broadcasts xmm0 to all 8 lanes and calls fast_expf_avx2; same here.
// Clobbers ONLY x9, v0-v7, v24-v31.
// ----------------------------------------------------------------------------
        .type fast_expf_scalar, %function
fast_expf_scalar:
        dup     v0.4s, v0.s[0]
        mov     v1.16b, v0.16b
        b       fast_expf_avx2
        .size fast_expf_scalar, . - fast_expf_scalar

// ----------------------------------------------------------------------------
// (d0=sin, d1=cos) = fast_sincos_f64(d0=angle_f64)
// Cody-Waite FP64 reduction by pi/2 + degree-11/10 Taylor polynomial.
// Clobbers ONLY x9, x10, v0-v5.
// ----------------------------------------------------------------------------
        .type fast_sincos_f64, %function
fast_sincos_f64:
        adrp    x9, .Ld
        add     x9, x9, :lo12:.Ld
        ldr     d1, [x9, #56]           // inv_pio2
        fmul    d1, d0, d1
        frintn  d1, d1                  // q_d = round(x * 2/pi)
        fcvtns  x10, d1                 // q = (int64)q_d
        adds    xzr, x10, #1            // mirror x86 indefinite for +overflow:
        cinc    x10, x10, vs            //   INT64_MAX -> INT64_MIN

        ldr     d2, [x9, #64]           // pio2_hi
        fmsub   d0, d1, d2, d0          // r = x - q_d*pio2_hi   (fused)
        ldr     d2, [x9, #72]           // pio2_lo
        fmsub   d0, d1, d2, d0          // r -= q_d*pio2_lo      (fused)

        fmul    d2, d0, d0              // r^2

        // sin(r) = r * (1 + r2*(s1 + r2*(s2 + r2*(s3 + r2*(s4 + r2*s5)))))
        ldr     d3, [x9, #112]          // s5
        ldr     d4, [x9, #104]          // s4
        fmadd   d3, d3, d2, d4
        ldr     d4, [x9, #96]           // s3
        fmadd   d3, d3, d2, d4
        ldr     d4, [x9, #88]           // s2
        fmadd   d3, d3, d2, d4
        ldr     d4, [x9, #80]           // s1
        fmadd   d3, d3, d2, d4
        ldr     d4, [x9, #0]            // 1.0
        fmadd   d3, d3, d2, d4
        fmul    d3, d3, d0              // sin(r)

        // cos(r) = 1 + r2*(c1 + r2*(c2 + r2*(c3 + r2*(c4 + r2*c5))))
        ldr     d4, [x9, #152]          // c5
        ldr     d5, [x9, #144]          // c4
        fmadd   d4, d4, d2, d5
        ldr     d5, [x9, #136]          // c3
        fmadd   d4, d4, d2, d5
        ldr     d5, [x9, #128]          // c2
        fmadd   d4, d4, d2, d5
        ldr     d5, [x9, #120]          // c1
        fmadd   d4, d4, d2, d5
        ldr     d5, [x9, #0]            // 1.0
        fmadd   d4, d4, d2, d5          // cos(r)

        and     x10, x10, #3
        cbz     x10, 1f
        cmp     x10, #1
        b.eq    2f
        cmp     x10, #2
        b.eq    3f
        fneg    d0, d4                  // q == 3: sin = -cos_r, cos = sin_r
        fmov    d1, d3
        ret
1:      fmov    d0, d3                  // q == 0
        fmov    d1, d4
        ret
2:      fmov    d0, d4                  // q == 1: sin = cos_r, cos = -sin_r
        fneg    d1, d3
        ret
3:      fneg    d0, d3                  // q == 2: sin = -sin_r, cos = -cos_r
        fneg    d1, d4
        ret
        .size fast_sincos_f64, . - fast_sincos_f64

// ----------------------------------------------------------------------------
// (s0=sin_f32, s1=cos_f32) = fast_sincosf(s0=angle_f32)
// Clobbers ONLY x9, x10, v0-v5.
// ----------------------------------------------------------------------------
        .type fast_sincosf, %function
fast_sincosf:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        fcvt    d0, s0
        bl      fast_sincos_f64
        fcvt    s0, d0
        fcvt    s1, d1
        ldp     x29, x30, [sp], #16
        ret
        .size fast_sincosf, . - fast_sincosf

// ----------------------------------------------------------------------------
// d0 = log_f64(d0 = x > 0)
// Exact range reduction x = m * 2^e with m in [sqrt(2)/2, sqrt(2)], then
// ln(m) = 2*u*(1 + u^2/3 + ... + u^12/13), u = (m-1)/(m+1).
// Defined (bit-exact with x86) for every 64-bit input pattern.
// Clobbers ONLY x9-x11, v0-v4.
// ----------------------------------------------------------------------------
        .type log_f64, %function
log_f64:
        fmov    x9, d0
        ubfx    x10, x9, #52, #11
        sub     x10, x10, #1023                 // e
        and     x9, x9, #0x000FFFFFFFFFFFFF
        orr     x9, x9, #0x3FF0000000000000
        fmov    d0, x9                          // m in [1, 2)

        adrp    x11, .Ld
        add     x11, x11, :lo12:.Ld
        ldr     d1, [x11, #16]                  // sqrt2
        fcmp    d0, d1
        b.lt    1f                              // x86 jb (below or unordered)
        ldr     d1, [x11, #8]                   // 0.5
        fmul    d0, d0, d1
        add     x10, x10, #1
1:
        ldr     d1, [x11, #0]                   // 1.0
        fsub    d2, d0, d1
        fadd    d3, d0, d1
        fdiv    d0, d2, d3                      // u
        fmul    d2, d0, d0                      // u^2

        ldr     d3, [x11, #200]                 // 1/13
        ldr     d4, [x11, #192]                 // 1/11
        fmadd   d3, d3, d2, d4
        ldr     d4, [x11, #184]                 // 1/9
        fmadd   d3, d3, d2, d4
        ldr     d4, [x11, #176]                 // 1/7
        fmadd   d3, d3, d2, d4
        ldr     d4, [x11, #168]                 // 1/5
        fmadd   d3, d3, d2, d4
        ldr     d4, [x11, #160]                 // 1/3
        fmadd   d3, d3, d2, d4
        ldr     d4, [x11, #0]                   // 1.0
        fmadd   d3, d3, d2, d4
        fmul    d3, d3, d0
        fadd    d3, d3, d3                      // ln(m)

        scvtf   d4, x10                         // (double)e
        ldr     d1, [x11, #24]                  // ln2
        fmadd   d0, d4, d1, d3                  // ln(m) + e*ln2 (fused)
        ret
        .size log_f64, . - log_f64

// ----------------------------------------------------------------------------
// d0 = exp_f64(d0 = x)
// Range reduction + degree-10 Taylor polynomial in FP64.
// Clobbers ONLY x9, x10, v0-v3.
// ----------------------------------------------------------------------------
        .type exp_f64, %function
exp_f64:
        adrp    x9, .Ld
        add     x9, x9, :lo12:.Ld
        ldr     d1, [x9, #32]                   // log2e
        fmul    d1, d0, d1
        frintn  d1, d1                          // k_d
        fcvtns  x10, d1                         // k
        adds    xzr, x10, #1                    // INT64_MAX -> INT64_MIN (x86 indefinite)
        cinc    x10, x10, vs

        ldr     d2, [x9, #40]                   // ln2_hi
        fmsub   d0, d1, d2, d0
        ldr     d2, [x9, #48]                   // ln2_lo (0.0)
        fmsub   d0, d1, d2, d0                  // r

        ldr     d3, [x9, #264]                  // e10
        ldr     d2, [x9, #256]                  // e9
        fmadd   d3, d3, d0, d2
        ldr     d2, [x9, #248]                  // e8
        fmadd   d3, d3, d0, d2
        ldr     d2, [x9, #240]                  // e7
        fmadd   d3, d3, d0, d2
        ldr     d2, [x9, #232]                  // e6
        fmadd   d3, d3, d0, d2
        ldr     d2, [x9, #224]                  // e5
        fmadd   d3, d3, d0, d2
        ldr     d2, [x9, #216]                  // e4
        fmadd   d3, d3, d0, d2
        ldr     d2, [x9, #208]                  // e3
        fmadd   d3, d3, d0, d2
        ldr     d2, [x9, #8]                    // 0.5
        fmadd   d3, d3, d0, d2
        ldr     d2, [x9, #0]                    // 1.0
        fmadd   d3, d3, d0, d2
        fmadd   d3, d3, d0, d2

        add     x10, x10, #1023
        lsl     x10, x10, #52
        fmov    d2, x10                         // 2^k
        fmul    d0, d3, d2
        // |x| near DBL_MAX: x*log2e overflows to inf and the ln2_lo step makes
        // inf*0 -> default NaN: 0xFFF8.. on x86, 0x7FF8.. on A64. For finite x
        // no other NaN can reach here, so map the A64 default NaN to x86's.
        fmov    x10, d0
        movz    x9, #0x7FF8, lsl #48
        cmp     x10, x9
        b.ne    1f
        movz    x9, #0xFFF8, lsl #48
        fmov    d0, x9
1:
        ret
        .size exp_f64, . - exp_f64

// ----------------------------------------------------------------------------
// void init_rope_freqs(double *out, uint64 head_dim, float rope_theta)
// x0 = out (head_dim/2 doubles), x1 = head_dim, s0 = rope_theta
// inv_freq[i] = exp_f64( -ln(rope_theta) * (2*i) / head_dim )
// ----------------------------------------------------------------------------
        .type init_rope_freqs, %function
init_rope_freqs:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        str     d8, [sp, #40]

        mov     x19, x0                         // out
        mov     x20, x1                         // head_dim
        fcvt    d0, s0
        bl      log_f64                         // ln(rope_theta)
        scvtf   d1, x20                         // (double)head_dim (signed, as cvtsi2sd)
        fdiv    d0, d0, d1
        fneg    d8, d0                          // step = -ln(theta) / head_dim

        lsr     x20, x20, #1                    // half_dim
        mov     x21, #0
1:
        cmp     x21, x20
        b.hs    2f
        lsl     x9, x21, #1                     // 2*i
        scvtf   d0, x9
        fmul    d0, d0, d8
        bl      exp_f64
        str     d0, [x19, x21, lsl #3]
        add     x21, x21, #1
        b       1b
2:
        ldr     d8, [sp, #40]
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size init_rope_freqs, . - init_rope_freqs

// ----------------------------------------------------------------------------
// void compute_rope_cs(float *cos_out, float *sin_out, const double *inv_freq,
//                      uint64 half_dim, uint64 pos)
// x0 = cos_out, x1 = sin_out, x2 = inv_freq, x3 = half_dim, x4 = pos
// ----------------------------------------------------------------------------
        .type compute_rope_cs, %function
compute_rope_cs:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        str     d8, [sp, #56]

        mov     x19, x0                         // cos_out
        mov     x20, x1                         // sin_out
        mov     x21, x2                         // inv_freq
        mov     x22, x3                         // half_dim
        scvtf   d8, x4                          // (double)pos
        mov     x23, #0
1:
        cmp     x23, x22
        b.hs    2f
        ldr     d1, [x21, x23, lsl #3]
        fmul    d0, d8, d1                      // angle = pos * inv_freq[i]
        bl      fast_sincos_f64
        fcvt    s0, d0
        fcvt    s1, d1
        str     s0, [x20, x23, lsl #2]          // sin_out[i]
        str     s1, [x19, x23, lsl #2]          // cos_out[i]
        add     x23, x23, #1
        b       1b
2:
        ldr     d8, [sp, #56]
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size compute_rope_cs, . - compute_rope_cs

// ----------------------------------------------------------------------------
// void rope_apply_avx2(float *vec, const float *cos_b, const float *sin_b,
//                      uint64 n_heads, uint64 head_dim)
// x0 = vec [n_heads, head_dim], x1 = cos_b [half], x2 = sin_b [half],
// x3 = n_heads, x4 = head_dim (half_dim multiple of 8; 8 lanes per step as x86)
// Split-half (NeoX / Qwen3) RoPE:
//   out1 = x1 * cos - x2 * sin      (vmulps + vfnmadd231ps)
//   out2 = x2 * cos + x1 * sin      (vmulps + vfmadd231ps)
// ----------------------------------------------------------------------------
        .type rope_apply_avx2, %function
rope_apply_avx2:
        lsr     x9, x4, #1
        lsl     x9, x9, #2                      // half_bytes
        add     x10, x9, x9                     // head_bytes
1:
        cbz     x3, 4f
        add     x11, x0, x9                     // x2_ptr
        mov     x12, #0                         // byte offset
2:
        cmp     x12, x9
        b.hs    3f
        add     x13, x0, x12
        add     x14, x11, x12
        add     x15, x1, x12
        add     x16, x2, x12
        ldp     q0, q1, [x13]                   // x1
        ldp     q2, q3, [x14]                   // x2
        ldp     q4, q5, [x15]                   // cos
        ldp     q6, q7, [x16]                   // sin
        fmul    v16.4s, v0.4s, v4.4s
        fmul    v17.4s, v1.4s, v5.4s
        fmls    v16.4s, v2.4s, v6.4s
        fmls    v17.4s, v3.4s, v7.4s
        fmul    v18.4s, v2.4s, v4.4s
        fmul    v19.4s, v3.4s, v5.4s
        fmla    v18.4s, v0.4s, v6.4s
        fmla    v19.4s, v1.4s, v7.4s
        stp     q16, q17, [x13]
        stp     q18, q19, [x14]
        add     x12, x12, #32
        b       2b
3:
        add     x0, x0, x10
        sub     x3, x3, #1
        b       1b
4:
        ret
        .size rope_apply_avx2, . - rope_apply_avx2

// ----------------------------------------------------------------------------
// void rmsnorm_avx2(float *out, const float *x, const float *w, uint64 n, float eps)
// x0 = out, x1 = x, x2 = w, x3 = n (multiple of 32), s0 = eps
// Supports in-place (out == x).
// Accumulators acc0..acc3 (x86 ymm1..ymm4) = (v16,v17) (v18,v19) (v20,v21) (v22,v23).
// ----------------------------------------------------------------------------
        .type rmsnorm_avx2, %function
rmsnorm_avx2:
        fmov    s24, s0                         // eps (s0 is reused by the loads)
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        lsl     x3, x3, #2                      // n_bytes
        mov     x9, #0
1:
        cmp     x9, x3
        b.hs    2f
        add     x10, x1, x9
        ldp     q0, q1, [x10]
        ldp     q2, q3, [x10, #32]
        ldp     q4, q5, [x10, #64]
        ldp     q6, q7, [x10, #96]
        fmla    v16.4s, v0.4s, v0.4s
        fmla    v17.4s, v1.4s, v1.4s
        fmla    v18.4s, v2.4s, v2.4s
        fmla    v19.4s, v3.4s, v3.4s
        fmla    v20.4s, v4.4s, v4.4s
        fmla    v21.4s, v5.4s, v5.4s
        fmla    v22.4s, v6.4s, v6.4s
        fmla    v23.4s, v7.4s, v7.4s
        add     x9, x9, #128
        b       1b
2:
        fadd    v16.4s, v16.4s, v18.4s          // ymm1 = acc0 + acc1
        fadd    v17.4s, v17.4s, v19.4s
        fadd    v20.4s, v20.4s, v22.4s          // ymm3 = acc2 + acc3
        fadd    v21.4s, v21.4s, v23.4s
        fadd    v16.4s, v16.4s, v20.4s          // ymm1 += ymm3
        fadd    v17.4s, v17.4s, v21.4s
        fadd    v16.4s, v16.4s, v17.4s          // xmm1 = lo + hi
        faddp   v16.4s, v16.4s, v16.4s          // vhaddps
        faddp   s16, v16.2s                     // vhaddps -> lane 0

        lsr     x10, x3, #2                     // n
        scvtf   s2, x10
        fdiv    s1, s16, s2                     // mean(x^2)
        fadd    s1, s1, s24                     // + eps
        fsqrt   s1, s1                          // rms
        fmov    s2, #1.0
        fdiv    s1, s2, s1                      // inv_rms

        mov     x9, #0
3:
        cmp     x9, x3
        b.hs    4f
        add     x10, x1, x9
        add     x11, x2, x9
        add     x12, x0, x9
        ldp     q2, q3, [x10]
        ldp     q4, q5, [x10, #32]
        ldp     q6, q7, [x11]
        ldp     q16, q17, [x11, #32]
        fmul    v2.4s, v2.4s, v1.s[0]
        fmul    v3.4s, v3.4s, v1.s[0]
        fmul    v4.4s, v4.4s, v1.s[0]
        fmul    v5.4s, v5.4s, v1.s[0]
        fmul    v2.4s, v2.4s, v6.4s
        fmul    v3.4s, v3.4s, v7.4s
        fmul    v4.4s, v4.4s, v16.4s
        fmul    v5.4s, v5.4s, v17.4s
        stp     q2, q3, [x12]
        stp     q4, q5, [x12, #32]
        add     x9, x9, #64
        b       3b
4:
        ret
        .size rmsnorm_avx2, . - rmsnorm_avx2

// ----------------------------------------------------------------------------
// void softmax_avx2(float *x, uint64 n)
// x0 = x, x1 = n (arbitrary n >= 1)
// max in v16 (broadcast), sum in (v17, v18): both survive fast_expf_avx2.
// void softmax_ml_avx2(float *x, uint64 n, float ml[2]): the same, and
// ml[0] = max(x), ml[1] = the sum of exp(x - max) that it divides by
// (ml = 0: nothing stored). ml is kept at [sp, #40].
// ----------------------------------------------------------------------------
        .type softmax_avx2, %function
softmax_avx2:
        stp     x29, x30, [sp, #-48]!
        str     xzr, [sp, #40]
        b       11f
        .type softmax_ml_avx2, %function
softmax_ml_avx2:
        stp     x29, x30, [sp, #-48]!
        str     x2, [sp, #40]
11:
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0                         // x
        mov     x20, x1                         // n

        // Pass 1: max_val = vmaxss chain: m = (m > x[i]) ? m : x[i]
        ldr     s16, [x19]
        mov     x21, #1
1:
        cmp     x21, x20
        b.hs    2f
        ldr     s1, [x19, x21, lsl #2]
        fcmp    s16, s1
        fcsel   s16, s16, s1, gt
        add     x21, x21, #1
        b       1b
2:
        dup     v16.4s, v16.s[0]
        movi    v17.2d, #0
        movi    v18.2d, #0
        mov     x21, #0

        // Pass 2a: 8-wide exp(x - max)
3:
        add     x9, x21, #8
        cmp     x9, x20
        b.hi    4f
        add     x9, x19, x21, lsl #2
        ldp     q0, q1, [x9]
        fsub    v0.4s, v0.4s, v16.4s
        fsub    v1.4s, v1.4s, v16.4s
        bl      fast_expf_avx2
        add     x9, x19, x21, lsl #2
        stp     q0, q1, [x9]
        fadd    v17.4s, v17.4s, v0.4s
        fadd    v18.4s, v18.4s, v1.4s
        add     x21, x21, #8
        b       3b
4:
        fadd    v17.4s, v17.4s, v18.4s          // lo + hi
        faddp   v17.4s, v17.4s, v17.4s
        faddp   s17, v17.2s

        // Pass 2b: scalar tail
5:
        cmp     x21, x20
        b.hs    6f
        ldr     s0, [x19, x21, lsl #2]
        fsub    s0, s0, s16
        bl      fast_expf_scalar
        str     s0, [x19, x21, lsl #2]
        fadd    s17, s17, s0
        add     x21, x21, #1
        b       5b

        // Pass 3: multiply by 1/sum
6:
        ldr     x9, [sp, #40]
        cbz     x9, 10f
        stp     s16, s17, [x9]                  // ml: max, sum
10:
        fmov    s0, #1.0
        fdiv    s17, s0, s17                    // inv_sum
        mov     x21, #0
7:
        add     x9, x21, #8
        cmp     x9, x20
        b.hi    8f
        add     x9, x19, x21, lsl #2
        ldp     q0, q1, [x9]
        fmul    v0.4s, v0.4s, v17.s[0]
        fmul    v1.4s, v1.4s, v17.s[0]
        stp     q0, q1, [x9]
        add     x21, x21, #8
        b       7b
8:
        cmp     x21, x20
        b.hs    9f
        ldr     s0, [x19, x21, lsl #2]
        fmul    s0, s0, s17
        str     s0, [x19, x21, lsl #2]
        add     x21, x21, #1
        b       8b
9:
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size softmax_avx2, . - softmax_avx2
        .size softmax_ml_avx2, . - softmax_ml_avx2

// ----------------------------------------------------------------------------
// void silu_mul_avx2(float *gate_inout, const float *up, uint64 n)
// x0 = gate, x1 = up, x2 = n (multiple of 8)
// Overflow-free branchless SiLU * up:
//   e = exp(-|x|) in [0, 1]
//   num = (x sign bit set) ? e : 1.0   (vblendvps on sign bit of x)
//   out = (num * x / (1.0 + e)) * up
// State kept in v19-v23 (preserved by fast_expf_avx2).
// ----------------------------------------------------------------------------
        .type silu_mul_avx2, %function
silu_mul_avx2:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0                         // gate
        mov     x20, x1                         // up
        lsl     x21, x2, #2                     // n_bytes
        fmov    v19.4s, #1.0
        mov     x22, #0
1:
        cmp     x22, x21
        b.hs    2f
        add     x9, x19, x22
        ldp     q20, q21, [x9]                  // x = gate
        add     x9, x20, x22
        ldp     q22, q23, [x9]                  // up
        fabs    v0.4s, v20.4s                   // |x|  (bitwise, as vandps)
        fabs    v1.4s, v21.4s
        fneg    v0.4s, v0.4s                    // -|x| (bitwise, as vxorps)
        fneg    v1.4s, v1.4s
        bl      fast_expf_avx2                  // e
        cmlt    v2.4s, v20.4s, #0               // sign-bit mask of x
        cmlt    v3.4s, v21.4s, #0
        bsl     v2.16b, v0.16b, v19.16b         // num = mask ? e : 1.0
        bsl     v3.16b, v1.16b, v19.16b
        fadd    v0.4s, v0.4s, v19.4s            // 1 + e
        fadd    v1.4s, v1.4s, v19.4s
        fmul    v2.4s, v2.4s, v20.4s            // num * x
        fmul    v3.4s, v3.4s, v21.4s
        fdiv    v2.4s, v2.4s, v0.4s             // silu(x)
        fdiv    v3.4s, v3.4s, v1.4s
        fmul    v2.4s, v2.4s, v22.4s            // * up
        fmul    v3.4s, v3.4s, v23.4s
        add     x9, x19, x22
        stp     q2, q3, [x9]
        add     x22, x22, #32
        b       1b
2:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size silu_mul_avx2, . - silu_mul_avx2

// ----------------------------------------------------------------------------
// void vec_add_avx2(float *dst, const float *src, uint64 n)
// x0 = dst, x1 = src, x2 = n (multiple of 32)
// ----------------------------------------------------------------------------
// void sigmoid_mul_avx2(float *dst_inout, const float *gate, uint64 n)
// x0 = dst, x1 = gate, x2 = n (multiple of 8): dst[i] = dst[i] * sigmoid(gate[i])
// Same branchless form as silu_mul: e = exp(-|g|); num = (g < 0) ? e : 1;
// out = (num * dst) / (1 + e). State in v19-v23 (preserved by fast_expf_avx2).
// ----------------------------------------------------------------------------
        .type sigmoid_mul_avx2, %function
sigmoid_mul_avx2:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0                         // dst
        mov     x20, x1                         // gate
        lsl     x21, x2, #2                     // n_bytes
        fmov    v19.4s, #1.0
        mov     x22, #0
1:
        cmp     x22, x21
        b.hs    2f
        add     x9, x20, x22
        ldp     q20, q21, [x9]                  // g
        add     x9, x19, x22
        ldp     q22, q23, [x9]                  // dst
        fabs    v0.4s, v20.4s
        fabs    v1.4s, v21.4s
        fneg    v0.4s, v0.4s                    // -|g|
        fneg    v1.4s, v1.4s
        bl      fast_expf_avx2                  // e
        cmlt    v2.4s, v20.4s, #0               // sign-bit mask of g
        cmlt    v3.4s, v21.4s, #0
        bsl     v2.16b, v0.16b, v19.16b         // num = mask ? e : 1.0
        bsl     v3.16b, v1.16b, v19.16b
        fadd    v0.4s, v0.4s, v19.4s            // 1 + e
        fadd    v1.4s, v1.4s, v19.4s
        fmul    v2.4s, v2.4s, v22.4s            // num * dst
        fmul    v3.4s, v3.4s, v23.4s
        fdiv    v2.4s, v2.4s, v0.4s
        fdiv    v3.4s, v3.4s, v1.4s
        add     x9, x19, x22
        stp     q2, q3, [x9]
        add     x22, x22, #32
        b       1b
2:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size sigmoid_mul_avx2, . - sigmoid_mul_avx2

// ----------------------------------------------------------------------------
// void scale_f32_avx2(float *x, uint64 n, float alpha)   x[i] = alpha * x[i]
// x0 = x, x1 = n (multiple of 8), s0 = alpha
// ----------------------------------------------------------------------------
        .type scale_f32_avx2, %function
scale_f32_avx2:
        dup     v0.4s, v0.s[0]
        lsl     x1, x1, #2
        mov     x9, #0
1:
        cmp     x9, x1
        b.hs    2f
        add     x10, x0, x9
        ldp     q1, q2, [x10]
        fmul    v1.4s, v0.4s, v1.4s
        fmul    v2.4s, v0.4s, v2.4s
        stp     q1, q2, [x10]
        add     x9, x9, #32
        b       1b
2:
        ret
        .size scale_f32_avx2, . - scale_f32_avx2

// ----------------------------------------------------------------------------
// void conv4_step_avx2(float *x, float *state, const float *w, uint64 n)
// x0 = x [n] (pre-conv in, conv out, no activation), x1 = state [3][n] (oldest
// row first), x2 = w [4][n] tap-major (tap 3 multiplies the current x),
// x3 = n (multiple of 8).
// y = ((h0*w0 + h1*w1) + h2*w2) + x*w3, every product and sum rounded on its
// own (x86 vmulps / vaddps); then state <- [h1, h2, x].
// ----------------------------------------------------------------------------
        .type conv4_step_avx2, %function
conv4_step_avx2:
        lsl     x9, x3, #2                      // row bytes
        add     x10, x1, x9                     // state row 1
        add     x11, x10, x9                    // state row 2
        add     x12, x2, x9                     // w row 1
        add     x13, x12, x9                    // w row 2
        add     x14, x13, x9                    // w row 3
        mov     x15, #0
1:
        cmp     x15, x9
        b.hs    2f
        add     x16, x1, x15
        ldp     q0, q1, [x16]                   // h0
        add     x17, x10, x15
        ldp     q2, q3, [x17]                   // h1
        add     x4, x11, x15
        ldp     q4, q5, [x4]                    // h2
        add     x5, x0, x15
        ldp     q6, q7, [x5]                    // x
        add     x6, x2, x15
        ldp     q16, q17, [x6]
        fmul    v16.4s, v0.4s, v16.4s           // h0 * w0
        fmul    v17.4s, v1.4s, v17.4s
        add     x6, x12, x15
        ldp     q18, q19, [x6]
        fmul    v18.4s, v2.4s, v18.4s           // h1 * w1
        fmul    v19.4s, v3.4s, v19.4s
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v17.4s, v17.4s, v19.4s
        add     x6, x13, x15
        ldp     q18, q19, [x6]
        fmul    v18.4s, v4.4s, v18.4s           // h2 * w2
        fmul    v19.4s, v5.4s, v19.4s
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v17.4s, v17.4s, v19.4s
        add     x6, x14, x15
        ldp     q18, q19, [x6]
        fmul    v18.4s, v6.4s, v18.4s           // x * w3
        fmul    v19.4s, v7.4s, v19.4s
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v17.4s, v17.4s, v19.4s
        stp     q2, q3, [x16]                   // history: h1, h2, x
        stp     q4, q5, [x17]
        stp     q6, q7, [x4]
        stp     q16, q17, [x5]
        add     x15, x15, #32
        b       1b
2:
        ret
        .size conv4_step_avx2, . - conv4_step_avx2

// ----------------------------------------------------------------------------
// void deltanet_head_avx2(float *S, const float *q, const float *k, const float *v,
//                         float *o, float *delta, float dec, float beta)
// x0 = S [128 key][128 value] f32 row-major, x1 = q (l2-normed, scaled),
// x2 = k (l2-normed), x3 = v, x4 = o_out [128], x5 = scratch [128],
// s0 = exp(g), s1 = beta. One Gated DeltaNet step of one head (Dk = Dv = 128):
//   kv = S_old^T k ; delta = (v - dec*kv) * beta ; S' = dec*S + k (x) delta ;
//   o = S'^T q
// As x86: two passes per half of 64 value columns, 16 accumulators of 4 lanes
// (x86: 8 of 8). A column never mixes with another, and within a column the
// operations run over the key index in the same order with the same fusion
// (fmla = vfmadd231ps, fmul = vmulps), so the bytes are those of x86.
// Leaf; clobbers x9-x13, v0-v7, v16-v31.
// ----------------------------------------------------------------------------
.macro  DH_KV a, b, off                         // kv columns += k[i] * S[i][columns]
        ldp     q4, q5, [x10, #\off]
        fmla    v\a\().4s, v2.4s, v4.4s
        fmla    v\b\().4s, v2.4s, v5.4s
.endm
.macro  DH_DELTA a, b, off                      // delta = (v - dec*kv) * beta
        fmul    v\a\().4s, v\a\().4s, v0.4s
        fmul    v\b\().4s, v\b\().4s, v0.4s
        ldp     q4, q5, [x12, #\off]
        fsub    v4.4s, v4.4s, v\a\().4s
        fsub    v5.4s, v5.4s, v\b\().4s
        fmul    v4.4s, v4.4s, v1.4s
        fmul    v5.4s, v5.4s, v1.4s
        stp     q4, q5, [x13, #\off]
.endm
.macro  DH_UPD a, b, off                        // S' = dec*S + k[i]*delta ; o += q[i]*S'
        ldp     q4, q5, [x10, #\off]
        ldp     q6, q7, [x13, #\off]
        fmul    v4.4s, v4.4s, v0.4s
        fmul    v5.4s, v5.4s, v0.4s
        fmla    v4.4s, v2.4s, v6.4s
        fmla    v5.4s, v2.4s, v7.4s
        stp     q4, q5, [x10, #\off]
        fmla    v\a\().4s, v3.4s, v4.4s
        fmla    v\b\().4s, v3.4s, v5.4s
.endm
.macro  DH_ZERO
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
        movi    v26.2d, #0
        movi    v27.2d, #0
        movi    v28.2d, #0
        movi    v29.2d, #0
        movi    v30.2d, #0
        movi    v31.2d, #0
.endm
.macro  DH_ALL m
        \m      16, 17, 0
        \m      18, 19, 32
        \m      20, 21, 64
        \m      22, 23, 96
        \m      24, 25, 128
        \m      26, 27, 160
        \m      28, 29, 192
        \m      30, 31, 224
.endm

        .type deltanet_head_avx2, %function
deltanet_head_avx2:
        dup     v0.4s, v0.s[0]                  // dec
        dup     v1.4s, v1.s[0]                  // beta
        mov     x9, #0                          // column-half byte offset (0, 256)
1:
        DH_ZERO
        add     x10, x0, x9                     // S row 0, this half
        mov     x11, #0                         // key index i
2:
        add     x12, x2, x11, lsl #2
        ld1r    {v2.4s}, [x12]                  // k[i]
        DH_ALL  DH_KV
        add     x10, x10, #512
        add     x11, x11, #1
        cmp     x11, #128
        b.lo    2b
        add     x12, x3, x9                     // v, this half
        add     x13, x5, x9                     // delta, this half
        DH_ALL  DH_DELTA
        DH_ZERO
        add     x10, x0, x9
        mov     x11, #0
3:
        add     x12, x2, x11, lsl #2
        ld1r    {v2.4s}, [x12]                  // k[i]
        add     x12, x1, x11, lsl #2
        ld1r    {v3.4s}, [x12]                  // q[i]
        DH_ALL  DH_UPD
        add     x10, x10, #512
        add     x11, x11, #1
        cmp     x11, #128
        b.lo    3b
        add     x12, x4, x9                     // o, this half
        stp     q16, q17, [x12]
        stp     q18, q19, [x12, #32]
        stp     q20, q21, [x12, #64]
        stp     q22, q23, [x12, #96]
        stp     q24, q25, [x12, #128]
        stp     q26, q27, [x12, #160]
        stp     q28, q29, [x12, #192]
        stp     q30, q31, [x12, #224]
        add     x9, x9, #256
        cmp     x9, #512
        b.lo    1b
        ret
        .size deltanet_head_avx2, . - deltanet_head_avx2

// ----------------------------------------------------------------------------
// void ssm_scan_head(float *S, const float *x, const float *B, const float *C,
//                    float *y, uint64 P, uint64 N, float dA, float dt, float D)
// One Mamba-2 step of one head. x0 = S [N][P] f32 (state index major), x1 = x
// [P], x2 = B [N], x3 = C [N], x4 = y_out [P], x5 = P (a multiple of 16),
// x6 = N, s0 = dA, s1 = dt (softplus), s2 = D. Per channel p, alone:
//   xdt = x[p] * dt
//   for n in 0..N-1: s = S[n][p] * dA; s = fma(xdt, B[n], s); S[n][p] = s;
//                    acc = fma(s, C[n], acc)            (acc from +0)
//   y[p] = acc + x[p] * D
// A channel never mixes with another, so the bytes do not depend on the
// vector width (x86: the same operations, 8 lanes). Leaf; clobbers x9-x15,
// v0-v7, v16-v31.
// ----------------------------------------------------------------------------
        .type ssm_scan_head, %function
ssm_scan_head:
        dup     v28.4s, v0.s[0]                 // dA
        dup     v29.4s, v1.s[0]                 // dt
        dup     v30.4s, v2.s[0]                 // D
        lsl     x9, x5, #2                      // row bytes
        mov     x10, #0                         // channel byte offset
1:
        cmp     x10, x9
        b.hs    4f
        add     x11, x1, x10
        ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x11]
        fmul    v20.4s, v16.4s, v29.4s          // xdt
        fmul    v21.4s, v17.4s, v29.4s
        fmul    v22.4s, v18.4s, v29.4s
        fmul    v23.4s, v19.4s, v29.4s
        movi    v24.2d, #0
        movi    v25.2d, #0
        movi    v26.2d, #0
        movi    v27.2d, #0
        add     x12, x0, x10
        mov     x13, x2
        mov     x14, x3
        mov     x15, x6
2:
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x12]
        ld1r    {v1.4s}, [x13], #4              // B[n]
        ld1r    {v2.4s}, [x14], #4              // C[n]
        fmul    v4.4s, v4.4s, v28.4s
        fmul    v5.4s, v5.4s, v28.4s
        fmul    v6.4s, v6.4s, v28.4s
        fmul    v7.4s, v7.4s, v28.4s
        fmla    v4.4s, v20.4s, v1.4s
        fmla    v5.4s, v21.4s, v1.4s
        fmla    v6.4s, v22.4s, v1.4s
        fmla    v7.4s, v23.4s, v1.4s
        st1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x12]
        fmla    v24.4s, v4.4s, v2.4s
        fmla    v25.4s, v5.4s, v2.4s
        fmla    v26.4s, v6.4s, v2.4s
        fmla    v27.4s, v7.4s, v2.4s
        add     x12, x12, x9
        subs    x15, x15, #1
        b.ne    2b
        fmul    v16.4s, v16.4s, v30.4s          // x * D
        fmul    v17.4s, v17.4s, v30.4s
        fmul    v18.4s, v18.4s, v30.4s
        fmul    v19.4s, v19.4s, v30.4s
        fadd    v24.4s, v24.4s, v16.4s
        fadd    v25.4s, v25.4s, v17.4s
        fadd    v26.4s, v26.4s, v18.4s
        fadd    v27.4s, v27.4s, v19.4s
        add     x11, x4, x10
        st1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x11]
        add     x10, x10, #64
        b       1b
4:
        ret
        .size ssm_scan_head, . - ssm_scan_head

// ----------------------------------------------------------------------------
// void relu2_f32(float *x, uint64 n): x[i] = max(x[i], 0)^2 in place (Nemotron-H's
// FFN: relu, then the square; one multiply per element, any width gives the same
// bytes). n a multiple of 16. Leaf; clobbers x0, x1, v0-v4.
// ----------------------------------------------------------------------------
        .type relu2_f32, %function
relu2_f32:
        movi    v4.2d, #0
1:
        cbz     x1, 2f
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0]
        fmax    v0.4s, v0.4s, v4.4s
        fmax    v1.4s, v1.4s, v4.4s
        fmax    v2.4s, v2.4s, v4.4s
        fmax    v3.4s, v3.4s, v4.4s
        fmul    v0.4s, v0.4s, v0.4s
        fmul    v1.4s, v1.4s, v1.4s
        fmul    v2.4s, v2.4s, v2.4s
        fmul    v3.4s, v3.4s, v3.4s
        st1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
        sub     x1, x1, #16
        b       1b
2:
        ret
        .size relu2_f32, . - relu2_f32

// ----------------------------------------------------------------------------
        .type vec_add_avx2, %function
vec_add_avx2:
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
        ldp     q16, q17, [x11]
        ldp     q18, q19, [x11, #32]
        ldp     q20, q21, [x11, #64]
        ldp     q22, q23, [x11, #96]
        fadd    v0.4s, v0.4s, v16.4s
        fadd    v1.4s, v1.4s, v17.4s
        fadd    v2.4s, v2.4s, v18.4s
        fadd    v3.4s, v3.4s, v19.4s
        fadd    v4.4s, v4.4s, v20.4s
        fadd    v5.4s, v5.4s, v21.4s
        fadd    v6.4s, v6.4s, v22.4s
        fadd    v7.4s, v7.4s, v23.4s
        stp     q0, q1, [x10]
        stp     q2, q3, [x10, #32]
        stp     q4, q5, [x10, #64]
        stp     q6, q7, [x10, #96]
        add     x9, x9, #128
        b       1b
2:
        ret
        .size vec_add_avx2, . - vec_add_avx2

// ----------------------------------------------------------------------------
// uint64 argmax_f32(const float *x, uint64 n)
// x0 = x, x1 = n -> x0 = index of maximum float (first index on tie)
// 8-wide scan (strict >, vcmpps GT_OS) + ordered lane reduction, exactly as x86,
// including NaN handling (NaN never wins a compare; ties on +0/-0 by index).
// ----------------------------------------------------------------------------
        .type argmax_f32, %function
argmax_f32:
        cmp     x1, #8
        b.lo    5f

        sub     sp, sp, #64                     // 32B vals + 32B idxs
        ldp     q0, q1, [x0]                    // best_vals = x[0..7]
        adrp    x9, .Lf
        add     x9, x9, :lo12:.Lf
        ldp     q2, q3, [x9]                    // best_idxs = [0..7]
        movi    v4.4s, #8                       // step
        add     v5.4s, v2.4s, v4.4s             // cur_idxs = [8..15]
        add     v6.4s, v3.4s, v4.4s
        mov     x10, #8                         // i
        and     x11, x1, #~7                    // n8
1:
        cmp     x10, x11
        b.hs    2f
        add     x12, x0, x10, lsl #2
        ldp     q16, q17, [x12]
        fcmgt   v18.4s, v16.4s, v0.4s           // strict > preserves first index
        fcmgt   v19.4s, v17.4s, v1.4s
        bit     v0.16b, v16.16b, v18.16b
        bit     v1.16b, v17.16b, v19.16b
        bit     v2.16b, v5.16b, v18.16b
        bit     v3.16b, v6.16b, v19.16b
        add     v5.4s, v5.4s, v4.4s
        add     v6.4s, v6.4s, v4.4s
        add     x10, x10, #8
        b       1b
2:
        stp     q0, q1, [sp]
        stp     q2, q3, [sp, #32]
        ldr     s0, [sp]                        // best_val
        ldr     w9, [sp, #32]                   // best_idx (zero-extended)
        mov     x12, #1
3:
        cmp     x12, #8
        b.hs    4f
        ldr     s1, [sp, x12, lsl #2]
        add     x13, sp, #32
        ldr     w13, [x13, x12, lsl #2]
        fcmp    s1, s0
        b.gt    31f                             // x86 ja
        b.lt    32f                             // x86 jb (less or unordered)
        cmp     x13, x9                         // tie: keep smaller index
        b.hs    32f
31:
        fmov    s0, s1
        mov     x9, x13
32:
        add     x12, x12, #1
        b       3b
4:
        add     sp, sp, #64
        b       6f

5:
        mov     x9, #0                          // best_idx = 0
        ldr     s0, [x0]                        // best_val = x[0]
        mov     x10, #1
6:
        cmp     x10, x1
        b.hs    8f
        ldr     s1, [x0, x10, lsl #2]
        fcmp    s1, s0
        b.le    7f                              // x86 jbe (incl. unordered)
        fmov    s0, s1
        mov     x9, x10
7:
        add     x10, x10, #1
        b       6b
8:
        mov     x0, x9
        ret
        .size argmax_f32, . - argmax_f32

// ----------------------------------------------------------------------------
// uint64 sample_top_p(float *logits, float *probs, uint64 vocab,
//                     float temp, float topp, uint64 *rng_state)
// x0 = logits, x1 = probs, x2 = vocab, s0 = temp, s1 = topp, x3 = &rng
// Scales logits by 1/temp into probs, runs softmax_avx2, then samples with
// xorshift64* either from the full CDF (1 - topp <= 1e-5) or from the
// min-p-filtered CDF (keep p >= max_p * 1.0 * (1 - topp)). Returns token ID.
// ----------------------------------------------------------------------------
        .type sample_top_p, %function
sample_top_p:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     d8, [sp, #-16]!                 // keep sp 16B aligned
        mov     x19, x0                         // logits
        mov     x20, x1                         // probs
        mov     x21, x2                         // vocab
        mov     x22, x3                         // &rng_state
        fmov    s8, s1                          // topp

        fmov    s2, #1.0
        fdiv    s2, s2, s0                      // inv_temp
        mov     x9, #0
1:
        add     x10, x9, #8
        cmp     x10, x21
        b.hi    2f
        add     x10, x19, x9, lsl #2
        ldp     q3, q4, [x10]
        fmul    v3.4s, v3.4s, v2.s[0]
        fmul    v4.4s, v4.4s, v2.s[0]
        add     x10, x20, x9, lsl #2
        stp     q3, q4, [x10]
        add     x9, x9, #8
        b       1b
2:
        cmp     x9, x21
        b.hs    3f
        ldr     s3, [x19, x9, lsl #2]
        fmul    s3, s3, s2
        str     s3, [x20, x9, lsl #2]
        add     x9, x9, #1
        b       2b
3:
        mov     x0, x20
        mov     x1, x21
        bl      softmax_avx2

        // xorshift64* -> uniform u in [0, 1)
        ldr     x9, [x22]
        eor     x9, x9, x9, lsr #12
        eor     x9, x9, x9, lsl #25
        eor     x9, x9, x9, lsr #27
        str     x9, [x22]
        movz    x10, #0xDD1D
        movk    x10, #0x4F6C, lsl #16
        movk    x10, #0xF491, lsl #32
        movk    x10, #0x2545, lsl #48           // 0x2545F4914F6CDD1D
        mul     x9, x9, x10
        lsr     x9, x9, #40                     // top 24 bits
        scvtf   s0, w9
        adrp    x11, .Lf
        add     x11, x11, :lo12:.Lf
        ldr     s1, [x11, #36]                  // 2^-24
        fmul    s0, s0, s1                      // u

        fmov    s5, #1.0
        fsub    s5, s5, s8                      // 1 - topp
        ldr     s1, [x11, #40]                  // 1e-5
        fcmp    s5, s1
        b.le    20f                             // x86 jbe (incl. unordered) -> full CDF

        // max prob (vmaxss chain)
        ldr     s3, [x20]
        mov     x9, #1
10:
        cmp     x9, x21
        b.hs    11f
        ldr     s1, [x20, x9, lsl #2]
        fcmp    s3, s1
        fcsel   s3, s3, s1, gt
        add     x9, x9, #1
        b       10b
11:
        ldr     s1, [x11, #44]                  // f_min_p = 1.0
        fmul    s3, s3, s1
        fmul    s3, s3, s5                      // threshold
        movi    d6, #0
        mov     x9, #0
12:
        cmp     x9, x21
        b.hs    14f
        ldr     s7, [x20, x9, lsl #2]
        fcmp    s7, s3
        b.lt    13f                             // x86 jb
        fadd    s6, s6, s7
13:
        add     x9, x9, #1
        b       12b
14:
        fmul    s0, s0, s6                      // target = u * kept_sum
        movi    d6, #0
        mov     x0, #0
        mov     x10, #0                         // last valid index
15:
        cmp     x0, x21
        b.hs    17f
        ldr     s7, [x20, x0, lsl #2]
        fcmp    s7, s3
        b.lt    16f
        mov     x10, x0
        fadd    s6, s6, s7
        fcmp    s6, s0
        b.ge    30f                             // x86 jae (ordered >=)
16:
        add     x0, x0, #1
        b       15b
17:
        mov     x0, x10
        b       30f

20:     // full CDF
        movi    d6, #0
        mov     x0, #0
21:
        cmp     x0, x21
        b.hs    22f
        ldr     s7, [x20, x0, lsl #2]
        fadd    s6, s6, s7
        fcmp    s6, s0
        b.ge    30f
        add     x0, x0, #1
        b       21b
22:
        sub     x0, x21, #1
30:
        ldr     d8, [sp], #16
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size sample_top_p, . - sample_top_p

// ============================================================================
// Constants: exact bit patterns copied from the x86 object (shared/math.asm).
// ============================================================================
        .section .rodata
        .balign 16
.Lexpc:
        .word   0xC2AEAC50              // +0  f_exp_lo  = -87.3365447504
        .word   0x42B0C0A5              // +4  f_exp_hi  =  88.3762626647949
        .word   0x3FB8AA3B              // +8  f_log2e
        .word   0x3F318000              // +12 f_ln2_hi
        .word   0xB95E8083              // +16 f_ln2_lo
        .word   0x3AB60B61              // +20 f_exp_c6
        .word   0x3C088889              // +24 f_exp_c5
        .word   0x3D2AAAAB              // +28 f_exp_c4
        .word   0x3E2AAAAB              // +32 f_exp_c3
        .word   0x3F000000              // +36 f_exp_c2
        .word   0x3F800000              // +40 f_one
        .word   0x0000007F              // +44 i_127

        .balign 16
.Lf:
        .word   0, 1, 2, 3, 4, 5, 6, 7  // +0  i_iota8
        .word   0x00000008              // +32 i_eight
        .word   0x33800000              // +36 f_inv_2p24
        .word   0x3727C5AC              // +40 f_tiny = 1e-5
        .word   0x3F800000              // +44 f_min_p = 1.0

        .balign 16
.Ld:
        .quad   0x3FF0000000000000      // +0   d_one
        .quad   0x3FE0000000000000      // +8   d_half
        .quad   0x3FF6A09E667F3BCD      // +16  d_sqrt2
        .quad   0x3FE62E42FEFA39EF      // +24  d_ln2_full
        .quad   0x3FF71547652B82FE      // +32  d_log2e
        .quad   0x3FE62E42FEFA39EF      // +40  d_ln2_hi
        .quad   0x0000000000000000      // +48  d_ln2_lo
        .quad   0x3FE45F306DC9C883      // +56  d_inv_pio2
        .quad   0x3FF921FB54400000      // +64  d_pio2_hi
        .quad   0x3DD0B4611A626331      // +72  d_pio2_lo
        .quad   0xBFC5555555555555      // +80  d_sin_s1
        .quad   0x3F81111111111111      // +88  d_sin_s2
        .quad   0xBF2A01A01A01A01A      // +96  d_sin_s3
        .quad   0x3EC71DE3A556C736      // +104 d_sin_s4
        .quad   0xBE5AE64567F542DC      // +112 d_sin_s5
        .quad   0xBFE0000000000000      // +120 d_cos_c1
        .quad   0x3FA5555555555555      // +128 d_cos_c2
        .quad   0xBF56C16C16C16C17      // +136 d_cos_c3
        .quad   0x3EFA01A01A01A01A      // +144 d_cos_c4
        .quad   0xBE927E4FB7789F71      // +152 d_cos_c5
        .quad   0x3FD5555555555555      // +160 d_inv3
        .quad   0x3FC999999999999A      // +168 d_inv5
        .quad   0x3FC2492492492492      // +176 d_inv7
        .quad   0x3FBC71C71C71C71C      // +184 d_inv9
        .quad   0x3FB745D1745D1746      // +192 d_inv11
        .quad   0x3FB3B13B13B13B14      // +200 d_inv13
        .quad   0x3FC5555555555555      // +208 d_e3
        .quad   0x3FA5555555555555      // +216 d_e4
        .quad   0x3F81111111111111      // +224 d_e5
        .quad   0x3F56C16C16C16C17      // +232 d_e6
        .quad   0x3F2A01A01A01A01A      // +240 d_e7
        .quad   0x3EFA01A01A01A01A      // +248 d_e8
        .quad   0x3EC71DE3A556C736      // +256 d_e9
        .quad   0x3E927E4FB7789F71      // +264 d_e10

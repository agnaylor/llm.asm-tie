// ============================================================================
// gemma.inc -- Gemma 4 dense text models (GGUF gemma4: Gemma 4 12B, 31B) in
// the ARM engine; included by transformer.s. The x86 engine's
// shared/gemma.inc, operation for operation (exact mode is the same bytes):
// llama.cpp's gemma4 graph with sliding-window layers of the header's shape
// and global layers of g_gm_hdg-wide heads, g_gm_kvg KV heads, their own RoPE
// table (base g_gm_thetag, rope_freqs.weight as frequency divisors). g_ctx's
// shape fields are set per layer and put back; the KV cache has the header's
// per-layer place, which a global layer's rows fit (gguf.s gg_parse checks
// it). One token at a time, one sequence; attention items are single heads.
// Layer table (LT_*): slots 0 attn_norm, 1 ffn_norm, 2 q | k | v, 3 attn_output,
// 4 ffn_gate | ffn_up, 5 ffn_down, 6 attn_q_norm, 7 attn_k_norm,
// 9 post_attention_norm, 10 post_ffw_norm, 11 layer_output_scale; LT_GM_FL.
// ============================================================================
        .global g_gm_on, g_gm_hdg, g_gm_kvg, g_gm_win, g_gm_softcap
        .global g_gm_thetag, g_gm_ropeff, g_gm_emb, g_gm_embq4, g_gm_ready
        .global g_gm_s, g_gm_plemb, g_gm_plprj, g_gm_plnrm, g_gm_plwt
        .equ    GM_MAX_KX, 16                   // experts per token at most (gguf.s GM_MAX_K)

        .text
// gm_scale(x0 x, x1 n, w2 f32 bits): x[i] *= that, n a multiple of 8.
// gm_emb(w0 token, x1 out): the token's embedding row as float32, from Q8_0
// rows (dequant_row_q8_0) or Q4_K rows (gm_dq4k_row). x19 = g_ctx.
        .type gm_emb, %function
gm_emb:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x1, [sp, #16]
        mov     w1, w0
        ldr     x2, [x19, #CTX_DIM]
        ADDR    x9, g_gm_embq4
        ldr     w3, [x9]
        cbnz    w3, 1f
        ldr     w10, [x19, #CTX_SCALE_SHIFT]
        lsr     x4, x2, x10
        add     x4, x4, x2                      // Q8_0 row: dim + dim >> shift
        b       2f
1:
        lsr     x4, x2, #1
        add     x4, x4, x2, lsr #4              // Q4_K row: dim / 2 + dim / 16
2:
        ldr     x0, [x19, #CTX_EMB_PTR]
        bl      emb_row
        ldr     x1, [sp, #16]
        ldr     x2, [x19, #CTX_DIM]
        ADDR    x9, g_gm_embq4
        ldr     w9, [x9]
        ldp     x29, x30, [sp], #32
        cbnz    w9, gm_dq4k_row
        b       dequant_row_q8_0

// gm_dq4k_row(x0 row, x1 out, x2 K): a Q4_K row in the engine's layout
// (gguf.s gg_q4k_rows: the codes, then 16 header bytes per super-block) as
// float32, llama.cpp's dequantize_row_q4_K: (d * sc) * q - dmin * m, each
// operation rounded on its own (shared/gemma.inc: the same operations).
// Leaf; clobbers x0-x2, x9-x17, v0-v2, v6, v7.
        .type gm_dq4k_row, %function
gm_dq4k_row:
        add     x9, x0, x2, lsr #1              // headers
        lsr     x10, x2, #8                     // super-blocks
        cbz     x10, 9f
1:
        ldr     h6, [x9]
        fcvt    s6, h6                          // d
        ldr     h7, [x9, #2]
        fcvt    s7, h7                          // dmin
        ldr     w11, [x9, #12]                  // high bits: scale j at 2j, min j at 16 + 2j
        mov     x12, #0                         // j
2:
        add     x13, x9, x12
        ldrb    w14, [x13, #4]
        and     w15, w14, #15
        lsr     w14, w14, #4
        lsl     w16, w12, #1
        lsr     w17, w11, w16
        and     w13, w17, #3
        orr     w15, w15, w13, lsl #4           // sc
        lsr     w17, w17, #16
        and     w17, w17, #3
        orr     w14, w14, w17, lsl #4           // m
        ucvtf   s0, w15
        fmul    s0, s6, s0                      // d * sc
        ucvtf   s1, w14
        fmul    s1, s7, s1                      // dmin * m
        lsr     x13, x12, #1
        add     x13, x0, x13, lsl #5            // 32 code bytes: low nibbles j even, high j odd
        and     w16, w12, #1
        lsl     w16, w16, #2
        mov     x17, #0
3:
        ldrb    w15, [x13, x17]
        lsr     w15, w15, w16
        and     w15, w15, #15
        ucvtf   s2, w15
        fmul    s2, s0, s2
        fsub    s2, s2, s1
        str     s2, [x1], #4
        add     x17, x17, #1
        cmp     x17, #32
        b.lo    3b
        add     x12, x12, #1
        cmp     x12, #8
        b.lo    2b
        add     x0, x0, #128
        add     x9, x9, #16
        subs    x10, x10, #1
        b.ne    1b
9:
        ret

        .type gm_scale, %function
gm_scale:
        dup     v1.4s, w2
1:
        cbz     x1, 2f
        ldp     q2, q3, [x0]
        fmul    v2.4s, v2.4s, v1.4s
        fmul    v3.4s, v3.4s, v1.4s
        stp     q2, q3, [x0], #32
        sub     x1, x1, #8
        b       1b
2:
        ret
        .size gm_scale, . - gm_scale

// gm_gelu_mul(x0 gate, x1 up, x2 n): gate[i] = gelu_tanh(gate[i]) * up[i], n a
// multiple of 8: x2 = x x; t = x2 k2; t = t + k1; u = x t; e = expf(-|u|);
// g = (x (u < 0 ? e : 1)) / (1 + e) * up, as x86 gm_gelu_mul (no fused
// multiply-add). State in v16-v23 (fast_expf_avx2 keeps v8-v23).
        .type gm_gelu_mul, %function
gm_gelu_mul:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        lsl     x21, x2, #2
        fmov    v19.4s, #1.0
        ADDR    x9, gm_kc
        ld1r    {v17.4s}, [x9], #4              // k1
        ld1r    {v18.4s}, [x9]                  // k2
        mov     x22, #0
1:
        cmp     x22, x21
        b.hs    2f
        add     x9, x19, x22
        ldp     q20, q21, [x9]                  // x
        fmul    v22.4s, v20.4s, v20.4s          // x2
        fmul    v23.4s, v21.4s, v21.4s
        fmul    v22.4s, v22.4s, v18.4s          // x2 k2
        fmul    v23.4s, v23.4s, v18.4s
        fadd    v22.4s, v22.4s, v17.4s          // + k1
        fadd    v23.4s, v23.4s, v17.4s
        fmul    v22.4s, v22.4s, v20.4s          // u = t x
        fmul    v23.4s, v23.4s, v21.4s
        fabs    v0.4s, v22.4s
        fabs    v1.4s, v23.4s
        fneg    v0.4s, v0.4s                    // -|u|
        fneg    v1.4s, v1.4s
        bl      fast_expf_avx2                  // e
        cmlt    v2.4s, v22.4s, #0               // sign of u
        cmlt    v3.4s, v23.4s, #0
        bsl     v2.16b, v0.16b, v19.16b         // u < 0 ? e : 1
        bsl     v3.16b, v1.16b, v19.16b
        fadd    v0.4s, v0.4s, v19.4s            // 1 + e
        fadd    v1.4s, v1.4s, v19.4s
        fmul    v2.4s, v2.4s, v20.4s            // num * x
        fmul    v3.4s, v3.4s, v21.4s
        fdiv    v2.4s, v2.4s, v0.4s
        fdiv    v3.4s, v3.4s, v1.4s
        add     x9, x20, x22
        ldp     q4, q5, [x9]
        fmul    v2.4s, v2.4s, v4.4s             // * up
        fmul    v3.4s, v3.4s, v5.4s
        add     x9, x19, x22
        stp     q2, q3, [x9]
        add     x22, x22, #32
        b       1b
2:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size gm_gelu_mul, . - gm_gelu_mul

// gm_softcap(x0 z, x1 n): z[i] = c tanh(z[i] / c), c = g_gm_softcap: v = z *
// (1/c); e = expf(-(|v| + |v|)); t = (1 - e) / (1 + e) with v's sign; z = t c.
// As x86 gm_softcap; the last n mod 8 values through an 8-float copy.
        .type gm_softcap, %function
gm_softcap:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADDR    x9, g_gm_softcap
        ld1r    {v18.4s}, [x9]                  // c
        fmov    s0, #1.0
        ldr     s1, [x9]
        fdiv    s0, s0, s1
        dup     v17.4s, v0.s[0]                 // 1 / c
        fmov    v19.4s, #1.0
        mov     x19, x0
        mov     x20, x1
1:
        cmp     x20, #8
        b.lo    2f
        mov     x0, x19
        bl      3f
        add     x19, x19, #32
        sub     x20, x20, #8
        b       1b
2:
        cbz     x20, 9f
        add     x10, sp, #32                    // the rest, zeros after it
        stp     xzr, xzr, [x10]
        stp     xzr, xzr, [x10, #16]
        mov     x11, #0
4:
        ldr     w12, [x19, x11, lsl #2]
        str     w12, [x10, x11, lsl #2]
        add     x11, x11, #1
        cmp     x11, x20
        b.lo    4b
        mov     x0, x10
        bl      3f
        add     x10, sp, #32
        mov     x11, #0
5:
        ldr     w12, [x10, x11, lsl #2]
        str     w12, [x19, x11, lsl #2]
        add     x11, x11, #1
        cmp     x11, x20
        b.lo    5b
9:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
3:                                              // the 8 floats at x0, in place
        stp     x29, x30, [sp, #-32]!
        str     x0, [sp, #16]
        ldp     q20, q21, [x0]
        fmul    v20.4s, v20.4s, v17.4s          // v = z / c
        fmul    v21.4s, v21.4s, v17.4s
        fabs    v0.4s, v20.4s
        fabs    v1.4s, v21.4s
        fadd    v0.4s, v0.4s, v0.4s             // 2 |v|
        fadd    v1.4s, v1.4s, v1.4s
        fneg    v0.4s, v0.4s
        fneg    v1.4s, v1.4s
        bl      fast_expf_avx2                  // e
        fsub    v2.4s, v19.4s, v0.4s            // 1 - e
        fsub    v3.4s, v19.4s, v1.4s
        fadd    v0.4s, v19.4s, v0.4s            // 1 + e
        fadd    v1.4s, v19.4s, v1.4s
        fdiv    v2.4s, v2.4s, v0.4s             // tanh |v|
        fdiv    v3.4s, v3.4s, v1.4s
        movi    v4.4s, #0x80, lsl #24           // v's sign
        and     v5.16b, v20.16b, v4.16b
        and     v4.16b, v21.16b, v4.16b
        orr     v2.16b, v2.16b, v5.16b
        orr     v3.16b, v3.16b, v4.16b
        fmul    v2.4s, v2.4s, v18.4s            // * c
        fmul    v3.4s, v3.4s, v18.4s
        ldr     x0, [sp, #16]
        stp     q2, q3, [x0]
        ldp     x29, x30, [sp], #32
        ret
        .size gm_softcap, . - gm_softcap

// gm_vmul(x0 x, x1 w, x2 n): x[i] *= w[i], n a multiple of 8. Leaf.
        .type gm_vmul, %function
gm_vmul:
        cbz     x2, 2f
1:
        ldp     q0, q1, [x0]
        ldp     q2, q3, [x1], #32
        fmul    v0.4s, v0.4s, v2.4s
        fmul    v1.4s, v1.4s, v3.4s
        stp     q0, q1, [x0], #32
        subs    x2, x2, #8
        b.hi    1b
2:
        ret
        .size gm_vmul, . - gm_vmul

// gm_kvrows -> x9 = the larger of a sliding and a global layer's KV rows
// (g_ctx's header shape: x19 = g_ctx). Clobbers x9-x11.
        .type gm_kvrows, %function
gm_kvrows:
        ldr     x9, [x19, #CTX_N_KV_HEADS]
        ldr     x10, [x19, #CTX_HEAD_DIM]
        mul     x9, x9, x10
        ADDR    x10, g_gm_hdg
        ldp     x10, x11, [x10]                 // g_gm_hdg, g_gm_kvg
        mul     x10, x10, x11
        cmp     x10, x9
        csel    x9, x10, x9, hi
        ret
        .size gm_kvrows, . - gm_kvrows

// ----------------------------------------------------------------------------
// gm_ple_fin(x0 pin, x1 tmp, w2 token): the layers' per-layer inputs of a
// token (E2B, E4B), from pin = per_layer_model_proj x (layers * ple floats):
// per layer pin_l = rmsnorm(pin_l, eps / (1 / sqrtf(dim))^2) * (proj_norm /
// sqrtf(2)); then pin += row * (sqrtf(ple) / sqrtf(2)), the token's row of
// per_layer_token_embd dequantized into tmp (x86 gm_ple_fin). x19 = g_ctx.
// Thread-safe (chunk rows on the pool).
// ----------------------------------------------------------------------------
        .type gm_ple_fin, %function
gm_ple_fin:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        mov     x20, x0
        mov     x21, x1
        ldr     x22, [x19, #CTX_N_LAYERS]
        ADDR    x9, g_gm_ple
        ldr     x23, [x9]
        mul     x22, x22, x23                   // layers * ple
        add     x9, x22, x22, lsr #4            // a Q8_0 row: K + K / 16 bytes
        ADDR    x10, g_gm_plemb
        ldr     x10, [x10]
        mov     w2, w2
        madd    x0, x2, x9, x10
        mov     x1, x21
        mov     x2, x22
        bl      dequant_row_q8_0
        mov     x0, x21
        mov     x1, x22
        ADDR    x9, gm_ptsc
        ldr     w2, [x9]
        bl      gm_scale
        mov     x9, #0
        str     x9, [sp, #48]
1:
        ldr     x9, [sp, #48]
        cmp     x9, x22
        b.hs    2f
        add     x0, x20, x9, lsl #2
        mov     x1, x0
        ADDR    x2, gm_plw
        ldr     x2, [x2]
        mov     x3, x23
        ADDR    x10, gm_peps
        ldr     s0, [x10]
        bl      rmsnorm_avx2
        ldr     x9, [sp, #48]
        add     x9, x9, x23
        str     x9, [sp, #48]
        b       1b
2:
        mov     x0, x20
        mov     x1, x21
        mov     x2, x22
        bl      vec_add_avx2
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x29, x30, [sp], #64
        ret
        .size gm_ple_fin, . - gm_ple_fin

// ----------------------------------------------------------------------------
// gm_ple_layer(x0 x, x1 pin_l, x2 xb, x3 layer-table entry): x += rmsnorm(
// W_proj (gelu(W_gate x) * pin_l), post_norm), one token (gemma_forward);
// gm_pg the gate. x19 = g_ctx.
// ----------------------------------------------------------------------------
        .type gm_ple_layer, %function
gm_ple_layer:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        ADDR    x24, g_gm_ple
        ldr     x24, [x24]
        ADDR    x25, gm_pg
        ldr     x25, [x25]
        ldrb    w0, [x23, #LT_GM_WT_PG]
        bl      matmul_set_wq4
        ldr     x0, [x23, #LT_GM_PG]
        mov     x1, x20
        mov     x2, x25
        mov     x3, x24
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        mov     x0, x25
        mov     x1, x21
        mov     x2, x24
        bl      gm_gelu_mul
        ldrb    w0, [x23, #LT_GM_WT_PP]
        bl      matmul_set_wq4
        ldr     x0, [x23, #LT_GM_PP]
        mov     x1, x25
        mov     x2, x22
        ldr     x3, [x19, #CTX_DIM]
        mov     x4, x24
        bl      tp_matmul_q8_0
        mov     w0, #0
        bl      matmul_set_wq4
        mov     x0, x22
        mov     x1, x22
        ldr     x2, [x23, #LT_GM_PN]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        mov     x0, x20
        mov     x1, x22
        ldr     x2, [x19, #CTX_DIM]
        bl      vec_add_avx2
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
        .size gm_ple_layer, . - gm_ple_layer

// ----------------------------------------------------------------------------
// gm_route(x0 logits, x1 sel, x2 w, x3 lv): the experts a token takes
// (26B-A4B), x86 gm_route: the g_gm_nk largest logits (larger first; an equal
// logit keeps the lower id; NaN as -inf, -0 as +0) into sel (u32) / lv, their
// weights w_j = e_j / S, e_j = (float)exp_f64(l_j - l_max), S their float sum
// in rank order, into w. Thread-safe.
// ----------------------------------------------------------------------------
        .type gm_route, %function
gm_route:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x12, x3                         // lv
        mov     x13, x1                         // sel
        mov     x22, x2                         // w
        mov     x21, x3
        ADDR    x9, g_gm_ne
        ldp     x14, x15, [x9]                  // experts, per token
        mov     x16, #0                         // e
        mov     x17, #0                         // entries
        movi    v3.2s, #0
        mov     w9, #0xFF800000
        fmov    s4, w9                          // -inf
1:
        cmp     x16, x14
        b.hs    6f
        ldr     s0, [x0, x16, lsl #2]
        fcmp    s0, s0
        fcsel   s0, s4, s0, vs                  // NaN -> -inf
        fadd    s0, s0, s3                      // -0 -> +0
        cmp     x17, x15
        b.lo    2f
        sub     x9, x15, #1
        ldr     s1, [x12, x9, lsl #2]
        fcmp    s0, s1
        b.ls    5f                              // not above the last: out
        mov     x11, x9                         // full: the last one drops out
        b       3f
2:
        mov     x11, x17
        add     x17, x17, #1
3:
        cbz     x11, 4f
        sub     x9, x11, #1
        ldr     s1, [x12, x9, lsl #2]
        fcmp    s1, s0
        b.ge    4f                              // stays ahead (larger, or equal with a lower id)
        str     s1, [x12, x11, lsl #2]
        ldr     w10, [x13, x9, lsl #2]
        str     w10, [x13, x11, lsl #2]
        mov     x11, x9
        b       3b
4:
        str     s0, [x12, x11, lsl #2]
        str     w16, [x13, x11, lsl #2]
5:
        add     x16, x16, #1
        b       1b
6:
        mov     x19, x15                        // weights: exp(l_j - l_max) in f64, as f32
        mov     x20, #0
        str     wzr, [sp, #48]                  // S (exp_f64 clobbers v0-v3, x9, x10)
7:
        ldr     s0, [x21, x20, lsl #2]
        ldr     s1, [x21]
        fsub    s0, s0, s1
        fcvt    d0, s0
        bl      exp_f64
        fcvt    s0, d0
        str     s0, [x22, x20, lsl #2]
        ldr     s5, [sp, #48]
        fadd    s5, s5, s0
        str     s5, [sp, #48]
        add     x20, x20, #1
        cmp     x20, x19
        b.lo    7b
        ldr     s5, [sp, #48]
        mov     x20, #0
8:
        ldr     s0, [x22, x20, lsl #2]
        fdiv    s0, s0, s5
        str     s0, [x22, x20, lsl #2]
        add     x20, x20, #1
        cmp     x20, x19
        b.lo    8b
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #64
        ret
        .size gm_route, . - gm_route

// ----------------------------------------------------------------------------
// gm_moe_rt(x0 layer-table entry, x1 x, x2 xr, x3 logits, x4 sel, x5 w, x6
// lv, x7 xe): a token's route (26B-A4B), x86 gm_moe_rt: xr = rmsnorm(x) *
// (1 / sqrtf(dim)) * ffn_gate_inp.scale; logits[e] = router[e] . xr
// (dot_f32_avx2); gm_route; xe = rmsnorm(x, pre_ffw_norm_2). x19 = g_ctx.
// Thread-safe.
// ----------------------------------------------------------------------------
        .type gm_moe_rt, %function
gm_moe_rt:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        stp     x26, x27, [sp, #64]
        str     x28, [sp, #80]
        mov     x27, x0
        mov     x26, x1
        mov     x24, x2
        mov     x23, x3
        stp     x4, x5, [sp, #88]
        mov     x28, x6
        mov     x22, x7
        ldr     x25, [x19, #CTX_DIM]
        mov     x0, x24
        mov     x1, x26
        ADDR    x2, gm_onesd
        ldr     x2, [x2]
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        mov     x0, x24
        mov     x1, x25
        ADDR    x9, gm_rdim
        ldr     w2, [x9]
        bl      gm_scale
        mov     x0, x24
        ldr     x1, [x27, #LT_GM_RS]
        mov     x2, x25
        bl      gm_vmul
        mov     x20, #0                         // e
        ldr     x21, [x27, #LT_MOE_ROUTER]
1:
        ADDR    x9, g_gm_ne
        ldr     x9, [x9]
        cmp     x20, x9
        b.hs    2f
        mul     x0, x20, x25
        add     x0, x21, x0, lsl #2
        mov     x1, x24
        mov     x2, x25
        bl      dot_f32_avx2
        str     s0, [x23, x20, lsl #2]
        add     x20, x20, #1
        b       1b
2:
        mov     x0, x23
        ldp     x1, x2, [sp, #88]
        mov     x3, x28
        bl      gm_route
        mov     x0, x22
        mov     x1, x26
        ldr     x2, [x27, #LT_GM_P2]
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x26, x27, [sp, #64]
        ldr     x28, [sp, #80]
        ldp     x29, x30, [sp], #112
        ret
        .size gm_moe_rt, . - gm_moe_rt

// ----------------------------------------------------------------------------
// gm_range(x0 kind, x3 i0, x4 i1): gm_moe's pool jobs (gqa_attn_range, packed
// argument 3). Kind 0: router logits of experts [i0, i1) (dot_f32_avx2 on
// gm_xr); kind 1: row blocks [i0, i1) of the k experts' gate | up rows: block
// b is rows 4 (b mod F/2) .. of [gate F | up F] of the expert of rank b /
// (F / 2) (matmul_q8_0_range on the quantized xe), into gm_hall + its rank's
// 2F floats. Thread-safe (items write their own outputs).
// ----------------------------------------------------------------------------
        .type gm_range, %function
gm_range:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x20, x3
        mov     x21, x4
        ADDR    x19, g_ctx
        cbnz    x0, 3f
1:
        cmp     x20, x21
        b.hs    9f
        ADDR    x9, gmj_rt
        ldr     x9, [x9]
        ldr     x2, [x19, #CTX_DIM]
        mul     x10, x20, x2
        add     x0, x9, x10, lsl #2
        ADDR    x1, gm_xr
        ldr     x1, [x1]
        bl      dot_f32_avx2
        ADDR    x9, gm_lg
        ldr     x9, [x9]
        str     s0, [x9, x20, lsl #2]
        add     x20, x20, #1
        b       1b
3:
        ADDR    x9, g_gm_nf
        ldr     x22, [x9]
        lsr     x23, x22, #1                    // blocks per expert
4:
        cmp     x20, x21
        b.hs    9f
        udiv    x9, x20, x23                    // rank
        msub    x10, x9, x23, x20               // block in the expert
        sub     x11, x21, x20                   // blocks left in the job
        sub     x12, x23, x10                   // ... in this expert
        cmp     x11, x12
        csel    x11, x11, x12, lo
        ADDR    x12, gm_sel
        ldr     w12, [x12, x9, lsl #2]          // e
        ADDR    x13, gmj_egu
        ldp     x13, x14, [x13]                 // gmj_egu, gmj_rsgu
        madd    x0, x12, x14, x13
        ADDR    x2, gm_hall
        ldr     x2, [x2]
        mul     x15, x9, x22
        add     x2, x2, x15, lsl #3             // gm_hall + rank * 2F
        mov     x1, #0
        ldr     x3, [x19, #CTX_DIM]
        lsl     x4, x10, #2
        add     x5, x10, x11
        lsl     x5, x5, #2
        add     x20, x20, x11
        bl      matmul_q8_0_range
        b       4b
9:
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size gm_range, . - gm_range

// ----------------------------------------------------------------------------
// gm_moe(x0 layer-table entry, x1 x): the experts of a 26B-A4B layer for one
// token (x86 gm_moe): router input xr = rmsnorm(x) * (1 / sqrtf(dim)) *
// ffn_gate_inp.scale; logits[e] = router[e] . xr (dot_f32_avx2); gm_route;
// xe = rmsnorm(x, pre_ffw_norm_2); per selected expert j (rank order): h =
// gelu(gate_e xe) * (up_e xe); y = (down_e h) * scale[e] * w_j; gm_mo = y_0 +
// y_1 + ... (rank order). x19 = g_ctx.
// ----------------------------------------------------------------------------
        .type gm_moe, %function
gm_moe:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        stp     x26, x27, [sp, #64]
        str     x28, [sp, #80]
        mov     x27, x0
        mov     x26, x1
        ldr     x25, [x19, #CTX_DIM]
        ADDR    x0, gm_xr                       // router input: rmsnorm(x) * (1 / sqrtf(dim))
        ldr     x0, [x0]                        // * ffn_gate_inp.scale
        mov     x1, x26
        ADDR    x2, gm_onesd
        ldr     x2, [x2]
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        ADDR    x0, gm_xr
        ldr     x0, [x0]
        mov     x1, x25
        ADDR    x9, gm_rdim
        ldr     w2, [x9]
        bl      gm_scale
        ADDR    x0, gm_xr
        ldr     x0, [x0]
        ldr     x1, [x27, #LT_GM_RS]
        mov     x2, x25
        bl      gm_vmul
        ldr     x9, [x27, #LT_MOE_ROUTER]       // the logits: a pool job over the experts
        ADDR    x10, gmj_rt
        str     x9, [x10]
        mov     x0, #0
        mov     x1, #0
        mov     x2, #3
        ADDR    x3, g_gm_ne
        ldr     x3, [x3]
        bl      tp_gqa_attn
        ADDR    x0, gm_lg
        ldr     x0, [x0]
        ADDR    x1, gm_sel
        ADDR    x2, gm_w
        ADDR    x3, gm_lv
        bl      gm_route
        ADDR    x0, gm_xe
        ldr     x0, [x0]
        mov     x1, x26
        ldr     x2, [x27, #LT_GM_P2]
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        // bytes of an expert's gate | up rows (2F of dim) and down rows (dim of F)
        ADDR    x9, g_gm_nf
        ldr     x24, [x9]                       // F
        ldrb    w10, [x27, #LT_MOE_WT_GU]
        cmp     w10, #2
        lsr     x11, x25, #1
        csel    x11, x11, x25, eq
        add     x11, x11, x25, lsr #4
        mul     x22, x11, x24
        lsl     x22, x22, #1
        ldrb    w10, [x27, #LT_MOE_WT_DOWN]
        cmp     w10, #2
        lsr     x11, x24, #1
        csel    x11, x11, x24, eq
        add     x11, x11, x24, lsr #4
        mul     x23, x11, x25
        // gate | up of the k experts: xe quantized once, one pool job (gm_range kind 1)
        ADDR    x0, gm_xe
        ldr     x0, [x0]
        mov     x1, x25
        bl      quantize_x_q8_0
        ldrb    w0, [x27, #LT_MOE_WT_GU]
        bl      matmul_set_wq4
        ldr     x9, [x27, #LT_MOE_GU]
        ADDR    x10, gmj_egu
        stp     x9, x22, [x10]                  // gmj_egu, gmj_rsgu
        mov     x0, #1
        mov     x1, #0
        mov     x2, #3
        ADDR    x3, g_gm_nk
        ldr     x3, [x3]
        mul     x3, x3, x24
        lsr     x3, x3, #1                      // k * 2F / 4 row blocks
        bl      tp_gqa_attn
        mov     x20, #0                         // j
3:
        ADDR    x9, g_gm_nk
        ldr     x9, [x9]
        cmp     x20, x9
        b.hs    6f
        ADDR    x9, gm_sel
        ldr     w21, [x9, x20, lsl #2]          // e
        ADDR    x0, gm_hall
        ldr     x0, [x0]
        mul     x9, x20, x24
        add     x0, x0, x9, lsl #3              // its gate | up
        mov     x28, x0
        add     x1, x0, x24, lsl #2
        mov     x2, x24
        bl      gm_gelu_mul
        ldrb    w0, [x27, #LT_MOE_WT_DOWN]
        bl      matmul_set_wq4
        mov     x1, x28                         // h
        ADDR    x9, gm_y
        ldr     x28, [x9]
        cbnz    x20, 4f
        ADDR    x9, gm_mo                       // the first expert's straight into the sum
        ldr     x28, [x9]
4:
        ldr     x0, [x27, #LT_MOE_DOWN]
        madd    x0, x21, x23, x0
        mov     x2, x28
        mov     x3, x25
        mov     x4, x24
        bl      tp_matmul_q8_0
        ldr     x9, [x27, #LT_GM_DS]
        ldr     w2, [x9, x21, lsl #2]
        mov     x0, x28
        mov     x1, x25
        bl      gm_scale
        ADDR    x9, gm_w
        ldr     w2, [x9, x20, lsl #2]
        mov     x0, x28
        mov     x1, x25
        bl      gm_scale
        cbz     x20, 5f
        ADDR    x0, gm_mo
        ldr     x0, [x0]
        mov     x1, x28
        mov     x2, x25
        bl      vec_add_avx2
5:
        add     x20, x20, #1
        b       3b
6:
        mov     w0, #0
        bl      matmul_set_wq4
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x26, x27, [sp, #64]
        ldr     x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret
        .size gm_moe, . - gm_moe

// gm_setup: once per model (g_gm_ready): the global layers' q | k | v,
// attention output and score / merge buffers, their RoPE inverse frequencies
// (base g_gm_thetag over g_gm_hdg dims, divided by rope_freqs.weight) and
// cos / sin; as x86 gm_setup. -> x0 = 0, or -1: no memory.
        .type gm_setup, %function
gm_setup:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x19, g_ctx
        ADDR    x20, g_gm_hdg
        ldr     x20, [x20]
        bl      gm_kvrows
        mov     x11, x9                         // KV rows (the larger kind)
        ldr     x9, [x19, #CTX_N_HEADS]
        mul     x10, x9, x20                    // q rows
        add     x12, x10, x11, lsl #1
        lsl     x12, x12, #2
        add     x12, x12, #4095
        and     x12, x12, #~4095                // q | k | v
        lsl     x13, x10, #2
        add     x13, x13, #4095
        and     x13, x13, #~4095                // attention
        ldr     x14, [x19, #CTX_MAX_SEQ]
        mul     x15, x14, x9
        lsl     x15, x15, #2                    // scores
        lsr     x14, x14, #ATT_CHUNK_SHIFT
        add     x14, x14, #1
        lsl     x16, x20, #2
        add     x16, x16, #64
        mul     x14, x14, x16
        mul     x14, x14, x9                    // merge slots
        add     x14, x14, x15
        add     x14, x14, #4095
        and     x14, x14, #~4095
        lsl     x15, x20, #3                    // inv_freq, cos, sin
        add     x15, x15, #4095
        and     x15, x15, #~4095
        ADDR    x16, gm_sz
        stp     x12, x13, [x16]
        stp     x14, x15, [x16, #16]
        add     x0, x12, x13
        add     x0, x0, x14
        add     x0, x0, x15
        bl      sys_mmap_anon
        tbnz    x0, #63, 9f
        cbz     x0, 9f
        ADDR    x16, gm_sz
        ldp     x12, x13, [x16]
        ldp     x14, x15, [x16, #16]
        ADDR    x17, gm_q
        str     x0, [x17]                       // gm_q
        add     x0, x0, x12
        str     x0, [x17, #8]                   // gm_att
        add     x0, x0, x13
        str     x0, [x17, #16]                  // gm_scr
        add     x0, x0, x14
        str     x0, [x17, #24]                  // gm_inv
        add     x1, x0, x20, lsl #2
        str     x1, [x17, #32]                  // gm_cos
        add     x1, x1, x20, lsl #1
        str     x1, [x17, #40]                  // gm_sin
        mov     x1, x20
        ADDR    x9, g_gm_thetag
        ldr     s0, [x9]
        bl      init_rope_freqs
        ADDR    x9, g_gm_ropeff                 // inv_freq[i] /= rope_freqs[i] (double)
        ldr     x9, [x9]
        cbz     x9, 2f
        ADDR    x10, gm_inv
        ldr     x10, [x10]
        lsr     x11, x20, #1
1:
        ldr     s0, [x9], #4
        fcvt    d0, s0
        ldr     d1, [x10]
        fdiv    d1, d1, d0
        str     d1, [x10], #8
        subs    x11, x11, #1
        b.ne    1b
2:
        // gemma_chunk's rows: x, xb, q | k | v, attention, gate | up, cos | sin
        bl      gm_kvrows
        mov     x11, x9
        ldr     x12, [x19, #CTX_HEAD_DIM]
        ldr     x9, [x19, #CTX_N_HEADS]
        mul     x10, x9, x20                    // q rows
        add     x13, x10, x11, lsl #1
        lsl     x13, x13, #2 + GM_CB_SHIFT      // q | k | v
        lsl     x14, x10, #2 + GM_CB_SHIFT      // attention
        ldr     x15, [x19, #CTX_DIM]
        lsl     x15, x15, #2 + GM_CB_SHIFT      // x, xb
        ldr     x16, [x19, #CTX_HIDDEN_DIM]
        lsl     x16, x16, #3 + GM_CB_SHIFT      // gate | up
        add     x17, x12, x20
        lsl     x17, x17, #2 + GM_CB_SHIFT      // cos | sin
        ADDR    x9, gmc_sz
        stp     x13, x14, [x9]
        stp     x15, x16, [x9, #16]
        add     x0, x13, x14
        add     x0, x0, x15, lsl #1
        add     x0, x0, x16
        add     x0, x0, x17
        bl      sys_mmap_anon
        tbnz    x0, #63, 9f
        cbz     x0, 9f
        ADDR    x9, gmc_sz
        ldp     x13, x14, [x9]
        ldp     x15, x16, [x9, #16]
        ADDR    x10, gmc_x
        str     x0, [x10]
        add     x0, x0, x15
        str     x0, [x10, #8]                   // gmc_xb
        add     x0, x0, x15
        str     x0, [x10, #16]                  // gmc_qkv
        add     x0, x0, x13
        str     x0, [x10, #24]                  // gmc_att
        add     x0, x0, x14
        str     x0, [x10, #32]                  // gmc_gu
        add     x0, x0, x16
        str     x0, [x10, #40]                  // gmc_rope
        ADDR    x9, g_gm_kva                    // a layer's KV place: rows of max_seq
        ldr     x9, [x9]
        ldr     x10, [x19, #CTX_HEAD_DIM]
        mul     x9, x9, x10
        ADDR    x10, gm_kvlr
        str     x9, [x10]
        bl      gm_setup2
        cbnz    x0, 9f
        ADDR    x9, g_gm_ready
        mov     w10, #1
        str     w10, [x9]
        mov     x0, #0
        b       8f
9:
        mov     x0, #-1
8:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size gm_setup, . - gm_setup

// gm_setup2 (gm_setup): the buffers of the per-layer embeddings (E2B, E4B:
// the layers' inputs, a dequantized row, the gate, per chunk row;
// proj_norm / sqrtf(2)) and of the experts (26B-A4B: ones, the router's input
// and logits, the experts' input, gate | up, an expert's output, their sum);
// x86 gm_setup2. -> x0 = 0, or -1: no memory. x19 = g_ctx.
        .type gm_setup2, %function
gm_setup2:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        ADDR    x9, g_gm_ple
        ldr     x20, [x9]                       // ple
        ldr     x21, [x19, #CTX_N_LAYERS]
        mul     x21, x21, x20
        lsl     x21, x21, #GM_CB_SHIFT          // layers * ple per chunk row
        lsl     x22, x20, #GM_CB_SHIFT          // the gate per chunk row
        add     x0, x22, x21, lsl #1
        add     x0, x0, x20
        mov     x23, #0
        ADDR    x9, g_gm_ne
        ldr     x10, [x9]
        cbz     x10, 1f
        ldr     x11, [x19, #CTX_DIM]
        mov     x12, #5
        mul     x23, x11, x12                   // ones, router input, experts' input, output, sum
        add     x23, x23, x10                   // logits
        ldr     x10, [x9, #16]                  // g_gm_nf
        add     x23, x23, x10, lsl #1           // gate | up
        ldr     x14, [x9, #8]                   // decode: the k experts' gate | up
        lsl     x15, x10, #1
        madd    x23, x14, x15, x23
        // chunk rows (GM_CB each): router input, logits, experts' input, sel | w | lv
        // (16 each), gate | up, the k outputs; the list (16); counts, cursors
        mov     x12, #3
        mul     x13, x11, x12
        ldr     x12, [x9]                       // E
        add     x13, x13, x12
        add     x13, x13, #64
        add     x13, x13, x10, lsl #1
        ldr     x14, [x9, #8]                   // k
        madd    x13, x11, x14, x13
        add     x23, x23, x13, lsl #GM_CB_SHIFT
        add     x23, x23, x12, lsl #1
        add     x23, x23, #16
1:
        add     x0, x0, x23
        cbz     x0, 7f
        lsl     x0, x0, #2
        add     x0, x0, #4095
        add     x0, x0, #4096
        and     x0, x0, #~4095
        bl      sys_mmap_anon
        tbnz    x0, #63, 9f
        cbz     x0, 9f
        cbz     x20, 4f
        ADDR    x9, gm_pin
        str     x0, [x9]
        add     x0, x0, x21, lsl #2
        str     x0, [x9, #8]                    // gm_ptmp
        add     x0, x0, x21, lsl #2
        str     x0, [x9, #16]                   // gm_plw
        ADDR    x10, g_gm_plnrm                 // plw = proj_norm * (1 / sqrtf(2))
        ldr     x10, [x10]
        fmov    s1, #1.0
        fmov    s2, #2.0
        fsqrt   s2, s2
        fdiv    s1, s1, s2
        mov     x11, #0
2:
        ldr     s0, [x10, x11, lsl #2]
        fmul    s0, s1, s0
        str     s0, [x0, x11, lsl #2]
        add     x11, x11, #1
        cmp     x11, x20
        b.lo    2b
        add     x0, x0, x20, lsl #2
        str     x0, [x9, #24]                   // gm_pg
        add     x0, x0, x22, lsl #2
        // eps / (1 / sqrtf(dim))^2; sqrtf(ple) / sqrtf(2) (llama.cpp's float operations)
        ldr     x10, [x19, #CTX_DIM]
        scvtf   s3, x10
        fsqrt   s3, s3
        fmov    s1, #1.0
        fdiv    s1, s1, s3
        fmul    s1, s1, s1
        ldr     s3, [x19, #CTX_RMS_EPS]
        fdiv    s3, s3, s1
        ADDR    x10, gm_peps
        str     s3, [x10]
        scvtf   s3, x20
        fsqrt   s3, s3
        fdiv    s3, s3, s2
        ADDR    x10, gm_ptsc
        str     s3, [x10]
4:
        cbz     x23, 7f
        ldr     x11, [x19, #CTX_DIM]
        ADDR    x9, gm_onesd
        str     x0, [x9]
        fmov    s0, #1.0
        mov     x12, #0
5:
        str     s0, [x0, x12, lsl #2]
        add     x12, x12, #1
        cmp     x12, x11
        b.lo    5b
        add     x0, x0, x11, lsl #2
        str     x0, [x9, #8]                    // gm_xr
        add     x0, x0, x11, lsl #2
        str     x0, [x9, #16]                   // gm_xe
        add     x0, x0, x11, lsl #2
        str     x0, [x9, #24]                   // gm_y
        add     x0, x0, x11, lsl #2
        str     x0, [x9, #32]                   // gm_mo
        add     x0, x0, x11, lsl #2
        str     x0, [x9, #40]                   // gm_lg
        ADDR    x10, g_gm_ne
        ldr     x10, [x10]
        add     x0, x0, x10, lsl #2
        str     x0, [x9, #48]                   // gm_hb
        ADDR    x12, g_gm_nf
        ldr     x12, [x12]
        add     x0, x0, x12, lsl #3
        ADDR    x9, gm_hall                     // decode: the k experts' gate | up
        str     x0, [x9]
        ADDR    x14, g_gm_nk
        ldr     x14, [x14]
        mul     x15, x14, x12
        add     x0, x0, x15, lsl #3
        ADDR    x9, gmc_mxr                     // chunk rows
        lsl     x13, x11, #(GM_CB_SHIFT + 2)
        str     x0, [x9]                        // gmc_mxr
        add     x0, x0, x13
        str     x0, [x9, #8]                    // gmc_mxe
        add     x0, x0, x13
        str     x0, [x9, #16]                   // gmc_mys
        ADDR    x14, g_gm_nk
        ldr     x14, [x14]
        madd    x0, x13, x14, x0
        str     x0, [x9, #24]                   // gmc_mlg
        add     x0, x0, x10, lsl #(GM_CB_SHIFT + 2)
        str     x0, [x9, #32]                   // gmc_msel
        add     x0, x0, #(64 << GM_CB_SHIFT)
        str     x0, [x9, #40]                   // gmc_mw
        add     x0, x0, #(64 << GM_CB_SHIFT)
        str     x0, [x9, #48]                   // gmc_mlv
        add     x0, x0, #(64 << GM_CB_SHIFT)
        str     x0, [x9, #56]                   // gmc_mh
        add     x0, x0, x12, lsl #(GM_CB_SHIFT + 3)
        str     x0, [x9, #64]                   // gmc_mlst
        add     x0, x0, #(64 << GM_CB_SHIFT)
        str     x0, [x9, #72]                   // gmc_mcnt
        add     x0, x0, x10, lsl #2
        add     x0, x0, #4
        str     x0, [x9, #80]                   // gmc_mcur
        scvtf   s3, x11                         // the router's input scale 1 / sqrtf(dim)
        fsqrt   s3, s3
        fmov    s1, #1.0
        fdiv    s1, s1, s3
        ADDR    x10, gm_rdim
        str     s1, [x10]
7:
        mov     x0, #0
        b       8f
9:
        mov     x0, #-1
8:
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size gm_setup2, . - gm_setup2

// ----------------------------------------------------------------------------
// void gemma_forward(x0 token, x1 pos, x2 compute_logits): transformer_forward
// for a gemma4 model (its arguments and results); x86 gemma_forward step for
// step. The KV place of layer l is l * max_seq * the header's KV rows.
// ----------------------------------------------------------------------------
        .equ    GF_POS,   96
        .equ    GF_CL,    104
        .equ    GF_L,     112
        .equ    GF_HD,    120
        .equ    GF_KV,    128
        .equ    GF_QD,    136
        .equ    GF_KVD,   144
        .equ    GF_KVB,   152
        .equ    GF_LO,    160
        .equ    GF_LOS,   168
        .equ    GF_FRAME, 176
        .equ    GMS_HD,   0                     // gm_save: g_ctx's fields as the header has them
        .equ    GMS_KV,   8
        .equ    GMS_QD,   16
        .equ    GMS_KVD,  24
        .equ    GMS_Q,    32
        .equ    GMS_K,    40
        .equ    GMS_V,    48
        .equ    GMS_ATT,  56
        .equ    GMS_SCR,  64
        .equ    GMS_COS,  72
        .equ    GMS_SIN,  80
        .equ    GMS_ROT,  88

.macro  GM_XFER dir
        .irp    f, HD, KV, QD, KVD, Q, K, V, ATT, SCR, COS, SIN, ROT
        .ifc    \dir, save
        ldr     x9, [x19, #GM_CTX_\f]
        str     x9, [x20, #GMS_\f]
        .else
        ldr     x9, [x20, #GMS_\f]
        str     x9, [x19, #GM_CTX_\f]
        .endif
        .endr
.endm
        .equ    GM_CTX_HD,  CTX_HEAD_DIM
        .equ    GM_CTX_KV,  CTX_N_KV_HEADS
        .equ    GM_CTX_QD,  CTX_Q_DIM
        .equ    GM_CTX_KVD, CTX_KV_DIM
        .equ    GM_CTX_Q,   CTX_BUF_Q
        .equ    GM_CTX_K,   CTX_BUF_K
        .equ    GM_CTX_V,   CTX_BUF_V
        .equ    GM_CTX_ATT, CTX_BUF_ATT_OUT
        .equ    GM_CTX_SCR, CTX_BUF_ATT_SCR
        .equ    GM_CTX_COS, CTX_BUF_COS
        .equ    GM_CTX_SIN, CTX_BUF_SIN
        .equ    GM_CTX_ROT, CTX_ROT_DIM

// rmsnorm in place of x22 heads at x21 (CTX_HEAD_DIM apart), weight x23
.macro  GM_HEADS
3001:
        mov     x0, x21
        mov     x1, x21
        mov     x2, x23
        ldr     x3, [x19, #CTX_HEAD_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        ldr     x9, [x19, #CTX_HEAD_DIM]
        add     x21, x21, x9, lsl #2
        subs    x22, x22, #1
        b.ne    3001b
.endm

        .type gemma_forward, %function
gemma_forward:
        stp     x29, x30, [sp, #-GF_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     x1, [sp, #GF_POS]
        str     x2, [sp, #GF_CL]
        mov     x28, x0                         // token
        ADDR    x19, g_ctx
        ADDR    x9, g_gm_ready
        ldr     w9, [x9]
        cbnz    w9, 1f
        bl      gm_setup
        cbnz    x0, .Lgf_oom
1:
        ADDR    x20, gm_save
        GM_XFER save
        mov     w0, #0                          // every matrix Q8_0
        bl      matmul_set_wq4
        ADDR    x9, gm_q
        ldp     x10, x11, [x9]                  // gm_q, gm_att
        ldr     x12, [x9, #16]                  // gm_scr
        str     x10, [x19, #CTX_BUF_Q]
        str     x11, [x19, #CTX_BUF_ATT_OUT]
        str     x12, [x19, #CTX_BUF_ATT_SCR]

        // embedding row * sqrt(dim)
        mov     w0, w28
        ldr     x1, [x19, #CTX_BUF_X]
        bl      gm_emb
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_DIM]
        ADDR    x9, g_gm_emb
        ldr     w2, [x9]
        bl      gm_scale
        ADDR    x9, g_gm_ple                    // E2B / E4B: the layers' per-layer inputs
        ldr     x9, [x9]
        cbz     x9, 1f
        ADDR    x9, g_gm_plwt
        ldr     w0, [x9]
        bl      matmul_set_wq4
        ADDR    x0, g_gm_plprj
        ldr     x0, [x0]
        ldr     x1, [x19, #CTX_BUF_X]
        ADDR    x2, gm_pin
        ldr     x2, [x2]
        ADDR    x9, g_gm_ple
        ldr     x3, [x9]
        ldr     x9, [x19, #CTX_N_LAYERS]
        mul     x3, x3, x9
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        mov     w0, #0
        bl      matmul_set_wq4
        ADDR    x0, gm_pin
        ldp     x0, x1, [x0]                    // gm_pin, gm_ptmp
        mov     w2, w28
        bl      gm_ple_fin
1:

        // RoPE tables at pos: the sliding layers' (g_ctx's), the global layers'
        ldr     x0, [x20, #GMS_COS]
        ldr     x1, [x20, #GMS_SIN]
        ldr     x2, [x19, #CTX_BUF_INV_FREQ]
        ldr     x3, [x20, #GMS_HD]
        lsr     x3, x3, #1
        ldr     x4, [sp, #GF_POS]
        bl      compute_rope_cs
        ADDR    x9, gm_cos
        ldp     x0, x1, [x9]                    // gm_cos, gm_sin
        ldr     x2, [x9, #-8]                   // gm_inv
        ADDR    x9, g_gm_hdg
        ldr     x3, [x9]
        lsr     x3, x3, #1
        ldr     x4, [sp, #GF_POS]
        bl      compute_rope_cs
        ldr     x9, [sp, #GF_POS]               // the sliding layers' first position
        add     x9, x9, #1
        ADDR    x10, g_gm_win
        ldr     x10, [x10]
        subs    x9, x9, x10
        csel    x9, x9, xzr, hi                 // (pos + 1 <= window: from 0)
        str     x9, [sp, #GF_LOS]

        str     xzr, [sp, #GF_L]
        ldr     x27, [x19, #CTX_LAYER_TAB]
.Lgf_layer:
        ldr     x9, [sp, #GF_L]
        ldr     x10, [x19, #CTX_N_LAYERS]
        cmp     x9, x10
        b.hs    .Lgf_layers_done
        ldr     x10, [sp, #GF_CL]               // no logits wanted: layers from S on write
        cbnz    x10, 1f                         // no KV, nothing after them is read
        ADDR    x10, g_gm_s
        ldr     x10, [x10]
        cmp     x9, x10
        b.hs    .Lgf_layers_done
1:
        ldr     x9, [x27, #LT_GM_FL]
        tbz     x9, #0, 2f                      // GMF_SWA
        ldr     x10, [x20, #GMS_HD]
        ldr     x11, [x20, #GMS_KV]
        ldr     x12, [x20, #GMS_COS]
        ldr     x13, [x20, #GMS_SIN]
        ldr     x14, [sp, #GF_LOS]
        b       3f
2:
        ADDR    x9, g_gm_hdg
        ldr     x10, [x9]
        ldr     x11, [x9, #8]                   // g_gm_kvg
        ADDR    x9, gm_cos
        ldp     x12, x13, [x9]
        mov     x14, #0
3:
        str     x10, [x19, #CTX_HEAD_DIM]
        str     x10, [x19, #CTX_ROT_DIM]
        str     x11, [x19, #CTX_N_KV_HEADS]
        str     x12, [x19, #CTX_BUF_COS]
        str     x13, [x19, #CTX_BUF_SIN]
        str     x14, [sp, #GF_LO]
        str     x10, [sp, #GF_HD]
        str     x11, [sp, #GF_KV]
        mul     x11, x11, x10
        str     x11, [sp, #GF_KVD]
        str     x11, [x19, #CTX_KV_DIM]
        ldr     x9, [x19, #CTX_N_HEADS]
        mul     x10, x10, x9
        str     x10, [sp, #GF_QD]
        str     x10, [x19, #CTX_Q_DIM]
        ldr     x9, [x19, #CTX_BUF_Q]
        add     x9, x9, x10, lsl #2
        str     x9, [x19, #CTX_BUF_K]
        add     x9, x9, x11, lsl #2
        str     x9, [x19, #CTX_BUF_V]

        // h = rmsnorm(x, attn_norm); q | k | v = W h
        ldr     x0, [x19, #CTX_BUF_XB]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x27, #LT_SLOT + 0*8]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        SET_WT  LT_WT_PROJ                       // Q8_0 or Q4_K rows
        ldr     x0, [x27, #LT_SLOT + 2*8]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_Q]
        ldr     x3, [x27, #LT_PROJ_M]
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        mov     x0, x27                         // v, head norms, RoPE, KV store,
        ldr     x1, [sp, #GF_POS]               // attention
        ldr     x2, [sp, #GF_L]
        bl      gm_row
        // x += rmsnorm(W_o a, post_attention_norm)
        SET_WT  LT_WT_OUT                       // Q8_0 or Q4_K rows
        ldr     x0, [x27, #LT_SLOT + 3*8]
        ldr     x1, [x19, #CTX_BUF_ATT_OUT]
        ldr     x2, [x19, #CTX_BUF_XB]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [sp, #GF_QD]
        bl      tp_matmul_q8_0
        ldr     x0, [x19, #CTX_BUF_XB]
        mov     x1, x0
        ldr     x2, [x27, #LT_SLOT + 9*8]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_DIM]
        bl      vec_add_avx2
        // x += rmsnorm(W_down (gelu(W_gate h') * W_up h'), post_ffw_norm)
        ldr     x0, [x19, #CTX_BUF_XB]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x27, #LT_SLOT + 1*8]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        SET_WT  LT_WT_GU                       // Q8_0 or Q4_K rows
        ldr     x0, [x27, #LT_SLOT + 4*8]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_GATE]
        ldr     x3, [x27, #LT_GM_HID]
        add     x3, x3, x3
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        ldr     x0, [x19, #CTX_BUF_GATE]
        ldr     x2, [x27, #LT_GM_HID]
        add     x1, x0, x2, lsl #2
        bl      gm_gelu_mul
        SET_WT  LT_WT_DOWN                       // Q8_0 or Q4_K rows
        ldr     x0, [x27, #LT_SLOT + 5*8]
        ldr     x1, [x19, #CTX_BUF_GATE]
        ldr     x2, [x19, #CTX_BUF_XB]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [x27, #LT_GM_HID]
        bl      tp_matmul_q8_0
        ldr     x9, [x27, #LT_GM_FL]            // 26B-A4B: xb = rmsnorm(xb, post_ffw_norm_1)
        tbz     x9, #3, 1f                      // + rmsnorm(experts, post_ffw_norm_2)
        ldr     x0, [x19, #CTX_BUF_XB]
        mov     x1, x0
        ldr     x2, [x27, #LT_GM_P1]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        mov     x0, x27
        ldr     x1, [x19, #CTX_BUF_X]
        bl      gm_moe
        ADDR    x0, gm_mo
        ldr     x0, [x0]
        mov     x1, x0
        ldr     x2, [x27, #LT_GM_PO2]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        ldr     x0, [x19, #CTX_BUF_XB]
        ADDR    x1, gm_mo
        ldr     x1, [x1]
        ldr     x2, [x19, #CTX_DIM]
        bl      vec_add_avx2
1:
        ldr     x0, [x19, #CTX_BUF_XB]
        mov     x1, x0
        ldr     x2, [x27, #LT_SLOT + 10*8]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_DIM]
        bl      vec_add_avx2
        ADDR    x9, g_gm_ple                    // E2B / E4B: x += the layer's per-layer embedding
        ldr     x9, [x9]
        cbz     x9, 1f
        ldr     x10, [sp, #GF_L]
        mul     x10, x10, x9
        ADDR    x1, gm_pin
        ldr     x1, [x1]
        add     x1, x1, x10, lsl #2
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_BUF_XB]
        mov     x3, x27
        bl      gm_ple_layer
1:
        // x *= layer_output_scale
        ldr     x9, [x27, #LT_SLOT + 11*8]
        ldr     w2, [x9]
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_DIM]
        bl      gm_scale
        ldr     x9, [sp, #GF_L]
        add     x9, x9, #1
        str     x9, [sp, #GF_L]
        add     x27, x27, #LT_STRIDE
        b       .Lgf_layer

.Lgf_layers_done:
        GM_XFER restore
        ldr     x9, [sp, #GF_CL]
        cbz     x9, .Lgf_done
        ldr     x0, [x19, #CTX_BUF_X]
        mov     x1, x0
        ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        ldr     x9, [sp, #GF_CL]                // POINT: the final norm's vector
        cmp     x9, #2
        b.eq    .Lgf_done
        ADDR    x9, g_gm_embq4                  // the LM head: Q8_0 or Q4_K rows
        ldr     w0, [x9]
        bl      lm_set_wq4
        ldr     x0, [x19, #CTX_EMB_PTR]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_BUF_LOGITS]
        ldr     x3, [x19, #CTX_VOCAB_SIZE]
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        ADDR    x9, g_gm_softcap
        ldr     w9, [x9]
        cbz     w9, .Lgf_done
        ldr     x0, [x19, #CTX_BUF_LOGITS]
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        bl      gm_softcap
.Lgf_done:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #GF_FRAME
        ret
.Lgf_oom:
        mov     x0, #2
        ADDR    x1, gm_e_mem
        mov     x2, #(gm_e_mem_end - gm_e_mem)
        bl      sys_write_all
        mov     x0, #1
        bl      sys_exit_group
        .size gemma_forward, . - gemma_forward


// ----------------------------------------------------------------------------
// gm_prep(x0 layer-table entry, x1 pos, x2 layer, x3 the row's q (k and v
// after it), x4 its RoPE cos, x5 sin): one row's work between the q | k | v
// matmul and attention, g_ctx set to the layer's shape: v (the raw k rows
// where the layer has none), per-head RMSNorm of q, k, v, RoPE of q and k,
// K and V into the cache at pos. Reads no per-row field of g_ctx, so prompt
// chunks run it on the pool, a row each (gm_phase GMP_RP). Its frame has
// gemma_forward's slots for what the body reads.
// ----------------------------------------------------------------------------
        .equ    GP_Q,     176
        .equ    GP_K,     184
        .equ    GP_V,     192
        .equ    GP_COS,   200
        .equ    GP_SIN,   208
        .equ    GP_FRAME, 224
        .type gm_prep, %function
gm_prep:
        stp     x29, x30, [sp, #-GP_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_ctx
        ADDR    x20, gm_save
        mov     x27, x0
        str     x1, [sp, #GF_POS]
        str     x2, [sp, #GF_L]
        str     x3, [sp, #GP_Q]
        stp     x4, x5, [sp, #GP_COS]
        ldr     x9, [x19, #CTX_Q_DIM]
        add     x3, x3, x9, lsl #2
        str     x3, [sp, #GP_K]
        ldr     x9, [x19, #CTX_KV_DIM]
        str     x9, [sp, #GF_KVD]
        add     x3, x3, x9, lsl #2
        str     x3, [sp, #GP_V]
        ldr     x9, [x19, #CTX_HEAD_DIM]
        str     x9, [sp, #GF_HD]
        ldr     x9, [x19, #CTX_N_KV_HEADS]
        str     x9, [sp, #GF_KV]
        ldr     x9, [x27, #LT_GM_FL]
        tbnz    x9, #2, .Lgpr_q                 // GMF_SH: q's norm and RoPE only
        tbnz    x9, #1, 4f                      // GMF_V
        ldr     x0, [sp, #GP_K]                 // v = the raw k rows
        ldr     x1, [sp, #GP_V]
        ldr     x2, [sp, #GF_KVD]
5:
        ldr     w9, [x0], #4
        str     w9, [x1], #4
        subs    x2, x2, #1
        b.ne    5b
4:
        // per-head RMSNorm: q (attn_q_norm), k (attn_k_norm), v (no weight)
        ldr     x21, [sp, #GP_Q]
        ldr     x22, [x19, #CTX_N_HEADS]
        ldr     x23, [x27, #LT_SLOT + 6*8]
        GM_HEADS
        ldr     x21, [sp, #GP_K]
        ldr     x22, [sp, #GF_KV]
        ldr     x23, [x27, #LT_SLOT + 7*8]
        GM_HEADS
        ldr     x21, [sp, #GP_V]
        ldr     x22, [sp, #GF_KV]
        ADDR    x23, gm_ones
        GM_HEADS
        // RoPE (NeoX halves) on q and k
        ldr     x0, [sp, #GP_Q]
        ldr     x1, [sp, #GP_COS]
        ldr     x2, [sp, #GP_SIN]
        ldr     x3, [x19, #CTX_N_HEADS]
        ldr     x4, [sp, #GF_HD]
        bl      rope_apply_avx2
        ldr     x0, [sp, #GP_K]
        ldr     x1, [sp, #GP_COS]
        ldr     x2, [sp, #GP_SIN]
        ldr     x3, [sp, #GF_KV]
        ldr     x4, [sp, #GF_HD]
        bl      rope_apply_avx2

        // K, V at cache[l, kv_h, pos]: layer place l * max_seq * gm_kvlr rows
        ldr     x9, [sp, #GF_L]
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x10
        ADDR    x10, gm_kvlr
        ldr     x10, [x10]
        mul     x9, x9, x10
        lsl     x9, x9, #2
        KVHALF  x9, x10
        str     x9, [sp, #GF_KVB]
        ldr     x12, [sp, #GF_HD]
        lsl     x12, x12, #2                    // head_bytes
        mov     x15, x12
        KVHALF  x15, x10                        // bytes of a cached row
        ldr     x13, [x19, #CTX_MAX_SEQ]
        mul     x13, x13, x15                   // kv_head_stride
        ldr     x10, [sp, #GF_POS]
        madd    x9, x10, x15, x9
        ldr     x0, [x19, #CTX_BUF_K_CACHE]
        add     x0, x0, x9
        ldr     x2, [x19, #CTX_BUF_V_CACHE]
        add     x2, x2, x9
        ldr     x1, [sp, #GP_K]
        ldr     x3, [sp, #GP_V]
        ldr     x14, [sp, #GF_KV]
        cmp     x15, x12
        b.ne    .Lgpr_kvh
6:
        mov     x9, #0
7:
        cmp     x9, x12
        b.hs    8f
        add     x10, x1, x9
        ldp     q0, q1, [x10]
        add     x10, x3, x9
        ldp     q2, q3, [x10]
        add     x10, x0, x9
        stp     q0, q1, [x10]
        add     x10, x2, x9
        stp     q2, q3, [x10]
        add     x9, x9, #32
        b       7b
8:
        add     x1, x1, x12
        add     x3, x3, x12
        add     x0, x0, x13
        add     x2, x2, x13
        subs    x14, x14, #1
        b.ne    6b
        b       .Lgpr_kv_done
.Lgpr_kvh:
        KV_STORE_H
        b       .Lgpr_kv_done
.Lgpr_q:
        ldr     x21, [sp, #GP_Q]
        ldr     x22, [x19, #CTX_N_HEADS]
        ldr     x23, [x27, #LT_SLOT + 6*8]
        GM_HEADS
        ldr     x0, [sp, #GP_Q]
        ldr     x1, [sp, #GP_COS]
        ldr     x2, [sp, #GP_SIN]
        ldr     x3, [x19, #CTX_N_HEADS]
        ldr     x4, [sp, #GF_HD]
        bl      rope_apply_avx2
.Lgpr_kv_done:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #GP_FRAME
        ret
        .size gm_prep, . - gm_prep

// ----------------------------------------------------------------------------
// gm_row(x0 layer-table entry, x1 pos, x2 layer): one row's work between the
// q | k | v matmul and W_o (x86 gm_row), g_ctx set to the layer's shape and
// pointing at the row (CTX_BUF_Q, _K, _V, _ATT_OUT, _COS, _SIN): gm_prep,
// then gm_attn.
// ----------------------------------------------------------------------------
        .type gm_row, %function
gm_row:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        str     x2, [sp, #32]
        ADDR    x9, g_ctx
        ldr     x3, [x9, #CTX_BUF_Q]
        ldr     x4, [x9, #CTX_BUF_COS]
        ldr     x5, [x9, #CTX_BUF_SIN]
        bl      gm_prep
        ldp     x0, x1, [sp, #16]
        ldr     x2, [sp, #32]
        ldp     x29, x30, [sp], #48
        b       gm_attn

// ----------------------------------------------------------------------------
// gm_attn(x0 layer-table entry, x1 pos, x2 layer): attention of the row g_ctx
// points at (CTX_BUF_Q, CTX_BUF_ATT_OUT), scale 1, single-head items, over
// pos - window + 1 .. pos on a sliding-window layer (0 .. pos while pos + 1
// <= window), else 0 .. pos; its K and V already in the cache.
// ----------------------------------------------------------------------------
        .type gm_attn, %function
gm_attn:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADDR    x19, g_ctx
        mov     x20, x1
        mov     x9, #0                          // first position
        ldr     x10, [x0, #LT_GM_FL]
        tbz     x10, #0, 1f
        add     x9, x1, #1
        ADDR    x10, g_gm_win
        ldr     x10, [x10]
        subs    x9, x9, x10
        csel    x9, x9, xzr, hi
1:
        ADDR    x10, g_att_lo
        str     x9, [x10]
        ADDR    x10, ga_pair
        str     xzr, [x10]
        ldr     x2, [x0, #LT_GM_KVL]            // the KV of this layer, or of the one it reads
        ldr     x10, [x19, #CTX_MAX_SEQ]        // the layer's place in the cache:
        mul     x0, x2, x10                     // l * max_seq * gm_kvlr rows
        ADDR    x10, gm_kvlr
        ldr     x10, [x10]
        mul     x0, x0, x10
        lsl     x0, x0, #2
        KVHALF  x0, x10
        ldr     x9, [x19, #CTX_N_HEADS]
        ldr     x10, [x19, #CTX_N_KV_HEADS]
        udiv    x9, x9, x10
        lsl     x2, x9, #32
        mov     w9, #0x3F800000                 // 1.0f
        orr     x2, x2, x9
        mov     x1, x20
        ldr     x3, [x19, #CTX_N_HEADS]
        bl      ga_attend
        ADDR    x10, g_att_lo
        str     xzr, [x10]
        ADDR    x10, g_att_c0
        str     xzr, [x10]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size gm_attn, . - gm_attn

// ----------------------------------------------------------------------------
// void gemma_chunk(x0 const u32 *tokens, x1 n (2 .. GM_CB), x2 pos0): n
// prompt tokens at positions pos0 .. pos0 + n - 1 without logits (x86
// gemma_chunk): each matrix once for all n through the batched matmul
// (q8b_quant, tp_matmul_q8_0 with q8b_n), everything else row by row in
// gemma_forward's order with its routines (gm_row), so every row gets the
// bytes it gets one token at a time. The last row's x is left in CTX_BUF_X.
// ----------------------------------------------------------------------------
        .equ    GC_POS,   96
        .equ    GC_N,     104
        .equ    GC_TOK,   112
        .equ    GC_L,     120
        .equ    GC_HD,    128
        .equ    GC_QD,    136
        .equ    GC_KVD,   144
        .equ    GC_QKV,   152                   // bytes of a q | k | v row
        .equ    GC_ROPE,  160                   // bytes of a row's cos | sin
        .equ    GC_ATT,   168                   // bytes of an attention row
        .equ    GC_FRAME, 176

// GC_RUN op, K: gm_phase op on every row, across the pool (tfb_run, PH_GM)
.macro  GC_RUN op
        mov     w9, #\op
        ADDR    x10, gmp_op
        str     w9, [x10]
        ldr     x9, [sp, #GC_N]
        ADDR    x10, tfb_n
        str     x9, [x10]
        mov     x0, #PH_GM
        bl      tfb_run
        ADDR    x10, tfb_n
        str     xzr, [x10]
.endm
// GC_W1 slot / GC_W2 slot: gm_phase's weights from the layer entry x27
.macro  GC_W1 slot
        ldr     x9, [x27, #LT_SLOT + \slot*8]
        ADDR    x10, gmp_w1
        str     x9, [x10]
.endm
.macro  GC_W2 slot
        ldr     x9, [x27, #LT_SLOT + \slot*8]
        ADDR    x10, gmp_w2
        str     x9, [x10]
.endm

        .type gemma_chunk, %function
gemma_chunk:
        stp     x29, x30, [sp, #-GC_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     x2, [sp, #GC_POS]
        str     x1, [sp, #GC_N]
        str     x0, [sp, #GC_TOK]
        ADDR    x19, g_ctx
        ADDR    x9, g_gm_ready
        ldr     w9, [x9]
        cbnz    w9, 1f
        bl      gm_setup
        cbnz    x0, .Lgf_oom
1:
        ADDR    x20, gm_save
        GM_XFER save
        mov     w0, #0                          // every matrix Q8_0
        bl      matmul_set_wq4
        ADDR    x9, gm_scr
        ldr     x9, [x9]
        str     x9, [x19, #CTX_BUF_ATT_SCR]
        ADDR    x9, g_gm_hdg
        ldr     x9, [x9]
        ldr     x10, [x19, #CTX_N_HEADS]
        mul     x10, x10, x9                    // q rows of the global layers
        lsl     x11, x10, #2
        str     x11, [sp, #GC_ATT]
        mov     x13, x9
        mov     x14, x10
        bl      gm_kvrows                       // KV rows (the larger kind)
        mov     x11, x9
        mov     x9, x13
        mov     x10, x14
        ldr     x12, [x19, #CTX_HEAD_DIM]
        add     x10, x10, x11, lsl #1
        lsl     x10, x10, #2
        str     x10, [sp, #GC_QKV]
        add     x9, x9, x12
        lsl     x9, x9, #2
        str     x9, [sp, #GC_ROPE]

        // per row: embedding row * sqrt(dim), its RoPE tables
        mov     x21, #0
.Lgc_emb:
        ldr     x10, [sp, #GC_TOK]
        ldr     w0, [x10, x21, lsl #2]
        ldr     x22, [x19, #CTX_DIM]
        mul     x22, x22, x21
        ADDR    x9, gmc_x
        ldr     x9, [x9]
        add     x22, x9, x22, lsl #2
        mov     x1, x22
        bl      gm_emb
        mov     x0, x22
        ldr     x1, [x19, #CTX_DIM]
        ADDR    x9, g_gm_emb
        ldr     w2, [x9]
        bl      gm_scale
        ldr     x9, [sp, #GC_ROPE]
        ADDR    x10, gmc_rope
        ldr     x10, [x10]
        madd    x22, x9, x21, x10               // the row's cos | sin
        ldr     x23, [sp, #GC_POS]
        add     x23, x23, x21                   // its position
        ldr     x3, [x20, #GMS_HD]
        lsr     x3, x3, #1
        mov     x0, x22
        add     x1, x22, x3, lsl #2
        ldr     x2, [x19, #CTX_BUF_INV_FREQ]
        mov     x4, x23
        bl      compute_rope_cs
        ldr     x9, [x20, #GMS_HD]
        add     x22, x22, x9, lsl #2
        ADDR    x9, g_gm_hdg
        ldr     x3, [x9]
        lsr     x3, x3, #1
        mov     x0, x22
        add     x1, x22, x3, lsl #2
        ADDR    x9, gm_inv
        ldr     x2, [x9]
        mov     x4, x23
        bl      compute_rope_cs
        add     x21, x21, #1
        ldr     x9, [sp, #GC_N]
        cmp     x21, x9
        b.lo    .Lgc_emb
        ADDR    x9, g_gm_ple                    // E2B / E4B: per_layer_model_proj x_b for every
        ldr     x9, [x9]                        // row, then each row's per-layer inputs
        cbz     x9, 1f
        GC_RUN  GMP_XQ
        ADDR    x9, g_gm_plwt
        ldr     w0, [x9]
        bl      matmul_set_wq4
        ADDR    x0, g_gm_plprj
        ldr     x0, [x0]
        ADDR    x9, g_gm_ple
        ldr     x3, [x9]
        ldr     x9, [x19, #CTX_N_LAYERS]
        mul     x3, x3, x9
        ldr     x4, [x19, #CTX_DIM]
        ADDR    x9, gm_pin
        ldr     x5, [x9]
        lsl     x6, x3, #2
        bl      .Lgc_mm
        mov     w0, #0
        bl      matmul_set_wq4
        ldr     x9, [sp, #GC_TOK]
        ADDR    x10, gmp_tok
        str     x9, [x10]
        GC_RUN  GMP_PF
1:

        str     xzr, [sp, #GC_L]
        ldr     x27, [x19, #CTX_LAYER_TAB]
.Lgc_layer:
        ldr     x9, [sp, #GC_L]
        ldr     x10, [x19, #CTX_N_LAYERS]
        cmp     x9, x10
        b.hs    .Lgc_layers_done
        ADDR    x10, g_gm_s                     // layers from S on write no KV and a chunk
        ldr     x10, [x10]                      // takes no logits: nothing after is read
        cmp     x9, x10
        b.hs    .Lgc_layers_done
        ldr     x9, [x27, #LT_GM_FL]
        tbz     x9, #0, 2f                      // GMF_SWA
        ldr     x10, [x20, #GMS_HD]
        ldr     x11, [x20, #GMS_KV]
        b       3f
2:
        ADDR    x9, g_gm_hdg
        ldr     x10, [x9]
        ldr     x11, [x9, #8]                   // g_gm_kvg
3:
        str     x10, [x19, #CTX_HEAD_DIM]
        str     x10, [x19, #CTX_ROT_DIM]
        str     x11, [x19, #CTX_N_KV_HEADS]
        str     x10, [sp, #GC_HD]
        mul     x11, x11, x10
        str     x11, [sp, #GC_KVD]
        str     x11, [x19, #CTX_KV_DIM]
        ldr     x9, [x19, #CTX_N_HEADS]
        mul     x10, x10, x9
        str     x10, [sp, #GC_QD]
        str     x10, [x19, #CTX_Q_DIM]

        // xb_b = rmsnorm(x_b, attn_norm), quantized; q | k | v of every row
        GC_W1   0
        GC_RUN  GMP_NQ
        SET_WT  LT_WT_PROJ                       // Q8_0 or Q4_K rows
        ldr     x0, [x27, #LT_SLOT + 2*8]
        ldr     x3, [x27, #LT_PROJ_M]
        ldr     x4, [x19, #CTX_DIM]
        ADDR    x9, gmc_qkv
        ldr     x5, [x9]
        ldr     x6, [sp, #GC_QKV]
        bl      .Lgc_mm

        // per row on the pool: v, head norms, RoPE, KV store (gm_prep)
        ADDR    x9, gmp_ent
        str     x27, [x9]
        ldr     x10, [sp, #GC_L]
        ldr     x11, [sp, #GC_POS]
        stp     x10, x11, [x9, #8]              // gmp_ent + 8: layer, pos0
        mov     x10, #0                         // + 24: the row's RoPE table: a global
        ldr     x11, [x27, #LT_GM_FL]           // layer's after the sliding one
        tbnz    x11, #0, 4f
        ldr     x10, [x20, #GMS_HD]
        lsl     x10, x10, #2
4:
        str     x10, [x9, #24]
        ldr     x10, [sp, #GC_QKV]
        ldr     x11, [sp, #GC_ROPE]
        stp     x10, x11, [x9, #32]             // + 32, + 40: q | k | v and RoPE row bytes
        GC_RUN  GMP_RP
        // per row: attention (gm_attn), a pool job each
        mov     x21, #0
.Lgc_row:
        ldr     x9, [sp, #GC_QKV]
        ADDR    x10, gmc_qkv
        ldr     x10, [x10]
        madd    x9, x9, x21, x10
        str     x9, [x19, #CTX_BUF_Q]
        ldr     x9, [sp, #GC_ATT]
        ADDR    x10, gmc_att
        ldr     x10, [x10]
        madd    x9, x9, x21, x10
        str     x9, [x19, #CTX_BUF_ATT_OUT]
        mov     x0, x27
        ldr     x1, [sp, #GC_POS]
        add     x1, x1, x21
        ldr     x2, [sp, #GC_L]
        bl      gm_attn
        add     x21, x21, #1
        ldr     x9, [sp, #GC_N]
        cmp     x21, x9
        b.lo    .Lgc_row

        // x_b += rmsnorm(W_o a_b, post_attention_norm), then xb_b =
        // rmsnorm(x_b, ffn_norm)
        GC_RUN  GMP_AO
        SET_WT  LT_WT_OUT                       // Q8_0 or Q4_K rows
        ldr     x0, [x27, #LT_SLOT + 3*8]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [sp, #GC_QD]
        ADDR    x9, gmc_xb
        ldr     x5, [x9]
        lsl     x6, x3, #2
        bl      .Lgc_mm
        GC_W1   9
        GC_W2   1
        GC_RUN  GMP_PN
        // x_b += rmsnorm(W_down (gelu(W_gate h'_b) * W_up h'_b), post_ffw_norm),
        // then x_b *= layer_output_scale
        ldr     x9, [x27, #LT_GM_HID]           // (rows HIDDEN_DIM * 2 apart: the widest layer's)
        ADDR    x10, gmp_hid
        str     x9, [x10]
        SET_WT  LT_WT_GU                       // Q8_0 or Q4_K rows
        ldr     x0, [x27, #LT_SLOT + 4*8]
        ldr     x3, [x27, #LT_GM_HID]
        add     x3, x3, x3
        ldr     x4, [x19, #CTX_DIM]
        ADDR    x9, gmc_gu
        ldr     x5, [x9]
        ldr     x6, [x19, #CTX_HIDDEN_DIM]
        lsl     x6, x6, #3
        bl      .Lgc_mm
        GC_RUN  GMP_GE
        SET_WT  LT_WT_DOWN                       // Q8_0 or Q4_K rows
        ldr     x0, [x27, #LT_SLOT + 5*8]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [x27, #LT_GM_HID]
        ADDR    x9, gmc_xb
        ldr     x5, [x9]
        lsl     x6, x3, #2
        bl      .Lgc_mm
        ldr     x9, [x27, #LT_GM_FL]            // 26B-A4B: each row's route on the pool, the
        tbz     x9, #3, .Lgc_no_moe             // experts by expert (each read once for its rows),
        ADDR    x10, gmp_ent                    // then each row's xb = rmsnorm(xb, post_ffw_norm_1)
        str     x27, [x10]                      // + rmsnorm(sum, post_ffw_norm_2) on the pool
        GC_RUN  GMP_MR
        mov     x0, x27
        ldr     x1, [sp, #GC_N]
        bl      gm_xchunk
        ldr     x9, [x27, #LT_GM_P1]
        ADDR    x10, gmp_w1
        str     x9, [x10]
        ldr     x9, [x27, #LT_GM_PO2]
        ADDR    x10, gmp_w2
        str     x9, [x10]
        GC_RUN  GMP_MC
.Lgc_no_moe:
        GC_W1   10
        GC_W2   11
        ADDR    x9, g_gm_ple
        ldr     x9, [x9]
        cbnz    x9, .Lgc_ple
        GC_RUN  GMP_PS
        b       .Lgc_next
.Lgc_ple:                                       // E2B / E4B: x_b += rmsnorm(xb_b, post_ffw_norm),
        GC_RUN  GMP_PA                          // then x_b += rmsnorm(W_proj (gelu(W_gate x_b) *
        GC_RUN  GMP_XQ                          // pin_b), post_norm), x_b *= layer_output_scale
        ldrb    w0, [x27, #LT_GM_WT_PG]
        bl      matmul_set_wq4
        ldr     x0, [x27, #LT_GM_PG]
        ADDR    x9, g_gm_ple
        ldr     x3, [x9]
        ldr     x4, [x19, #CTX_DIM]
        ADDR    x9, gm_pg
        ldr     x5, [x9]
        lsl     x6, x3, #2
        bl      .Lgc_mm
        ldr     x9, [sp, #GC_L]
        ADDR    x10, gmp_lay
        str     x9, [x10]
        GC_RUN  GMP_PG
        ldrb    w0, [x27, #LT_GM_WT_PP]
        bl      matmul_set_wq4
        ldr     x0, [x27, #LT_GM_PP]
        ldr     x3, [x19, #CTX_DIM]
        ADDR    x9, g_gm_ple
        ldr     x4, [x9]
        ADDR    x9, gmc_xb
        ldr     x5, [x9]
        lsl     x6, x3, #2
        bl      .Lgc_mm
        mov     w0, #0
        bl      matmul_set_wq4
        ldr     x9, [x27, #LT_GM_PN]
        ADDR    x10, gmp_w1
        str     x9, [x10]
        GC_RUN  GMP_PL
.Lgc_next:
        ldr     x9, [sp, #GC_L]
        add     x9, x9, #1
        str     x9, [sp, #GC_L]
        add     x27, x27, #LT_STRIDE
        b       .Lgc_layer

.Lgc_layers_done:
        GM_XFER restore
        ldr     x9, [sp, #GC_N]                 // the last row's x into CTX_BUF_X
        sub     x9, x9, #1
        ldr     x2, [x19, #CTX_DIM]
        mul     x9, x9, x2
        ADDR    x10, gmc_x
        ldr     x10, [x10]
        add     x1, x10, x9, lsl #2
        ldr     x0, [x19, #CTX_BUF_X]
8:
        ldp     q0, q1, [x1], #32
        stp     q0, q1, [x0], #32
        subs    x2, x2, #8
        b.hi    8b
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #GC_FRAME
        ret

// .Lgc_mm(x0 W, x3 M, x4 K, x5 out, x6 row stride bytes): out + b * stride =
// W @ (quantized input b) for the chunk's rows, one batched matmul (tfb_mm)
.Lgc_mm:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     x10, [sp, #16 + GC_N]
        ADDR    x12, q8b_out
        mov     x13, #0
1:
        madd    x14, x6, x13, x5
        str     x14, [x12, x13, lsl #3]
        add     x13, x13, #1
        cmp     x13, x10
        b.lo    1b
        ADDR    x9, q8b_n
        str     x10, [x9]
        mov     x2, x5
        mov     x1, #0                          // inputs already quantized
        bl      tp_matmul_q8_0
        ADDR    x9, q8b_n
        str     xzr, [x9]
        ldp     x29, x30, [sp], #16
        ret
        .size gemma_chunk, . - gemma_chunk

// ----------------------------------------------------------------------------
// gm_xchunk(x0 layer-table entry, x1 n): the experts of a 26B-A4B layer for a
// chunk's n rows, routed (GMP_MR): each expert with rows once, its rows'
// inputs as batch vectors 0 .. n_e - 1: h = gelu(gate xe) * (up xe), y =
// (down h) * scale[e] * w, written into the row's slot of its rank in
// gmc_mys (gm_moe's operations: each row gets decode's bytes); x86
// gemma_chunk .experts. x19 = g_ctx.
// ----------------------------------------------------------------------------
        .type gm_xchunk, %function
gm_xchunk:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        stp     x26, x27, [sp, #64]
        str     x28, [sp, #80]
        mov     x27, x0
        mov     x26, x1                         // n
        ADDR    x9, g_gm_ne
        ldp     x20, x21, [x9]                  // E, k
        ldr     x22, [x9, #16]                  // F
        ldr     x25, [x19, #CTX_DIM]
        // rows by expert: counts, offsets, the list of (row << 4 | rank)
        ADDR    x9, gmc_mcnt
        ldr     x12, [x9]
        ldr     x13, [x9, #8]                   // gmc_mcur
        ADDR    x9, gmc_msel
        ldr     x14, [x9]
        mov     x10, #0
1:
        str     wzr, [x12, x10, lsl #2]
        add     x10, x10, #1
        cmp     x10, x20
        b.ls    1b
        mov     x10, #0                         // b
2:
        cmp     x10, x26
        b.hs    4f
        mov     x11, #0                         // j
3:
        add     x15, x11, x10, lsl #4
        ldr     w15, [x14, x15, lsl #2]
        add     x15, x15, #1
        ldr     w16, [x12, x15, lsl #2]
        add     w16, w16, #1
        str     w16, [x12, x15, lsl #2]
        add     x11, x11, #1
        cmp     x11, x21
        b.lo    3b
        add     x10, x10, #1
        b       2b
4:
        mov     x10, #0                         // offsets; cursors = offsets
5:
        ldr     w15, [x12, x10, lsl #2]
        str     w15, [x13, x10, lsl #2]
        add     x16, x10, #1
        ldr     w17, [x12, x16, lsl #2]
        add     w17, w17, w15
        str     w17, [x12, x16, lsl #2]
        add     x10, x10, #1
        cmp     x10, x20
        b.lo    5b
        ADDR    x9, gmc_mlst
        ldr     x9, [x9]
        mov     x10, #0
6:
        cmp     x10, x26
        b.hs    8f
        mov     x11, #0
7:
        add     x15, x11, x10, lsl #4
        ldr     w15, [x14, x15, lsl #2]         // e
        ldr     w16, [x13, x15, lsl #2]
        add     w17, w16, #1
        str     w17, [x13, x15, lsl #2]
        orr     x17, x11, x10, lsl #4
        str     w17, [x9, x16, lsl #2]
        add     x11, x11, #1
        cmp     x11, x21
        b.lo    7b
        add     x10, x10, #1
        b       6b
8:
        // bytes of an expert's gate | up rows (2F of dim) and down rows (dim of F)
        ldrb    w10, [x27, #LT_MOE_WT_GU]
        cmp     w10, #2
        lsr     x11, x25, #1
        csel    x11, x11, x25, eq
        add     x11, x11, x25, lsr #4
        mul     x23, x11, x22
        lsl     x23, x23, #1
        ldrb    w10, [x27, #LT_MOE_WT_DOWN]
        cmp     w10, #2
        lsr     x11, x22, #1
        csel    x11, x11, x22, eq
        add     x11, x11, x22, lsr #4
        mul     x24, x11, x25
        mov     x28, #0                         // e
.Lgx_e:
        cmp     x28, x20
        b.hs    .Lgx_done
        ADDR    x9, gmc_mcnt
        ldr     x9, [x9]
        ldr     w10, [x9, x28, lsl #2]          // first entry
        add     x11, x28, #1
        ldr     w11, [x9, x11, lsl #2]
        subs    x11, x11, x10
        b.eq    .Lgx_next
        stp     x10, x11, [sp, #88]             // first, n_e
        // the rows' xe as vectors 0 .. n_e - 1
        mov     x21, #0
9:
        ldr     x10, [sp, #88]
        ADDR    x9, gmc_mlst
        ldr     x9, [x9]
        add     x10, x10, x21
        ldr     w10, [x9, x10, lsl #2]
        lsr     x10, x10, #4                    // b
        mul     x10, x10, x25
        ADDR    x9, gmc_mxe
        ldr     x9, [x9]
        add     x0, x9, x10, lsl #2
        mov     x1, x25
        mov     x2, x21
        ldr     x3, [sp, #96]
        bl      q8b_quant
        add     x21, x21, #1
        ldr     x9, [sp, #96]
        cmp     x21, x9
        b.lo    9b
        ldrb    w0, [x27, #LT_MOE_WT_GU]
        bl      matmul_set_wq4
        ADDR    x9, q8b_out                     // gate | up of slot i at gmc_mh + i 2F
        ADDR    x10, gmc_mh
        ldr     x10, [x10]
        lsl     x11, x22, #3
        mov     x12, #0
        ldr     x13, [sp, #96]
10:
        madd    x14, x12, x11, x10
        str     x14, [x9, x12, lsl #3]
        add     x12, x12, #1
        cmp     x12, x13
        b.lo    10b
        ADDR    x9, q8b_n
        str     x13, [x9]
        ldr     x0, [x27, #LT_MOE_GU]
        madd    x0, x28, x23, x0
        mov     x1, #0
        mov     x2, x10
        lsl     x3, x22, #1
        mov     x4, x25
        bl      tp_matmul_q8_0
        ADDR    x9, q8b_n
        str     xzr, [x9]
        // h_i = gelu(gate_i) * up_i, quantized as vector i
        mov     x21, #0
11:
        ADDR    x9, gmc_mh
        ldr     x9, [x9]
        mul     x10, x21, x22
        add     x0, x9, x10, lsl #3
        add     x1, x0, x22, lsl #2
        mov     x2, x22
        bl      gm_gelu_mul
        ADDR    x9, gmc_mh
        ldr     x9, [x9]
        mul     x10, x21, x22
        add     x0, x9, x10, lsl #3
        mov     x1, x22
        mov     x2, x21
        ldr     x3, [sp, #96]
        bl      q8b_quant
        add     x21, x21, #1
        ldr     x9, [sp, #96]
        cmp     x21, x9
        b.lo    11b
        ldrb    w0, [x27, #LT_MOE_WT_DOWN]
        bl      matmul_set_wq4
        // y of slot i straight into its row's rank slot b * k + j of gmc_mys
        ADDR    x9, q8b_out
        ADDR    x10, gmc_mlst
        ldr     x10, [x10]
        ldr     x11, [sp, #88]
        ADDR    x12, gmc_mys
        ldr     x12, [x12]
        ADDR    x13, g_gm_nk
        ldr     x13, [x13]
        mov     x14, #0
12:
        add     x15, x11, x14
        ldr     w15, [x10, x15, lsl #2]
        lsr     x16, x15, #4
        and     x15, x15, #15
        madd    x16, x16, x13, x15
        mul     x16, x16, x25
        add     x16, x12, x16, lsl #2
        str     x16, [x9, x14, lsl #3]
        add     x14, x14, #1
        ldr     x15, [sp, #96]
        cmp     x14, x15
        b.lo    12b
        ADDR    x9, q8b_n
        ldr     x10, [sp, #96]
        str     x10, [x9]
        ldr     x0, [x27, #LT_MOE_DOWN]
        madd    x0, x28, x24, x0
        mov     x1, #0
        ADDR    x9, q8b_out
        ldr     x2, [x9]
        mov     x3, x25
        mov     x4, x22
        bl      tp_matmul_q8_0
        ADDR    x9, q8b_n
        str     xzr, [x9]
        // y *= scale[e], then w of its (row, rank)
        mov     x21, #0
13:
        ldr     x10, [sp, #88]
        ADDR    x9, gmc_mlst
        ldr     x9, [x9]
        add     x10, x10, x21
        ldr     w10, [x9, x10, lsl #2]
        str     x10, [sp, #104]
        lsr     x11, x10, #4
        and     x10, x10, #15
        ADDR    x12, g_gm_nk
        ldr     x12, [x12]
        madd    x11, x11, x12, x10
        mul     x11, x11, x25
        ADDR    x9, gmc_mys
        ldr     x9, [x9]
        add     x0, x9, x11, lsl #2
        str     x0, [sp, #88 + 8 + 8]           // (reuses slot +104 after the read)
        ldr     x9, [x27, #LT_GM_DS]
        ldr     w2, [x9, x28, lsl #2]
        mov     x1, x25
        bl      gm_scale
        ldr     x0, [sp, #104]
        ldr     x10, [sp, #88]
        ADDR    x9, gmc_mlst
        ldr     x9, [x9]
        add     x10, x10, x21
        ldr     w10, [x9, x10, lsl #2]
        ADDR    x9, gmc_mw
        ldr     x9, [x9]
        ldr     w2, [x9, x10, lsl #2]
        mov     x1, x25
        bl      gm_scale
        add     x21, x21, #1
        ldr     x9, [sp, #96]
        cmp     x21, x9
        b.lo    13b
.Lgx_next:
        add     x28, x28, #1
        b       .Lgx_e
.Lgx_done:
        mov     w0, #0
        bl      matmul_set_wq4
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x26, x27, [sp, #64]
        ldr     x28, [sp, #80]
        ldp     x29, x30, [sp], #112
        ret
        .size gm_xchunk, . - gm_xchunk

// ----------------------------------------------------------------------------
// gm_phase(x0 row b): one row's work between gemma_chunk's matmuls, as
// gemma_forward does it for one token (x86 gm_phase; gmp_op, gmp_w1, gmp_w2):
//   GMP_NQ  xb = rmsnorm(x, w1), quantized
//   GMP_AO  the attention row quantized
//   GMP_PN  xb = rmsnorm(xb, w1); x += xb; xb = rmsnorm(x, w2), quantized
//   GMP_GE  gate = gelu(gate) * up, quantized
//   GMP_PS  xb = rmsnorm(xb, w1); x += xb; x *= *w2
//   GMP_RP  gm_prep of the row (gmp_ent)
// Run by tfb_phase_one (PH_GM) on the pool's threads, a row each.
// ----------------------------------------------------------------------------
        .type gm_phase, %function
gm_phase:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x19, g_ctx
        mov     x20, x0
        ldr     x9, [x19, #CTX_DIM]
        mul     x9, x9, x20
        ADDR    x10, gmc_x
        ldp     x21, x22, [x10]                 // gmc_x, gmc_xb
        add     x21, x21, x9, lsl #2            // x_b
        add     x22, x22, x9, lsl #2            // xb_b
        ADDR    x9, gmp_op
        ldr     w9, [x9]
        cmp     w9, #GMP_RP
        b.eq    .Lgp_rp
        cmp     w9, #GMP_AO
        b.eq    .Lgp_ao
        cmp     w9, #GMP_GE
        b.eq    .Lgp_ge
        cmp     w9, #GMP_XQ
        b.eq    .Lgp_xq
        cmp     w9, #GMP_PG
        b.eq    .Lgp_pg
        cmp     w9, #GMP_PF
        b.eq    .Lgp_pf
        cmp     w9, #GMP_MR
        b.eq    .Lgp_mr
        cmp     w9, #GMP_MC
        b.eq    .Lgp_mc
        ADDR    x10, gmp_w1
        ldr     x2, [x10]
        cmp     w9, #GMP_NQ
        b.eq    .Lgp_nq
        mov     x0, x22                         // GMP_PN, GMP_PS, GMP_PA, GMP_PL
        mov     x1, x22
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        mov     x0, x21
        mov     x1, x22
        ldr     x2, [x19, #CTX_DIM]
        bl      vec_add_avx2
        ADDR    x10, gmp_w2
        ldr     x2, [x10]
        ADDR    x9, gmp_op
        ldr     w9, [x9]
        cmp     w9, #GMP_PS
        b.eq    .Lgp_ps
        cmp     w9, #GMP_PL
        b.eq    .Lgp_ps
        cmp     w9, #GMP_PA
        b.eq    .Lgp_ret
.Lgp_nq:
        mov     x0, x22
        mov     x1, x21
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        mov     x0, x22
        ldr     x1, [x19, #CTX_DIM]
        b       .Lgp_quant
.Lgp_rp:
        ADDR    x9, gmp_ent
        ldr     x0, [x9]
        ldp     x2, x1, [x9, #8]                // layer, pos0
        add     x1, x1, x20
        ldr     x10, [x9, #32]
        ADDR    x11, gmc_qkv
        ldr     x11, [x11]
        madd    x3, x10, x20, x11
        ldr     x10, [x9, #40]
        ADDR    x11, gmc_rope
        ldr     x11, [x11]
        madd    x4, x10, x20, x11
        ldr     x10, [x9, #24]
        add     x4, x4, x10
        ldr     x10, [x19, #CTX_HEAD_DIM]
        lsr     x10, x10, #1
        add     x5, x4, x10, lsl #2
        bl      gm_prep
        b       .Lgp_ret
.Lgp_ps:
        ldr     w2, [x2]
        mov     x0, x21
        ldr     x1, [x19, #CTX_DIM]
        bl      gm_scale
        b       .Lgp_ret
.Lgp_ao:
        ldr     x9, [x19, #CTX_N_HEADS]
        ADDR    x10, g_gm_hdg
        ldr     x10, [x10]
        mul     x9, x9, x10
        mul     x9, x9, x20
        ADDR    x10, gmc_att
        ldr     x10, [x10]
        add     x0, x10, x9, lsl #2
        ldr     x1, [x19, #CTX_Q_DIM]
        b       .Lgp_quant
.Lgp_ge:
        ldr     x9, [x19, #CTX_HIDDEN_DIM]
        mul     x10, x9, x20
        ADDR    x11, gmc_gu
        ldr     x11, [x11]
        add     x21, x11, x10, lsl #3           // the row's gate | up
        ADDR    x9, gmp_hid
        ldr     x9, [x9]
        mov     x0, x21
        add     x1, x21, x9, lsl #2
        mov     x2, x9
        bl      gm_gelu_mul
        mov     x0, x21
        ADDR    x9, gmp_hid
        ldr     x1, [x9]
        b       .Lgp_quant
.Lgp_xq:                                        // x quantized as it is
        mov     x0, x21
        ldr     x1, [x19, #CTX_DIM]
        b       .Lgp_quant
.Lgp_pg:                                        // g = gelu(g) * pin_l, quantized
        ADDR    x9, g_gm_ple
        ldr     x9, [x9]
        mul     x10, x9, x20
        ADDR    x11, gm_pg
        ldr     x11, [x11]
        add     x21, x11, x10, lsl #2
        ldr     x10, [x19, #CTX_N_LAYERS]
        mul     x10, x10, x20
        ADDR    x11, gmp_lay
        ldr     x11, [x11]
        add     x10, x10, x11
        mul     x10, x10, x9
        ADDR    x11, gm_pin
        ldr     x11, [x11]
        add     x1, x11, x10, lsl #2
        mov     x0, x21
        mov     x2, x9
        bl      gm_gelu_mul
        mov     x0, x21
        ADDR    x9, g_gm_ple
        ldr     x1, [x9]
        b       .Lgp_quant
.Lgp_pf:                                        // the row's per-layer inputs
        ADDR    x9, g_gm_ple
        ldr     x9, [x9]
        ldr     x10, [x19, #CTX_N_LAYERS]
        mul     x10, x10, x9
        mul     x10, x10, x20
        ADDR    x11, gm_pin
        ldp     x0, x1, [x11]                   // gm_pin, gm_ptmp
        add     x0, x0, x10, lsl #2
        add     x1, x1, x10, lsl #2
        ADDR    x9, gmp_tok
        ldr     x9, [x9]
        ldr     w2, [x9, x20, lsl #2]
        bl      gm_ple_fin
        b       .Lgp_ret
.Lgp_mr:                                        // the row's route and experts' input
        ldr     x10, [x19, #CTX_DIM]
        mul     x10, x10, x20
        lsl     x10, x10, #2
        ADDR    x9, gmc_mxr
        ldr     x2, [x9]
        add     x2, x2, x10                     // xr
        ldr     x7, [x9, #8]
        add     x7, x7, x10                     // xe
        ldr     x3, [x9, #24]                   // gmc_mlg
        ADDR    x11, g_gm_ne
        ldr     x11, [x11]
        mul     x11, x11, x20
        add     x3, x3, x11, lsl #2
        lsl     x11, x20, #6
        ldr     x4, [x9, #32]
        add     x4, x4, x11                     // sel
        ldr     x5, [x9, #40]
        add     x5, x5, x11                     // w
        ldr     x6, [x9, #48]
        add     x6, x6, x11                     // lv
        mov     x1, x21
        ADDR    x9, gmp_ent
        ldr     x0, [x9]
        bl      gm_moe_rt
        b       .Lgp_ret
.Lgp_mc:                                        // xb += rmsnorm(sum of the k outputs, w2),
        ADDR    x9, g_gm_nk                     // xb = rmsnorm(xb, w1) first
        ldr     x9, [x9]
        ldr     x10, [x19, #CTX_DIM]
        mul     x11, x10, x20
        mul     x11, x11, x9
        ADDR    x12, gmc_mys
        ldr     x12, [x12]
        add     x21, x12, x11, lsl #2           // the row's rank-0 output: the sum
        mov     x11, #1
1:
        ADDR    x9, g_gm_nk
        ldr     x9, [x9]
        cmp     x11, x9
        b.hs    2f
        mov     x22, x11                        // (x22 is set again below)
        ldr     x10, [x19, #CTX_DIM]
        mul     x12, x10, x11
        mov     x0, x21
        add     x1, x21, x12, lsl #2
        mov     x2, x10
        bl      vec_add_avx2
        mov     x11, x22
        add     x11, x11, #1
        b       1b
2:
        mov     x0, x21
        mov     x1, x21
        ADDR    x9, gmp_w2
        ldr     x2, [x9]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        ldr     x10, [x19, #CTX_DIM]            // xb_b again (x22 was overwritten)
        mul     x10, x10, x20
        ADDR    x9, gmc_xb
        ldr     x22, [x9]
        add     x22, x22, x10, lsl #2
        mov     x0, x22
        mov     x1, x22
        ADDR    x9, gmp_w1
        ldr     x2, [x9]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        mov     x0, x22
        mov     x1, x21
        ldr     x2, [x19, #CTX_DIM]
        bl      vec_add_avx2
        b       .Lgp_ret
.Lgp_quant:
        mov     x2, x20
        ADDR    x9, tfb_n
        ldr     x3, [x9]
        bl      q8b_quant
.Lgp_ret:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size gm_phase, . - gm_phase

        .section .rodata
        .balign 16
gm_ones:  .rept 512
        .float  1.0
        .endr
gm_kc:  .float  1.5957691216057308              // k1 = 2 sqrt(2 / pi)
        .float  0.07135481627159595             // k2 = 0.044715 k1
gm_e_mem: .ascii "error: not enough memory for the Gemma 4 global layers' buffers\n"
gm_e_mem_end:

        .bss
        .balign 8
g_gm_on:      .skip 8                           // 1: a gemma4 model (gguf.s; model_init clears it)
g_gm_hdg:     .skip 8                           // the global layers' head width and KV heads
g_gm_kvg:     .skip 8                           // (g_gm_kvg follows g_gm_hdg: gemma_forward)
g_gm_win:     .skip 8                           // attention.sliding_window
g_gm_ropeff:  .skip 8                           // rope_freqs.weight (g_gm_hdg / 2 divisors)
g_gm_softcap: .skip 4                           // final_logit_softcapping (f32 bits), 0: none
g_gm_thetag:  .skip 4                           // rope.freq_base (f32 bits)
g_gm_emb:     .skip 4                           // sqrt(dim) (f32 bits)
g_gm_embq4:   .skip 4                           // the embedding's rows: 0 Q8_0, 2 Q4_K (gguf.s)
g_gm_ready:   .skip 4                           // gm_setup done for this model
gm_save:      .skip 96
gm_sz:        .skip 32
gm_q:         .skip 8                           // gm_setup: these six in this order
gm_att:       .skip 8
gm_scr:       .skip 8
gm_inv:       .skip 8
gm_cos:       .skip 8
gm_sin:       .skip 8
gmc_x:        .skip 8                           // gemma_chunk's rows (gm_setup): these
gmc_xb:       .skip 8                           // six in this order
gmc_qkv:      .skip 8
gmc_att:      .skip 8
gmc_gu:       .skip 8
gmc_rope:     .skip 8
gmc_sz:       .skip 32
gmp_ent:      .skip 48                          // gm_phase GMP_RP: layer entry, layer, pos0, RoPE offset, row bytes
gmp_op:       .skip 8                           // gm_phase: the step, its weights
gmp_w1:       .skip 8
gmp_w2:       .skip 8
gmp_hid:      .skip 8                           // gm_phase: the layer's feed-forward width, the layer
gmp_lay:      .skip 8
gmp_tok:      .skip 8                           // the chunk's tokens
g_gm_s:       .skip 8                           // layers with a KV cache of their own (S; the rest: GMF_SH)
g_gm_kva:     .skip 8                           // a layer's KV place, in sliding-layer KV heads (these six
g_gm_ne:      .skip 8                           // in this order: gguf.s): experts (0: none), per token,
g_gm_nk:      .skip 8                           // their width (26B-A4B)
g_gm_nf:      .skip 8
g_gm_ple:     .skip 8                           // per-layer embedding width (0: none; E2B, E4B)
g_gm_plemb:   .skip 8                           // per_layer_token_embd: plain Q8_0 rows of layers * ple
g_gm_plprj:   .skip 8                           // per_layer_model_proj: layers * ple rows of dim
g_gm_plnrm:   .skip 8                           // per_layer_proj_norm [ple]
g_gm_plwt:    .skip 8                           // per_layer_model_proj's weight type
gm_kvlr:      .skip 8                           // a layer's KV place: rows of max_seq (g_gm_kva * head_dim)
gm_pin:       .skip 8                           // E2B / E4B (gm_setup2): the layers' inputs (layers * ple, per row)
gm_ptmp:      .skip 8                           //   a row of per_layer_token_embd (per row)
gm_plw:       .skip 8                           //   per_layer_proj_norm / sqrtf(2)
gm_pg:        .skip 8                           //   a layer's gate (ple, per row)
gm_peps:      .skip 4                           //   eps / (1 / sqrtf(dim))^2
gm_ptsc:      .skip 4                           //   sqrtf(ple) / sqrtf(2)
gm_rdim:      .skip 4                           // 26B-A4B: 1 / sqrtf(dim)
gm_ws:        .skip 4                           //   S, gm_route's sum
gm_onesd:     .skip 8                           //   dim ones (the router's RMSNorm has no weight)
gm_xr:        .skip 8                           //   the router's input
gm_xe:        .skip 8                           //   the experts' input
gm_y:         .skip 8                           //   an expert's output
gm_mo:        .skip 8                           //   their weighted sum
gm_lg:        .skip 8                           //   the router's logits
gm_hb:        .skip 8                           //   an expert's gate | up (2F)
gm_sel:       .skip 4 * GM_MAX_KX               //   the selected experts in rank order, their
gm_lv:        .skip 4 * GM_MAX_KX               //   logits, their weights
gm_w:         .skip 4 * GM_MAX_KX
gm_hall:      .skip 8                           // decode: the k experts' gate | up (gm_setup2)
gmj_rt:       .skip 8                           // gm_range's jobs: the router, the experts' gate | up
gmj_egu:      .skip 8                           // rows, bytes of an expert's (these two in this order)
gmj_rsgu:     .skip 8
gmc_mxr:      .skip 8                           // chunks (per row; gm_setup2, these eleven in
gmc_mxe:      .skip 8                           // this order): the router's input, the experts'
gmc_mys:      .skip 8                           // input, the k outputs (rank order), the logits,
gmc_mlg:      .skip 8                           // the route (sel, w, lv: 16 each), gate | up (per
gmc_msel:     .skip 8                           // slot), the list of (row, rank) by expert, its
gmc_mw:       .skip 8                           // offsets, cursors
gmc_mlv:      .skip 8
gmc_mh:       .skip 8
gmc_mlst:     .skip 8
gmc_mcnt:     .skip 8
gmc_mcur:     .skip 8
        .text

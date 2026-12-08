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
        ldr     x9, [x19, #CTX_N_HEADS]
        mul     x10, x9, x20                    // q rows
        ldr     x11, [x19, #CTX_N_KV_HEADS]
        ldr     x12, [x19, #CTX_HEAD_DIM]
        mul     x11, x11, x12                   // KV rows (the larger)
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
        ldr     x9, [x19, #CTX_N_HEADS]
        mul     x10, x9, x20                    // q rows
        ldr     x11, [x19, #CTX_N_KV_HEADS]
        ldr     x12, [x19, #CTX_HEAD_DIM]
        mul     x11, x11, x12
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
        ldr     x3, [x19, #CTX_HIDDEN_DIM]
        add     x3, x3, x3
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        ldr     x0, [x19, #CTX_BUF_GATE]
        ldr     x1, [x19, #CTX_BUF_UP]
        ldr     x2, [x19, #CTX_HIDDEN_DIM]
        bl      gm_gelu_mul
        SET_WT  LT_WT_DOWN                       // Q8_0 or Q4_K rows
        ldr     x0, [x27, #LT_SLOT + 5*8]
        ldr     x1, [x19, #CTX_BUF_GATE]
        ldr     x2, [x19, #CTX_BUF_XB]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [x19, #CTX_HIDDEN_DIM]
        bl      tp_matmul_q8_0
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

        // K, V at cache[l, kv_h, pos]: layer place l * max_seq * header KV rows
        ldr     x9, [sp, #GF_L]
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x10
        ldr     x10, [x20, #GMS_KVD]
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
        ldr     x10, [x19, #CTX_MAX_SEQ]        // the layer's place in the cache:
        mul     x0, x2, x10                     // l * max_seq * header KV rows
        ADDR    x10, gm_save
        ldr     x10, [x10, #GMS_KVD]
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
        ldr     x11, [x19, #CTX_N_KV_HEADS]
        ldr     x12, [x19, #CTX_HEAD_DIM]
        mul     x11, x11, x12                   // KV rows of the sliding ones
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

        str     xzr, [sp, #GC_L]
        ldr     x27, [x19, #CTX_LAYER_TAB]
.Lgc_layer:
        ldr     x9, [sp, #GC_L]
        ldr     x10, [x19, #CTX_N_LAYERS]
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
        SET_WT  LT_WT_GU                       // Q8_0 or Q4_K rows
        ldr     x0, [x27, #LT_SLOT + 4*8]
        ldr     x3, [x19, #CTX_HIDDEN_DIM]
        add     x3, x3, x3
        ldr     x4, [x19, #CTX_DIM]
        ADDR    x9, gmc_gu
        ldr     x5, [x9]
        lsl     x6, x3, #2
        bl      .Lgc_mm
        GC_RUN  GMP_GE
        SET_WT  LT_WT_DOWN                       // Q8_0 or Q4_K rows
        ldr     x0, [x27, #LT_SLOT + 5*8]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [x19, #CTX_HIDDEN_DIM]
        ADDR    x9, gmc_xb
        ldr     x5, [x9]
        lsl     x6, x3, #2
        bl      .Lgc_mm
        GC_W1   10
        GC_W2   11
        GC_RUN  GMP_PS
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
        ADDR    x10, gmp_w1
        ldr     x2, [x10]
        cmp     w9, #GMP_NQ
        b.eq    .Lgp_nq
        mov     x0, x22                         // GMP_PN, GMP_PS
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
        mov     x0, x21
        add     x1, x21, x9, lsl #2
        mov     x2, x9
        bl      gm_gelu_mul
        mov     x0, x21
        ldr     x1, [x19, #CTX_HIDDEN_DIM]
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
        .text

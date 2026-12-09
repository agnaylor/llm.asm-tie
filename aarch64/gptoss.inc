// ============================================================================
// gptoss.inc -- OpenAI's gpt-oss (GGUF gpt-oss: gpt-oss-20b, gpt-oss-120b),
// text only, in the ARM engine; included by transformer.s. The x86 engine's
// shared/gptoss.inc, operation for operation (exact mode is the same bytes).
// llama.cpp's gpt-oss graph (src/models/openai-moe.cpp):
//
//   x = embedding row
//   per layer (sliding-window when the layer is even: llama.cpp's pattern 2)
//     h = rmsnorm(x, attn_norm)
//     q, k, v = W h + biases; NeoX RoPE of q and k with YaRN (go_setup)
//     a = softmax over the positions and the head's sink of (q k) / sqrt(hd),
//         times v: pos - window + 1 .. pos on a sliding layer, else 0 .. pos
//     x = x + (W_o a + b_o)
//     h = rmsnorm(x, post_attention_norm)
//     logits_e = router_e . h + b_e (F32); the top k (larger first, then the
//     lower id); w = softmax of their logits
//     x = x + sum_e w_e (W_down_e swiglu_oai(W_gate_e h + bg_e,
//         W_up_e h + bu_e) + bd_e), the experts in ascending id
//   logits = W_out rmsnorm(x, output_norm)
//
// swiglu_oai(g, u) = min(g, 7) / (1 + exp(-1.702 min(g, 7))) * (clamp(u,
// -7, 7) + 1). Attention: ga_attend with g_att_lo (the window) and
// g_att_sink (the sinks: transformer.s), single-head items. The KV cache has
// the header's shape for every layer. Weights: gguf.s .Lgp_go (Q8_0 rows,
// MXFP4 rows for the experts: weight type 5, mx.inc). g_gm_on = 2 selects
// this file (transformer_forward, tfb_prefill). One sequence; prompts in
// chunks of up to GM_CB tokens (gptoss_chunk), each row the bytes it gets
// one token at a time.
// Layer table: slots 0 attn_norm, 1 post_attention_norm, 2 q | k | v, 3
// attn_output, 4 gate biases [E][F], 5 up biases, 6 / 7 / 9 q / k / v biases,
// 8 down biases [E][dim], 10 sinks, 11 the attn_output bias; LT_MOE_ROUTER,
// LT_MOE_SHG (the router's bias), LT_MOE_GU, LT_MOE_DOWN; LT_GO_FL.
// ============================================================================
        .global g_go_win, g_go_yarn, g_go_ready

        .equ    GO_ROWS,        8                 // rows per item of the experts' jobs
        .equ    GO_JOB,         4               // gqa_attn_range's packed argument for go_range
        .equ    GO_NB,          17              // go_setup's buffers:
        .equ    GOB_INV,        0               //   YaRN inverse frequencies (f64 [hd / 2])
        .equ    GOB_GU,         1               //   gate | up of the k experts (f32 [K][2F])
        .equ    GOB_Y,          2               //   their down outputs (f32 [K][dim])
        .equ    GOB_QH,         3               //   h quantized per expert (VS(F) bytes each)
        .equ    GOB_CX,         4               //   a chunk's x, xb (f32 [GM_CB][dim])
        .equ    GOB_CXB,        5
        .equ    GOB_CQKV,       6               //   q | k | v (f32 [GM_CB][q + 2 kv])
        .equ    GOB_CATT,       7               //   attention (f32 [GM_CB][q])
        .equ    GOB_CROPE,      8               //   cos | sin (f32 [GM_CB][hd])
        .equ    GOB_CLG,        9               //   router logits (f32 [GM_CB][E])
        .equ    GOB_CSEL,       10              //   experts (u32 [GM_CB][K]), rank order
        .equ    GOB_CW,         11              //   their weights (f32 [GM_CB][K])
        .equ    GOB_CPT,        12              //   pairs by expert: token, index in CW
        .equ    GOB_CPW,        13
        .equ    GOB_CACC,       14              //   the experts' sum (f32 [GM_CB][dim])
        .equ    GOB_CGU,        15              //   an expert's gate | up (f32 [GM_CB][2F])
        .equ    GOB_CY,         16              //   its down outputs (f32 [GM_CB][dim])
        // go_job (go_moe before each dispatch; go_range reads it)
        .equ    GJ_W,           0               // the rows (kind 0: gate | up; kind 1: down)
        .equ    GJ_RS,          8               // bytes of a row
        .equ    GJ_F,           16
        .equ    GJ_E,           24
        .equ    GJ_DIM,         32
        .equ    GJ_FN,          40              // kind 1: the one-vector kernel (q8_xfn)
        .equ    GJ_NB,          48              // items per expert slot

        .text

// go_rs(x0 K, w1 weight type) -> x0 = bytes of a row of K weights (Q8_0: K +
// K/16; MXFP4 (5): K/2 + K/32). Leaf.
        .type go_rs, %function
go_rs:
        cmp     w1, #5
        b.eq    1f
        add     x0, x0, x0, lsr #4
        ret
1:
        lsr     x9, x0, #1
        add     x0, x9, x0, lsr #5
        ret
        .size go_rs, . - go_rs

// go_setup: once per model (g_go_ready): the buffers (one mapping), the YaRN
// inverse frequencies and the cos / sin scale (as x86 go_setup, operation for
// operation). -> x0 = 0, or -1: no memory.
//   inv_i = theta^(-2i / hd) (init_rope_freqs); with YaRN (factor f,
//   original context n, betas bf, bs; llama.cpp's ext_factor 1):
//   corr(b) = hd ln(n / (b 2 pi)) / (2 ln theta); lo = max(0, floor(corr(bf))),
//   hi = min(hd - 1, ceil(corr(bs))); t_i = clamp((i - lo) / max(0.001, hi -
//   lo), 0, 1); ramp = 1 - t; inv_i *= (1/f) (1 - ramp) + ramp; scale =
//   (float)(1 + 0.1 ln f) (ggml's mscale with attn_factor 1), all in double.
        .type go_setup, %function
go_setup:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     d8, d9, [sp, #64]
        stp     d10, d11, [sp, #80]
        ADDR    x19, g_ctx
        ldr     x20, [x19, #CTX_HEAD_DIM]
        ldr     w21, [x19, #CTX_MOE_K]
        ldr     w22, [x19, #CTX_MOE_F]
        ldr     x23, [x19, #CTX_DIM]
        ADDR    x24, go_sz
        lsl     x9, x20, #2                     // inv: hd / 2 doubles
        str     x9, [x24, #(GOB_INV * 8)]
        mul     x9, x21, x22
        lsl     x9, x9, #3                      // gu
        str     x9, [x24, #(GOB_GU * 8)]
        mul     x9, x21, x23
        lsl     x9, x9, #2                      // y
        str     x9, [x24, #(GOB_Y * 8)]
        add     x9, x22, x22, lsr #1
        sub     x9, x9, x22, lsr #3             // VS(F) = 11 F / 8
        mul     x9, x9, x21
        str     x9, [x24, #(GOB_QH * 8)]
        lsl     x9, x23, #2 + GM_CB_SHIFT       // x, xb
        str     x9, [x24, #(GOB_CX * 8)]
        str     x9, [x24, #(GOB_CXB * 8)]
        str     x9, [x24, #(GOB_CACC * 8)]
        str     x9, [x24, #(GOB_CY * 8)]
        ldr     x10, [x19, #CTX_Q_DIM]
        ldr     x11, [x19, #CTX_KV_DIM]
        add     x9, x10, x11, lsl #1
        lsl     x9, x9, #2 + GM_CB_SHIFT        // q | k | v
        str     x9, [x24, #(GOB_CQKV * 8)]
        lsl     x9, x10, #2 + GM_CB_SHIFT       // attention
        str     x9, [x24, #(GOB_CATT * 8)]
        lsl     x9, x20, #2 + GM_CB_SHIFT       // cos | sin
        str     x9, [x24, #(GOB_CROPE * 8)]
        ldr     w10, [x19, #CTX_MOE_E]
        lsl     x9, x10, #2 + GM_CB_SHIFT       // router logits
        str     x9, [x24, #(GOB_CLG * 8)]
        lsl     x9, x21, #2 + GM_CB_SHIFT       // per pair
        str     x9, [x24, #(GOB_CSEL * 8)]
        str     x9, [x24, #(GOB_CW * 8)]
        str     x9, [x24, #(GOB_CPT * 8)]
        str     x9, [x24, #(GOB_CPW * 8)]
        lsl     x9, x22, #3 + GM_CB_SHIFT       // gate | up
        str     x9, [x24, #(GOB_CGU * 8)]
        mov     x0, #0
        mov     x10, #0
1:
        ldr     x9, [x24, x10, lsl #3]
        add     x9, x9, #4095
        and     x9, x9, #~4095
        str     x9, [x24, x10, lsl #3]
        add     x0, x0, x9
        add     x10, x10, #1
        cmp     x10, #GO_NB
        b.lo    1b
        bl      sys_mmap_anon
        tbnz    x0, #63, 9f
        cbz     x0, 9f
        ADDR    x9, go_buf
        mov     x10, #0
2:
        str     x0, [x9, x10, lsl #3]
        ldr     x11, [x24, x10, lsl #3]
        add     x0, x0, x11
        add     x10, x10, #1
        cmp     x10, #GO_NB
        b.lo    2b

        // RoPE: theta^(-2i / hd), then YaRN's mix per frequency
        ADDR    x9, go_buf
        ldr     x0, [x9, #(GOB_INV * 8)]
        mov     x1, x20
        ldr     s0, [x19, #CTX_ROPE_THETA]
        bl      init_rope_freqs
        fmov    s0, #1.0
        ADDR    x9, g_go_yarn
        ldr     x10, [x9]                       // scaling type: 0 none, 1 yarn
        cbz     x10, 8f
        ldr     s0, [x19, #CTX_ROPE_THETA]
        fcvt    d0, s0
        bl      log_f64
        fadd    d8, d0, d0                      // 2 ln theta
        ADDR    x9, g_go_yarn
        ldr     s0, [x9, #24]                   // beta fast
        bl      .Lgs_corr
        frintm  d9, d0                          // lo = floor
        ADDR    x9, g_go_yarn
        ldr     s0, [x9, #32]                   // beta slow
        bl      .Lgs_corr
        frintp  d10, d0                         // hi = ceil
        movi    d0, #0
        fcmp    d9, d0                          // lo < 0: 0
        fcsel   d9, d0, d9, mi
        sub     x9, x20, #1
        scvtf   d0, x9
        fcmp    d10, d0                         // hi > hd - 1: hd - 1
        fcsel   d10, d0, d10, gt
        fsub    d10, d10, d9                    // span
        ADDR    x9, go_c
        ldr     d0, [x9]                        // 0.001
        fcmp    d10, d0
        fcsel   d10, d0, d10, mi
        ADDR    x9, g_go_yarn
        ldr     s0, [x9, #8]                    // factor
        fcvt    d11, s0
        fmov    d0, #1.0
        fdiv    d11, d0, d11                    // fs = 1 / factor
        ADDR    x9, go_buf
        ldr     x10, [x9, #(GOB_INV * 8)]
        lsr     x11, x20, #1
        mov     x12, #0
        fmov    d3, #1.0
        movi    d4, #0
3:
        scvtf   d0, x12
        fsub    d0, d0, d9
        fdiv    d0, d0, d10                     // t
        fcmp    d0, d4
        fcsel   d0, d4, d0, mi                  // t < 0: 0
        fcmp    d0, d3
        fcsel   d0, d3, d0, gt                  // t > 1: 1
        fsub    d1, d3, d0                      // ramp
        fsub    d2, d3, d1                      // 1 - ramp
        fmul    d2, d11, d2                     // fs (1 - ramp)
        fadd    d2, d2, d1                      // + ramp
        ldr     d0, [x10, x12, lsl #3]
        fmul    d0, d0, d2
        str     d0, [x10, x12, lsl #3]
        add     x12, x12, #1
        cmp     x12, x11
        b.lo    3b
        ADDR    x9, g_go_yarn
        ldr     s0, [x9, #8]
        fcvt    d0, s0
        bl      log_f64                         // ln factor
        ADDR    x9, go_c
        ldr     d1, [x9, #8]                    // 0.1
        fmul    d0, d0, d1
        fmov    d1, #1.0
        fadd    d0, d0, d1
        fcvt    s0, d0
8:
        ADDR    x9, go_ms
        str     s0, [x9]
        ADDR    x9, g_go_ready
        mov     w10, #1
        str     w10, [x9]
        mov     x0, #0
        b       7f
9:
        mov     x0, #-1
7:
        ldp     d10, d11, [sp, #80]
        ldp     d8, d9, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
// corr(s0 beta) -> d0 = hd ln(n / (beta 2 pi)) / (2 ln theta); d8 = 2 ln theta, x20 = hd
.Lgs_corr:
        stp     x29, x30, [sp, #-16]!
        fcvt    d0, s0
        ADDR    x9, go_c
        ldr     d1, [x9, #16]                   // 2 pi
        fmul    d0, d0, d1
        ADDR    x9, g_go_yarn
        ldr     x10, [x9, #16]                  // n
        ucvtf   d1, x10
        fdiv    d0, d1, d0
        bl      log_f64
        scvtf   d1, x20
        fmul    d0, d1, d0
        fdiv    d0, d0, d8
        ldp     x29, x30, [sp], #16
        ret
        .size go_setup, . - go_setup

// go_rope(x0 cos, x1 sin, x2 pos): the YaRN tables at pos (hd / 2 each),
// compute_rope_cs on go_setup's frequencies, then both times go_ms when it is
// not 1 (one multiply each).
        .type go_rope, %function
go_rope:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        mov     x4, x2
        ADDR    x9, go_buf
        ldr     x2, [x9, #(GOB_INV * 8)]
        ADDR    x9, g_ctx
        ldr     x3, [x9, #CTX_HEAD_DIM]
        lsr     x3, x3, #1
        bl      compute_rope_cs
        ADDR    x9, go_ms
        ldr     s0, [x9]
        fmov    s1, #1.0
        fcmp    s0, s1
        b.eq    2f
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_HEAD_DIM]
        lsl     x10, x10, #1                    // bytes of a table (hd / 2 floats)
        mov     x11, #0
1:
        ldr     q1, [x19, x11]
        ldr     q2, [x20, x11]
        fmul    v1.4s, v1.4s, v0.s[0]
        fmul    v2.4s, v2.4s, v0.s[0]
        str     q1, [x19, x11]
        str     q2, [x20, x11]
        add     x11, x11, #16
        cmp     x11, x10
        b.lo    1b
2:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size go_rope, . - go_rope

// go_emb(w0 token, x1 out): the token's embedding row as float32 (Q8_0 rows;
// an id with no row: zeros).
        .type go_emb, %function
go_emb:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x1, [sp, #16]
        ADDR    x9, g_ctx
        ldr     x2, [x9, #CTX_DIM]
        ldr     x10, [x9, #CTX_EMB_ROWS]
        mov     w11, w0
        cmp     x11, x10
        b.lo    1f
2:
        str     wzr, [x1], #4
        subs    x2, x2, #1
        b.ne    2b
        b       3f
1:
        ldr     w10, [x9, #CTX_SCALE_SHIFT]
        lsr     x4, x2, x10
        add     x4, x4, x2                      // dim + dim >> shift
        mov     w1, w0
        ldr     x0, [x9, #CTX_EMB_PTR]
        mov     w3, #0
        bl      emb_row
        ldr     x1, [sp, #16]
        ADDR    x9, g_ctx
        ldr     x2, [x9, #CTX_DIM]
        bl      dequant_row_q8_0
3:
        ldp     x29, x30, [sp], #32
        ret
        .size go_emb, . - go_emb

// go_act(x0 gate, x1 up, x2 gate bias, x3 up bias, x4 n): gate[i] =
// swiglu_oai(gate[i] + bg[i], up[i] + bu[i]), n a multiple of 8: g = gate +
// bg; u = up + bu; x = (g < 7) ? g : 7; y = (u < 7) ? u : 7; y = (y > -7) ?
// y : -7; e = expf(x * -1.702); out = (x / (1 + e)) * (y + 1), as x86
// go_act (vminps / vmaxps operand order, no fused multiply-add). State in
// v16-v23 (fast_expf_avx2 keeps v8-v23).
        .type go_act, %function
go_act:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        lsl     x23, x4, #2
        mov     x24, #0
        ADDR    x9, go_c
        add     x9, x9, #24
        ld1r    {v16.4s}, [x9], #4              // 7  (go_c + 24 ..)
        ld1r    {v17.4s}, [x9], #4              // -7
        ld1r    {v18.4s}, [x9]                  // -1.702
        fmov    v19.4s, #1.0
1:
        cmp     x24, x23
        b.hs    2f
        add     x9, x19, x24
        ldp     q20, q21, [x9]
        add     x9, x21, x24
        ldp     q0, q1, [x9]
        fadd    v20.4s, v20.4s, v0.4s           // g
        fadd    v21.4s, v21.4s, v1.4s
        add     x9, x20, x24
        ldp     q22, q23, [x9]
        add     x9, x22, x24
        ldp     q0, q1, [x9]
        fadd    v22.4s, v22.4s, v0.4s           // u
        fadd    v23.4s, v23.4s, v1.4s
        fcmgt   v0.4s, v16.4s, v20.4s           // x = (g < 7) ? g : 7
        fcmgt   v1.4s, v16.4s, v21.4s
        bif     v20.16b, v16.16b, v0.16b
        bif     v21.16b, v16.16b, v1.16b
        fcmgt   v0.4s, v16.4s, v22.4s           // y = (u < 7) ? u : 7
        fcmgt   v1.4s, v16.4s, v23.4s
        bif     v22.16b, v16.16b, v0.16b
        bif     v23.16b, v16.16b, v1.16b
        fcmgt   v0.4s, v22.4s, v17.4s           // y = (y > -7) ? y : -7
        fcmgt   v1.4s, v23.4s, v17.4s
        bif     v22.16b, v17.16b, v0.16b
        bif     v23.16b, v17.16b, v1.16b
        fmul    v0.4s, v20.4s, v18.4s           // x * -1.702
        fmul    v1.4s, v21.4s, v18.4s
        bl      fast_expf_avx2                  // e
        fadd    v0.4s, v0.4s, v19.4s            // 1 + e
        fadd    v1.4s, v1.4s, v19.4s
        fdiv    v0.4s, v20.4s, v0.4s            // x / (1 + e)
        fdiv    v1.4s, v21.4s, v1.4s
        fadd    v22.4s, v22.4s, v19.4s          // y + 1
        fadd    v23.4s, v23.4s, v19.4s
        fmul    v0.4s, v0.4s, v22.4s
        fmul    v1.4s, v1.4s, v23.4s
        add     x9, x19, x24
        stp     q0, q1, [x9]
        add     x24, x24, #32
        b       1b
2:
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size go_act, . - go_act

// go_pick(x0 logits [E]) -> go_sel / go_w (rank order), go_ord (the slots
// in ascending expert id), the --dump-experts record: top-k by (logit
// descending, id ascending), -0 as +0, NaN as -inf; e_j = (float)exp_f64(l_j
// - l_0), S their float sum in rank order, w_j = e_j / S (llama.cpp's
// SOFTMAX_WEIGHT gating). As x86 go_pick (moe.inc's moe_pick, steps 2-3).
        .type go_pick, %function
go_pick:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x24, x0
        ADDR    x19, g_ctx
        ldr     w20, [x19, #CTX_MOE_E]
        ldr     w21, [x19, #CTX_MOE_K]
        ADDR    x25, go_sel
        ADDR    x26, go_lv
        mov     x9, #0                          // e
        mov     x10, #0                         // entries
        fmov    s3, wzr
        mov     w11, #0xFF800000
        fmov    s4, w11
1:
        cmp     x9, x20
        b.hs    5f
        ldr     s0, [x24, x9, lsl #2]
        fcmp    s0, s0
        fcsel   s0, s4, s0, vs                  // NaN -> -inf
        fadd    s0, s0, s3                      // -0 -> +0
        cmp     x10, x21
        b.lo    2f
        sub     x12, x21, #1
        ldr     s1, [x26, x12, lsl #2]
        fcmp    s0, s1
        b.le    4f
        sub     x12, x21, #1
        b       3f
2:
        mov     x12, x10
        add     x10, x10, #1
3:
        cbz     x12, 31f
        sub     x13, x12, #1
        ldr     s1, [x26, x13, lsl #2]
        fcmp    s1, s0
        b.ge    31f
        str     s1, [x26, x12, lsl #2]
        ldr     w14, [x25, x13, lsl #2]
        str     w14, [x25, x12, lsl #2]
        mov     x12, x13
        b       3b
31:
        str     s0, [x26, x12, lsl #2]
        str     w9, [x25, x12, lsl #2]
4:
        add     x9, x9, #1
        b       1b
5:
        ADDR    x24, go_w
        mov     x22, #0
        fmov    s9, wzr                         // (d8, d9: the caller's; saved below)
        str     d9, [sp, #-16]!
        movi    d9, #0
6:
        ldr     s0, [x26, x22, lsl #2]
        ldr     s1, [x26]
        fsub    s0, s0, s1
        fcvt    d0, s0
        bl      exp_f64
        fcvt    s0, d0
        str     s0, [x24, x22, lsl #2]
        fadd    s9, s9, s0
        add     x22, x22, #1
        cmp     x22, x21
        b.lo    6b
        mov     x9, #0
7:
        ldr     s0, [x24, x9, lsl #2]
        fdiv    s0, s0, s9
        str     s0, [x24, x9, lsl #2]
        add     x9, x9, #1
        cmp     x9, x21
        b.lo    7b
        ldr     d9, [sp], #16
        ADDR    x9, g_moe_dump_fd               // --dump-experts (test hook)
        ldr     x0, [x9]
        cmp     x0, #0
        b.le    12f
        mov     x1, x25
        lsl     x2, x21, #2
        bl      sys_write_all
12:
        ADDR    x9, go_ord                      // slots in ascending id
        mov     x10, #0
8:
        mov     x11, x10
        ldr     w12, [x25, x10, lsl #2]
81:
        cbz     x11, 82f
        sub     x13, x11, #1
        ldr     w14, [x9, x13, lsl #2]
        ldr     w15, [x25, x14, lsl #2]
        cmp     w15, w12
        b.ls    82f
        str     w14, [x9, x11, lsl #2]
        mov     x11, x13
        b       81b
82:
        str     w10, [x9, x11, lsl #2]
        add     x10, x10, #1
        cmp     x10, x21
        b.lo    8b
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size go_pick, . - go_pick

// go_route(x0 entry, x1 x, x2 logits out): logits_e = (router_e . x) + b_e
// (dot_f32_avx2, then one add), e < E. Then go_pick.
        .type go_route, %function
go_route:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ADDR    x9, g_ctx
        ldr     w22, [x9, #CTX_MOE_E]
        ldr     x23, [x9, #CTX_DIM]
        mov     x24, #0
1:
        ldr     x0, [x19, #LT_MOE_ROUTER]
        mul     x9, x24, x23
        add     x0, x0, x9, lsl #2
        mov     x1, x20
        mov     x2, x23
        bl      dot_f32_avx2
        ldr     x9, [x19, #LT_MOE_SHG]
        ldr     s1, [x9, x24, lsl #2]
        fadd    s0, s0, s1
        str     s0, [x21, x24, lsl #2]
        add     x24, x24, #1
        cmp     x24, x22
        b.lo    1b
        mov     x0, x21
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        b       go_pick
        .size go_route, . - go_route

// go_moe(x0 entry): the FFN of one token, buf_xb in (post-normed) and out:
// routes; x quantized once; one pool job for the k experts' gate | up rows
// (blocks of GO_ROWS rows); per expert h = go_act(...) quantized (q8_quant_to);
// one pool job for their down rows (the build's one-vector kernel, q8_xfn),
// else one matmul each; out[r] = fma(w_e, y_e[r] + bd_e[r], ...) from 0, the
// experts in ascending id.
        .equ    GM_FRAME, 96
        .type go_moe, %function
go_moe:
        stp     x29, x30, [sp, #-GM_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_ctx
        mov     x27, x0
        ldr     w20, [x19, #CTX_MOE_E]
        ldr     w21, [x19, #CTX_MOE_K]
        ldr     w22, [x19, #CTX_MOE_F]
        ldr     x23, [x19, #CTX_DIM]
        ADDR    x28, go_job
        mov     x0, x27
        ldr     x1, [x19, #CTX_BUF_XB]
        ADDR    x2, go_lg
        bl      go_route
        ldr     x0, [x19, #CTX_BUF_XB]
        mov     x1, x23
        bl      quantize_x_q8_0
        ldrb    w0, [x27, #LT_MOE_WT_GU]
        bl      matmul_set_wq4
        ldr     x9, [x27, #LT_MOE_GU]
        str     x9, [x28, #GJ_W]
        mov     x0, x23
        ldrb    w1, [x27, #LT_MOE_WT_GU]
        bl      go_rs
        str     x0, [x28, #GJ_RS]
        stp     x22, x20, [x28, #GJ_F]
        str     x23, [x28, #GJ_DIM]
        lsl     x9, x22, #1
        lsr     x9, x9, #3                      // 2F / GO_ROWS items an expert
        str     x9, [x28, #GJ_NB]
        mov     x0, #0
        mov     x1, #0
        mov     x2, #GO_JOB
        mul     x3, x9, x21
        bl      tp_gqa_attn
        // h per expert, quantized as one vector of F values
        mov     x24, #0                         // slot
1:
        ADDR    x9, go_sel
        ldr     w25, [x9, x24, lsl #2]          // e
        ADDR    x9, go_buf
        ldr     x0, [x9, #(GOB_GU * 8)]
        mul     x10, x24, x22
        add     x0, x0, x10, lsl #3             // gate of the slot
        add     x1, x0, x22, lsl #2             // up
        mul     x10, x25, x22
        ldr     x2, [x27, #LT_SLOT + 4 * 8]
        add     x2, x2, x10, lsl #2             // gate biases of e
        ldr     x3, [x27, #LT_SLOT + 5 * 8]
        add     x3, x3, x10, lsl #2
        mov     x4, x22
        str     x0, [sp, #-16]!
        bl      go_act
        ldr     x0, [sp], #16
        ADDR    x9, go_buf
        ldr     x2, [x9, #(GOB_QH * 8)]
        add     x10, x22, x22, lsr #1
        sub     x10, x10, x22, lsr #3           // VS(F)
        madd    x2, x24, x10, x2
        add     x3, x2, x22                     // scales
        add     x4, x3, x22, lsr #3
        add     x5, x4, x22, lsr #3
        lsr     x1, x22, #5
        bl      q8_quant_to
        add     x24, x24, #1
        cmp     x24, x21
        b.lo    1b
        // down: y_e = W_down_e h_e
        ldrb    w0, [x27, #LT_MOE_WT_DOWN]
        bl      matmul_set_wq4
        ldrb    w0, [x27, #LT_MOE_WT_DOWN]
        bl      q8_xfn
        str     x0, [x28, #GJ_FN]
        ldr     x9, [x27, #LT_MOE_DOWN]
        str     x9, [x28, #GJ_W]
        mov     x0, x22
        ldrb    w1, [x27, #LT_MOE_WT_DOWN]
        bl      go_rs
        str     x0, [x28, #GJ_RS]
        ldr     x9, [x28, #GJ_FN]
        cbz     x9, 3f
        lsr     x9, x23, #3                     // dim / GO_ROWS items an expert
        str     x9, [x28, #GJ_NB]
        mov     x0, #1
        mov     x1, #0
        mov     x2, #GO_JOB
        mul     x3, x9, x21
        bl      tp_gqa_attn
        b       4f
3:
        mov     x24, #0                         // a build without one-vector kernels
31:
        ADDR    x9, go_sel
        ldr     w25, [x9, x24, lsl #2]
        ldr     x0, [x28, #GJ_RS]
        mul     x0, x0, x23
        ldr     x9, [x28, #GJ_W]
        madd    x0, x25, x0, x9                 // the expert's down rows
        ADDR    x9, go_buf
        ldr     x1, [x9, #(GOB_GU * 8)]
        mul     x10, x24, x22
        add     x1, x1, x10, lsl #3             // h (go_act's result in the gate)
        ldr     x2, [x9, #(GOB_Y * 8)]
        mul     x10, x24, x23
        add     x2, x2, x10, lsl #2
        mov     x3, x23
        mov     x4, x22
        bl      tp_matmul_q8_0
        add     x24, x24, #1
        cmp     x24, x21
        b.lo    31b
4:
        // out = the fma chain, experts in ascending id
        ldr     x0, [x19, #CTX_BUF_XB]
        ADDR    x9, go_buf
        ldr     x1, [x9, #(GOB_Y * 8)]
        ADDR    x2, go_ord
        ADDR    x3, go_w
        ADDR    x4, go_sel
        ldr     x5, [x27, #LT_SLOT + 8 * 8]     // down biases
        lsl     x6, x23, #2                     // bytes of a row
        mov     x7, #0
5:
        movi    v0.4s, #0
        mov     x8, #0
6:
        ldr     w10, [x2, x8, lsl #2]           // slot
        ldr     s1, [x3, x10, lsl #2]           // its weight
        ldr     w11, [x4, x10, lsl #2]          // its expert
        madd    x12, x10, x6, x1
        ldr     q2, [x12, x7]                   // y
        madd    x12, x11, x6, x5
        ldr     q3, [x12, x7]                   // bd
        fadd    v2.4s, v2.4s, v3.4s
        fmla    v0.4s, v2.4s, v1.s[0]
        add     x8, x8, #1
        cmp     x8, x21
        b.lo    6b
        str     q0, [x0, x7]
        add     x7, x7, #16
        cmp     x7, x6
        b.lo    5b
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #GM_FRAME
        ret
        .size go_moe, . - go_moe

// ----------------------------------------------------------------------------
// go_range(x0 kind, x3 i0, x4 i1): go_moe's pool jobs (gqa_attn_range with
// packed argument GO_JOB). Item i: expert slot s = i / GJ_NB, block b = i %
// GJ_NB of GO_ROWS rows.
//   kind 0: rows [8b, 8b + 8) of [gate F | up F] of the slot's expert e into
//           go_gu[s] (gate rows e F .., up rows (E + e) F ..), on q8_xq
//   kind 1: down rows [8b, 8b + 8) of e into go_y[s], on h_s (go_qh[s]),
//           through GJ_FN
// Each row is the kernel's row result: the bytes of one matmul per expert.
// ----------------------------------------------------------------------------
        .type go_range, %function
go_range:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADDR    x19, go_job
        mov     x20, x3
        mov     x21, x4
        mov     x26, x0
        ldr     x22, [x19, #GJ_NB]
1:
        cmp     x20, x21
        b.hs    9f
        udiv    x23, x20, x22                   // slot
        msub    x24, x23, x22, x20              // block
        ADDR    x9, go_sel
        ldr     w25, [x9, x23, lsl #2]          // e
        ldr     x10, [x19, #GJ_F]
        cbnz    x26, 5f
        // kind 0: block b covers rows 8b .. of gate | up (2F rows)
        lsl     x11, x24, #3                    // row in [gate | up]
        mov     x12, x25                        // matrix row: e F + r (gate), (E + e) F + r - F (up)
        cmp     x11, x10
        b.lo    2f
        sub     x11, x11, x10
        ldr     x13, [x19, #GJ_E]
        add     x12, x12, x13
2:
        mul     x12, x12, x10                   // first row of the half
        ldr     x14, [x19, #GJ_RS]
        ldr     x0, [x19, #GJ_W]
        madd    x0, x12, x14, x0
        ADDR    x9, go_buf
        ldr     x2, [x9, #(GOB_GU * 8)]
        mul     x15, x23, x10
        add     x2, x2, x15, lsl #3             // go_gu[s]
        lsl     x16, x24, #3
        cmp     x16, x10
        b.lo    3f
        add     x2, x2, x10, lsl #2             // the up half
3:
        mov     x1, #0
        ldr     x3, [x19, #GJ_DIM]
        mov     x4, x11
        add     x5, x11, #GO_ROWS
        bl      matmul_q8_0_range
        add     x20, x20, #1
        b       1b
5:
        // kind 1: down rows 8b .. of e (dim rows of K = F)
        ldr     x11, [x19, #GJ_DIM]
        ldr     x14, [x19, #GJ_RS]
        mul     x12, x25, x11
        ldr     x0, [x19, #GJ_W]
        madd    x0, x12, x14, x0                // the expert's rows
        ADDR    x9, go_buf
        ldr     x2, [x9, #(GOB_Y * 8)]
        mul     x15, x23, x11
        add     x2, x2, x15, lsl #2             // go_y[s]
        add     x13, x10, x10, lsr #1
        sub     x13, x13, x10, lsr #3           // VS(F)
        ldr     x7, [x9, #(GOB_QH * 8)]
        madd    x7, x23, x13, x7                // h_s codes
        add     x8, x7, x10                     // scales
        add     x16, x8, x10, lsr #3
        add     x17, x16, x10, lsr #3
        mov     x3, x10
        lsl     x4, x24, #3
        add     x5, x4, #GO_ROWS
        ldr     x9, [x19, #GJ_FN]
        blr     x9
        add     x20, x20, #1
        b       1b
9:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size go_range, . - go_range

// go_prep(x0 entry, x1 pos, x2 layer, x3 q (k and v after it), x4 cos,
// x5 sin): one row between the q | k | v matmul and attention: the biases,
// RoPE of q and k, K and V into the cache at pos (layer place l * max_seq *
// kv rows; f32 or f16).
        .equ    GP_POS,   96
        .equ    GP_L,     104
        .equ    GP_Q,     112
        .equ    GP_K,     120
        .equ    GP_V,     128
        .equ    GP_COS,   136
        .equ    GP_SIN,   144
        .equ    GP_FRAME, 160
        .type go_prep, %function
go_prep:
        stp     x29, x30, [sp, #-GP_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_ctx
        mov     x27, x0
        stp     x1, x2, [sp, #GP_POS]
        str     x3, [sp, #GP_Q]
        stp     x4, x5, [sp, #GP_COS]
        ldr     x9, [x19, #CTX_Q_DIM]
        add     x10, x3, x9, lsl #2
        str     x10, [sp, #GP_K]
        ldr     x9, [x19, #CTX_KV_DIM]
        add     x10, x10, x9, lsl #2
        str     x10, [sp, #GP_V]
        ldr     x0, [sp, #GP_Q]
        ldr     x1, [x27, #LT_SLOT + LT_BQ_SLOT * 8]
        ldr     x2, [x19, #CTX_Q_DIM]
        bl      vec_add_avx2
        ldr     x0, [sp, #GP_K]
        ldr     x1, [x27, #LT_SLOT + LT_BK_SLOT * 8]
        ldr     x2, [x19, #CTX_KV_DIM]
        bl      vec_add_avx2
        ldr     x0, [sp, #GP_V]
        ldr     x1, [x27, #LT_SLOT + LT_BV_SLOT * 8]
        ldr     x2, [x19, #CTX_KV_DIM]
        bl      vec_add_avx2
        ldr     x0, [sp, #GP_Q]
        ldp     x1, x2, [sp, #GP_COS]
        ldr     x3, [x19, #CTX_N_HEADS]
        ldr     x4, [x19, #CTX_HEAD_DIM]
        bl      rope_apply_avx2
        ldr     x0, [sp, #GP_K]
        ldp     x1, x2, [sp, #GP_COS]
        ldr     x3, [x19, #CTX_N_KV_HEADS]
        ldr     x4, [x19, #CTX_HEAD_DIM]
        bl      rope_apply_avx2
        // K, V at cache[l, kv_h, pos]
        ldr     x9, [sp, #GP_L]
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x10
        ldr     x10, [x19, #CTX_KV_DIM]
        mul     x9, x9, x10
        lsl     x9, x9, #2
        KVHALF  x9, x10
        ldr     x12, [x19, #CTX_HEAD_DIM]
        lsl     x12, x12, #2                    // head_bytes
        mov     x15, x12
        KVHALF  x15, x10                        // bytes of a cached row
        ldr     x13, [x19, #CTX_MAX_SEQ]
        mul     x13, x13, x15                   // kv_head_stride
        ldr     x10, [sp, #GP_POS]
        madd    x9, x10, x15, x9
        ldr     x0, [x19, #CTX_BUF_K_CACHE]
        add     x0, x0, x9
        ldr     x2, [x19, #CTX_BUF_V_CACHE]
        add     x2, x2, x9
        ldr     x1, [sp, #GP_K]
        ldr     x3, [sp, #GP_V]
        ldr     x14, [x19, #CTX_N_KV_HEADS]
        cmp     x15, x12
        b.ne    .Lgop_kvh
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
        b       .Lgop_done
.Lgop_kvh:
        KV_STORE_H
.Lgop_done:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #GP_FRAME
        ret
        .size go_prep, . - go_prep

// go_attn(x0 entry, x1 pos, x2 layer): attention of the row g_ctx points at
// (CTX_BUF_Q, CTX_BUF_ATT_OUT), its K and V in the cache: scale 1 / sqrt(hd),
// single-head items, the layer's sinks; pos - window + 1 .. pos on a
// sliding-window layer (0 .. pos while pos + 1 <= window), else 0 .. pos.
        .type go_attn, %function
go_attn:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADDR    x19, g_ctx
        mov     x20, x1
        mov     x9, #0                          // first position
        ldr     x10, [x0, #LT_GO_FL]
        tbz     x10, #0, 1f                     // GOF_SWA
        add     x9, x1, #1
        ADDR    x10, g_go_win
        ldr     x10, [x10]
        subs    x9, x9, x10
        csel    x9, x9, xzr, hi
1:
        ADDR    x10, g_att_lo
        str     x9, [x10]
        ADDR    x10, ga_pair
        str     xzr, [x10]
        ldr     x9, [x0, #LT_SLOT + 10 * 8]     // the sinks
        ADDR    x10, g_att_sink
        str     x9, [x10]
        ldr     x10, [x19, #CTX_MAX_SEQ]        // the layer's place in the cache
        mul     x0, x2, x10
        ldr     x10, [x19, #CTX_KV_DIM]
        mul     x0, x0, x10
        lsl     x0, x0, #2
        KVHALF  x0, x10
        ldr     x9, [x19, #CTX_HEAD_DIM]        // 1 / sqrt(hd), as transformer_forward
        scvtf   s0, x9
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s1, s1, s0
        fmov    w11, s1
        ldr     x9, [x19, #CTX_N_HEADS]
        ldr     x10, [x19, #CTX_N_KV_HEADS]
        udiv    x9, x9, x10
        lsl     x2, x9, #32
        orr     x2, x2, x11
        mov     x1, x20
        ldr     x3, [x19, #CTX_N_HEADS]
        bl      ga_attend
        ADDR    x10, g_att_lo
        str     xzr, [x10]
        ADDR    x10, g_att_c0
        str     xzr, [x10]
        ADDR    x10, g_att_sink
        str     xzr, [x10]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size go_attn, . - go_attn

// ----------------------------------------------------------------------------
// void gptoss_forward(x0 token, x1 pos, x2 compute_logits): transformer_forward
// for a gpt-oss model (its arguments and results); x86 gptoss_forward step for
// step.
// ----------------------------------------------------------------------------
        .equ    GF_POS,   96
        .equ    GF_CL,    104
        .equ    GF_L,     112
        .equ    GF_FRAME, 128
        .type gptoss_forward, %function
gptoss_forward:
        stp     x29, x30, [sp, #-GF_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     x1, [sp, #GF_POS]
        str     x2, [sp, #GF_CL]
        mov     x28, x0
        ADDR    x19, g_ctx
        ADDR    x9, g_go_ready
        ldr     w9, [x9]
        cbnz    w9, 1f
        bl      go_setup
        cbnz    x0, .Lgo_oom
1:
        mov     w0, w28
        ldr     x1, [x19, #CTX_BUF_X]
        bl      go_emb
        ldr     x0, [x19, #CTX_BUF_COS]
        ldr     x1, [x19, #CTX_BUF_SIN]
        ldr     x2, [sp, #GF_POS]
        bl      go_rope
        str     xzr, [sp, #GF_L]
        ldr     x27, [x19, #CTX_LAYER_TAB]
.Lgo_layer:
        ldr     x9, [sp, #GF_L]
        ldr     x10, [x19, #CTX_N_LAYERS]
        cmp     x9, x10
        b.hs    .Lgo_layers_done
        ldr     x0, [x19, #CTX_BUF_XB]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x27, #LT_SLOT + 0*8]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        mov     w0, #0
        bl      matmul_set_wq4
        ldr     x0, [x27, #LT_SLOT + 2*8]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_Q]
        ldr     x3, [x27, #LT_PROJ_M]
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        mov     x0, x27
        ldr     x1, [sp, #GF_POS]
        ldr     x2, [sp, #GF_L]
        ldr     x3, [x19, #CTX_BUF_Q]
        ldr     x4, [x19, #CTX_BUF_COS]
        ldr     x5, [x19, #CTX_BUF_SIN]
        bl      go_prep
        mov     x0, x27
        ldr     x1, [sp, #GF_POS]
        ldr     x2, [sp, #GF_L]
        bl      go_attn
        mov     w0, #0
        bl      matmul_set_wq4
        ldr     x0, [x27, #LT_SLOT + 3*8]
        ldr     x1, [x19, #CTX_BUF_ATT_OUT]
        ldr     x2, [x19, #CTX_BUF_XB]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [x19, #CTX_Q_DIM]
        bl      tp_matmul_q8_0
        ldr     x0, [x19, #CTX_BUF_XB]
        ldr     x1, [x27, #LT_SLOT + 11*8]
        ldr     x2, [x19, #CTX_DIM]
        bl      vec_add_avx2
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_DIM]
        bl      vec_add_avx2
        ldr     x0, [x19, #CTX_BUF_XB]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x27, #LT_SLOT + 1*8]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        mov     x0, x27
        bl      go_moe
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_DIM]
        bl      vec_add_avx2
        ldr     x9, [sp, #GF_L]
        add     x9, x9, #1
        str     x9, [sp, #GF_L]
        add     x27, x27, #LT_STRIDE
        b       .Lgo_layer
.Lgo_layers_done:
        ldr     x9, [sp, #GF_CL]
        cbz     x9, .Lgo_done
        ldr     x0, [x19, #CTX_BUF_X]
        mov     x1, x0
        ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        ldr     x9, [sp, #GF_CL]                // POINT: the final norm's vector
        cmp     x9, #2
        b.eq    .Lgo_done
        mov     w0, #0
        bl      lm_set_wq4
        ldr     x0, [x19, #CTX_LM_PTR]
        cbnz    x0, 2f
        ldr     x0, [x19, #CTX_EMB_PTR]
2:
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_BUF_LOGITS]
        ldr     x3, [x19, #CTX_VOCAB_SIZE]
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
.Lgo_done:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #GF_FRAME
        ret
.Lgo_oom:
        mov     x0, #2
        ADDR    x1, go_e_mem
        mov     x2, #(go_e_mem_end - go_e_mem)
        bl      sys_write_all
        mov     x0, #1
        bl      sys_exit_group
        .size gptoss_forward, . - gptoss_forward

// ----------------------------------------------------------------------------
// void gptoss_chunk(x0 const u32 *tokens, x1 n (2 .. GM_CB), x2 pos0): n
// prompt tokens at positions pos0 .. pos0 + n - 1 without logits (x86
// gptoss_chunk): each matrix once for all n through the batched matmul
// (q8b_quant, tp_matmul_q8_0 with q8b_n), the experts by expert (each over
// the tokens that picked it), everything else row by row with
// gptoss_forward's routines, so every row gets the bytes it gets one token
// at a time. The last row's x is left in CTX_BUF_X.
// ----------------------------------------------------------------------------
        .equ    GC_POS,   96
        .equ    GC_N,     104
        .equ    GC_TOK,   112
        .equ    GC_L,     120
        .equ    GC_QKV,   128                   // bytes of a q | k | v row
        .equ    GC_SQ,    136                   // g_ctx's CTX_BUF_Q, CTX_BUF_ATT_OUT
        .equ    GC_SATT,  144
        .equ    GC_FRAME, 160
        .type gptoss_chunk, %function
gptoss_chunk:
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
        ADDR    x9, g_go_ready
        ldr     w9, [x9]
        cbnz    w9, 1f
        bl      go_setup
        cbnz    x0, .Lgo_oom
1:
        ldr     x9, [x19, #CTX_BUF_Q]
        str     x9, [sp, #GC_SQ]
        ldr     x9, [x19, #CTX_BUF_ATT_OUT]
        str     x9, [sp, #GC_SATT]
        ldr     x9, [x19, #CTX_Q_DIM]
        ldr     x10, [x19, #CTX_KV_DIM]
        add     x9, x9, x10, lsl #1
        lsl     x9, x9, #2
        str     x9, [sp, #GC_QKV]
        ADDR    x20, go_buf
        ldr     x23, [x19, #CTX_DIM]            // (x23 = dim, x24 = n throughout)
        ldr     x24, [sp, #GC_N]
        // per row: the embedding row, the RoPE tables
        mov     x21, #0
2:
        ldr     x10, [sp, #GC_TOK]
        ldr     w0, [x10, x21, lsl #2]
        ldr     x1, [x20, #(GOB_CX * 8)]
        mul     x9, x21, x23
        add     x1, x1, x9, lsl #2
        bl      go_emb
        ldr     x9, [x19, #CTX_HEAD_DIM]
        mul     x9, x9, x21
        ldr     x0, [x20, #(GOB_CROPE * 8)]
        add     x0, x0, x9, lsl #2              // cos of the row
        ldr     x10, [x19, #CTX_HEAD_DIM]
        add     x1, x0, x10, lsl #1             // sin
        ldr     x2, [sp, #GC_POS]
        add     x2, x2, x21
        bl      go_rope
        add     x21, x21, #1
        cmp     x21, x24
        b.lo    2b

        str     xzr, [sp, #GC_L]
        ldr     x27, [x19, #CTX_LAYER_TAB]
.Lgoc_layer:
        ldr     x9, [sp, #GC_L]
        ldr     x10, [x19, #CTX_N_LAYERS]
        cmp     x9, x10
        b.hs    .Lgoc_done
        // xb_b = rmsnorm(x_b, attn_norm), quantized; q | k | v of every row
        mov     x21, #0
3:
        mul     x9, x21, x23
        ldr     x0, [x20, #(GOB_CXB * 8)]
        add     x0, x0, x9, lsl #2
        ldr     x1, [x20, #(GOB_CX * 8)]
        add     x1, x1, x9, lsl #2
        ldr     x2, [x27, #LT_SLOT + 0*8]
        mov     x3, x23
        ldr     s0, [x19, #CTX_RMS_EPS]
        str     x0, [sp, #-16]!
        bl      rmsnorm_avx2
        ldr     x0, [sp], #16
        mov     x1, x23
        mov     x2, x21
        mov     x3, x24
        bl      q8b_quant
        add     x21, x21, #1
        cmp     x21, x24
        b.lo    3b
        mov     w0, #0
        bl      matmul_set_wq4
        ldr     x0, [x27, #LT_SLOT + 2*8]
        ldr     x3, [x27, #LT_PROJ_M]
        mov     x4, x23
        ldr     x5, [x20, #(GOB_CQKV * 8)]
        ldr     x6, [sp, #GC_QKV]
        bl      .Lgoc_mm
        // per row: biases, RoPE, K and V; then attention
        mov     x21, #0
4:
        mov     x0, x27
        ldr     x1, [sp, #GC_POS]
        add     x1, x1, x21
        ldr     x2, [sp, #GC_L]
        ldr     x9, [sp, #GC_QKV]
        ldr     x3, [x20, #(GOB_CQKV * 8)]
        madd    x3, x9, x21, x3
        ldr     x9, [x19, #CTX_HEAD_DIM]
        mul     x10, x9, x21
        ldr     x4, [x20, #(GOB_CROPE * 8)]
        add     x4, x4, x10, lsl #2
        add     x5, x4, x9, lsl #1
        bl      go_prep
        add     x21, x21, #1
        cmp     x21, x24
        b.lo    4b
        mov     x21, #0
5:
        ldr     x9, [sp, #GC_QKV]
        ldr     x10, [x20, #(GOB_CQKV * 8)]
        madd    x9, x9, x21, x10
        str     x9, [x19, #CTX_BUF_Q]
        ldr     x9, [x19, #CTX_Q_DIM]
        mul     x9, x9, x21
        ldr     x10, [x20, #(GOB_CATT * 8)]
        add     x9, x10, x9, lsl #2
        str     x9, [x19, #CTX_BUF_ATT_OUT]
        mov     x0, x27
        ldr     x1, [sp, #GC_POS]
        add     x1, x1, x21
        ldr     x2, [sp, #GC_L]
        bl      go_attn
        add     x21, x21, #1
        cmp     x21, x24
        b.lo    5b
        ldr     x9, [sp, #GC_SQ]
        str     x9, [x19, #CTX_BUF_Q]
        ldr     x9, [sp, #GC_SATT]
        str     x9, [x19, #CTX_BUF_ATT_OUT]
        // the attention rows quantized; W_o
        mov     x21, #0
6:
        ldr     x9, [x19, #CTX_Q_DIM]
        mul     x10, x9, x21
        ldr     x0, [x20, #(GOB_CATT * 8)]
        add     x0, x0, x10, lsl #2
        mov     x1, x9
        mov     x2, x21
        mov     x3, x24
        bl      q8b_quant
        add     x21, x21, #1
        cmp     x21, x24
        b.lo    6b
        mov     w0, #0
        bl      matmul_set_wq4
        ldr     x0, [x27, #LT_SLOT + 3*8]
        mov     x3, x23
        ldr     x4, [x19, #CTX_Q_DIM]
        ldr     x5, [x20, #(GOB_CXB * 8)]
        lsl     x6, x23, #2
        bl      .Lgoc_mm
        // per row: xb += b_o; x += xb; xb = rmsnorm(x, post_attention_norm)
        mov     x21, #0
7:
        mul     x22, x21, x23
        ldr     x0, [x20, #(GOB_CXB * 8)]
        add     x0, x0, x22, lsl #2
        ldr     x1, [x27, #LT_SLOT + 11*8]
        mov     x2, x23
        bl      vec_add_avx2
        ldr     x0, [x20, #(GOB_CX * 8)]
        add     x0, x0, x22, lsl #2
        ldr     x1, [x20, #(GOB_CXB * 8)]
        add     x1, x1, x22, lsl #2
        mov     x2, x23
        bl      vec_add_avx2
        ldr     x0, [x20, #(GOB_CXB * 8)]
        add     x0, x0, x22, lsl #2
        ldr     x1, [x20, #(GOB_CX * 8)]
        add     x1, x1, x22, lsl #2
        ldr     x2, [x27, #LT_SLOT + 1*8]
        mov     x3, x23
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        add     x21, x21, #1
        cmp     x21, x24
        b.lo    7b
        mov     x0, x27
        mov     x1, x24
        bl      go_moe_chunk
        mov     x21, #0
8:
        mul     x22, x21, x23
        ldr     x0, [x20, #(GOB_CX * 8)]
        add     x0, x0, x22, lsl #2
        ldr     x1, [x20, #(GOB_CXB * 8)]
        add     x1, x1, x22, lsl #2
        mov     x2, x23
        bl      vec_add_avx2
        add     x21, x21, #1
        cmp     x21, x24
        b.lo    8b
        ldr     x9, [sp, #GC_L]
        add     x9, x9, #1
        str     x9, [sp, #GC_L]
        add     x27, x27, #LT_STRIDE
        b       .Lgoc_layer
.Lgoc_done:
        sub     x9, x24, #1                     // the last row's x into CTX_BUF_X
        mul     x9, x9, x23
        ldr     x1, [x20, #(GOB_CX * 8)]
        add     x1, x1, x9, lsl #2
        ldr     x0, [x19, #CTX_BUF_X]
        mov     x2, x23
9:
        ldp     q0, q1, [x1], #32
        stp     q0, q1, [x0], #32
        subs    x2, x2, #8
        b.hi    9b
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #GC_FRAME
        ret

// .Lgoc_mm(x0 W, x3 M, x4 K, x5 out, x6 row stride bytes): out + b * stride =
// W @ (quantized input b) for the chunk's rows (x24 = n), one batched matmul
.Lgoc_mm:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x12, q8b_out
        mov     x13, #0
1:
        madd    x14, x6, x13, x5
        str     x14, [x12, x13, lsl #3]
        add     x13, x13, #1
        cmp     x13, x24
        b.lo    1b
        ADDR    x9, q8b_n
        str     x24, [x9]
        mov     x2, x5
        mov     x1, #0                          // inputs already quantized
        bl      tp_matmul_q8_0
        ADDR    x9, q8b_n
        str     xzr, [x9]
        ldp     x29, x30, [sp], #16
        ret
        .size gptoss_chunk, . - gptoss_chunk

// ----------------------------------------------------------------------------
// go_moe_chunk(x0 entry, x1 n): the FFN of a chunk's rows (GOB_CXB in and
// out), by expert: each row routed as go_moe routes (go_route); the pairs
// grouped by expert; each expert with rows in ascending id: those rows' xb
// quantized as vectors 0 .. m-1, one batched matmul for its gate rows and one
// for its up rows, h = go_act(...) quantized, one batched matmul for its down
// rows, acc_t = fma(w, y + bd, acc_t). Each row gets go_moe's bytes.
// x19 g_ctx, x20 go_buf, x21 E, x22 K, x23 dim, x24 n, x25 e, x26 m, x27
// entry, x28 the expert's first pair
// ----------------------------------------------------------------------------
        .equ    GMC_FRAME, 112
        .type go_moe_chunk, %function
go_moe_chunk:
        stp     x29, x30, [sp, #-GMC_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_ctx
        ADDR    x20, go_buf
        mov     x27, x0
        mov     x24, x1
        ldr     w21, [x19, #CTX_MOE_E]
        ldr     w22, [x19, #CTX_MOE_K]
        ldr     x23, [x19, #CTX_DIM]
        // routes
        mov     x25, #0
1:
        mov     x0, x27
        mul     x9, x25, x23
        ldr     x1, [x20, #(GOB_CXB * 8)]
        add     x1, x1, x9, lsl #2
        mul     x9, x25, x21
        ldr     x2, [x20, #(GOB_CLG * 8)]
        add     x2, x2, x9, lsl #2
        bl      go_route
        mul     x9, x25, x22
        ldr     x10, [x20, #(GOB_CSEL * 8)]
        add     x10, x10, x9, lsl #2
        ldr     x11, [x20, #(GOB_CW * 8)]
        add     x11, x11, x9, lsl #2
        ADDR    x12, go_sel
        ADDR    x13, go_w
        mov     x14, #0
2:
        ldr     w15, [x12, x14, lsl #2]
        str     w15, [x10, x14, lsl #2]
        ldr     w15, [x13, x14, lsl #2]
        str     w15, [x11, x14, lsl #2]
        add     x14, x14, #1
        cmp     x14, x22
        b.lo    2b
        add     x25, x25, #1
        cmp     x25, x24
        b.lo    1b
        // pairs by expert: go_cnt[e], go_off[e]; CPT[p] the row, CPW[p] its index
        // in CSEL / CW, ascending row in each group
        ADDR    x9, go_cnt
        mov     x10, #0
3:
        str     wzr, [x9, x10, lsl #2]
        add     x10, x10, #1
        cmp     x10, x21
        b.lo    3b
        ldr     x10, [x20, #(GOB_CSEL * 8)]
        mul     x11, x24, x22                   // pairs
        mov     x12, #0
4:
        ldr     w13, [x10, x12, lsl #2]
        ldr     w14, [x9, x13, lsl #2]
        add     w14, w14, #1
        str     w14, [x9, x13, lsl #2]
        add     x12, x12, #1
        cmp     x12, x11
        b.lo    4b
        ADDR    x10, go_off
        ADDR    x15, go_fill
        mov     x12, #0
        mov     w13, #0
5:
        str     w13, [x10, x12, lsl #2]
        str     w13, [x15, x12, lsl #2]
        ldr     w14, [x9, x12, lsl #2]
        add     w13, w13, w14
        add     x12, x12, #1
        cmp     x12, x21
        b.lo    5b
        ldr     x10, [x20, #(GOB_CSEL * 8)]
        ldr     x16, [x20, #(GOB_CPT * 8)]
        ldr     x17, [x20, #(GOB_CPW * 8)]
        mov     x12, #0
6:
        ldr     w13, [x10, x12, lsl #2]
        ldr     w14, [x15, x13, lsl #2]
        add     w9, w14, #1
        str     w9, [x15, x13, lsl #2]
        udiv    x9, x12, x22
        str     w9, [x16, x14, lsl #2]
        str     w12, [x17, x14, lsl #2]
        add     x12, x12, #1
        cmp     x12, x11
        b.lo    6b
        // acc = 0
        ldr     x9, [x20, #(GOB_CACC * 8)]
        mul     x10, x24, x23
        movi    v0.4s, #0
7:
        str     q0, [x9], #16
        subs    x10, x10, #4
        b.hi    7b
        // each expert with rows, in ascending id
        mov     x25, #0
.Lgmc_exp:
        ADDR    x9, go_cnt
        ldr     w26, [x9, x25, lsl #2]
        cbz     w26, .Lgmc_next
        ADDR    x9, go_off
        ldr     w28, [x9, x25, lsl #2]
        // its rows' xb as vectors 0 .. m-1
        mov     x21, #0                         // (x21: i here; E reloaded below)
8:
        ldr     x9, [x20, #(GOB_CPT * 8)]
        add     x10, x28, x21
        ldr     w10, [x9, x10, lsl #2]
        mul     x10, x10, x23
        ldr     x0, [x20, #(GOB_CXB * 8)]
        add     x0, x0, x10, lsl #2
        mov     x1, x23
        mov     x2, x21
        mov     x3, x26
        bl      q8b_quant
        add     x21, x21, #1
        cmp     x21, x26
        b.lo    8b
        ldr     w21, [x19, #CTX_MOE_E]
        ldrb    w0, [x27, #LT_MOE_WT_GU]
        bl      matmul_set_wq4
        mov     x0, x23
        ldrb    w1, [x27, #LT_MOE_WT_GU]
        bl      go_rs                           // bytes of a gate / up row
        ldr     w9, [x19, #CTX_MOE_F]
        mul     x10, x25, x9                    // gate rows: e F
        mul     x10, x10, x0
        ldr     x11, [x27, #LT_MOE_GU]
        add     x0, x11, x10
        str     x0, [sp, #96]
        ldr     x5, [x20, #(GOB_CGU * 8)]
        lsl     x6, x9, #3                      // 2F floats a row
        mov     x3, x9
        mov     x4, x23
        bl      .Lgmc_mm
        mov     x0, x23
        ldrb    w1, [x27, #LT_MOE_WT_GU]
        bl      go_rs
        ldr     w9, [x19, #CTX_MOE_F]
        add     x10, x25, x21                   // up rows: (E + e) F
        mul     x10, x10, x9
        mul     x10, x10, x0
        ldr     x11, [x27, #LT_MOE_GU]
        add     x0, x11, x10
        ldr     x5, [x20, #(GOB_CGU * 8)]
        add     x5, x5, x9, lsl #2
        lsl     x6, x9, #3
        mov     x3, x9
        mov     x4, x23
        bl      .Lgmc_mm
        // h = go_act(gate + bg, up + bu), quantized as vectors 0 .. m-1
        mov     x21, #0
9:
        ldr     w9, [x19, #CTX_MOE_F]
        mul     x10, x21, x9
        ldr     x0, [x20, #(GOB_CGU * 8)]
        add     x0, x0, x10, lsl #3
        add     x1, x0, x9, lsl #2
        mul     x10, x25, x9
        ldr     x2, [x27, #LT_SLOT + 4 * 8]
        add     x2, x2, x10, lsl #2
        ldr     x3, [x27, #LT_SLOT + 5 * 8]
        add     x3, x3, x10, lsl #2
        mov     x4, x9
        str     x0, [sp, #-16]!
        bl      go_act
        ldr     x0, [sp], #16
        ldr     w1, [x19, #CTX_MOE_F]
        mov     x2, x21
        mov     x3, x26
        bl      q8b_quant
        add     x21, x21, #1
        cmp     x21, x26
        b.lo    9b
        ldr     w21, [x19, #CTX_MOE_E]
        ldrb    w0, [x27, #LT_MOE_WT_DOWN]
        bl      matmul_set_wq4
        ldr     w0, [x19, #CTX_MOE_F]
        ldrb    w1, [x27, #LT_MOE_WT_DOWN]
        bl      go_rs                           // bytes of a down row
        mul     x10, x25, x23                   // rows e dim
        mul     x10, x10, x0
        ldr     x11, [x27, #LT_MOE_DOWN]
        add     x0, x11, x10
        ldr     x5, [x20, #(GOB_CY * 8)]
        lsl     x6, x23, #2
        mov     x3, x23
        ldr     w4, [x19, #CTX_MOE_F]
        bl      .Lgmc_mm
        // acc_t = fma(w, y + bd, acc_t)
        ldr     x9, [x20, #(GOB_CPT * 8)]
        ldr     x10, [x20, #(GOB_CPW * 8)]
        ldr     x11, [x20, #(GOB_CW * 8)]
        ldr     x12, [x20, #(GOB_CY * 8)]
        ldr     x13, [x20, #(GOB_CACC * 8)]
        mul     x15, x25, x23
        ldr     x14, [x27, #LT_SLOT + 8 * 8]
        add     x14, x14, x15, lsl #2           // bd of e
        lsl     x15, x23, #2                    // bytes of a row
        mov     x16, #0                         // i
10:
        add     x17, x28, x16
        ldr     w0, [x9, x17, lsl #2]           // t
        ldr     w1, [x10, x17, lsl #2]
        ldr     s1, [x11, x1, lsl #2]           // w
        madd    x0, x0, x15, x13                // acc_t
        mov     x2, #0
11:
        ldr     q0, [x0, x2]
        ldr     q3, [x12, x2]
        ldr     q4, [x14, x2]
        fadd    v3.4s, v3.4s, v4.4s
        fmla    v0.4s, v3.4s, v1.s[0]
        str     q0, [x0, x2]
        add     x2, x2, #16
        cmp     x2, x15
        b.lo    11b
        add     x12, x12, x15
        add     x16, x16, #1
        cmp     x16, x26
        b.lo    10b
.Lgmc_next:
        add     x25, x25, #1
        cmp     x25, x21
        b.lo    .Lgmc_exp
        // xb_t = acc_t
        ldr     x0, [x20, #(GOB_CXB * 8)]
        ldr     x1, [x20, #(GOB_CACC * 8)]
        mul     x2, x24, x23
12:
        ldp     q0, q1, [x1], #32
        stp     q0, q1, [x0], #32
        subs    x2, x2, #8
        b.hi    12b
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #GMC_FRAME
        ret

// .Lgmc_mm(x0 W, x3 M, x4 K, x5 out, x6 row stride bytes): out + i * stride
// = W @ (quantized vector i), i < m (x26), one batched matmul
.Lgmc_mm:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x12, q8b_out
        mov     x13, #0
1:
        madd    x14, x6, x13, x5
        str     x14, [x12, x13, lsl #3]
        add     x13, x13, #1
        cmp     x13, x26
        b.lo    1b
        ADDR    x9, q8b_n
        str     x26, [x9]
        mov     x2, x5
        mov     x1, #0
        bl      tp_matmul_q8_0
        ADDR    x9, q8b_n
        str     xzr, [x9]
        ldp     x29, x30, [sp], #16
        ret
        .size go_moe_chunk, . - go_moe_chunk

        .section .rodata
        .balign 8
go_c:   .double 0.001
        .double 0.1
        .double 6.283185307179586               // 2 pi
        .float  7.0                             // go_act (go_c + 24)
        .float  -7.0
        .float  -1.702
go_e_mem: .ascii "error: not enough memory for the gpt-oss buffers\n"
go_e_mem_end:

        .bss
        .balign 8
g_go_win:     .skip 8                           // attention.sliding_window (gguf.s)
g_go_yarn:    .skip 40                          // rope scaling type (1 yarn), factor (f32),
                                                // original context, beta fast, beta slow (f32)
g_go_ready:   .skip 4                           // go_setup done for this model
go_ms:        .skip 4                           // cos / sin scale (f32)
go_buf:       .skip 8 * GO_NB
go_sz:        .skip 8 * GO_NB
go_job:       .skip 64
        .balign 16
go_lg:        .skip 4 * MOE_MAX_E               // router logits of one token
go_lv:        .skip 4 * MOE_MAX_K               // the top-k list: logits, ids (rank order)
go_sel:       .skip 4 * MOE_MAX_K
go_w:         .skip 4 * MOE_MAX_K               // weights (rank order)
go_ord:       .skip 4 * MOE_MAX_K               // slots in ascending expert id
go_cnt:       .skip 4 * MOE_MAX_E
go_off:       .skip 4 * MOE_MAX_E
go_fill:      .skip 4 * MOE_MAX_E
        .text

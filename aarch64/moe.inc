// ============================================================================
// moe.inc -- mixture-of-experts FFN (GGUF qwen35moe: Qwen3.6-35B-A3B),
// included by transformer.s.
//
//   moe_ffn(x0 layer-table entry)      in: buf_xb = the post-attention-normed
//                                      x; out: buf_xb = the FFN's output (the
//                                      caller adds the residual)
//   moe_range(x0 kind, x3 i0, x4 i1)   pool job items (gqa_attn_range with
//                                      packed argument 2)
//   tfb_moe(x0 layer-table entry)      a prompt chunk's FFN, by expert
//                                      (transformer_forward_batch)
//
// Per token (exact mode: the same bytes on every chip and thread count):
//   1. logits[e] = router[e] . x, one f32 dot per expert (dot_f32_avx2, the
//      fixed order of the W_a / W_b dots), split over threads by expert only
//   2. top-k by (logit descending, expert id ascending); -0 counts as +0, NaN
//      as -inf
//   3. w_j = (float)exp_f64(l_j - l_max) / S, S their float sum in rank order
//   4. x quantized once (quantize_x_q8_0); one pool job runs the selected
//      experts' gate and up rows (row blocks of 4, matmul_q8_0_range: each row
//      one dot); h = silu(gate) * up per expert
//   5. per expert y_e = down_e . h_e (tp_matmul_q8_0, h_e quantized on its own)
//   6. the shared expert: the layer's dense FFN, s = down (silu(g) * u), and
//      gs = (float)(1 / (1 + exp_f64(-(shg . x))))
//   7. out[r] = fma(gs, s[r], fma(w_e, y_e[r], ... fma(w_e0, y_e0[r], 0)))
//      with the experts in ascending id (not rank), the shared one last;
//      every term an fmla, one output lane each
// ============================================================================

        .equ    MOE_RB,         4               // rows per item of the gate | up job
        .equ    MOE_JOB,        2               // gqa_attn_range's packed argument for moe_range
                                                // (0 is the DeltaNet job, 1 a prompt chunk's phase job)
        // moe_job (written by moe_ffn before each dispatch, read by moe_range)
        .equ    MJ_W,           0               // router (kind 0), the experts' gate | up rows (kind 1)
        .equ    MJ_X,           8               // x (kind 0)
        .equ    MJ_DIM,         16
        .equ    MJ_E,           24
        .equ    MJ_F,           32
        .equ    MJ_RS,          40              // bytes of a gate / up row (kind 1)
        .equ    MJ_SIZE,        64
        // moe_ffn frame
        .equ    MF_GS,          112             // f32: the shared expert's gate
        .equ    MF_X,           120             // moe_route: x
        .equ    MF_FRAME,       128

        .global moe_ffn

// x0 = bytes of a row of K = x1 weights of engine type w2 (0 Q8_0, 2 Q4_K; fp16 block scales)
.macro  MOE_RS  dst, k, wt
        cmp     \wt, #2
        lsr     x16, \k, #1
        csel    x16, x16, \k, eq
        add     \dst, x16, \k, lsr #4
.endm

        .type moe_ffn, %function
moe_ffn:
        stp     x29, x30, [sp, #-MF_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8, d9, [sp, #96]
        ADDR    x19, g_ctx
        mov     x27, x0
        ldr     w20, [x19, #CTX_MOE_E]
        ldr     w21, [x19, #CTX_MOE_K]
        ldr     w22, [x19, #CTX_MOE_F]
        ldr     x23, [x19, #CTX_DIM]
        ADDR    x28, moe_job
        ldr     x1, [x19, #CTX_BUF_XB]
        bl      moe_route
        str     s0, [sp, #MF_GS]
        // 4. the selected experts' gate and up rows: x quantized once, one pool job
        ldr     x0, [x19, #CTX_BUF_XB]
        mov     x1, x23
        bl      quantize_x_q8_0
        ldrb    w24, [x27, #LT_MOE_WT_GU]
        mov     w0, w24
        bl      matmul_set_wq4
        ldr     x9, [x27, #LT_MOE_GU]
        str     x9, [x28, #MJ_W]
        MOE_RS  x9, x23, w24
        str     x9, [x28, #MJ_RS]
        mov     x0, #1
        mov     x1, #0
        mov     x2, #MOE_JOB
        mul     x3, x21, x22
        lsr     x3, x3, #1                      // k * 2F / MOE_RB items
        bl      tp_gqa_attn

        // h_e = silu(gate) * up; 5. y_e = down_e . h_e
        ldrb    w24, [x27, #LT_MOE_WT_DOWN]
        MOE_RS  x26, x22, w24                   // bytes of a down row (K = F)
        mul     x26, x26, x23                   // bytes of an expert's down rows
        mov     x24, #0                         // slot
9:
        ADDR    x9, moe_gu
        mul     x10, x24, x22
        add     x25, x9, x10, lsl #3            // moe_gu + slot * 2F * 4
        mov     x0, x25
        add     x1, x25, x22, lsl #2
        mov     x2, x22
        bl      silu_mul_avx2
        ldrb    w0, [x27, #LT_MOE_WT_DOWN]
        bl      matmul_set_wq4
        ADDR    x9, moe_sel
        ldr     w9, [x9, x24, lsl #2]
        ldr     x0, [x27, #LT_MOE_DOWN]
        madd    x0, x9, x26, x0
        mov     x1, x25
        ADDR    x2, moe_y
        mul     x10, x24, x23
        add     x2, x2, x10, lsl #2
        mov     x3, x23
        mov     x4, x22
        bl      tp_matmul_q8_0
        add     x24, x24, #1
        cmp     x24, x21
        b.lo    9b

        // 6b. the shared expert (the layer's dense FFN) into moe_y[k]
        SET_WT  LT_WT_GU
        ldr     x0, [x27, #LT_SLOT + 4*8]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_GATE]
        ldr     x3, [x19, #CTX_HIDDEN_DIM]
        add     x3, x3, x3
        mov     x4, x23
        bl      tp_matmul_q8_0
        ldr     x0, [x19, #CTX_BUF_GATE]
        ldr     x1, [x19, #CTX_BUF_UP]
        ldr     x2, [x19, #CTX_HIDDEN_DIM]
        bl      silu_mul_avx2
        SET_WT  LT_WT_DOWN
        ldr     x0, [x27, #LT_SLOT + 5*8]
        ldr     x1, [x19, #CTX_BUF_GATE]
        ADDR    x2, moe_y
        mul     x10, x21, x23
        add     x2, x2, x10, lsl #2
        mov     x3, x23
        ldr     x4, [x19, #CTX_HIDDEN_DIM]
        bl      tp_matmul_q8_0

        // 7. out = the fma chain, experts in ascending id, then the shared expert
        ldr     x0, [x19, #CTX_BUF_XB]
        ADDR    x1, moe_y
        ADDR    x2, moe_ord
        ADDR    x3, moe_w
        lsl     x4, x23, #2                     // bytes of a y row
        mul     x5, x21, x4
        add     x5, x1, x5                      // the shared expert's y
        ldr     s2, [sp, #MF_GS]
        mov     x6, #0                          // byte offset in the output
10:
        movi    v0.4s, #0
        mov     x7, #0
11:
        ldr     w8, [x2, x7, lsl #2]            // slot
        ldr     s1, [x3, x8, lsl #2]            // its weight
        madd    x9, x8, x4, x1
        ldr     q3, [x9, x6]
        fmla    v0.4s, v3.4s, v1.s[0]
        add     x7, x7, #1
        cmp     x7, x21
        b.lo    11b
        ldr     q3, [x5, x6]
        fmla    v0.4s, v3.4s, v2.s[0]
        str     q0, [x0, x6]
        add     x6, x6, #16
        cmp     x6, x4
        b.lo    10b

        ldp     d8, d9, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #MF_FRAME
        ret
        .size moe_ffn, . - moe_ffn

// moe_route(x0 layer-table entry, x1 x): steps 1-3 and 6a for x: moe_sel /
// moe_w (rank order), moe_ord, the --dump-experts record; s0 = the shared
// expert's gate. Frame and registers as moe_ffn's (x at MF_X).
        .type moe_route, %function
moe_route:
        stp     x29, x30, [sp, #-MF_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8, d9, [sp, #96]
        str     x1, [sp, #MF_X]
        ADDR    x19, g_ctx
        mov     x27, x0
        ldr     w20, [x19, #CTX_MOE_E]
        ldr     w21, [x19, #CTX_MOE_K]
        ldr     w22, [x19, #CTX_MOE_F]
        ldr     x23, [x19, #CTX_DIM]
        ADDR    x28, moe_job

        // 1. router logits, a pool job over the experts
        ldr     x9, [x27, #LT_MOE_ROUTER]
        str     x9, [x28, #MJ_W]
        ldr     x9, [sp, #MF_X]
        str     x9, [x28, #MJ_X]
        stp     x23, x20, [x28, #MJ_DIM]
        str     x22, [x28, #MJ_F]
        mov     x0, #0
        mov     x1, #0
        mov     x2, #MOE_JOB
        mov     x3, x20
        bl      tp_gqa_attn

        // 2. top-k: a list in rank order, larger logit first; an equal logit
        // never displaces an entry already there (a lower id)
        ADDR    x24, moe_logit
        ADDR    x25, moe_sel
        ADDR    x26, moe_lv
        mov     x9, #0                          // e
        mov     x10, #0                         // entries
        fmov    s3, wzr
        mov     w11, #0xFF800000                // -inf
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
        b.le    4f                              // not above the last: out
        mov     x12, x21                        // full: the last one drops out
        sub     x12, x12, #1
        b       3f
2:
        mov     x12, x10
        add     x10, x10, #1
3:
        cbz     x12, 31f
        sub     x13, x12, #1
        ldr     s1, [x26, x13, lsl #2]
        fcmp    s1, s0
        b.ge    31f                             // stays ahead (larger, or equal with a lower id)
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
        // 3. weights: exp(l_j - l_max) in f64, as f32; S in rank order; w_j = e_j / S
        ADDR    x24, moe_w
        mov     x11, #0                         // (exp_f64 clobbers x9, x10, v0-v3 only)
        fmov    s9, wzr                         // S
6:
        ldr     s0, [x26, x11, lsl #2]
        ldr     s1, [x26]
        fsub    s0, s0, s1
        fcvt    d0, s0
        bl      exp_f64
        fcvt    s0, d0
        str     s0, [x24, x11, lsl #2]
        fadd    s9, s9, s0
        add     x11, x11, #1
        cmp     x11, x21
        b.lo    6b
        mov     x9, #0
7:
        ldr     s0, [x24, x9, lsl #2]
        fdiv    s0, s0, s9
        str     s0, [x24, x9, lsl #2]
        add     x9, x9, #1
        cmp     x9, x21
        b.lo    7b
        // --dump-experts (test hook): the k ids in rank order, u32 each, per token and layer
        ADDR    x9, g_moe_dump_fd
        ldr     x0, [x9]
        cmp     x0, #0
        b.le    12f
        mov     x1, x25
        lsl     x2, x21, #2
        bl      sys_write_all
12:
        // the slots in ascending expert id (insertion sort of k <= 16)
        ADDR    x9, moe_ord
        mov     x10, #0
8:
        mov     x11, x10                        // slot x10 goes in at its place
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

        // 6a. the shared expert's gate: sigmoid(shg . x) in f64, as f32
        ldr     x0, [x27, #LT_MOE_SHG]
        ldr     x1, [sp, #MF_X]
        mov     x2, x23
        bl      dot_f32_avx2
        fcvt    d0, s0
        fneg    d0, d0
        bl      exp_f64
        fmov    d1, #1.0
        fadd    d0, d0, d1
        fdiv    d1, d1, d0
        fcvt    s0, d1
        ldp     d8, d9, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #MF_FRAME
        ret
        .size moe_route, . - moe_route

// ----------------------------------------------------------------------------
// tfb_moe(x0 layer-table entry): the mixture-of-experts FFN of a prompt chunk
// (transformer_forward_batch, after PH_POST; xb of every sequence normed and
// quantized), batched by expert:
//   a. each token routed as moe_route does for one token (its record of
//      --dump-experts in slot order)
//   b. the shared expert as the dense FFN of a chunk (tfb_mm, PH_SILU), down
//      into moe_bsh
//   c. the experts in ascending id, each over the tokens that picked it, in
//      ascending token order: their xb quantized (q8b_quant), one batched
//      matmul for the gate rows and one for the up rows, h = silu(gate) * up
//      quantized, one batched matmul for down; acc_t = fma(w, y, acc_t)
//   d. xb_t = fma(gs_t, s_t, acc_t)
// Every dot is the kernel's row result for that vector (q8b_plain: the bytes
// of one vector at a time) and acc_t gets its experts in ascending id, so a
// token's FFN is the bytes of moe_ffn's.
// x19 g_ctx, x20 E, x21 K, x22 F, x23 dim, x24 N, x27 entry
// ----------------------------------------------------------------------------
        .equ    TM_FRAME,       112
        .type tfb_moe, %function
tfb_moe:
        stp     x29, x30, [sp, #-TM_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     d8, [sp, #96]
        ADDR    x19, g_ctx
        mov     x27, x0
        ldr     w20, [x19, #CTX_MOE_E]
        ldr     w21, [x19, #CTX_MOE_K]
        ldr     w22, [x19, #CTX_MOE_F]
        ldr     x23, [x19, #CTX_DIM]
        ADDR    x9, tfb_n
        ldr     x24, [x9]

        // a. routes: moe_bsel / moe_bw [t * K + rank], moe_bgs[t]
        mov     x25, #0
1:
        mov     x0, x25
        bl      moe_xb
        mov     x1, x0
        mov     x0, x27
        bl      moe_route
        ADDR    x9, moe_bgs
        str     s0, [x9, x25, lsl #2]
        ADDR    x9, moe_bsel
        ADDR    x10, moe_bw
        ADDR    x11, moe_sel
        ADDR    x12, moe_w
        mul     x13, x25, x21
        add     x9, x9, x13, lsl #2
        add     x10, x10, x13, lsl #2
        mov     x13, #0
2:
        ldr     w14, [x11, x13, lsl #2]
        str     w14, [x9, x13, lsl #2]
        ldr     w14, [x12, x13, lsl #2]
        str     w14, [x10, x13, lsl #2]
        add     x13, x13, #1
        cmp     x13, x21
        b.lo    2b
        add     x25, x25, #1
        cmp     x25, x24
        b.lo    1b

        // b. the shared expert: gate | up on PH_POST's quantized xb, silu,
        // down into moe_bsh[t]
        SET_WT  LT_WT_GU
        ldr     x0, [x27, #LT_SLOT + 4*8]
        ldr     x1, [x19, #CTX_HIDDEN_DIM]
        add     x1, x1, x1
        mov     x2, x23
        mov     x3, #CTX_BUF_GATE
        bl      tfb_mm
        mov     x0, #PH_SILU
        bl      tfb_run
        SET_WT  LT_WT_DOWN
        ADDR    x0, moe_bsh
        lsl     x1, x23, #2
        mov     x2, x24
        bl      moe_outs
        ldr     x0, [x27, #LT_SLOT + 5*8]
        mov     x1, x23
        ldr     x2, [x19, #CTX_HIDDEN_DIM]
        mov     x3, x24
        bl      moe_bmm

        // c. the pairs grouped by expert: moe_cnt[e], moe_off[e]; moe_pt[p] the
        // token, moe_pw[p] its index in moe_bw, ascending token in each group
        ADDR    x9, moe_cnt
        mov     x10, #0
3:
        str     wzr, [x9, x10, lsl #2]
        add     x10, x10, #1
        cmp     x10, x20
        b.lo    3b
        ADDR    x10, moe_bsel
        mul     x11, x24, x21                   // pairs
        mov     x12, #0
4:
        ldr     w13, [x10, x12, lsl #2]
        ldr     w14, [x9, x13, lsl #2]
        add     w14, w14, #1
        str     w14, [x9, x13, lsl #2]
        add     x12, x12, #1
        cmp     x12, x11
        b.lo    4b
        ADDR    x10, moe_off                    // moe_off: group starts; moe_fill: cursors
        ADDR    x15, moe_fill
        mov     x12, #0
        mov     w13, #0
5:
        str     w13, [x10, x12, lsl #2]
        str     w13, [x15, x12, lsl #2]
        ldr     w14, [x9, x12, lsl #2]
        add     w13, w13, w14
        add     x12, x12, #1
        cmp     x12, x20
        b.lo    5b
        ADDR    x10, moe_bsel
        ADDR    x16, moe_pt
        ADDR    x17, moe_pw
        mov     x12, #0                         // pair index t * K + rank
6:
        ldr     w13, [x10, x12, lsl #2]
        ldr     w14, [x15, x13, lsl #2]
        add     w9, w14, #1
        str     w9, [x15, x13, lsl #2]
        udiv    x9, x12, x21
        str     w9, [x16, x14, lsl #2]
        str     w12, [x17, x14, lsl #2]
        add     x12, x12, #1
        cmp     x12, x11
        b.lo    6b

        // acc = 0
        ADDR    x9, moe_bacc
        mul     x10, x24, x23
        movi    v0.4s, #0
7:
        str     q0, [x9], #16
        subs    x10, x10, #4
        b.hi    7b

        // each expert with tokens, in ascending id
        mov     x25, #0                         // e
.Ltm_exp:
        ADDR    x9, moe_cnt
        ldr     w26, [x9, x25, lsl #2]          // n
        cbz     w26, .Ltm_next
        ADDR    x9, moe_off
        ldr     w28, [x9, x25, lsl #2]          // first pair
        // xb of its tokens, quantized as vectors 0 .. n-1
        mov     x0, #0
        bl      moe_qxb
        ADDR    x0, moe_bgu
        lsl     x1, x22, #3                     // 2F floats per vector
        mov     x2, x26
        bl      moe_outs
        ldrb    w0, [x27, #LT_MOE_WT_GU]
        bl      matmul_set_wq4
        ldrb    w9, [x27, #LT_MOE_WT_GU]
        MOE_RS  x10, x23, w9                    // bytes of a gate / up row
        mul     x11, x25, x22                   // gate rows: e * F
        mul     x11, x11, x10
        ldr     x0, [x27, #LT_MOE_GU]
        add     x0, x0, x11
        mov     x1, x22
        mov     x2, x23
        mov     x3, x26
        bl      moe_bmm
        ADDR    x0, moe_bgu                     // up: F floats further on
        add     x0, x0, x22, lsl #2
        lsl     x1, x22, #3
        mov     x2, x26
        bl      moe_outs
        ldrb    w9, [x27, #LT_MOE_WT_GU]
        MOE_RS  x10, x23, w9
        add     x11, x25, x20                   // up rows: (E + e) * F
        mul     x11, x11, x22
        mul     x11, x11, x10
        ldr     x0, [x27, #LT_MOE_GU]
        add     x0, x0, x11
        mov     x1, x22
        mov     x2, x23
        mov     x3, x26
        bl      moe_bmm
        // h = silu(gate) * up, quantized as vectors 0 .. n-1
        mov     x0, #1
        bl      moe_qxb
        ADDR    x0, moe_by
        lsl     x1, x23, #2
        mov     x2, x26
        bl      moe_outs
        ldrb    w0, [x27, #LT_MOE_WT_DOWN]
        bl      matmul_set_wq4
        ldrb    w9, [x27, #LT_MOE_WT_DOWN]
        MOE_RS  x10, x22, w9                    // bytes of a down row (K = F)
        mul     x11, x25, x23                   // rows e * dim
        mul     x11, x11, x10
        ldr     x0, [x27, #LT_MOE_DOWN]
        add     x0, x0, x11
        mov     x1, x23
        mov     x2, x22
        mov     x3, x26
        bl      moe_bmm
        // acc_t = fma(w, y, acc_t)
        ADDR    x9, moe_pt
        ADDR    x10, moe_pw
        ADDR    x11, moe_bw
        ADDR    x12, moe_by
        ADDR    x13, moe_bacc
        lsl     x14, x23, #2                    // bytes of a row
        mov     x15, #0                         // i
8:
        add     x16, x28, x15
        ldr     w17, [x9, x16, lsl #2]          // t
        ldr     w16, [x10, x16, lsl #2]
        ldr     s1, [x11, x16, lsl #2]          // w
        madd    x17, x17, x14, x13              // acc_t
        mov     x0, #0
81:
        ldr     q0, [x17, x0]
        ldr     q3, [x12, x0]
        fmla    v0.4s, v3.4s, v1.s[0]
        str     q0, [x17, x0]
        add     x0, x0, #16
        cmp     x0, x14
        b.lo    81b
        add     x12, x12, x14
        add     x15, x15, #1
        cmp     x15, x26
        b.lo    8b
.Ltm_next:
        add     x25, x25, #1
        cmp     x25, x20
        b.lo    .Ltm_exp

        // d. xb_t = fma(gs_t, s_t, acc_t)
        mov     x25, #0
9:
        mov     x0, x25
        bl      moe_xb
        ADDR    x9, moe_bgs
        ldr     s2, [x9, x25, lsl #2]
        lsl     x14, x23, #2
        ADDR    x10, moe_bacc
        madd    x10, x25, x14, x10
        ADDR    x11, moe_bsh
        madd    x11, x25, x14, x11
        mov     x12, #0
91:
        ldr     q0, [x10, x12]
        ldr     q3, [x11, x12]
        fmla    v0.4s, v3.4s, v2.s[0]
        str     q0, [x0, x12]
        add     x12, x12, #16
        cmp     x12, x14
        b.lo    91b
        add     x25, x25, #1
        cmp     x25, x24
        b.lo    9b

        ldr     d8, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #TM_FRAME
        ret

// moe_xb(x0 s) -> x0 = sequence s's xb (leaf)
moe_xb:
        ADDR    x9, tfb_slots
        mov     x10, #TFB_SZ
        madd    x9, x0, x10, x9
        ldr     x0, [x9, #(CTX_BUF_XB - TFB_LO)]
        ret

// moe_outs(x0 base, x1 stride, x2 n): q8b_out[i] = base + i * stride (leaf)
moe_outs:
        ADDR    x9, q8b_out
        mov     x10, #0
1:
        madd    x11, x10, x1, x0
        str     x11, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, x2
        b.lo    1b
        ret

// moe_bmm(x0 W, x1 M, x2 K, x3 n): q8b_out[i] = W @ (vector i of q8b_px /
// q8b_ps), i < n, one batched matmul (as tfb_mm)
moe_bmm:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x9, q8b_n
        str     x3, [x9]
        mov     x4, x2
        mov     x3, x1
        ADDR    x9, q8b_out
        ldr     x2, [x9]
        mov     x1, #0                          // inputs already quantized
        bl      tp_matmul_q8_0
        ADDR    x9, q8b_n
        str     xzr, [x9]
        ldp     x29, x30, [sp], #16
        ret

// moe_qxb(x0 what) (tfb_moe's registers: x22 F, x23 dim, x26 n, x28 the
// expert's first pair): vector i < n quantized by q8b_quant; what 0: pair i's
// token's xb (K = dim); 1: h_i = silu(gate_i) * up_i in moe_bgu (K = F),
// computed first
moe_qxb:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, #0                         // i
1:
        cbnz    x19, 2f
        ADDR    x9, moe_pt
        add     x10, x28, x20
        ldr     w0, [x9, x10, lsl #2]
        bl      moe_xb
        mov     x1, x23
        b       3f
2:
        ADDR    x9, moe_bgu
        mul     x10, x20, x22
        add     x0, x9, x10, lsl #3             // gate_i
        add     x1, x0, x22, lsl #2             // up_i
        mov     x2, x22
        bl      silu_mul_avx2
        ADDR    x9, moe_bgu
        mul     x10, x20, x22
        add     x0, x9, x10, lsl #3
        mov     x1, x22
3:
        mov     x2, x20
        mov     x3, x26
        bl      q8b_quant
        add     x20, x20, #1
        cmp     x20, x26
        b.lo    1b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size tfb_moe, . - tfb_moe

// ----------------------------------------------------------------------------
// moe_range(x0 kind, x3 i0, x4 i1)     (thread-safe: items write their own outputs)
//   kind 0: logits of experts [i0, i1)
//   kind 1: gate | up row blocks [i0, i1) of the selected experts: block b is
//           slot b / (F / 2), rows 4 * (b % (F / 2)) of [gate F | up F] of that
//           slot's expert, into moe_gu[slot]
// x19 = moe_job, x20 = item, x21 = i1, x22 = F / MOE_RB * 2 (blocks a slot)
// ----------------------------------------------------------------------------
        .type moe_range, %function
moe_range:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADDR    x19, moe_job
        mov     x20, x3
        mov     x21, x4
        cbnz    x0, .Lmr_gu
.Lmr_rt:
        cmp     x20, x21
        b.hs    .Lmr_done
        ldp     x9, x1, [x19, #MJ_W]            // router, x
        ldr     x2, [x19, #MJ_DIM]
        mul     x10, x20, x2
        add     x0, x9, x10, lsl #2
        bl      dot_f32_avx2
        ADDR    x9, moe_logit
        str     s0, [x9, x20, lsl #2]
        add     x20, x20, #1
        b       .Lmr_rt
.Lmr_gu:
        ldr     x22, [x19, #MJ_F]
        lsr     x22, x22, #1                    // blocks per slot: 2F / 4
1:
        cmp     x20, x21
        b.hs    .Lmr_done
        udiv    x23, x20, x22                   // slot
        msub    x24, x23, x22, x20              // block in the slot
        ldr     x10, [x19, #MJ_F]
        lsr     x11, x10, #2                    // blocks in a half
        sub     x12, x21, x20                   // blocks left in the job
        ADDR    x9, moe_sel
        ldr     w9, [x9, x23, lsl #2]           // the slot's expert
        mov     x13, #0                         // gate rows: expert e of the first E x F rows
        cmp     x24, x11
        b.lo    2f
        sub     x24, x24, x11
        ldr     x13, [x19, #MJ_E]               // up rows: E x F rows further on
2:
        sub     x14, x11, x24                   // blocks to the end of this half
        cmp     x12, x14
        csel    x12, x12, x14, lo
        add     x13, x13, x9                    // matrix row of the half's row 0: (E? + e) * F
        mul     x13, x13, x10
        ldr     x14, [x19, #MJ_RS]
        ldr     x0, [x19, #MJ_W]
        madd    x0, x13, x14, x0                // its rows
        ADDR    x2, moe_gu
        mul     x15, x23, x10
        add     x2, x2, x15, lsl #3             // moe_gu[slot]
        ldr     x16, [x19, #MJ_E]               // the up half (rows from E x F on): its F
        mul     x16, x16, x10                   // floats further on
        cmp     x13, x16
        b.lo    3f
        add     x2, x2, x10, lsl #2
3:
        mov     x1, #0
        ldr     x3, [x19, #MJ_DIM]
        lsl     x4, x24, #2                     // rows [4 b, 4 (b + n))
        add     x5, x24, x12
        lsl     x5, x5, #2
        add     x20, x20, x12
        bl      matmul_q8_0_range
        b       1b
.Lmr_done:
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size moe_range, . - moe_range

        .bss
        .balign 64
        .global g_moe_dump_fd
g_moe_dump_fd:  .skip   8                       // --dump-experts file, 0: none
moe_job:        .skip   MJ_SIZE
        .balign 16
moe_logit:      .skip   4 * MOE_MAX_E
moe_lv:         .skip   4 * MOE_MAX_K           // the top-k list: logits, ids (rank order)
moe_sel:        .skip   4 * MOE_MAX_K
moe_w:          .skip   4 * MOE_MAX_K           // weights (rank order)
moe_ord:        .skip   4 * MOE_MAX_K           // slots in ascending expert id
        .balign 64
moe_gu:         .skip   4 * 2 * MOE_MAX_F * MOE_MAX_K
moe_y:          .skip   4 * MOE_MAX_DIM * (MOE_MAX_K + 1)
        // tfb_moe: per token (TFB_PF_MAX), per pair (TFB_PF_MAX x MOE_MAX_K),
        // per expert; the expert's vectors (at most TFB_PF_MAX)
moe_bsel:       .skip   4 * TFB_PF_MAX * MOE_MAX_K      // routes: ids, weights (rank order)
moe_bw:         .skip   4 * TFB_PF_MAX * MOE_MAX_K
moe_pt:         .skip   4 * TFB_PF_MAX * MOE_MAX_K      // pairs by expert: token, index in moe_bw
moe_pw:         .skip   4 * TFB_PF_MAX * MOE_MAX_K
moe_bgs:        .skip   4 * TFB_PF_MAX                  // the shared expert's gate
moe_cnt:        .skip   4 * MOE_MAX_E
moe_off:        .skip   4 * MOE_MAX_E
moe_fill:       .skip   4 * MOE_MAX_E
        .balign 64
moe_bacc:       .skip   4 * MOE_MAX_DIM * TFB_PF_MAX    // the experts' sum
moe_bsh:        .skip   4 * MOE_MAX_DIM * TFB_PF_MAX    // the shared expert's output
moe_by:         .skip   4 * MOE_MAX_DIM * TFB_PF_MAX    // an expert's down outputs
moe_bgu:        .skip   4 * 2 * MOE_MAX_F * TFB_PF_MAX  // an expert's gate | up outputs
        .text

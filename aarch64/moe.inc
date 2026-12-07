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
//                                      (transformer_forward_batch): one pool
//                                      job each for the routes, the experts'
//                                      gate | up, their down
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
        .equ    MOE_BRT,        2               // moe_range kinds of tfb_moe (0, 1: moe_ffn)
        .equ    MOE_BGU,        3
        .equ    MOE_BDN,        4
                                                // (0 is the DeltaNet job, 1 a prompt chunk's phase job)
        // moe_job (written by moe_ffn before each dispatch, read by moe_range)
        .equ    MJ_W,           0               // router (kind 0), the experts' gate | up rows (kind 1)
        .equ    MJ_X,           8               // x (kind 0)
        .equ    MJ_DIM,         16
        .equ    MJ_E,           24
        .equ    MJ_F,           32
        .equ    MJ_RS,          40              // bytes of a gate / up row (kinds 1, 3)
        .equ    MJ_FGU,         48              // tfb_moe: q8_xfn of the gate | up rows, of
        .equ    MJ_FDN,         56              // the down rows (both 0: per expert)
        .equ    MJ_GW,          64              // the experts' gate | up rows (kind 3)
        .equ    MJ_DW,          72              // the experts' down rows (kind 4)
        .equ    MJ_RSD,         80              // bytes of a down row (kind 4)
        .equ    MJ_N,           88              // tokens of the chunk
        .equ    MJ_NA,          96              // experts with tokens (moe_act)
        .equ    MJ_DRB,         104             // output rows per item of the down job
        .equ    MOE_DRMAX,      64              // the down job: at most 64 rows an item,
        .equ    MOE_DIPT,       2               // at least 1 << 2 items a thread
        .equ    MJ_SIZE,        128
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
// expert's gate. moe_pick(x0 entry, x1 x, x2 its logits): steps 2-3 and 6a.
// Frame and registers as moe_ffn's (x at MF_X).
        .type moe_route, %function
moe_route:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        ADDR    x9, g_ctx
        ADDR    x10, moe_job
        ldr     x11, [x0, #LT_MOE_ROUTER]
        str     x11, [x10, #MJ_W]
        str     x1, [x10, #MJ_X]
        ldr     x11, [x9, #CTX_DIM]
        ldr     w12, [x9, #CTX_MOE_E]
        stp     x11, x12, [x10, #MJ_DIM]
        ldr     w11, [x9, #CTX_MOE_F]
        str     x11, [x10, #MJ_F]
        mov     x0, #0
        mov     x1, #0
        mov     x2, #MOE_JOB
        mov     x3, x12
        bl      tp_gqa_attn
        mov     x0, x19
        mov     x1, x20
        ADDR    x2, moe_logit
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        .type moe_pick, %function
moe_pick:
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
        mov     x24, x2
        ldr     w20, [x19, #CTX_MOE_E]
        ldr     w21, [x19, #CTX_MOE_K]
        ldr     w22, [x19, #CTX_MOE_F]
        ldr     x23, [x19, #CTX_DIM]

        // 2. top-k: a list in rank order, larger logit first; an equal logit
        // never displaces an entry already there (a lower id)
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
        .size moe_pick, . - moe_pick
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

        // the experts' kernels for one vector anywhere (q8_xfn): one pool job
        // over experts x row blocks each for gate | up and for down; else (0)
        // one batched matmul per expert and matrix
        ADDR    x28, moe_job
        ldrb    w0, [x27, #LT_MOE_WT_GU]
        bl      q8_xfn
        mov     x25, x0
        ldrb    w0, [x27, #LT_MOE_WT_DOWN]
        bl      q8_xfn
        cmp     x25, #0
        csel    x0, xzr, x0, eq
        cmp     x0, #0
        csel    x25, xzr, x25, eq
        stp     x25, x0, [x28, #MJ_FGU]

        // a. routes: one job (logits into moe_blogit[t] by blocks of experts,
        // and with q8_xfn x_t quantized into moe_qx[t]), then per token in
        // order moe_pick: moe_bsel / moe_bw [t * K + rank], moe_bgs[t]
        ldr     x9, [x27, #LT_MOE_ROUTER]
        str     x9, [x28, #MJ_W]
        stp     x23, x20, [x28, #MJ_DIM]
        str     x22, [x28, #MJ_F]
        str     x24, [x28, #MJ_N]
        mov     x0, #MOE_BRT
        mov     x1, #0
        mov     x2, #MOE_JOB
        add     x3, x20, #(MOE_RE - 1)
        lsr     x3, x3, #2                      // router items, then one a token
        ldr     x9, [x28, #MJ_FGU]
        cmp     x9, #0
        csel    x9, xzr, x24, eq
        add     x3, x3, x9
        bl      tp_gqa_attn
        mov     x25, #0
1:
        mov     x0, x25
        bl      moe_xb
        mov     x1, x0
        mov     x0, x27
        ADDR    x2, moe_blogit
        mul     x9, x25, x20
        add     x2, x2, x9, lsl #2
        bl      moe_pick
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

        ldr     x9, [x28, #MJ_FGU]
        cbz     x9, .Ltm_per_expert
        // c'. the experts with tokens in ascending id (moe_act), then one job
        // over them x blocks of 32 gate | up rows (h quantized per block into
        // moe_qh[pair]), one over blocks of output rows (down, the fma
        // chain in ascending id, the shared expert): steps c and d
        ADDR    x9, moe_cnt
        ADDR    x10, moe_act
        mov     x11, #0                         // e
        mov     x12, #0                         // experts with tokens
2:
        ldr     w13, [x9, x11, lsl #2]
        cbz     w13, 3f
        str     w11, [x10, x12, lsl #2]
        add     x12, x12, #1
3:
        add     x11, x11, #1
        cmp     x11, x20
        b.lo    2b
        str     x12, [x28, #MJ_NA]
        ldr     x9, [x27, #LT_MOE_GU]
        str     x9, [x28, #MJ_GW]
        ldrb    w9, [x27, #LT_MOE_WT_GU]
        MOE_RS  x10, x23, w9
        str     x10, [x28, #MJ_RS]
        ldr     x9, [x27, #LT_MOE_DOWN]
        str     x9, [x28, #MJ_DW]
        ldrb    w9, [x27, #LT_MOE_WT_DOWN]
        MOE_RS  x10, x22, w9
        str     x10, [x28, #MJ_RSD]
        mov     x0, #MOE_BGU
        mov     x1, #0
        mov     x2, #MOE_JOB
        lsr     x3, x22, #5                     // blocks of 32 rows an expert
        mul     x3, x3, x12
        bl      tp_gqa_attn
        // down: R rows an item, R = 64, halved while it does not divide dim
        // or gives fewer than 4 items a thread (down to 8)
        bl      tp_get_nthreads
        lsl     x10, x0, #MOE_DIPT
        mov     x9, #MOE_DRMAX
5:
        cmp     x9, #8
        b.ls    6f
        udiv    x11, x23, x9
        msub    x12, x11, x9, x23
        cbnz    x12, 51f
        cmp     x11, x10
        b.hs    6f
51:
        lsr     x9, x9, #1
        b       5b
6:
        str     x9, [x28, #MJ_DRB]
        mov     x0, #MOE_BDN
        mov     x1, #0
        mov     x2, #MOE_JOB
        udiv    x3, x23, x9
        bl      tp_gqa_attn
        b       .Ltm_ret

.Ltm_per_expert:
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
.Ltm_ret:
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
        cmp     x0, #MOE_BRT
        b.eq    moe_brt_range
        cmp     x0, #MOE_BGU
        b.eq    moe_bgu_range
        cmp     x0, #MOE_BDN
        b.eq    moe_bdn_range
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

// The vector layout of q8_quant_to / q8_xfn: VS(K) = K + 3K/8 bytes; the
// kernel's x7 / x8 / x16 / x17 for the vector at \v (K in \k).
.macro  MOE_VX  v, k
        mov     x7, \v
        add     x8, \v, \k
        add     x16, x8, \k, lsr #3
        add     x17, x16, \k, lsr #3
.endm

// ----------------------------------------------------------------------------
// moe_brt_range(x3 i0, x4 i1): kind MOE_BRT. Items [0, ceil(E / MOE_RE)):
// experts [MOE_RE i, MOE_RE i + MOE_RE) for every token t: logits[e] =
// router[e] . x_t (dot_f32_avx2, as kind 0) into moe_blogit[t * E + e] (the
// rows stay in cache for all tokens); items from there on, with MJ_FGU: x of
// token i - ceil(E / MOE_RE) quantized into moe_qx[t] (VS(dim) bytes each)
// x19 moe_job, x20 i, x21 i1, x22 e, x23 t, x24 dim, x25 E, x26 e end
// ----------------------------------------------------------------------------
        .equ    MOE_RE,         4               // router rows an item
        .type moe_brt_range, %function
moe_brt_range:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADDR    x19, moe_job
        mov     x20, x3
        mov     x21, x4
        ldp     x24, x25, [x19, #MJ_DIM]
1:
        cmp     x20, x21
        b.hs    9f
        add     x9, x25, #(MOE_RE - 1)
        lsr     x9, x9, #2                      // router items
        cmp     x20, x9
        b.hs    5f
        lsl     x22, x20, #2                    // first expert
        add     x26, x22, #MOE_RE
        cmp     x26, x25
        csel    x26, x26, x25, lo
        mov     x23, #0
2:
        mov     x0, x23
        bl      moe_xb
        str     x0, [sp, #-16]!
3:
        ldr     x9, [x19, #MJ_W]
        mul     x10, x22, x24
        add     x0, x9, x10, lsl #2
        ldr     x1, [sp]
        mov     x2, x24
        bl      dot_f32_avx2
        ADDR    x9, moe_blogit
        madd    x10, x23, x25, x22
        str     s0, [x9, x10, lsl #2]
        add     x22, x22, #1
        cmp     x22, x26
        b.lo    3b
        add     sp, sp, #16
        lsl     x22, x20, #2
        add     x23, x23, #1
        ldr     x9, [x19, #MJ_N]
        cmp     x23, x9
        b.lo    2b
        b       8f
5:
        sub     x23, x20, x9                    // token
        mov     x0, x23
        bl      moe_xb
        add     x9, x24, x24, lsr #1
        sub     x9, x9, x24, lsr #3             // VS(dim) = dim + 3 dim / 8
        ADDR    x2, moe_qx
        madd    x2, x23, x9, x2
        add     x3, x2, x24
        add     x4, x3, x24, lsr #3
        add     x5, x4, x24, lsr #3
        lsr     x1, x24, #5
        bl      q8_quant_to
8:
        add     x20, x20, #1
        b       1b
9:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size moe_brt_range, . - moe_brt_range

// ----------------------------------------------------------------------------
// moe_bgu_range(x3 i0, x4 i1): kind MOE_BGU. Item i: expert e = moe_act[i /
// (F / 32)], block b = i % (F / 32): rows [32 b, 32 b + 32) of its gate and of
// its up rows, for its pairs (tokens t ascending) in groups of MOE_GP: each
// tile of 16 rows runs on every pair of the group (x_t = moe_qx[t], MJ_FGU)
// while it is in cache, then per pair h = silu(g) * u (silu_mul_avx2) is
// quantized as block b of moe_qh[p] (VS(F) bytes each). Each row is one dot
// and each block of h quantizes on its own: the bytes of moe_qxb's vectors.
// x19 moe_job, x20 i, x21 i1, x22 the group's first pair, x23 pair end,
// x24 gate rows, x25 up rows, x26 b, x27 F, x28 dim; frame: [96] tile, [104]
// pair, [112] group end, [120] the tile's rows, [128] g | u per pair (64
// floats each)
// ----------------------------------------------------------------------------
        .equ    MOE_GP,         8               // pairs a tile serves before the next tile
        .equ    BG_BUF,         128
        .equ    BG_FRAME,       BG_BUF + MOE_GP * 256
        .type moe_bgu_range, %function
moe_bgu_range:
        sub     sp, sp, #BG_FRAME
        stp     x29, x30, [sp]
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, moe_job
        mov     x20, x3
        mov     x21, x4
        ldr     x27, [x19, #MJ_F]
        ldr     x28, [x19, #MJ_DIM]
1:
        cmp     x20, x21
        b.hs    9f
        lsr     x9, x27, #5                     // blocks an expert
        udiv    x10, x20, x9                    // index in moe_act
        msub    x26, x10, x9, x20               // b
        ADDR    x11, moe_act
        ldr     w11, [x11, x10, lsl #2]         // e
        ADDR    x12, moe_off
        ldr     w22, [x12, x11, lsl #2]
        ADDR    x12, moe_cnt
        ldr     w23, [x12, x11, lsl #2]
        add     x23, x23, x22
        ldr     x12, [x19, #MJ_RS]
        ldr     x13, [x19, #MJ_GW]
        mul     x14, x11, x27                   // gate: row e * F + 32 b
        add     x14, x14, x26, lsl #5
        madd    x24, x14, x12, x13
        ldr     x15, [x19, #MJ_E]               // up: (E + e) * F + 32 b
        add     x15, x15, x11
        mul     x15, x15, x27
        add     x15, x15, x26, lsl #5
        madd    x25, x15, x12, x13
2:                                              // a group of pairs
        cmp     x22, x23
        b.hs    8f
        add     x9, x22, #MOE_GP
        cmp     x9, x23
        csel    x9, x9, x23, lo
        str     x9, [sp, #112]
        str     xzr, [sp, #96]                  // tile 0..3: gate 16 s, then up 16 (s - 2)
3:
        ldr     x9, [sp, #96]
        ldr     x12, [x19, #MJ_RS]
        lsl     x12, x12, #4                    // bytes of 16 rows
        and     x10, x9, #1
        cmp     x9, #2
        csel    x11, x24, x25, lo
        madd    x11, x10, x12, x11
        str     x11, [sp, #120]
        str     x22, [sp, #104]
4:
        ldr     x10, [sp, #104]                 // pair
        ADDR    x9, moe_pt
        ldr     w9, [x9, x10, lsl #2]           // t
        add     x11, x28, x28, lsr #1
        sub     x11, x11, x28, lsr #3           // VS(dim)
        ADDR    x12, moe_qx
        madd    x12, x9, x11, x12               // x_t
        sub     x10, x10, x22
        add     x2, sp, #BG_BUF
        add     x2, x2, x10, lsl #8             // its g | u
        ldr     x9, [sp, #96]
        add     x2, x2, x9, lsl #6              // tile s: floats 16 s
        ldr     x0, [sp, #120]
        mov     x3, x28
        mov     x4, #0
        mov     x5, #16
        MOE_VX  x12, x28
        ldr     x9, [x19, #MJ_FGU]
        blr     x9
        ldr     x10, [sp, #104]
        add     x10, x10, #1
        str     x10, [sp, #104]
        ldr     x9, [sp, #112]
        cmp     x10, x9
        b.lo    4b
        ldr     x9, [sp, #96]
        add     x9, x9, #1
        str     x9, [sp, #96]
        cmp     x9, #4
        b.lo    3b
        str     x22, [sp, #104]                 // h per pair, quantized
5:
        ldr     x10, [sp, #104]
        sub     x10, x10, x22
        add     x0, sp, #BG_BUF
        add     x0, x0, x10, lsl #8
        add     x1, x0, #128
        mov     x2, #32
        bl      silu_mul_avx2
        ldr     x10, [sp, #104]
        add     x9, x27, x27, lsr #1
        sub     x9, x9, x27, lsr #3             // VS(F)
        ADDR    x11, moe_qh
        madd    x11, x10, x9, x11               // moe_qh[p]
        add     x2, x11, x26, lsl #5            // codes of block b
        add     x3, x11, x27                    // scales
        add     x3, x3, x26, lsl #2
        add     x4, x3, x27, lsr #3             // block sums
        add     x5, x4, x27, lsr #3             // int8 sums
        sub     x10, x10, x22
        add     x0, sp, #BG_BUF
        add     x0, x0, x10, lsl #8
        mov     x1, #1
        bl      q8_quant_to
        ldr     x10, [sp, #104]
        add     x10, x10, #1
        str     x10, [sp, #104]
        ldr     x9, [sp, #112]
        cmp     x10, x9
        b.lo    5b
        mov     x22, x9
        b       2b
8:
        add     x20, x20, #1
        b       1b
9:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #BG_FRAME
        ret
        .size moe_bgu_range, . - moe_bgu_range

// ----------------------------------------------------------------------------
// moe_bdn_range(x3 i0, x4 i1): kind MOE_BDN. Item r: output rows [R r, R r +
// R) of every token, R = MJ_DRB (a multiple of 8, at most 64). acc_t = 0; for
// each expert with tokens in ascending id (its R rows read once, in cache for
// all its pairs), for each of its pairs p (token t, weight w): y = its rows .
// h_p (moe_qh[p], MJ_FDN), acc_t = fma(w, y, acc_t); then xb_t = fma(gs_t,
// s_t, acc_t) (s_t in moe_bsh). The fma chain of moe_ffn's step 7, row for
// row, whatever R is.
// x19 moe_job, x20 r, x21 i1, x22 index in moe_act, x23 p, x24 pair end,
// x25 the expert's rows, x26 R r * 4 (byte offset in a row), x27 F, x28 dim;
// [sp, #96] y (R floats)
// ----------------------------------------------------------------------------
        .equ    BD_FRAME,       96 + 4 * MOE_DRMAX
        .type moe_bdn_range, %function
moe_bdn_range:
        sub     sp, sp, #BD_FRAME
        stp     x29, x30, [sp]
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, moe_job
        mov     x20, x3
        mov     x21, x4
        ldr     x27, [x19, #MJ_F]
        ldr     x28, [x19, #MJ_DIM]
1:
        cmp     x20, x21
        b.hs    9f
        ldr     x9, [x19, #MJ_DRB]
        mul     x26, x20, x9
        lsl     x26, x26, #2                    // R r floats, in bytes
        // acc_t = 0 on these rows
        ADDR    x11, moe_bacc
        add     x11, x11, x26
        ldr     x10, [x19, #MJ_N]
        movi    v0.4s, #0
2:
        mov     x12, x11
        add     x13, x11, x9, lsl #2
21:
        stp     q0, q0, [x12], #32
        cmp     x12, x13
        b.lo    21b
        add     x11, x11, x28, lsl #2
        subs    x10, x10, #1
        b.ne    2b
        mov     x22, #0
3:
        ldr     x9, [x19, #MJ_NA]
        cmp     x22, x9
        b.hs    6f
        ADDR    x9, moe_act
        ldr     w9, [x9, x22, lsl #2]           // e
        ADDR    x10, moe_off
        ldr     w23, [x10, x9, lsl #2]
        ADDR    x10, moe_cnt
        ldr     w24, [x10, x9, lsl #2]
        add     x24, x24, x23
        mul     x10, x9, x28                    // row e * dim + R r
        add     x10, x10, x26, lsr #2
        ldr     x11, [x19, #MJ_RSD]
        ldr     x12, [x19, #MJ_DW]
        madd    x25, x10, x11, x12
4:
        add     x10, x27, x27, lsr #1
        sub     x10, x10, x27, lsr #3           // VS(F)
        ADDR    x11, moe_qh
        madd    x11, x23, x10, x11
        mov     x0, x25
        add     x2, sp, #96
        mov     x3, x27
        mov     x4, #0
        ldr     x5, [x19, #MJ_DRB]
        MOE_VX  x11, x27
        ldr     x9, [x19, #MJ_FDN]
        blr     x9
        ADDR    x9, moe_pt
        ldr     w10, [x9, x23, lsl #2]          // t
        ADDR    x9, moe_pw
        ldr     w11, [x9, x23, lsl #2]
        ADDR    x9, moe_bw
        ldr     s1, [x9, x11, lsl #2]           // w
        ADDR    x9, moe_bacc
        mul     x10, x10, x28
        add     x9, x9, x10, lsl #2
        add     x9, x9, x26                     // acc_t, these rows
        ldr     x13, [x19, #MJ_DRB]
        add     x13, x9, x13, lsl #2
        add     x14, sp, #96
41:
        ldp     q2, q3, [x9]
        ldp     q4, q5, [x14], #32
        fmla    v2.4s, v4.4s, v1.s[0]
        fmla    v3.4s, v5.4s, v1.s[0]
        stp     q2, q3, [x9], #32
        cmp     x9, x13
        b.lo    41b
        add     x23, x23, #1
        cmp     x23, x24
        b.lo    4b
        add     x22, x22, #1
        b       3b
6:
        // xb_t = fma(gs_t, s_t, acc_t)
        mov     x22, #0
7:
        mov     x0, x22
        bl      moe_xb
        add     x0, x0, x26
        ADDR    x9, moe_bgs
        ldr     s1, [x9, x22, lsl #2]
        mul     x10, x22, x28
        lsl     x10, x10, #2
        add     x10, x10, x26
        ADDR    x9, moe_bacc
        add     x9, x9, x10
        ADDR    x11, moe_bsh
        add     x11, x11, x10
        ldr     x13, [x19, #MJ_DRB]
        add     x13, x0, x13, lsl #2
71:
        ldp     q2, q3, [x9], #32
        ldp     q4, q5, [x11], #32
        fmla    v2.4s, v4.4s, v1.s[0]
        fmla    v3.4s, v5.4s, v1.s[0]
        stp     q2, q3, [x0], #32
        cmp     x0, x13
        b.lo    71b
        add     x22, x22, #1
        ldr     x9, [x19, #MJ_N]
        cmp     x22, x9
        b.lo    7b
        add     x20, x20, #1
        b       1b
9:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #BD_FRAME
        ret
        .size moe_bdn_range, . - moe_bdn_range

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
        // the pool jobs of tfb_moe (q8_xfn): logits per token, the experts
        // with tokens, x per token and h per pair quantized (VS(K) = 11 K / 8)
moe_blogit:     .skip   4 * MOE_MAX_E * TFB_PF_MAX
moe_act:        .skip   4 * MOE_MAX_E
        .balign 64
moe_qx:         .skip   (MOE_MAX_DIM * 11 / 8) * TFB_PF_MAX
moe_qh:         .skip   (MOE_MAX_F * 11 / 8) * TFB_PF_MAX * MOE_MAX_K
        .text

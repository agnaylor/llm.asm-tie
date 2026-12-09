// ============================================================================
// arch.s -- what the model families after Qwen3 / Qwen3.5 change, for GGUF
// files: Llama 3.x, Mistral v0.3 and SmolLM2 (general.architecture llama),
// Qwen2 / Qwen2.5 and the models built on it (qwen2: Qwen2.5, Qwen2.5-Coder,
// DeepSeek-R1-Distill-Qwen), IBM Granite 3.x (granite: llama's layout with
// four scales, which gg_plan turns into CTX_EMB_MUL, CTX_ATT_SCALE,
// CTX_LOGIT_MUL and the RMSNorm epsilon), and Phi-4-mini (phi3).
// gg_plan sets CTX_ARCH / CTX_AFLAGS; every .asmbin and every Qwen3 / Qwen3.5
// GGUF file has both 0 and never comes here.
//
//   arch_qk          (x0 q, x1 k, x2 v, x3 layer table entry, x4 cos, x5 sin)
//                    in place of QK-Norm and RoPE of a full-attention layer:
//                    q, k, v biases (AF_QKV_BIAS), then RoPE on every q and k
//                    head: NeoX halves as Qwen3, or adjacent pairs
//                    (AF_ROPE_PAIRS: llama.cpp writes llama's q / k rows in
//                    the order of its own RoPE). Called by transformer_forward
//                    and per sequence by tfb_phase_one (thread-safe: writes
//                    only the three vectors).
//   arch_rope_freqs  ()  divides the RoPE inverse frequencies by
//                    rope_freqs.weight (Llama 3.1+ frequency scaling), once
//                    the arena has them
//   rope_pairs       (x0 vec, x1 cos, x2 sin, x3 rot_dim) leaf
//   arch_emb         (x0 embedding row of dim floats) times CTX_EMB_MUL, if
//                    set (Granite)
//   arch_logits      (x0 logits) times CTX_LOGIT_MUL, if set (Granite)
//   arch_rope_cs     compute_rope_cs (same arguments), then cos and sin times
//                    CTX_ROPE_AF when it is set (phi3: rope.scaling.attn_factor,
//                    llama.cpp's mscale of LongRoPE)
//
// The chat templates (arch_tpls) are data: per template the token sequences
// of a conversation's start, the text before and after a user turn, the end
// of an assistant turn, the special tokens a front end needs beyond those
// (READY only), and the texts of the two end-of-turn tokens.
// gg_tpl_compile (gguf.s) finds their special tokens in the vocabulary by
// text and writes g_tpl_seq; tok_tpl_chat (tokenizer.s) emits them.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .text
        .global arch_qk
        .global arch_rope_freqs
        .global arch_rope_yarn
        .global arch_emb
        .global arch_logits
        .global rope_pairs
        .global arch_rope_cs
        .global arch_tpls
        .global g_tok_tpl
        .global g_tpl_seq
        .global g_tpl_force
        .global g_spm

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// ----------------------------------------------------------------------------
// void arch_qk(float *q, float *k, float *v, const entry *lt, const float *cos,
//              const float *sin)
// x19 = g_ctx, x20 = q, x21 = k, x22 = v, x23 = entry, x24 = cos, x25 = sin,
// x26 = AF_* flags, x27 = head bytes, x28 = heads left
// ----------------------------------------------------------------------------
        .type arch_qk, %function
arch_qk:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        mov     x24, x4
        mov     x25, x5
        ldr     w26, [x19, #CTX_AFLAGS]
        tbz     w26, #1, 1f                     // AF_QKV_BIAS
        mov     x0, x20
        ldr     x1, [x23, #LT_SLOT + LT_BQ_SLOT * 8]
        ldr     x2, [x19, #CTX_Q_DIM]
        bl      vec_add_avx2
        mov     x0, x21
        ldr     x1, [x23, #LT_SLOT + LT_BK_SLOT * 8]
        ldr     x2, [x19, #CTX_KV_DIM]
        bl      vec_add_avx2
        mov     x0, x22
        ldr     x1, [x23, #LT_SLOT + LT_BV_SLOT * 8]
        ldr     x2, [x19, #CTX_KV_DIM]
        bl      vec_add_avx2
1:
        tbnz    w26, #3, 2f                     // AF_NO_ROPE (Granite 4.0-H)
        ldr     x27, [x19, #CTX_HEAD_DIM]
        lsl     x27, x27, #2
        ldr     x28, [x19, #CTX_N_HEADS]        // q heads, then the k heads
        bl      aq_rope_heads
        mov     x20, x21
        ldr     x28, [x19, #CTX_N_KV_HEADS]
        bl      aq_rope_heads
2:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size arch_qk, . - arch_qk

// RoPE on x28 heads from x20 (arch_qk's registers; advances x20)
aq_rope_heads:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
1:
        cbz     x28, 3f
        mov     x0, x20
        mov     x1, x24
        mov     x2, x25
        tbz     w26, #2, 2f                     // AF_ROPE_PAIRS
        ldr     x3, [x19, #CTX_ROT_DIM]
        bl      rope_pairs
        b       21f
2:
        mov     x3, #1
        ldr     x4, [x19, #CTX_ROT_DIM]
        bl      rope_apply_avx2
21:
        add     x20, x20, x27
        sub     x28, x28, #1
        b       1b
3:
        ldp     x29, x30, [sp], #16
        ret

// ----------------------------------------------------------------------------
// void rope_pairs(float *x, const float *cos, const float *sin, uint64 rot_dim)
// (x[2i], x[2i+1]) turned by angle i: x0 c - x1 s, x0 s + x1 c, for i <
// rot_dim / 2 (a multiple of 4: head_dim is a multiple of 32). Leaf.
// ----------------------------------------------------------------------------
        .type rope_pairs, %function
rope_pairs:
        lsr     x3, x3, #3                      // 4 pairs a step
        cbz     x3, 2f
1:
        ld2     {v0.4s, v1.4s}, [x0]
        ld1     {v2.4s}, [x1], #16
        ld1     {v3.4s}, [x2], #16
        fmul    v4.4s, v0.4s, v2.4s
        fmul    v6.4s, v1.4s, v3.4s
        fsub    v4.4s, v4.4s, v6.4s
        fmul    v5.4s, v0.4s, v3.4s
        fmul    v7.4s, v1.4s, v2.4s
        fadd    v5.4s, v5.4s, v7.4s
        st2     {v4.4s, v5.4s}, [x0], #32
        subs    x3, x3, #1
        b.ne    1b
2:
        ret
        .size rope_pairs, . - rope_pairs

// ----------------------------------------------------------------------------
// void arch_rope_cs(float *cos, float *sin, const double *inv_freq, uint64
// half_dim, uint64 pos): compute_rope_cs, then both tables times the float
// CTX_ROPE_AF unless it is 0 (as ggml: cosf(theta) * mscale).
// ----------------------------------------------------------------------------
        .type arch_rope_cs, %function
arch_rope_cs:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x3
        bl      compute_rope_cs
        ADDR    x9, g_ctx
        ldr     w10, [x9, #CTX_ROPE_AF]
        cbz     w10, 2f
        cbz     x21, 2f
        fmov    s0, w10
1:
        ldr     s1, [x19]
        fmul    s1, s1, s0
        str     s1, [x19], #4
        ldr     s2, [x20]
        fmul    s2, s2, s0
        str     s2, [x20], #4
        subs    x21, x21, #1
        b.ne    1b
2:
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size arch_rope_cs, . - arch_rope_cs

// ----------------------------------------------------------------------------
// void arch_rope_freqs(void): inv_freq[i] /= rope_freqs[i] (double), i <
// rot_dim / 2, when the file has rope_freqs.weight. Leaf.
// ----------------------------------------------------------------------------
        .type arch_rope_freqs, %function
arch_rope_freqs:
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_ROPE_FF]
        cbz     x10, 2f
        ldr     x11, [x9, #CTX_BUF_INV_FREQ]
        ldr     x12, [x9, #CTX_ROT_DIM]
        lsr     x12, x12, #1
        cbz     x12, 2f
1:
        ldr     s0, [x10], #4
        fcvt    d0, s0
        ldr     d1, [x11]
        fdiv    d1, d1, d0
        str     d1, [x11], #8
        subs    x12, x12, #1
        b.ne    1b
2:
        ret
        .size arch_rope_freqs, . - arch_rope_freqs

// ----------------------------------------------------------------------------
// void arch_rope_yarn(void): YaRN (GGUF rope.scaling.type yarn: factor s,
// original context L), llama.cpp's rope_yarn with beta_fast 32, beta_slow 1
// and ext_factor 1, on the double inverse frequencies inv[i] (i < rot_dim /
// 2), when CTX_YARN_S is set. With f(k) = base^(-2k / rot_dim) (inv[k], or
// inv[k - rot_dim / 2] / base past the table), low = max(0, floor(corr(32)))
// is one less than the count of k < rot_dim with f(k) >= 2 pi 32 / L, and
// high = min(rot_dim - 1, ceil(corr(1))) the first k with f(k) <= 2 pi / L:
// llama.cpp's corr dims without a logarithm. Then per i: y = clamp((i - low)
// / max(0.001, high - low), 0, 1), mix = 1 - y, inv[i] *= (1 - mix) / s +
// mix. CTX_ROPE_AF = (float)(1 + 0.1 ln s) (cos and sin times it): ln s by
// a fixed series, the same double operations as x86 (arch.asm). Leaf.
// ----------------------------------------------------------------------------
        .type arch_rope_yarn, %function
arch_rope_yarn:
        ADDR    x9, g_ctx
        ldr     w10, [x9, #CTX_YARN_S]
        cbz     w10, 9f
        fmov    s0, w10
        fcvt    d16, s0                         // s
        ldr     w10, [x9, #CTX_YARN_OCTX]
        ucvtf   d17, w10                        // L
        ldr     s0, [x9, #CTX_ROPE_THETA]
        fcvt    d18, s0                         // base
        ldr     x11, [x9, #CTX_BUF_INV_FREQ]
        ldr     x12, [x9, #CTX_ROT_DIM]         // d
        lsr     x13, x12, #1                    // n = d / 2
        cbz     x13, 9f
        ADDR    x10, ay_c
        ldp     d19, d20, [x10]                 // 2 pi, 32
        fmul    d21, d19, d20
        fdiv    d21, d21, d17                   // 2 pi 32 / L
        fdiv    d22, d19, d17                   // 2 pi / L
        // low: count of f(k) >= 2 pi 32 / L; high: the first f(k) <= 2 pi / L
        mov     x14, #0                         // k
        mov     x15, #0                         // count
        mov     x16, x12                        // first (d: none)
1:
        cmp     x14, x13
        b.hs    2f
        ldr     d0, [x11, x14, lsl #3]
        b       3f
2:
        sub     x10, x14, x13
        ldr     d0, [x11, x10, lsl #3]
        fdiv    d0, d0, d18
3:
        fcmp    d0, d21
        cinc    x15, x15, ge
        fcmp    d0, d22
        b.hi    4f
        cmp     x16, x12
        csel    x16, x14, x16, eq
4:
        add     x14, x14, #1
        cmp     x14, x12
        b.lo    1b
        subs    x15, x15, #1
        csel    x15, xzr, x15, lt               // low
        sub     x10, x12, #1
        cmp     x16, x10
        csel    x16, x10, x16, hi               // high
        scvtf   d23, x15                        // low
        scvtf   d24, x16
        fsub    d24, d24, d23                   // high - low
        ADDR    x10, ay_c
        ldp     d25, d26, [x10, #16]            // 0.001, 1.0
        fcmp    d24, d25
        fcsel   d24, d24, d25, gt               // max(0.001, high - low)
        movi    d27, #0
        mov     x14, #0
5:
        scvtf   d0, x14
        fsub    d0, d0, d23
        fdiv    d0, d0, d24                     // y
        fcmp    d0, d27
        fcsel   d0, d0, d27, gt
        fcmp    d0, d26
        fcsel   d0, d0, d26, lt                 // clamp(y, 0, 1)
        fsub    d1, d26, d0                     // mix
        fsub    d2, d26, d1
        fdiv    d2, d2, d16
        fadd    d2, d2, d1                      // (1 - mix) / s + mix
        ldr     d3, [x11, x14, lsl #3]
        fmul    d3, d3, d2
        str     d3, [x11, x14, lsl #3]
        add     x14, x14, #1
        cmp     x14, x13
        b.lo    5b
        // ln s: s = m 2^e, m in [1, 2); z = (m - 1) / (m + 1); ln m = 2 sum
        // z^(2j+1) / (2j+1), j < 24; ln s = ln m + e ln 2
        fmov    x10, d16
        lsr     x14, x10, #52
        sub     x14, x14, #1023                 // e (s > 1: a normal number)
        and     x10, x10, #0x000FFFFFFFFFFFFF
        orr     x10, x10, #0x3FF0000000000000
        fmov    d0, x10                         // m
        fsub    d1, d0, d26
        fadd    d2, d0, d26
        fdiv    d1, d1, d2                      // z
        fmul    d2, d1, d1                      // z^2
        movi    d3, #0                          // sum
        mov     x15, #0
6:
        lsl     x10, x15, #1
        add     x10, x10, #1
        scvtf   d4, x10
        fdiv    d4, d1, d4
        fadd    d3, d3, d4
        fmul    d1, d1, d2
        add     x15, x15, #1
        cmp     x15, #24
        b.lo    6b
        fadd    d3, d3, d3                      // ln m
        scvtf   d4, x14
        ADDR    x10, ay_c
        ldp     d5, d6, [x10, #32]              // ln 2, 0.1
        fmul    d4, d4, d5
        fadd    d3, d3, d4                      // ln s
        fmul    d3, d3, d6
        fadd    d3, d3, d26                     // 1 + 0.1 ln s
        fcvt    s3, d3
        str     s3, [x9, #CTX_ROPE_AF]
9:
        ret
        .size arch_rope_yarn, . - arch_rope_yarn

// ----------------------------------------------------------------------------
// void arch_emb(float *x): x[i] *= CTX_EMB_MUL, i < dim (a multiple of 32),
// when that is set. void arch_logits(float *z): z[i] *= CTX_LOGIT_MUL, i <
// vocab size (any number), when that is set. Leaves: x0-x2, x9-x11, v0-v2.
// ----------------------------------------------------------------------------
        .type arch_emb, %function
arch_emb:
        ADDR    x9, g_ctx
        ldr     s0, [x9, #CTX_EMB_MUL]
        fmov    w10, s0
        cbz     w10, 2f
        ldr     x1, [x9, #CTX_DIM]
        b       scale_f32_avx2
2:
        ret
        .size arch_emb, . - arch_emb

        .type arch_logits, %function
arch_logits:
        ADDR    x9, g_ctx
        ldr     s0, [x9, #CTX_LOGIT_MUL]
        fmov    w10, s0
        cbz     w10, 3f
        ldr     x11, [x9, #CTX_VOCAB_SIZE]
        dup     v0.4s, v0.s[0]
1:
        cmp     x11, #4
        b.lo    2f
        ldr     q1, [x0]
        fmul    v1.4s, v1.4s, v0.4s
        str     q1, [x0], #16
        sub     x11, x11, #4
        b       1b
2:
        cbz     x11, 3f
        ldr     s1, [x0]
        fmul    s1, s1, s0
        str     s1, [x0], #4
        sub     x11, x11, #1
        b       2b
3:
        ret
        .size arch_logits, . - arch_logits

// ----------------------------------------------------------------------------
// Chat templates. A sequence is items, then 0: 'S' len text: the special
// token with that text; 'T' len text: text, BPE-encoded as a piece of its
// own (the reference tokenizer splits at special tokens first). A template:
// .quad start, user prefix, user suffix (the generation prompt), end of an
// assistant turn, more special tokens (never written by the engine; READY
// lists them), then the texts (len, text) of the two end-of-turn tokens
// (CTX_EOS_1, CTX_EOS_2). Index: ARCH_TPL_* - 1 (gg_tpl_sniff).
// ----------------------------------------------------------------------------
.macro  TS text
        .byte   'S', .Le\@ - .Ls\@
.Ls\@:  .ascii  "\text"
.Le\@:
.endm
.macro  TT text
        .byte   'T', .Le\@ - .Ls\@
.Ls\@:  .ascii  "\text"
.Le\@:
.endm
.macro  TX text
        .byte   .Le\@ - .Ls\@
.Ls\@:  .ascii  "\text"
.Le\@:
.endm

        .section .rodata
        .balign 8
ay_c:           .double 6.283185307179586, 32.0, 0.001, 1.0  // arch_rope_yarn: 2 pi, beta_fast, 0.001, 1
                .double 0.6931471805599453, 0.1         // ln 2, 0.1
arch_tpls:
        // 1 Llama 3.1 / 3.2 / 3.3: the system header with its dates, as the
        // template writes it with no system message (date_string default)
        .quad   tl31_start, tl_pre, tl_suf, tl_close, tq_none, tl_eot, tl_eos
        // 2 Llama 3.0: begin_of_text only
        .quad   tl30_start, tl_pre, tl_suf, tl_close, tq_none, tl_eot, tl_eos
        // 3 DeepSeek-R1 (distills): <bos><User>...<Assistant>
        .quad   tr_start, tr_pre, tr_suf, tr_close, tq_none, tr_eos, tr_eos
        // 4 DeepSeek-R1 with "<think>\n" opening the reply (the later template)
        .quad   tr_start, tr_pre, tr_suft, tr_close, tq_none, tr_eos, tr_eos
        // 5 Qwen2.5 (and -Coder): ChatML with Qwen's default system message
        .quad   tq25_start, tq_pre, tq_suf, tq_close, tq_none, tq_imend, tq_eot
        // 6 ChatML without a system message
        .quad   tq_none, tq_pre, tq_suf, tq_close, tq_none, tq_imend, tq_eot
        // 7 Mistral v0.3: <s>[INST] user [/INST]answer</s>; the text around
        // the user's is one SentencePiece piece with it (tok_tpl_chat)
        .quad   tm_start, tm_pre, tm_suf, tm_close, tq_none, tm_eos, tm_eos
        // 8 SmolLM2: ChatML with SmolLM's default system message
        .quad   ts_start, tq_pre, tq_suf, tq_close, tq_none, tq_imend, tq_eot
        // 9 Granite 3.x: its default system message (no tools, no documents);
        // a space after every <|end_of_text|>, as the file's template writes it
        .quad   tg_start, tg_pre, tg_suf, tg_close, tq_none, tg_eot, tg_eot
        // 10 Phi-4-mini: <|role|>content<|end|>, no newlines, no default
        // system message; <|system|> for a front end's system message
        .quad   tq_none, tp_pre, tp_suf, tp_close, tp_more, tp_end, tp_eot
        // 11 Gemma 4: <bos><|turn>user\n...<turn|>\n<|turn>model\n and an empty
        // thought channel (thinking off), as the file's template writes it
        .quad   tgm_start, tgm_pre, tgm_suf, tgm_close, tq_none, tgm_eot, tgm_eos
        // 12 Gemma 4, a template without the empty thought channel
        .quad   tgm_start, tgm_pre, tgm_suf12, tgm_close, tq_none, tgm_eot, tgm_eos
        // 13 gpt-oss (harmony): the system message as the file's template writes
        // it with no tools and no developer message, today's date ('D'); the reply
        // ends at <|return|> or <|call|> (<|end|> ends a message, not the turn)
        .quad   tho_start, tho_pre, tho_suf, tho_close, tho_more, tho_ret, tho_call
        // 14 Granite 4.0: its default system message, a newline after every
        // <|end_of_text|> (no tools, no documents)
        .quad   tg4_start, tg_pre, tg4_suf, tg4_close, tq_none, tg_eot, tg_eot
        // 15 Granite 4.1: Granite 4.0's turns without a default system message
        .quad   tq_none, tg_pre, tg4_suf, tg4_close, tq_none, tg_eot, tg_eot
        // 16 ChatML with an empty system turn, the reply opened by an empty
        // <think></think> (thinking off): Granite 4.2, Nemotron 3
        .quad   tc_start, tq_pre, tc_suf, tq_close, tq_none, tq_imend, tq_imend
        // 17 template 16 after the BOS token <s> (Nemotron 3: add_bos_token)
        .quad   tn_start, tq_pre, tc_suf, tq_close, tq_none, tq_imend, tq_imend

tl31_start:
        TS      "<|begin_of_text|>"
        TS      "<|start_header_id|>"
        TT      "system"
        TS      "<|end_header_id|>"
        TT      "\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n"
        TS      "<|eot_id|>"
        .byte   0
tl30_start:
        TS      "<|begin_of_text|>"
        .byte   0
tl_pre:
        TS      "<|start_header_id|>"
        TT      "user"
        TS      "<|end_header_id|>"
        TT      "\n\n"
        .byte   0
tl_suf:
        TS      "<|eot_id|>"
        TS      "<|start_header_id|>"
        TT      "assistant"
        TS      "<|end_header_id|>"
        TT      "\n\n"
        .byte   0
tl_close:
        TS      "<|eot_id|>"
        .byte   0
tl_eot: TX      "<|eot_id|>"
tl_eos: TX      "<|end_of_text|>"

tr_start:
        TS      "<｜begin▁of▁sentence｜>"
        .byte   0
tr_pre:
        TS      "<｜User｜>"
        .byte   0
tr_suf:
        TS      "<｜Assistant｜>"
        .byte   0
tr_suft:
        TS      "<｜Assistant｜>"
        TS      "<think>"
        TT      "\n"
        .byte   0
tr_close:
        TS      "<｜end▁of▁sentence｜>"
        .byte   0
tr_eos: TX      "<｜end▁of▁sentence｜>"

tq25_start:
        TS      "<|im_start|>"
        TT      "system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."
        TS      "<|im_end|>"
        TT      "\n"
tq_none:
        .byte   0
tq_pre:
        TS      "<|im_start|>"
        TT      "user\n"
        .byte   0
tq_suf:
        TS      "<|im_end|>"
        TT      "\n"
        TS      "<|im_start|>"
        TT      "assistant\n"
        .byte   0
tq_close:
        TS      "<|im_end|>"
        TT      "\n"
        .byte   0
tq_imend: TX    "<|im_end|>"
tq_eot: TX      "<|endoftext|>"

tm_start:
        TS      "<s>"
        .byte   0
tm_pre:
        TS      "[INST]"
        TT      " "
        .byte   0
tm_suf:
        TT      " "
        TS      "[/INST]"
        .byte   0
tm_close:
        TS      "</s>"
        .byte   0
tm_eos: TX      "</s>"

ts_start:
        TS      "<|im_start|>"
        TT      "system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face"
        TS      "<|im_end|>"
        TT      "\n"
        .byte   0

tg_start:
        TS      "<|start_of_role|>"
        TT      "system"
        TS      "<|end_of_role|>"
        TT      "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant."
        TS      "<|end_of_text|>"
        TT      " "
        .byte   0
tg_pre:
        TS      "<|start_of_role|>"
        TT      "user"
        TS      "<|end_of_role|>"
        .byte   0
tg_suf:
        TS      "<|end_of_text|>"
        TT      " "
        TS      "<|start_of_role|>"
        TT      "assistant"
        TS      "<|end_of_role|>"
        .byte   0
tg_close:
        TS      "<|end_of_text|>"
        TT      " "
        .byte   0
tg_eot: TX      "<|end_of_text|>"

tg4_start:
        TS      "<|start_of_role|>"
        TT      "system"
        TS      "<|end_of_role|>"
        TT      "You are a helpful assistant. Please ensure responses are professional, accurate, and safe."
        TS      "<|end_of_text|>"
        TT      "\n"
        .byte   0
tg4_suf:
        TS      "<|end_of_text|>"
        TT      "\n"
        TS      "<|start_of_role|>"
        TT      "assistant"
        TS      "<|end_of_role|>"
        .byte   0
tg4_close:
        TS      "<|end_of_text|>"
        TT      "\n"
        .byte   0

tc_start:
        TS      "<|im_start|>"
        TT      "system\n"
        TS      "<|im_end|>"
        TT      "\n"
        .byte   0
tn_start:
        TS      "<s>"
        TS      "<|im_start|>"
        TT      "system\n"
        TS      "<|im_end|>"
        TT      "\n"
        .byte   0
tc_suf:
        TS      "<|im_end|>"
        TT      "\n"
        TS      "<|im_start|>"
        TT      "assistant\n"
        TS      "<think>"
        TS      "</think>"
        .byte   0

tp_pre:
        TS      "<|user|>"
        .byte   0
tp_suf:
        TS      "<|end|>"
        TS      "<|assistant|>"
        .byte   0
tp_close:
        TS      "<|end|>"
        .byte   0
tp_more:
        TS      "<|system|>"
        .byte   0
tp_end: TX      "<|end|>"
tp_eot: TX      "<|endoftext|>"

tgm_start:
        TS      "<bos>"
        .byte   0
tgm_pre:
        TS      "<|turn>"
        TT      "user\n"
        .byte   0
tgm_suf:
        TS      "<turn|>"
        TT      "\n"
        TS      "<|turn>"
        TT      "model\n"
        TS      "<|channel>"
        TT      "thought\n"
        TS      "<channel|>"
        .byte   0
tgm_suf12:
        TS      "<turn|>"
        TT      "\n"
        TS      "<|turn>"
        TT      "model\n"
        .byte   0
tgm_close:
        TS      "<turn|>"
        TT      "\n"
        .byte   0
tgm_eot: TX     "<turn|>"
tgm_eos: TX     "<eos>"

tho_start:
        TS      "<|start|>"
        TT      "system"
        TS      "<|message|>"
        TT      "You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: "
        .byte   'D', 0
        TT      "\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message."
        TS      "<|end|>"
        .byte   0
tho_pre:
        TS      "<|start|>"
        TT      "user"
        TS      "<|message|>"
        .byte   0
tho_suf:
        TS      "<|end|>"
        TS      "<|start|>"
        TT      "assistant"
        .byte   0
tho_close:
        TS      "<|end|>"
        .byte   0
tho_more:
        TS      "<|channel|>"
        .byte   0
tho_ret: TX     "<|return|>"
tho_call: TX    "<|call|>"

        .data
        .balign 8
g_tpl_force:                                    // tok_tpl_chat: -1: a conversation starts at
        .quad   -1                              // position 0; 0 / 1: the caller says (worker)

        .bss
        .balign 8
g_tok_tpl:                                      // the kind (1..10, arch_tpls) of the file's template
                                                // in g_tpl_seq; 0: none (Qwen3, Qwen3.5)
        .skip   8
g_tpl_seq:                                      // TPL_SEQS sequences of TPL_ITEMS {u64 kind, u64 value}:
        .skip   TPL_SEQS * TPL_ITEMS * 16       // 1 token id, 2 text (len, bytes); kind 0 ends
g_spm:                                          // a SentencePiece vocabulary (SPM_*, constants.inc):
        .skip   SPM_SIZE                        // gguf.s gg_spm_post fills it, tokenizer.s reads it

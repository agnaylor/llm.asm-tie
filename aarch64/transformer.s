// ============================================================================
// transformer.s -- AArch64 port of shared/transformer.asm (FAST_Q8=1 path).
// Qwen3 and Qwen3.5 transformer forward pass and .asmbin model loader
// (v1 / v2: Qwen3; v3: Qwen3.5, x86 code under %ifdef QWEN35).
//
//   - Q8_0 or Q4_0 tied embeddings + LM head; layer projections of a Qwen3
//     file Q8_0, Q4_0 or Q4_K per group, selected per matmul with matmul_set_wq4
//   - full-attention layer: RMSNorm -> fused Q/K/V (+ gate) matmul -> per-head
//     QK-Norm -> split-half NeoX RoPE on the rotary dims -> head-major KV-cache
//     -> GQA attention -> (sigmoid output gate) -> O-proj + residual
//   - Gated DeltaNet layer (v3): RMSNorm -> fused [qkv | z] matmul, fp32 a / b
//     dots -> causal conv (kernel 4) + SiLU -> per head: l2 norm, decay and
//     write strength, state update, gated RMSNorm -> out-proj + residual
//   - both: RMSNorm -> fused gate/up -> SwiGLU -> down + residual
//   - final RMSNorm -> tied LM head logits
// The model is read by loader.s (model_load), which turns the file's layer
// layout (uniform stride in v1 / v2, the descriptor table in v3) into one
// table of pointers (CTX_LAYER_TAB) that transformer_forward walks.
// model_init opens the file for it and allocates the arena.
//
// Exports (AAPCS64, same names as x86):
//   g_ctx                (CTX_SIZE bytes, .bss, layout in constants.inc)
//   model_init           (x0 path, x1 max_seq_override) -> x0 = 0 / -1 / -2 / -3 / -4
//   model_free           ()
//   transformer_forward  (x0 token_id, x1 pos, x2 compute_logits)
//   gqa_attn_range       (x0 layer_kv_base, x1 pos,
//                         x2 (gqa_ratio << 32) | att_scale_bits, x3 h0, x4 h1)
//                        Thread-safe: reads g_ctx / buf_q / KV cache, writes only
//                        the per-head slices of buf_att_scr and buf_att_out.
//                        x2 = 0 selects the DeltaNet head job instead:
//                        deltanet_heads_range(h0, h1), parameters in g_dn_job
//                        (this is how the pool runs it: tp_gqa_attn(0, 0, 0, H)).
//   deltanet_heads_range (x0 h0, x1 h1)  Thread-safe: per head, reads its q / k /
//                        v slices and a / b, writes its state, q / k slices
//                        (normalised in place) and its slice of buf_att_out.
// Never touches x18; sp stays 16-byte aligned.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .text
        .global g_ctx
        .global g_model_err
        .global g_kv_f16
        .global g_mem_div
        .global g_mem_low
        .global g_prompt_cap
        .global g_gb_widen
        .global model_init
        .global model_free
        .global transformer_forward
        .global gqa_attn_range
        .global deltanet_heads_range
        // shared with loader.s
        .global model_check
        .global model_check_v3
        .global model_layer_table
        .global g_slot_len
        .global me_range, me_short, me_tokhdr, me_tok, me_tokoffs, me_tokids, me_v3_q35q4, me_v3_q4tab, me_lin
        .global mc_tok_default, mi_tok_zero

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// KVHALF reg, tmp: reg (bytes of float32 values, a multiple of 128) -> the
// bytes of those values in the KV cache: 4 a value, 2 with --kv f16, 17 per
// 16 with --kv q8 (32 int8 and a 16-bit scale a block). Clobbers tmp, flags.
.macro  KVHALF reg, tmp
        adrp    \tmp, g_kv_f16
        ldr     \tmp, [\tmp, :lo12:g_kv_f16]
        cmp     \tmp, #2
        b.eq    .Lkvq\@
        lsr     \reg, \reg, \tmp
        b       .Lkvd\@
.Lkvq\@:
        lsr     \tmp, \reg, #6
        add     \reg, \tmp, \reg, lsr #2
.Lkvd\@:
.endm

// KV_LD8Q aq, as: v0-v7 = the 32 values of the 8-bit block at aq (int8) with
// the 16-bit scale at as, widened exactly to float32: int8 * scale, a product
// float32 holds exactly. Clobbers v8-v11, v13.
.macro  KV_LD8Q aq, as
        ldr     h13, [\as]
        fcvt    s13, h13
        ldp     q10, q11, [\aq]
        sxtl    v8.8h, v10.8b
        sxtl2   v9.8h, v10.16b
        sxtl    v0.4s, v8.4h
        sxtl2   v1.4s, v8.8h
        sxtl    v2.4s, v9.4h
        sxtl2   v3.4s, v9.8h
        sxtl    v8.8h, v11.8b
        sxtl2   v9.8h, v11.16b
        sxtl    v4.4s, v8.4h
        sxtl2   v5.4s, v8.8h
        sxtl    v6.4s, v9.4h
        sxtl2   v7.4s, v9.8h
        scvtf   v0.4s, v0.4s
        scvtf   v1.4s, v1.4s
        scvtf   v2.4s, v2.4s
        scvtf   v3.4s, v3.4s
        scvtf   v4.4s, v4.4s
        scvtf   v5.4s, v5.4s
        scvtf   v6.4s, v6.4s
        scvtf   v7.4s, v7.4s
        fmul    v0.4s, v0.4s, v13.s[0]
        fmul    v1.4s, v1.4s, v13.s[0]
        fmul    v2.4s, v2.4s, v13.s[0]
        fmul    v3.4s, v3.4s, v13.s[0]
        fmul    v4.4s, v4.4s, v13.s[0]
        fmul    v5.4s, v5.4s, v13.s[0]
        fmul    v6.4s, v6.4s, v13.s[0]
        fmul    v7.4s, v7.4s, v13.s[0]
.endm

// KVQ_ROW src, dst: one row of head_dim (x12 / 4) float32 values at src into
// the 8-bit cache row at dst, llama.cpp's q8_0 per block of 32: amax = the
// largest |x|, d = amax / 127 (float32 division), the scale is d rounded to
// a 16-bit float (to nearest even), stored after the row's head_dim int8;
// q = x * (1 / d) rounded to the nearest integer, ties to even (0 when the
// scale is 0). The same operations as x86 (vdivps, vcvtps2ph, vcvtps2dq).
// Clobbers x9, x10, x15, x16, v0-v7, v16-v23.
.macro  KVQ_ROW src, dst
        lsr     x15, x12, #2
        add     x16, \dst, x15                  // the row's scales
        mov     x9, #0
.Lkvqr\@:
        add     x10, \src, x9
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x10], #64
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x10]
        fabs    v16.4s, v0.4s
        fabs    v17.4s, v1.4s
        fabs    v18.4s, v2.4s
        fabs    v19.4s, v3.4s
        fabs    v20.4s, v4.4s
        fabs    v21.4s, v5.4s
        fabs    v22.4s, v6.4s
        fabs    v23.4s, v7.4s
        fmax    v16.4s, v16.4s, v17.4s
        fmax    v18.4s, v18.4s, v19.4s
        fmax    v20.4s, v20.4s, v21.4s
        fmax    v22.4s, v22.4s, v23.4s
        fmax    v16.4s, v16.4s, v18.4s
        fmax    v20.4s, v20.4s, v22.4s
        fmax    v16.4s, v16.4s, v20.4s
        fmaxv   s16, v16.4s                     // amax
        movz    w10, #0x42FE, lsl #16
        fmov    s17, w10                        // 127.0
        fdiv    s18, s16, s17                   // d
        fcvt    h19, s18
        str     h19, [x16], #2
        fcvt    s19, h19
        fmov    s20, #1.0
        fdiv    s21, s20, s18                   // 1 / d
        movi    d22, #0
        fcmp    s19, #0.0
        fcsel   s21, s21, s22, ne
        fmul    v0.4s, v0.4s, v21.s[0]
        fmul    v1.4s, v1.4s, v21.s[0]
        fmul    v2.4s, v2.4s, v21.s[0]
        fmul    v3.4s, v3.4s, v21.s[0]
        fmul    v4.4s, v4.4s, v21.s[0]
        fmul    v5.4s, v5.4s, v21.s[0]
        fmul    v6.4s, v6.4s, v21.s[0]
        fmul    v7.4s, v7.4s, v21.s[0]
        fcvtns  v0.4s, v0.4s
        fcvtns  v1.4s, v1.4s
        fcvtns  v2.4s, v2.4s
        fcvtns  v3.4s, v3.4s
        fcvtns  v4.4s, v4.4s
        fcvtns  v5.4s, v5.4s
        fcvtns  v6.4s, v6.4s
        fcvtns  v7.4s, v7.4s
        sqxtn   v0.4h, v0.4s
        sqxtn2  v0.8h, v1.4s
        sqxtn   v2.4h, v2.4s
        sqxtn2  v2.8h, v3.4s
        sqxtn   v4.4h, v4.4s
        sqxtn2  v4.8h, v5.4s
        sqxtn   v6.4h, v6.4s
        sqxtn2  v6.8h, v7.4s
        sqxtn   v0.8b, v0.8h
        sqxtn2  v0.16b, v2.8h
        sqxtn   v4.8b, v4.8h
        sqxtn2  v4.16b, v6.8h
        add     x10, \dst, x9, lsr #2
        stp     q0, q4, [x10]
        add     x9, x9, #128
        cmp     x9, x12
        b.lo    .Lkvqr\@
.endm

// KV_STORE_Q: KV_STORE_H with --kv q8 (KVQ_ROW for each head's K and V row).
// Clobbers x9, x10, x15, x16, v0-v7, v16-v23.
.macro  KV_STORE_Q
2010:
        KVQ_ROW x1, x0
        KVQ_ROW x3, x2
        add     x1, x1, x12
        add     x3, x3, x12
        add     x0, x0, x13
        add     x2, x2, x13
        subs    x14, x14, #1
        b.ne    2010b
.endm

// KV_LD8H addr: v0-v7 = the 32 16-bit floats at addr widened exactly to
// float32 (the 128 bytes a float32 row would give with four ldp q).
.macro  KV_LD8H addr
        ldp     q6, q7, [\addr]
        fcvtl   v0.4s, v6.4h
        fcvtl2  v1.4s, v6.8h
        fcvtl   v2.4s, v7.4h
        fcvtl2  v3.4s, v7.8h
        ldp     q6, q7, [\addr, #32]
        fcvtl   v4.4s, v6.4h
        fcvtl2  v5.4s, v6.8h
        fcvtl   v6.4s, v7.4h
        fcvtl2  v7.4s, v7.8h
.endm

// KV_STORE_H: the K, V store loop with --kv f16: x1 / x3 = this token's K / V
// (float32, x12 bytes a head), x0 / x2 = their cache rows (x13 bytes between
// heads), x14 = heads. Each value rounded to the nearest 16-bit float, ties
// to even (FPCR's default, as x86 vcvtps2ph imm 0). Clobbers x9, x10, v0-v3.
.macro  KV_STORE_H
2000:
        mov     x9, #0
2001:
        cmp     x9, x12
        b.hs    2002f
        add     x10, x1, x9
        ldp     q0, q1, [x10]
        add     x10, x3, x9
        ldp     q2, q3, [x10]
        fcvtn   v0.4h, v0.4s
        fcvtn2  v0.8h, v1.4s
        fcvtn   v2.4h, v2.4s
        fcvtn2  v2.8h, v3.4s
        add     x10, x0, x9, lsr #1
        str     q0, [x10]
        add     x10, x2, x9, lsr #1
        str     q2, [x10]
        add     x9, x9, #32
        b       2001b
2002:
        add     x1, x1, x12
        add     x3, x3, x12
        add     x0, x0, x13
        add     x2, x2, x13
        subs    x14, x14, #1
        b.ne    2000b
.endm

        // g_dn_job: parameters of the DeltaNet head job (deltanet_layer ->
        // deltanet_heads_range)
        .equ    DN_LIN_ORD, 0                   // DeltaNet layer ordinal
        .equ    DN_NEGEXPA, 8                   // f32[H] -exp(A_log)
        .equ    DN_DT_BIAS, 16                  // f32[H]
        .equ    DN_GNORM_W, 24                  // f32[128]
        .equ    DN_QSCALE,  32                  // f32 1 / sqrt(Dk)
        .equ    DN_NTOK,    40                  // 0: one token (g_ctx's buffers); B: the
                                                // tokens of a prompt chunk, slots 0..B-1 in order

// align reg up to 64 bytes
.macro  ALIGN64 reg
        add     \reg, \reg, #63
        and     \reg, \reg, #~63
.endm

// ----------------------------------------------------------------------------
// int64 model_init(const char *path, uint64 max_seq_override)
// Returns 0 on success, negative error code on failure (same codes as x86).
// Frame: x29/x30, x19..x28 saved at [sp, 0..96), struct stat at [sp, 96).
// x19 = g_ctx, x20 = max_seq_override, x21 = fd, x22 = file size,
// x24 = running arena offset. -2 / -3 / -5 are the loader's (model_load).
// ----------------------------------------------------------------------------
        .equ    MI_STAT, 96
        .equ    MI_FRAME, 96 + STAT_SIZE

.macro  ALLOC_BUF off, sizereg
        ALIGN64 x24
        str     x24, [x19, #\off]
        add     x24, x24, \sizereg
.endm

        .type model_init, %function
model_init:
        stp     x29, x30, [sp, #-MI_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]

        ADDR    x19, g_ctx
        mov     x20, x1                         // max_seq_override

        // A model loaded before this program started (bare metal: the load
        // step of the engine interface): only the arena is left.
        ADDR    x9, g_ld
        ldr     x10, [x9, #LD_STATE]
        cbz     x10, 1f
        ldr     x21, [x9, #LD_LAYOUT]
        bl      q8_layout_id
        cmp     x0, x21
        b.eq    .Lmi_loaded
        adr     x0, me_layout
        adrp    x9, g_model_err
        str     x0, [x9, :lo12:g_model_err]
        mov     x0, #-5
        b       .Lmi_ret
1:
        ADDR    x9, g_gm_on                     // no Gemma 4 model until gguf.s says so
        str     xzr, [x9]
        // Open .asmbin read-only
        bl      sys_openat_ro
        tbnz    x0, #63, .Lmi_err
        mov     x21, x0                         // fd

        // fstat to get file size
        add     x1, sp, #MI_STAT
        bl      sys_fstat
        tbnz    x0, #63, .Lmi_err_close
        ldr     x22, [sp, #MI_STAT + STAT_ST_SIZE]

        // Read it through the streaming loader (loader.s): header checks,
        // dimensions and pointers into g_ctx, every tensor in its kernel's
        // layout. Nothing stays mapped.
        mov     x0, x21
        mov     x1, x22
        bl      ld_linux_load
        mov     x23, x0
        mov     x0, x21
        bl      sys_close
        mov     x0, x23
        cbnz    x0, .Lmi_ret
.Lmi_loaded:
        ldr     x9, [x19, #CTX_MAX_SEQ]         // the header's value
        cbz     x20, .Lmi_arena
        cmp     x20, x9
        b.hi    .Lmi_arena
        str     x20, [x19, #CTX_MAX_SEQ]
.Lmi_arena:
        // KV cache precision (g_kv_f16: 0 f32, 1 f16 by default, 2 --kv f16,
        // 3 --kv q8 -> 0 f32, 1 f16, 2 q8): Qwen3.5 (DeltaNet layers) and
        // head_dim > 256 keep 32 bits; q8 needs head_dim <= 128 and not
        // Gemma 4 (as on x86)
        ADDR    x10, g_kv_f16
        ldr     x11, [x10]
        ldr     x9, [x19, #CTX_N_LIN]
        ldr     x12, [x19, #CTX_HEAD_DIM]
        cmp     x12, #256
        csinc   x9, x9, xzr, ls
        cbz     x9, 1f
        cmp     x11, #2
        b.eq    .Lmi_err_kv
        b.hi    .Lmi_err_kvq
        mov     x11, #0
1:
        cmp     x11, #3
        b.ne    2f
        cmp     x12, #128
        b.hi    .Lmi_err_kvq
        ADDR    x9, g_gm_on                     // Gemma 4: its own KV store
        ldr     x9, [x9]                        // (gemma.inc), f32 and f16
        cbnz    x9, .Lmi_err_kvq
        mov     x11, #2
        b       3f
2:
        cmp     x11, #0
        cset    x11, ne
3:
        str     x11, [x10]
        bl      ctx_mem_cap                     // as much context as memory holds
        // prompt buffer: the larger of MAX_PROMPT_TOKENS and the context
        ldr     x9, [x19, #CTX_MAX_SEQ]
        mov     x10, #MAX_PROMPT_TOKENS
        cmp     x9, x10
        csel    x9, x9, x10, hi
        ADDR    x10, g_prompt_cap
        str     x9, [x10]
        bl      ctx_alloc_arena
        b       .Lmi_ret
.Lmi_err_kvq:
        ADDR    x0, msg_err_kvq8
        b       1f
.Lmi_err_kv:
        ADDR    x0, msg_err_kv16
1:
        adrp    x9, g_model_err
        str     x0, [x9, :lo12:g_model_err]
        mov     x0, #-5
        b       .Lmi_ret

.Lmi_err_arena:
        mov     x0, #-4
        b       .Lmi_ret
.Lmi_err_close:
        mov     x0, x21
        bl      sys_close
.Lmi_err:
        mov     x0, #-1
.Lmi_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #MI_FRAME
        ret
        .size model_init, . - model_init


// ----------------------------------------------------------------------------
// void ctx_mem_cap(void): with g_mem_div set (main.s: the slots times
// --mem-share; 0 = no check), CTX_MAX_SEQ at most the positions whose KV
// cache (K and V of every layer with one, g_mem_div copies) fits in 7/8 of
// mem_avail() (main.s; 0 = unknown: no cap), and not below min(256, the
// context asked for). g_mem_low = the context asked for when it was lowered
// (else 0). Called by model_init once the cache format is settled.
// ----------------------------------------------------------------------------
        .type ctx_mem_cap, %function
ctx_mem_cap:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x19, g_ctx
        ADDR    x9, g_mem_low
        str     xzr, [x9]
        ADDR    x9, g_mem_div
        ldr     x9, [x9]
        cbz     x9, 9f
        ADDR    x9, g_gm_on                     // Gemma 4 (1): its own KV store, not sized
        ldr     x9, [x9]                        // here (gpt-oss, 2, is)
        cmp     x9, #1
        b.eq    9f
        bl      mem_avail
        cbz     x0, 9f
        lsr     x1, x0, #3
        sub     x0, x0, x1                      // 7/8 of it
        ldr     x9, [x19, #CTX_N_FULL]          // Mamba-2 layers too, as the x86 engine's
        ldr     x10, [x19, #CTX_N_SSM]          // cache has a place for every layer
        add     x9, x9, x10
        ldr     x10, [x19, #CTX_KV_DIM]
        mul     x9, x9, x10
        lsl     x9, x9, #2
        cbz     x9, 9f
        KVHALF  x9, x10
        lsl     x9, x9, #1                      // K and V of one position
        ADDR    x10, g_mem_div
        ldr     x10, [x10]
        mul     x9, x9, x10
        udiv    x0, x0, x9                      // positions that fit
        ldr     x11, [x19, #CTX_MAX_SEQ]
        cmp     x0, x11
        b.hs    9f
        mov     x12, #256
        cmp     x11, x12
        csel    x12, x11, x12, lo
        cmp     x0, x12
        csel    x0, x12, x0, lo
        str     x0, [x19, #CTX_MAX_SEQ]
        ADDR    x9, g_mem_low
        str     x11, [x9]
9:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ctx_mem_cap, . - ctx_mem_cap

// ----------------------------------------------------------------------------
// int64 ctx_alloc_arena(void): allocate the activation buffers, KV cache and
// state for the dimensions in g_ctx in one anonymous mapping, store their
// pointers in g_ctx (and CTX_ARENA_BASE / SIZE), fill ones[] and the RoPE
// frequencies. 0, or -4 (no memory). Called by model_init, and by tfb_init
// once per extra sequence of a batch.
// ----------------------------------------------------------------------------
        .type ctx_alloc_arena, %function
ctx_alloc_arena:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x24, [sp, #16]
        ADDR    x19, g_ctx
        // Arena layout: exact 64-byte aligned relative offsets, relocated below
        mov     x24, #0

        ldr     x9, [x19, #CTX_DIM]
        lsl     x9, x9, #2                      // dim * 4
        ALLOC_BUF CTX_BUF_X, x9
        ALLOC_BUF CTX_BUF_XB, x9

        // One projection region, so that each layer's projections are ONE
        // fused matmul: attention [q | k | v | gate], DeltaNet [qkv | z]
        // (sized for the larger). buf_k and buf_v point into it.
        ldr     x9, [x19, #CTX_Q_DIM]
        ldr     x10, [x19, #CTX_KV_DIM]
        add     x11, x9, x10, lsl #1
        ldr     x12, [x19, #CTX_GATE_DIM]
        add     x11, x11, x12
        ldr     x12, [x19, #CTX_CONV_DIM]
        ldr     x13, [x19, #CTX_VAL_DIM]
        add     x12, x12, x13
        cmp     x11, x12
        csel    x11, x11, x12, hs
        lsl     x11, x11, #2
        ALLOC_BUF CTX_BUF_Q, x11
        ldr     x11, [x19, #CTX_BUF_Q]
        add     x11, x11, x9, lsl #2
        str     x11, [x19, #CTX_BUF_K]          // (arena-relative, like the others)
        add     x11, x11, x10, lsl #2
        str     x11, [x19, #CTX_BUF_V]
        cmp     x9, x13
        csel    x9, x9, x13, hs
        lsl     x9, x9, #2                      // max(q_dim, Hv*Dv) * 4
        ALLOC_BUF CTX_BUF_ATT_OUT, x9

        ldr     x9, [x19, #CTX_N_HEADS]
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x10
        lsl     x9, x9, #2                      // n_heads * max_seq * 4 (scores)
        // then per (head, chunk) of positions: head_dim floats, max and sum
        // (ga_merge): ((max_seq >> ATT_CHUNK_SHIFT) + 1) * n_heads slots
        // of head_bytes + 64
        ldr     x10, [x19, #CTX_MAX_SEQ]
        lsr     x10, x10, #ATT_CHUNK_SHIFT
        add     x10, x10, #1
        ldr     x11, [x19, #CTX_N_HEADS]
        mul     x10, x10, x11
        ldr     x11, [x19, #CTX_HEAD_DIM]
        lsl     x11, x11, #2
        add     x11, x11, #64
        madd    x9, x10, x11, x9
        ALLOC_BUF CTX_BUF_ATT_SCR, x9

        // buf_gate and buf_up contiguous (fused gate+up matmul)
        ldr     x9, [x19, #CTX_HIDDEN_DIM]
        lsl     x9, x9, #2
        ALLOC_BUF CTX_BUF_GATE, x9
        ALLOC_BUF CTX_BUF_UP, x9

        ldr     x9, [x19, #CTX_VOCAB_SIZE]
        lsl     x9, x9, #2
        ALLOC_BUF CTX_BUF_LOGITS, x9
        ALLOC_BUF CTX_BUF_PROBS, x9

        // Activation Q8_0 buffers (max K = max(hidden_dim, q_dim, Mamba-2 inner))
        ldr     x9, [x19, #CTX_HIDDEN_DIM]
        ldr     x10, [x19, #CTX_Q_DIM]
        cmp     x9, x10
        csel    x9, x9, x10, hs
        ldr     x10, [x19, #CTX_SSM_INNER]
        cmp     x9, x10
        csel    x9, x9, x10, hs
        ALLOC_BUF CTX_BUF_XQ, x9
        lsr     x9, x9, #3
        ALLOC_BUF CTX_BUF_XS, x9

        // RoPE: inv_freq (head_dim/2 * 8), cos and sin (head_dim/2 * 4 each)
        ldr     x9, [x19, #CTX_HEAD_DIM]
        lsl     x9, x9, #2
        ALLOC_BUF CTX_BUF_INV_FREQ, x9
        lsr     x9, x9, #1
        ALLOC_BUF CTX_BUF_COS, x9
        ALLOC_BUF CTX_BUF_SIN, x9

        // Prompt & gen token buffers (prompt: g_prompt_cap tokens; the
        // prompt-chunk slots without a KV cache keep MAX_PROMPT_TOKENS)
        ADDR    x9, g_prompt_cap
        ldr     x9, [x9]
        ADDR    x10, ca_nokv
        ldr     x10, [x10]
        mov     x11, #MAX_PROMPT_TOKENS
        cmp     x10, #0
        csel    x9, x9, x11, eq
        lsl     x9, x9, #2
        ALLOC_BUF CTX_BUF_PROMPT, x9
        mov     x9, #(MAX_GEN_TOKENS * 4)
        ALLOC_BUF CTX_BUF_GEN, x9

        // KV-cache (full-attention layers only): n_full * max_seq * kv_dim * 4 bytes each
        // (none while ca_nokv is set: tfb_setup's prompt-chunk slots)
        ldr     x9, [x19, #CTX_N_FULL]
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x10
        ldr     x10, [x19, #CTX_KV_DIM]
        ADDR    x11, g_gm_on                    // Gemma 4: layers 0 .. S - 1 only (the rest
        ldr     x11, [x11]                      // read theirs), each place holding a global
        cmp     x11, #1                         // layer's wider rows too (gemma.inc; not
        b.ne    1f                              // gpt-oss, 2)
        ADDR    x11, g_gm_s
        ldr     x9, [x11]
        ldr     x11, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x11
        ADDR    x11, g_gm_kva
        ldr     x10, [x11]
        ldr     x11, [x19, #CTX_HEAD_DIM]
        mul     x10, x10, x11
1:
        mul     x9, x9, x10
        lsl     x9, x9, #2
        KVHALF  x9, x10
        ADDR    x10, ca_nokv
        ldr     x10, [x10]
        cmp     x10, #0
        csel    x9, x9, xzr, eq
        ALLOC_BUF CTX_BUF_K_CACHE, x9
        ALLOC_BUF CTX_BUF_V_CACHE, x9

        // DeltaNet state S [n_lin][H][128][128] f32, then the conv history
        // [n_lin][3][conv_dim] f32: adjacent, cleared together at pos 0
        ldr     x9, [x19, #CTX_LIN_HEADS]
        lsl     x9, x9, #16                     // H * 128 * 128 * 4
        ldr     x10, [x19, #CTX_N_LIN]
        mul     x9, x9, x10
        // Mamba-2 state [n_ssm][H][N][P] f32 (none: 0 layers, or a prompt-chunk
        // slot without a KV cache: chunks run on the sequence's state)
        ldr     x11, [x19, #CTX_N_SSM]
        ldr     x12, [x19, #CTX_SSM_HEADS]
        mul     x11, x11, x12
        ldr     x12, [x19, #CTX_SSM_HDIM]
        mul     x11, x11, x12
        ldr     x12, [x19, #CTX_SSM_STATE]
        mul     x11, x11, x12
        ADDR    x12, ca_nokv
        ldr     x12, [x12]
        cmp     x12, #0
        csel    x11, x11, xzr, eq
        add     x9, x9, x11, lsl #2
        ALLOC_BUF CTX_BUF_DN_STATE, x9
        ldr     x11, [x19, #CTX_N_SSM]
        add     x10, x10, x11                   // conv history of either kind
        ldr     x9, [x19, #CTX_CONV_DIM]
        mul     x9, x9, x10
        mov     x11, #12                        // 3 rows * 4 bytes
        mul     x9, x9, x11
        ALLOC_BUF CTX_BUF_DN_CONV, x9
        ALIGN64 x24
        ldr     x9, [x19, #CTX_BUF_DN_STATE]
        sub     x9, x24, x9
        ldr     x10, [x19, #CTX_N_SSM]          // (a Mamba-2 model's chunk slot without
        ADDR    x11, ca_nokv                    // a KV cache has none of the state: the
        ldr     x11, [x11]                      // sequence's size stays)
        cmp     x10, #0
        ccmp    x11, #0, #4, ne
        b.ne    1f
        str     x9, [x19, #CTX_DN_ZERO_BYTES]
1:
        mov     x9, #1024
        ALLOC_BUF CTX_BUF_MISC, x9
        ldr     x9, [x19, #CTX_CONV_DIM]
        lsl     x9, x9, #2
        ALLOC_BUF CTX_BUF_ONES, x9
        ALIGN64 x24
        str     x24, [x19, #CTX_ARENA_SIZE]

        // Allocate arena via anonymous mmap
        mov     x0, x24
        bl      sys_mmap_anon
        tbnz    x0, #63, 8f
        str     x0, [x19, #CTX_ARENA_BASE]

        // Relocate the CTX_BUF_* offsets -> absolute pointers (20, then the second group)
        add     x9, x19, #CTX_BUF_X
        mov     w10, #20
4:
        ldr     x11, [x9]
        add     x11, x11, x0
        str     x11, [x9], #8
        subs    w10, w10, #1
        b.ne    4b
        add     x9, x19, #CTX_BUF_DN_STATE
        mov     w10, #CTX_N_RELOC2
5:
        ldr     x11, [x9]
        add     x11, x11, x0
        str     x11, [x9], #8
        subs    w10, w10, #1
        b.ne    5b

        // ones[conv_dim] = 1.0f
        ldr     x9, [x19, #CTX_BUF_ONES]
        ldr     x10, [x19, #CTX_CONV_DIM]
        mov     w11, #0x3F800000
        cbz     x10, 7f
6:
        str     w11, [x9], #4
        subs    x10, x10, #1
        b.ne    6b
7:
        // Precompute exact FP64 RoPE inverse frequencies (over the rotary dims)
        ldr     x0, [x19, #CTX_BUF_INV_FREQ]
        ldr     x1, [x19, #CTX_ROT_DIM]
        ldr     s0, [x19, #CTX_ROPE_THETA]
        bl      init_rope_freqs
        bl      arch_rope_freqs                 // Llama 3 frequency divisors (arch.s)
        bl      arch_rope_yarn                  // YaRN (arch.s)

        mov     x0, #0
        b       9f
8:
        mov     x0, #-4
9:
        ldp     x19, x24, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ctx_alloc_arena, . - ctx_alloc_arena

// ----------------------------------------------------------------------------
// void model_layer_table(x0 ctx, x1 descriptors, x2 base): fill CTX_LAYER_TAB, one LT_STRIDE entry per
// layer: type, the 12 slot pointers (descriptor order), rows of W_proj,
// columns of W_out. v1 / v2: the pointer walk over the uniform layer layout of
// export_weights.py (in_norm, q_norm, k_norm, post_norm, then q / k / v / o /
// gate / up / down, each matrix 64-byte aligned); every layer is type 0 and
// its q, k, v matrices follow each other like the rows of a v3 W_proj; a
// Q4 projection group has the shorter Q4 row stride.
// v3: x2 + the file offsets of the descriptors at x1 (x2 = the mapping, or 0
// for loader.s, which wants the offsets). v1 / v2 start from CTX_LAYERS_PTR.
// Leaf; clobbers x1-x3, x9-x17.
// ----------------------------------------------------------------------------
// dst = row_stride(k) of projection group bit: (k >> q4) + (k >> scale shift),
// q4 = 1 for a Q4 group (w3 = CTX_Q4_LAYERS, x17 = scale shift). Clobbers x2.
.macro  LT_RS dst, k, bit
        lsr     \dst, \k, x17
        tst     w3, #\bit
        lsr     x2, \k, #1
        csel    x2, x2, \k, ne
        add     \dst, \dst, x2
.endm

        .type model_layer_table, %function
model_layer_table:
        ldr     x9, [x0, #CTX_LAYER_TAB]        // entry
        ldr     x10, [x0, #CTX_N_LAYERS]
        ldr     x11, [x0, #CTX_VERSION]
        ldr     x12, [x0, #CTX_Q_DIM]
        ldr     x13, [x0, #CTX_KV_DIM]
        add     x14, x12, x13, lsl #1           // rows of an attention W_proj
        cmp     x11, #ASMBIN_VERSION_V3
        b.eq    .Llt_v3

        ldr     x15, [x0, #CTX_LAYERS_PTR]      // layer start
        ldr     x16, [x0, #CTX_DIM]
        ldr     w17, [x0, #CTX_SCALE_SHIFT]
        ldr     w3, [x0, #CTX_Q4_LAYERS]
1:
        str     xzr, [x9, #LT_TYPE]
        str     x14, [x9, #LT_PROJ_M]
        str     x12, [x9, #LT_OUT_K]
        mov     x1, x15
        str     x1, [x9, #LT_SLOT + 0*8]        // in_norm
        add     x1, x1, x16, lsl #2
        str     x1, [x9, #LT_SLOT + 6*8]        // q_norm
        ldr     x2, [x0, #CTX_HEAD_DIM]
        add     x1, x1, x2, lsl #2
        str     x1, [x9, #LT_SLOT + 7*8]        // k_norm
        add     x1, x1, x2, lsl #2
        str     x1, [x9, #LT_SLOT + 1*8]        // post_norm
        add     x1, x1, x16, lsl #2
        ALIGN64 x1
        str     x1, [x9, #LT_SLOT + 2*8]        // q_proj [q_dim, dim]
        LT_RS   x11, x16, Q4C_QKV               // row_stride(dim) of q|k|v
        madd    x1, x12, x11, x1
        ALIGN64 x1                              // k_proj [kv_dim, dim]
        mul     x2, x13, x11
        add     x1, x1, x2
        ALIGN64 x1                              // v_proj [kv_dim, dim]
        add     x1, x1, x2
        ALIGN64 x1
        str     x1, [x9, #LT_SLOT + 3*8]        // o_proj [dim, q_dim]
        LT_RS   x11, x12, Q4C_O                 // row_stride(q_dim)
        madd    x1, x11, x16, x1
        ALIGN64 x1
        str     x1, [x9, #LT_SLOT + 4*8]        // gate_proj [hidden_dim, dim]
        LT_RS   x11, x16, Q4C_GU                // row_stride(dim) of gate|up
        ldr     x2, [x0, #CTX_HIDDEN_DIM]
        mul     x2, x2, x11
        add     x1, x1, x2
        ALIGN64 x1                              // up_proj [hidden_dim, dim]
        add     x1, x1, x2
        ALIGN64 x1
        str     x1, [x9, #LT_SLOT + 5*8]        // down_proj [dim, hidden_dim]
        ldr     x1, [x0, #CTX_LAYER_STRIDE]
        add     x15, x15, x1
        add     x9, x9, #LT_STRIDE
        subs    x10, x10, #1
        b.ne    1b
        ret

.Llt_v3:
        mov     x15, x2
        mov     x16, x1                         // descriptor
        ldr     x1, [x0, #CTX_GATE_DIM]
        add     x14, x14, x1                    // attention W_proj rows incl. the gate
        ldr     x1, [x0, #CTX_CONV_DIM]
        ldr     x17, [x0, #CTX_VAL_DIM]
        add     x11, x1, x17                    // DeltaNet W_proj rows
2:
        ldr     w1, [x16, #DESC_TYPE]
        str     x1, [x9, #LT_TYPE]
        cmp     x1, #LAYER_TYPE_LINEAR_ATTN
        csel    x2, x11, x14, eq
        str     x2, [x9, #LT_PROJ_M]
        csel    x2, x17, x12, eq
        str     x2, [x9, #LT_OUT_K]
        mov     x1, #0
3:
        add     x2, x16, x1, lsl #3
        ldr     x2, [x2, #DESC_OFFS]
        add     x2, x2, x15
        add     x3, x9, x1, lsl #3
        str     x2, [x3, #LT_SLOT]
        add     x1, x1, #1
        cmp     x1, #N_DESC_SLOTS
        b.lo    3b
        add     x16, x16, #DESC_STRIDE
        add     x9, x9, #LT_STRIDE
        subs    x10, x10, #1
        b.ne    2b
        ret
        .size model_layer_table, . - model_layer_table

// ----------------------------------------------------------------------------
// const char *model_check_v3(x0 base, x1 size, x2 table): model_check for
// .asmbin v3. x0 = the header, x2 = the layer table (its descriptors), or 0:
// then only the header and the table's place in the file are checked, so the
// caller can fetch the table and call again.
// 0 if the engine supports the header's shape and every tensor of the layer
// table lies inside the file, else the "error: ...\n" line. On success with
// a table the slot lengths are left in g_slot_len. Same checks, order
// and text as shared/transformer.asm model_check (QWEN35). 64-bit arithmetic.
// Frame: [sp + 0..95] byte length of slots 0..11 of a type 0 layer (0 = slot
// not used), [sp + 96..191] the same for a type 1 layer, [sp + 208..239] the
// Q4_0 length of slots 2..5 of a type 0 layer (HDR_FLAG2_EXT_QUANT), [sp +
// 240..271] of a type 1 layer, [sp + 272] 1 when dim, hidden_dim and q_dim are
// multiples of 64 (what Q4_0 slots need). Leaf; clobbers x0-x17.
// ----------------------------------------------------------------------------
.macro  M3_FAIL cond, msg
        adr     x0, \msg
        b.\cond .Lmc3_ret
.endm

// fail unless off <= size && len <= size - off (x14 = size)
.macro  M3_IN_FILE off, len
        cmp     \off, x14
        b.hi    .Lmc3_range
        sub     x17, x14, \off
        cmp     \len, x17
        b.hi    .Lmc3_range
.endm

        .type model_check_v3, %function
model_check_v3:
        sub     sp, sp, #288
        str     x2, [sp, #192]                  // table
        mov     x15, x0                         // base
        mov     x14, x1                         // file size
        ldr     x9, [x15, #HDR_FILE_SIZE]
        cmp     x9, x14
        M3_FAIL hi, me_trunc
        // Output projection, as for v1/v2/v4: tied (off_lm_head 0), or an
        // untied Q8_0 [vocab, dim] lm_head at off_lm_head, 64-byte aligned and
        // past the 256-byte header (its extent is checked with the embedding's)
        ldr     w16, [x15, #HDR_FLAGS]
        ldr     x17, [x15, #HDR_OFF_LM_HEAD]
        tst     w16, #HDR_FLAG_TIED_EMB
        b.eq    1f
        cmp     x17, #0
        M3_FAIL ne, me_tiedhead
        b       2f
1:
        cmp     x17, #0
        M3_FAIL eq, me_nohead
        tst     x17, #63
        M3_FAIL ne, me_lmhead
        cmp     x17, #ASMBIN_V3_HEADER
        M3_FAIL lo, me_lmhead
2:
        tst     w16, #HDR_FLAG_QK_NORM
        M3_FAIL eq, me_qknorm
        mov     x6, #3                          // scale shift: 3 fp32, 4 fp16
        tst     w16, #HDR_FLAG_FP16_SCALES
        cinc    x6, x6, ne
        ldr     w9, [x15, #HDR_HT_MASK]
        movz    w10, #(MODEL_HT_MASK & 0xFFFF)
        movk    w10, #(MODEL_HT_MASK >> 16), lsl #16
        cmp     w9, w10
        M3_FAIL ne, me_ht
        // dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab, max_seq
        add     x10, x15, #HDR_DIM
        mov     x11, #8
1:
        ldr     w9, [x10], #4
        cmp     w9, #0
        M3_FAIL eq, me_zero
        subs    x11, x11, #1
        b.ne    1b

        ldr     w9, [x15, #HDR_DIM]
        ldr     w10, [x15, #HDR_HIDDEN_DIM]
        ldr     w11, [x15, #HDR_HEAD_DIM]
        ldr     w12, [x15, #HDR_N_LAYERS]
        cmp     x12, #MODEL_MAX_LAYERS
        M3_FAIL hi, me_layers
        orr     w13, w9, w10
        tst     w13, #31
        M3_FAIL ne, me_mul32
        tst     w11, #31
        M3_FAIL ne, me_hd
        ldr     w13, [x15, #HDR_N_HEADS]
        ldr     w16, [x15, #HDR_N_KV_HEADS]
        udiv    w17, w13, w16
        msub    w17, w17, w16, w13
        cmp     w17, #0
        M3_FAIL ne, me_gqa
        mul     x13, x13, x11                   // q_dim (64-bit)
        mul     x16, x16, x11                   // kv_dim
        mov     x17, #MODEL_MAX_K
        cmp     x9, x17
        M3_FAIL hi, me_maxk
        cmp     x10, x17
        M3_FAIL hi, me_maxk
        cmp     x13, x17
        M3_FAIL hi, me_maxk
        // rotary dims per head (0 = head_dim): whole 8-float steps of each half
        ldr     w17, [x15, #HDR_ROT_DIM]
        cmp     w17, #0
        csel    w17, w11, w17, eq
        tst     w17, #15
        M3_FAIL ne, me_rot
        cmp     w17, w11
        M3_FAIL hi, me_rot
        // EOS ids, sampling limit and the template ids (0 = Qwen3 id) inside the vocabulary
        ldr     w17, [x15, #HDR_VOCAB_SIZE]
        ldr     w7, [x15, #HDR_EOS_1]
        cmp     w7, w17
        M3_FAIL hs, me_tokid
        ldr     w7, [x15, #HDR_EOS_2]
        cmp     w7, w17
        M3_FAIL hs, me_tokid
        ldr     w7, [x15, #HDR_ARGMAX_LIMIT]
        cmp     w7, w17
        M3_FAIL hi, me_tokid
        add     x1, x15, #HDR_TOK_ENDOFTEXT
        adr     x2, mc_tok_default
        mov     x3, #9
2:
        ldr     w7, [x1], #4
        ldr     w4, [x2], #4
        cmp     w7, #0
        csel    w7, w4, w7, eq
        cmp     w7, w17
        M3_FAIL hs, me_tokid
        subs    x3, x3, #1
        b.ne    2b

        lsr     x8, x9, x6
        add     x8, x8, x9                      // x8 = row_stride(dim)

        // layer table inside the file, then its layer types
        ldr     x0, [x15, #HDR_OFF_LAYER_TABLE]
        mov     x1, #DESC_STRIDE
        mul     x1, x1, x12
        M3_IN_FILE x0, x1
        ldr     x3, [sp, #192]                  // (M3_FAIL loads x0)
        mov     x0, #0
        cbz     x3, .Lmc3_ret                   // header pass
        mov     x1, x12
        mov     x5, #0                          // number of DeltaNet layers
3:
        ldr     w2, [x3], #DESC_STRIDE
        cmp     w2, #LAYER_TYPE_LINEAR_ATTN
        M3_FAIL hi, me_ltype
        add     x5, x5, x2
        subs    x1, x1, #1
        b.ne    3b

        // slot lengths, type 0 at [sp], type 1 at [sp + 96]
        mov     x0, #0
4:
        str     xzr, [sp, x0, lsl #3]
        add     x0, x0, #1
        cmp     x0, #24
        b.lo    4b
        lsl     x0, x9, #2                      // 0 in_norm, 1 post_norm: dim floats
        str     x0, [sp, #0]
        str     x0, [sp, #8]
        str     x0, [sp, #96 + 0]
        str     x0, [sp, #96 + 8]
        add     x0, x10, x10                    // 4 W_gateup: 2*hidden rows of dim
        mul     x0, x0, x8
        str     x0, [sp, #32]
        str     x0, [sp, #96 + 32]
        lsr     x0, x10, x6                     // 5 W_down: dim rows of hidden
        add     x0, x0, x10
        mul     x0, x0, x9
        str     x0, [sp, #40]
        str     x0, [sp, #96 + 40]
        add     x0, x13, x16, lsl #1            // type 0, 2 W_proj: q + k + v (+ gate) rows of dim
        ldr     w1, [x15, #HDR_FLAGS2]
        tbz     w1, #0, 5f                      // HDR_FLAG2_ATTN_OUT_GATE
        add     x0, x0, x13
5:
        mul     x0, x0, x8
        str     x0, [sp, #16]
        lsr     x0, x13, x6                     // type 0, 3 W_out: dim rows of q_dim
        add     x0, x0, x13
        mul     x0, x0, x9
        str     x0, [sp, #24]
        lsl     x0, x11, #2                     // type 0, 6 q_norm, 7 k_norm: head_dim floats
        str     x0, [sp, #48]
        str     x0, [sp, #56]
        // Q4_0 lengths (rows * (K/2 + K/16)) of slots 2..5, and whether every K
        // is a multiple of 64
        orr     x0, x9, x10
        orr     x0, x0, x13
        tst     x0, #63
        cset    x0, eq
        str     x0, [sp, #272]
        lsr     x1, x9, #1
        add     x1, x1, x9, lsr #4              // Q4_0 row of dim
        add     x0, x10, x10                    // 4 W_gateup
        mul     x0, x0, x1
        str     x0, [sp, #208 + 16]
        str     x0, [sp, #240 + 16]
        lsr     x0, x10, #1                     // 5 W_down: dim rows of hidden
        add     x0, x0, x10, lsr #4
        mul     x0, x0, x9
        str     x0, [sp, #208 + 24]
        str     x0, [sp, #240 + 24]
        add     x0, x13, x16, lsl #1            // type 0, 2 W_proj
        ldr     w2, [x15, #HDR_FLAGS2]
        tbz     w2, #0, 12f                     // HDR_FLAG2_ATTN_OUT_GATE
        add     x0, x0, x13
12:
        mul     x0, x0, x1
        str     x0, [sp, #208]
        lsr     x0, x13, #1                     // type 0, 3 W_out: dim rows of q_dim
        add     x0, x0, x13, lsr #4
        mul     x0, x0, x9
        str     x0, [sp, #208 + 8]

        cbz     x5, 6f
        // DeltaNet shape the kernels implement: 1..64 value heads, a whole number of value heads
        // per key head (each key head serves Hv / Hk consecutive value heads), Dk == Dv == 128,
        // conv kernel 4
        ldr     w2, [x15, #HDR_N_LIN_V_HEADS]
        cmp     w2, #0
        M3_FAIL eq, me_lin
        cmp     w2, #LIN_MAX_HEADS
        M3_FAIL hi, me_lin
        ldr     w4, [x15, #HDR_N_LIN_K_HEADS]
        cmp     w4, #0
        M3_FAIL eq, me_lin
        cmp     w4, w2
        M3_FAIL hi, me_lin
        udiv    w1, w2, w4
        msub    w1, w1, w4, w2
        cmp     w1, #0
        M3_FAIL ne, me_lin
        ldr     w1, [x15, #HDR_LIN_K_DIM]
        cmp     w1, #LIN_DIM
        M3_FAIL ne, me_lin
        ldr     w1, [x15, #HDR_LIN_V_DIM]
        cmp     w1, #LIN_DIM
        M3_FAIL ne, me_lin
        ldr     w1, [x15, #HDR_CONV_K]
        cmp     w1, #LIN_CONV_K
        M3_FAIL ne, me_lin
        lsl     x3, x2, #7                      // val_dim = Hv * 128
        lsl     x4, x4, #7                      // key_dim = Hk * 128 (conv_dim = 2 * key_dim + val_dim)
        add     x0, x3, x4
        lsl     x0, x0, #1                      // type 1, 2 W_proj: conv_dim + val_dim = 2 * (key_dim + val_dim) rows of dim
        mul     x0, x0, x8
        str     x0, [sp, #96 + 16]
        lsr     x0, x3, x6                      // type 1, 3 W_out: dim rows of val_dim
        add     x0, x0, x3
        mul     x0, x0, x9
        str     x0, [sp, #96 + 24]
        lsr     x1, x9, #1                      // their Q4_0 lengths
        add     x1, x1, x9, lsr #4
        add     x0, x3, x4
        lsl     x0, x0, #1
        mul     x0, x0, x1
        str     x0, [sp, #240]
        lsr     x0, x3, #1
        add     x0, x0, x3, lsr #4
        mul     x0, x0, x9
        str     x0, [sp, #240 + 8]
        add     x0, x3, x4, lsl #1              // type 1, 6 conv_w: 4 taps * conv_dim floats
        lsl     x0, x0, #4
        str     x0, [sp, #96 + 48]
        lsl     x0, x2, #2                      // type 1, 7 negExpA, 8 dt_bias: Hv floats
        str     x0, [sp, #96 + 56]
        str     x0, [sp, #96 + 64]
        mov     x0, #(LIN_DIM * 4)              // type 1, 9 gnorm_w: 128 floats
        str     x0, [sp, #96 + 72]
        mul     x0, x2, x9                      // type 1, 10 W_b, 11 W_a: Hv rows of dim floats
        lsl     x0, x0, #2
        str     x0, [sp, #96 + 80]
        str     x0, [sp, #96 + 88]
6:
        ldr     x7, [sp, #192]                  // descriptor
7:
        ldr     w1, [x7, #DESC_TYPE]
        mov     x2, #96
        mul     x1, x1, x2
        add     x1, sp, x1                      // this type's slot lengths
        // weight types: 0 without HDR_FLAG2_EXT_QUANT, else Q8_0 (0) or Q4_0
        // (1) on slots 2..5 with every K a multiple of 64
        ldr     w5, [x7, #DESC_QTYPES]
        cbz     w5, 13f
        ldr     w3, [x15, #HDR_FLAGS2]
        tst     w3, #HDR_FLAG2_EXT_QUANT
        M3_FAIL eq, me_qtype
        mov     w3, #0x550                      // value 1 at bits 4, 6, 8, 10
        bics    wzr, w5, w3
        M3_FAIL ne, me_qtype
        ldr     x3, [sp, #272]
        cmp     x3, #0
        M3_FAIL eq, me_qtype
13:
        mov     x2, #0                          // slot
8:
        ldr     x3, [x1, x2, lsl #3]
        cbz     x3, 9f
        sub     x4, x2, #2                      // a Q4_0 slot: its Q4_0 length
        cmp     x4, #3
        b.hi    14f
        lsl     x0, x2, #1
        lsr     w0, w5, w0
        tst     w0, #3
        b.eq    14f
        ldr     w0, [x7, #DESC_TYPE]
        add     x0, x4, x0, lsl #2
        add     x0, sp, x0, lsl #3
        ldr     x3, [x0, #208]
14:
        add     x4, x7, x2, lsl #3
        ldr     x4, [x4, #DESC_OFFS]
        cmp     x4, #0
        M3_FAIL eq, me_slot
        M3_IN_FILE x4, x3
9:
        add     x2, x2, #1
        cmp     x2, #N_DESC_SLOTS
        b.lo    8b
        add     x7, x7, #DESC_STRIDE
        subs    x12, x12, #1
        b.ne    7b

        ldr     w1, [x15, #HDR_VOCAB_SIZE]
        mul     x1, x1, x8                      // vocab * row_stride(dim)
        ldr     x0, [x15, #HDR_OFF_EMBED]
        M3_IN_FILE x0, x1
        ldr     w0, [x15, #HDR_FLAGS]           // untied lm_head: the embedding's size
        tbnz    w0, #0, 11f                     // (HDR_FLAG_TIED_EMB)
        ldr     x0, [x15, #HDR_OFF_LM_HEAD]
        M3_IN_FILE x0, x1
11:
        lsl     x1, x9, #2
        ldr     x0, [x15, #HDR_OFF_FINAL_NORM]
        M3_IN_FILE x0, x1
        // the tokenizer section's header; its tables are checked as the
        // loader lists them (loader.s), with the lines of the x86 engine
        ldr     x1, [x15, #HDR_OFF_TOKENIZER]
        cmp     x1, x14
        M3_FAIL hi, me_tokhdr
        sub     x17, x14, x1
        cmp     x17, #TOK_HEADER_BYTES
        M3_FAIL lo, me_tokhdr
        adrp    x1, g_slot_len
        add     x1, x1, :lo12:g_slot_len
        mov     x2, #0
10:
        ldr     x3, [sp, x2, lsl #3]
        str     x3, [x1, x2, lsl #3]
        add     x2, x2, #1
        cmp     x2, #24
        b.lo    10b
        mov     x0, #0
        b       .Lmc3_ret
.Lmc3_range:
        adr     x0, me_range
.Lmc3_ret:
        add     sp, sp, #288
        ret
        .size model_check_v3, . - model_check_v3

// ----------------------------------------------------------------------------
// const char *model_check(x0 base, x1 size, x2 q4): 0 if the header's shape
// is supported and every tensor lies inside the file, else a NUL-terminated
// "error: ...\n" line (model_init returns -5, main prints it). x2 = Q4 info
// from the header: bits 0-3 Q4C_* groups, bit 4 embedding is Q4_0, bits 8-9
// type of the Q4 groups (1 Q4_0, 2 Q4_K). Same checks, order and text as
// shared/transformer.asm model_check. 64-bit arithmetic.
// Leaf; clobbers x0-x17.
// ----------------------------------------------------------------------------
.macro  MC_FAIL cond, msg
        adr     x0, \msg
        b.\cond .Lmc_ret
.endm

// dst = row_stride(k) for the Q4 info bit(s) in w5; x6 = scale shift. Clobbers x17.
.macro  MC_STRIDE dst, k, bits
        lsr     \dst, \k, x6
        tst     w5, #\bits
        lsr     x17, \k, #1
        csel    x17, x17, \k, ne
        add     \dst, \dst, x17
.endm

// fail unless off <= size && len <= size - off (x14 = size)
.macro  MC_IN_FILE off, len
        cmp     \off, x14
        b.hi    .Lmc_range
        sub     x17, x14, \off
        cmp     \len, x17
        b.hi    .Lmc_range
.endm

        .type model_check, %function
model_check:
        mov     x15, x0                         // base
        mov     x14, x1                         // file size
        mov     x5, x2                          // Q4 info
        ldr     x9, [x15, #HDR_FILE_SIZE]
        cmp     x9, x14
        MC_FAIL hi, me_trunc
        // Output projection. Tied: the embedding matrix is the LM head and
        // off_lm_head must be 0. Untied: off_lm_head locates a Q8_0 [vocab,
        // dim] lm_head with the embedding's row layout, 64-byte aligned and
        // past the header (its extent is checked below; the loader checks
        // it against the other matrices); a Q4_0 embedding is for a tied
        // head only. (A version 3 file with Q4 tensors has the projection
        // mask at that offset: tied only.)
        ldr     w16, [x15, #HDR_FLAGS]
        ldr     w17, [x15, #HDR_VERSION]
        cmp     w17, #ASMBIN_VERSION_V3
        b.eq    1f
        ldr     x17, [x15, #HDR_OFF_LM_HEAD]
        tst     w16, #HDR_FLAG_TIED_EMB
        b.eq    2f
        cmp     x17, #0
        MC_FAIL ne, me_tiedhead
        b       3f
2:
        cmp     x17, #0
        MC_FAIL eq, me_nohead
        tst     x17, #63
        MC_FAIL ne, me_lmhead
        cmp     x17, #ASMBIN_HEADER_BYTES
        MC_FAIL lo, me_lmhead
        tst     w16, #HDR_FLAG_Q4_EMBED
        MC_FAIL ne, me_q4embed
        b       3f
1:
        tst     w16, #HDR_FLAG_TIED_EMB
        MC_FAIL eq, me_nohead
3:
        tst     w16, #HDR_FLAG_QK_NORM
        MC_FAIL eq, me_qknorm
        ldr     w9, [x15, #HDR_HT_MASK]
        movz    w10, #(MODEL_HT_MASK & 0xFFFF)
        movk    w10, #(MODEL_HT_MASK >> 16), lsl #16
        cmp     w9, w10
        MC_FAIL ne, me_ht
        // dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab, max_seq
        add     x10, x15, #HDR_DIM
        mov     x11, #8
1:
        ldr     w9, [x10], #4
        cmp     w9, #0
        MC_FAIL eq, me_zero
        subs    x11, x11, #1
        b.ne    1b

        ldr     w9, [x15, #HDR_DIM]
        ldr     w10, [x15, #HDR_HIDDEN_DIM]
        ldr     w11, [x15, #HDR_HEAD_DIM]
        ldr     w12, [x15, #HDR_N_LAYERS]
        cmp     x12, #MODEL_MAX_LAYERS
        MC_FAIL hi, me_layers
        orr     w13, w9, w10
        tst     w13, #31
        MC_FAIL ne, me_mul32
        tst     w11, #31
        MC_FAIL ne, me_hd
        ldr     w13, [x15, #HDR_N_HEADS]
        ldr     w16, [x15, #HDR_N_KV_HEADS]
        udiv    w17, w13, w16
        msub    w17, w17, w16, w13
        cmp     w17, #0
        MC_FAIL ne, me_gqa
        mul     x13, x13, x11                   // q_dim (64-bit)
        mul     x16, x16, x11                   // kv_dim
        mov     x17, #MODEL_MAX_K
        cmp     x9, x17
        MC_FAIL hi, me_maxk
        cmp     x10, x17
        MC_FAIL hi, me_maxk
        cmp     x13, x17
        MC_FAIL hi, me_maxk
        ldr     w17, [x15, #HDR_VOCAB_SIZE]
        ldr     w8, [x15, #HDR_FLAGS]           // a GGUF file of another family: its template
        tbnz    w8, #6, 91f                     // ids were checked by gg_tokenizer (HDR_FLAG_GG_ARCH)
        movz    w8, #(TOK_THINK_END & 0xFFFF)
        movk    w8, #(TOK_THINK_END >> 16), lsl #16
        cmp     w17, w8
        MC_FAIL ls, me_vocab
91:
        ldr     w8, [x15, #HDR_EOS_1]
        cmp     w8, w17
        MC_FAIL hs, me_vocab
        ldr     w8, [x15, #HDR_EOS_2]
        cmp     w8, w17
        MC_FAIL hs, me_vocab

        // Q4 rows: 64-weight groups (Q4_0) or 256-weight super-blocks (Q4_K)
        mov     x3, #63
        mov     x4, #255
        lsr     w8, w5, #8
        cmp     w8, #2
        csel    x3, x4, x3, eq
        mov     w2, w5                          // groups Q4_K per layer: any group may be Q4_K
        tbz     w5, #5, 3f
        orr     w2, w2, #Q4C_ALL
3:
        mov     w8, #(Q4C_QKV | Q4C_GU)
        tst     w2, w8
        b.eq    4f
        tst     x9, x3
        MC_FAIL ne, me_q4k
4:
        tbz     w2, #1, 5f                      // Q4C_O
        tst     x13, x3
        MC_FAIL ne, me_q4k
5:
        tbz     w2, #3, 6f                      // Q4C_DOWN
        tst     x10, x3
        MC_FAIL ne, me_q4k
6:
        tbz     w5, #4, 7f                      // embedding (Q4_0)
        tst     x9, #63
        MC_FAIL ne, me_q4k
7:

        // scale shift: v2, v3 or the fp16 flag -> 4, else 3 (as model_init)
        ldr     w8, [x15, #HDR_VERSION]
        ldr     w7, [x15, #HDR_FLAGS]
        mov     x6, #3
        cmp     w8, #ASMBIN_VERSION_V2
        b.hs    2f
        tst     w7, #HDR_FLAG_FP16_SCALES
        b.eq    3f
2:
        mov     x6, #4
3:
        // one layer, same pointer walk as transformer_forward
        MC_STRIDE x8, x9, Q4C_QKV               // x8 = row_stride(dim) of q|k|v
        add     x0, x9, x11
        lsl     x0, x0, #3                      // 4 norms: (2*dim + 2*head_dim) * 4
        ALIGN64 x0
        madd    x0, x13, x8, x0                 // q_proj
        ALIGN64 x0
        mul     x7, x16, x8
        add     x0, x0, x7                      // k_proj
        ALIGN64 x0
        add     x0, x0, x7                      // v_proj
        ALIGN64 x0
        MC_STRIDE x7, x13, Q4C_O
        madd    x0, x7, x9, x0                  // o_proj [dim, q_dim]
        ALIGN64 x0
        MC_STRIDE x8, x9, Q4C_GU
        mul     x7, x10, x8
        add     x0, x0, x7                      // gate_proj
        ALIGN64 x0
        add     x0, x0, x7                      // up_proj
        ALIGN64 x0
        MC_STRIDE x7, x10, Q4C_DOWN
        madd    x0, x7, x9, x0                  // down_proj [dim, hidden_dim]
        tbz     w5, #5, 1f                      // HDR_FLAG_Q4_PL: the layer's tail word
        ALIGN64 x0
        add     x0, x0, #Q4_PL_TAIL
1:
        MC_STRIDE x8, x9, 16                    // x8 = row_stride(dim) of the embedding
        ldr     x1, [x15, #HDR_LAYER_STRIDE]
        cmp     x0, x1
        MC_FAIL hi, me_stride

        // every section inside the file
        cmp     x1, x14
        b.hi    .Lmc_range
        mul     x1, x1, x12                     // n_layers * layer_stride (<= 255 * size)
        ldr     x0, [x15, #HDR_OFF_LAYERS]
        MC_IN_FILE x0, x1
        ldr     w1, [x15, #HDR_VOCAB_SIZE]
        mul     x1, x1, x8                      // vocab * row_stride(dim)
        ldr     x0, [x15, #HDR_OFF_EMBED]
        MC_IN_FILE x0, x1
        ldr     w0, [x15, #HDR_FLAGS]           // untied lm_head: the embedding's size
        tbnz    w0, #0, 4f                      // (HDR_FLAG_TIED_EMB; untied: not version 3)
        ldr     x0, [x15, #HDR_OFF_LM_HEAD]
        MC_IN_FILE x0, x1
4:
        lsl     x1, x9, #2
        ldr     x0, [x15, #HDR_OFF_FINAL_NORM]
        MC_IN_FILE x0, x1
        // the tokenizer section's header; its tables are checked as the
        // loader lists them (loader.s), with the lines of the x86 engine
        ldr     x1, [x15, #HDR_OFF_TOKENIZER]
        cmp     x1, x14
        MC_FAIL hi, me_tokhdr
        sub     x17, x14, x1
        cmp     x17, #TOK_HEADER_BYTES
        MC_FAIL lo, me_tokhdr
        mov     x0, #0
        ret
.Lmc_range:
        adr     x0, me_range
.Lmc_ret:
        ret
        .size model_check, . - model_check

// model_check messages (byte-identical in shared/transformer.asm)
me_trunc:  .asciz "error: model file is shorter than its header says (truncated or incomplete copy)\n"
msg_err_kv16: .asciz "error: --kv f16: this model keeps its KV cache in 32-bit floats\n"
msg_err_kvq8: .asciz "error: --kv q8: not for this model (Qwen3.5 or Gemma 4 layers, or head_dim over 128)\n"
me_short:  .asciz "error: model file is shorter than the 128-byte .asmbin header\n"
me_tiedhead: .asciz "error: model header sets both tied embeddings and an lm_head offset\n"
me_lmhead: .asciz "error: lm_head offset (header off_lm_head) is not 64-byte aligned or points into the header\n"
me_q4embed: .asciz "error: Q4 embedding / LM head flag is only valid when embeddings are tied\n"
me_nohead: .asciz "error: model header has neither tied embeddings nor an lm_head\n"
me_qknorm: .asciz "error: model header lacks the QK-norm flag: not a Qwen3 .asmbin\n"
me_ht:     .asciz "error: tokenizer merge table is not 2^19 slots\n"
me_zero:   .asciz "error: model header has a zero dimension\n"
me_layers: .asciz "error: model has more than 255 layers\n"
me_mul32:  .asciz "error: dim and hidden_dim must be multiples of 32\n"
me_hd:     .asciz "error: head_dim must be a multiple of 32\n"
me_gqa:    .asciz "error: n_heads must be a multiple of n_kv_heads\n"
me_maxk:   .asciz "error: dim, hidden_dim and n_heads*head_dim must be at most 32768\n"
me_vocab:  .asciz "error: vocab_size is too small for the Qwen3 special tokens\n"
me_q4k:    .asciz "error: Q4 weights need row lengths that are multiples of 64 (Q4_0) or 256 (Q4_K)\n"
me_stride: .asciz "error: layer_stride is smaller than one layer's tensors\n"
me_range:  .asciz "error: a tensor in the model header lies outside the file\n"
me_tokhdr: .asciz "error: tokenizer section header lies outside the file\n"
me_tok:    .asciz "error: a tokenizer table lies outside the file\n"
me_tokoffs: .asciz "error: tokenizer token offsets descend or run past the token bytes\n"
me_tokids: .asciz "error: a token id in the tokenizer tables is outside the vocabulary, or the merge table is full\n"
// model_check_v3 only
me_rot:    .asciz "error: rotary dims per head must be a multiple of 16 and at most head_dim\n"
me_tokid:  .asciz "error: a token id or the sampling limit in the model header is outside the vocabulary\n"
me_ltype:  .asciz "error: unknown layer type in the layer table\n"
me_v3_q35q4: .asciz "error: Qwen3.5 model file with Q4 flags, which is not supported\n"
me_v3_q4tab: .asciz "error: .asmbin v3 with a uniform layer stride and a 256-byte header: neither a Q4 nor a Qwen3.5 file\n"
me_lin:    .asciz "error: unsupported Gated DeltaNet shape (needs 1 to 64 value heads, a whole number of them per key head, head dim 128, conv kernel 4)\n"
me_slot:   .asciz "error: a layer tensor is missing from the layer table\n"
me_qtype:  .asciz "error: descriptor weight types need flags2 EXT_QUANT, Q8_0 or Q4_0 on slots 2..5, and K a multiple of 64\n"
me_layout: .asciz "error: the model was loaded for another kernel than the one selected\n"
        .balign 4
// Qwen3 template ids, in the order of the v3 header fields (HDR_TOK_ENDOFTEXT ..)
mc_tok_default:
        .word   TOK_ENDOFTEXT, TOK_IM_START, TOK_IM_END, TOK_THINK_START, TOK_THINK_END
        .word   TOK_USER, TOK_ASSISTANT, TOK_NL, TOK_NL2
mi_tok_zero:
        .word   0, 0, 0, 0, 0, 0, 0, 0

// ----------------------------------------------------------------------------
// void model_free(void)            Unmaps the arena. The loaded model stays
// (the process is about to exit).
// ----------------------------------------------------------------------------
        .type model_free, %function
model_free:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x19, g_ctx
        ldr     x0, [x19, #CTX_ARENA_BASE]
        cbz     x0, 1f
        ldr     x1, [x19, #CTX_ARENA_SIZE]
        bl      sys_munmap
1:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size model_free, . - model_free

// ----------------------------------------------------------------------------
// void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
// x0 = token_id (used as a full 64-bit index, as x86 `imul rdi, rdx`),
// x1 = pos, x2 = compute_logits (0 during non-final prefill; 2 = stop after
// the final RMSNorm, leaving the normed vector in buf_x)
// x19 = g_ctx, x20 = token_id, x27 = this layer's CTX_LAYER_TAB entry.
// ----------------------------------------------------------------------------
        .equ    TF_POS,    96           // pos
        .equ    TF_CL,     104          // compute_logits
        .equ    TF_L,      112          // layer index l
        .equ    TF_FULL,   120          // full-attention layer ordinal (KV cache index)
        .equ    TF_LIN,    128          // DeltaNet layer ordinal (state index)
        .equ    TF_SCALE,  136          // att_scale (f32)
        .equ    TF_GQA,    140          // gqa_ratio (u32)
        .equ    TF_KVB,    144          // layer_kv_base_bytes
        .equ    TF_FRAME,  160

// Weight type of the next matmul: this layer's (x27) type of that matrix
// (wt_* at the end of this file: --fast-native's copies). Clobbers x9-x11.
.macro  SET_WT which
        ldrb    w0, [x27, #\which]
        bl      wt_\which
.endm
// w0 = the LM head's weight type: 3 (fast mode, Q6_K rows, no Q8_0 copy)
// where gguf.s kept them, with g_q6w at the head; else w0 as it is.
// Clobbers x9, x10.
.macro  LM_Q6
        ADDR    x9, g_gg_embq6
        ldr     x10, [x9]
        ADDR    x9, g_gg_lmq6
        ldr     x9, [x9]
        orr     x10, x10, x9
        cbz     x10, 802f
        mov     w0, #3
        ldr     x9, [x19, #CTX_LM_PTR]
        cbnz    x9, 803f
        ldr     x9, [x19, #CTX_EMB_PTR]
803:
        ADDR    x10, g_q6w
        str     x9, [x10]
        mov     x9, #1
        ADDR    x10, g_q6nq8
        str     x9, [x10]
802:
.endm

        .type transformer_forward, %function
transformer_forward:
        adrp    x9, g_gm_on                     // Gemma 4 (gemma.inc), gpt-oss (2:
        ldr     x9, [x9, :lo12:g_gm_on]         // gptoss.inc)
        cbnz    x9, .Ltf_own
        stp     x29, x30, [sp, #-TF_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]

        str     x1, [sp, #TF_POS]
        str     x2, [sp, #TF_CL]
        mov     x20, x0                         // token_id
        ADDR    x19, g_ctx

        // Start of a sequence: clear the DeltaNet state and conv history
        // (first token, /clear, context-full reset; 0 bytes without DeltaNet layers)
        cbnz    x1, 2f
        ldr     x9, [x19, #CTX_DN_ZERO_BYTES]   // multiple of 64
        cbz     x9, 2f
        ldr     x10, [x19, #CTX_BUF_DN_STATE]
        movi    v0.2d, #0
1:
        stp     q0, q0, [x10]
        stp     q0, q0, [x10, #32]
        add     x10, x10, #64
        subs    x9, x9, #64
        b.ne    1b
2:
        // att_scale = 1.0f / sqrtf((float)head_dim), or the file's (Granite);
        // gqa_ratio = n_heads / n_kv_heads
        ldr     x9, [x19, #CTX_HEAD_DIM]
        scvtf   s0, x9
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s1, s1, s0
        ldr     w9, [x19, #CTX_ATT_SCALE]
        cbz     w9, 1f
        fmov    s1, w9
1:
        str     s1, [sp, #TF_SCALE]

        ldr     x9, [x19, #CTX_N_HEADS]
        ldr     x10, [x19, #CTX_N_KV_HEADS]
        udiv    x9, x9, x10
        str     w9, [sp, #TF_GQA]

        // 1. Embedding lookup: dequantize row token_id of embed_tokens into buf_x
        ldr     x9, [x19, #CTX_DIM]
        ldr     w10, [x19, #CTX_SCALE_SHIFT]
        lsr     x11, x9, x10
        ldr     w13, [x19, #CTX_Q4_EMBED]
        lsr     x14, x9, x13
        add     x11, x11, x14                   // emb_row_stride = (dim >> q4_embed) + (dim >> shift)
        ldr     x12, [x19, #CTX_EMB_ROWS]       // an id with no row in memory: a zero vector
        cmp     x20, x12
        b.lo    3f
        ldr     x1, [x19, #CTX_BUF_X]
4:
        str     wzr, [x1], #4
        subs    x9, x9, #1
        b.ne    4b
        b       2f
3:
        ldr     x0, [x19, #CTX_EMB_PTR]
        mov     x1, x20
        mov     x2, x9
        mov     w3, w13
        mov     x4, x11
        bl      emb_row                         // the row, also of an interleaved embedding
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_DIM]
        ldr     w13, [x19, #CTX_Q4_EMBED]
        cbz     w13, 1f
        bl      dequant_row_q4_0
        b       2f
1:
        bl      dequant_row_q8_0
        ldr     x0, [x19, #CTX_BUF_X]           // Granite: times its embedding scale (arch.s)
        bl      arch_emb
2:

        // 2. RoPE cos/sin tables once for this position (rotary dims only)
        ldr     x0, [x19, #CTX_BUF_COS]
        ldr     x1, [x19, #CTX_BUF_SIN]
        ldr     x2, [x19, #CTX_BUF_INV_FREQ]
        ldr     x3, [x19, #CTX_ROT_DIM]
        lsr     x3, x3, #1                      // half of the rotary dims
        ldr     x4, [sp, #TF_POS]
        bl      arch_rope_cs                    // compute_rope_cs, phi3 scaling (arch.s)

        // 3. Layer loop
        str     xzr, [sp, #TF_L]
        str     xzr, [sp, #TF_FULL]
        str     xzr, [sp, #TF_LIN]
        ldr     x27, [x19, #CTX_LAYER_TAB]
.Ltf_layer:
        ldr     x9, [sp, #TF_L]
        ldr     x10, [x19, #CTX_N_LAYERS]
        cmp     x9, x10
        b.hs    .Ltf_layers_done

        // 3a. Input RMSNorm: buf_xb = rmsnorm(buf_x, in_norm)
        ldr     x0, [x19, #CTX_BUF_XB]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x27, #LT_SLOT + 0*8]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2

        ldr     x9, [x27, #LT_TYPE]
        cbz     x9, .Ltf_full_attn
        // Gated DeltaNet or Mamba-2 mixer: buf_xb (normed) -> buf_xb (out_proj
        // result); TF_LIN is the layer's state index (a model has one kind)
        mov     x0, x27
        ldr     x1, [sp, #TF_LIN]
        add     x10, x1, #1
        str     x10, [sp, #TF_LIN]
        cmp     x9, #LAYER_TYPE_MAMBA2
        b.eq    1f
        bl      deltanet_layer
        b       .Ltf_attn_residual
1:
        bl      mamba2_layer
        b       .Ltf_attn_residual

.Ltf_full_attn:
        // 3b. Fused Q + K + V (+ output gate) projection
        SET_WT  LT_WT_PROJ
        ldr     x0, [x27, #LT_SLOT + 2*8]       // W_proj rows [q | k | v | gate]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_Q]           // buf_q | buf_k | buf_v | gate
        ldr     x3, [x27, #LT_PROJ_M]           // M = q_dim + 2*kv_dim (+ q_dim)
        ldr     x4, [x19, #CTX_DIM]             // K = dim
        bl      tp_matmul_q8_0
        mov     x0, x27
        bl      proj_pieces                     // rows of another weight type (Qwen3.5 GGUF files)
        // v_proj of another weight type than q | k (a GGUF file can have
        // that): W_proj ends after k and v is a matmul of its own
        ldrb    w0, [x27, #LT_WT_V]
        cmp     w0, #LT_WT_FUSED
        b.eq    1f
        bl      matmul_set_wq4
        ldr     x0, [x27, #LT_SLOT + LT_V_SLOT*8]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_V]
        ldr     x3, [x19, #CTX_KV_DIM]
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
1:

        // Llama 3, Qwen2 (GGUF): no QK-Norm; biases, RoPE of the family (arch.s)
        ldr     w9, [x19, #CTX_AFLAGS]
        cbz     w9, 7f
        ldr     x0, [x19, #CTX_BUF_Q]
        ldr     x1, [x19, #CTX_BUF_K]
        ldr     x2, [x19, #CTX_BUF_V]
        mov     x3, x27
        ldr     x4, [x19, #CTX_BUF_COS]
        ldr     x5, [x19, #CTX_BUF_SIN]
        bl      arch_qk
        b       .Ltf_kv_store
7:
        // 3c. QK-Norm (RMSNorm per head over head_dim, in place).
        // do-while like x86 (dec / jnz).
        ldr     x21, [x19, #CTX_BUF_Q]
        ldr     x22, [x19, #CTX_N_HEADS]
        ldr     x23, [x19, #CTX_HEAD_DIM]
        lsl     x23, x23, #2                    // head_bytes
1:
        mov     x0, x21
        mov     x1, x21
        ldr     x2, [x27, #LT_SLOT + 6*8]       // q_norm
        ldr     x3, [x19, #CTX_HEAD_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        add     x21, x21, x23
        subs    x22, x22, #1
        b.ne    1b

        ldr     x21, [x19, #CTX_BUF_K]
        ldr     x22, [x19, #CTX_N_KV_HEADS]
2:
        mov     x0, x21
        mov     x1, x21
        ldr     x2, [x27, #LT_SLOT + 7*8]       // k_norm
        ldr     x3, [x19, #CTX_HEAD_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        add     x21, x21, x23
        subs    x22, x22, #1
        b.ne    2b

        // 3d. Split-half RoPE on the first rot_dim dims of every Q and K head
        ldr     x0, [x19, #CTX_BUF_Q]
        ldr     x1, [x19, #CTX_N_HEADS]
        bl      rope_heads
        ldr     x0, [x19, #CTX_BUF_K]
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        bl      rope_heads

        // 3e. Store K, V at head-major cache[full_ord, kv_h, pos, head_dim]
.Ltf_kv_store:
        ldr     x9, [sp, #TF_FULL]
        add     x10, x9, #1
        str     x10, [sp, #TF_FULL]
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x10
        ldr     x10, [x19, #CTX_KV_DIM]
        mul     x9, x9, x10
        lsl     x9, x9, #2                      // layer_kv_base_bytes
        KVHALF  x9, x10                         // (--kv f16: 2 bytes a value)
        str     x9, [sp, #TF_KVB]

        ldr     x12, [x19, #CTX_HEAD_DIM]
        lsl     x12, x12, #2                    // head_bytes
        mov     x15, x12
        KVHALF  x15, x10                        // bytes of a cached row
        ldr     x13, [x19, #CTX_MAX_SEQ]
        mul     x13, x13, x15                   // kv_head_stride
        ldr     x10, [sp, #TF_POS]
        madd    x9, x10, x15, x9                // layer_kv_base + pos * row bytes

        ldr     x0, [x19, #CTX_BUF_K_CACHE]
        add     x0, x0, x9
        ldr     x2, [x19, #CTX_BUF_V_CACHE]
        add     x2, x2, x9
        ldr     x1, [x19, #CTX_BUF_K]
        ldr     x3, [x19, #CTX_BUF_V]
        ldr     x14, [x19, #CTX_N_KV_HEADS]
        cmp     x15, x12
        b.ne    .Ltf_kvh
3:
        mov     x9, #0
4:
        cmp     x9, x12                         // 32-byte chunks, as x86 ymm copies
        b.hs    5f
        add     x10, x1, x9
        ldp     q0, q1, [x10]
        add     x10, x3, x9
        ldp     q2, q3, [x10]
        add     x10, x0, x9
        stp     q0, q1, [x10]
        add     x10, x2, x9
        stp     q2, q3, [x10]
        add     x9, x9, #32
        b       4b
5:
        add     x1, x1, x12
        add     x3, x3, x12
        add     x0, x0, x13
        add     x2, x2, x13
        subs    x14, x14, #1
        b.ne    3b
        b       .Ltf_kv_done
        // --kv f16: each value rounded to the nearest 16-bit float, ties to
        // even (as x86 vcvtps2ph)
.Ltf_kvh:
        ADDR    x9, g_kv_f16
        ldr     x9, [x9]
        cmp     x9, #2
        b.eq    .Ltf_kvq
        KV_STORE_H
        b       .Ltf_kv_done
.Ltf_kvq:
        KV_STORE_Q
.Ltf_kv_done:

        // 3f. GQA attention over heads 0 .. n_heads - 1
        ldr     x0, [sp, #TF_KVB]
        ldr     x1, [sp, #TF_POS]
        ldr     w2, [sp, #TF_GQA]
        lsl     x2, x2, #32
        ldr     w9, [sp, #TF_SCALE]
        orr     x2, x2, x9
        ldr     x3, [x19, #CTX_N_HEADS]
        ldr     w9, [sp, #TF_GQA]               // an even GQA ratio: items are
        and     w9, w9, #1                      // pairs of heads of one KV head
        eor     w9, w9, #1
        lsr     x3, x3, x9
        ADDR    x10, ga_pair
        str     x9, [x10]
        bl      ga_attend
        ADDR    x10, ga_pair
        str     xzr, [x10]

        // 3f'. Output gate (v3 flag): att_out *= sigmoid(gate); the gate rows
        // follow v in the projection region
        ldr     x2, [x19, #CTX_GATE_DIM]
        cbz     x2, 6f
        ldr     x0, [x19, #CTX_BUF_ATT_OUT]
        ldr     x1, [x19, #CTX_BUF_V]
        ldr     x9, [x19, #CTX_KV_DIM]
        add     x1, x1, x9, lsl #2
        ldr     x2, [x19, #CTX_Q_DIM]
        bl      sigmoid_mul_avx2
6:
        // 3g. Output projection: buf_xb = o_proj @ buf_att_out
        SET_WT  LT_WT_OUT
        ldr     x0, [x27, #LT_SLOT + 3*8]
        ldr     x1, [x19, #CTX_BUF_ATT_OUT]
        ldr     x2, [x19, #CTX_BUF_XB]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [x19, #CTX_Q_DIM]
        bl      tp_matmul_q8_0

.Ltf_attn_residual:
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_DIM]
        bl      vec_add_avx2
        ldrb    w9, [x27, #LT_NOFFN]            // Nemotron-H: a mixer with no FFN block
        cbnz    w9, .Ltf_next_layer

        // 3h. Post-attention RMSNorm + SwiGLU MLP + residual
        ldr     x0, [x19, #CTX_BUF_XB]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x27, #LT_SLOT + 1*8]       // post_norm
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2

        ldr     w9, [x19, #CTX_MOE_E]           // a mixture of experts (moe.inc)
        cbz     w9, 1f
        mov     x0, x27
        bl      moe_ffn
        b       2f
1:
        ldr     w9, [x19, #CTX_AFLAGS]          // Nemotron-H: up, relu(x)^2, down
        tbz     w9, #4, 3f                      // (AF_RELU2)
        SET_WT  LT_WT_GU
        ldr     x0, [x27, #LT_SLOT + 4*8]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_GATE]
        ldr     x3, [x19, #CTX_HIDDEN_DIM]
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        ldr     x0, [x19, #CTX_BUF_GATE]
        ldr     x1, [x19, #CTX_HIDDEN_DIM]
        bl      relu2_f32
        b       4f
3:
        SET_WT  LT_WT_GU
        ldr     x0, [x27, #LT_SLOT + 4*8]       // gate_proj rows, then up_proj rows
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_GATE]        // buf_gate (contiguous with buf_up)
        ldr     x3, [x19, #CTX_HIDDEN_DIM]
        add     x3, x3, x3                      // M = 2 * hidden_dim
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0

        ldr     x0, [x19, #CTX_BUF_GATE]
        ldr     x1, [x19, #CTX_BUF_UP]
        ldr     x2, [x19, #CTX_HIDDEN_DIM]
        bl      silu_mul_avx2
4:
        SET_WT  LT_WT_DOWN
        ldr     x0, [x27, #LT_SLOT + 5*8]       // down_proj
        ldr     x1, [x19, #CTX_BUF_GATE]
        ldr     x2, [x19, #CTX_BUF_XB]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [x19, #CTX_HIDDEN_DIM]
        bl      tp_matmul_q8_0
2:
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_DIM]
        bl      vec_add_avx2

.Ltf_next_layer:
        ldr     x9, [sp, #TF_L]
        add     x9, x9, #1
        str     x9, [sp, #TF_L]
        add     x27, x27, #LT_STRIDE
        b       .Ltf_layer

.Ltf_layers_done:
        ldr     x9, [sp, #TF_CL]
        cbz     x9, .Ltf_done

        // 4. Final RMSNorm + tied LM-head projection -> buf_logits
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2

        // compute_logits = 2: the caller reads the final-norm vector in
        // buf_x (worker POINT request); no LM head
        ldr     x9, [sp, #TF_CL]
        cmp     x9, #2
        b.eq    .Ltf_done

        ldr     w0, [x19, #CTX_Q4_EMBED]        // LM head uses the embedding weight type
        bl      lm_set_wq4
        ldr     x0, [x19, #CTX_LM_PTR]          // an untied head (GGUF output.weight, Q8_0)
        cbnz    x0, 1f
        ldr     x0, [x19, #CTX_EMB_PTR]
1:
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_BUF_LOGITS]
        ldr     x3, [x19, #CTX_VOCAB_SIZE]
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        ldr     x0, [x19, #CTX_BUF_LOGITS]      // Granite: over its logit scale (arch.s)
        bl      arch_logits

.Ltf_done:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #TF_FRAME
        ret
        .size transformer_forward, . - transformer_forward

// ============================================================================
// Batched decode: B sequences (2..TFB_MAX), each with its own activation
// buffers, KV cache and position, advanced one token per call with one
// batched matmul per projection (q8b_quant / q8b_range: the weights are read
// once for all B). Each sequence's buffer pointers (g_ctx bytes
// TFB_LO..TFB_HI) are kept in a slot; tfb_swap(s) puts slot s into g_ctx, so
// the single-sequence code (transformer_forward for prefill, the attention
// job, the norms) runs on that sequence unchanged. Slot 0 is the model's own
// arena. Supported: Qwen3 layers (type 0), Q8_0 weights, W_proj in one
// piece, the il8mmla kernel; tfb_init refuses anything else. Prompt chunks
// also take Qwen3.5 layers and W_proj with pieces (tfb_pieces).
//
//   tfb_init(x0 B) -> 0, -1 (unsupported model or kernel, or B out of
//                    range), -4 (no memory)
//   tfb_swap(x0 s)   slot s into g_ctx (leaf)
//   transformer_forward_batch(x0 const uint32 *tokens, x1 const uint64 *pos)
//                    logits of every sequence in its own buffer; ends with
//                    slot 0 in g_ctx
// Prompt chunks (tfb_prefill_init) use up to TFB_PF_MAX slots; the ones from
// TFB_MAX on are only ever lent to tfb_prefill and get no KV cache. They run
// with every Q8 kernel and in the exact build: kernels other than il8mmla
// take the batched matmuls through q8b_plain (matmul.s), one vector at a time
// per tile of rows. So do the Q4 kernels: prompt chunks also take Q4_0 /
// Q4_K matrices (q8b_pf_q4), batched decode does not. Prompt chunks also take
// Qwen3.5 models: DeltaNet layers (the conv and each head's state update run
// the chunk's tokens in order) and the attention output gate.
// ============================================================================
        .equ    TFB_MAX, 16                     // --batch, --slots
        .if     TFB_PF_MAX < TFB_MAX
        .error  "TFB_PF_MAX < TFB_MAX"
        .endif
        .equ    TFB_LO, CTX_BUF_X               // 208 .. 416: the CTX_BUF_* pointers
        .equ    TFB_HI, CTX_LAYER_TAB
        .equ    TFB_SZ, (TFB_HI - TFB_LO)
        .global tfb_init
        .global tfb_swap
        .global transformer_forward_batch

.Ltf_own:
        cmp     x9, #2
        b.eq    gptoss_forward
        b       gemma_forward

        .type tfb_swap, %function
tfb_swap:
        ADDR    x9, tfb_slots
        mov     x10, #TFB_SZ
        madd    x9, x0, x10, x9
        ADDR    x10, g_ctx
        add     x10, x10, #TFB_LO
        mov     x11, #(TFB_SZ / 16)
1:
        ldr     q0, [x9], #16
        str     q0, [x10], #16
        subs    x11, x11, #1
        b.ne    1b
        ret
        .size tfb_swap, . - tfb_swap

// copy g_ctx[TFB_LO, TFB_HI) to slot x0 (leaf)
        .type tfb_save, %function
tfb_save:
        ADDR    x9, tfb_slots
        mov     x10, #TFB_SZ
        madd    x9, x0, x10, x9
        ADDR    x10, g_ctx
        add     x10, x10, #TFB_LO
        mov     x11, #(TFB_SZ / 16)
1:
        ldr     q0, [x10], #16
        str     q0, [x9], #16
        subs    x11, x11, #1
        b.ne    1b
        ret
        .size tfb_save, . - tfb_save

        .type tfb_init, %function
tfb_init:
        cmp     x0, #TFB_MAX
        b.hi    1f
        mov     x1, x0                          // every slot with its own KV cache
        mov     x2, #1                          // batched decode: il8mmla
        b       tfb_setup
1:
        mov     x0, #-1
        ret
        .size tfb_init, . - tfb_init

// tfb_setup(x0 B (2..TFB_PF_MAX), x1 n_kv, x2 decode): as tfb_init; slots
// n_kv .. B-1 get arenas without a KV cache (tfb_prefill points them at the
// sequence's). decode 1: the kernel must run batched decode (q8b_supported),
// Q8_0 weights only, Qwen3 layers only; 0: prompt chunks only
// (q8b_pf_supported: any Q8 kernel; Q4 matrices too where q8b_pf_q4 allows
// them; Qwen3.5 layers too: DeltaNet layers and the attention output gate)
        .type tfb_setup, %function
tfb_setup:
        adrp    x9, g_gm_on                     // Gemma 4: one sequence; prompt chunks
        ldr     x9, [x9, :lo12:g_gm_on]         // of its own (gemma_chunk, gemma.inc)
        cbz     x9, 1f                          // where the kernel reads them
        cbnz    x2, 2f                          // (0, else -1)
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        bl      q8b_pf_supported
        cbz     x0, 3f
        ADDR    x19, g_ctx                      // Q4_K rows: where the kernel reads
        bl      pf_q4_sel                       // them in a chunk
3:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        cbz     x0, 2f
        mov     x0, #0
        ret
2:
        mov     x0, #-1
        ret
1:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x20, x0                         // B
        mov     x25, x1                         // n_kv
        mov     x21, x2                         // decode
        ADDR    x19, g_ctx
        cmp     x20, #2
        b.lo    8f
        cmp     x20, #TFB_PF_MAX
        b.hi    8f
        cbz     x21, 11f
        bl      q8b_supported
        b       12f
11:
        bl      q8b_pf_supported
12:
        cbz     x0, 8f
        ldr     w9, [x19, #CTX_MOE_E]           // a mixture of experts: prompt chunks only
        cbz     w9, .Lts_dense                  // (tfb_moe)
        cbnz    x21, 8f
.Lts_dense:
        ldr     w9, [x19, #CTX_Q4_LAYERS]
        ldr     w10, [x19, #CTX_Q4_EMBED]
        orr     w9, w9, w10
        cbz     w9, 13f
        cbnz    x21, 8f                         // batched decode: Q8_0 only
13:
        ldr     x9, [x19, #CTX_GATE_DIM]        // Qwen3.5 (output gate, DeltaNet
        ldr     x10, [x19, #CTX_N_LIN]          // layers), Mamba-2 layers: prompt chunks only
        orr     x9, x9, x10
        ldr     x10, [x19, #CTX_N_SSM]
        orr     x9, x9, x10
        cbz     x9, 15f
        cbnz    x21, 8f
15:
        mov     x24, x21                        // decode
        ldr     x21, [x19, #CTX_LAYER_TAB]
        ldr     x22, [x19, #CTX_N_LAYERS]
1:
        ldr     x9, [x21, #LT_NPC]              // projection pieces (Qwen3.5 GGUF
        cbz     x9, 18f                         // files): prompt chunks only
        cbnz    x24, 8f
18:
        ldr     x9, [x21, #LT_TYPE]
        cbz     x9, 16f
        cmp     x9, #LAYER_TYPE_MAMBA2
        b.hi    8f
        cbnz    x24, 8f
        b       17f
16:
        ldrb    w9, [x21, #LT_WT_V]             // v_proj of its own (GGUF files):
        cmp     w9, #LT_WT_FUSED                // prompt chunks only
        b.eq    17f
        cbnz    x24, 8f
17:
        add     x21, x21, #LT_STRIDE
        subs    x22, x22, #1
        b.ne    1b
        bl      pf_q4_sel                       // Q4 matrices: prompt chunks with the Q4
        cbz     x0, 8f                          // kernels (q8b_pf_q4), at the end of this file
        nop                                     // (main's code size here)
        nop
        nop
        nop
        nop
14:
        // slot 0: the model's arena; slots 1 .. B-1: one arena each
        ldp     x23, x24, [x19, #CTX_ARENA_BASE]
        mov     x0, #0
        bl      tfb_save
        mov     x21, #1
2:
        cmp     x21, x20
        b.hs    3f
        cmp     x21, x25
        cset    x9, hs
        ADDR    x10, ca_nokv
        str     x9, [x10]
        bl      ctx_alloc_arena
        cbnz    x0, 9f
        .ifdef  BM_KV
        ldp     x9, x10, [x19, #CTX_ARENA_BASE] // the arena just mapped, for the
        ADDR    x11, tfb_arenas                 // failure path below
        add     x11, x11, x21, lsl #4
        stp     x9, x10, [x11]
        .endif
        mov     x0, x21
        bl      tfb_save
        add     x21, x21, #1
        b       2b
3:
        mov     x0, #0
        bl      tfb_swap
        stp     x23, x24, [x19, #CTX_ARENA_BASE]
        ADDR    x9, tfb_n
        str     x20, [x9]
        .ifdef  BM_KV
        cmp     x25, x20                        // sequences with a KV cache
        csel    x9, x25, x20, lo
        ADDR    x10, tfb_nkv
        str     x9, [x10]
        .endif
        mov     x0, #0
        b       10f
8:
        mov     x0, #-1
        b       10f
9:
        mov     x22, x0
        .ifdef  BM_KV
        // give back the arenas of slots x21-1 .. 1, the newest first: on bare
        // metal they are committed memory, and the platform's allocator takes
        // back only its most recent block (a Linux mapping costs address space
        // until touched, so the hosted build keeps them)
91:     subs    x21, x21, #1
        b.ls    92f
        ADDR    x9, tfb_arenas
        add     x9, x9, x21, lsl #4
        ldp     x0, x1, [x9]
        bl      sys_munmap
        b       91b
92:
        .endif
        mov     x0, #0
        bl      tfb_swap
        stp     x23, x24, [x19, #CTX_ARENA_BASE]
        mov     x0, x22
10:
        ADDR    x10, ca_nokv
        str     xzr, [x10]
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size tfb_setup, . - tfb_setup

// The per-sequence work between the matmuls runs as pool jobs over the
// sequences (tfb_mode = TFB_MODE_PHASE: gqa_attn_range hands items to
// tfb_phase_one), and attention as one job over sequences x heads
// (TFB_MODE_ATTN), so every step uses all threads. Each phase ends with the
// sequence's input to the next matmul quantized into its half of a pair
// (q8b_quant). Same arithmetic per sequence as transformer_forward.
        .equ    TFB_MODE_ATTN, 1
        .equ    TFB_MODE_PHASE, 2
        .equ    PH_IN, 0                        // xb = rmsnorm(x, in_norm); quantize xb
        .equ    PH_QK, 1                        // QK-norm, RoPE, KV store
        .equ    PH_AO, 2                        // quantize att_out
        .equ    PH_POST, 3                      // x += xb; xb = rmsnorm(x, post_norm); quantize xb
        .equ    PH_SILU, 4                      // gate = silu(gate) * up; quantize gate
        .equ    PH_RES_IN, 5                    // x += xb, then PH_IN (next layer)
        .equ    PH_RES_FIN, 6                   // x += xb; x = rmsnorm(x, final_norm); quantize x
        .equ    PH_DN_PRE, 7                    // DeltaNet: a, b; silu(conv out); l2norm q, k
        .equ    PH_DN_POST, 8                   // DeltaNet: z = silu(z) * o; quantize z
        .equ    PH_GM, 9                        // Gemma 4: gm_phase (gemma.inc)
        .equ    PH_SSM_POST, 10                 // Mamba-2: ssm_post_one; quantize z
        .equ    PH_RELU2, 11                    // Nemotron-H FFN: relu(up)^2; quantize it

.macro  SLOTP reg, field
        ldr     \reg, [x19, #(\field - TFB_LO)]
.endm

// tfb_phase_range(x3 s0, x4 s1): tfb_phase_one for s in [s0, s1)
        .type tfb_phase_range, %function
tfb_phase_range:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x3
        mov     x20, x4
        .ifdef  A64_TRACE
        ADDR    x9, trc_pairs                   // items of two sequences (tfb_run)
        ldr     x9, [x9]
        cbz     x9, 1f
        lsl     x19, x19, #1
        lsl     x20, x20, #1
        ADDR    x9, tfb_n
        ldr     x9, [x9]
        cmp     x20, x9
        csel    x20, x9, x20, hi
        .endif
1:
        cmp     x19, x20
        b.hs    2f
        mov     x0, x19
        bl      tfb_phase_one
        add     x19, x19, #1
        b       1b
2:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size tfb_phase_range, . - tfb_phase_range

// tfb_phase_one(x0 s): phase tfb_phase for sequence s, on its own buffers.
// x19 = slot, x20 = g_ctx, x21 = layer entry, x22 = s, x23 = phase
        .type tfb_phase_one, %function
tfb_phase_one:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x22, x0
        ADDR    x19, tfb_slots
        mov     x9, #TFB_SZ
        madd    x19, x22, x9, x19
        ADDR    x20, g_ctx
        ADDR    x9, tfb_lt
        ldr     x21, [x9]
        ADDR    x9, tfb_phase
        ldr     x23, [x9]
        cmp     x23, #PH_QK
        b.eq    .Lph_qk
        cmp     x23, #PH_AO
        b.eq    .Lph_ao
        cmp     x23, #PH_POST
        b.eq    .Lph_post
        cmp     x23, #PH_SILU
        b.eq    .Lph_silu
        cmp     x23, #PH_RES_IN
        b.eq    .Lph_res_in
        cmp     x23, #PH_RES_FIN
        b.eq    .Lph_res_fin
        cmp     x23, #PH_DN_PRE
        b.eq    .Lph_dn_pre
        cmp     x23, #PH_DN_POST
        b.eq    .Lph_dn_post
        cmp     x23, #PH_GM
        b.eq    .Lph_gm
        cmp     x23, #PH_SSM_POST
        b.eq    .Lph_ssm_post
        cmp     x23, #PH_RELU2
        b.eq    .Lph_relu2
.Lph_in:
        SLOTP   x0, CTX_BUF_XB
        SLOTP   x1, CTX_BUF_X
        ldr     x2, [x21, #LT_SLOT + 0*8]
        ldr     x3, [x20, #CTX_DIM]
        ldr     s0, [x20, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        SLOTP   x0, CTX_BUF_XB
        ldr     x1, [x20, #CTX_DIM]
        b       .Lph_quant
.Lph_res_in:
        SLOTP   x0, CTX_BUF_X
        SLOTP   x1, CTX_BUF_XB
        ldr     x2, [x20, #CTX_DIM]
        bl      vec_add_avx2
        b       .Lph_in
.Lph_res_fin:
        SLOTP   x0, CTX_BUF_X
        SLOTP   x1, CTX_BUF_XB
        ldr     x2, [x20, #CTX_DIM]
        bl      vec_add_avx2
        SLOTP   x0, CTX_BUF_X
        SLOTP   x1, CTX_BUF_X
        ldr     x2, [x20, #CTX_FINAL_NORM_PTR]
        ldr     x3, [x20, #CTX_DIM]
        ldr     s0, [x20, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        SLOTP   x0, CTX_BUF_X
        ldr     x1, [x20, #CTX_DIM]
        b       .Lph_quant
.Lph_post:
        SLOTP   x0, CTX_BUF_X
        SLOTP   x1, CTX_BUF_XB
        ldr     x2, [x20, #CTX_DIM]
        bl      vec_add_avx2
        SLOTP   x0, CTX_BUF_XB
        SLOTP   x1, CTX_BUF_X
        ldr     x2, [x21, #LT_SLOT + 1*8]
        ldr     x3, [x20, #CTX_DIM]
        ldr     s0, [x20, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        SLOTP   x0, CTX_BUF_XB
        ldr     x1, [x20, #CTX_DIM]
        b       .Lph_quant
.Lph_silu:
        SLOTP   x0, CTX_BUF_GATE
        SLOTP   x1, CTX_BUF_UP
        ldr     x2, [x20, #CTX_HIDDEN_DIM]
        bl      silu_mul_avx2
        SLOTP   x0, CTX_BUF_GATE
        ldr     x1, [x20, #CTX_HIDDEN_DIM]
        b       .Lph_quant
.Lph_relu2:
        SLOTP   x0, CTX_BUF_GATE
        ldr     x1, [x20, #CTX_HIDDEN_DIM]
        bl      relu2_f32
        SLOTP   x0, CTX_BUF_GATE
        ldr     x1, [x20, #CTX_HIDDEN_DIM]
        b       .Lph_quant
.Lph_ao:
        ldr     x2, [x20, #CTX_GATE_DIM]        // output gate (Qwen3.5): att_out *=
        cbz     x2, 7f                          // sigmoid(gate), the rows after v
        SLOTP   x0, CTX_BUF_ATT_OUT
        SLOTP   x1, CTX_BUF_V
        ldr     x9, [x20, #CTX_KV_DIM]
        add     x1, x1, x9, lsl #2
        ldr     x2, [x20, #CTX_Q_DIM]
        bl      sigmoid_mul_avx2
7:
        SLOTP   x0, CTX_BUF_ATT_OUT
        ldr     x1, [x20, #CTX_Q_DIM]
        b       .Lph_quant
.Lph_dn_post:
        SLOTP   x24, CTX_BUF_Q                  // z = silu(z) * o (o: rmsnorm(o) * w,
        ldr     x9, [x20, #CTX_CONV_DIM]        // the head job's)
        add     x24, x24, x9, lsl #2
        mov     x0, x24
        SLOTP   x1, CTX_BUF_ATT_OUT
        ldr     x2, [x20, #CTX_VAL_DIM]
        bl      silu_mul_avx2
        mov     x0, x24
        ldr     x1, [x20, #CTX_VAL_DIM]
.Lph_quant:
        mov     x2, x22
        ADDR    x9, tfb_n
        ldr     x3, [x9]
        bl      q8b_quant
        b       .Lph_done
.Lph_gm:
        mov     x0, x22
        bl      gm_phase
        b       .Lph_done
.Lph_ssm_post:
        SLOTP   x0, CTX_BUF_Q                   // z = gated norm of silu(z) * y
        SLOTP   x1, CTX_BUF_ATT_OUT
        mov     x2, x21
        bl      ssm_post_one
        SLOTP   x0, CTX_BUF_Q
        ldr     x1, [x20, #CTX_SSM_INNER]
        b       .Lph_quant
.Lph_dn_pre:
        // as deltanet_layer, for this token: a[h] = W_a[h] . xb, b[h] =
        // W_b[h] . xb; y = silu(y) over the conv output (the conv ran over the
        // chunk's tokens in order); l2norm q (then the q scale) and k per key head
        ldr     x24, [x21, #LT_SLOT + 11*8]     // W_a
        ldr     x25, [x21, #LT_SLOT + 10*8]     // W_b
        mov     x26, #0
1:
        ldr     x9, [x20, #CTX_LIN_HEADS]
        cmp     x26, x9
        b.hs    2f
        mov     x0, x24
        SLOTP   x1, CTX_BUF_XB
        ldr     x2, [x20, #CTX_DIM]
        bl      dot_f32_avx2
        SLOTP   x9, CTX_BUF_MISC
        str     s0, [x9, x26, lsl #2]
        mov     x0, x25
        SLOTP   x1, CTX_BUF_XB
        ldr     x2, [x20, #CTX_DIM]
        bl      dot_f32_avx2
        SLOTP   x9, CTX_BUF_MISC
        add     x9, x9, #256
        str     s0, [x9, x26, lsl #2]
        ldr     x9, [x20, #CTX_DIM]
        add     x24, x24, x9, lsl #2
        add     x25, x25, x9, lsl #2
        add     x26, x26, #1
        b       1b
2:
        SLOTP   x0, CTX_BUF_Q
        SLOTP   x1, CTX_BUF_ONES
        ldr     x2, [x20, #CTX_CONV_DIM]
        bl      silu_mul_avx2
        SLOTP   x24, CTX_BUF_Q                  // q_kh
        ldr     x25, [x20, #CTX_KEY_DIM]
        add     x25, x24, x25, lsl #2           // k_kh
        ldr     x26, [x20, #CTX_KEY_DIM]
        lsr     x26, x26, #7                    // Hk
3:
        mov     x0, x24
        bl      l2norm128
        mov     x0, x24
        mov     x1, #LIN_DIM
        ADDR    x9, g_dn_job
        ldr     s0, [x9, #DN_QSCALE]
        bl      scale_f32_avx2
        mov     x0, x25
        bl      l2norm128
        add     x24, x24, #(LIN_DIM * 4)
        add     x25, x25, #(LIN_DIM * 4)
        subs    x26, x26, #1
        b.ne    3b
        b       .Lph_done
.Lph_qk:
        ldr     x24, [x20, #CTX_HEAD_DIM]
        lsl     x24, x24, #2                    // head_bytes
        ldr     w9, [x20, #CTX_AFLAGS]          // Llama 3, Qwen2: arch_qk (arch.s)
        cbz     w9, 6f
        SLOTP   x0, CTX_BUF_Q
        SLOTP   x1, CTX_BUF_K
        SLOTP   x2, CTX_BUF_V
        mov     x3, x21
        SLOTP   x4, CTX_BUF_COS
        SLOTP   x5, CTX_BUF_SIN
        bl      arch_qk
        b       .Lph_kv
6:
        SLOTP   x25, CTX_BUF_Q
        ldr     x26, [x20, #CTX_N_HEADS]
1:
        mov     x0, x25
        mov     x1, x25
        ldr     x2, [x21, #LT_SLOT + 6*8]
        ldr     x3, [x20, #CTX_HEAD_DIM]
        ldr     s0, [x20, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        mov     x0, x25
        SLOTP   x1, CTX_BUF_COS
        SLOTP   x2, CTX_BUF_SIN
        mov     x3, #1
        ldr     x4, [x20, #CTX_ROT_DIM]
        bl      rope_apply_avx2
        add     x25, x25, x24
        subs    x26, x26, #1
        b.ne    1b
        SLOTP   x25, CTX_BUF_K
        ldr     x26, [x20, #CTX_N_KV_HEADS]
2:
        mov     x0, x25
        mov     x1, x25
        ldr     x2, [x21, #LT_SLOT + 7*8]
        ldr     x3, [x20, #CTX_HEAD_DIM]
        ldr     s0, [x20, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        mov     x0, x25
        SLOTP   x1, CTX_BUF_COS
        SLOTP   x2, CTX_BUF_SIN
        mov     x3, #1
        ldr     x4, [x20, #CTX_ROT_DIM]
        bl      rope_apply_avx2
        add     x25, x25, x24
        subs    x26, x26, #1
        b.ne    2b
        // K, V at cache[full_ord, kv_h, pos, head_dim]
.Lph_kv:
        mov     x12, x24
        mov     x15, x12
        KVHALF  x15, x10                        // bytes of a cached row
        ldr     x13, [x20, #CTX_MAX_SEQ]
        mul     x13, x13, x15                   // kv_head_stride
        ADDR    x9, tfb_pos
        ldr     x9, [x9]
        ldr     x10, [x9, x22, lsl #3]
        ADDR    x9, tfb_kvb
        ldr     x9, [x9]
        madd    x9, x10, x15, x9
        SLOTP   x0, CTX_BUF_K_CACHE
        add     x0, x0, x9
        SLOTP   x2, CTX_BUF_V_CACHE
        add     x2, x2, x9
        SLOTP   x1, CTX_BUF_K
        SLOTP   x3, CTX_BUF_V
        ldr     x14, [x20, #CTX_N_KV_HEADS]
        cmp     x15, x12
        b.ne    .Lph_kvh
3:
        mov     x9, #0
4:
        cmp     x9, x12
        b.hs    5f
        add     x10, x1, x9
        ldp     q0, q1, [x10]
        add     x10, x3, x9
        ldp     q2, q3, [x10]
        add     x10, x0, x9
        stp     q0, q1, [x10]
        add     x10, x2, x9
        stp     q2, q3, [x10]
        add     x9, x9, #32
        b       4b
5:
        add     x1, x1, x12
        add     x3, x3, x12
        add     x0, x0, x13
        add     x2, x2, x13
        subs    x14, x14, #1
        b.ne    3b
        b       .Lph_done
.Lph_kvh:
        ADDR    x9, g_kv_f16
        ldr     x9, [x9]
        cmp     x9, #2
        b.eq    .Lph_kvq
        KV_STORE_H
        b       .Lph_done
.Lph_kvq:
        KV_STORE_Q
.Lph_done:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size tfb_phase_one, . - tfb_phase_one

// tfb_run(x0 phase): the phase for every sequence, as one pool job
        .type tfb_run, %function
tfb_run:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x9, tfb_phase
        str     x0, [x9]
        ADDR    x9, tfb_mode
        mov     x10, #TFB_MODE_PHASE
        str     x10, [x9]
        mov     x0, #0
        mov     x1, #0
        mov     x2, #1                          // not 0 (that is the DeltaNet job)
        ADDR    x9, tfb_n
        ldr     x3, [x9]
        .ifdef  A64_TRACE
        ADDR    x9, trc_pairs                   // --trace-phase-pairs: an item is
        ldr     x9, [x9]                        // sequences 2i and 2i+1
        cbz     x9, 1f
        add     x3, x3, #1
        lsr     x3, x3, #1
1:
        .endif
        bl      tp_gqa_attn
        ADDR    x9, tfb_mode
        str     xzr, [x9]
        ldp     x29, x30, [sp], #16
        ret
        .size tfb_run, . - tfb_run

// tfb_mm(x0 W, x1 M, x2 K, x3 output field): out_s = W @ (the quantized
// inputs in q8b_px / q8b_ps) for every sequence s, one batched matmul.
// tfb_mmo: the same with x5 bytes added to each sequence's output pointer.
        .type tfb_mm, %function
tfb_mm:
        mov     x5, #0
tfb_mmo:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x9, tfb_n
        ldr     x10, [x9]
        ADDR    x11, tfb_slots
        ADDR    x12, q8b_out
        sub     x3, x3, #TFB_LO
        mov     x13, #0
1:
        ldr     x14, [x11, x3]
        add     x14, x14, x5
        str     x14, [x12, x13, lsl #3]
        add     x11, x11, #TFB_SZ
        add     x13, x13, #1
        cmp     x13, x10
        b.lo    1b
        ADDR    x9, q8b_n
        str     x10, [x9]
        mov     x4, x2
        mov     x3, x1
        ldr     x2, [x12]
        mov     x1, #0                          // inputs already quantized
        bl      tp_matmul_q8_0
        ADDR    x9, q8b_n
        str     xzr, [x9]
        ldp     x29, x30, [sp], #16
        ret
        .size tfb_mm, . - tfb_mm

// tfb_pieces(x0 layer-table entry): the pieces of the layer's projection
// that are matrices of their own (LT_NPC, LT_PC), as proj_pieces does for one
// token: buf_q[row ..] = piece @ input for every sequence, each piece with its
// weight type. Nothing to do when W_proj is the whole projection.
        .type tfb_pieces, %function
tfb_pieces:
        ldr     x9, [x0, #LT_NPC]
        cbz     x9, 2f
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x19, g_ctx
        add     x20, x0, #LT_PC
        mov     x21, x9
1:
        ldr     x0, [x20, #LT_PC_WT]
        bl      matmul_set_wq4
        ldr     x0, [x20, #LT_PC_PTR]
        ldr     w1, [x20, #LT_PC_M]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #CTX_BUF_Q
        ldr     w5, [x20, #LT_PC_ROW]
        lsl     x5, x5, #2
        bl      tfb_mmo
        add     x20, x20, #LT_PC_SIZE
        subs    x21, x21, #1
        b.ne    1b
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
2:
        ret
        .size tfb_pieces, . - tfb_pieces

// embedding row of token x0 into buf_x (Q8_0 or Q4_0 embedding; ids without
// a row: zeros), as transformer_forward step 1
        .type tfb_embed, %function
tfb_embed:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x19, g_ctx
        ldr     x9, [x19, #CTX_DIM]
        ldr     w10, [x19, #CTX_SCALE_SHIFT]
        lsr     x11, x9, x10
        ldr     w13, [x19, #CTX_Q4_EMBED]
        lsr     x14, x9, x13
        add     x11, x11, x14                   // emb row stride (dim >> q4_embed) + (dim >> shift)
        ldr     x12, [x19, #CTX_EMB_ROWS]
        cmp     x0, x12
        b.lo    1f
        ldr     x1, [x19, #CTX_BUF_X]
2:
        str     wzr, [x1], #4
        subs    x9, x9, #1
        b.ne    2b
        b       3f
1:
        mov     x1, x0
        ldr     x0, [x19, #CTX_EMB_PTR]
        mov     x2, x9
        mov     w3, w13
        mov     x4, x11
        bl      emb_row   
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_DIM]
        ldr     w13, [x19, #CTX_Q4_EMBED]
        cbz     w13, 4f
        bl      dequant_row_q4_0
        b       3f
4:
        bl      dequant_row_q8_0
        ldr     x0, [x19, #CTX_BUF_X]           // Granite: times its embedding scale (arch.s)
        bl      arch_emb
3:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size tfb_embed, . - tfb_embed

        .equ    TB_TOK,    96
        .equ    TB_POS,    104
        .equ    TB_FULL,   112
        .equ    TB_PACK,   120
        .equ    TB_LIN,    128                  // DeltaNet layer ordinal
        .equ    TB_FRAME,  144

// ----------------------------------------------------------------------------
// int64 tfb_prefill_init(x0 P, 2..TFB_PF_MAX): set up P sequences' worth of
// activation buffers for reading prompts P tokens at a time (tfb_prefill).
// 0, or negative (not supported for this model / no memory: prompts are read
// one token at a time). Only the activation buffers of the extra arenas are
// ever touched; slots below TFB_MAX (a worker's --slots may own them) get a
// KV cache that stays unmapped pages until then, the others none.
// ----------------------------------------------------------------------------
        .global tfb_prefill_init
        .type tfb_prefill_init, %function
tfb_prefill_init:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        .ifdef  BM_KV
        // bare metal: a mapping is committed memory, so KV caches only for the
        // slots the platform asks for (g_want_slots, 1..TFB_MAX), and one fewer
        // at a time while they do not fit
        ADDR    x9, g_want_slots
        ldr     x1, [x9]
        cmp     x1, #1
        csinc   x1, x1, xzr, hs
        mov     x9, #TFB_MAX
        cmp     x1, x9
        csel    x1, x9, x1, hi
2:
        str     x1, [sp, #24]
        mov     x0, x19
        mov     x2, #0                          // prompt chunks: any Q8 kernel
        bl      tfb_setup
        cbz     x0, 3f
        cmn     x0, #4
        b.ne    1f
        ldr     x1, [sp, #24]
        subs    x1, x1, #1
        b.ne    2b
        mov     x0, #-4
        b       1f
3:
        .else
        mov     x1, #TFB_MAX                    // slots a worker can own: KV caches
        mov     x2, #0                          // prompt chunks: any Q8 kernel
        bl      tfb_setup
        cbnz    x0, 1f
        .endif
        ADDR    x9, tfb_pf_max
        str     x19, [x9]
1:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size tfb_prefill_init, . - tfb_prefill_init

// ----------------------------------------------------------------------------
// For a worker with several slots (main.s): each slot owns one of the
// sequences set up by tfb_init; the decoding ones are moved to the front
// before a batched step.
//   tfb_count() -> x0       sequences set up (0: tfb_init not run or refused)
//   tfb_desc_swap(x0, x1)   exchange the buffer pointers of two slots (leaf)
//   tfb_step(x0 tokens, x1 pos, x2 n)  transformer_forward_batch over
//                           slots 0..n-1 (2..tfb_count)
//   tfb_kv_release()        give the pages of g_ctx's KV cache back
//                           (madvise DONTNEED, whole 64 KiB blocks)
// ----------------------------------------------------------------------------
        .global tfb_count
        .global tfb_desc_swap
        .global tfb_step
        .global tfb_kv_release
        .type tfb_count, %function
tfb_count:
        ADDR    x9, tfb_n
        ldr     x0, [x9]
        .ifdef  BM_KV
        ADDR    x9, tfb_nkv                     // bare metal: only those with a KV
        ldr     x9, [x9]                        // cache (tfb_prefill_init)
        cmp     x9, x0
        csel    x0, x9, x0, lo
        .endif
        ret
        .size tfb_count, . - tfb_count

        .type tfb_desc_swap, %function
tfb_desc_swap:
        ADDR    x9, tfb_slots
        mov     x10, #TFB_SZ
        madd    x11, x0, x10, x9
        madd    x12, x1, x10, x9
        mov     x13, #(TFB_SZ / 16)
1:
        ldr     q0, [x11]
        ldr     q1, [x12]
        str     q1, [x11], #16
        str     q0, [x12], #16
        subs    x13, x13, #1
        b.ne    1b
        ret
        .size tfb_desc_swap, . - tfb_desc_swap

        .type tfb_step, %function
tfb_step:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x9, tfb_n
        ldr     x19, [x9]
        str     x2, [x9]
        bl      transformer_forward_batch
        ADDR    x9, tfb_n
        str     x19, [x9]
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size tfb_step, . - tfb_step

        .type tfb_kv_release, %function
tfb_kv_release:
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_N_FULL]
        ldr     x11, [x9, #CTX_MAX_SEQ]
        mul     x10, x10, x11
        ldr     x11, [x9, #CTX_KV_DIM]
        mul     x10, x10, x11
        lsl     x10, x10, #2                    // bytes of one cache
        KVHALF  x10, x15
        ldr     x12, [x9, #CTX_BUF_K_CACHE]
        ldr     x13, [x9, #CTX_BUF_V_CACHE]
        mov     x14, #2
1:
        add     x15, x12, x10                   // end
        mov     x0, #0xFFFF
        add     x0, x12, x0
        and     x0, x0, #~0xFFFF
        and     x15, x15, #~0xFFFF
        subs    x1, x15, x0
        b.ls    2f
        mov     x2, #MADV_DONTNEED
        mov     x8, #SYS_madvise
        svc     #0
2:
        mov     x12, x13
        subs    x14, x14, #1
        b.ne    1b
        ret
        .size tfb_kv_release, . - tfb_kv_release

// copy x2 bytes (a multiple of 16) from x1 to x0 (leaf)
        .type tfb_copy, %function
tfb_copy:
        ldr     q0, [x1], #16
        str     q0, [x0], #16
        subs    x2, x2, #16
        b.ne    tfb_copy
        ret
        .size tfb_copy, . - tfb_copy

// ----------------------------------------------------------------------------
// void tfb_prefill(x0 const u32 *tokens, x1 n (1..tfb_pf_max), x2 pos):
// tokens[0..n) of the current sequence at positions pos.. through the batched
// path, writing their K and V into the sequence's cache; no logits. Each
// token's arithmetic is the same as transformer_forward's. Slots 0..n-1 lend
// their activation buffers and are put back as they were (other sequences
// of a worker with several slots live in them), and so is g_ctx.
// ----------------------------------------------------------------------------
// tfb_verify(x0 tokens, x1 n (1..TFB_MAX), x2 pos, x3 u32 *ids): the same,
// with each token's final norm and LM head (the batched path's, each row
// the 1-token kernel's) and Q4_K rows on the one-vector kernels (no q4kb),
// so each token's logits are those of transformer_forward; ids[s] = the
// greedy pick of token s's logits (argmax over the sampling limit).
        .global tfb_prefill
        .global tfb_verify
        .type tfb_prefill, %function
        .equ    TP_IDS, 48                      // tfb_verify: ids (0: no logits)
        .equ    TP_Q4KB, 56                     // tfb_verify: q4kb_on before
        .equ    TP_POS, 64                      // u64[TFB_PF_MAX] positions
        .equ    TP_FRAME, (TP_POS + 8 * TFB_PF_MAX)
tfb_prefill:
        adrp    x9, g_gm_on                     // Gemma 4: GM_CB tokens at a time
        ldr     x9, [x9, :lo12:g_gm_on]
        cbnz    x9, .Ltp_gm
        mov     x3, #0
tfb_verify:
        sub     sp, sp, #TP_FRAME
        stp     x29, x30, [sp]
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x3, [sp, #TP_IDS]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        // a sequence starting at 0: clear its DeltaNet state and conv history,
        // as transformer_forward does at position 0
        cbnz    x21, 6f
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_DN_ZERO_BYTES]   // multiple of 64
        cbz     x10, 6f
        ldr     x11, [x9, #CTX_BUF_DN_STATE]
        movi    v0.2d, #0
5:
        stp     q0, q0, [x11]
        stp     q0, q0, [x11, #32]
        add     x11, x11, #64
        subs    x10, x10, #64
        b.ne    5b
6:
        ADDR    x0, tfb_bak
        ADDR    x1, tfb_slots
        mov     x2, #TFB_SZ
        mul     x2, x2, x20
        bl      tfb_copy
        ADDR    x0, tfb_cur
        ADDR    x1, g_ctx
        add     x1, x1, #TFB_LO
        mov     x2, #TFB_SZ
        bl      tfb_copy
        mov     x0, #0
        bl      tfb_save                        // slot 0 = the sequence as it is
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_BUF_K_CACHE]
        ldr     x11, [x9, #CTX_BUF_V_CACHE]
        ADDR    x12, tfb_slots
        mov     x13, #0
1:
        str     x10, [x12, #(CTX_BUF_K_CACHE - TFB_LO)]
        str     x11, [x12, #(CTX_BUF_V_CACHE - TFB_LO)]
        add     x14, sp, #TP_POS
        add     x15, x21, x13
        str     x15, [x14, x13, lsl #3]         // positions
        add     x12, x12, #TFB_SZ
        add     x13, x13, #1
        cmp     x13, x20
        b.lo    1b
        ADDR    x9, tfb_n
        ldr     x22, [x9]
        str     x20, [x9]
        ldr     x10, [sp, #TP_IDS]
        cmp     x10, #0
        cset    x10, eq                         // tfb_verify: logits
        ADDR    x9, tfb_nolm
        str     x10, [x9]
        cbnz    x10, 7f
        mov     x0, #0
        bl      q4kb_hold
        str     x0, [sp, #TP_Q4KB]
7:
        .ifdef  A64_TRACE
        bl      trc_chunk_begin
        .endif
        mov     x0, x19
        add     x1, sp, #TP_POS
        bl      transformer_forward_batch
        .ifdef  A64_TRACE
        mov     x0, x21
        mov     x1, x20
        bl      trc_chunk_end
        .endif
        ADDR    x9, tfb_nolm
        str     xzr, [x9]
        ldr     x10, [sp, #TP_IDS]
        cbz     x10, 9f
        ldr     x0, [sp, #TP_Q4KB]
        bl      q4kb_hold
        mov     x21, #0                         // each token's greedy pick
8:
        ADDR    x9, tfb_slots
        mov     x10, #TFB_SZ
        madd    x9, x21, x10, x9
        ldr     x0, [x9, #(CTX_BUF_LOGITS - TFB_LO)]
        ADDR    x9, g_ctx
        ldr     x1, [x9, #CTX_SAMPLE_N]
        bl      argmax_f32
        ldr     x10, [sp, #TP_IDS]
        str     w0, [x10, x21, lsl #2]
        add     x21, x21, #1
        cmp     x21, x20
        b.lo    8b
9:
        ADDR    x9, tfb_n
        str     x22, [x9]
        ADDR    x0, tfb_slots
        ADDR    x1, tfb_bak
        mov     x2, #TFB_SZ
        mul     x2, x2, x20
        bl      tfb_copy
        ADDR    x0, g_ctx
        add     x0, x0, #TFB_LO
        ADDR    x1, tfb_cur
        mov     x2, #TFB_SZ
        bl      tfb_copy
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #TP_FRAME
        ret
// Gemma 4: pieces of up to GM_CB tokens through gemma_chunk, a lone last
// token through transformer_forward (no logits either way)
.Ltp_gm:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
1:
        cbz     x20, 3f
        cmp     x20, #1
        b.eq    2f
        mov     x1, #GM_CB
        cmp     x20, x1
        csel    x1, x20, x1, lo
        str     x1, [sp, #40]
        mov     x0, x19
        mov     x2, x21
        adrp    x9, g_gm_on                     // 2: gpt-oss (gptoss.inc)
        ldr     x9, [x9, :lo12:g_gm_on]
        cmp     x9, #2
        b.ne    4f
        bl      gptoss_chunk
        b       5f
4:
        bl      gemma_chunk
5:
        ldr     x1, [sp, #40]
        add     x19, x19, x1, lsl #2
        add     x21, x21, x1
        sub     x20, x20, x1
        b       1b
2:
        ldr     w0, [x19]
        mov     x1, x21
        mov     x2, #0
        bl      transformer_forward
3:
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size tfb_prefill, . - tfb_prefill

// profiling (build with --defsym TFB_PROF=1): ticks per category in tfb_prof
.macro  PROF_B
        .ifdef  TFB_PROF
        mrs     x9, cntvct_el0
        ADDR    x10, tfb_t0
        str     x9, [x10]
        .endif
.endm
.macro  PROF_E idx
        .ifdef  TFB_PROF
        mrs     x9, cntvct_el0
        ADDR    x10, tfb_t0
        ldr     x11, [x10]
        sub     x9, x9, x11
        ADDR    x10, tfb_prof
        ldr     x11, [x10, #(\idx * 8)]
        add     x11, x11, x9
        str     x11, [x10, #(\idx * 8)]
        .endif
.endm
// trace build (--defsym A64_TRACE=1, trace.s): the kind of the pool jobs
// between TRC_B and TRC_E (read by tp_run_claims) and their wall time and
// count on the main thread. Clobber x9-x11.
.macro  TRC_B kind
        .ifdef  A64_TRACE
        mov     x9, #\kind
        ADDR    x10, trc_kind
        str     x9, [x10]
        mrs     x9, cntvct_el0
        str     x9, [x10, #8]
        .endif
.endm
.macro  TRC_E kind
        .ifdef  A64_TRACE
        mrs     x9, cntvct_el0
        ADDR    x10, trc_kind
        ldr     x11, [x10, #8]
        sub     x9, x9, x11
        mov     x11, #TRC_K_NONE
        str     x11, [x10]
        ADDR    x10, trc_wall
        ldr     x11, [x10, #(\kind * 8)]
        add     x11, x11, x9
        str     x11, [x10, #(\kind * 8)]
        ldr     x11, [x10, #((TRC_KINDS + \kind) * 8)]
        add     x11, x11, #1
        str     x11, [x10, #((TRC_KINDS + \kind) * 8)]
        .endif
.endm

        .type transformer_forward_batch, %function
transformer_forward_batch:
        stp     x29, x30, [sp, #-TB_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     x0, [sp, #TB_TOK]
        str     x1, [sp, #TB_POS]
        ADDR    x9, tfb_pos
        str     x1, [x9]
        ADDR    x19, g_ctx
        ADDR    x9, tfb_n
        ldr     x20, [x9]                       // B
        // (gqa_ratio << 32) | att_scale bits, as transformer_forward
        ldr     x9, [x19, #CTX_HEAD_DIM]
        scvtf   s0, x9
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s1, s1, s0
        fmov    w11, s1
        ldr     w9, [x19, #CTX_ATT_SCALE]
        cmp     w9, #0
        csel    w11, w11, w9, eq
        ldr     x9, [x19, #CTX_N_HEADS]
        ldr     x10, [x19, #CTX_N_KV_HEADS]
        udiv    x9, x9, x10
        orr     x9, x11, x9, lsl #32
        str     x9, [sp, #TB_PACK]
        mov     x0, #0
        bl      matmul_set_wq4

        // embeddings and RoPE tables (serial: q8_emb_row has one buffer)
        PROF_B
        TRC_B   TRC_K_SERIAL
        mov     x21, #0
1:
        mov     x0, x21
        bl      tfb_swap
        ldr     x9, [sp, #TB_TOK]
        ldr     w0, [x9, x21, lsl #2]
        bl      tfb_embed
        ldr     x0, [x19, #CTX_BUF_COS]
        ldr     x1, [x19, #CTX_BUF_SIN]
        ldr     x2, [x19, #CTX_BUF_INV_FREQ]
        ldr     x3, [x19, #CTX_ROT_DIM]
        lsr     x3, x3, #1
        ldr     x9, [sp, #TB_POS]
        ldr     x4, [x9, x21, lsl #3]
        bl      arch_rope_cs                    // compute_rope_cs, phi3 scaling (arch.s)
        add     x21, x21, #1
        cmp     x21, x20
        b.lo    1b
        mov     x0, #0
        bl      tfb_swap
        PROF_E 3
        TRC_E   TRC_K_SERIAL

        str     xzr, [sp, #TB_FULL]
        str     xzr, [sp, #TB_LIN]
        ldr     x27, [x19, #CTX_LAYER_TAB]
        ldr     x28, [x19, #CTX_N_LAYERS]
        ADDR    x9, tfb_lt
        str     x27, [x9]
        mov     x0, #PH_IN
        PROF_B
        TRC_B   (TRC_K_PH+PH_IN)
        bl      tfb_run
        PROF_E 1
        TRC_E   (TRC_K_PH+PH_IN)
.Ltb_layer:
        ldr     x9, [x27, #LT_TYPE]
        cmp     x9, #LAYER_TYPE_LINEAR_ATTN
        b.eq    .Ltb_dn
        cmp     x9, #LAYER_TYPE_MAMBA2
        b.eq    .Ltb_ssm
        SET_WT  LT_WT_PROJ
        ldr     x0, [x27, #LT_SLOT + 2*8]       // Q | K | V
        ldr     x1, [x27, #LT_PROJ_M]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #CTX_BUF_Q
        PROF_B
        TRC_B   TRC_K_QKV
        bl      tfb_mm
        mov     x0, x27
        bl      tfb_pieces                      // rows of another weight type (Qwen3.5 GGUF files)
        ldrb    w0, [x27, #LT_WT_V]             // v_proj of another weight type than q | k
        cmp     w0, #LT_WT_FUSED                // (GGUF files): a matmul of its own into buf_v
        b.eq    1f
        bl      matmul_set_wq4
        ldr     x0, [x27, #LT_SLOT + LT_V_SLOT*8]
        ldr     x1, [x19, #CTX_KV_DIM]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #CTX_BUF_V
        bl      tfb_mm
1:
        PROF_E 0
        TRC_E   TRC_K_QKV
        ldr     x9, [sp, #TB_FULL]
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x10
        ldr     x10, [x19, #CTX_KV_DIM]
        mul     x9, x9, x10
        lsl     x26, x9, #2                     // layer_kv_base_bytes
        KVHALF  x26, x9
        ADDR    x9, tfb_kvb
        str     x26, [x9]
        mov     x0, #PH_QK
        PROF_B
        TRC_B   (TRC_K_PH+PH_QK)
        bl      tfb_run
        PROF_E 1
        TRC_E   (TRC_K_PH+PH_QK)
        ADDR    x9, tfb_mode                    // attention: sequences x heads
        mov     x10, #TFB_MODE_ATTN
        str     x10, [x9]
        mov     x0, x26
        mov     x1, #0
        ldr     x2, [sp, #TB_PACK]
        ldr     x3, [x19, #CTX_N_HEADS]
        mul     x3, x3, x20
        ldr     x9, [sp, #TB_PACK]
        lsr     x9, x9, #32                     // even GQA ratio: pairs of heads
        and     x9, x9, #1
        eor     x9, x9, #1
        lsr     x3, x3, x9
        ADDR    x10, ga_pair
        str     x9, [x10]
        PROF_B
        TRC_B   TRC_K_ATTN
        bl      ga_attend
        PROF_E 2
        TRC_E   TRC_K_ATTN
        ADDR    x10, ga_pair
        str     xzr, [x10]
        ADDR    x9, tfb_mode
        str     xzr, [x9]
        ldr     x9, [sp, #TB_FULL]
        add     x9, x9, #1
        str     x9, [sp, #TB_FULL]
        mov     x0, #PH_AO
        PROF_B
        TRC_B   (TRC_K_PH+PH_AO)
        bl      tfb_run
        PROF_E 1
        TRC_E   (TRC_K_PH+PH_AO)
        SET_WT  LT_WT_OUT
        ldr     x0, [x27, #LT_SLOT + 3*8]       // o_proj
        ldr     x1, [x19, #CTX_DIM]
        ldr     x2, [x19, #CTX_Q_DIM]
        mov     x3, #CTX_BUF_XB
        PROF_B
        TRC_B   TRC_K_O
        bl      tfb_mm
        PROF_E 0
        TRC_E   TRC_K_O
        b       .Ltb_post

        // Gated DeltaNet layer (prompt chunks only: the tokens are one
        // sequence at consecutive positions). The matmuls are batched; the
        // conv and the state update run the tokens in order on the sequence's
        // history and state (g_ctx, slot 0), so each token gets the bytes of
        // deltanet_layer.
.Ltb_dn:
        SET_WT  LT_WT_PROJ
        ldr     x0, [x27, #LT_SLOT + 2*8]       // [qkv | z]
        ldr     x1, [x27, #LT_PROJ_M]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #CTX_BUF_Q
        PROF_B
        TRC_B   TRC_K_QKV
        bl      tfb_mm
        mov     x0, x27
        bl      tfb_pieces                      // rows of another weight type (Qwen3.5 GGUF files)
        PROF_E 0
        TRC_E   TRC_K_QKV
        mov     x0, x27
        ldr     x1, [sp, #TB_LIN]
        bl      dn_job_set
        // causal conv, token after token (serial: one history per layer)
        PROF_B
        TRC_B   TRC_K_SERIAL
        ldr     x9, [x19, #CTX_CONV_DIM]
        ldr     x10, [sp, #TB_LIN]
        mul     x10, x10, x9
        mov     x11, #12                        // 3 history rows * 4 bytes
        mul     x10, x10, x11
        ldr     x11, [x19, #CTX_BUF_DN_CONV]
        add     x24, x10, x11
        mov     x21, #0
5:
        ADDR    x9, tfb_slots
        mov     x10, #TFB_SZ
        madd    x9, x21, x10, x9
        ldr     x0, [x9, #(CTX_BUF_Q - TFB_LO)]
        mov     x1, x24
        ldr     x2, [x27, #LT_SLOT + 6*8]       // conv_w
        ldr     x3, [x19, #CTX_CONV_DIM]
        bl      conv4_step_avx2
        ADDR    x9, g_dn_snapv                  // a SPEC step: the history after
        ldr     x9, [x9]                        // this token too (g_dn_snapv)
        cbz     x9, 51f
        ldr     x0, [x9, x21, lsl #3]
        cbz     x0, 51f
        ldr     x10, [x19, #CTX_BUF_DN_STATE]
        sub     x10, x24, x10
        add     x0, x0, x10
        mov     x1, x24
        ldr     x2, [x19, #CTX_CONV_DIM]
        mov     x10, #12
        mul     x2, x2, x10
        bl      tfb_copy
51:
        add     x21, x21, #1
        cmp     x21, x20
        b.lo    5b
        PROF_E 3
        TRC_E   TRC_K_SERIAL
        mov     x0, #PH_DN_PRE
        PROF_B
        TRC_B   TRC_K_DN
        bl      tfb_run
        PROF_E 1
        TRC_E   TRC_K_DN
        // value heads on the pool, each over the chunk's tokens in order
        ADDR    x9, g_dn_job
        str     x20, [x9, #DN_NTOK]
        mov     x0, #0
        mov     x1, #0
        mov     x2, #0
        ldr     x3, [x19, #CTX_LIN_HEADS]
        PROF_B
        TRC_B   TRC_K_DN
        bl      tp_gqa_attn
        PROF_E 2
        TRC_E   TRC_K_DN
        ADDR    x9, g_dn_job
        str     xzr, [x9, #DN_NTOK]
        ldr     x9, [sp, #TB_LIN]
        add     x9, x9, #1
        str     x9, [sp, #TB_LIN]
        mov     x0, #PH_DN_POST
        PROF_B
        TRC_B   TRC_K_DN
        bl      tfb_run
        PROF_E 1
        TRC_E   TRC_K_DN
        SET_WT  LT_WT_OUT
        ldr     x0, [x27, #LT_SLOT + 3*8]       // out_proj
        ldr     x1, [x19, #CTX_DIM]
        ldr     x2, [x19, #CTX_VAL_DIM]
        mov     x3, #CTX_BUF_XB
        PROF_B
        TRC_B   TRC_K_O
        bl      tfb_mm
        PROF_E 0
        TRC_E   TRC_K_O
        b       .Ltb_post

        // ---- Mamba-2: the projection and out_proj batched; conv, heads and the
        // gated norm per token in order, with the helpers of mamba2_layer ----
.Ltb_ssm:
        SET_WT  LT_WT_PROJ
        ldr     x0, [x27, #LT_SLOT + 2*8]       // [z | xBC | dt]
        ldr     x1, [x27, #LT_PROJ_M]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #CTX_BUF_Q
        PROF_B
        TRC_B   TRC_K_QKV
        bl      tfb_mm
        PROF_E 0
        TRC_E   TRC_K_QKV
        PROF_B
        TRC_B   TRC_K_SERIAL
        mov     x21, #0
5:
        ADDR    x9, tfb_slots
        mov     x10, #TFB_SZ
        madd    x9, x21, x10, x9
        ldr     x0, [x9, #(CTX_BUF_Q - TFB_LO)]
        ldr     x1, [sp, #TB_LIN]
        mov     x2, x27
        bl      ssm_conv_one
        ADDR    x9, g_dn_snapv                  // a SPEC step: the history after
        ldr     x9, [x9]                        // this token too (g_dn_snapv)
        cbz     x9, 51f
        ldr     x0, [x9, x21, lsl #3]
        cbz     x0, 51f
        ldr     x9, [x19, #CTX_CONV_DIM]
        ldr     x10, [sp, #TB_LIN]
        mul     x10, x10, x9
        mov     x11, #12
        mul     x10, x10, x11
        ldr     x11, [x19, #CTX_BUF_DN_CONV]
        add     x1, x10, x11
        ldr     x10, [x19, #CTX_BUF_DN_STATE]
        sub     x10, x1, x10
        add     x0, x0, x10
        ldr     x2, [x19, #CTX_CONV_DIM]
        mov     x10, #12
        mul     x2, x2, x10
        bl      tfb_copy
51:
        add     x21, x21, #1
        cmp     x21, x20
        b.lo    5b
        PROF_E 3
        TRC_E   TRC_K_SERIAL
        ADDR    x9, g_ssm_job                   // heads on the pool, each over the
        ldr     x10, [sp, #TB_LIN]              // chunk's tokens in order
        stp     x27, x10, [x9]
        str     x20, [x9, #16]
        mov     x0, #0
        mov     x1, #0
        mov     x2, #5
        ldr     x3, [x19, #CTX_SSM_HEADS]
        PROF_B
        TRC_B   TRC_K_DN
        bl      tp_gqa_attn
        PROF_E 2
        TRC_E   TRC_K_DN
        ADDR    x9, g_ssm_job
        str     xzr, [x9, #16]
        ldr     x9, [sp, #TB_LIN]
        add     x9, x9, #1
        str     x9, [sp, #TB_LIN]
        mov     x0, #PH_SSM_POST
        PROF_B
        TRC_B   TRC_K_DN
        bl      tfb_run
        PROF_E 1
        TRC_E   TRC_K_DN
        SET_WT  LT_WT_OUT
        ldr     x0, [x27, #LT_SLOT + 3*8]       // out_proj: z of each token
        ldr     x1, [x19, #CTX_DIM]
        ldr     x2, [x19, #CTX_SSM_INNER]
        mov     x3, #CTX_BUF_XB
        PROF_B
        TRC_B   TRC_K_O
        bl      tfb_mm
        PROF_E 0
        TRC_E   TRC_K_O
.Ltb_post:
        ldrb    w9, [x27, #LT_NOFFN]            // Nemotron-H: a mixer with no FFN block (its
        cbnz    w9, .Ltb_ffn_done               // output goes in with PH_RES_IN / PH_RES_FIN)
        mov     x0, #PH_POST
        PROF_B
        TRC_B   (TRC_K_PH+PH_POST)
        bl      tfb_run
        PROF_E 1
        TRC_E   (TRC_K_PH+PH_POST)
        ldr     w9, [x19, #CTX_MOE_E]           // a mixture of experts: by expert (moe.inc)
        cbz     w9, .Ltb_dense_ffn
        mov     x0, x27
        bl      tfb_moe
        b       .Ltb_ffn_done
.Ltb_dense_ffn:
        ldr     w9, [x19, #CTX_AFLAGS]          // Nemotron-H: up, relu(x)^2, down
        tbz     w9, #4, 1f                      // (AF_RELU2)
        SET_WT  LT_WT_GU
        ldr     x0, [x27, #LT_SLOT + 4*8]
        ldr     x1, [x19, #CTX_HIDDEN_DIM]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #CTX_BUF_GATE
        PROF_B
        TRC_B   TRC_K_GU
        bl      tfb_mm
        PROF_E 0
        TRC_E   TRC_K_GU
        mov     x0, #PH_RELU2
        PROF_B
        TRC_B   (TRC_K_PH+PH_SILU)
        bl      tfb_run
        PROF_E 1
        TRC_E   (TRC_K_PH+PH_SILU)
        b       2f
1:
        SET_WT  LT_WT_GU
        ldr     x0, [x27, #LT_SLOT + 4*8]       // gate | up
        ldr     x1, [x19, #CTX_HIDDEN_DIM]
        add     x1, x1, x1
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #CTX_BUF_GATE
        PROF_B
        TRC_B   TRC_K_GU
        bl      tfb_mm
        PROF_E 0
        TRC_E   TRC_K_GU
        mov     x0, #PH_SILU
        PROF_B
        TRC_B   (TRC_K_PH+PH_SILU)
        bl      tfb_run
        PROF_E 1
        TRC_E   (TRC_K_PH+PH_SILU)
2:
        SET_WT  LT_WT_DOWN
        ldr     x0, [x27, #LT_SLOT + 5*8]       // down
        ldr     x1, [x19, #CTX_DIM]
        ldr     x2, [x19, #CTX_HIDDEN_DIM]
        mov     x3, #CTX_BUF_XB
        PROF_B
        TRC_B   TRC_K_DOWN
        bl      tfb_mm
        PROF_E 0
        TRC_E   TRC_K_DOWN
.Ltb_ffn_done:
        add     x27, x27, #LT_STRIDE
        subs    x28, x28, #1
        b.eq    2f
        ADDR    x9, tfb_lt
        str     x27, [x9]
        mov     x0, #PH_RES_IN
        PROF_B
        TRC_B   (TRC_K_PH+PH_RES_IN)
        bl      tfb_run
        PROF_E 1
        TRC_E   (TRC_K_PH+PH_RES_IN)
        b       .Ltb_layer
2:
        ADDR    x9, tfb_nolm                    // prompt chunks: KV only, no logits
        ldr     x9, [x9]
        cbnz    x9, 3f
        mov     x0, #PH_RES_FIN
        PROF_B
        TRC_B   (TRC_K_PH+PH_RES_FIN)
        bl      tfb_run_lm
        PROF_E 1
        TRC_E   (TRC_K_PH+PH_RES_FIN)
        ldr     x0, [x19, #CTX_LM_PTR]          // untied LM head, else the tied one
        cbnz    x0, 4f
        ldr     x0, [x19, #CTX_EMB_PTR]
4:
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #CTX_BUF_LOGITS
        PROF_B
        TRC_B   TRC_K_LM
        bl      tfb_mm
        PROF_E 0
        TRC_E   TRC_K_LM
        ldr     w9, [x19, #CTX_LOGIT_MUL]       // Granite: every sequence's logits over its
        cbz     w9, 3f                          // logit scale (arch.s)
        ADDR    x21, tfb_slots
        ADDR    x9, tfb_n
        ldr     x22, [x9]
5:
        ldr     x0, [x21, #(CTX_BUF_LOGITS - TFB_LO)]
        bl      arch_logits
        add     x21, x21, #TFB_SZ
        subs    x22, x22, #1
        b.ne    5b
3:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #TB_FRAME
        ret
        .size transformer_forward_batch, . - transformer_forward_batch

        .bss
        .balign 16
tfb_slots: .skip  TFB_PF_MAX * TFB_SZ
tfb_bak:   .skip  TFB_PF_MAX * TFB_SZ       // tfb_prefill: the slots it borrows
tfb_cur:   .skip  TFB_SZ                    // tfb_prefill: g_ctx's sequence
tfb_n:     .skip  8
tfb_mode:  .skip  8
tfb_phase: .skip  8
tfb_lt:    .skip  8
tfb_kvb:   .skip  8
ga_pair:  .skip  8
g_att_lo: .skip  8                              // ga_attend: the first position attended (0:
g_att_c0: .skip  8                              // from the start), its chunk (gemma.inc)
g_att_sink: .skip 8                             // ga_attend: f32 per head, the attention sinks
                                                // (gpt-oss: gptoss.inc), 0: none
ga_blk:   .skip  8                              // ga_attend: items of ga_block_range
ga_nchunk: .skip 8                              // ga_attend: chunks of ATT_CHUNK positions (0: none)
tfb_nolm: .skip  8
        .global g_dn_snapv
g_dn_snapv: .skip 8                         // SPEC: per chunk token, where its DeltaNet state goes (main.s)
ca_nokv:  .skip  8                          // ctx_alloc_arena: no KV cache
        .ifdef  BM_KV
tfb_nkv:  .skip  8                          // sequences with a KV cache
tfb_arenas: .skip 16 * TFB_PF_MAX           // each slot's arena (base, size)
        .endif
        .global tfb_pf_max
tfb_pf_max: .skip 8
        .ifdef  TFB_PROF
        .global tfb_prof
tfb_t0:   .skip 8
tfb_prof: .skip 64
        .endif
tfb_pos:   .skip  8
        .text


// ----------------------------------------------------------------------------
// void rope_heads(x0 float *vec, x1 n_heads): split-half RoPE on the first
// rot_dim dims of each head (stride head_dim); cos / sin from g_ctx. With
// rot_dim == head_dim (Qwen3) this is rope_apply_avx2 over all the heads.
// ----------------------------------------------------------------------------
        .type rope_heads, %function
rope_heads:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        ldr     x22, [x19, #CTX_HEAD_DIM]
        lsl     x22, x22, #2                    // head_bytes
1:
        cbz     x21, 2f
        mov     x0, x20
        ldr     x1, [x19, #CTX_BUF_COS]
        ldr     x2, [x19, #CTX_BUF_SIN]
        mov     x3, #1
        ldr     x4, [x19, #CTX_ROT_DIM]
        bl      rope_apply_avx2
        add     x20, x20, x22
        sub     x21, x21, #1
        b       1b
2:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size rope_heads, . - rope_heads

// ----------------------------------------------------------------------------
// void l2norm128(x0 float *x): x *= 1 / sqrt(sum(x^2) + 1e-6)   (n = 128)
// ----------------------------------------------------------------------------
        .type l2norm128, %function
l2norm128:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        mov     x1, x0
        mov     x2, #LIN_DIM
        bl      dot_f32_avx2                    // s0 = sum(x^2)
        ldr     s1, t_l2eps
        fadd    s0, s0, s1
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s0, s1, s0
        mov     x0, x19
        mov     x1, #LIN_DIM
        bl      scale_f32_avx2
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size l2norm128, . - l2norm128

        .balign 4
t_l2eps:
        .float  1.0e-6
        .balign 8
d_twenty:
        .double 20.0
d_m110:
        .double -110.0

// ----------------------------------------------------------------------------
// void proj_pieces(x0 layer-table entry): the pieces of the layer's projection
// that are matrices of their own (LT_NPC, LT_PC): buf_q[row ..] = piece @
// buf_xb, each with its weight type. Nothing to do for an .asmbin file.
// ----------------------------------------------------------------------------
        .type proj_pieces, %function
proj_pieces:
        ldr     x9, [x0, #LT_NPC]
        cbz     x9, 2f
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x19, g_ctx
        add     x20, x0, #LT_PC
        mov     x21, x9
1:
        ldr     x0, [x20, #LT_PC_WT]
        bl      matmul_set_wq4
        ldr     x0, [x20, #LT_PC_PTR]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_Q]
        ldr     w9, [x20, #LT_PC_ROW]
        add     x2, x2, x9, lsl #2
        ldr     w3, [x20, #LT_PC_M]
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        add     x20, x20, #LT_PC_SIZE
        subs    x21, x21, #1
        b.ne    1b
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
2:
        ret
        .size proj_pieces, . - proj_pieces

// ----------------------------------------------------------------------------
// void dn_job_set(x0 layer-table entry, x1 lin_ord): the head job's parameters
// in g_dn_job, as deltanet_layer sets them (prompt chunks). Leaf.
// ----------------------------------------------------------------------------
        .type dn_job_set, %function
dn_job_set:
        ADDR    x9, g_dn_job
        str     x1, [x9, #DN_LIN_ORD]
        ldr     x10, [x0, #LT_SLOT + 7*8]
        str     x10, [x9, #DN_NEGEXPA]
        ldr     x10, [x0, #LT_SLOT + 8*8]
        str     x10, [x9, #DN_DT_BIAS]
        ldr     x10, [x0, #LT_SLOT + 9*8]
        str     x10, [x9, #DN_GNORM_W]
        ADDR    x11, g_ctx
        ldr     x10, [x11, #CTX_LIN_DIM]        // (float)(1.0 / sqrt((double)Dk))
        scvtf   d0, x10
        fsqrt   d0, d0
        fmov    d1, #1.0
        fdiv    d1, d1, d0
        fcvt    s1, d1
        str     s1, [x9, #DN_QSCALE]
        ret
        .size dn_job_set, . - dn_job_set

// ----------------------------------------------------------------------------
// void deltanet_layer(x0 layer-table entry, x1 lin_ord)
// Gated DeltaNet mixer, calling thread only. In: buf_xb = normed input. Out:
// buf_xb = out_proj result (the residual is added by the caller).
// Slots: 2 W_proj [qkv | z], 3 W_out, 6 conv_w, 7 negExpA, 8 dt_bias,
// 9 gnorm_w, 10 W_b, 11 W_a.
// x19 = g_ctx, x20 = entry, x21 = lin_ord, x22 / x23 = W_a / W_b row,
// x24 = head, x25 = row bytes, x26 = z.
// ----------------------------------------------------------------------------
        .type deltanet_layer, %function
deltanet_layer:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADDR    x19, g_ctx
        mov     x20, x0
        mov     x21, x1

        // [qkv | z] = W_proj @ xb  (one fused matmul; two when a GGUF file
        // has attn_qkv and attn_gate in different weight types)
        ldrb    w0, [x20, #LT_WT_PROJ]
        bl      matmul_set_wq4
        ldr     x0, [x20, #LT_SLOT + 2*8]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_Q]
        ldr     x3, [x20, #LT_PROJ_M]           // conv_dim + val_dim
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        mov     x0, x20
        bl      proj_pieces

        // a[h] = W_a[h] . xb, b[h] = W_b[h] . xb (fp32 weights, fp32 dots)
        // -> misc[0..], misc[128..]
        ldr     x22, [x20, #LT_SLOT + 11*8]     // W_a
        ldr     x23, [x20, #LT_SLOT + 10*8]     // W_b
        ldr     x25, [x19, #CTX_DIM]
        lsl     x25, x25, #2
        mov     x24, #0
1:
        ldr     x9, [x19, #CTX_LIN_HEADS]
        cmp     x24, x9
        b.hs    2f
        mov     x0, x22
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_DIM]
        bl      dot_f32_avx2
        ldr     x9, [x19, #CTX_BUF_MISC]
        str     s0, [x9, x24, lsl #2]
        mov     x0, x23
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_DIM]
        bl      dot_f32_avx2
        ldr     x9, [x19, #CTX_BUF_MISC]
        add     x9, x9, #256
        str     s0, [x9, x24, lsl #2]
        add     x22, x22, x25
        add     x23, x23, x25
        add     x24, x24, #1
        b       1b
2:
        // causal depthwise conv (kernel 4) over the qkv channels, then SiLU
        ldr     x9, [x19, #CTX_CONV_DIM]
        mul     x1, x9, x21
        mov     x10, #12                        // 3 history rows * 4 bytes
        mul     x1, x1, x10
        ldr     x10, [x19, #CTX_BUF_DN_CONV]
        add     x1, x1, x10
        ldr     x0, [x19, #CTX_BUF_Q]
        ldr     x2, [x20, #LT_SLOT + 6*8]
        mov     x3, x9
        bl      conv4_step_avx2
        ldr     x0, [x19, #CTX_BUF_Q]
        ldr     x1, [x19, #CTX_BUF_ONES]
        ldr     x2, [x19, #CTX_CONV_DIM]
        bl      silu_mul_avx2

        // value heads are independent: decay and write strength, state
        // update, gated-norm rmsnorm -> buf_att_out (q and k normalised below). Runs on the pool as an
        // attention-kind job whose packed argument is 0 (gqa_attn_range).
        ADDR    x9, g_dn_job
        str     x21, [x9, #DN_LIN_ORD]
        ldr     x10, [x20, #LT_SLOT + 7*8]
        str     x10, [x9, #DN_NEGEXPA]
        ldr     x10, [x20, #LT_SLOT + 8*8]
        str     x10, [x9, #DN_DT_BIAS]
        ldr     x10, [x20, #LT_SLOT + 9*8]
        str     x10, [x9, #DN_GNORM_W]
        // q scale = (float)(1.0 / sqrt((double)Dk))
        ldr     x10, [x19, #CTX_LIN_DIM]
        scvtf   d0, x10
        fsqrt   d0, d0
        fmov    d1, #1.0
        fdiv    d1, d1, d0
        fcvt    s1, d1
        str     s1, [x9, #DN_QSCALE]
        // key heads: l2norm q (then the q scale) and k, once per key head; value head h reads
        // key head h / group (Hugging Face: repeat_interleave of q and k over the value heads)
        ldr     x22, [x19, #CTX_BUF_Q]          // q_kh
        ldr     x23, [x19, #CTX_KEY_DIM]
        add     x23, x22, x23, lsl #2           // k_kh
        ldr     x24, [x19, #CTX_KEY_DIM]
        lsr     x24, x24, #7                    // Hk
3:
        mov     x0, x22
        bl      l2norm128
        mov     x0, x22
        mov     x1, #LIN_DIM
        ADDR    x9, g_dn_job
        ldr     s0, [x9, #DN_QSCALE]
        bl      scale_f32_avx2
        mov     x0, x23
        bl      l2norm128
        add     x22, x22, #(LIN_DIM * 4)
        add     x23, x23, #(LIN_DIM * 4)
        subs    x24, x24, #1
        b.ne    3b
        mov     x0, #0
        mov     x1, #0
        mov     x2, #0
        ldr     x3, [x19, #CTX_LIN_HEADS]
        bl      tp_gqa_attn

        // z = silu(z) * (rmsnorm(o) * w), then out_proj
        ldr     x26, [x19, #CTX_BUF_Q]
        ldr     x9, [x19, #CTX_CONV_DIM]
        add     x26, x26, x9, lsl #2            // z
        mov     x0, x26
        ldr     x1, [x19, #CTX_BUF_ATT_OUT]
        ldr     x2, [x19, #CTX_VAL_DIM]
        bl      silu_mul_avx2

        ldrb    w0, [x20, #LT_WT_OUT]
        bl      matmul_set_wq4
        ldr     x0, [x20, #LT_SLOT + 3*8]       // out_proj
        mov     x1, x26
        ldr     x2, [x19, #CTX_BUF_XB]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [x19, #CTX_VAL_DIM]
        bl      tp_matmul_q8_0

        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size deltanet_layer, . - deltanet_layer

// ----------------------------------------------------------------------------
// void deltanet_heads_range(x0 h0, x1 h1)      (thread-safe: heads are independent)
// Per value head h in [h0, h1): g and beta; state update; gated-norm rmsnorm
// -> buf_att_out[h * 128]. q and k (key head h / group) were normalised by
// deltanet_layer (a prompt chunk: by PH_DN_PRE).
// Job parameters in g_dn_job (written by deltanet_layer before the dispatch),
// the rest in g_ctx. With DN_NTOK = B (a prompt chunk) each head runs tokens
// 0..B-1 in order, token s on the buffers of slot s (q / k / v, a / b, o) and
// on the sequence's state in g_ctx: per token the steps of one token.
// The scalar math is f64 through exp_f64 / log_f64, in the order of the x86
// code.
// x19 = g_ctx, x20 = g_dn_job, x21 = h, x22 = h1, x23 = lin_ord, x24 = q_kh,
// x25 = k_kh, x26 = o_h, x27 = token. Frame: saved registers, the token's
// buffers, dec / beta, 512 bytes of delta.
// ----------------------------------------------------------------------------
        .equ    DH_QB,     96           // buf_q, buf_misc, buf_att_out of the token
        .equ    DH_MB,     104
        .equ    DH_OB,     112
        .equ    DH_DEC,    120          // f32
        .equ    DH_BETA,   124          // f32
        .equ    DH_DELTA,  128          // 128 f32
        .equ    DH_FRAME,  128 + 512

        .type deltanet_heads_range, %function
deltanet_heads_range:
        sub     sp, sp, #DH_FRAME
        stp     x29, x30, [sp]
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_ctx
        ADDR    x20, g_dn_job
        mov     x21, x0
        mov     x22, x1
        ldr     x23, [x20, #DN_LIN_ORD]
.Ldn_head:
        cmp     x21, x22
        b.hs    .Ldn_done
        mov     x27, #0
.Ldn_tok:
        ldr     x9, [x20, #DN_NTOK]
        cbnz    x9, 2f
        ldr     x10, [x19, #CTX_BUF_Q]          // one token: g_ctx's buffers
        ldr     x11, [x19, #CTX_BUF_MISC]
        ldr     x12, [x19, #CTX_BUF_ATT_OUT]
        b       3f
2:
        ADDR    x9, tfb_slots                   // token x27 of a chunk: slot x27
        mov     x10, #TFB_SZ
        madd    x9, x27, x10, x9
        ldr     x10, [x9, #(CTX_BUF_Q - TFB_LO)]
        ldr     x11, [x9, #(CTX_BUF_MISC - TFB_LO)]
        ldr     x12, [x9, #(CTX_BUF_ATT_OUT - TFB_LO)]
3:
        stp     x10, x11, [sp, #DH_QB]
        str     x12, [sp, #DH_OB]
        ldr     x9, [x19, #CTX_LIN_GROUP]
        udiv    x9, x21, x9                     // key head of value head h
        ldr     w10, [x19, #CTX_LIN_TILED]      // GGUF (llama.cpp's order): h % Hk
        cbz     w10, 4f
        ldr     x10, [x19, #CTX_KEY_DIM]
        lsr     x10, x10, #7
        udiv    x9, x21, x10
        msub    x9, x9, x10, x21
4:
        ldr     x24, [sp, #DH_QB]
        add     x24, x24, x9, lsl #9            // q_kh = buf_q + kh * 128 * 4 (normalised by deltanet_layer)
        ldr     x9, [x19, #CTX_KEY_DIM]
        add     x25, x24, x9, lsl #2            // k_kh

        // sp = a + dt_bias ; softplus = sp > 20 ? sp : log(1 + exp(sp))  (f64)
        ldr     x9, [sp, #DH_MB]
        ldr     s0, [x9, x21, lsl #2]
        fcvt    d0, s0
        ldr     x9, [x20, #DN_DT_BIAS]
        ldr     s1, [x9, x21, lsl #2]
        fcvt    d1, s1
        fadd    d0, d0, d1
        ldr     d1, d_twenty
        fcmp    d0, d1
        b.gt    1f                              // softplus(sp) = sp (x86 ja: false on NaN)
        bl      exp_f64
        fmov    d1, #1.0
        fadd    d0, d0, d1
        bl      log_f64
1:
        ldr     x9, [x20, #DN_NEGEXPA]
        ldr     s1, [x9, x21, lsl #2]
        fcvt    d1, s1                          // -exp(A_log)
        fmul    d0, d0, d1                      // g
        bl      exp_f64
        fcvt    s0, d0
        str     s0, [sp, #DH_DEC]               // dec = exp(g)
        ldr     x9, [sp, #DH_MB]
        add     x9, x9, #256
        ldr     s0, [x9, x21, lsl #2]
        fcvt    d0, s0
        fneg    d0, d0
        bl      exp_f64                         // exp(-b)
        fmov    d1, #1.0
        fadd    d0, d0, d1
        fdiv    d1, d1, d0
        fcvt    s1, d1
        str     s1, [sp, #DH_BETA]              // beta = sigmoid(b)

        ldr     x9, [x19, #CTX_LIN_HEADS]
        madd    x9, x23, x9, x21
        ldr     x0, [x19, #CTX_BUF_DN_STATE]
        add     x0, x0, x9, lsl #16             // S of (lin_ord, h): 64 KiB each
        mov     x1, x24                         // q
        mov     x2, x25                         // k
        ldr     x9, [x19, #CTX_KEY_DIM]
        ldr     x3, [sp, #DH_QB]
        add     x3, x3, x9, lsl #3              // past q and k
        add     x3, x3, x21, lsl #9             // v_h
        ldr     x26, [sp, #DH_OB]
        add     x26, x26, x21, lsl #9           // o_h
        mov     x4, x26
        add     x5, sp, #DH_DELTA
        ldr     s0, [sp, #DH_DEC]
        ldr     s1, [sp, #DH_BETA]
        bl      deltanet_head_avx2
        // tfb_verify of a SPEC step: the state after this token, for going
        // back to it (g_dn_snapv[token]: where its copy goes, 0: none)
        ADDR    x9, g_dn_snapv
        ldr     x9, [x9]
        cbz     x9, 5f
        ldr     x10, [x20, #DN_NTOK]
        cbz     x10, 5f
        ldr     x0, [x9, x27, lsl #3]
        cbz     x0, 5f
        ldr     x9, [x19, #CTX_LIN_HEADS]
        madd    x9, x23, x9, x21
        lsl     x9, x9, #16
        add     x0, x0, x9
        ldr     x1, [x19, #CTX_BUF_DN_STATE]
        add     x1, x1, x9
        mov     x2, #65536
        bl      tfb_copy
5:

        // gated norm, first part: o_h = rmsnorm(o_h) * w (the silu(z) factor
        // is applied by deltanet_layer after the join)
        mov     x0, x26
        mov     x1, x26
        ldr     x2, [x20, #DN_GNORM_W]
        mov     x3, #LIN_DIM
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        add     x27, x27, #1
        ldr     x9, [x20, #DN_NTOK]
        cmp     x27, x9
        b.lo    .Ldn_tok
        add     x21, x21, #1
        b       .Ldn_head
.Ldn_done:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #DH_FRAME
        ret
        .size deltanet_heads_range, . - deltanet_heads_range

// ----------------------------------------------------------------------------
// void mamba2_layer(x0 layer-table entry, x1 ssm_ord)
// Mamba-2 mixer (llama.cpp's build_mamba2_layer, one token). In: buf_xb =
// normed input. Out: buf_xb = out_proj result (the caller adds the residual).
// Slots: 2 W_in [z | x B C | dt], 3 W_out, 6 conv_w [4][C] tap-major, 7 A
// f32[H] (the file's ssm_a: -exp(A_log)), 8 dt_bias f32[H], 9 norm_w
// f32[inner], 10 conv bias f32[C], 11 D f32[H].
//   [z | xBC | dt] = W_in xb
//   xBC = silu(conv4(xBC) + conv_b)          (ssm_conv_one)
//   per head (pool job, mamba_heads_range): y_h = scan
//   z = rmsnorm per group of inner / G (silu(z) * y) * w  (ssm_post_one)
//   xb = W_out z
// A prompt chunk (tfb_prefill, .Ltb_ssm) runs the same helpers per token.
// x19 = g_ctx, x20 = entry, x21 = ssm_ord
// ----------------------------------------------------------------------------
        .type mamba2_layer, %function
mamba2_layer:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x19, g_ctx
        mov     x20, x0
        mov     x21, x1

        ldrb    w0, [x20, #LT_WT_PROJ]
        bl      matmul_set_wq4
        ldr     x0, [x20, #LT_SLOT + 2*8]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_Q]
        ldr     x3, [x20, #LT_PROJ_M]           // inner + C + H
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0

        ldr     x0, [x19, #CTX_BUF_Q]
        mov     x1, x21
        mov     x2, x20
        bl      ssm_conv_one

        // heads are independent: a pool job whose packed argument is 5
        ADDR    x9, g_ssm_job
        stp     x20, x21, [x9]
        str     xzr, [x9, #16]
        mov     x0, #0
        mov     x1, #0
        mov     x2, #5
        ldr     x3, [x19, #CTX_SSM_HEADS]
        bl      tp_gqa_attn

        ldr     x0, [x19, #CTX_BUF_Q]
        ldr     x1, [x19, #CTX_BUF_ATT_OUT]
        mov     x2, x20
        bl      ssm_post_one

        ldrb    w0, [x20, #LT_WT_OUT]
        bl      matmul_set_wq4
        ldr     x0, [x20, #LT_SLOT + 3*8]
        ldr     x1, [x19, #CTX_BUF_Q]
        ldr     x2, [x19, #CTX_BUF_XB]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [x19, #CTX_SSM_INNER]
        bl      tp_matmul_q8_0

        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size mamba2_layer, . - mamba2_layer

// ----------------------------------------------------------------------------
// void ssm_conv_one(x0 projection [z | xBC | dt], x1 ssm_ord, x2 entry): one
// token's causal depthwise conv (kernel 4) over x | B | C with that layer's
// history, then the bias, then SiLU; in place. A SPEC chunk token's history
// is copied by the caller.
// ----------------------------------------------------------------------------
        .type ssm_conv_one, %function
ssm_conv_one:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x19, g_ctx
        mov     x21, x2
        ldr     x9, [x19, #CTX_SSM_INNER]
        add     x20, x0, x9, lsl #2             // xBC
        ldr     x9, [x19, #CTX_CONV_DIM]
        mul     x1, x9, x1
        mov     x10, #12                        // 3 history rows * 4 bytes
        mul     x1, x1, x10
        ldr     x10, [x19, #CTX_BUF_DN_CONV]
        add     x1, x1, x10
        mov     x0, x20
        ldr     x2, [x21, #LT_SLOT + 6*8]
        mov     x3, x9
        bl      conv4_step_avx2
        mov     x0, x20
        ldr     x1, [x21, #LT_SLOT + 10*8]
        ldr     x2, [x19, #CTX_CONV_DIM]
        bl      vec_add_avx2
        mov     x0, x20
        ldr     x1, [x19, #CTX_BUF_ONES]
        ldr     x2, [x19, #CTX_CONV_DIM]
        bl      silu_mul_avx2
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size ssm_conv_one, . - ssm_conv_one

// ----------------------------------------------------------------------------
// void ssm_post_one(x0 projection (z at +0), x1 y [inner], x2 entry): z =
// silu(z) * y, then RMSNorm of each group of inner / G channels (the file's
// epsilon, CTX_SSM_EPS) times norm_w; in place in z.
// ----------------------------------------------------------------------------
        .type ssm_post_one, %function
ssm_post_one:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x19, g_ctx
        mov     x20, x0
        ldr     x21, [x2, #LT_SLOT + 9*8]
        ldr     x2, [x19, #CTX_SSM_INNER]
        bl      silu_mul_avx2
        ldr     x22, [x19, #CTX_SSM_GROUPS]
1:
        mov     x0, x20
        mov     x1, x20
        mov     x2, x21
        ldr     x3, [x19, #CTX_SSM_GSIZE]
        ldr     s0, [x19, #CTX_SSM_EPS]
        bl      rmsnorm_avx2
        ldr     x9, [x19, #CTX_SSM_GSIZE]
        add     x20, x20, x9, lsl #2
        add     x21, x21, x9, lsl #2
        subs    x22, x22, #1
        b.ne    1b
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size ssm_post_one, . - ssm_post_one

// ----------------------------------------------------------------------------
// void mamba_heads_range(x0 h0, x1 h1)        (thread-safe: heads are independent)
// Per head h: g = h / (H / G);
//   in f64: v = (double)dt_raw[h] + (double)dt_bias[h];
//           sp = v > 20 ? v : log(1 + exp(v));   dt = (float)sp
//           dA = (float)exp((double)dt * (double)A[h])
//   ssm_scan_head(S[ord][h], x_h, B_g, C_g, att_out + h * P, P, N, dA, dt, D[h])
// Job parameters in g_ssm_job (entry, ssm_ord, ntok). With ntok = B (a prompt
// chunk) each head runs tokens 0..B-1 in order, token t on the buffers of
// slot t (buf_q, buf_att_out) and the sequence's state in g_ctx; a SPEC
// step's state after token t is copied where g_dn_snapv[t] says.
// x19 = g_ctx, x20 = entry, x21 = h, x22 = h1, x23 = xBC, x24 = ssm_ord,
// x25 = P, x26 = N, x27 = token, x28 = y of the token.
// ----------------------------------------------------------------------------
        .equ    MH_DT,     96
        .equ    MH_DA,     100
        .equ    MH_FRAME,  112

        .type mamba_heads_range, %function
mamba_heads_range:
        sub     sp, sp, #MH_FRAME
        stp     x29, x30, [sp]
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_ctx
        ADDR    x9, g_ssm_job
        ldp     x20, x24, [x9]
        mov     x21, x0
        mov     x22, x1
.Lmh_head:
        cmp     x21, x22
        b.hs    .Lmh_done
        mov     x27, #0
.Lmh_tok:
        ADDR    x9, g_ssm_job
        ldr     x9, [x9, #16]
        cbnz    x9, 2f
        ldr     x23, [x19, #CTX_BUF_Q]          // one token: g_ctx's buffers
        ldr     x28, [x19, #CTX_BUF_ATT_OUT]
        b       3f
2:
        ADDR    x9, tfb_slots                   // token x27 of a chunk: slot x27
        mov     x10, #TFB_SZ
        madd    x9, x27, x10, x9
        ldr     x23, [x9, #(CTX_BUF_Q - TFB_LO)]
        ldr     x28, [x9, #(CTX_BUF_ATT_OUT - TFB_LO)]
3:
        ldr     x9, [x19, #CTX_SSM_INNER]
        add     x23, x23, x9, lsl #2            // xBC
        // dt: the projection's row inner + C + h
        ldr     x9, [x19, #CTX_CONV_DIM]
        add     x10, x23, x9, lsl #2            // xBC + C = dt[0]
        ldr     s0, [x10, x21, lsl #2]
        fcvt    d0, s0
        ldr     x9, [x20, #LT_SLOT + 8*8]
        ldr     s1, [x9, x21, lsl #2]
        fcvt    d1, s1
        fadd    d0, d0, d1
        ldr     d1, d_twenty
        fcmp    d0, d1
        b.gt    1f                              // softplus(v) = v (false on NaN)
        ldr     d1, d_m110                      // below -110: log(1 + exp(v)) is 0 in f64
        fcmp    d0, d1                          // (exp_f64 has no range below about -708)
        b.mi    2f
        bl      exp_f64
        fmov    d1, #1.0
        fadd    d0, d0, d1
        bl      log_f64
        b       1f
2:
        movi    d0, #0
1:
        fcvt    s0, d0
        str     s0, [sp, #MH_DT]
        fcvt    d0, s0
        ldr     x9, [x20, #LT_SLOT + 7*8]
        ldr     s1, [x9, x21, lsl #2]
        fcvt    d1, s1
        fmul    d0, d0, d1
        ldr     d1, d_m110                      // dA: below -110, exp is 0 in f32
        fcmp    d0, d1
        b.mi    3f
        bl      exp_f64
        b       4f
3:
        movi    d0, #0
4:
        fcvt    s0, d0
        str     s0, [sp, #MH_DA]

        ldr     x25, [x19, #CTX_SSM_HDIM]       // P
        ldr     x26, [x19, #CTX_SSM_STATE]      // N
        ldr     x9, [x19, #CTX_SSM_HEADS]
        madd    x10, x24, x9, x21               // ord * H + h
        mul     x10, x10, x25
        mul     x10, x10, x26
        ldr     x0, [x19, #CTX_BUF_DN_STATE]
        add     x0, x0, x10, lsl #2             // S
        mul     x10, x21, x25
        add     x1, x23, x10, lsl #2            // x_h
        add     x4, x28, x10, lsl #2            // y_h
        ldr     x11, [x19, #CTX_SSM_GROUPS]
        udiv    x12, x9, x11                    // heads per group
        udiv    x12, x21, x12                   // g
        ldr     x13, [x19, #CTX_SSM_INNER]
        add     x2, x23, x13, lsl #2            // B_0
        mul     x14, x12, x26
        add     x2, x2, x14, lsl #2             // B_g
        mul     x14, x11, x26
        add     x3, x2, x14, lsl #2             // C_g = B_g + G * N
        mov     x5, x25
        mov     x6, x26
        ldr     s0, [sp, #MH_DA]
        ldr     s1, [sp, #MH_DT]
        ldr     x9, [x20, #LT_SLOT + 11*8]
        ldr     s2, [x9, x21, lsl #2]
        bl      ssm_scan_head
        // tfb_verify of a SPEC step: the state after this token, for going
        // back to it (g_dn_snapv[token]: where its copy goes, 0: none)
        ADDR    x9, g_dn_snapv
        ldr     x9, [x9]
        cbz     x9, 5f
        ADDR    x10, g_ssm_job
        ldr     x10, [x10, #16]
        cbz     x10, 5f
        ldr     x0, [x9, x27, lsl #3]
        cbz     x0, 5f
        ldr     x9, [x19, #CTX_SSM_HEADS]
        madd    x10, x24, x9, x21
        mul     x2, x25, x26
        lsl     x2, x2, #2                      // bytes of a head's state
        mul     x10, x10, x2
        add     x0, x0, x10
        ldr     x1, [x19, #CTX_BUF_DN_STATE]
        add     x1, x1, x10
        bl      tfb_copy
5:
        add     x27, x27, #1
        ADDR    x9, g_ssm_job
        ldr     x9, [x9, #16]
        cmp     x27, x9
        b.lo    .Lmh_tok
        add     x21, x21, #1
        b       .Lmh_head
.Lmh_done:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #MH_FRAME
        ret
        .size mamba_heads_range, . - mamba_heads_range

// ----------------------------------------------------------------------------
// void gqa_attn_range(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                     uint64 h0, uint64 h1)
// x0 = layer_kv_base, x1 = pos, x2 = (gqa_ratio << 32) | att_scale_bits,
// x3 = h0, x4 = h1. Heads [h0, h1) over contiguous cache[l, kv_h, pos, hd].
// x19 = g_ctx, x20 = head_bytes, x21 = h, x22 = kv base of head,
// x23 = q_head / att_head, x24 = k / v pointer, x25 = scr_h, x26 = t
// x2 == 0 (never a valid packed value: gqa_ratio >= 1) is the DeltaNet head
// job of deltanet_layer: heads [h0, h1) go to deltanet_heads_range.
// ----------------------------------------------------------------------------
        .equ    GA_BASE,   80
        .equ    GA_POS,    88
        .equ    GA_SCALE,  96           // f32
        .equ    GA_GQA,    100          // u32
        .equ    GA_H1,     104
        .equ    GA_STRIDE, 112          // kv_head_stride = max_seq * head_bytes
        .equ    GA_QB,     120          // this sequence's buf_q, buf_att_scr, buf_att_out,
        .equ    GA_SCRB,   128          // k cache, v cache
        .equ    GA_OUTB,   136
        .equ    GA_KCB,    144
        .equ    GA_VCB,    152
        .equ    GA_HEAD,   160          // the head of the current item
        .equ    GA_PAIR,   168          // 1: an item is two heads of one KV head
        .equ    GA_D8,     176          // d8-d15
        .equ    GA_T0,     240          // the item's positions [t0, t1]
        .equ    GA_T1,     248
        .equ    GA_O0,     256          // the item's output of h, of h + 1
        .equ    GA_O1,     264
        .equ    GA_ML,     272          // 1: store max and sum after the outputs
        .equ    GA_G,      280          // items per head unit: max(ga_nchunk, 1)
        .equ    GA_CHK,    288          // ga_nchunk (0: no chunks, t0 = 0, t1 = pos)
        .equ    GA_CH,     296          // the item's chunk
        .equ    GA_SLB,    304          // chunks: slots of head 0 of this sequence,
        .equ    GA_HSTR,   312          // the slot stride of a head,
        .equ    GA_NCH,    320          // this sequence's chunk count
        .equ    GA_RB,     328          // bytes of a cached row (head_bytes; half with --kv f16)
        .equ    GA_SML,    336          // g_att_sink, one chunk: the softmax's max and sum
        .equ    GA_FRAME,  352

        .equ    GA_LEFT, 8                      // offset of the count after o (head_bytes)

// GA_DONE hreg: after an item has written head hreg's result for its chunk
// (GA_ML set: more than one chunk), take one from the head's count of chunks
// to finish (acquire-release, so the slots the other items wrote before their
// own decrements are visible); the item that takes it from 1 to 0 merges the
// head (ga_merge). hreg must be callee-saved. Clobbers x0-x2, x9-x15, v0-v7,
// v16, v17, v24-v31.
.macro  GA_DONE hreg
        ldr     x9, [sp, #GA_ML]
        cbz     x9, .Lgd_skip\@
        ldr     x10, [sp, #GA_SLB]
        ldr     x11, [sp, #GA_HSTR]
        madd    x0, \hreg, x11, x10             // slots of head hreg
        add     x12, x0, x20
        add     x12, x12, #GA_LEFT
        mov     w13, #-1
        .ifdef A64_PORTABLE
.Lgd_retry\@:
        ldaxr   w14, [x12]
        add     w15, w14, w13
        stlxr   w9, w15, [x12]
        cbnz    w9, .Lgd_retry\@
        .else
        ldaddal w13, w14, [x12]
        .endif
        cmp     w14, #1
        b.ne    .Lgd_skip\@
        ldr     x1, [sp, #GA_OUTB]
        madd    x1, \hreg, x20, x1              // out of head hreg
        ldr     x2, [sp, #GA_NCH]
        mov     x3, \hreg
        bl      ga_merge
.Lgd_skip\@:
.endm

        .type gqa_attn_range, %function
gqa_attn_range:
        cbnz    x2, 1f                          // packed 0: the DeltaNet head job
        mov     x0, x3
        mov     x1, x4
        b       deltanet_heads_range
1:
        cmp     x2, #5                          // packed 5: the Mamba-2 head job (mamba2_layer)
        b.ne    2f
        mov     x0, x3
        mov     x1, x4
        b       mamba_heads_range
2:
        adrp    x9, ga_blk
        ldr     x9, [x9, :lo12:ga_blk]
        cbnz    x9, ga_block_range              // a prompt chunk, blocked over its tokens
        adrp    x9, tfb_mode
        ldr     x9, [x9, :lo12:tfb_mode]
        cmp     x9, #TFB_MODE_PHASE
        b.eq    tfb_phase_range
        cmp     x2, #2                          // packed 2: a mixture-of-experts job (moe.inc;
        b.eq    moe_range                       // attention's is (gqa_ratio << 32) | scale)
        cmp     x2, #3                          // packed 3: a Gemma 4 experts job (gemma.inc)
        b.eq    gm_range
        cmp     x2, #4                          // packed 4: a gpt-oss job (gptoss.inc)
        b.eq    go_range
        stp     x29, x30, [sp, #-GA_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     d8, d9, [sp, #GA_D8]
        stp     d10, d11, [sp, #(GA_D8 + 16)]
        stp     d12, d13, [sp, #(GA_D8 + 32)]
        stp     d14, d15, [sp, #(GA_D8 + 48)]
        adrp    x9, ga_pair
        ldr     x9, [x9, :lo12:ga_pair]
        str     x9, [sp, #GA_PAIR]
        adrp    x9, ga_nchunk
        ldr     x9, [x9, :lo12:ga_nchunk]
        str     x9, [sp, #GA_CHK]
        cmp     x9, #1
        csinc   x9, x9, xzr, hs                 // max(ga_nchunk, 1)
        str     x9, [sp, #GA_G]
        str     x0, [sp, #GA_BASE]
        str     x1, [sp, #GA_POS]
        str     w2, [sp, #GA_SCALE]
        lsr     x2, x2, #32
        str     w2, [sp, #GA_GQA]
        str     x4, [sp, #GA_H1]

        ADDR    x19, g_ctx
        ldr     x20, [x19, #CTX_HEAD_DIM]
        lsl     x20, x20, #2                    // head_bytes
        mov     x10, x20
        KVHALF  x10, x9
        str     x10, [sp, #GA_RB]               // bytes of a cached row
        ldr     x9, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x10
        str     x9, [sp, #GA_STRIDE]
        ldr     x9, [x19, #CTX_BUF_Q]
        str     x9, [sp, #GA_QB]
        ldr     x9, [x19, #CTX_BUF_ATT_SCR]
        str     x9, [sp, #GA_SCRB]
        ldr     x9, [x19, #CTX_BUF_ATT_OUT]
        str     x9, [sp, #GA_OUTB]
        ldr     x9, [x19, #CTX_BUF_K_CACHE]
        str     x9, [sp, #GA_KCB]
        ldr     x9, [x19, #CTX_BUF_V_CACHE]
        str     x9, [sp, #GA_VCB]

        mov     x21, x3                         // h = h0
.Lga_h:
        ldr     x9, [sp, #GA_H1]
        cmp     x21, x9
        b.hs    .Lga_done
        // item = head unit * G + chunk
        ldr     x10, [sp, #GA_G]
        udiv    x13, x21, x10                   // head unit
        msub    x12, x13, x10, x21
        str     x12, [sp, #GA_CH]
        ldr     x9, [sp, #GA_PAIR]
        lsl     x26, x13, x9                    // the head of this item (pairs: the first)
        adrp    x10, tfb_mode
        ldr     x10, [x10, :lo12:tfb_mode]
        cbz     x10, 7f
        // batch: item = (unit * G + chunk) * sequences + sequence, so the items
        // the threads hold at once read the same KV rows; that sequence's buffers
        ADDR    x10, tfb_n
        ldr     x10, [x10]
        udiv    x13, x21, x10                   // unit * G + chunk
        msub    x11, x13, x10, x21              // sequence
        ldr     x10, [sp, #GA_G]
        udiv    x14, x13, x10                   // unit
        msub    x12, x14, x10, x13              // chunk
        str     x12, [sp, #GA_CH]
        lsl     x26, x14, x9                    // head
        ADDR    x12, tfb_slots
        mov     x13, #TFB_SZ
        madd    x12, x11, x13, x12
        ldr     x9, [x12, #(CTX_BUF_Q - TFB_LO)]
        str     x9, [sp, #GA_QB]
        ldr     x9, [x12, #(CTX_BUF_ATT_SCR - TFB_LO)]
        str     x9, [sp, #GA_SCRB]
        ldr     x9, [x12, #(CTX_BUF_ATT_OUT - TFB_LO)]
        str     x9, [sp, #GA_OUTB]
        ldr     x9, [x12, #(CTX_BUF_K_CACHE - TFB_LO)]
        str     x9, [sp, #GA_KCB]
        ldr     x9, [x12, #(CTX_BUF_V_CACHE - TFB_LO)]
        str     x9, [sp, #GA_VCB]
        ADDR    x12, tfb_pos
        ldr     x9, [x12]
        ldr     x9, [x9, x11, lsl #3]
        str     x9, [sp, #GA_POS]
7:
        // This item's positions [t0, t1] = [512 c, min(512 c + 511, pos)] and
        // outputs. One chunk (pos < 512, or ga_nchunk = 0): t0 = 0, t1 = pos,
        // output buf_att_out + h * head_bytes as before. Else the (h, chunk)
        // slots after the scores: head_dim floats, then max and sum.
        ldr     x9, [sp, #GA_POS]
        mov     x10, #1                         // chunks of this sequence
        ldr     x11, [sp, #GA_CHK]
        cbz     x11, 11f
        lsr     x10, x9, #ATT_CHUNK_SHIFT
        add     x10, x10, #1
        adrp    x11, g_att_c0                   // from the chunk of the first position
        ldr     x11, [x11, :lo12:g_att_c0]      // attended (0 but for a sliding window)
        sub     x10, x10, x11
11:
        ldr     x12, [sp, #GA_CH]
        cmp     x12, x10
        b.hs    .Lga_next                       // batch: past this sequence's chunks
        adrp    x13, g_att_c0
        ldr     x13, [x13, :lo12:g_att_c0]
        add     x13, x13, x12
        lsl     x13, x13, #ATT_CHUNK_SHIFT
        add     x14, x13, #(ATT_CHUNK - 1)
        adrp    x15, g_att_lo                   // t0: the chunk's start, or the first
        ldr     x15, [x15, :lo12:g_att_lo]      // position attended
        cmp     x13, x15
        csel    x13, x13, x15, hs
        str     x13, [sp, #GA_T0]
        cmp     x14, x9
        csel    x14, x14, x9, ls
        str     x14, [sp, #GA_T1]
        cmp     x10, #1
        cset    x15, ne
        str     x15, [sp, #GA_ML]
        b.ne    12f
        ldr     x14, [sp, #GA_OUTB]
        madd    x14, x26, x20, x14              // buf_att_out + h * head_bytes
        add     x15, x14, x20                   // h + 1 follows
        b       13f
12:
        // scr + n_heads * max_seq * 4 + (h * nch_max + chunk) * (head_bytes + 64),
        // nch_max = (max_seq >> ATT_CHUNK_SHIFT) + 1 (layout of ctx_alloc_arena)
        ldr     x13, [x19, #CTX_MAX_SEQ]
        str     x10, [sp, #GA_NCH]
        ldr     x14, [x19, #CTX_N_HEADS]
        mul     x14, x14, x13
        ldr     x15, [sp, #GA_SCRB]
        add     x14, x15, x14, lsl #2           // slots of head 0
        str     x14, [sp, #GA_SLB]
        lsr     x13, x13, #ATT_CHUNK_SHIFT
        add     x13, x13, #1                    // nch_max
        add     x15, x20, #64                   // slot stride
        madd    x10, x26, x13, x12
        madd    x14, x10, x15, x14              // out of h
        mul     x13, x13, x15                   // head stride
        str     x13, [sp, #GA_HSTR]
        add     x15, x14, x13                   // out of h + 1
13:
        stp     x14, x15, [sp, #GA_O0]

        // kv_h = h / gqa_ratio (32-bit, as x86 `div dword`)
        ldr     w9, [sp, #GA_GQA]
        udiv    w9, w26, w9
        ldr     x10, [sp, #GA_STRIDE]
        ldr     x11, [sp, #GA_BASE]
        madd    x22, x9, x10, x11               // layer_kv_base + kv_h * kv_head_stride

        ldr     x9, [sp, #GA_QB]
        madd    x23, x26, x20, x9               // q_head

        ldr     x9, [x19, #CTX_MAX_SEQ]
        mul     x25, x26, x9
        ldr     x10, [sp, #GA_SCRB]
        add     x25, x10, x25, lsl #2           // scr_h = buf_att_scr + h * max_seq * 4

        str     x26, [sp, #GA_HEAD]
        ldr     x9, [sp, #GA_PAIR]
        cbnz    x9, .Lga_pair
        // Scores[t0..t1] = dot(q_head, k_cache[l, kv_h, t]) * att_scale
        ldr     x24, [sp, #GA_KCB]
        add     x24, x24, x22
        ldr     x26, [sp, #GA_T0]
        ldr     x9, [sp, #GA_RB]
        madd    x24, x26, x9, x24               // k of t0
        ADDR    x10, g_kv_f16
        ldr     x10, [x10]
        cmp     x10, #2
        b.ne    1f
        mov     x0, x23                         // --kv q8: q8_scores over t0..t1
        mov     x1, x24
        mov     x2, x9
        ldr     x3, [sp, #GA_T1]
        sub     x3, x3, x26
        add     x3, x3, #1
        add     x4, x25, x26, lsl #2
        ldr     s0, [sp, #GA_SCALE]
        bl      q8_scores
        b       2f
1:
        ldr     x9, [sp, #GA_T1]
        cmp     x26, x9
        b.hi    2f
        mov     x0, x23
        mov     x1, x24
        ldr     x2, [x19, #CTX_HEAD_DIM]
        ldr     x9, [sp, #GA_RB]
        cmp     x9, x20
        b.ne    .Lga_sch
        bl      dot_f32_avx2
        b       .Lga_scr
.Lga_sch:
        bl      dot_f32h_avx2                   // --kv f16: the same on the widened row
.Lga_scr:
        ldr     s1, [sp, #GA_SCALE]
        fmul    s0, s0, s1
        str     s0, [x25, x26, lsl #2]
        ldr     x9, [sp, #GA_RB]
        add     x24, x24, x9
        add     x26, x26, #1
        b       1b
2:
        // softmax of scores[t0..t1] as an array of its own; with chunks, its
        // max and sum go after the output (ga_merge)
        ldr     x9, [sp, #GA_T0]
        add     x0, x25, x9, lsl #2
        ldr     x1, [sp, #GA_T1]
        sub     x1, x1, x9
        add     x1, x1, #1
        ldr     x2, [sp, #GA_O0]
        add     x2, x2, x20
        ldr     x9, [sp, #GA_ML]
        cmp     x9, #0
        csel    x2, xzr, x2, eq
        cbnz    x9, .Lga_sm                     // attention sinks (gpt-oss), one chunk:
        adrp    x10, g_att_sink                 // the max and the sum into GA_SML
        ldr     x10, [x10, :lo12:g_att_sink]
        cbz     x10, .Lga_sm
        add     x2, sp, #GA_SML
.Lga_sm:
        bl      softmax_ml_avx2

        // Zero the output (32-byte chunks as x86)
        ldr     x23, [sp, #GA_O0]
        movi    v0.2d, #0
        mov     x9, #0
3:
        cmp     x9, x20
        b.hs    4f
        add     x10, x23, x9
        stp     q0, q0, [x10]
        add     x9, x9, #32
        b       3b
4:
        // att_head += probs[t] * v_cache[l, kv_h, t]
        ldr     x24, [sp, #GA_VCB]
        add     x24, x24, x22
        ldr     x26, [sp, #GA_T0]
        ldr     x9, [sp, #GA_RB]
        madd    x24, x26, x9, x24               // v of t0
5:
        ldr     x9, [sp, #GA_T1]
        cmp     x26, x9
        b.hi    6f
        ldr     s0, [x25, x26, lsl #2]
        mov     x0, x23
        mov     x1, x24
        ldr     x2, [x19, #CTX_HEAD_DIM]
        ldr     x9, [sp, #GA_RB]
        cmp     x9, x20
        b.ne    .Lga_vh
        bl      saxpy_f32_avx2
        b       .Lga_vr
.Lga_vh:
        ADDR    x9, g_kv_f16
        ldr     x9, [x9]
        cmp     x9, #2
        b.eq    .Lga_vq
        bl      saxpy_f32h_avx2                 // --kv f16: the same on the widened row
        b       .Lga_vr
.Lga_vq:
        bl      saxpy_f32q                      // --kv q8: the same on the widened row
.Lga_vr:
        ldr     x9, [sp, #GA_RB]
        add     x24, x24, x9
        add     x26, x26, #1
        b       5b
6:
        ldr     x26, [sp, #GA_HEAD]
        // attention sinks (gpt-oss), one chunk: the head's output times
        // S / (S + expf(sink_h - M)), M and S the softmax's max and sum (with
        // chunks ga_merge adds the sink's term to its sum)
        ldr     x9, [sp, #GA_ML]
        cbnz    x9, .Lga_nosink
        adrp    x10, g_att_sink
        ldr     x10, [x10, :lo12:g_att_sink]
        cbz     x10, .Lga_nosink
        ldr     s0, [x10, x26, lsl #2]
        ldr     s1, [sp, #GA_SML]
        fsub    s0, s0, s1
        bl      fast_expf_scalar
        ldr     s1, [sp, #(GA_SML + 4)]
        fadd    s2, s1, s0
        fdiv    s1, s1, s2
        ldr     x9, [sp, #GA_O0]
        mov     x10, #0
.Lga_sk:
        ldr     q2, [x9, x10]
        fmul    v2.4s, v2.4s, v1.s[0]
        str     q2, [x9, x10]
        add     x10, x10, #16
        cmp     x10, x20
        b.lo    .Lga_sk
.Lga_nosink:
        GA_DONE x26
.Lga_next:
        add     x21, x21, #1
        b       .Lga_h


        // Two query heads h, h + 1 of one KV head (x23 = q of h, x25 = its
        // scores, x22 = the KV head's offset): one pass over K and one over V
        // for both; each head's arithmetic is exactly dot_f32_avx2's,
        // softmax_avx2's and saxpy_f32_avx2's for that head alone.
.Lga_pair:
        ldr     x9, [x19, #CTX_MAX_SEQ]
        lsl     x9, x9, #2
        add     x14, x25, x9                    // scores of h + 1
        add     x15, x23, x20                   // q of h + 1
        ADDR    x10, g_kv_f16
        ldr     x10, [x10]
        cmp     x10, #2
        b.ne    .Lgp_k
        stp     x14, x15, [sp, #GA_QB]          // --kv q8: q8_scores for h, then h + 1
        mov     x0, x23
        mov     x4, x25
        bl      .Lgp_q8
        ldp     x4, x0, [sp, #GA_QB]
        bl      .Lgp_q8
        ldp     x14, x15, [sp, #GA_QB]
        ldr     x12, [sp, #GA_T1]
        b       .Lgp_soft
.Lgp_q8:                                        // x0 = q, x4 = scores (of position 0)
        mov     x17, x30                        // (q8_scores keeps x17)
        ldr     x9, [sp, #GA_T0]
        ldr     x1, [sp, #GA_KCB]
        add     x1, x1, x22
        ldr     x2, [sp, #GA_RB]
        madd    x1, x9, x2, x1
        ldr     x3, [sp, #GA_T1]
        sub     x3, x3, x9
        add     x3, x3, #1
        add     x4, x4, x9, lsl #2
        ldr     s0, [sp, #GA_SCALE]
        bl      q8_scores
        ret     x17
.Lgp_k:
        ldr     x24, [sp, #GA_KCB]
        add     x24, x24, x22
        ldr     x26, [sp, #GA_T0]
        ldr     x17, [sp, #GA_RB]               // bytes of a cached row
        ADDR    x16, g_kv_f16
        ldr     x16, [x16]                      // 1: --kv f16, 2: --kv q8
        madd    x24, x26, x17, x24              // k of t0
        ldr     x12, [sp, #GA_T1]
        ldr     s12, [sp, #GA_SCALE]
        movz    w10, #0x7FC0, lsl #16
        movz    w11, #0xFFC0, lsl #16
.Lgp_t:
        cmp     x26, x12
        b.hi    .Lgp_soft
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
        mov     x9, #0
.Lgp_c:
        cbnz    x16, .Lgp_ch
        add     x13, x24, x9
        ldp     q0, q1, [x13]
        ldp     q2, q3, [x13, #32]
        ldp     q4, q5, [x13, #64]
        ldp     q6, q7, [x13, #96]
        b       .Lgp_cl
.Lgp_ch:
        cmp     x16, #2
        b.eq    .Lgp_cq
        add     x13, x24, x9, lsr #1            // --kv f16: widened as read
        KV_LD8H x13
        b       .Lgp_cl
.Lgp_cq:
        add     x13, x24, x9, lsr #2            // --kv q8: the block's int8,
        add     x0, x24, x20, lsr #2            // its scale after the row's
        add     x0, x0, x9, lsr #6              // values, widened as read
        KV_LD8Q x13, x0
.Lgp_cl:
        add     x13, x23, x9
        ldp     q8, q9, [x13]
        ldp     q10, q11, [x13, #32]
        fmla    v16.4s, v8.4s, v0.4s
        fmla    v17.4s, v9.4s, v1.4s
        fmla    v18.4s, v10.4s, v2.4s
        fmla    v19.4s, v11.4s, v3.4s
        ldp     q8, q9, [x13, #64]
        ldp     q10, q11, [x13, #96]
        fmla    v20.4s, v8.4s, v4.4s
        fmla    v21.4s, v9.4s, v5.4s
        fmla    v22.4s, v10.4s, v6.4s
        fmla    v23.4s, v11.4s, v7.4s
        add     x13, x15, x9
        ldp     q8, q9, [x13]
        ldp     q10, q11, [x13, #32]
        fmla    v24.4s, v8.4s, v0.4s
        fmla    v25.4s, v9.4s, v1.4s
        fmla    v26.4s, v10.4s, v2.4s
        fmla    v27.4s, v11.4s, v3.4s
        ldp     q8, q9, [x13, #64]
        ldp     q10, q11, [x13, #96]
        fmla    v28.4s, v8.4s, v4.4s
        fmla    v29.4s, v9.4s, v5.4s
        fmla    v30.4s, v10.4s, v6.4s
        fmla    v31.4s, v11.4s, v7.4s
        add     x9, x9, #128
        cmp     x9, x20
        b.lo    .Lgp_c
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
        cmp     w9, w10
        csel    w9, w11, w9, eq
        fmov    s0, w9
        fmul    s0, s0, s12
        str     s0, [x25, x26, lsl #2]
        fadd    v24.4s, v24.4s, v26.4s
        fadd    v25.4s, v25.4s, v27.4s
        fadd    v28.4s, v28.4s, v30.4s
        fadd    v29.4s, v29.4s, v31.4s
        fadd    v24.4s, v24.4s, v28.4s
        fadd    v25.4s, v25.4s, v29.4s
        fadd    v24.4s, v24.4s, v25.4s
        faddp   v24.4s, v24.4s, v24.4s
        faddp   s0, v24.2s
        fmov    w9, s0
        cmp     w9, w10
        csel    w9, w11, w9, eq
        fmov    s0, w9
        fmul    s0, s0, s12
        str     s0, [x14, x26, lsl #2]
        add     x24, x24, x17
        add     x26, x26, #1
        b       .Lgp_t
.Lgp_soft:
        stp     x14, x15, [sp, #GA_QB]          // (GA_QB / GA_SCRB not needed below)
        ldr     x9, [sp, #GA_T0]
        add     x0, x25, x9, lsl #2
        sub     x1, x12, x9
        add     x1, x1, #1
        ldr     x2, [sp, #GA_O0]
        add     x2, x2, x20
        ldr     x10, [sp, #GA_ML]
        cmp     x10, #0
        csel    x2, xzr, x2, eq
        bl      softmax_ml_avx2
        ldr     x9, [sp, #GA_T0]
        ldr     x0, [sp, #GA_QB]
        add     x0, x0, x9, lsl #2
        ldr     x1, [sp, #GA_T1]
        sub     x1, x1, x9
        add     x1, x1, #1
        ldr     x2, [sp, #GA_O1]
        add     x2, x2, x20
        ldr     x10, [sp, #GA_ML]
        cmp     x10, #0
        csel    x2, xzr, x2, eq
        bl      softmax_ml_avx2
        ldr     x14, [sp, #GA_QB]               // scores of h + 1
        // out_h, out_{h+1} = sum_t p_t * v_t (t0..t1), 32 columns at a time
        ldp     x23, x15, [sp, #GA_O0]          // out of h, out of h + 1
        ldr     x12, [sp, #GA_T1]
        ldr     x11, [sp, #GA_VCB]
        add     x11, x11, x22
        ldr     x9, [sp, #GA_T0]
        ldr     x17, [sp, #GA_RB]               // bytes of a cached row
        ADDR    x16, g_kv_f16
        ldr     x16, [x16]                      // 1: --kv f16, 2: --kv q8
        madd    x11, x9, x17, x11               // v of t0
        mov     x10, #0                         // column byte offset
.Lgp_vc:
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
        lsr     x24, x10, x16                   // column offset in a cached row
        lsr     x13, x20, #2                    // q8: from the block's int8 to
        add     x13, x13, x10, lsr #6           // its scale, head_dim + 2 * block
        sub     x13, x13, x24                   // - the column offset
        add     x24, x11, x24
        ldr     x26, [sp, #GA_T0]
.Lgp_vt:
        cbnz    x16, .Lgp_vth
        ldp     q0, q1, [x24]
        ldp     q2, q3, [x24, #32]
        ldp     q4, q5, [x24, #64]
        ldp     q6, q7, [x24, #96]
        b       .Lgp_vtl
.Lgp_vth:
        cmp     x16, #2
        b.eq    .Lgp_vtq
        KV_LD8H x24                             // --kv f16: widened as read
        b       .Lgp_vtl
.Lgp_vtq:
        add     x0, x24, x13
        KV_LD8Q x24, x0                         // --kv q8: widened as read
.Lgp_vtl:
        ldr     s8, [x25, x26, lsl #2]
        ldr     s9, [x14, x26, lsl #2]
        fmla    v16.4s, v0.4s, v8.s[0]
        fmla    v17.4s, v1.4s, v8.s[0]
        fmla    v18.4s, v2.4s, v8.s[0]
        fmla    v19.4s, v3.4s, v8.s[0]
        fmla    v20.4s, v4.4s, v8.s[0]
        fmla    v21.4s, v5.4s, v8.s[0]
        fmla    v22.4s, v6.4s, v8.s[0]
        fmla    v23.4s, v7.4s, v8.s[0]
        fmla    v24.4s, v0.4s, v9.s[0]
        fmla    v25.4s, v1.4s, v9.s[0]
        fmla    v26.4s, v2.4s, v9.s[0]
        fmla    v27.4s, v3.4s, v9.s[0]
        fmla    v28.4s, v4.4s, v9.s[0]
        fmla    v29.4s, v5.4s, v9.s[0]
        fmla    v30.4s, v6.4s, v9.s[0]
        fmla    v31.4s, v7.4s, v9.s[0]
        add     x24, x24, x17
        add     x26, x26, #1
        cmp     x26, x12
        b.ls    .Lgp_vt
        add     x13, x23, x10
        stp     q16, q17, [x13]
        stp     q18, q19, [x13, #32]
        stp     q20, q21, [x13, #64]
        stp     q22, q23, [x13, #96]
        add     x13, x15, x10
        stp     q24, q25, [x13]
        stp     q26, q27, [x13, #32]
        stp     q28, q29, [x13, #64]
        stp     q30, q31, [x13, #96]
        add     x10, x10, #128
        cmp     x10, x20
        b.lo    .Lgp_vc
        ldr     x26, [sp, #GA_HEAD]
        GA_DONE x26
        add     x26, x26, #1
        GA_DONE x26
        // restore the buffer bases the pair path borrowed
        ldr     x9, [x19, #CTX_BUF_Q]
        adrp    x10, tfb_mode
        ldr     x10, [x10, :lo12:tfb_mode]
        cbz     x10, 8f
        mov     x9, #0                          // batch: reloaded per item anyway
8:
        str     x9, [sp, #GA_QB]
        ldr     x9, [x19, #CTX_BUF_ATT_SCR]
        str     x9, [sp, #GA_SCRB]
        add     x21, x21, #1
        b       .Lga_h
.Lga_done:
        ldp     d8, d9, [sp, #GA_D8]
        ldp     d10, d11, [sp, #(GA_D8 + 16)]
        ldp     d12, d13, [sp, #(GA_D8 + 32)]
        ldp     d14, d15, [sp, #(GA_D8 + 48)]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #GA_FRAME
        ret
        .size gqa_attn_range, . - gqa_attn_range

// ----------------------------------------------------------------------------
// void ga_block_range(x0 layer_kv_base, x1 -, x2 scale_gqa_packed, x3 i0, x4 i1)
// The attention of a prompt chunk (tfb_prefill: one KV cache, consecutive
// positions), blocked over its tokens, as x86 ga_block. gqa_attn_range
// branches here while ga_blk is set: 1 with pairs of query heads, 2 with
// single heads. Item i = (u * G + c) * gb_groups + g: pair u (heads 2u,
// 2u + 1) or head u, chunk c of ATT_CHUNK positions (G = max(ga_nchunk, 1)),
// group g of GB_ROWS tokens. For each token of the group whose position
// reaches c, the item does what that token's (u, c) item of gqa_attn_range
// does, in the same order per token, but walks the positions once for the
// whole group: each K row is read for every token's scores while it is in
// L1, and V is read in blocks of GB_VBLK rows, each token's output
// accumulators stored between blocks (a float32 store and load are exact).
// Per score, softmax and output element the operations and their order are
// those of gqa_attn_range (its pair path; one head: dot_f32_avx2,
// softmax_avx2 and saxpy_f32_avx2, the same arithmetic): the same bytes.
// GB_DONE per token and head then merges chunks as GA_DONE does.
// ----------------------------------------------------------------------------
        .equ    GB_ROWS_SHIFT, 3
        .equ    GB_ROWS, 1 << GB_ROWS_SHIFT     // tokens per item
        .equ    GB_VBLK, 32                     // V rows per block
        .equ    GB_I1,     160
        .equ    GB_MS4,    168                  // max_seq * 4
        .equ    GB_SCALE,  176                  // f32
        .equ    GB_GQA,    180                  // u32
        .equ    GB_BASE,   184                  // layer_kv_base
        .equ    GB_STRIDE, 192                  // kv_head_stride
        .equ    GB_GRP,    200                  // groups of GB_ROWS tokens
        .equ    GB_G,      208                  // max(ga_nchunk, 1)
        .equ    GB_T0,     216
        .equ    GB_C,      224
        .equ    GB_H,      232
        .equ    GB_R0,     240                  // first row reaching t0
        .equ    GB_R1,     248                  // end row
        .equ    GB_TL,     256                  // last position of the group
        .equ    GB_KS,     264                  // K of the item's KV head
        .equ    GB_VS,     272                  // V of the item's KV head
        .equ    GB_HSTR,   280                  // slot stride of a head
        .equ    GB_NCHM,   288                  // (max_seq >> ATT_CHUNK_SHIFT) + 1
        .equ    GB_VB1,    296                  // last position of the V block
        // per row of the group (index row & (GB_ROWS - 1)), 8 bytes each
        .equ    GB_PAIR,   304                  // 1: heads 2u, 2u + 1; 0: head u
        .equ    GB_RB,     312                  // bytes of a cached row
        .equ    GB_Q,      320                  // q of h (frame 16-byte aligned)
        .equ    GB_SC,     (GB_Q + 8 * GB_ROWS)     // scores of h
        .equ    GB_T1,     (GB_SC + 8 * GB_ROWS)    // last position
        .equ    GB_OA,     (GB_T1 + 8 * GB_ROWS)    // output of h
        .equ    GB_OB,     (GB_OA + 8 * GB_ROWS)    // output of h + 1
        .equ    GB_SLB,    (GB_OB + 8 * GB_ROWS)    // slots of head 0
        .equ    GB_OUTB,   (GB_SLB + 8 * GB_ROWS)   // buf_att_out
        .equ    GB_NCH,    (GB_OUTB + 8 * GB_ROWS)  // chunks of the row's sequence
        // the scores step as a register-blocked kernel (head_dim <= 256): up to
        // 4 * GB_ROWS queries (row, head), in quads; per quad their elements
        // transposed (GB_QTB: element e = the 4 queries' values, 16 bytes)
        .equ    GB_QMAX,   (2 * GB_ROWS)            // queries of an item
        .equ    GB_QS,     (GB_NCH + 8 * GB_ROWS)   // per query: its scores
        .equ    GB_QT1,    (GB_QS + 8 * GB_QMAX)    // its last position
        .equ    GB_QQ,     (GB_QT1 + 8 * GB_QMAX)   // its q
        .equ    GB_QO,     (GB_QQ + 8 * GB_QMAX)    // its output
        .equ    GB_NQUAD,  (GB_QO + 8 * GB_QMAX)
        .equ    GB_RBV,    (GB_NQUAD + 8)           // gb_v_tiled: bytes of a row of this block
        .equ    GB_SPILL,  ((GB_RBV + 8 + 15) & ~15)    // 8 vectors
        .equ    GB_PT,     (GB_SPILL + 128)         // a quad's p, transposed (GB_VBLK x 16)
        .equ    GB_QTB,    ((GB_PT + 16 * GB_VBLK + 63) & ~63)
        .equ    GB_QTMAXHD, 256                     // head_dim of the kernel, at most
        // 16-bit cached rows (head_dim <= GB_KWHD): a block of GB_VBLK K or V
        // rows widened once for all the item's quads
        .equ    GB_KWHD,   128
        .equ    GB_KW,     ((GB_QTB + (GB_QMAX / 4) * GB_QTMAXHD * 16 + 63) & ~63)
        .equ    GB_FRAME,  (GB_KW + GB_VBLK * GB_KWHD * 4)

// GB_DONE hreg: GA_DONE for head hreg of row x28 (chunks x22 > 1). hreg
// must be callee-saved. Clobbers x0-x2, x9-x15, v0-v7, v16, v17, v24-v31.
.macro  GB_DONE hreg
        add     x9, sp, #GB_SLB
        ldr     x10, [x9, x28, lsl #3]
        ldr     x11, [sp, #GB_HSTR]
        madd    x0, \hreg, x11, x10             // slots of head hreg
        add     x12, x0, x20
        add     x12, x12, #GA_LEFT
        mov     w13, #-1
        .ifdef A64_PORTABLE
.Lgbd_retry\@:
        ldaxr   w14, [x12]
        add     w15, w14, w13
        stlxr   w9, w15, [x12]
        cbnz    w9, .Lgbd_retry\@
        .else
        ldaddal w13, w14, [x12]
        .endif
        cmp     w14, #1
        b.ne    .Lgbd_skip\@
        add     x9, sp, #GB_OUTB
        ldr     x1, [x9, x28, lsl #3]
        madd    x1, \hreg, x20, x1              // out of head hreg
        mov     x2, x22
        mov     x3, \hreg
        bl      ga_merge
.Lgbd_skip\@:
.endm

        .type ga_block_range, %function
ga_block_range:
        sub     sp, sp, #(GB_FRAME & ~0xfff)
        sub     sp, sp, #(GB_FRAME & 0xfff)
        stp     x29, x30, [sp]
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
        str     x0, [sp, #GB_BASE]
        str     w2, [sp, #GB_SCALE]
        lsr     x2, x2, #32
        str     w2, [sp, #GB_GQA]
        str     x4, [sp, #GB_I1]
        mov     x21, x3                         // item
        ADDR    x19, g_ctx
        ldr     x20, [x19, #CTX_HEAD_DIM]
        lsl     x20, x20, #2                    // head_bytes
        ldr     x9, [x19, #CTX_MAX_SEQ]
        lsl     x10, x9, #2
        str     x10, [sp, #GB_MS4]
        mov     x10, x20
        KVHALF  x10, x11
        str     x10, [sp, #GB_RB]
        mul     x10, x9, x10
        str     x10, [sp, #GB_STRIDE]
        lsr     x10, x9, #ATT_CHUNK_SHIFT
        add     x10, x10, #1
        str     x10, [sp, #GB_NCHM]
        add     x11, x20, #64
        mul     x11, x10, x11
        str     x11, [sp, #GB_HSTR]
        ADDR    x9, ga_nchunk
        ldr     x9, [x9]
        cmp     x9, #1
        csinc   x9, x9, xzr, hs
        str     x9, [sp, #GB_G]
        ADDR    x9, tfb_n
        ldr     x9, [x9]
        add     x9, x9, #(GB_ROWS - 1)
        lsr     x9, x9, #GB_ROWS_SHIFT
        str     x9, [sp, #GB_GRP]
        ADDR    x9, ga_blk
        ldr     x9, [x9]
        and     x9, x9, #1
        str     x9, [sp, #GB_PAIR]

.Lgb_item:
        ldr     x9, [sp, #GB_I1]
        cmp     x21, x9
        b.hs    .Lgb_done
        // i = (u * G + c) * groups + g
        ldr     x10, [sp, #GB_GRP]
        udiv    x11, x21, x10                   // u * G + c
        msub    x12, x11, x10, x21              // g
        ldr     x10, [sp, #GB_G]
        udiv    x13, x11, x10                   // u
        msub    x14, x13, x10, x11              // c
        str     x14, [sp, #GB_C]
        lsl     x14, x14, #ATT_CHUNK_SHIFT
        str     x14, [sp, #GB_T0]
        ldr     x9, [sp, #GB_PAIR]
        lsl     x13, x13, x9
        str     x13, [sp, #GB_H]                // h = 2u, or u
        // rows [g * GB_ROWS, min(g * GB_ROWS + GB_ROWS, tfb_n)); the first
        // whose position reaches t0 (positions ascend)
        lsl     x15, x12, #GB_ROWS_SHIFT
        add     x10, x15, #GB_ROWS
        ADDR    x9, tfb_n
        ldr     x9, [x9]
        cmp     x10, x9
        csel    x10, x10, x9, ls
        str     x10, [sp, #GB_R1]
        ADDR    x9, tfb_pos
        ldr     x9, [x9]
1:
        cmp     x15, x10
        b.hs    .Lgb_next                       // no token of the group reaches t0
        ldr     x11, [x9, x15, lsl #3]
        cmp     x11, x14
        b.hs    2f
        add     x15, x15, #1
        b       1b
2:
        str     x15, [sp, #GB_R0]
        // per row: q of h, scores of h, last position, outputs, chunk slots
        mov     x27, x15
3:
        ldr     x9, [sp, #GB_R1]
        cmp     x27, x9
        b.hs    4f
        and     x28, x27, #(GB_ROWS - 1)
        ADDR    x12, tfb_slots
        mov     x13, #TFB_SZ
        madd    x12, x27, x13, x12              // the row's sequence
        ldr     x13, [sp, #GB_H]
        ldr     x10, [x12, #(CTX_BUF_Q - TFB_LO)]
        madd    x10, x13, x20, x10
        add     x11, sp, #GB_Q
        str     x10, [x11, x28, lsl #3]
        ldr     x10, [x12, #(CTX_BUF_ATT_SCR - TFB_LO)]
        ldr     x14, [sp, #GB_MS4]
        madd    x15, x13, x14, x10              // scr + h * max_seq * 4
        add     x11, sp, #GB_SC
        str     x15, [x11, x28, lsl #3]
        ldr     x11, [x19, #CTX_N_HEADS]
        madd    x15, x11, x14, x10              // scr + n_heads * max_seq * 4
        add     x11, sp, #GB_SLB
        str     x15, [x11, x28, lsl #3]
        ldr     x10, [x12, #(CTX_BUF_ATT_OUT - TFB_LO)]
        add     x11, sp, #GB_OUTB
        str     x10, [x11, x28, lsl #3]
        ADDR    x9, tfb_pos
        ldr     x9, [x9]
        ldr     x9, [x9, x27, lsl #3]           // the row's position
        lsr     x11, x9, #ATT_CHUNK_SHIFT
        add     x11, x11, #1                    // its chunks
        add     x14, sp, #GB_NCH
        str     x11, [x14, x28, lsl #3]
        ldr     x14, [sp, #GB_T0]
        add     x14, x14, #(ATT_CHUNK - 1)
        cmp     x14, x9
        csel    x14, x14, x9, ls
        add     x9, sp, #GB_T1
        str     x14, [x9, x28, lsl #3]          // min(t0 + ATT_CHUNK - 1, pos)
        cmp     x11, #1
        b.ne    5f
        madd    x14, x13, x20, x10              // one chunk: buf_att_out + h * hb
        add     x15, x14, x20
        b       6f
5:
        ldr     x14, [sp, #GB_NCHM]             // (h * nch_max + c) * (hb + 64)
        ldr     x9, [sp, #GB_C]
        madd    x14, x13, x14, x9
        add     x9, x20, #64
        madd    x14, x14, x9, x15               // + slots of head 0
        ldr     x9, [sp, #GB_HSTR]
        add     x15, x14, x9
6:
        add     x9, sp, #GB_OA
        str     x14, [x9, x28, lsl #3]
        add     x9, sp, #GB_OB
        str     x15, [x9, x28, lsl #3]
        add     x27, x27, #1
        b       3b
4:
        ldr     x9, [sp, #GB_R1]
        sub     x9, x9, #1
        and     x9, x9, #(GB_ROWS - 1)
        add     x10, sp, #GB_T1
        ldr     x9, [x10, x9, lsl #3]
        str     x9, [sp, #GB_TL]
        // kv_h = h / gqa_ratio (32-bit, as gqa_attn_range)
        ldr     w9, [sp, #GB_GQA]
        ldr     x10, [sp, #GB_H]
        udiv    w9, w10, w9
        ldr     x10, [sp, #GB_STRIDE]
        ldr     x11, [sp, #GB_BASE]
        madd    x9, x9, x10, x11
        ADDR    x12, tfb_slots
        ldr     x10, [x12, #(CTX_BUF_K_CACHE - TFB_LO)]
        add     x10, x10, x9
        str     x10, [sp, #GB_KS]
        ldr     x10, [x12, #(CTX_BUF_V_CACHE - TFB_LO)]
        add     x10, x10, x9
        str     x10, [sp, #GB_VS]

        cmp     x20, #(GB_QTMAXHD * 4)
        b.hi    .Lgb_sold                       // head_dim > 256: one score at a time
        bl      gb_scores_tiled
        b       .Lgb_sdone
.Lgb_sold:
        // Scores: per position, every row that reaches it (pair path order)
        ldr     s12, [sp, #GB_SCALE]
        movz    w10, #0x7FC0, lsl #16
        movz    w11, #0xFFC0, lsl #16
        ldr     x26, [sp, #GB_T0]
.Lgb_st:
        ldr     x9, [sp, #GB_TL]
        cmp     x26, x9
        b.hi    .Lgb_sdone
        ldr     x24, [sp, #GB_KS]
        madd    x24, x26, x20, x24              // K row of t
        ldr     x27, [sp, #GB_R0]
.Lgb_sr:
        ldr     x9, [sp, #GB_R1]
        cmp     x27, x9
        b.hs    .Lgb_snext
        and     x28, x27, #(GB_ROWS - 1)
        add     x9, sp, #GB_T1
        ldr     x9, [x9, x28, lsl #3]
        cmp     x26, x9
        b.hi    .Lgb_srnext
        add     x9, sp, #GB_Q
        ldr     x23, [x9, x28, lsl #3]          // q of h
        add     x15, x23, x20                   // q of h + 1
        add     x9, sp, #GB_SC
        ldr     x25, [x9, x28, lsl #3]          // scores of h
        ldr     x14, [sp, #GB_MS4]
        add     x14, x25, x14                   // scores of h + 1
        ldr     x9, [sp, #GB_PAIR]
        cbz     x9, .Lgb_s1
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
        mov     x9, #0
.Lgb_c:
        add     x13, x24, x9
        ldp     q0, q1, [x13]
        ldp     q2, q3, [x13, #32]
        ldp     q4, q5, [x13, #64]
        ldp     q6, q7, [x13, #96]
        add     x13, x23, x9
        ldp     q8, q9, [x13]
        ldp     q10, q11, [x13, #32]
        fmla    v16.4s, v8.4s, v0.4s
        fmla    v17.4s, v9.4s, v1.4s
        fmla    v18.4s, v10.4s, v2.4s
        fmla    v19.4s, v11.4s, v3.4s
        ldp     q8, q9, [x13, #64]
        ldp     q10, q11, [x13, #96]
        fmla    v20.4s, v8.4s, v4.4s
        fmla    v21.4s, v9.4s, v5.4s
        fmla    v22.4s, v10.4s, v6.4s
        fmla    v23.4s, v11.4s, v7.4s
        add     x13, x15, x9
        ldp     q8, q9, [x13]
        ldp     q10, q11, [x13, #32]
        fmla    v24.4s, v8.4s, v0.4s
        fmla    v25.4s, v9.4s, v1.4s
        fmla    v26.4s, v10.4s, v2.4s
        fmla    v27.4s, v11.4s, v3.4s
        ldp     q8, q9, [x13, #64]
        ldp     q10, q11, [x13, #96]
        fmla    v28.4s, v8.4s, v4.4s
        fmla    v29.4s, v9.4s, v5.4s
        fmla    v30.4s, v10.4s, v6.4s
        fmla    v31.4s, v11.4s, v7.4s
        add     x9, x9, #128
        cmp     x9, x20
        b.lo    .Lgb_c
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
        cmp     w9, w10
        csel    w9, w11, w9, eq
        fmov    s0, w9
        fmul    s0, s0, s12
        str     s0, [x25, x26, lsl #2]
        fadd    v24.4s, v24.4s, v26.4s
        fadd    v25.4s, v25.4s, v27.4s
        fadd    v28.4s, v28.4s, v30.4s
        fadd    v29.4s, v29.4s, v31.4s
        fadd    v24.4s, v24.4s, v28.4s
        fadd    v25.4s, v25.4s, v29.4s
        fadd    v24.4s, v24.4s, v25.4s
        faddp   v24.4s, v24.4s, v24.4s
        faddp   s0, v24.2s
        fmov    w9, s0
        cmp     w9, w10
        csel    w9, w11, w9, eq
        fmov    s0, w9
        fmul    s0, s0, s12
        str     s0, [x14, x26, lsl #2]
        b       .Lgb_srnext
.Lgb_s1:                                        // one head: dot_f32_avx2
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        mov     x9, #0
.Lgb_c1:
        add     x13, x23, x9
        ldp     q0, q1, [x13]
        ldp     q2, q3, [x13, #32]
        ldp     q4, q5, [x13, #64]
        ldp     q6, q7, [x13, #96]
        add     x13, x24, x9
        ldp     q24, q25, [x13]
        ldp     q26, q27, [x13, #32]
        ldp     q28, q29, [x13, #64]
        ldp     q30, q31, [x13, #96]
        fmla    v16.4s, v0.4s, v24.4s
        fmla    v17.4s, v1.4s, v25.4s
        fmla    v18.4s, v2.4s, v26.4s
        fmla    v19.4s, v3.4s, v27.4s
        fmla    v20.4s, v4.4s, v28.4s
        fmla    v21.4s, v5.4s, v29.4s
        fmla    v22.4s, v6.4s, v30.4s
        fmla    v23.4s, v7.4s, v31.4s
        add     x9, x9, #128
        cmp     x9, x20
        b.lo    .Lgb_c1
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
        cmp     w9, w10
        csel    w9, w11, w9, eq
        fmov    s0, w9
        fmul    s0, s0, s12
        str     s0, [x25, x26, lsl #2]
.Lgb_srnext:
        add     x27, x27, #1
        b       .Lgb_sr
.Lgb_snext:
        add     x26, x26, #1
        b       .Lgb_st
.Lgb_sdone:

        // Softmax of each row's two heads over [t0, t1]
        ldr     x27, [sp, #GB_R0]
.Lgb_sm:
        ldr     x9, [sp, #GB_R1]
        cmp     x27, x9
        b.hs    .Lgb_smdone
        and     x28, x27, #(GB_ROWS - 1)
        add     x9, sp, #GB_NCH
        ldr     x22, [x9, x28, lsl #3]
        add     x9, sp, #GB_SC
        ldr     x25, [x9, x28, lsl #3]
        add     x9, sp, #GB_T1
        ldr     x26, [x9, x28, lsl #3]
        ldr     x9, [sp, #GB_T0]
        add     x0, x25, x9, lsl #2
        sub     x1, x26, x9
        add     x1, x1, #1
        add     x10, sp, #GB_OA
        ldr     x2, [x10, x28, lsl #3]
        add     x2, x2, x20
        cmp     x22, #1
        csel    x2, xzr, x2, eq
        bl      softmax_ml_avx2
        ldr     x9, [sp, #GB_PAIR]
        cbz     x9, 9f
        ldr     x9, [sp, #GB_MS4]
        add     x25, x25, x9                    // scores of h + 1
        ldr     x9, [sp, #GB_T0]
        add     x0, x25, x9, lsl #2
        sub     x1, x26, x9
        add     x1, x1, #1
        add     x10, sp, #GB_OB
        ldr     x2, [x10, x28, lsl #3]
        add     x2, x2, x20
        cmp     x22, #1
        csel    x2, xzr, x2, eq
        bl      softmax_ml_avx2
9:
        add     x27, x27, #1
        b       .Lgb_sm
.Lgb_smdone:

        cmp     x20, #(GB_QTMAXHD * 4)
        b.hi    .Lgb_vold                       // head_dim > 256: one row at a time
        bl      gb_v_tiled
        b       .Lgb_vdone
.Lgb_vold:
        // out_h, out_{h+1} = sum_t p_t * v_t, 32 columns at a time, t ascending:
        // V in blocks of GB_VBLK rows, each row's accumulators kept in its
        // outputs between blocks
        ldr     x26, [sp, #GB_T0]               // block start
.Lgb_vb:
        ldr     x9, [sp, #GB_TL]
        cmp     x26, x9
        b.hi    .Lgb_vdone
        add     x10, x26, #(GB_VBLK - 1)
        cmp     x10, x9
        csel    x10, x10, x9, ls
        str     x10, [sp, #GB_VB1]
        mov     x22, #0                         // column byte offset
.Lgb_vc:
        ldr     x27, [sp, #GB_R0]
.Lgb_vr:
        ldr     x9, [sp, #GB_R1]
        cmp     x27, x9
        b.hs    .Lgb_vcnext
        and     x28, x27, #(GB_ROWS - 1)
        add     x9, sp, #GB_T1
        ldr     x12, [x9, x28, lsl #3]
        cmp     x12, x26
        b.lo    .Lgb_vrnext                     // the row ends before the block
        ldr     x9, [sp, #GB_VB1]
        cmp     x12, x9
        csel    x12, x12, x9, lo                // last t of the row in the block
        add     x9, sp, #GB_SC
        ldr     x25, [x9, x28, lsl #3]
        ldr     x14, [sp, #GB_MS4]
        add     x14, x25, x14
        add     x9, sp, #GB_OA
        ldr     x23, [x9, x28, lsl #3]
        add     x23, x23, x22
        add     x9, sp, #GB_OB
        ldr     x15, [x9, x28, lsl #3]
        add     x15, x15, x22
        ldr     x9, [sp, #GB_PAIR]
        cbz     x9, .Lgb_v1
        ldr     x9, [sp, #GB_T0]
        cmp     x26, x9
        b.ne    7f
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
        b       8f
7:
        ldp     q16, q17, [x23]
        ldp     q18, q19, [x23, #32]
        ldp     q20, q21, [x23, #64]
        ldp     q22, q23, [x23, #96]
        ldp     q24, q25, [x15]
        ldp     q26, q27, [x15, #32]
        ldp     q28, q29, [x15, #64]
        ldp     q30, q31, [x15, #96]
8:
        ldr     x24, [sp, #GB_VS]
        madd    x24, x26, x20, x24
        add     x24, x24, x22                   // V of the block's first row, this column
        mov     x13, x26
.Lgb_vt:
        ldp     q0, q1, [x24]
        ldp     q2, q3, [x24, #32]
        ldp     q4, q5, [x24, #64]
        ldp     q6, q7, [x24, #96]
        ldr     s8, [x25, x13, lsl #2]
        ldr     s9, [x14, x13, lsl #2]
        fmla    v16.4s, v0.4s, v8.s[0]
        fmla    v17.4s, v1.4s, v8.s[0]
        fmla    v18.4s, v2.4s, v8.s[0]
        fmla    v19.4s, v3.4s, v8.s[0]
        fmla    v20.4s, v4.4s, v8.s[0]
        fmla    v21.4s, v5.4s, v8.s[0]
        fmla    v22.4s, v6.4s, v8.s[0]
        fmla    v23.4s, v7.4s, v8.s[0]
        fmla    v24.4s, v0.4s, v9.s[0]
        fmla    v25.4s, v1.4s, v9.s[0]
        fmla    v26.4s, v2.4s, v9.s[0]
        fmla    v27.4s, v3.4s, v9.s[0]
        fmla    v28.4s, v4.4s, v9.s[0]
        fmla    v29.4s, v5.4s, v9.s[0]
        fmla    v30.4s, v6.4s, v9.s[0]
        fmla    v31.4s, v7.4s, v9.s[0]
        add     x24, x24, x20
        add     x13, x13, #1
        cmp     x13, x12
        b.ls    .Lgb_vt
        stp     q16, q17, [x23]
        stp     q18, q19, [x23, #32]
        stp     q20, q21, [x23, #64]
        stp     q22, q23, [x23, #96]
        stp     q24, q25, [x15]
        stp     q26, q27, [x15, #32]
        stp     q28, q29, [x15, #64]
        stp     q30, q31, [x15, #96]
        b       .Lgb_vrnext
.Lgb_v1:                                        // one head: saxpy_f32_avx2 per t
        ldr     x9, [sp, #GB_T0]
        cmp     x26, x9
        b.ne    7f
        movi    v1.2d, #0
        movi    v2.2d, #0
        movi    v3.2d, #0
        movi    v4.2d, #0
        movi    v5.2d, #0
        movi    v6.2d, #0
        movi    v7.2d, #0
        movi    v16.2d, #0
        b       8f
7:
        ldp     q1, q2, [x23]
        ldp     q3, q4, [x23, #32]
        ldp     q5, q6, [x23, #64]
        ldp     q7, q16, [x23, #96]
8:
        ldr     x24, [sp, #GB_VS]
        madd    x24, x26, x20, x24
        add     x24, x24, x22
        mov     x13, x26
.Lgb_vt1:
        ldp     q24, q25, [x24]
        ldp     q26, q27, [x24, #32]
        ldp     q28, q29, [x24, #64]
        ldp     q30, q31, [x24, #96]
        ldr     s0, [x25, x13, lsl #2]
        fmla    v1.4s, v24.4s, v0.s[0]
        fmla    v2.4s, v25.4s, v0.s[0]
        fmla    v3.4s, v26.4s, v0.s[0]
        fmla    v4.4s, v27.4s, v0.s[0]
        fmla    v5.4s, v28.4s, v0.s[0]
        fmla    v6.4s, v29.4s, v0.s[0]
        fmla    v7.4s, v30.4s, v0.s[0]
        fmla    v16.4s, v31.4s, v0.s[0]
        add     x24, x24, x20
        add     x13, x13, #1
        cmp     x13, x12
        b.ls    .Lgb_vt1
        stp     q1, q2, [x23]
        stp     q3, q4, [x23, #32]
        stp     q5, q6, [x23, #64]
        stp     q7, q16, [x23, #96]
.Lgb_vrnext:
        add     x27, x27, #1
        b       .Lgb_vr
.Lgb_vcnext:
        add     x22, x22, #128
        cmp     x22, x20
        b.lo    .Lgb_vc
        ldr     x26, [sp, #GB_VB1]
        add     x26, x26, #1
        b       .Lgb_vb
.Lgb_vdone:

        // each row's two heads: merge when this was their last chunk
        ldr     x27, [sp, #GB_R0]
.Lgb_dn:
        ldr     x9, [sp, #GB_R1]
        cmp     x27, x9
        b.hs    .Lgb_next
        and     x28, x27, #(GB_ROWS - 1)
        add     x9, sp, #GB_NCH
        ldr     x22, [x9, x28, lsl #3]
        cmp     x22, #1
        b.eq    .Lgb_dnnext
        ldr     x26, [sp, #GB_H]
        GB_DONE x26
        ldr     x9, [sp, #GB_PAIR]
        cbz     x9, .Lgb_dnnext
        add     x26, x26, #1
        GB_DONE x26
.Lgb_dnnext:
        add     x27, x27, #1
        b       .Lgb_dn
.Lgb_next:
        add     x21, x21, #1
        b       .Lgb_item
.Lgb_done:
        ldp     d8, d9, [sp, #96]
        ldp     d10, d11, [sp, #112]
        ldp     d12, d13, [sp, #128]
        ldp     d14, d15, [sp, #144]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp]
        add     sp, sp, #(GB_FRAME & ~0xfff)
        add     sp, sp, #(GB_FRAME & 0xfff)
        ret
        .size ga_block_range, . - ga_block_range

// GBQB b, x0..x3 (key t), y0..y3 (key t + 1): lane block b (elements
// 32i + 4b + m, m = 0..3) of the scores of the quad (x23: its transposed q)
// against K rows x25 and x14: accumulator m of each key over i = 0, 1, ...,
// fused multiply-adds from +0 in i order, as lane 4b + m of the 8
// accumulators of dot_f32_avx2 and of the pair path. x27 = head_dim / 32.
// Clobbers x9-x12, v0-v5.
.macro  GBQB b, x0, x1, x2, x3, y0, y1, y2, y3, h=0
        movi    \x0\().2d, #0
        movi    \x1\().2d, #0
        movi    \x2\().2d, #0
        movi    \x3\().2d, #0
        movi    \y0\().2d, #0
        movi    \y1\().2d, #0
        movi    \y2\().2d, #0
        movi    \y3\().2d, #0
        add     x9, x23, #(64 * \b)
        add     x10, x25, #((16 >> \h) * \b)
        add     x11, x14, #((16 >> \h) * \b)
        mov     x12, x27
.Lgbqb\@:
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x9]
.if \h
        ldr     d4, [x10]
        ldr     d5, [x11]
        fcvtl   v4.4s, v4.4h
        fcvtl   v5.4s, v5.4h
.else
        ldr     q4, [x10]
        ldr     q5, [x11]
.endif
        fmla    \x0\().4s, v0.4s, v4.s[0]
        fmla    \y0\().4s, v0.4s, v5.s[0]
        fmla    \x1\().4s, v1.4s, v4.s[1]
        fmla    \y1\().4s, v1.4s, v5.s[1]
        fmla    \x2\().4s, v2.4s, v4.s[2]
        fmla    \y2\().4s, v2.4s, v5.s[2]
        fmla    \x3\().4s, v3.4s, v4.s[3]
        fmla    \y3\().4s, v3.4s, v5.s[3]
        add     x9, x9, #512
        add     x10, x10, #(128 >> \h)
        add     x11, x11, #(128 >> \h)
        subs    x12, x12, #1
        b.ne    .Lgbqb\@
.endm

// GBQST m: lane m of the quad's scores of keys t (v8) and t + 1 (v12) into
// query 4Q + m's scores, where t (x26) and t + 1 reach its last position
// (and t + 1 <= x24). x15 = its last positions, x16 = its scores.
.macro  GBQST m
        ldr     x9, [x15, #(8 * \m)]
        ldr     x10, [x16, #(8 * \m)]
        add     x10, x10, x26, lsl #2
        cmp     x26, x9
        b.hi    .Lgbqs\@
        st1     {v8.s}[\m], [x10]
        add     x11, x26, #1
        cmp     x11, x9
        b.hi    .Lgbqs\@
        cmp     x11, x24
        b.hi    .Lgbqs\@
        add     x10, x10, #4
        st1     {v12.s}[\m], [x10]
.Lgbqs\@:
.endm

// GBT_QLOOP h, blk: gb_scores_tiled's quads (h: 16-bit cached rows, widened
// exactly before the same multiply-adds). x13 = bytes of a cached row.
// blk: only keys x0..x1 (a block of rows widened into GB_KW), then on to
// .Lgbt_bn.
.macro  GBT_QLOOP h, blk=0
.Lgbt_q\h\blk:
        ldr     x9, [x8, #GB_NQUAD]
        cmp     x22, x9
.if \blk
        b.hs    .Lgbt_bn
.else
        b.hs    .Lgbt_done
.endif
        add     x23, x8, #GB_QTB
        mul     x10, x22, x20
        add     x23, x23, x10, lsl #2           // Qt of the quad
        add     x15, x8, #GB_QT1
        add     x15, x15, x22, lsl #5           // its last positions
        add     x16, x8, #GB_QS
        add     x16, x16, x22, lsl #5           // its scores
        ldr     x24, [x15, #24]                 // the quad's last position (lane 3)
.if \blk
        cmp     x24, x1
        csel    x24, x24, x1, ls                // ... within the block
        mov     x26, x0
.else
        ldr     x26, [x8, #GB_T0]
.endif
.Lgbt_t\h\blk:
        cmp     x26, x24
        b.hi    .Lgbt_qn\h\blk
        madd    x25, x26, x13, x28              // K row of t
        add     x14, x25, x13                   // of t + 1, or t again past x24
        cmp     x26, x24
        csel    x14, x14, x25, lo
        // blocks 0, 2 -> a (v8-v15: key t in v8-v11, t + 1 in v12-v15)
        GBQB    0, v16, v17, v18, v19, v20, v21, v22, v23, \h
        GBQB    2, v24, v25, v26, v27, v28, v29, v30, v31, \h
        fadd    v8.4s, v16.4s, v24.4s
        fadd    v9.4s, v17.4s, v25.4s
        fadd    v10.4s, v18.4s, v26.4s
        fadd    v11.4s, v19.4s, v27.4s
        fadd    v12.4s, v20.4s, v28.4s
        fadd    v13.4s, v21.4s, v29.4s
        fadd    v14.4s, v22.4s, v30.4s
        fadd    v15.4s, v23.4s, v31.4s
        // blocks 4, 6 -> c; e = a + c
        GBQB    4, v16, v17, v18, v19, v20, v21, v22, v23, \h
        GBQB    6, v24, v25, v26, v27, v28, v29, v30, v31, \h
        fadd    v16.4s, v16.4s, v24.4s
        fadd    v17.4s, v17.4s, v25.4s
        fadd    v18.4s, v18.4s, v26.4s
        fadd    v19.4s, v19.4s, v27.4s
        fadd    v20.4s, v20.4s, v28.4s
        fadd    v21.4s, v21.4s, v29.4s
        fadd    v22.4s, v22.4s, v30.4s
        fadd    v23.4s, v23.4s, v31.4s
        fadd    v8.4s, v8.4s, v16.4s
        fadd    v9.4s, v9.4s, v17.4s
        fadd    v10.4s, v10.4s, v18.4s
        fadd    v11.4s, v11.4s, v19.4s
        fadd    v12.4s, v12.4s, v20.4s
        fadd    v13.4s, v13.4s, v21.4s
        fadd    v14.4s, v14.4s, v22.4s
        fadd    v15.4s, v15.4s, v23.4s
        // blocks 1, 3 -> b (kept in GB_SPILL)
        GBQB    1, v16, v17, v18, v19, v20, v21, v22, v23, \h
        GBQB    3, v24, v25, v26, v27, v28, v29, v30, v31, \h
        fadd    v16.4s, v16.4s, v24.4s
        fadd    v17.4s, v17.4s, v25.4s
        fadd    v18.4s, v18.4s, v26.4s
        fadd    v19.4s, v19.4s, v27.4s
        fadd    v20.4s, v20.4s, v28.4s
        fadd    v21.4s, v21.4s, v29.4s
        fadd    v22.4s, v22.4s, v30.4s
        fadd    v23.4s, v23.4s, v31.4s
        add     x9, x8, #GB_SPILL
        st1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x9], #64
        st1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x9]
        // blocks 5, 7 -> d; f = b + d; g = e + f
        GBQB    5, v16, v17, v18, v19, v20, v21, v22, v23, \h
        GBQB    7, v24, v25, v26, v27, v28, v29, v30, v31, \h
        fadd    v16.4s, v16.4s, v24.4s
        fadd    v17.4s, v17.4s, v25.4s
        fadd    v18.4s, v18.4s, v26.4s
        fadd    v19.4s, v19.4s, v27.4s
        fadd    v20.4s, v20.4s, v28.4s
        fadd    v21.4s, v21.4s, v29.4s
        fadd    v22.4s, v22.4s, v30.4s
        fadd    v23.4s, v23.4s, v31.4s
        add     x9, x8, #GB_SPILL
        ld1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x9], #64
        ld1     {v28.4s, v29.4s, v30.4s, v31.4s}, [x9]
        fadd    v24.4s, v24.4s, v16.4s
        fadd    v25.4s, v25.4s, v17.4s
        fadd    v26.4s, v26.4s, v18.4s
        fadd    v27.4s, v27.4s, v19.4s
        fadd    v28.4s, v28.4s, v20.4s
        fadd    v29.4s, v29.4s, v21.4s
        fadd    v30.4s, v30.4s, v22.4s
        fadd    v31.4s, v31.4s, v23.4s
        fadd    v8.4s, v8.4s, v24.4s
        fadd    v9.4s, v9.4s, v25.4s
        fadd    v10.4s, v10.4s, v26.4s
        fadd    v11.4s, v11.4s, v27.4s
        fadd    v12.4s, v12.4s, v28.4s
        fadd    v13.4s, v13.4s, v29.4s
        fadd    v14.4s, v14.4s, v30.4s
        fadd    v15.4s, v15.4s, v31.4s
        // (g0 + g1) + (g2 + g3), as the two faddp
        fadd    v8.4s, v8.4s, v9.4s
        fadd    v10.4s, v10.4s, v11.4s
        fadd    v8.4s, v8.4s, v10.4s
        fadd    v12.4s, v12.4s, v13.4s
        fadd    v14.4s, v14.4s, v15.4s
        fadd    v12.4s, v12.4s, v14.4s
        // default NaN -> x86 default NaN, then * att_scale
        movz    w9, #0x7FC0, lsl #16
        dup     v6.4s, w9
        movz    w9, #0xFFC0, lsl #16
        dup     v7.4s, w9
        cmeq    v5.4s, v8.4s, v6.4s
        bit     v8.16b, v7.16b, v5.16b
        cmeq    v5.4s, v12.4s, v6.4s
        bit     v12.16b, v7.16b, v5.16b
        ldr     s4, [x8, #GB_SCALE]
        fmul    v8.4s, v8.4s, v4.s[0]
        fmul    v12.4s, v12.4s, v4.s[0]
        GBQST   0
        GBQST   1
        GBQST   2
        GBQST   3
        add     x26, x26, #2
        b       .Lgbt_t\h\blk
.Lgbt_qn\h\blk:
        add     x22, x22, #1
        b       .Lgbt_q\h\blk
.endm

// GB_WIDEN src, dst, bytes: the 16-bit floats of bytes (> 0, a multiple of
// 32) at src widened exactly to float32 at dst. Advances src and dst;
// clobbers bytes, v0-v3, v6, v7.
.macro  GB_WIDEN src, dst, bytes
.Lgbw\@:
        ldp     q6, q7, [\src], #32
        fcvtl   v0.4s, v6.4h
        fcvtl2  v1.4s, v6.8h
        fcvtl   v2.4s, v7.4h
        fcvtl2  v3.4s, v7.8h
        st1     {v0.4s, v1.4s, v2.4s, v3.4s}, [\dst], #64
        subs    \bytes, \bytes, #32
        b.ne    .Lgbw\@
.endm

// GB_WIDENQ src, dst, rows, ta, tb: rows (> 0) 8-bit cached rows at src
// (--kv q8: head_dim int8, then a 16-bit scale per block of 32) widened
// exactly to float32 rows of head_bytes (x20) at dst, as KV_LD8Q. Advances
// src and dst; clobbers rows, ta, tb, v0-v4, v6, v7.
.macro  GB_WIDENQ src, dst, rows, ta, tb
.Lgwqr\@:
        add     \ta, \src, x20, lsr #2          // the row's scales
        mov     \tb, #0
.Lgwqb\@:
        ldr     h4, [\ta], #2
        fcvt    s4, h4
        ldp     q6, q7, [\src], #32
        sxtl    v2.8h, v6.8b
        sxtl2   v3.8h, v6.16b
        sxtl    v0.4s, v2.4h
        sxtl2   v1.4s, v2.8h
        sxtl    v2.4s, v3.4h
        sxtl2   v3.4s, v3.8h
        scvtf   v0.4s, v0.4s
        scvtf   v1.4s, v1.4s
        scvtf   v2.4s, v2.4s
        scvtf   v3.4s, v3.4s
        fmul    v0.4s, v0.4s, v4.s[0]
        fmul    v1.4s, v1.4s, v4.s[0]
        fmul    v2.4s, v2.4s, v4.s[0]
        fmul    v3.4s, v3.4s, v4.s[0]
        st1     {v0.4s, v1.4s, v2.4s, v3.4s}, [\dst], #64
        sxtl    v2.8h, v7.8b
        sxtl2   v3.8h, v7.16b
        sxtl    v0.4s, v2.4h
        sxtl2   v1.4s, v2.8h
        sxtl    v2.4s, v3.4h
        sxtl2   v3.4s, v3.8h
        scvtf   v0.4s, v0.4s
        scvtf   v1.4s, v1.4s
        scvtf   v2.4s, v2.4s
        scvtf   v3.4s, v3.4s
        fmul    v0.4s, v0.4s, v4.s[0]
        fmul    v1.4s, v1.4s, v4.s[0]
        fmul    v2.4s, v2.4s, v4.s[0]
        fmul    v3.4s, v3.4s, v4.s[0]
        st1     {v0.4s, v1.4s, v2.4s, v3.4s}, [\dst], #64
        add     \tb, \tb, #32
        cmp     \tb, x20, lsr #2
        b.lo    .Lgwqb\@
        mov     \src, \ta                       // the next row
        subs    \rows, \rows, #1
        b.ne    .Lgwqr\@
.endm

// ----------------------------------------------------------------------------
// gb_scores_tiled: the scores step of a ga_block_range item, register-blocked
// like a GEMM micro-kernel: 4 queries (a quad) x 2 cached K rows per pass,
// each K load serving the 4 queries and each load of 4 transposed query
// elements serving both keys. Per score the multiply-adds, the additions of
// the 8 accumulators, NaN, scale and their order are those of the pair path
// (and of dot_f32_avx2): accumulator lane 4b + m is accumulator m of lane
// block b here, the adds are the same adds lane by lane. Called with the
// item's frame at sp + 16 (x29), x19 = g_ctx, x20 = head_bytes (<= 1024).
// Keeps x19-x21 and the frame; clobbers x0-x17, x22-x28, v0-v31 (d8-d15 are
// saved by ga_block_range).
// ----------------------------------------------------------------------------
        .type gb_scores_tiled, %function
gb_scores_tiled:
        stp     x29, x30, [sp, #-16]!
        add     x8, sp, #16                     // the item's frame
        // queries: per row of the group from R0, (row, h) and with pairs
        // (row, h + 1); q, scores, last position, output
        ldr     x0, [x8, #GB_PAIR]
        ldr     x1, [x8, #GB_R0]
        ldr     x2, [x8, #GB_R1]
        ldr     x3, [x8, #GB_MS4]
        mov     x4, #0                          // queries
1:
        cmp     x1, x2
        b.hs    3f
        and     x5, x1, #(GB_ROWS - 1)
        add     x9, x8, #GB_Q
        ldr     x6, [x9, x5, lsl #3]            // q of h
        add     x9, x8, #GB_SC
        ldr     x7, [x9, x5, lsl #3]            // scores of h
        add     x9, x8, #GB_T1
        ldr     x10, [x9, x5, lsl #3]
        add     x11, x8, #GB_QQ
        str     x6, [x11, x4, lsl #3]
        add     x11, x8, #GB_QS
        str     x7, [x11, x4, lsl #3]
        add     x11, x8, #GB_QT1
        str     x10, [x11, x4, lsl #3]
        add     x9, x8, #GB_OA
        ldr     x12, [x9, x5, lsl #3]
        add     x11, x8, #GB_QO
        str     x12, [x11, x4, lsl #3]
        add     x4, x4, #1
        cbz     x0, 2f
        add     x6, x6, x20                     // q of h + 1
        add     x7, x7, x3                      // scores of h + 1
        add     x11, x8, #GB_QQ
        str     x6, [x11, x4, lsl #3]
        add     x11, x8, #GB_QS
        str     x7, [x11, x4, lsl #3]
        add     x11, x8, #GB_QT1
        str     x10, [x11, x4, lsl #3]
        add     x9, x8, #GB_OB
        ldr     x12, [x9, x5, lsl #3]
        add     x11, x8, #GB_QO
        str     x12, [x11, x4, lsl #3]
        add     x4, x4, #1
2:
        add     x1, x1, #1
        b       1b
3:
        // pad to whole quads with copies of the last query (the same value is
        // stored twice)
        sub     x5, x4, #1
4:
        tst     x4, #3
        b.eq    5f
        add     x11, x8, #GB_QQ
        ldr     x6, [x11, x5, lsl #3]
        str     x6, [x11, x4, lsl #3]
        add     x11, x8, #GB_QS
        ldr     x6, [x11, x5, lsl #3]
        str     x6, [x11, x4, lsl #3]
        add     x11, x8, #GB_QT1
        ldr     x6, [x11, x5, lsl #3]
        str     x6, [x11, x4, lsl #3]
        add     x11, x8, #GB_QO
        ldr     x6, [x11, x5, lsl #3]
        str     x6, [x11, x4, lsl #3]
        add     x4, x4, #1
        b       4b
5:
        lsr     x4, x4, #2
        str     x4, [x8, #GB_NQUAD]
        // transpose each quad's q: element e of the 4 queries at e * 16
        lsr     x27, x20, #7                    // head_dim / 32
        mov     x22, #0
6:
        ldr     x9, [x8, #GB_NQUAD]
        cmp     x22, x9
        b.hs    8f
        add     x11, x8, #GB_QQ
        add     x11, x11, x22, lsl #5
        ldp     x0, x1, [x11]
        ldp     x2, x3, [x11, #16]
        add     x9, x8, #GB_QTB
        mul     x10, x22, x20
        add     x9, x9, x10, lsl #2             // Qt of the quad: Q * head_dim * 16
        mov     x10, #0
7:
        ldr     q0, [x0, x10]
        ldr     q1, [x1, x10]
        ldr     q2, [x2, x10]
        ldr     q3, [x3, x10]
        trn1    v4.4s, v0.4s, v1.4s
        trn2    v5.4s, v0.4s, v1.4s
        trn1    v6.4s, v2.4s, v3.4s
        trn2    v7.4s, v2.4s, v3.4s
        trn1    v0.2d, v4.2d, v6.2d
        trn1    v1.2d, v5.2d, v7.2d
        trn2    v2.2d, v4.2d, v6.2d
        trn2    v3.2d, v5.2d, v7.2d
        st1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x9], #64
        add     x10, x10, #16
        cmp     x10, x20
        b.lo    7b
        add     x22, x22, #1
        b       6b
8:
        ldr     x28, [x8, #GB_KS]
        mov     x22, #0                         // quad
        ldr     x13, [x8, #GB_RB]               // cached row bytes
        cmp     x13, x20
        b.ne    .Lgbt_h
        GBT_QLOOP 0
.Lgbt_h:
        ADDR    x9, g_kv_f16
        ldr     x9, [x9]
        cmp     x9, #2
        b.eq    .Lgbt_q8                        // --kv q8: q8_scores per query
        ADDR    x9, g_gb_widen
        ldr     x9, [x9]
        cbz     x9, .Lgbt_h1
        cmp     x20, #(GB_KWHD * 4)
        b.ls    .Lgbt_w
.Lgbt_h1:
        GBT_QLOOP 1
        // 16-bit rows, head_dim <= GB_KWHD, g_gb_widen: per block of GB_VBLK keys x0..x1,
        // its rows widened once into GB_KW, then every quad's scores of them
        // from there (the widening is exact: the same products as GBT_QLOOP 1)
.Lgbt_w:
        mov     x2, x28                         // 16-bit K of the KV head
        mov     x3, x13                         // its row bytes
        add     x4, x8, #(GB_KW & ~0xfff)
        add     x4, x4, #(GB_KW & 0xfff)
        ldr     x0, [x8, #GB_T0]                // block start
.Lgbt_blk:
        ldr     x9, [x8, #GB_TL]
        cmp     x0, x9
        b.hi    .Lgbt_done
        add     x1, x0, #(GB_VBLK - 1)
        cmp     x1, x9
        csel    x1, x1, x9, ls                  // block end
        madd    x6, x0, x3, x2
        mov     x7, x4
        sub     x17, x1, x0
        madd    x17, x17, x3, x3                // its bytes
        GB_WIDEN x6, x7, x17
        msub    x28, x0, x20, x4                // row t at x28 + t * head_bytes
        mov     x13, x20
        mov     x22, #0
        GBT_QLOOP 0, 1
.Lgbt_bn:
        add     x0, x1, #1
        b       .Lgbt_blk
        // --kv q8: each query's scores over [t0, min(its last position, the
        // group's)] by q8_scores (the quads' padding copies give the same values)
.Lgbt_q8:
        mov     x22, #0
        ldr     x23, [x8, #GB_NQUAD]
        lsl     x23, x23, #2
.Lgbt_q8l:
        cmp     x22, x23
        b.hs    .Lgbt_done
        add     x9, x8, #GB_QT1
        ldr     x24, [x9, x22, lsl #3]
        ldr     x10, [x8, #GB_TL]
        cmp     x24, x10
        csel    x24, x24, x10, ls
        ldr     x25, [x8, #GB_T0]
        cmp     x24, x25
        b.lo    1f
        add     x9, x8, #GB_QQ
        ldr     x0, [x9, x22, lsl #3]
        add     x9, x8, #GB_QS
        ldr     x4, [x9, x22, lsl #3]
        add     x4, x4, x25, lsl #2
        ldr     x2, [x8, #GB_RB]
        ldr     x1, [x8, #GB_KS]
        madd    x1, x25, x2, x1
        sub     x3, x24, x25
        add     x3, x3, #1
        ldr     s0, [x8, #GB_SCALE]
        bl      q8_scores
1:
        add     x22, x22, #1
        b       .Lgbt_q8l
.Lgbt_done:
        ldp     x29, x30, [sp], #16
        ret
        .size gb_scores_tiled, . - gb_scores_tiled

// ----------------------------------------------------------------------------
// gb_v_tiled: the output step of a ga_block_range item (after the softmax),
// register-blocked: per block of GB_VBLK positions and quad of queries
// (gb_scores_tiled's lists), over the positions all 4 reach, 16 columns of 4
// queries per pass, each V load serving the 4 queries and each load of the
// quad's 4 probabilities (packed into GB_PT) serving 16 columns; then the
// positions only some of them reach, one query at a time. Every output
// element is the fused multiply-adds of p_t * v_t from +0, t ascending, as
// the pair path and saxpy_f32_avx2 do; the accumulators are stored to the
// outputs between blocks (exact). A copy of the previous query (padding) is
// skipped in the tails, and stores the same values in the common part.
// Called as gb_scores_tiled. Clobbers x0-x17, x22-x28, v0-v31.
// ----------------------------------------------------------------------------
        .type gb_v_tiled, %function
gb_v_tiled:
        stp     x29, x30, [sp, #-16]!
        add     x8, sp, #16
        ldr     x27, [x8, #GB_T0]               // block start
.Lgbv_b:
        ldr     x9, [x8, #GB_TL]
        cmp     x27, x9
        b.hi    .Lgbv_done
        add     x26, x27, #(GB_VBLK - 1)
        cmp     x26, x9
        csel    x26, x26, x9, ls                // block end
        ldr     x28, [x8, #GB_VS]
        ldr     x10, [x8, #GB_RB]
        str     x10, [x8, #GB_RBV]
        cmp     x10, x20
        b.eq    10f
        ADDR    x9, g_kv_f16
        ldr     x9, [x9]
        cmp     x9, #2
        b.eq    9f                              // --kv q8: always widened (head_dim <= 128)
        ADDR    x9, g_gb_widen
        ldr     x9, [x9]
        cbz     x9, 10f
        cmp     x20, #(GB_KWHD * 4)
        b.hi    10f
9:
        // 16-bit rows, head_dim <= GB_KWHD, g_gb_widen: the block's rows widened once
        // into GB_KW, then every quad's outputs read them as float32 rows
        madd    x9, x27, x10, x28
        add     x11, x8, #(GB_KW & ~0xfff)
        add     x11, x11, #(GB_KW & 0xfff)
        mov     x12, x11
        ADDR    x13, g_kv_f16
        ldr     x13, [x13]
        cmp     x13, #2
        b.ne    11f
        sub     x13, x26, x27
        add     x13, x13, #1
        GB_WIDENQ x9, x12, x13, x14, x15
        b       12f
11:
        sub     x13, x26, x27
        madd    x13, x13, x10, x10
        GB_WIDEN x9, x12, x13
12:
        msub    x28, x27, x20, x11              // row t at x28 + t * head_bytes
        str     x20, [x8, #GB_RBV]
10:
        mov     x22, #0                         // quad
.Lgbv_q:
        ldr     x9, [x8, #GB_NQUAD]
        cmp     x22, x9
        b.hs    .Lgbv_bnext
        add     x15, x8, #GB_QT1
        add     x15, x15, x22, lsl #5           // the quad's last positions
        add     x16, x8, #GB_QS
        add     x16, x16, x22, lsl #5           // its probabilities
        add     x17, x8, #GB_QO
        add     x17, x17, x22, lsl #5           // its outputs
        // common part [x27, x25]: x25 = min(block end, last position of lane 0)
        sub     x25, x27, #1
        ldr     x9, [x15]
        cmp     x9, x27
        b.lo    .Lgbv_tail
        cmp     x9, x26
        csel    x25, x9, x26, lo
        // pack p: GB_PT[t - x27] = (p0[t], p1[t], p2[t], p3[t])
        ldp     x0, x1, [x16]
        ldp     x2, x3, [x16, #16]
        add     x4, x8, #GB_PT
        mov     x5, x27
1:
        ldr     s0, [x0, x5, lsl #2]
        add     x6, x1, x5, lsl #2
        ld1     {v0.s}[1], [x6]
        add     x6, x2, x5, lsl #2
        ld1     {v0.s}[2], [x6]
        add     x6, x3, x5, lsl #2
        ld1     {v0.s}[3], [x6]
        str     q0, [x4], #16
        add     x5, x5, #1
        cmp     x5, x25
        b.ls    1b
        ldp     x0, x1, [x17]
        ldp     x2, x3, [x17, #16]
        mov     x23, #0                         // column byte offset
.Lgbv_c:
        ldr     x9, [x8, #GB_T0]
        cmp     x27, x9
        b.ne    2f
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
        b       3f
2:
        add     x9, x0, x23
        ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x9]
        add     x9, x1, x23
        ld1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x9]
        add     x9, x2, x23
        ld1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x9]
        add     x9, x3, x23
        ld1     {v28.4s, v29.4s, v30.4s, v31.4s}, [x9]
3:
        add     x13, x8, #GB_PT
        sub     x12, x25, x27
        add     x12, x12, #1
        ldr     x10, [x8, #GB_RBV]
        cmp     x10, x20
        b.ne    .Lgbv_4h
        madd    x24, x27, x20, x28
        add     x24, x24, x23                   // V of the block's first position
4:
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x24]
        ldr     q4, [x13], #16
        fmla    v16.4s, v0.4s, v4.s[0]
        fmla    v17.4s, v1.4s, v4.s[0]
        fmla    v18.4s, v2.4s, v4.s[0]
        fmla    v19.4s, v3.4s, v4.s[0]
        fmla    v20.4s, v0.4s, v4.s[1]
        fmla    v21.4s, v1.4s, v4.s[1]
        fmla    v22.4s, v2.4s, v4.s[1]
        fmla    v23.4s, v3.4s, v4.s[1]
        fmla    v24.4s, v0.4s, v4.s[2]
        fmla    v25.4s, v1.4s, v4.s[2]
        fmla    v26.4s, v2.4s, v4.s[2]
        fmla    v27.4s, v3.4s, v4.s[2]
        fmla    v28.4s, v0.4s, v4.s[3]
        fmla    v29.4s, v1.4s, v4.s[3]
        fmla    v30.4s, v2.4s, v4.s[3]
        fmla    v31.4s, v3.4s, v4.s[3]
        add     x24, x24, x20
        subs    x12, x12, #1
        b.ne    4b
.Lgbv_4st:
        add     x9, x0, x23
        st1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x9]
        add     x9, x1, x23
        st1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x9]
        add     x9, x2, x23
        st1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x9]
        add     x9, x3, x23
        st1     {v28.4s, v29.4s, v30.4s, v31.4s}, [x9]
        add     x23, x23, #64
        cmp     x23, x20
        b.lo    .Lgbv_c
.Lgbv_tail:
        // lanes reaching past x25 in this block: [max(x27, x25 + 1),
        // min(block end, its last position)], one lane at a time
        mov     x7, #0                          // lane
.Lgbv_l:
        cmp     x7, #4
        b.hs    .Lgbv_qnext
        ldr     x0, [x17, x7, lsl #3]           // output
        cbz     x7, 5f
        sub     x9, x7, #1
        ldr     x9, [x17, x9, lsl #3]
        cmp     x9, x0
        b.eq    .Lgbv_lnext                     // a copy of the previous query
5:
        ldr     x1, [x16, x7, lsl #3]           // probabilities
        add     x2, x25, #1
        cmp     x2, x27
        csel    x2, x2, x27, hs                 // first t
        ldr     x3, [x15, x7, lsl #3]
        cmp     x3, x26
        csel    x3, x3, x26, lo                 // last t
        cmp     x2, x3
        b.hi    .Lgbv_lnext
        mov     x23, #0
.Lgbv_lc:
        add     x4, x0, x23
        ldr     x9, [x8, #GB_T0]
        cmp     x2, x9
        b.ne    6f
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        b       7f
6:
        ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x4]
        add     x9, x4, #64
        ld1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x9]
7:
        mov     x5, x2
        ldr     x10, [x8, #GB_RBV]
        cmp     x10, x20
        b.ne    .Lgbv_8h
        madd    x24, x2, x20, x28
        add     x24, x24, x23
8:
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x24]
        add     x9, x24, #64
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x9]
        ldr     s24, [x1, x5, lsl #2]
        fmla    v16.4s, v0.4s, v24.s[0]
        fmla    v17.4s, v1.4s, v24.s[0]
        fmla    v18.4s, v2.4s, v24.s[0]
        fmla    v19.4s, v3.4s, v24.s[0]
        fmla    v20.4s, v4.4s, v24.s[0]
        fmla    v21.4s, v5.4s, v24.s[0]
        fmla    v22.4s, v6.4s, v24.s[0]
        fmla    v23.4s, v7.4s, v24.s[0]
        add     x24, x24, x20
        add     x5, x5, #1
        cmp     x5, x3
        b.ls    8b
.Lgbv_8st:
        st1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x4]
        add     x9, x4, #64
        st1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x9]
        add     x23, x23, #128
        cmp     x23, x20
        b.lo    .Lgbv_lc
.Lgbv_lnext:
        add     x7, x7, #1
        b       .Lgbv_l
.Lgbv_qnext:
        add     x22, x22, #1
        b       .Lgbv_q
.Lgbv_bnext:
        add     x27, x26, #1
        b       .Lgbv_b
.Lgbv_done:
        ldp     x29, x30, [sp], #16
        ret
        // 16-bit cached rows: the same multiply-adds on the rows widened exactly
.Lgbv_4h:
        madd    x24, x27, x10, x28
        add     x24, x24, x23, lsr #1
.Lgbv_4hl:
        ldp     q5, q6, [x24]
        fcvtl   v0.4s, v5.4h
        fcvtl2  v1.4s, v5.8h
        fcvtl   v2.4s, v6.4h
        fcvtl2  v3.4s, v6.8h
        ldr     q4, [x13], #16
        fmla    v16.4s, v0.4s, v4.s[0]
        fmla    v17.4s, v1.4s, v4.s[0]
        fmla    v18.4s, v2.4s, v4.s[0]
        fmla    v19.4s, v3.4s, v4.s[0]
        fmla    v20.4s, v0.4s, v4.s[1]
        fmla    v21.4s, v1.4s, v4.s[1]
        fmla    v22.4s, v2.4s, v4.s[1]
        fmla    v23.4s, v3.4s, v4.s[1]
        fmla    v24.4s, v0.4s, v4.s[2]
        fmla    v25.4s, v1.4s, v4.s[2]
        fmla    v26.4s, v2.4s, v4.s[2]
        fmla    v27.4s, v3.4s, v4.s[2]
        fmla    v28.4s, v0.4s, v4.s[3]
        fmla    v29.4s, v1.4s, v4.s[3]
        fmla    v30.4s, v2.4s, v4.s[3]
        fmla    v31.4s, v3.4s, v4.s[3]
        add     x24, x24, x10
        subs    x12, x12, #1
        b.ne    .Lgbv_4hl
        b       .Lgbv_4st
.Lgbv_8h:
        madd    x24, x2, x10, x28
        add     x24, x24, x23, lsr #1
.Lgbv_8hl:
        KV_LD8H x24
        ldr     s24, [x1, x5, lsl #2]
        fmla    v16.4s, v0.4s, v24.s[0]
        fmla    v17.4s, v1.4s, v24.s[0]
        fmla    v18.4s, v2.4s, v24.s[0]
        fmla    v19.4s, v3.4s, v24.s[0]
        fmla    v20.4s, v4.4s, v24.s[0]
        fmla    v21.4s, v5.4s, v24.s[0]
        fmla    v22.4s, v6.4s, v24.s[0]
        fmla    v23.4s, v7.4s, v24.s[0]
        add     x24, x24, x10
        add     x5, x5, #1
        cmp     x5, x3
        b.ls    .Lgbv_8hl
        b       .Lgbv_8st
        .size gb_v_tiled, . - gb_v_tiled

// ----------------------------------------------------------------------------
// void ga_attend(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                uint64 units)
// Attention of every head over positions 0..pos on the thread pool: units
// (heads, or pairs of heads when ga_pair) times the ATT_CHUNK chunks of
// 0..pos are the items. With more than one chunk, each head's count of
// chunks still to finish starts at the chunk count; the item that finishes
// a head's last chunk merges that head (GA_DONE, ga_merge). Batch
// (TFB_MODE_ATTN): every sequence has its own pos; the item count uses the
// most chunks of any sequence (gqa_attn_range skips the others' extra items)
// and each sequence's counts are set from its own chunk count.
// The count of head h sits in the slot of (h, chunk 0), after max and sum.
// ----------------------------------------------------------------------------

        .type ga_attend, %function
ga_attend:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x0, x1, [sp, #32]
        stp     x2, x3, [sp, #48]
        lsr     x19, x1, #ATT_CHUNK_SHIFT
        add     x19, x19, #1                    // chunks of 0..pos
        ADDR    x9, g_att_lo                    // from the chunk holding the first position
        ldr     x9, [x9]                        // attended (0 but for a sliding window:
        lsr     x9, x9, #ATT_CHUNK_SHIFT        // gemma.inc)
        ADDR    x10, g_att_c0
        str     x9, [x10]
        sub     x19, x19, x9
        ADDR    x9, tfb_mode
        ldr     x9, [x9]
        cbnz    x9, 3f
        cmp     x19, #1
        b.eq    6f
        ADDR    x9, g_ctx
        ldr     x0, [x9, #CTX_BUF_ATT_SCR]
        mov     x1, x19
        bl      ga_left_init
        b       6f
3:
        // batch: the most chunks of any sequence; each sequence's own counts
        mov     x19, #1
        mov     x20, #0                         // sequence
4:
        ADDR    x9, tfb_n
        ldr     x9, [x9]
        cmp     x20, x9
        b.hs    6f
        ADDR    x9, tfb_pos
        ldr     x9, [x9]
        ldr     x1, [x9, x20, lsl #3]
        lsr     x1, x1, #ATT_CHUNK_SHIFT
        add     x1, x1, #1                      // this sequence's chunks
        cmp     x1, x19
        csel    x19, x1, x19, hi
        cmp     x1, #1
        b.eq    5f
        ADDR    x10, tfb_slots
        mov     x11, #TFB_SZ
        madd    x10, x20, x11, x10
        ldr     x0, [x10, #(CTX_BUF_ATT_SCR - TFB_LO)]
        bl      ga_left_init
5:
        add     x20, x20, #1
        b       4b
6:
        ADDR    x9, ga_nchunk
        str     x19, [x9]
        ldp     x0, x1, [sp, #32]
        ldp     x2, x3, [sp, #48]
        // a prompt chunk (tfb_prefill): items are (pair of heads or head,
        // chunk, group of GB_ROWS tokens), ga_block_range
        ADDR    x9, tfb_mode
        ldr     x9, [x9]
        cbz     x9, 7f
        ADDR    x9, tfb_nolm
        ldr     x9, [x9]
        cbz     x9, 7f
        ADDR    x10, ga_pair
        ldr     x10, [x10]
        ADDR    x9, g_ctx
        ldr     x3, [x9, #CTX_N_HEADS]
        lsr     x3, x3, x10                     // pairs, or heads
        ADDR    x9, tfb_n
        ldr     x9, [x9]
        add     x9, x9, #(GB_ROWS - 1)
        lsr     x9, x9, #GB_ROWS_SHIFT
        mul     x3, x3, x9                      // x groups
        mov     x9, #2
        sub     x10, x9, x10                    // ga_blk: 1 pairs, 2 heads
        ADDR    x9, ga_blk
        str     x10, [x9]
7:
        mul     x3, x3, x19
        bl      tp_gqa_attn
        ADDR    x9, ga_blk
        str     xzr, [x9]
        ADDR    x9, ga_nchunk
        str     xzr, [x9]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size ga_attend, . - ga_attend

// ga_left_init(x0 att_scr, x1 nch): every head's count of chunks to finish = nch.
// Clobbers x9-x14.
        .type ga_left_init, %function
ga_left_init:
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_HEAD_DIM]
        lsl     x10, x10, #2                    // head_bytes
        add     x11, x10, #64                   // slot stride
        ldr     x12, [x9, #CTX_MAX_SEQ]
        ldr     x13, [x9, #CTX_N_HEADS]
        mul     x14, x12, x13
        add     x0, x0, x14, lsl #2             // slots of head 0
        add     x0, x0, x10
        add     x0, x0, #GA_LEFT                // count of head 0
        lsr     x12, x12, #ATT_CHUNK_SHIFT
        add     x12, x12, #1
        mul     x11, x12, x11                   // head stride
1:
        str     w1, [x0]
        add     x0, x0, x11
        subs    x13, x13, #1
        b.ne    1b
        ret
        .size ga_left_init, . - ga_left_init

// ----------------------------------------------------------------------------
// void ga_merge(float *slots, float *out, uint64 nch)
// x0 = the slots of head h (chunk 0; layout of ctx_alloc_arena), x1 = its
// output, x2 = chunks. In the order of the x86 routine: M = m_0, then
// M = (M > m_c) ? M : m_c, c ascending; w_c = expf(m_c - M) * l_c;
// L = sum_c w_c from +0, c ascending; a_c = w_c / L; out = sum_c a_c * o_c
// by fused multiply-adds from 0, c ascending. m_c, l_c: chunk c's max score
// and the sum of exp(score - m_c) its softmax divided by; o_c: its
// softmax-weighted sum of V. w_c, then a_c are written over m_c. The result
// does not depend on which thread runs it.
// x19 = slots, x20 = head_bytes, x21 = slot stride, x23 = out, x25 = nch,
// x26 = c. fast_expf_scalar clobbers x9, v0-v7, v24-v31 only.
// ----------------------------------------------------------------------------
        .type ga_merge, %function
ga_merge:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x23, [sp, #32]
        stp     x25, x26, [sp, #48]
        str     x22, [sp, #64]
        mov     x22, x3                         // the head (g_att_sink)
        ADDR    x9, g_ctx
        ldr     x20, [x9, #CTX_HEAD_DIM]
        lsl     x20, x20, #2                    // head_bytes
        add     x21, x20, #64                   // slot stride
        mov     x19, x0
        mov     x23, x1
        mov     x25, x2
        // M (vmaxss chain)
        add     x9, x19, x20
        ldr     s16, [x9]
        mov     x10, #1
1:
        cmp     x10, x25
        b.hs    2f
        add     x9, x9, x21
        ldr     s1, [x9]
        fcmp    s16, s1
        fcsel   s16, s16, s1, gt
        add     x10, x10, #1
        b       1b
2:
        // w_c, L
        movi    v17.2d, #0
        mov     x26, #0
3:
        cmp     x26, x25
        b.hs    4f
        madd    x11, x26, x21, x19
        ldr     s0, [x11, x20]
        fsub    s0, s0, s16
        bl      fast_expf_scalar
        madd    x11, x26, x21, x19
        add     x11, x11, x20
        ldr     s1, [x11, #4]
        fmul    s0, s0, s1
        str     s0, [x11]
        fadd    s17, s17, s0
        add     x26, x26, #1
        b       3b
4:
        // attention sinks (gpt-oss): L += expf(sink_h - M)
        adrp    x9, g_att_sink
        ldr     x9, [x9, :lo12:g_att_sink]
        cbz     x9, 41f
        ldr     s0, [x9, x22, lsl #2]
        fsub    s0, s0, s16
        bl      fast_expf_scalar
        fadd    s17, s17, s0
41:
        // a_c = w_c / L
        add     x11, x19, x20
        mov     x26, #0
5:
        cmp     x26, x25
        b.hs    6f
        ldr     s0, [x11]
        fdiv    s0, s0, s17
        str     s0, [x11]
        add     x11, x11, x21
        add     x26, x26, #1
        b       5b
6:
        // out = sum_c a_c * o_c, 8 columns at a time
        mov     x10, #0                         // column byte offset
7:
        movi    v0.2d, #0
        movi    v1.2d, #0
        mov     x11, x19
        mov     x26, #0
8:
        add     x12, x11, x10
        ldp     q2, q3, [x12]
        ldr     s4, [x11, x20]
        fmla    v0.4s, v2.4s, v4.s[0]
        fmla    v1.4s, v3.4s, v4.s[0]
        add     x11, x11, x21
        add     x26, x26, #1
        cmp     x26, x25
        b.lo    8b
        add     x12, x23, x10
        stp     q0, q1, [x12]
        add     x10, x10, #32
        cmp     x10, x20
        b.lo    7b
        ldr     x22, [sp, #64]
        ldp     x25, x26, [sp, #48]
        ldp     x21, x23, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size ga_merge, . - ga_merge

        .text
// --fast-native (gguf.s): the weight type of the next matmul and its rows.
// Here, after the hot code, so that it keeps main's addresses.
.macro  WT_STUB which
        .if     \which == LT_WT_PROJ
        ldr     x9, [x27, #LT_QKM]              // --fast-native, q | k Q4_K and v Q6_K:
        cbz     x9, 804f                        // 4, generating reads the copy (gguf.s):
        mov     w0, #4                          // rows below q_dim + kv_dim as Q4_K
        ADDR    x10, g_q4mw                     // at g_q4mw, the rest as Q6_K (row r
        str     x9, [x10]                       // at g_q6w + r * row bytes)
        ldr     x9, [x19, #CTX_Q_DIM]
        ldr     x10, [x19, #CTX_KV_DIM]
        add     x9, x9, x10
        ADDR    x10, g_q6split
        str     x9, [x10]
        ldr     x10, [x19, #CTX_DIM]
        lsr     x10, x10, #8
        mov     x11, #210
        mul     x10, x10, x11
        mul     x10, x10, x9
        ldr     x9, [x27, #(LT_QKM + 8)]
        sub     x9, x9, x10
        ADDR    x10, g_q6w
        str     x9, [x10]
        ADDR    x10, g_q6nq8
        str     xzr, [x10]
        b       801f
804:
        .endif
        ldr     x9, [x27, #(LT_Q6 + 8 * (\which - LT_WT_PROJ))]
        cbz     x9, 801f
        mov     w0, #3                          // fast mode: generating reads the Q6_K copy
        ADDR    x10, g_q6w                      // (prompt chunks the Q8_0 matrix: matmul.s)
        str     x9, [x10]
        ADDR    x10, g_q6nq8
        str     xzr, [x10]
801:
        b       matmul_set_wq4
.endm
        .type wt_LT_WT_PROJ, %function
wt_LT_WT_PROJ:
        WT_STUB LT_WT_PROJ
        .type wt_LT_WT_OUT, %function
wt_LT_WT_OUT:
        WT_STUB LT_WT_OUT
        .type wt_LT_WT_GU, %function
wt_LT_WT_GU:
        WT_STUB LT_WT_GU
        .type wt_LT_WT_DOWN, %function
wt_LT_WT_DOWN:
        WT_STUB LT_WT_DOWN

// pf_q4_sel (tfb_setup, x19 = ctx) -> x0: 1 without Q4 matrices, else
// q8b_pf_q4(CTX_Q4_TYPE). --fast-native's Q6_K rows count too (their kernel
// reads each vector's plain codes, as the Q4 kernels do), and so do a
// mixture's experts (never copied: q8_miss_xfn reads the plain codes), Gemma
// 4 26B-A4B's too. Clobbers x9, x10.
        .type pf_q4_sel, %function
pf_q4_sel:
        ldr     w9, [x19, #CTX_Q4_LAYERS]
        ldr     w10, [x19, #CTX_Q4_EMBED]
        orr     w9, w9, w10
        ldr     w10, [x19, #CTX_MOE_E]
        orr     w9, w9, w10
        ADDR    x10, g_gm_ne
        ldr     x10, [x10]
        orr     x9, x9, x10
        ADDR    x10, g_gg_q6any
        ldr     x10, [x10]
        orr     x9, x9, x10
        mov     x0, #1
        cbz     x9, 1f
        ldr     w0, [x19, #CTX_Q4_TYPE]         // q4kb: Q4_K projections
        b       q8b_pf_q4
1:      ret

// lm_set_wq4(w0 the embedding's type): the LM head's (LM_Q6), then
// matmul_set_wq4.
        .type lm_set_wq4, %function
lm_set_wq4:
        LM_Q6
        b       matmul_set_wq4

// tfb_run_lm(x0 phase): the LM head's weight type (Q8_0 here, or Q6_K rows),
// not the last layer's, then tfb_run (transformer_forward_batch's last phase).
        .type tfb_run_lm, %function
tfb_run_lm:
        stp     x0, x30, [sp, #-16]!
        ldr     w0, [x19, #CTX_Q4_EMBED]
        LM_Q6
        bl      matmul_set_wq4
        ldp     x0, x30, [sp], #16
        b       tfb_run

// emb_row: q8_emb_row's arguments (x0 W, x1 row, x2 K, w3 type, x4 stride).
// With Q6_K rows (g_gg_embq6) the row as exact mode has it, the loader's
// Q8_0 widening (gguf.s gg_c_q6k) in emb_q6 (one at a time: the caller's
// buf_x is one too); else q8_emb_row. -> x0 the Q8_0 row.
        .type emb_row, %function
emb_row:
        ADDR    x9, g_gg_embq6
        ldr     x9, [x9]
        cbz     x9, q8_emb_row
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        lsr     x9, x2, #8
        mov     x10, #210
        mul     x9, x9, x10
        madd    x0, x1, x9, x0                  // the Q6_K row
        mov     x3, x2
        ADDR    x1, emb_q6
        mov     x2, #1
        bl      gg_c_q6k
        ADDR    x0, emb_q6
        ldp     x29, x30, [sp], #16
        ret

// x0 mm_prompt_q6(x0 on): mm_prompt; with --fast-native also g_q6pf = on
// (matmul.s Q6ROUTE: while a prompt is read, Q6_K matrices read their Q8_0
// rows, as the x86 engine's q8_prompt), returning its previous value.
        .global mm_prompt_q6
        .type mm_prompt_q6, %function
mm_prompt_q6:
        ADDR    x9, g_gg_q6
        ldr     x9, [x9]
        cbz     x9, mm_prompt
        ADDR    x9, g_q6pf
        ldr     x10, [x9]
        str     x0, [x9]
        mov     x0, x10
        ret

// ----------------------------------------------------------------------------
// void q8_scores(x0 = q (head_dim float32), x1 = 8-bit cached K row of the
// first position, x2 = bytes of a cached row, x3 = positions (may be 0),
// x4 = scores out, s0 = att_scale): the attention scores of one query head
// against --kv q8 rows, llama.cpp's way (q8_0 x q8_0): q is quantized as a
// cached row is (KVQ_ROW: int8 and a 16-bit scale per block of 32), then per
// row and block b the int32 total i_b of the int8 products (exact) and
// t_b = i_b * (dq_b * dk_b) (the scale product is exact in float32; one
// rounding), s = (t0 + t1) + (t2 + t3) (blocks past head_dim / 32 are 0),
// x86's default NaN for ARM's, then s * att_scale. x86 does the same steps
// (q8_scores_avx2). head_dim <= 128. Clobbers x0-x4, x9-x16, v0-v7,
// v16-v31; keeps x5-x8, x17-x30 and d8-d15.
// ----------------------------------------------------------------------------
        .ifdef A64_PORTABLE
        .macro  KQDOT d, a, b                   // d += sdot(a, b), lane totals
        smull   v30.8h, \a\().8b, \b\().8b
        smull2  v31.8h, \a\().16b, \b\().16b
        sadalp  \d\().4s, v30.8h
        sadalp  \d\().4s, v31.8h
        .endm
        .else
        .macro  KQDOT d, a, b
        sdot    \d\().4s, \a\().16b, \b\().16b
        .endm
        .endif

// Q8S_ROWS nb: the row loop for head_dim = 32 * nb (x1 row, x2 row bytes,
// x3 count, x4 out, x14 = head_dim: the scales' offset in a row)
.macro  Q8S_ROWS nb
.Lq8s_r\nb:
        movi    v0.4s, #0
        ldp     q4, q5, [x1]
        KQDOT   v0, v4, v16
        KQDOT   v0, v5, v17
        movi    v1.4s, #0
.if \nb >= 2
        ldp     q4, q5, [x1, #32]
        KQDOT   v1, v4, v18
        KQDOT   v1, v5, v19
.endif
        movi    v2.4s, #0
.if \nb >= 3
        ldp     q4, q5, [x1, #64]
        KQDOT   v2, v4, v20
        KQDOT   v2, v5, v21
.endif
        movi    v3.4s, #0
.if \nb >= 4
        ldp     q4, q5, [x1, #96]
        KQDOT   v3, v4, v22
        KQDOT   v3, v5, v23
.endif
        addp    v0.4s, v0.4s, v1.4s
        addp    v2.4s, v2.4s, v3.4s
        addp    v0.4s, v0.4s, v2.4s             // i_0 .. i_3
        scvtf   v0.4s, v0.4s
        add     x9, x1, x14                     // the row's scales: exactly nb of them
.if \nb == 1
        ldr     h1, [x9]
.elseif \nb == 2
        ldr     s1, [x9]
.elseif \nb == 3
        ldr     s1, [x9]
        add     x9, x9, #4
        ld1     {v1.h}[2], [x9]
.else
        ldr     d1, [x9]
.endif
        fcvtl   v1.4s, v1.4h
        fmul    v1.4s, v1.4s, v24.4s            // dq_b * dk_b, exact
        fmul    v0.4s, v0.4s, v1.4s             // t_b
        faddp   v0.4s, v0.4s, v0.4s
        faddp   s0, v0.2s                       // (t0 + t1) + (t2 + t3)
        fmov    w9, s0
        cmp     w9, w10
        csel    w9, w11, w9, eq                 // 0x7FC00000 -> 0xFFC00000
        fmov    s0, w9
        fmul    s0, s0, v26.s[0]
        str     s0, [x4], #4
        add     x1, x1, x2
        subs    x3, x3, #1
        b.ne    .Lq8s_r\nb
        b       .Lq8s_done
.endm

        .type q8_scores, %function
q8_scores:
        cbz     x3, 9f
        stp     x29, x30, [sp, #-176]!
        mov     x29, sp
        str     s0, [sp, #16]
        ADDR    x9, g_ctx
        ldr     x14, [x9, #CTX_HEAD_DIM]
        lsl     x12, x14, #2                    // head bytes (KVQ_ROW)
        mov     x13, x0
        add     x11, sp, #32                    // q as a cached row
        KVQ_ROW x13, x11
        ldp     q16, q17, [x11]
        ldp     q18, q19, [x11, #32]
        ldp     q20, q21, [x11, #64]
        ldp     q22, q23, [x11, #96]
        add     x9, x11, x14                    // q's scales
        movi    v24.2d, #0
        lsr     x15, x14, #5                    // blocks
        cmp     x15, #2
        b.lo    1f
        b.eq    2f
        cmp     x15, #3
        b.eq    3f
        ldr     d24, [x9]
        b       4f
1:      ldr     h24, [x9]
        b       4f
2:      ldr     s24, [x9]
        b       4f
3:      ldr     s24, [x9]
        add     x9, x9, #4
        ld1     {v24.h}[2], [x9]
4:      fcvtl   v24.4s, v24.4h                  // dq_b, 0 past the blocks
        ldr     s26, [sp, #16]
        movz    w10, #0x7FC0, lsl #16
        movz    w11, #0xFFC0, lsl #16
        cmp     x15, #2
        b.lo    .Lq8s_r1
        b.eq    .Lq8s_r2
        cmp     x15, #3
        b.eq    .Lq8s_r3
        b       .Lq8s_r4
        Q8S_ROWS 1
        Q8S_ROWS 2
        Q8S_ROWS 3
        Q8S_ROWS 4
.Lq8s_done:
        ldp     x29, x30, [sp], #176
9:
        ret
        .size q8_scores, . - q8_scores

// ----------------------------------------------------------------------------
// void saxpy_f32q(float *dst, const int8 *row, uint64 n, float alpha)
// saxpy_f32_avx2 with src an 8-bit cached row (--kv
// q8: n int8, then a 16-bit scale per block of 32): each value is widened
// exactly to float32 (int8 * scale) and goes through the same operations in
// the same order. Leaf; clobbers x9-x12, v0-v7, v16-v31.
// ----------------------------------------------------------------------------
.macro  DQ32H raw, scale
        sxtl    v31.8h, \raw\().8b
        sxtl    v24.4s, v31.4h
        sxtl2   v25.4s, v31.8h
        sxtl2   v31.8h, \raw\().16b
        sxtl    v26.4s, v31.4h
        sxtl2   v27.4s, v31.8h
        scvtf   v24.4s, v24.4s
        scvtf   v25.4s, v25.4s
        scvtf   v26.4s, v26.4s
        scvtf   v27.4s, v27.4s
        fmul    v24.4s, v24.4s, \scale\().s[0]
        fmul    v25.4s, v25.4s, \scale\().s[0]
        fmul    v26.4s, v26.4s, \scale\().s[0]
        fmul    v27.4s, v27.4s, \scale\().s[0]
.endm


        .type saxpy_f32q, %function
saxpy_f32q:
        add     x12, x1, x2                     // the scales
        lsl     x2, x2, #2
        mov     x9, #0
1:
        cmp     x9, x2
        b.hs    2f
        add     x10, x0, x9
        add     x11, x1, x9, lsr #2
        ldp     q1, q2, [x10]
        ldp     q3, q4, [x10, #32]
        ldp     q5, q6, [x10, #64]
        ldp     q7, q16, [x10, #96]
        ldp     q28, q29, [x11]
        ldr     h30, [x12], #2
        fcvt    s30, h30
        DQ32H   v28, v30
        fmla    v1.4s, v24.4s, v0.s[0]
        fmla    v2.4s, v25.4s, v0.s[0]
        fmla    v3.4s, v26.4s, v0.s[0]
        fmla    v4.4s, v27.4s, v0.s[0]
        DQ32H   v29, v30
        fmla    v5.4s, v24.4s, v0.s[0]
        fmla    v6.4s, v25.4s, v0.s[0]
        fmla    v7.4s, v26.4s, v0.s[0]
        fmla    v16.4s, v27.4s, v0.s[0]
        stp     q1, q2, [x10]
        stp     q3, q4, [x10, #32]
        stp     q5, q6, [x10, #64]
        stp     q7, q16, [x10, #96]
        add     x9, x9, #128
        b       1b
2:
        ret
        .size saxpy_f32q, . - saxpy_f32q

        .include "moe.inc"

        .bss
        .balign 64
g_ctx:
        .skip   CTX_SIZE
g_slot_len:                                     // byte length of the 12 slots of a type 0 layer,
        .skip   192                             // then of a type 1 layer (0: slot not used)
g_mem_div: .skip  8                          // ctx_mem_cap: KV cache copies (slots x --mem-share), 0: no check
g_mem_low: .skip  8                          // ctx_mem_cap: the context asked for, when memory lowered it
g_kv_f16:  .skip  8                          // KV cache: 0 f32, 1 f16 (main: 2 = --kv f16)
g_prompt_cap: .skip 8                        // prompt buffer tokens: max(MAX_PROMPT_TOKENS, max_seq)
g_gb_widen: .skip 8                          // 1: prompt attention widens 16-bit K / V blocks once per item (main: no i8mm)
        .balign 8
g_model_err:                                    // message of the last model_init -5
        .skip   8
        .balign 64
g_dn_job:                                       // deltanet_layer -> deltanet_heads_range
        .skip   64
g_ssm_job:                                      // mamba2_layer -> mamba_heads_range:
        .skip   24                              // layer-table entry, ssm_ord, tokens (0: one)
        .balign 64
emb_q6:                                         // emb_row: a Q6_K row widened to Q8_0
        .skip   8192 + 512
        .balign 8
        .global g_q6w, g_q6nq8, g_q4mw, g_q6split, g_q6pf
g_q6pf: .skip   8                               // 1: a prompt is being read (mm_prompt_q6)
g_q6w:  .skip   8                               // weight type 3: the Q6_K rows (q6k.inc)
g_q6nq8: .skip  8                               // ... 1: no Q8_0 matrix besides them (the LM head)
g_q4mw: .skip   8                               // weight type 4: the Q4_K rows (q6k.inc q6m_range)
g_q6split: .skip 8                              // ... its first Q6_K row (at g_q6w + row * row bytes)

        .include "gemma.inc"
        .include "gptoss.inc"

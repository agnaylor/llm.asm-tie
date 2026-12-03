// ============================================================================
// tokenizer.s -- AArch64 port of shared/tokenizer.asm.
// Byte-level BPE encoder, raw token-byte writer and Qwen3 chat template.
//
// Uses the pre-built Fibonacci-hashed open-addressing merge table directly
// from the loaded model (zero heap allocations, zero libc).
//
//   tok_encode_bpe        (x0 text, x1 len, x2 uint32 *out, x3 max_toks) -> x0 n
//   tok_build_chat_prompt (x0 prompt, x1 out, x2 max_toks, x3 raw, x4 think) -> x0 n
//   tok_write_stdout      (x0 token_id)
//   tok_tpl_close         (x0 out, x1 max_toks) -> x0 n: end of an assistant turn
//                         (a GGUF file's template, g_tok_tpl)
// AAPCS64; never touches x18.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .text
        .global tok_encode_bpe
        .global tok_build_chat_prompt
        .global tok_write_stdout
        .global tok_tpl_close

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

.macro  MOVW reg, imm
        movz    \reg, #((\imm) & 0xFFFF)
        movk    \reg, #(((\imm) >> 16) & 0xFFFF), lsl #16
.endm

// ----------------------------------------------------------------------------
// The byte-level BPE of one piece: tok_encode_bpe's arguments and result.
// Leaf function: x9 = b2t, x10 = ht, x11 = ht_mask, x2 = toks, x12 = n,
// x13 = best_rank, x14 = best_idx, x15 = best_merged, x16 = FIB_MULT_64,
// x17 = the caller's out_toks when toks is tok_work, else 0.
// The merges start from one token per byte, in out_toks when the piece has no
// more bytes than max_toks. A longer piece is merged in tok_work
// (TOK_WORK_SLOTS) by the same loop, and its tokens are copied to out_toks if
// they fit: the same ids as with room for every byte, since the merges never
// look at the room. -1 (TOK_TOO_LONG) when they do not fit (or the piece is
// longer than tok_work). Same on x86 (shared/tokenizer.asm).
// ----------------------------------------------------------------------------
        .type tok_bpe_piece, %function
tok_bpe_piece:
        cbz     x1, .Lbpe_ret_zero
        mov     x17, #0                         // merged in out_toks
        cmp     x1, x3
        b.ls    0f
        mov     x4, #TOK_WORK_SLOTS
        cmp     x1, x4
        b.hi    .Lbpe_too_long
        str     x3, [sp, #-16]!                 // max_toks
        mov     x17, x2                         // out_toks
        ADDR    x2, tok_work                    // toks: tok_work
0:
        ADDR    x8, g_ctx
        ldr     x9, [x8, #CTX_B2T_PTR]          // uint32 byte_to_tok[256]
        ldr     x10, [x8, #CTX_HT_PTR]          // MergeEntry[524288]
        ldr     x11, [x8, #CTX_HT_MASK]
        mov     x12, x1                         // n = len

        // Step 1: raw UTF-8 byte -> single-byte base token ID
        mov     x3, #0
1:
        cmp     x3, x12
        b.hs    2f
        ldrb    w4, [x0, x3]
        ldr     w4, [x9, x4, lsl #2]
        str     w4, [x2, x3, lsl #2]
        add     x3, x3, #1
        b       1b
2:
        movz    x16, #0x7C15
        movk    x16, #0x7F4A, lsl #16
        movk    x16, #0x79B9, lsl #32
        movk    x16, #0x9E37, lsl #48           // FIB_MULT_64

        // Step 2: greedy lowest-rank BPE merge loop
.Lbpe_loop:
        cmp     x12, #2
        b.lo    .Lbpe_done
        mov     w13, #HT_EMPTY_RANK             // best_rank
        mov     x14, #-1                        // best_idx
        mov     w15, #0                         // best_merged
        sub     x5, x12, #1                     // limit = n - 1
        mov     x3, #0                          // i
.Lbpe_scan:
        cmp     x3, x5
        b.hs    .Lbpe_scan_done
        add     x6, x2, x3, lsl #2
        ldp     w7, w8, [x6]
        orr     x7, x8, x7, lsl #32             // key = (toks[i] << 32) | toks[i+1]
        mul     x4, x7, x16
        lsr     x4, x4, #HT_SHIFT               // slot
.Lbpe_probe:
        add     x6, x10, x4, lsl #4             // &ht[slot]
        ldr     w8, [x6, #HT_RANK]
        cmn     w8, #1                          // == HT_EMPTY_RANK ?
        b.eq    .Lbpe_next
        ldr     x1, [x6, #HT_KEY]
        cmp     x1, x7
        b.eq    .Lbpe_found
        add     x4, x4, #1
        and     x4, x4, x11
        b       .Lbpe_probe
.Lbpe_found:
        cmp     w8, w13                         // rank < best_rank ?
        b.hs    .Lbpe_next
        mov     w13, w8
        mov     x14, x3
        ldr     w15, [x6, #HT_MERGED]
.Lbpe_next:
        add     x3, x3, #1
        b       .Lbpe_scan

.Lbpe_scan_done:
        tbnz    x14, #63, .Lbpe_done            // no mergeable pair

        // toks[best_idx] = best_merged, shift tail left by one
        str     w15, [x2, x14, lsl #2]
        add     x3, x14, #1
        sub     x5, x12, #1
3:
        cmp     x3, x5
        b.hs    4f
        add     x6, x2, x3, lsl #2
        ldr     w7, [x6, #4]
        str     w7, [x6]
        add     x3, x3, #1
        b       3b
4:
        sub     x12, x12, #1
        b       .Lbpe_loop

.Lbpe_ret_zero:
        mov     x0, #0
        ret
.Lbpe_done:
        mov     x0, x12
        cbz     x17, 6f
        ldr     x3, [sp], #16
        cmp     x0, x3
        b.hi    .Lbpe_too_long
        mov     x4, #0                          // tok_work -> out_toks
5:
        cmp     x4, x0
        b.hs    6f
        ldr     w5, [x2, x4, lsl #2]
        str     w5, [x17, x4, lsl #2]
        add     x4, x4, #1
        b       5b
6:
        ret
.Lbpe_too_long:
        mov     x0, #-1
        ret
        .size tok_bpe_piece, . - tok_bpe_piece

// ----------------------------------------------------------------------------
// int64 tok_whole(x0 bytes, x1 length) -> x0 = the NORMAL token with exactly
// these bytes, or -1 (no whole-token hash: every file but a llama-bpe GGUF,
// gg_whole). Leaf; clobbers x2-x15.
// ----------------------------------------------------------------------------
        .type tok_whole, %function
tok_whole:
        ADDR    x8, g_ctx
        ldr     x9, [x8, #CTX_TOK_WHOLE]
        cbz     x9, 8f
        cbz     x1, 8f
        ldr     x10, [x8, #CTX_TOK_OFFS_PTR]
        ldr     x11, [x8, #CTX_TOK_BYTES_PTR]
        movz    x2, #0x2325
        movk    x2, #0x8422, lsl #16
        movk    x2, #0x9ce4, lsl #32
        movk    x2, #0xcbf2, lsl #48
        movz    x3, #0x01b3
        movk    x3, #0x0100, lsl #32
        mov     x4, #0
1:
        ldrb    w5, [x0, x4]
        eor     x2, x2, x5
        mul     x2, x2, x3
        add     x4, x4, #1
        cmp     x4, x1
        b.lo    1b
        eor     x2, x2, x2, lsr #32
        and     x2, x2, #((1 << TOK_WHOLE_BITS) - 1)
2:
        ldr     w3, [x9, x2, lsl #2]
        cbz     w3, 8f
        sub     w3, w3, #1
        add     x4, x10, x3, lsl #2
        ldp     w5, w6, [x4]
        sub     x6, x6, x5
        cmp     x6, x1
        b.ne    4f
        add     x5, x11, x5
        mov     x7, #0
3:
        ldrb    w12, [x5, x7]
        ldrb    w13, [x0, x7]
        cmp     w12, w13
        b.ne    4f
        add     x7, x7, #1
        cmp     x7, x1
        b.lo    3b
        mov     x0, x3
        ret
4:
        add     x2, x2, #1
        and     x2, x2, #((1 << TOK_WHOLE_BITS) - 1)
        b       2b
8:
        mov     x0, #-1
        ret
        .size tok_whole, . - tok_whole

// ----------------------------------------------------------------------------
// uint64 tok_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
// The text cut into the pieces of the reference tokenizer's pre-tokenizer
// (pretok.s), each encoded by itself: merges do not cross a piece. With
// --no-pretok (g_tok_pretok = 0) the text is one piece, as upstream's
// tokenizer has it. Same on x86 (shared/tokenizer.asm). All of the text or
// nothing: x0 = -1 (TOK_TOO_LONG) when its tokens do not fit in max_toks.
// ----------------------------------------------------------------------------
        .type tok_encode_bpe, %function
tok_encode_bpe:
        ADDR    x9, g_tok_pretok
        ldr     x9, [x9]
        cbz     x9, tok_bpe_piece
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, #0                         // tokens so far
1:
        cbz     x20, 2f
        mov     x0, x19
        mov     x1, x20
        bl      pretok_next
        mov     x24, x0
        mov     x0, x19
        mov     x1, x24
        bl      tok_whole                       // llama-bpe: a piece that is a token
        tbnz    x0, #63, 3f
        cmp     x23, x22                        // room for it?
        b.hs    5f
        str     w0, [x21, x23, lsl #2]
        add     x23, x23, #1
        b       4f
3:
        mov     x0, x19
        mov     x1, x24
        add     x2, x21, x23, lsl #2
        sub     x3, x22, x23                    // room left (0 when full: any piece is too long)
        bl      tok_bpe_piece
        tbnz    x0, #63, 5f
        add     x23, x23, x0
4:
        add     x19, x19, x24
        sub     x20, x20, x24
        b       1b
5:
        mov     x23, #-1                        // TOK_TOO_LONG
2:
        mov     x0, x23
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
        .size tok_encode_bpe, . - tok_encode_bpe

// ----------------------------------------------------------------------------
// uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
//                              uint64 max_toks, int raw_mode, int think_mode)
// x0 = prompt, x1 = out_toks, x2 = max_toks, x3 = raw_mode, x4 = think_mode
// (raw / think tested as full 64-bit values, as x86 `test r15, r15`).
// x0 = tokens written, or -1 (TOK_TOO_LONG) when the prompt does not fit.
// ----------------------------------------------------------------------------
        .type tok_build_chat_prompt, %function
tok_build_chat_prompt:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]

        mov     x19, x0                         // prompt
        mov     x20, x1                         // out_toks
        mov     x21, x2                         // max_toks
        mov     x22, x3                         // raw_mode
        mov     x23, x4                         // think_mode

        bl      str_len                         // x0 = prompt byte length

        cbz     x22, 1f
        // Raw mode: encode prompt directly without chat tags
        mov     x1, x0
        mov     x0, x19
        mov     x2, x20
        mov     x3, x21
        bl      tok_encode_bpe
        b       .Lcp_ret

1:
        ADDR    x9, g_tok_tpl                   // a llama / qwen2 GGUF file: its template
        ldr     x9, [x9]
        cbz     x9, 11f
        mov     x1, x0
        mov     x0, x19
        mov     x2, x20
        mov     x3, x21
        bl      tok_tpl_chat
        b       .Lcp_ret
11:
        // Template ids from g_ctx: the v3 header's, or the Qwen3 ids (model_init)
        // Prefix: <|im_start|> user \n
        ADDR    x12, g_ctx
        ldr     w9, [x12, #CTX_TOK_IM_START]
        str     w9, [x20, #0]
        ldr     w9, [x12, #CTX_TOK_USER]
        str     w9, [x20, #4]
        ldr     w9, [x12, #CTX_TOK_NL]
        str     w9, [x20, #8]

        // Encode user message into out_toks + 3 (max_toks - 16)
        mov     x1, x0
        mov     x0, x19
        add     x2, x20, #12
        sub     x3, x21, #16
        bl      tok_encode_bpe
        tbnz    x0, #63, .Lcp_ret               // TOK_TOO_LONG
        add     x9, x0, #3                      // current count
        ADDR    x12, g_ctx

        // Suffix: <|im_end|> \n <|im_start|> assistant \n
        add     x10, x20, x9, lsl #2
        ldr     w11, [x12, #CTX_TOK_IM_END]
        str     w11, [x10, #0]
        ldr     w11, [x12, #CTX_TOK_NL]
        str     w11, [x10, #4]
        ldr     w11, [x12, #CTX_TOK_IM_START]
        str     w11, [x10, #8]
        ldr     w11, [x12, #CTX_TOK_ASSISTANT]
        str     w11, [x10, #12]
        ldr     w11, [x12, #CTX_TOK_NL]
        str     w11, [x10, #16]
        add     x9, x9, #5

        // think_mode == 0: append the empty think block <think>\n\n</think>\n\n.
        // think_mode != 0: Qwen3.5 appends "<think>\n", Qwen3 nothing.
        add     x10, x20, x9, lsl #2
        cbnz    x23, 3f
        ldr     w11, [x12, #CTX_TOK_THINK_START]
        str     w11, [x10, #0]
        ldr     w11, [x12, #CTX_TOK_NL2]
        str     w11, [x10, #4]
        ldr     w11, [x12, #CTX_TOK_THINK_END]
        str     w11, [x10, #8]
        ldr     w11, [x12, #CTX_TOK_NL2]
        str     w11, [x10, #12]
        add     x9, x9, #4
        b       2f
3:
        ldr     x11, [x12, #CTX_TPL_THINK_NL]
        cbz     x11, 2f
        ldr     w11, [x12, #CTX_TOK_THINK_START]
        str     w11, [x10, #0]
        ldr     w11, [x12, #CTX_TOK_NL]
        str     w11, [x10, #4]
        add     x9, x9, #2
2:
        mov     x0, x9
.Lcp_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldr     x23, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
        .size tok_build_chat_prompt, . - tok_build_chat_prompt

// ----------------------------------------------------------------------------
// The template of a llama / qwen2 GGUF file (arch.s, compiled into g_tpl_seq
// by gg_tpl_compile). tok_tpl_seq(x0 sequence 0..3, x1 out, x2 room) -> x0 n:
// its token ids as they are, its texts through tok_encode_bpe (-1 when a
// text does not fit).
// tok_tpl_chat(x0 text, x1 length, x2 out, x3 max_toks) -> x0 n: the start of
// the conversation (when it starts at position 0, or g_tpl_force says so),
// the user prefix, the text, the generation prompt. The text gets the room
// that is left after 32 tokens for the generation prompt. -1 (TOK_TOO_LONG)
// when the text, or a sequence, does not fit.
// ----------------------------------------------------------------------------
        .type tok_tpl_seq, %function
tok_tpl_seq:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x19, g_tpl_seq
        mov     x9, #(TPL_ITEMS * 16)
        madd    x19, x0, x9, x19                // item
        mov     x20, x1                         // out
        mov     x21, x2                         // room
        mov     x22, #0                         // n
1:
        ldp     x9, x10, [x19], #16
        cbz     x9, 9f
        cmp     x22, x21
        b.hs    9f
        cmp     x9, #1
        b.ne    2f
        str     w10, [x20, x22, lsl #2]
        add     x22, x22, #1
        b       1b
2:
        ldrb    w1, [x10]
        add     x0, x10, #1
        add     x2, x20, x22, lsl #2
        sub     x3, x21, x22
        bl      tok_encode_bpe
        tbnz    x0, #63, 8f
        add     x22, x22, x0
        b       1b
8:
        mov     x22, x0                         // TOK_TOO_LONG
9:
        mov     x0, x22
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size tok_tpl_seq, . - tok_tpl_seq

        .type tok_tpl_chat, %function
tok_tpl_chat:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, #0
        ADDR    x9, g_tpl_force
        ldr     x9, [x9]
        tbz     x9, #63, 1f
        ADDR    x9, g_chat_pos
        ldr     x9, [x9]
        cmp     x9, #0
        cset    x9, eq
1:
        cbz     x9, 2f
        mov     x0, #0                          // start
        mov     x1, x21
        mov     x2, x22
        bl      tok_tpl_seq
        tbnz    x0, #63, 9f
        add     x23, x23, x0
2:
        mov     x0, #1                          // user prefix
        add     x1, x21, x23, lsl #2
        sub     x2, x22, x23
        bl      tok_tpl_seq
        tbnz    x0, #63, 9f
        add     x23, x23, x0
        sub     x3, x22, x23                    // the text: room - 32, or nothing
        subs    x3, x3, #32
        csel    x3, x3, xzr, hi
        mov     x0, x19
        mov     x1, x20
        add     x2, x21, x23, lsl #2
        bl      tok_encode_bpe
        tbnz    x0, #63, 9f
        add     x23, x23, x0
        mov     x0, #2                          // generation prompt
        add     x1, x21, x23, lsl #2
        sub     x2, x22, x23
        bl      tok_tpl_seq
        tbnz    x0, #63, 9f
        add     x0, x23, x0
9:
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size tok_tpl_chat, . - tok_tpl_chat

        .type tok_tpl_close, %function
tok_tpl_close:
        mov     x2, x1
        mov     x1, x0
        mov     x0, #3
        b       tok_tpl_seq
        .size tok_tpl_close, . - tok_tpl_close

// ----------------------------------------------------------------------------
// void tok_write_stdout(uint32 token_id)
// x0 = token_id (compared as 64-bit, as x86) -> raw UTF-8 token bytes to fd 1.
// ----------------------------------------------------------------------------
        .type tok_write_stdout, %function
tok_write_stdout:
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_VOCAB_SIZE]
        cmp     x0, x10
        b.hs    1f
        ldr     x10, [x9, #CTX_TOK_OFFS_PTR]
        add     x10, x10, x0, lsl #2
        ldp     w11, w12, [x10]                 // start, end offsets (zero-extended)
        subs    x2, x12, x11                    // byte length
        b.eq    1f
        ldr     x1, [x9, #CTX_TOK_BYTES_PTR]
        add     x1, x1, x11
        mov     x0, #1                          // stdout
        b       sys_write_all                   // tail call
1:
        ret
        .size tok_write_stdout, . - tok_write_stdout

        .bss
        .balign 64
tok_work:                                       // tok_bpe_piece: a piece longer than its room
        .skip   TOK_WORK_SLOTS * 4

        .data
        .balign 8
        .global g_tok_pretok
g_tok_pretok:                                   // 1 = pre-tokenize as the reference does (the default;
        .quad   1                               // --no-pretok / --pretok), as shared/tokenizer.asm
        .bss
        .balign 8

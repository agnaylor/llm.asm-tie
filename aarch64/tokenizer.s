// ============================================================================
// tokenizer.s -- AArch64 port of shared/tokenizer.asm.
// Byte-level BPE encoder, raw token-byte writer and Qwen3 chat template;
// SentencePiece for a GGUF file whose tokenizer.ggml.model is llama (tok_spm).
//
// Uses the pre-built Fibonacci-hashed open-addressing merge table directly
// from the loaded model (zero heap allocations, zero libc).
//
//   tok_encode_bpe        (x0 text, x1 len, x2 uint32 *out, x3 max_toks) -> x0 n
//                         (SentencePiece: the text as it is, no space in front)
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
        .global g_bpe_bos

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
        // a byte without a token (-1 in the byte table: some GGUF vocabularies,
        // gg_tokenizer) merges with nothing and is dropped, as llama.cpp and
        // the reference tokenizer drop it
        mov     x3, #0                          // read
        mov     x4, #0                          // written
7:
        cmp     x3, x12
        b.hs    8f
        ldr     w5, [x2, x3, lsl #2]
        add     x3, x3, #1
        cmn     w5, #1
        b.eq    7b
        str     w5, [x2, x4, lsl #2]
        add     x4, x4, #1
        b       7b
8:
        mov     x0, x4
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
        ADDR    x9, g_spm
        ldr     x9, [x9, #SPM_ON]
        cbz     x9, 5f
        mov     x4, #0
        b       tok_spm_frag
5:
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
        ADDR    x9, g_spm                       // SentencePiece: BOS, a space in front,
        ldr     x10, [x9, #SPM_ON]              // the reply keeps its first space
        str     xzr, [x9, #SPM_STRIP]
        cbz     x10, 12f
        bl      tok_spm_raw
        b       .Lcp_ret
12:
        ADDR    x9, g_bpe_bos                   // tekken (Nemotron 3): the BOS first
        ldr     x10, [x9]
        cbz     x10, 13f
        cbz     x3, 13f
        sub     w10, w10, #1
        str     w10, [x2], #4
        sub     x3, x3, #1
        bl      tok_encode_bpe
        tbnz    x0, #63, .Lcp_ret
        add     x0, x0, #1
        b       .Lcp_ret
13:
        bl      tok_encode_bpe
        b       .Lcp_ret

1:
        ADDR    x9, g_tok_tpl                   // a llama / qwen2 / granite GGUF file: its template
        ldr     x9, [x9]
        cbz     x9, 11f
        mov     x1, x0
        mov     x0, x19
        mov     x2, x20
        mov     x3, x21
        bl      tok_tpl_chat
        ADDR    x9, g_spm                       // SentencePiece: the reply's first piece
        ldr     x10, [x9, #SPM_ON]              // loses its leading space (as llama.cpp's
        ldr     x11, [x9, #SPM_RANK]            // detokenizer has it); not gemma4's, which
        cmp     x11, #0                         // has no space prefix
        csel    x10, x10, xzr, eq
        str     x10, [x9, #SPM_STRIP]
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
        // A template that opens no think block (CTX_TPL_THINK_NL 2): nothing either way.
        add     x10, x20, x9, lsl #2
        ldr     x11, [x12, #CTX_TPL_THINK_NL]
        cmp     x11, #2
        b.eq    2f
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
// The template of a llama / qwen2 / granite GGUF file (arch.s, compiled into g_tpl_seq
// by gg_tpl_compile). tok_tpl_seq(x0 sequence 0..3, x1 out, x2 room) -> x0 n:
// its token ids as they are, its texts through tok_encode_bpe (SentencePiece:
// each a piece with the space prefix); -1 (TOK_TOO_LONG) when a text does not
// fit. tok_tpl_items(x0 item, x1 out, x2 room, x3 items at most) -> x0 n: the
// same from any item on.
// tok_tpl_chat(x0 text, x1 length, x2 out, x3 max_toks) -> x0 n: the start of
// the conversation (when it starts at position 0, or g_tpl_force says so),
// the user prefix, the text, the generation prompt. The text gets the room
// that is left after 32 tokens for the generation prompt. -1 (TOK_TOO_LONG)
// when the text, or a sequence, does not fit. SentencePiece: a text item that
// ends the user prefix and one that starts the generation prompt are one piece
// with the text, as llama.cpp tokenizes the rendered template (Mistral:
// "[INST]", " text ", "[/INST]").
// ----------------------------------------------------------------------------
        .type tok_tpl_seq, %function
tok_tpl_seq:
        ADDR    x9, g_tpl_seq
        mov     x10, #(TPL_ITEMS * 16)
        madd    x0, x0, x10, x9
        mov     x3, #TPL_ITEMS
        .size tok_tpl_seq, . - tok_tpl_seq      // (on into tok_tpl_items)

        .type tok_tpl_items, %function
tok_tpl_items:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0                         // item
        mov     x20, x1                         // out
        mov     x21, x2                         // room
        mov     x22, #0                         // n
        mov     x23, x3                         // items left
1:
        cbz     x23, 9f
        sub     x23, x23, #1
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
        cmp     x9, #3                          // today's date (gpt-oss's system message)
        b.ne    21f
        bl      tpl_date
        b       22f
21:
        ldrb    w1, [x10]
        add     x0, x10, #1
22:
        add     x2, x20, x22, lsl #2
        sub     x3, x21, x22
        ADDR    x9, g_spm
        ldr     x4, [x9, #SPM_ON]
        cbz     x4, 3f
        ldr     x4, [x9, #SPM_PFX]
        bl      tok_spm_frag
        b       4f
3:
        bl      tok_encode_bpe
4:
        tbnz    x0, #63, 8f
        add     x22, x22, x0
        b       1b
8:
        mov     x22, x0                         // TOK_TOO_LONG
9:
        mov     x0, x22
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size tok_tpl_items, . - tok_tpl_items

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
        ADDR    x9, g_spm
        ldr     x9, [x9, #SPM_ON]
        cbnz    x9, .Ltc_spm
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
.Ltc_ret:
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
.Ltc_spm:
        sub     sp, sp, #64                     // parts: prefix text, the text, suffix text
        stp     xzr, xzr, [sp]
        stp     x19, x20, [sp, #16]
        stp     xzr, xzr, [sp, #32]
        ADDR    x10, g_tpl_seq
        add     x10, x10, #(TPL_ITEMS * 16)     // the user prefix
        mov     x3, #0
1:
        add     x9, x10, x3, lsl #4
        ldr     x9, [x9]
        cbz     x9, 2f
        add     x3, x3, #1
        b       1b
2:
        cbz     x3, 3f
        sub     x11, x3, #1
        add     x11, x10, x11, lsl #4
        ldp     x9, x12, [x11]
        cmp     x9, #2
        b.ne    3f
        ldrb    w13, [x12], #1                  // its last item is text: into the piece
        stp     x12, x13, [sp]
        sub     x3, x3, #1
3:
        mov     x0, x10
        add     x1, x21, x23, lsl #2
        sub     x2, x22, x23
        bl      tok_tpl_items
        tbnz    x0, #63, 5f
        add     x23, x23, x0
        ADDR    x10, g_tpl_seq
        add     x10, x10, #(2 * TPL_ITEMS * 16) // the generation prompt
        ldp     x9, x12, [x10]
        cmp     x9, #2
        b.ne    4f
        ldrb    w13, [x12], #1                  // its first item is text: into the piece
        stp     x12, x13, [sp, #32]
        add     x10, x10, #16
4:
        str     x10, [sp, #48]
        mov     x0, sp
        add     x1, x21, x23, lsl #2
        sub     x2, x22, x23                    // room - 32, or nothing
        subs    x2, x2, #32
        csel    x2, x2, xzr, hi
        ADDR    x9, g_spm
        ldr     x3, [x9, #SPM_PFX]
        bl      tok_spm
        tbnz    x0, #63, 5f
        add     x23, x23, x0
        ldr     x0, [sp, #48]
        add     x1, x21, x23, lsl #2
        sub     x2, x22, x23
        mov     x3, #TPL_ITEMS
        bl      tok_tpl_items
        tbnz    x0, #63, 5f
        add     x0, x23, x0
5:
        add     sp, sp, #64
        b       .Ltc_ret
        .size tok_tpl_chat, . - tok_tpl_chat

// tpl_date() -> x0 = "YYYY-MM-DD", x1 = 10: the TIE_DATE environment value
// when main found one of 10 bytes (g_tie_date), else today's date in UTC
// (CLOCK_REALTIME; 1970-01-01 if the clock gives none), as the gpt-oss
// template's strftime_now("%Y-%m-%d"). Clobbers x0-x17.
        .global tpl_date
        .global g_tie_date
        .type tpl_date, %function
tpl_date:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x9, g_tie_date
        ldr     x0, [x9]
        cbnz    x0, 8f
        bl      sys_clock_real_s                // seconds since 1970 (0 on failure)
        movz    x9, #0x5180                     // 86400
        movk    x9, #0x1, lsl #16
        udiv    x0, x0, x9                      // days since 1970-01-01
        // civil_from_days (H. Hinnant): z = days + 719468; era = z / 146097;
        // doe = z - era * 146097; yoe = (doe - doe/1460 + doe/36524 -
        // doe/146096) / 365; y = yoe + era * 400; doy = doe - (365 yoe +
        // yoe/4 - yoe/100); mp = (5 doy + 2) / 153; d = doy - (153 mp + 2)/5
        // + 1; m = mp < 10 ? mp + 3 : mp - 9; y += m <= 2
        movz    x9, #0xFA6C                     // 719468
        movk    x9, #0xA, lsl #16
        add     x0, x0, x9
        movz    x10, #0x3AB1                    // 146097
        movk    x10, #0x2, lsl #16
        udiv    x11, x0, x10                    // era
        msub    x12, x11, x10, x0               // doe
        mov     x13, #1460
        udiv    x14, x12, x13
        sub     x15, x12, x14
        movz    x13, #0x8EAC                    // 36524
        udiv    x14, x12, x13
        add     x15, x15, x14
        movz    x13, #0x3AB0                    // 146096
        movk    x13, #0x2, lsl #16
        udiv    x14, x12, x13
        sub     x15, x15, x14
        mov     x13, #365
        udiv    x15, x15, x13                   // yoe
        mov     x16, #400
        madd    x16, x11, x16, x15              // y
        mul     x14, x15, x13
        add     x14, x14, x15, lsr #2
        mov     x13, #100
        udiv    x17, x15, x13
        sub     x14, x14, x17
        sub     x12, x12, x14                   // doy
        mov     x13, #5
        mul     x14, x12, x13
        add     x14, x14, #2
        mov     x13, #153
        udiv    x14, x14, x13                   // mp
        mul     x15, x14, x13
        add     x15, x15, #2
        mov     x13, #5
        udiv    x15, x15, x13
        sub     x12, x12, x15
        add     x12, x12, #1                    // d
        add     x15, x14, #3
        sub     x17, x14, #9
        cmp     x14, #10
        csel    x15, x15, x17, lo               // m
        cmp     x15, #2
        cinc    x16, x16, ls                    // y
        ADDR    x0, tpl_datebuf
        mov     x13, #10
        mov     x9, #3                          // four digits of y
1:
        udiv    x10, x16, x13
        msub    x11, x10, x13, x16
        add     w11, w11, #'0'
        strb    w11, [x0, x9]
        mov     x16, x10
        subs    x9, x9, #1
        b.pl    1b
        mov     w11, #'-'
        strb    w11, [x0, #4]
        strb    w11, [x0, #7]
        udiv    x10, x15, x13
        msub    x11, x10, x13, x15
        add     w10, w10, #'0'
        add     w11, w11, #'0'
        strb    w10, [x0, #5]
        strb    w11, [x0, #6]
        udiv    x10, x12, x13
        msub    x11, x10, x13, x12
        add     w10, w10, #'0'
        add     w11, w11, #'0'
        strb    w10, [x0, #8]
        strb    w11, [x0, #9]
8:
        mov     x1, #10
        ldp     x29, x30, [sp], #16
        ret
        .size tpl_date, . - tpl_date

        .type tok_tpl_close, %function
tok_tpl_close:
        mov     x2, x1
        mov     x1, x0
        mov     x0, #3
        b       tok_tpl_seq
        .size tok_tpl_close, . - tok_tpl_close

// ----------------------------------------------------------------------------
// SentencePiece (a GGUF file whose tokenizer.ggml.model is llama; tables:
// gguf.s gg_spm_post, state: g_spm), as llama.cpp's llm_tokenizer_spm.
//
// tok_spm(x0 parts, x1 out, x2 max_toks, x3 prefix) -> x0 n. parts: three
// {u64 bytes, u64 length} (length 0: none), taken one after the other as one
// piece of text: U+2581 in front of it when x3 != 0 (add_space_prefix: a
// piece that follows a special token or starts the text) and in place of
// every space, at most SPM_MAX_IN bytes of the parts. The piece is cut into
// UTF-8 characters (the length its lead byte gives); then, as long as two
// neighbours make a token, the pair whose token has the highest score is
// joined (equal scores: the leftmost pair). The pairs wait in a binary heap
// keyed score << 32 | ~left; a pair whose sides have changed since it was
// pushed is dropped when it comes up. A piece that is no token goes out as
// the byte tokens of its bytes (CTX_B2T_PTR). All of it or nothing: -1
// (TOK_TOO_LONG) when the parts have more than SPM_MAX_IN bytes or the tokens
// do not fit in max_toks.
// x19 = text, x20 = symbols, x21 = heap, x22 = pairs in it, x23 = score
// keys, x24 = out, x25 = max_toks, x26 = n (and a counter), x27 = g_spm,
// x28 = symbols, then the symbol being written
// ----------------------------------------------------------------------------
        .type tok_spm, %function
tok_spm:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x27, g_spm
        ldr     x19, [x27, #SPM_BUF]
        ldr     x20, [x27, #SPM_SYM]
        ldr     x21, [x27, #SPM_HEAP]
        ldr     x23, [x27, #SPM_KEY]
        mov     x24, x1
        mov     x25, x2
        mov     x26, #0
        // ---- the text: U+2581 (E2 96 81) for the prefix and each space ----
        mov     x9, #0                          // bytes of it
        mov     w15, #0xE2
        mov     w16, #0x96
        mov     w17, #0x81
        ldr     x10, [x0, #8]                   // no text: nothing, not even the prefix
        ldr     x11, [x0, #24]
        orr     x10, x10, x11
        ldr     x11, [x0, #40]
        orr     x10, x10, x11
        cbz     x10, .Lspm_done
        cbz     x3, 1f
        strb    w15, [x19]
        strb    w16, [x19, #1]
        strb    w17, [x19, #2]
        mov     x9, #3
1:
        MOVW    x12, SPM_MAX_IN                 // bytes of the parts left to read
        mov     x13, #3
        mov     x14, x0
2:
        ldp     x10, x11, [x14], #16            // part: bytes, length
3:
        cbz     x11, 5f
        cbz     x12, .Lspm_long                 // more than SPM_MAX_IN bytes
        ldrb    w8, [x10], #1
        sub     x11, x11, #1
        sub     x12, x12, #1
        cmp     w8, #' '
        b.ne    4f
        add     x8, x19, x9
        strb    w15, [x8]
        strb    w16, [x8, #1]
        strb    w17, [x8, #2]
        add     x9, x9, #3
        b       3b
4:
        strb    w8, [x19, x9]
        add     x9, x9, #1
        b       3b
5:
        subs    x13, x13, #1
        b.ne    2b
6:
        cbz     x9, .Lspm_done
        // ---- symbols {off, n, prev, next}: one per character ----
        ADDR    x12, tok_u8len
        mov     x10, #0
        mov     x28, #0
7:
        ldrb    w11, [x19, x10]
        ldr     x13, [x27, #SPM_RANK]           // gemma4: a run of newlines that is a
        cbz     x13, 70f                        // token is one symbol (llama.cpp splits
        cmp     w11, #10                        // the text into newline runs and the rest)
        b.ne    70f
        cbz     x10, 71f
        sub     x13, x10, #1
        ldrb    w13, [x19, x13]                 // (only where the run starts)
        cmp     w13, #10
        b.eq    70f
71:
        mov     x13, x10
72:
        add     x13, x13, #1
        cmp     x13, x9
        b.hs    73f
        ldrb    w14, [x19, x13]
        cmp     w14, #10
        b.eq    72b
73:
        sub     x13, x13, x10
        stp     x9, x10, [sp, #-32]!
        stp     x12, x13, [sp, #16]
        add     x0, x19, x10
        mov     x1, x13
        bl      tok_spm_find
        ldp     x12, x13, [sp, #16]
        ldp     x9, x10, [sp], #32
        mov     x11, #1
        cmp     x0, #0
        csel    x11, x13, x11, ge
        b       74f
70:
        lsr     w11, w11, #4
        ldrb    w11, [x12, x11]
74:
        sub     x13, x9, x10
        cmp     x11, x13
        csel    x11, x11, x13, ls
        add     x14, x20, x28, lsl #4
        stp     w10, w11, [x14]
        sub     w15, w28, #1
        add     x10, x10, x11
        add     w16, w28, #1
        cmp     x10, x9
        csinv   w16, w16, wzr, lo               // the last one: -1
        stp     w15, w16, [x14, #8]
        add     x28, x28, #1
        cmp     x10, x9
        b.lo    7b
        // ---- every neighbour pair that is a token ----
        mov     x22, #0
        mov     x26, #1
8:
        cmp     x26, x28
        b.hs    .Lspm_loop
        sub     x0, x26, #1
        mov     x1, x26
        bl      tok_spm_pair
        add     x26, x26, #1
        b       8b
        // ---- join the best pair until none is left ----
.Lspm_loop:
        cbz     x22, .Lspm_out
        ldp     x0, x1, [x21]                   // the top: key, right | size << 32
        sub     x22, x22, #1
        add     x9, x21, x22, lsl #4
        ldp     x12, x13, [x9]                  // the last pair sinks from the top
        mov     x7, #0
10:
        lsl     x8, x7, #1
        add     x8, x8, #1
        cmp     x8, x22
        b.hs    12f
        add     x9, x21, x8, lsl #4
        ldp     x10, x11, [x9]
        add     x14, x8, #1
        cmp     x14, x22
        b.hs    11f
        ldr     x15, [x9, #16]
        cmp     x15, x10
        b.ls    11f
        mov     x8, x14
        mov     x10, x15
        ldr     x11, [x9, #24]
11:
        cmp     x10, x12
        b.ls    12f
        add     x16, x21, x7, lsl #4
        stp     x10, x11, [x16]
        mov     x7, x8
        b       10b
12:
        add     x16, x21, x7, lsl #4
        stp     x12, x13, [x16]
        mvn     w2, w0                          // left
        mov     w3, w1                          // right
        lsr     x4, x1, #32                     // size when it was pushed
        add     x5, x20, x2, lsl #4
        add     x6, x20, x3, lsl #4
        ldr     w7, [x5, #4]
        ldr     w8, [x6, #4]
        cbz     w7, .Lspm_loop
        cbz     w8, .Lspm_loop
        add     w9, w7, w8
        cmp     w9, w4
        b.ne    .Lspm_loop
        str     w9, [x5, #4]                    // right into left
        str     wzr, [x6, #4]
        ldr     w10, [x6, #12]
        str     w10, [x5, #12]
        tbnz    w10, #31, 13f
        add     x11, x20, x10, lsl #4
        str     w2, [x11, #8]
13:
        mov     x26, x2
        ldrsw   x0, [x5, #8]                    // (prev, left), (left, next)
        mov     x1, x26
        bl      tok_spm_pair
        add     x5, x20, x26, lsl #4
        mov     x0, x26
        ldrsw   x1, [x5, #12]
        bl      tok_spm_pair
        b       .Lspm_loop
        // ---- each symbol: its token, or its bytes' tokens ----
.Lspm_out:
        mov     x26, #0
        mov     x28, #0
20:
        cmp     x26, x25
        b.hs    .Lspm_long
        add     x9, x20, x28, lsl #4
        ldp     w10, w11, [x9]
        add     x0, x19, x10
        mov     x1, x11
        bl      tok_spm_find
        tbnz    x0, #63, 21f
        str     w0, [x24, x26, lsl #2]
        add     x26, x26, #1
        b       23f
21:
        add     x9, x20, x28, lsl #4
        ldp     w10, w11, [x9]
        ADDR    x12, g_ctx
        ldr     x12, [x12, #CTX_B2T_PTR]
22:
        cbz     x11, 23f
        cmp     x26, x25
        b.hs    .Lspm_long
        ldrb    w13, [x19, x10]
        ldr     w13, [x12, x13, lsl #2]
        str     w13, [x24, x26, lsl #2]
        add     x26, x26, #1
        add     x10, x10, #1
        sub     x11, x11, #1
        b       22b
23:
        add     x9, x20, x28, lsl #4
        ldrsw   x28, [x9, #12]
        tbz     x28, #63, 20b
        b       .Lspm_done
.Lspm_long:
        mov     x26, #-1                        // TOK_TOO_LONG: all of it or nothing
.Lspm_done:
        mov     x0, x26
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret
        .size tok_spm, . - tok_spm

// tok_spm_pair(x0 left, x1 right): push the pair when the two symbols' text
// is a token (either index -1: nothing). tok_spm's registers; clobbers x0-x17.
        .type tok_spm_pair, %function
tok_spm_pair:
        tbnz    x0, #63, 9f
        tbnz    x1, #63, 9f
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        ldr     x9, [x27, #SPM_RANK]
        cbnz    x9, 30f
        add     x9, x20, x0, lsl #4
        add     x10, x20, x1, lsl #4
        ldp     w11, w12, [x9]
        ldr     w13, [x10, #4]
        add     x0, x19, x11
        add     x1, x12, x13
        bl      tok_spm_find
        tbnz    x0, #63, 8f
        ldr     w2, [x23, x0, lsl #2]           // score key
20:
        ldp     x3, x4, [sp, #16]
        add     x9, x20, x3, lsl #4
        add     x10, x20, x4, lsl #4
        ldr     w11, [x9, #4]
        ldr     w12, [x10, #4]
        add     w12, w11, w12
        mvn     w5, w3
        orr     x5, x5, x2, lsl #32             // key
        orr     x6, x4, x12, lsl #32            // right | size << 32
        mov     x7, x22                         // a new leaf rises
        add     x22, x22, #1
1:
        cbz     x7, 2f
        sub     x8, x7, #1
        lsr     x8, x8, #1
        add     x9, x21, x8, lsl #4
        ldp     x10, x11, [x9]
        cmp     x5, x10
        b.ls    2f
        add     x12, x21, x7, lsl #4
        stp     x10, x11, [x12]
        mov     x7, x8
        b       1b
2:
        add     x12, x21, x7, lsl #4
        stp     x5, x6, [x12]
8:
        ldp     x29, x30, [sp], #48
9:
        ret
        // gemma4: the pair's merge rank by the two symbols' token ids (SPM_RANK,
        // gguf.s gg_gm_ranks); key ~rank: the lowest rank first, then the
        // leftmost pair, as llama.cpp's BPE queue. No pair across a newline
        // run's edge, none where a side is no token or the two are no merge.
30:
        add     x9, x20, x0, lsl #4
        add     x10, x20, x1, lsl #4
        ldr     w11, [x9]
        ldr     w12, [x10]
        ldrb    w11, [x19, x11]
        ldrb    w12, [x19, x12]
        cmp     w11, #10
        cset    w11, eq
        cmp     w12, #10
        cset    w12, eq
        cmp     w11, w12
        b.ne    8b
        ldp     w11, w12, [x9]
        add     x0, x19, x11
        mov     x1, x12
        bl      tok_spm_find
        tbnz    x0, #63, 8b
        str     x0, [sp, #32]                   // left id
        ldr     x10, [sp, #24]
        add     x10, x20, x10, lsl #4
        ldp     w11, w12, [x10]
        add     x0, x19, x11
        mov     x1, x12
        bl      tok_spm_find
        tbnz    x0, #63, 8b
        ldr     x2, [sp, #32]
        orr     x3, x0, x2, lsl #32             // hash of left << 32 | right
        movz    x4, #0x7C15
        movk    x4, #0x7F4A, lsl #16
        movk    x4, #0x79B9, lsl #32
        movk    x4, #0x9E37, lsl #48            // FIB_MULT_64
        mul     x5, x3, x4
        lsr     x5, x5, #(64 - SPM_RBITS)
        ror     x3, x3, #32                     // as stored: {u32 left, u32 right}
        ldr     x6, [x27, #SPM_RANK]
31:
        add     x7, x6, x5, lsl #4
        ldr     w8, [x7, #8]
        cbz     w8, 8b
        ldr     x9, [x7]
        cmp     x9, x3
        b.eq    32f
        add     x5, x5, #1
        and     x5, x5, #(SPM_RSLOTS - 1)
        b       31b
32:
        sub     w8, w8, #1                      // rank
        mvn     w2, w8
        b       20b
        .size tok_spm_pair, . - tok_spm_pair

// tok_spm_find(x0 bytes, x1 length) -> x0 = the token with this text, or -1.
// Leaf; clobbers x1-x16.
        .global tok_spm_find
        .type tok_spm_find, %function
tok_spm_find:
        ADDR    x9, g_spm
        ldr     x10, [x9, #SPM_HASH]
        ldr     x11, [x9, #SPM_TOFF]
        ldr     x12, [x9, #SPM_TXT]
        cbz     x1, 8f
        movz    x2, #0x2325
        movk    x2, #0x8422, lsl #16
        movk    x2, #0x9ce4, lsl #32
        movk    x2, #0xcbf2, lsl #48
        movz    x14, #0x01b3
        movk    x14, #0x0100, lsl #32
        mov     x3, #0
1:
        ldrb    w4, [x0, x3]
        eor     x2, x2, x4
        mul     x2, x2, x14
        add     x3, x3, #1
        cmp     x3, x1
        b.lo    1b
        eor     x2, x2, x2, lsr #32
        ldr     x16, [x9, #SPM_HMASK]
        and     x2, x2, x16
2:
        ldr     w3, [x10, x2, lsl #2]
        cbz     w3, 8f
        sub     w3, w3, #1
        add     x4, x11, x3, lsl #2
        ldp     w5, w6, [x4]
        sub     x6, x6, x5
        cmp     x6, x1
        b.ne    4f
        add     x5, x12, x5
        mov     x7, #0
3:
        ldrb    w13, [x5, x7]
        ldrb    w15, [x0, x7]
        cmp     w13, w15
        b.ne    4f
        add     x7, x7, #1
        cmp     x7, x1
        b.lo    3b
        mov     x0, x3
        ret
4:
        add     x2, x2, #1
        and     x2, x2, x16
        b       2b
8:
        mov     x0, #-1
        ret
        .size tok_spm_find, . - tok_spm_find

// tok_spm_frag(x0 text, x1 length, x2 out, x3 max_toks, x4 prefix) -> x0 n:
// one piece of text (tok_spm). tok_spm_raw(x0 text, x1 length, x2 out, x3
// max_toks) -> x0 n: --raw, BOS (add_bos_token) and the text as a piece that
// starts the text.
        .type tok_spm_frag, %function
tok_spm_frag:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        stp     xzr, xzr, [sp, #32]
        stp     xzr, xzr, [sp, #48]
        add     x0, sp, #16
        mov     x1, x2
        mov     x2, x3
        mov     x3, x4
        bl      tok_spm
        ldp     x29, x30, [sp], #64
        ret
        .size tok_spm_frag, . - tok_spm_frag

        .type tok_spm_raw, %function
tok_spm_raw:
        ADDR    x9, g_spm
        ldr     x4, [x9, #SPM_PFX]
        ldr     x10, [x9, #SPM_BOS]
        cbz     x10, tok_spm_frag
        cbz     x3, tok_spm_frag
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        sub     w10, w10, #1
        str     w10, [x2], #4
        sub     x3, x3, #1
        bl      tok_spm_frag
        tbnz    x0, #63, 1f
        add     x0, x0, #1
1:
        ldp     x29, x30, [sp], #16
        ret
        .size tok_spm_raw, . - tok_spm_raw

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
        ADDR    x9, g_spm                       // SentencePiece: the first piece of a
        ldr     x10, [x9, #SPM_STRIP]           // reply loses its leading space
        cbz     x10, 2f
        str     xzr, [x9, #SPM_STRIP]
        ldrb    w10, [x1]
        cmp     w10, #' '
        b.ne    2f
        add     x1, x1, #1
        subs    x2, x2, #1
        b.eq    1f
2:
        mov     x0, #1                          // stdout
        b       sys_write_all                   // tail call
1:
        ret
        .size tok_write_stdout, . - tok_write_stdout

        .bss
        .balign 64
tok_work:                                       // tok_bpe_piece: a piece longer than its room
        .skip   TOK_WORK_SLOTS * 4
g_tie_date:                                     // TIE_DATE (main.s), or 0
        .skip   8
tpl_datebuf:                                    // tpl_date
        .skip   16
g_bpe_bos:                                      // 1 + the BOS id a --raw BPE prompt starts with, 0: none
        .skip   8                               // (gg_plan: tekken; loader.s clears it)

        .data
        .balign 8
        .global g_tok_pretok
g_tok_pretok:                                   // 1 = pre-tokenize as the reference does (the default;
        .quad   1                               // --no-pretok / --pretok), as shared/tokenizer.asm
        .section .rodata
tok_u8len:                                      // UTF-8 length by the lead byte's top 4 bits
        .byte   1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4
        .bss
        .balign 8

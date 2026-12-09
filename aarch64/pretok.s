// ============================================================================
// pretok.s -- the pre-tokenizer of the Qwen tokenizers (--pretok).
//
// The reference tokenizer cuts the text into pieces before byte-level BPE,
// with the regular expression (tokenizer.json, "pre_tokenizer")
//
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}
//   | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//
// and merges never cross a piece. Qwen3.5's expression counts combining marks
// as letters: [\p{L}\p{M}]+ for \p{L}+ and \p{M} added to the classes the
// punctuation run excludes. That is this matcher with class M mapped to
// LETTER (a mark taken as the optional first character of the second
// alternative gives the same piece), which pt_class does when g_tok_marks is
// set. The loader sets it by the model's architecture (an .asmbin v3 with a
// layer table, or a GGUF file of architecture qwen35), not by the file format.
// Qwen3: marks are in no class, as before. Without this step (the engine's default,
// as upstream) code, indentation and digits can get other token ids than
// the reference gives.
//
//   pretok_next(x0 text, x1 length > 0) -> x0 = bytes of the first piece
//
// is that expression matched at the start of the text: the alternatives in
// order, each as far as a backtracking matcher takes it (derivation in
// DESIGN.md, "Pre-tokenizer"). Every position matches some alternative, so
// the pieces tile the text.
//
// With g_tok_gpt2 set (GGUF tokenizer.ggml.pre smollm or refact: SmolLM2,
// Granite) the text is cut as llama.cpp cuts it for those: every \p{N}
// alone, then GPT-2's expression on the text between them
//
//   's|'t|'re|'ve|'m|'ll|'d | ?\p{L}+ | ?\p{N}+ | ?[^\s\p{L}\p{N}]+ | \s+(?!\S) | \s+
//
// so a number ends the text that expression sees: a space before a digit is
// no prefix of it, and a run of spaces before a digit stays whole. With
// g_tok_gpt2 = 2 (tokenizer.ggml.pre granite-docling: Granite 4.2) GPT-2's
// expression alone, numbers as runs ( ?\p{N}+) like the letters. Character classes are the tables of unicode.inc
// (the reference's own). Text is UTF-8; a byte that starts no valid sequence
// is a character of its own, in no class. The reference also normalizes to
// NFC and takes special tokens out of the text first; this does neither.
//
// With g_tok_gpt4o set (a GGUF file whose tokenizer.ggml.pre is gpt-4o:
// Phi-4-mini) the expression is the gpt-4o one (o200k), matched by the
// second half of pretok_next:
//
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+C?
//   | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*C?
//   | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//
// with C = (?i:'s|'t|'re|'ve|'m|'ll|'d), in which the reference's case
// folding lets 's be "'\u017F" (long s) too. Words split at a change from
// lower to upper case; Lm, Lo and the marks belong to both halves. With
// g_tok_gpt4o = 2 (tekken, pixtral: Nemotron 3) the same without C and with
// \p{N} one digit at a time.
// ============================================================================

        .arch   armv8.2-a
        .include "constants.inc"

        .text
        .global pretok_next
        .global g_tok_marks
        .global g_tok_num3
        .global g_tok_gpt2
        .global g_tok_gpt4o

        .equ    C_OTHER,  0
        .equ    C_LETTER, 1
        .equ    C_NUMBER, 2
        .equ    C_SPACE,  3                     // whitespace other than CR, LF
        .equ    C_NL,     4                     // CR, LF
        .equ    G_UPPER,  5                     // pt_class4 (gpt-4o): \p{Lu} \p{Lt}; C_LETTER is then
        .equ    G_LOWER,  6                     // \p{Lm} \p{Lo} only (letters of both cases)
        .equ    G_MARK,   7                     // \p{M}

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// ----------------------------------------------------------------------------
// pt_class(x0 p, x1 end; p < end) -> x0 = class of the character at p, x1 =
// its bytes; w9 = its code point when x1 > 1, its byte when x1 = 1. Leaf;
// clobbers x9-x15.
// ----------------------------------------------------------------------------
pt_class:
        ldrb    w9, [x0]
        mov     x10, #1                         // bytes
        cmp     w9, #0x80
        b.lo    .Lpc_ascii
        sub     x11, x1, x0                     // bytes available
        and     w12, w9, #0xE0
        cmp     w12, #0xC0
        b.ne    1f
        cmp     x11, #2
        b.lo    .Lpc_other
        ldrb    w13, [x0, #1]
        and     w14, w13, #0xC0
        cmp     w14, #0x80
        b.ne    .Lpc_other
        and     w9, w9, #0x1F
        and     w13, w13, #0x3F
        orr     w9, w13, w9, lsl #6
        cmp     w9, #0x80                       // overlong
        b.lo    .Lpc_other1
        mov     x10, #2
        b       .Lpc_tables
1:
        and     w12, w9, #0xF0
        cmp     w12, #0xE0
        b.ne    2f
        cmp     x11, #3
        b.lo    .Lpc_other
        ldrb    w13, [x0, #1]
        ldrb    w15, [x0, #2]
        and     w14, w13, #0xC0
        cmp     w14, #0x80
        b.ne    .Lpc_other
        and     w14, w15, #0xC0
        cmp     w14, #0x80
        b.ne    .Lpc_other
        and     w9, w9, #0x0F
        and     w13, w13, #0x3F
        and     w15, w15, #0x3F
        orr     w9, w13, w9, lsl #6
        orr     w9, w15, w9, lsl #6
        cmp     w9, #0x800
        b.lo    .Lpc_other1
        mov     x10, #3
        b       .Lpc_tables
2:
        and     w12, w9, #0xF8
        cmp     w12, #0xF0
        b.ne    .Lpc_other
        cmp     x11, #4
        b.lo    .Lpc_other
        ldrb    w13, [x0, #1]
        ldrb    w15, [x0, #2]
        ldrb    w12, [x0, #3]
        and     w14, w13, #0xC0
        cmp     w14, #0x80
        b.ne    .Lpc_other
        and     w14, w15, #0xC0
        cmp     w14, #0x80
        b.ne    .Lpc_other
        and     w14, w12, #0xC0
        cmp     w14, #0x80
        b.ne    .Lpc_other
        and     w9, w9, #0x07
        and     w13, w13, #0x3F
        and     w15, w15, #0x3F
        and     w12, w12, #0x3F
        orr     w9, w13, w9, lsl #6
        orr     w9, w15, w9, lsl #6
        orr     w9, w12, w9, lsl #6
        cmp     w9, #0x10000
        b.lo    .Lpc_other1
        mov     x10, #4
        b       .Lpc_tables
.Lpc_ascii:
        cmp     w9, #'\n'
        ccmp    w9, #'\r', #4, ne
        b.eq    .Lpc_nl
        sub     w11, w9, #'\t'                  // \t \v \f (\n, \r are gone) and the space
        cmp     w11, #'\r' - '\t'
        b.ls    .Lpc_space
        cmp     w9, #' '
        b.eq    .Lpc_space
        orr     w11, w9, #0x20
        sub     w11, w11, #'a'
        cmp     w11, #25
        b.ls    .Lpc_letter
        sub     w11, w9, #'0'
        cmp     w11, #9
        b.ls    .Lpc_number
.Lpc_other1:
        mov     x10, #1
.Lpc_other:
        mov     x0, #C_OTHER
        mov     x1, x10
        ret
.Lpc_nl:
        mov     x0, #C_NL
        mov     x1, x10
        ret
.Lpc_space:
        mov     x0, #C_SPACE
        mov     x1, x10
        ret
.Lpc_letter:
        mov     x0, #C_LETTER
        mov     x1, x10
        ret
.Lpc_number:
        mov     x0, #C_NUMBER
        mov     x1, x10
        ret
.Lpc_tables:                                    // w9 = code point >= 0x80, x10 = bytes
        ADDR    x11, uc_letter
        ADDR    x12, uc_letter_end
        mov     x15, x30
        bl      pt_in
        mov     x30, x15
        cbnz    x13, .Lpc_letter
        ADDR    x11, uc_number
        ADDR    x12, uc_number_end
        bl      pt_in
        mov     x30, x15
        cbnz    x13, .Lpc_number
        ADDR    x11, uc_space
        ADDR    x12, uc_space_end
        bl      pt_in
        mov     x30, x15
        cbnz    x13, .Lpc_space
        ADDR    x11, g_tok_marks                // Qwen3.5: \p{M} with the letters
        ldr     x11, [x11]
        cbz     x11, .Lpc_other
        ADDR    x11, uc_mark
        ADDR    x12, uc_mark_end
        bl      pt_in
        mov     x30, x15
        cbnz    x13, .Lpc_letter
        b       .Lpc_other

// pt_in(w9 code point, x11 table, x12 its end) -> x13 = 1 if a range holds it.
// Binary search over {first, last} pairs. Clobbers x11-x14.
pt_in:
        sub     x12, x12, x11
        lsr     x12, x12, #3                    // ranges: [0, x12)
        mov     x13, #0                         // lo
1:
        cmp     x13, x12
        b.hs    3f
        add     x14, x13, x12
        lsr     x14, x14, #1
        add     x0, x11, x14, lsl #3
        ldp     w1, w0, [x0]                    // first, last
        cmp     w9, w1
        b.lo    2f
        cmp     w9, w0
        b.ls    4f
        add     x13, x14, #1
        b       1b
2:
        mov     x12, x14
        b       1b
3:
        mov     x13, #0
        ret
4:
        mov     x13, #1
        ret

// ----------------------------------------------------------------------------
// uint64 pretok_next(x0 text, x1 length)
// x19 = text, x20 = end, x21 = class of the first character, x22 = its bytes,
// x23 = cursor.
// ----------------------------------------------------------------------------
        .type pretok_next, %function
pretok_next:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        add     x20, x0, x1
        ADDR    x9, g_tok_gpt2
        ldr     x9, [x9]
        cbnz    x9, .Lpt_gpt2
        ADDR    x9, g_tok_gpt4o
        ldr     x9, [x9]
        cbnz    x9, .Lpg_word

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        ldrb    w9, [x19]
        cmp     w9, #'\''
        b.ne    .Lpt_word
        cmp     x1, #2
        b.lo    .Lpt_word
        ldrb    w10, [x19, #1]
        orr     w10, w10, #0x20
        mov     x0, #2
        cmp     w10, #'s'
        b.eq    .Lpt_ret
        cmp     w10, #'t'
        b.eq    .Lpt_ret
        cmp     x1, #3
        b.lo    1f
        ldrb    w11, [x19, #2]
        orr     w11, w11, #0x20
        mov     x0, #3
        mov     w12, #'e'
        cmp     w10, #'r'
        ccmp    w11, w12, #0, eq
        b.eq    .Lpt_ret
        cmp     w10, #'v'
        ccmp    w11, w12, #0, eq
        b.eq    .Lpt_ret
1:
        mov     x0, #2
        cmp     w10, #'m'
        b.eq    .Lpt_ret
        cmp     x1, #3
        b.lo    2f
        mov     x0, #3
        mov     w12, #'l'
        cmp     w10, w12
        ccmp    w11, w12, #0, eq
        b.eq    .Lpt_ret
2:
        mov     x0, #2
        cmp     w10, #'d'
        b.eq    .Lpt_ret

.Lpt_word:
        mov     x0, x19
        mov     x1, x20
        bl      pt_class
        mov     x21, x0
        mov     x22, x1
        // [^\r\n\p{L}\p{N}]?\p{L}+
        mov     x23, x19
        cmp     x21, #C_LETTER
        b.eq    3f
        cmp     x21, #C_OTHER
        ccmp    x21, #C_SPACE, #4, ne
        b.ne    .Lpt_number
        add     x23, x19, x22                   // one character that is no letter, number, CR or LF
        cmp     x23, x20
        b.hs    .Lpt_number
        mov     x0, x23
        mov     x1, x20
        bl      pt_class
        cmp     x0, #C_LETTER
        b.ne    .Lpt_number
3:
        cmp     x23, x20                        // the letters
        b.hs    4f
        mov     x0, x23
        mov     x1, x20
        bl      pt_class
        cmp     x0, #C_LETTER
        b.ne    4f
        add     x23, x23, x1
        b       3b
4:
        sub     x0, x23, x19
        b       .Lpt_ret

.Lpt_number:                                    // \p{N} (Llama 3: \p{N}{1,3}, g_tok_num3)
        mov     x0, x22
        cmp     x21, #C_NUMBER
        b.ne    .Lpt_punct
        ADDR    x9, g_tok_num3
        ldr     x9, [x9]
        cbz     x9, .Lpt_ret
        add     x23, x19, x22
        mov     x24, #2                         // up to two more
7:
        cbz     x24, 8f
        cmp     x23, x20
        b.hs    8f
        mov     x0, x23
        mov     x1, x20
        bl      pt_class
        cmp     x0, #C_NUMBER
        b.ne    8f
        add     x23, x23, x1
        sub     x24, x24, #1
        b       7b
8:
        sub     x0, x23, x19
        b       .Lpt_ret
.Lpt_punct:

        //  ?[^\s\p{L}\p{N}]+[\r\n]*
        mov     x23, x19
        ldrb    w9, [x19]
        cmp     w9, #' '
        cinc    x23, x23, eq
        mov     x24, x23                        // start of the run
5:
        cmp     x23, x20
        b.hs    6f
        mov     x0, x23
        mov     x1, x20
        bl      pt_class
        cbnz    x0, 6f
        add     x23, x23, x1
        b       5b
6:
        cmp     x23, x24
        b.eq    .Lpt_space                      // no such character: not this alternative
7:
        cmp     x23, x20
        b.hs    8f
        ldrb    w9, [x23]
        cmp     w9, #'\n'
        ccmp    w9, #'\r', #4, ne
        b.ne    8f
        add     x23, x23, #1
        b       7b
8:
        sub     x0, x23, x19
        b       .Lpt_ret

.Lpt_space:
        // The first character is whitespace. Over the whole run of it:
        //   \s*[\r\n]+   up to the last CR / LF of the run, if it has one
        //   \s+(?!\S)    else all of it at the end of the text, or all but
        //                its last character when two or more
        //   \s+          else the one character
        mov     x23, x19
        mov     x24, #0                         // end of the last CR / LF
        mov     x21, #0                         // start of the last character
9:
        cmp     x23, x20
        b.hs    11f
        mov     x0, x23
        mov     x1, x20
        bl      pt_class
        cmp     x0, #C_SPACE
        b.lo    11f
        mov     x21, x23
        add     x23, x23, x1
        cmp     x0, #C_NL
        csel    x24, x23, x24, eq
        b       9b
11:
        sub     x0, x24, x19
        cbnz    x24, .Lpt_ret
        sub     x0, x23, x19
        cmp     x23, x20
        b.hs    .Lpt_ret
        cmp     x21, x19
        b.eq    .Lpt_ret
        sub     x0, x21, x19
        b       .Lpt_ret

        // ---- smollm / refact: \p{N} alone, else GPT-2's expression up to the next \p{N} ----
.Lpt_gpt2:
        mov     x0, x19
        mov     x1, x20
        bl      pt_class
        mov     x21, x0
        mov     x22, x1
        mov     x0, x22                         // \p{N}: one character
        ADDR    x9, g_tok_gpt2                  // (2: granite-docling, numbers are runs)
        ldr     x9, [x9]
        cmp     x9, #2
        b.eq    1f
        cmp     x21, #C_NUMBER
        b.eq    .Lpt_ret
1:
        //  's|'t|'re|'ve|'m|'ll|'d (lower case only)
        ldrb    w9, [x19]
        cmp     w9, #'\''
        b.ne    2f
        sub     x10, x20, x19
        cmp     x10, #2
        b.lo    2f
        ldrb    w11, [x19, #1]
        mov     x0, #2
        cmp     w11, #'s'
        b.eq    .Lpt_ret
        cmp     w11, #'t'
        b.eq    .Lpt_ret
        cmp     w11, #'m'
        b.eq    .Lpt_ret
        cmp     w11, #'d'
        b.eq    .Lpt_ret
        cmp     x10, #3
        b.lo    2f
        ldrb    w12, [x19, #2]
        mov     x0, #3
        mov     w13, #'e'
        cmp     w11, #'r'
        ccmp    w12, w13, #0, eq
        b.eq    .Lpt_ret
        cmp     w11, #'v'
        ccmp    w12, w13, #0, eq
        b.eq    .Lpt_ret
        mov     w13, #'l'
        cmp     w11, w13
        ccmp    w12, w13, #0, eq
        b.eq    .Lpt_ret
2:
        //  ?\p{L}+ |  ?[^\s\p{L}\p{N}]+ : x23 = start of the run, x24 = its class
        mov     x23, x19
        mov     x24, x21
        ldrb    w9, [x19]
        cmp     w9, #' '
        b.ne    3f
        add     x23, x19, #1
        cmp     x23, x20
        b.hs    .Lpg_space
        mov     x0, x23
        mov     x1, x20
        bl      pt_class
        mov     x24, x0
3:
        cmp     x24, #C_LETTER
        b.eq    4f
        cmp     x24, #C_OTHER
        b.eq    4f
        cmp     x24, #C_NUMBER                  //  ?\p{N}+ (granite-docling)
        b.ne    .Lpg_space
        ADDR    x9, g_tok_gpt2
        ldr     x9, [x9]
        cmp     x9, #2
        b.ne    .Lpg_space
4:
        cmp     x23, x20                        // the run of x24's class
        b.hs    5f
        mov     x0, x23
        mov     x1, x20
        bl      pt_class
        cmp     x0, x24
        b.ne    5f
        add     x23, x23, x1
        b       4b
5:
        sub     x0, x23, x19
        b       .Lpt_ret
.Lpg_space:
        // whitespace, x21 its first character's class: over the run,
        //   \s+(?!\S)  all but the last character when two or more and
        //              something other than a number or the end follows
        //   \s+        else all of it
        mov     x23, x19
        mov     x24, #0                         // start of the last character
        mov     x22, #0                         // characters
6:
        cmp     x23, x20
        b.hs    8f
        mov     x0, x23
        mov     x1, x20
        bl      pt_class
        cmp     x0, #C_SPACE
        b.lo    7f
        mov     x24, x23
        add     x23, x23, x1
        add     x22, x22, #1
        b       6b
7:
        cmp     x0, #C_NUMBER                   // (a number ends the text: smollm, refact)
        b.ne    71f
        ADDR    x9, g_tok_gpt2
        ldr     x9, [x9]
        cmp     x9, #2
        b.ne    8f
71:
        cmp     x22, #2
        b.lo    8f
        sub     x0, x24, x19
        b       .Lpt_ret
8:
        sub     x0, x23, x19
.Lpt_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

        // ---- gpt-4o ----
        // the two word alternatives: the optional first character (a
        // character that is no letter, number, CR or LF) taken, then not
        // taken, for the first and then for the second (pg_word)
.Lpg_word:
        mov     x0, x19
        mov     x1, x20
        bl      pt_class4
        mov     x21, x0                         // class of the first character
        mov     x22, x1                         // its bytes
        mov     x24, #0                         // second alternative after that character
        cmp     x21, #C_OTHER
        ccmp    x21, #C_SPACE, #4, ne
        ccmp    x21, #G_MARK, #4, ne
        b.ne    1f
        add     x0, x19, x22
        cmp     x0, x20
        b.hs    1f
        bl      pg_word
        mov     x24, x1
        cbnz    x0, .Lpg_suffix
1:
        mov     x0, x19
        bl      pg_word
        cbnz    x0, .Lpg_suffix
        mov     x0, x24
        cbnz    x0, .Lpg_suffix
        mov     x0, x1
        cbnz    x0, .Lpg_suffix
        cmp     x21, #C_NUMBER                  // \p{N}{1,3} (g_tok_num3 is set)
        b.eq    .Lpt_number

        //  ?[^\s\p{L}\p{N}]+[\r\n/]*
        ldrb    w9, [x19]
        cmp     w9, #' '
        b.ne    2f
        add     x0, x19, #1
        bl      pg_qrun
        add     x9, x19, #1
        cmp     x0, x9
        b.hi    3f
2:
        cmp     x21, #C_OTHER
        ccmp    x21, #G_MARK, #4, ne
        b.ne    .Lpt_space                      // whitespace: as above
        mov     x0, x19
        bl      pg_qrun
3:
        cmp     x0, x20
        b.hs    4f
        ldrb    w9, [x0]
        cmp     w9, #'\n'
        ccmp    w9, #'\r', #4, ne
        mov     w10, #'/'
        ccmp    w9, w10, #4, ne
        b.ne    4f
        add     x0, x0, #1
        b       3b
4:
        sub     x0, x0, x19
        b       .Lpt_ret

        // x0 = end of the word: (?i:'s|'t|'re|'ve|'m|'ll|'d)?
.Lpg_suffix:
        ADDR    x9, g_tok_gpt4o                 // tekken (2): no contractions
        ldr     x9, [x9]
        cmp     x9, #2
        b.eq    8f
        sub     x9, x20, x0                     // bytes left
        cmp     x9, #2
        b.lo    8f
        ldrb    w10, [x0]
        cmp     w10, #'\''
        b.ne    8f
        ldrb    w10, [x0, #1]
        orr     w11, w10, #0x20
        mov     w12, #'t'
        mov     w13, #'m'
        mov     w14, #'d'
        cmp     w11, #'s'
        ccmp    w11, w12, #4, ne
        ccmp    w11, w13, #4, ne
        ccmp    w11, w14, #4, ne
        b.eq    6f
        cmp     x9, #3
        b.lo    8f
        ldrb    w12, [x0, #2]
        cmp     w10, #0xC5                      // U+017F, long s: 's by case folding
        mov     w13, #0xBF
        ccmp    w12, w13, #0, eq
        b.eq    7f
        orr     w12, w12, #0x20
        mov     w13, #'e'
        cmp     w11, #'r'
        ccmp    w12, w13, #0, eq
        b.eq    7f
        cmp     w11, #'v'
        ccmp    w12, w13, #0, eq
        b.eq    7f
        mov     w13, #'l'
        cmp     w11, w13
        ccmp    w12, w13, #0, eq
        b.ne    8f
7:
        add     x0, x0, #1
6:
        add     x0, x0, #2
8:
        sub     x0, x0, x19
        b       .Lpt_ret
        .size pretok_next, . - pretok_next

// ----------------------------------------------------------------------------
// pg_word(x0 p; p < end) -> x0 = end of the first gpt-4o word alternative
// at p, x1 = end of the second, each 0 when it does not match there.
// Its run of [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] is taken as far as it goes, then
// [\p{Ll}\p{Lm}\p{Lo}\p{M}]* (which can only start with a lower-case letter).
// The first alternative needs one character of that: if there is none, a
// backtracking matcher gives back the run's characters until the last Lm, Lo
// or mark, which then is the one. The second needs a run. x20 = end of the
// text (pretok_next's).
// pg_qrun(x0 p) -> x0 = end of the run of [^\s\p{L}\p{N}] at p.
// pt_class4(x0 p, x1 end) -> x0 = class (C_*, G_*), x1 = bytes: pt_class
// with letters split by case and the marks told apart. Clobbers x9-x17.
// ----------------------------------------------------------------------------
pg_word:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        mov     x23, x0                         // start
        mov     x21, x0                         // end of the run
        mov     x22, #0                         // end of its last Lm, Lo or mark
1:
        cmp     x21, x20
        b.hs    2f
        mov     x0, x21
        mov     x1, x20
        bl      pt_class4
        cmp     x0, #G_UPPER
        b.eq    11f
        cmp     x0, #C_LETTER
        ccmp    x0, #G_MARK, #4, ne
        b.ne    2f
        add     x22, x21, x1
11:
        add     x21, x21, x1
        b       1b
2:
        mov     x24, x21
3:
        cmp     x24, x20
        b.hs    4f
        mov     x0, x24
        mov     x1, x20
        bl      pt_class4
        cmp     x0, #G_LOWER
        ccmp    x0, #C_LETTER, #4, ne
        ccmp    x0, #G_MARK, #4, ne
        b.ne    4f
        add     x24, x24, x1
        b       3b
4:
        cmp     x24, x21
        csel    x0, x24, x22, hi
        cmp     x21, x23
        csel    x1, x24, xzr, hi
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

pg_qrun:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x21, [sp, #16]
        mov     x21, x0
1:
        cmp     x21, x20
        b.hs    2f
        mov     x0, x21
        mov     x1, x20
        bl      pt_class4
        cmp     x0, #C_OTHER
        ccmp    x0, #G_MARK, #4, ne
        b.ne    2f
        add     x21, x21, x1
        b       1b
2:
        mov     x0, x21
        ldr     x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

pt_class4:
        mov     x16, x30
        bl      pt_class
        mov     x15, x1
        cmp     x0, #C_LETTER
        b.eq    2f
        cbnz    x0, 8f                          // number, whitespace, CR / LF
        cmp     x15, #1                         // other: a mark? (valid multi-byte only)
        b.ls    8f
        ADDR    x11, uc_mark
        ADDR    x12, uc_mark_end
        bl      pt_in
        mov     x0, #C_OTHER
        cbz     x13, 8f
        mov     x0, #G_MARK
        b       8f
2:
        cmp     x15, #1
        b.hi    3f
        cmp     w9, #'a'                        // ASCII
        mov     x0, #G_UPPER
        mov     x10, #G_LOWER
        csel    x0, x10, x0, hs
        b       8f
3:
        ADDR    x11, uc_lower
        ADDR    x12, uc_lower_end
        bl      pt_in
        mov     x0, #G_LOWER
        cbnz    x13, 8f
        ADDR    x11, uc_upper
        ADDR    x12, uc_upper_end
        bl      pt_in
        mov     x0, #G_UPPER
        cbnz    x13, 8f
        mov     x0, #C_LETTER                   // Lm, Lo
8:
        mov     x1, x15
        ret     x16

        .data
        .balign 8
g_tok_marks:                                    // 1 = combining marks are letters (Qwen3.5); set at load
        .quad   0
g_tok_num3:                                     // 1 = numbers in runs of up to three (Llama 3); set at load
        .quad   0
g_tok_gpt2:                                     // 1 = digits alone, then GPT-2's expression (smollm,
                                                // refact); 2 = GPT-2's expression (granite-docling);
        .quad   0                               // set at load
g_tok_gpt4o:                                    // 1 = the gpt-4o expression (Phi-4-mini), 2 = tekken; set at load
        .quad   0

        .section .rodata
        .include "unicode.inc"

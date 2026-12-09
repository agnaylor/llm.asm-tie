; ============================================================================
; pretok.asm — the pre-tokenizer of the Qwen tokenizers (--pretok)
;
; The reference tokenizer cuts the text into pieces before byte-level BPE,
; with the regular expression (tokenizer.json, "pre_tokenizer")
;
;   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}
;   | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
;
; and merges never cross a piece. Without this step code, indentation and
; digits can get other token ids than the reference gives. Qwen3.5's
; expression counts combining marks as letters ([\p{L}\p{M}]+ for \p{L}+, and
; \p{M} excluded from the punctuation run): class M mapped to LETTER, in the
; Qwen3.5 build (-DQWEN35=1, the only x86 build that reads Qwen3.5 files).
;
;   pretok_next(rdi text, rsi length > 0) -> rax = bytes of the first piece
;
; is that expression matched at the start of the text: the alternatives in
; order, each as far as a backtracking matcher takes it. Every position
; matches some alternative, so the pieces tile the text. Character classes
; are the tables of unicode.inc (the reference's own). Text is UTF-8; a byte
; that starts no valid sequence is a character of its own, in no class. The
; reference also normalizes to NFC and takes special tokens out of the text
; first; this does neither. Same pieces as aarch64/pretok.s. Llama 3's
; expression (a llama-bpe GGUF file, g_tok_num3) takes \p{N}{1,3} for \p{N}.
;
; With g_tok_gpt2 set (GGUF tokenizer.ggml.pre smollm or refact: SmolLM2,
; Granite) the text is cut as llama.cpp cuts it for those: every \p{N}
; alone, then GPT-2's expression on the text between them
;
;   's|'t|'re|'ve|'m|'ll|'d | ?\p{L}+ | ?\p{N}+ | ?[^\s\p{L}\p{N}]+ | \s+(?!\S) | \s+
;
; so a number ends the text that expression sees: a space before a digit is
; no prefix of it, and a run of spaces before a digit stays whole. With
; g_tok_gpt2 = 2 (tokenizer.ggml.pre granite-docling: Granite 4.2) GPT-2's
; expression alone, numbers as runs ( ?\p{N}+) like the letters.
;
; With g_tok_gpt4o set (GGUF tokenizer.ggml.pre gpt-4o: Phi-4-mini) the
; expression is the gpt-4o one (o200k), as aarch64/pretok.s matches it:
;
;   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+C?
;   | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*C?
;   | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
;
; with C = (?i:'s|'t|'re|'ve|'m|'ll|'d), in which the reference's case
; folding lets 's be "'\u017F" (long s) too. Words split at a change from
; lower to upper case; Lm, Lo and the marks belong to both halves.
; ============================================================================

bits 64
default rel

%define C_OTHER     0
%define C_LETTER    1
%define C_NUMBER    2
%define C_SPACE     3                   ; whitespace other than CR, LF
%define C_NL        4                   ; CR, LF
%define G_UPPER     5                   ; pt_class4 (gpt-4o): \p{Lu} \p{Lt}; C_LETTER is then
%define G_LOWER     6                   ; \p{Lm} \p{Lo} only (letters of both cases)
%define G_MARK      7                   ; \p{M}

section .text

global pretok_next
%ifndef QWEN35
global g_tok_num3
global g_tok_gpt2
global g_tok_gpt4o
%else
global pt_nomarks
%endif

; ----------------------------------------------------------------------------
; pt_class(rdi p, rsi end; p < end) -> rax = class of the character at p,
; rdx = its bytes; r9d = its code point when rdx > 1, its byte when rdx = 1.
; Leaf; clobbers rcx, r8-r11.
; ----------------------------------------------------------------------------
pt_class:
    movzx   r9d, byte [rdi]
    mov     edx, 1                      ; bytes
    cmp     r9d, 0x80
    jb      .ascii
    mov     r8, rsi
    sub     r8, rdi                     ; bytes available
    mov     eax, r9d
    and     eax, 0xE0
    cmp     eax, 0xC0
    jne     .three
    cmp     r8, 2
    jb      .other
    movzx   ecx, byte [rdi + 1]
    mov     eax, ecx
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .other
    and     r9d, 0x1F
    and     ecx, 0x3F
    shl     r9d, 6
    or      r9d, ecx
    cmp     r9d, 0x80                   ; overlong
    jb      .other
    mov     edx, 2
    jmp     .tables
.three:
    mov     eax, r9d
    and     eax, 0xF0
    cmp     eax, 0xE0
    jne     .four
    cmp     r8, 3
    jb      .other
    movzx   ecx, byte [rdi + 1]
    movzx   r10d, byte [rdi + 2]
    mov     eax, ecx
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .other
    mov     eax, r10d
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .other
    and     r9d, 0x0F
    and     ecx, 0x3F
    and     r10d, 0x3F
    shl     r9d, 6
    or      r9d, ecx
    shl     r9d, 6
    or      r9d, r10d
    cmp     r9d, 0x800
    jb      .other
    mov     edx, 3
    jmp     .tables
.four:
    mov     eax, r9d
    and     eax, 0xF8
    cmp     eax, 0xF0
    jne     .other
    cmp     r8, 4
    jb      .other
    movzx   ecx, byte [rdi + 1]
    movzx   r10d, byte [rdi + 2]
    movzx   r11d, byte [rdi + 3]
    mov     eax, ecx
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .other
    mov     eax, r10d
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .other
    mov     eax, r11d
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .other
    and     r9d, 0x07
    and     ecx, 0x3F
    and     r10d, 0x3F
    and     r11d, 0x3F
    shl     r9d, 6
    or      r9d, ecx
    shl     r9d, 6
    or      r9d, r10d
    shl     r9d, 6
    or      r9d, r11d
    cmp     r9d, 0x10000
    jb      .other
    mov     edx, 4
    jmp     .tables
.ascii:
    cmp     r9d, 10
    je      .nl
    cmp     r9d, 13
    je      .nl
    lea     eax, [r9 - 9]               ; \t \v \f (\n, \r are gone) and the space
    cmp     eax, 4
    jbe     .space
    cmp     r9d, ' '
    je      .space
    mov     eax, r9d
    or      eax, 0x20
    sub     eax, 'a'
    cmp     eax, 25
    jbe     .letter
    lea     eax, [r9 - '0']
    cmp     eax, 9
    jbe     .number
.other:
    xor     eax, eax                    ; C_OTHER
    ret
.nl:
    mov     eax, C_NL
    ret
.space:
    mov     eax, C_SPACE
    ret
.letter:
    mov     eax, C_LETTER
    ret
.number:
    mov     eax, C_NUMBER
    ret
.tables:                                ; r9d = code point >= 0x80, rdx = bytes
    lea     r10, [rel uc_letter]
    lea     r11, [rel uc_letter_end]
    call    pt_in
    jc      .letter
    lea     r10, [rel uc_number]
    lea     r11, [rel uc_number_end]
    call    pt_in
    jc      .number
    lea     r10, [rel uc_space]
    lea     r11, [rel uc_space_end]
    call    pt_in
    jc      .space
%ifdef QWEN35
    cmp     byte [rel pt_nomarks], 0    ; (a qwen3next GGUF file: Qwen3's expression)
    jne     .other
    lea     r10, [rel uc_mark]          ; Qwen3.5: \p{M} with the letters
    lea     r11, [rel uc_mark_end]
    call    pt_in
    jc      .letter
%endif
    jmp     .other

; pt_in(r9d code point, r10 table, r11 its end) -> CF = 1 if a range holds it.
; Binary search over {first, last} pairs. Clobbers rcx, r8, r11.
pt_in:
    sub     r11, r10
    shr     r11, 3                      ; ranges: [0, r11)
    xor     ecx, ecx                    ; lo
.lp:
    cmp     rcx, r11
    jae     .no
    lea     r8, [rcx + r11]
    shr     r8, 1
    cmp     r9d, [r10 + r8*8]
    jb      .left
    cmp     r9d, [r10 + r8*8 + 4]
    jbe     .yes
    lea     rcx, [r8 + 1]
    jmp     .lp
.left:
    mov     r11, r8
    jmp     .lp
.no:
    clc
    ret
.yes:
    stc
    ret

; ----------------------------------------------------------------------------
; uint64 pretok_next(const uint8 *text, uint64 len)
; rbx = text, rbp = end, r12 = class of the first character, r13 = its bytes,
; r14 = cursor, r15 = scratch position.
; ----------------------------------------------------------------------------
pretok_next:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    lea     rbp, [rdi + rsi]
%ifndef QWEN35
    cmp     qword [rel g_tok_gpt2], 0
    jne     .gpt2
    cmp     qword [rel g_tok_gpt4o], 0
    jne     .g4
%endif

    ; (?i:'s|'t|'re|'ve|'m|'ll|'d)
    cmp     byte [rbx], 0x27
    jne     .word
    cmp     rsi, 2
    jb      .word
    movzx   ecx, byte [rbx + 1]
    or      ecx, 0x20
    mov     eax, 2
    cmp     ecx, 's'
    je      .ret
    cmp     ecx, 't'
    je      .ret
    cmp     rsi, 3
    jb      .c_m
    movzx   edx, byte [rbx + 2]
    or      edx, 0x20
    mov     eax, 3
    cmp     ecx, 'r'
    jne     .c_v
    cmp     edx, 'e'
    je      .ret
.c_v:
    cmp     ecx, 'v'
    jne     .c_m
    cmp     edx, 'e'
    je      .ret
.c_m:
    mov     eax, 2
    cmp     ecx, 'm'
    je      .ret
    cmp     rsi, 3
    jb      .c_d
    mov     eax, 3
    cmp     ecx, 'l'
    jne     .c_d
    cmp     edx, 'l'
    je      .ret
.c_d:
    mov     eax, 2
    cmp     ecx, 'd'
    je      .ret

.word:
    mov     rdi, rbx
    mov     rsi, rbp
    call    pt_class
    mov     r12, rax
    mov     r13, rdx
    ; [^\r\n\p{L}\p{N}]?\p{L}+
    mov     r14, rbx
    cmp     r12, C_LETTER
    je      .letters
    cmp     r12, C_OTHER
    je      .lead
    cmp     r12, C_SPACE
    jne     .number
.lead:
    lea     r14, [rbx + r13]            ; one character that is no letter, number, CR or LF
    cmp     r14, rbp
    jae     .number
    mov     rdi, r14
    mov     rsi, rbp
    call    pt_class
    cmp     rax, C_LETTER
    jne     .number
.letters:
    cmp     r14, rbp
    jae     .letters_done
    mov     rdi, r14
    mov     rsi, rbp
    call    pt_class
    cmp     rax, C_LETTER
    jne     .letters_done
    add     r14, rdx
    jmp     .letters
.letters_done:
    mov     rax, r14
    sub     rax, rbx
    jmp     .ret

.number:                                ; \p{N} (Llama 3: \p{N}{1,3}, g_tok_num3)
    mov     rax, r13
    cmp     r12, C_NUMBER
%ifdef QWEN35
    je      .ret
%else
    jne     .not_number
    cmp     qword [rel g_tok_num3], 0
    je      .ret
    lea     r14, [rbx + r13]
    mov     r15d, 2                     ; up to two more
.num3:
    test    r15d, r15d
    jz      .num3_done
    cmp     r14, rbp
    jae     .num3_done
    mov     rdi, r14
    mov     rsi, rbp
    call    pt_class
    cmp     rax, C_NUMBER
    jne     .num3_done
    add     r14, rdx
    dec     r15d
    jmp     .num3
.num3_done:
    mov     rax, r14
    sub     rax, rbx
    jmp     .ret
.not_number:
%endif

    ;  ?[^\s\p{L}\p{N}]+[\r\n]*
    mov     r14, rbx
    cmp     byte [rbx], ' '
    jne     .punct
    inc     r14
.punct:
    mov     r15, r14                    ; start of the run
.punct_lp:
    cmp     r14, rbp
    jae     .punct_end
    mov     rdi, r14
    mov     rsi, rbp
    call    pt_class
    test    rax, rax
    jnz     .punct_end
    add     r14, rdx
    jmp     .punct_lp
.punct_end:
    cmp     r14, r15
    je      .space                      ; no such character: not this alternative
.punct_nl:
    cmp     r14, rbp
    jae     .punct_done
    mov     al, [r14]
    cmp     al, 10
    je      .punct_nl1
    cmp     al, 13
    jne     .punct_done
.punct_nl1:
    inc     r14
    jmp     .punct_nl
.punct_done:
    mov     rax, r14
    sub     rax, rbx
    jmp     .ret

.space:
    ; The first character is whitespace. Over the whole run of it:
    ;   \s*[\r\n]+   up to the last CR / LF of the run, if it has one
    ;   \s+(?!\S)    else all of it at the end of the text, or all but
    ;                its last character when two or more
    ;   \s+          else the one character
    mov     r14, rbx
    xor     r15d, r15d                  ; end of the last CR / LF
    xor     r12d, r12d                  ; start of the last character
.space_lp:
    cmp     r14, rbp
    jae     .space_end
    mov     rdi, r14
    mov     rsi, rbp
    call    pt_class
    cmp     rax, C_SPACE
    jb      .space_end
    mov     r12, r14
    add     r14, rdx
    cmp     rax, C_NL
    jne     .space_lp
    mov     r15, r14
    jmp     .space_lp
.space_end:
    mov     rax, r15
    sub     rax, rbx
    test    r15, r15
    jnz     .ret
    mov     rax, r14
    sub     rax, rbx
    cmp     r14, rbp
    jae     .ret
    cmp     r12, rbx
    je      .ret
    mov     rax, r12
    sub     rax, rbx
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifndef QWEN35
    ; ---- smollm / refact: \p{N} alone, else GPT-2's expression up to the next \p{N} ----
.gpt2:
    mov     rdi, rbx
    mov     rsi, rbp
    call    pt_class
    mov     r12, rax                    ; class of the first character
    mov     rax, rdx                    ; \p{N}: one character
    cmp     qword [rel g_tok_gpt2], 2   ; (2: granite-docling, numbers are runs)
    je      .g_apos
    cmp     r12, C_NUMBER
    je      .ret
.g_apos:
    ;  's|'t|'re|'ve|'m|'ll|'d (lower case only)
    cmp     byte [rbx], 0x27
    jne     .g_run
    mov     r10, rbp
    sub     r10, rbx
    cmp     r10, 2
    jb      .g_run
    movzx   ecx, byte [rbx + 1]
    mov     eax, 2
    cmp     ecx, 's'
    je      .ret
    cmp     ecx, 't'
    je      .ret
    cmp     ecx, 'm'
    je      .ret
    cmp     ecx, 'd'
    je      .ret
    cmp     r10, 3
    jb      .g_run
    movzx   edx, byte [rbx + 2]
    mov     eax, 3
    cmp     ecx, 'r'
    jne     .g_c1
    cmp     edx, 'e'
    je      .ret
.g_c1:
    cmp     ecx, 'v'
    jne     .g_c2
    cmp     edx, 'e'
    je      .ret
.g_c2:
    cmp     ecx, 'l'
    jne     .g_run
    cmp     edx, 'l'
    je      .ret
.g_run:
    ;  ?\p{L}+ |  ?[^\s\p{L}\p{N}]+ : r14 = end of the run so far, r15 = its class
    mov     r14, rbx
    mov     r15, r12
    cmp     byte [rbx], ' '
    jne     .g_cls
    lea     r14, [rbx + 1]
    cmp     r14, rbp
    jae     .g_space
    mov     rdi, r14
    mov     rsi, rbp
    call    pt_class
    mov     r15, rax
.g_cls:
    cmp     r15, C_LETTER
    je      .g_lp
    cmp     r15, C_OTHER
    je      .g_lp
    cmp     r15, C_NUMBER               ;  ?\p{N}+ (granite-docling)
    jne     .g_space
    cmp     qword [rel g_tok_gpt2], 2
    jne     .g_space
.g_lp:
    cmp     r14, rbp
    jae     .g_end
    mov     rdi, r14
    mov     rsi, rbp
    call    pt_class
    cmp     rax, r15
    jne     .g_end
    add     r14, rdx
    jmp     .g_lp
.g_end:
    mov     rax, r14
    sub     rax, rbx
    jmp     .ret
.g_space:
    ; whitespace: over the run,
    ;   \s+(?!\S)  all but the last character when two or more and
    ;              something other than a number or the end follows
    ;   \s+        else all of it
    mov     r14, rbx                    ; cursor
    xor     r15d, r15d                  ; start of the last character
    xor     r13d, r13d                  ; characters
.gs_lp:
    cmp     r14, rbp
    jae     .gs_all
    mov     rdi, r14
    mov     rsi, rbp
    call    pt_class
    cmp     rax, C_SPACE
    jb      .gs_end
    mov     r15, r14
    add     r14, rdx
    inc     r13
    jmp     .gs_lp
.gs_end:
    cmp     rax, C_NUMBER               ; (a number ends the text: smollm, refact)
    jne     .gs_two
    cmp     qword [rel g_tok_gpt2], 2
    jne     .gs_all
.gs_two:
    cmp     r13, 2
    jb      .gs_all
    mov     rax, r15
    sub     rax, rbx
    jmp     .ret
.gs_all:
    mov     rax, r14
    sub     rax, rbx
    jmp     .ret

    ; ---- gpt-4o ----
    ; the two word alternatives: the optional first character (a character
    ; that is no letter, number, CR or LF) taken, then not taken, for the
    ; first and then for the second (pg_word)
.g4:
    mov     rdi, rbx
    mov     rsi, rbp
    call    pt_class4
    mov     r12, rax                    ; class of the first character
    mov     r13, rdx                    ; its bytes
    xor     r15d, r15d                  ; second alternative after that character
    cmp     r12, C_OTHER
    je      .g4_lead
    cmp     r12, C_SPACE
    je      .g4_lead
    cmp     r12, G_MARK
    jne     .g4_plain
.g4_lead:
    lea     rdi, [rbx + r13]
    cmp     rdi, rbp
    jae     .g4_plain
    call    pg_word
    mov     r15, rdx
    test    rax, rax
    jnz     .g4_suffix
.g4_plain:
    mov     rdi, rbx
    call    pg_word
    test    rax, rax
    jnz     .g4_suffix
    mov     rax, r15
    test    rax, rax
    jnz     .g4_suffix
    mov     rax, rdx
    test    rax, rax
    jnz     .g4_suffix
    cmp     r12, C_NUMBER               ; \p{N}{1,3} (g_tok_num3 is set)
    je      .number

    ;  ?[^\s\p{L}\p{N}]+[\r\n/]*
    cmp     byte [rbx], ' '
    jne     .g4_p2
    lea     rdi, [rbx + 1]
    call    pg_qrun
    lea     rcx, [rbx + 1]
    cmp     rax, rcx
    ja      .g4_p3
.g4_p2:
    cmp     r12, C_OTHER
    je      .g4_pq
    cmp     r12, G_MARK
    jne     .space                      ; whitespace: as above
.g4_pq:
    mov     rdi, rbx
    call    pg_qrun
.g4_p3:
    cmp     rax, rbp
    jae     .g4_p4
    movzx   ecx, byte [rax]
    cmp     ecx, 10
    je      .g4_p5
    cmp     ecx, 13
    je      .g4_p5
    cmp     ecx, '/'
    jne     .g4_p4
.g4_p5:
    inc     rax
    jmp     .g4_p3
.g4_p4:
    sub     rax, rbx
    jmp     .ret

    ; rax = end of the word: (?i:'s|'t|'re|'ve|'m|'ll|'d)?
.g4_suffix:
    cmp     qword [rel g_tok_gpt4o], 2  ; tekken (2): no contractions
    je      .g4_s0
    mov     rcx, rbp
    sub     rcx, rax                    ; bytes left
    cmp     rcx, 2
    jb      .g4_s0
    cmp     byte [rax], 0x27
    jne     .g4_s0
    movzx   r8d, byte [rax + 1]
    mov     r9d, r8d
    or      r9d, 0x20
    cmp     r9d, 's'
    je      .g4_s2
    cmp     r9d, 't'
    je      .g4_s2
    cmp     r9d, 'm'
    je      .g4_s2
    cmp     r9d, 'd'
    je      .g4_s2
    cmp     rcx, 3
    jb      .g4_s0
    movzx   r10d, byte [rax + 2]
    cmp     r8d, 0xC5                   ; U+017F, long s: 's by case folding
    jne     .g4_re
    cmp     r10d, 0xBF
    je      .g4_s3
.g4_re:
    or      r10d, 0x20
    cmp     r10d, 'e'
    jne     .g4_ll
    cmp     r9d, 'r'
    je      .g4_s3
    cmp     r9d, 'v'
    je      .g4_s3
.g4_ll:
    cmp     r9d, 'l'
    jne     .g4_s0
    cmp     r10d, 'l'
    jne     .g4_s0
.g4_s3:
    inc     rax
.g4_s2:
    add     rax, 2
.g4_s0:
    sub     rax, rbx
    jmp     .ret

; ----------------------------------------------------------------------------
; pg_word(rdi p; p < end) -> rax = end of the first gpt-4o word alternative
; at p, rdx = end of the second, each 0 when it does not match there. Its
; run of [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] is taken as far as it goes, then
; [\p{Ll}\p{Lm}\p{Lo}\p{M}]* (which can only start with a lower-case letter).
; The first alternative needs one character of that: if there is none, a
; backtracking matcher gives back the run's characters until the last Lm, Lo
; or mark, which then is the one. The second needs a run. rbp = end of the
; text (pretok_next's). Keeps rbx, rbp, r12-r15.
; pg_qrun(rdi p) -> rax = end of the run of [^\s\p{L}\p{N}] at p.
; pt_class4(rdi p, rsi end) -> rax = class (C_*, G_*), rdx = bytes: pt_class
; with letters split by case and the marks told apart. Clobbers rcx, r8-r11.
; ----------------------------------------------------------------------------
pg_word:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; start
    mov     r13, rdi                    ; end of the run
    xor     r14d, r14d                  ; end of its last Lm, Lo or mark
.run:
    cmp     r13, rbp
    jae     .run_done
    mov     rdi, r13
    mov     rsi, rbp
    call    pt_class4
    cmp     rax, G_UPPER
    je      .run_adv
    cmp     rax, C_LETTER
    je      .run_both
    cmp     rax, G_MARK
    jne     .run_done
.run_both:
    lea     r14, [r13 + rdx]
.run_adv:
    add     r13, rdx
    jmp     .run
.run_done:
    mov     r15, r13
.low:
    cmp     r15, rbp
    jae     .low_done
    mov     rdi, r15
    mov     rsi, rbp
    call    pt_class4
    cmp     rax, G_LOWER
    je      .low_adv
    cmp     rax, C_LETTER
    je      .low_adv
    cmp     rax, G_MARK
    jne     .low_done
.low_adv:
    add     r15, rdx
    jmp     .low
.low_done:
    mov     rax, r14
    cmp     r15, r13
    cmova   rax, r15
    xor     edx, edx
    cmp     r13, r12
    cmova   rdx, r15
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

pg_qrun:
    push    r12
    mov     r12, rdi
.lp:
    cmp     r12, rbp
    jae     .done
    mov     rdi, r12
    mov     rsi, rbp
    call    pt_class4
    cmp     rax, C_OTHER
    je      .adv
    cmp     rax, G_MARK
    jne     .done
.adv:
    add     r12, rdx
    jmp     .lp
.done:
    mov     rax, r12
    pop     r12
    ret

pt_class4:
    call    pt_class
    cmp     eax, C_LETTER
    je      .letter
    test    eax, eax
    jnz     .ret                        ; number, whitespace, CR / LF
    cmp     rdx, 1                      ; other: a mark? (valid multi-byte only)
    jbe     .ret
    lea     r10, [rel uc_mark]
    lea     r11, [rel uc_mark_end]
    call    pt_in
    mov     eax, C_OTHER
    jnc     .ret
    mov     eax, G_MARK
.ret:
    ret
.letter:
    cmp     rdx, 1
    ja      .uni
    mov     eax, G_UPPER                ; ASCII
    cmp     r9d, 'a'
    jb      .ret
    mov     eax, G_LOWER
    ret
.uni:
    lea     r10, [rel uc_lower]
    lea     r11, [rel uc_lower_end]
    call    pt_in
    mov     eax, G_LOWER
    jc      .ret
    lea     r10, [rel uc_upper]
    lea     r11, [rel uc_upper_end]
    call    pt_in
    mov     eax, G_UPPER
    jc      .ret
    mov     eax, C_LETTER               ; Lm, Lo
    ret
%endif

%ifndef QWEN35
section .data
align 8
g_tok_num3:     dq 0                    ; 1 = numbers in runs of up to three (Llama 3); set at load
g_tok_gpt2:     dq 0                    ; 1 = digits alone, then GPT-2's expression (smollm, refact);
                                        ; 2 = GPT-2's expression (granite-docling); set at load
g_tok_gpt4o:    dq 0                    ; 1 = the gpt-4o expression (Phi-4-mini), 2 = tekken; set at load
%else
section .data
align 8
pt_nomarks:     dq 0                    ; 1 = marks are no letters (a qwen3next GGUF file: Qwen3's
                                        ; expression); set at load
%endif

section .rodata

%include "unicode.inc"

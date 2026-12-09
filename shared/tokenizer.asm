; ============================================================================
; tokenizer.asm — Pure x86-64 BPE Encoder, UTF-8 Decoder & Qwen3 Chat Template
;
; Uses the pre-built Fibonacci-hashed open-addressing merge table directly
; from the mmap'd .asmbin file (zero heap allocations, zero libc).
;
; A Llama 3 / Qwen2 GGUF file (arch.asm, default Linux build): llama-bpe's
; ignore_merges (tok_whole) and the file's chat template (tok_tpl_chat,
; tok_tpl_close: g_tpl_seq) in place of the built-in Qwen3 one. A Mistral
; v0.3 file (tokenizer.ggml.model llama): SentencePiece (tok_spm, g_spm), as
; aarch64/tokenizer.s.
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_ctx
extern sys_write_all
extern str_len

section .text

global tok_encode_bpe
global tok_build_chat_prompt
%ifndef BARE_METAL
global g_tok_pretok
global g_bpe_bos
extern pretok_next
%endif
global tok_write_stdout
%if ARCH_GG
global tok_tpl_close
%if ARCH_GG
global tpl_date
global g_tie_date
extern sys_clock_real_s
%endif
extern g_tok_whole
extern g_tok_tpl
extern g_tpl_seq
extern g_tpl_force
extern g_chat_pos
extern g_spm
%endif

; ----------------------------------------------------------------------------
; uint64 tok_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
; rdi = text, rsi = len, rdx = out_toks, rcx = max_toks -> rax = n_tokens
; The text cut into the pieces of the reference tokenizer's pre-tokenizer
; (pretok.asm), each encoded by itself: merges do not cross a piece. With
; --no-pretok (g_tok_pretok = 0), and in the bare-metal kernel, the text is
; one piece. All of the text or nothing: rax = TOK_TOO_LONG (-1) when its
; tokens do not fit in max_toks. SentencePiece: the text as one piece, no
; space in front.
; ----------------------------------------------------------------------------
tok_encode_bpe:
%if ARCH_GG
    cmp     qword [rel g_spm + SPM_ON], 0
    je      .not_spm
    xor     r8d, r8d
    jmp     tok_spm_frag
.not_spm:
%endif
%ifndef BARE_METAL
    cmp     qword [rel g_tok_pretok], 0
    je      tok_bpe_piece
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi                    ; text
    mov     rbp, rsi                    ; bytes left
    mov     r12, rdx                    ; out_toks
    mov     r13, rcx                    ; max_toks
    xor     r14d, r14d                  ; tokens so far
.pt_lp:
    test    rbp, rbp
    jz      .pt_done
    mov     rdi, rbx
    mov     rsi, rbp
    call    pretok_next
    mov     r15, rax                    ; bytes of the piece
%if ARCH_GG
    cmp     qword [rel g_tok_whole], 0  ; llama-bpe: a piece that is a token
    je      .pt_bpe
    mov     rdi, rbx
    mov     rsi, r15
    call    tok_whole
    test    rax, rax
    js      .pt_bpe
    cmp     r14, r13                    ; room for it?
    jae     .pt_full
    mov     [r12 + r14*4], eax
    inc     r14
    jmp     .pt_next
.pt_bpe:
%endif
    mov     rdi, rbx
    mov     rsi, r15
    lea     rdx, [r12 + r14*4]
    mov     rcx, r13
    sub     rcx, r14                    ; room left (0 when full: any piece is too long)
    call    tok_bpe_piece
    test    rax, rax
    js      .pt_long
    add     r14, rax
.pt_next:
    add     rbx, r15
    sub     rbp, r15
    jmp     .pt_lp
.pt_full:
    mov     rax, TOK_TOO_LONG
.pt_long:
    mov     r14, rax                    ; TOK_TOO_LONG
.pt_done:
    mov     rax, r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; The byte-level BPE of one piece: same arguments and result.
; The merges start from one token per byte, in out_toks when the piece has no
; more bytes than max_toks. A longer piece is merged in tok_work (TOK_WORK_SLOTS)
; by the same loop, and its tokens are copied to out_toks if they fit: the same
; ids as with room for every byte, since the merges never look at the room.
; TOK_TOO_LONG when they do not fit (or the piece is longer than tok_work).
tok_bpe_piece:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     qword [rsp], 0              ; 0: merged in out_toks
    mov     [rsp + 8], rdx              ; out_toks
    mov     [rsp + 16], rcx             ; max_toks

    test    rsi, rsi
    jz      .ret_zero
    mov     r15, rdx                    ; tokens: out_toks
    cmp     rsi, rcx
    jbe     .len_ok
%ifdef BARE_METAL
    mov     rsi, rcx                    ; the kernel's lines (1 KiB) never get here
    test    rsi, rsi
    jz      .ret_zero
%else
    cmp     rsi, TOK_WORK_SLOTS
    ja      .too_long
    lea     r15, [rel tok_work]         ; tokens: tok_work
    mov     qword [rsp], 1
%endif
.len_ok:
    lea     r12, [rel g_ctx]
    mov     r8,  [r12 + CTX_B2T_PTR]    ; uint32 byte_to_tok[256]
    mov     r13, [r12 + CTX_HT_PTR]     ; MergeEntry[524288]
    mov     r14, [r12 + CTX_HT_MASK]    ; 524287
    mov     rbx, rsi                    ; n = len

    ; Step 1: map each raw UTF-8 byte -> single-byte base token ID
    xor     eax, eax
.map_lp:
    cmp     rax, rbx
    jae     .bpe_loop
    movzx   ecx, byte [rdi + rax]
    mov     ecx, [r8 + rcx*4]
    mov     [r15 + rax*4], ecx
    inc     rax
    jmp     .map_lp

    ; Step 2: Greedy lowest-rank BPE merge loop
.bpe_loop:
    cmp     rbx, 2
    jb      .done

    mov     ebp, HT_EMPTY_RANK          ; best_rank = 0xFFFFFFFF
    mov     r9, -1                      ; best_idx = -1
    xor     r10d, r10d                  ; best_merged = 0

    lea     r11, [rbx - 1]              ; limit = n - 1
    xor     ecx, ecx                    ; i = 0
    mov     rsi, FIB_MULT_64            ; Fibonacci multiplier
.scan_lp:
    cmp     rcx, r11
    jae     .scan_done

    ; key = ((uint64)toks[i] << 32) | toks[i + 1]
    mov     eax, [r15 + rcx*4]
    shl     rax, 32
    mov     edx, [r15 + rcx*4 + 4]
    or      rax, rdx                    ; rax = key

    ; slot = (key * FIB_MULT_64) >> 45
    mov     rdx, rax
    imul    rdx, rsi
    shr     rdx, HT_SHIFT

.probe_lp:
    mov     rdi, rdx
    shl     rdi, 4                      ; slot * 16 bytes
    mov     r8d, [r13 + rdi + HT_RANK]
    cmp     r8d, HT_EMPTY_RANK
    je      .scan_next                  ; empty slot -> pair not in merge table
    cmp     [r13 + rdi + HT_KEY], rax
    je      .found_pair
    inc     rdx
    and     rdx, r14                    ; (slot + 1) & ht_mask
    jmp     .probe_lp

.found_pair:
    cmp     r8d, ebp                    ; rank < best_rank?
    jae     .scan_next
    mov     ebp, r8d
    mov     r9, rcx
    mov     r10d, [r13 + rdi + HT_MERGED]

.scan_next:
    inc     rcx
    jmp     .scan_lp

.scan_done:
    cmp     r9, 0
    jl      .done                       ; no mergeable pair found!

    ; Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
    mov     [r15 + r9*4], r10d
    lea     rcx, [r9 + 1]
    lea     rdx, [rbx - 1]
.shift_lp:
    cmp     rcx, rdx
    jae     .shift_done
    mov     eax, [r15 + rcx*4 + 4]
    mov     [r15 + rcx*4], eax
    inc     rcx
    jmp     .shift_lp
.shift_done:
    dec     rbx
    jmp     .bpe_loop

.ret_zero:
    xor     eax, eax
    jmp     .exit
.done:
    ; a byte without a token (-1 in the byte table: some GGUF vocabularies,
    ; gg_tokenizer) merges with nothing and is dropped, as llama.cpp and the
    ; reference tokenizer drop it
    xor     ecx, ecx                    ; read
    xor     edx, edx                    ; written
.drop:
    cmp     rcx, rbx
    jae     .drop_done
    mov     eax, [r15 + rcx*4]
    inc     rcx
    cmp     eax, -1
    je      .drop
    mov     [r15 + rdx*4], eax
    inc     rdx
    jmp     .drop
.drop_done:
    mov     rax, rdx
%ifndef BARE_METAL
    cmp     qword [rsp], 0
    je      .exit
    cmp     rax, [rsp + 16]
    ja      .too_long
    mov     rdi, [rsp + 8]              ; tok_work -> out_toks
    mov     rsi, r15
    mov     rcx, rax
    rep     movsd
    jmp     .exit
.too_long:
    mov     rax, TOK_TOO_LONG
%endif
.exit:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
;                              uint64 max_toks, int raw_mode, int think_mode)
; rdi = prompt, rsi = out_toks, rdx = max_toks, rcx = raw_mode, r8 = think_mode
; Returns total number of tokens written to out_toks, or TOK_TOO_LONG (-1)
; when the prompt does not fit.
; ----------------------------------------------------------------------------
tok_build_chat_prompt:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned

    mov     r12, rdi                    ; prompt
    mov     r13, rsi                    ; out_toks
    mov     r14, rdx                    ; max_toks
    mov     r15, rcx                    ; raw_mode
    mov     rbx, r8                     ; think_mode

    mov     rdi, r12
    call    str_len                     ; rax = prompt byte length

    test    r15, r15
    jz      .chat_mode

    ; Raw mode: encode prompt directly without chat tags
%if ARCH_GG
    mov     qword [rel g_spm + SPM_STRIP], 0 ; SentencePiece: BOS, a space in front,
    cmp     qword [rel g_spm + SPM_ON], 0   ; the reply keeps its first space
    je      .raw_bpe
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
    call    tok_spm_raw
    jmp     .done
.raw_bpe:
%endif
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
    mov     r8, [rel g_bpe_bos]         ; tekken (Nemotron 3): the BOS first
    test    r8, r8
    jz      .raw_enc
    test    rcx, rcx
    jz      .raw_enc
    dec     r8d
    mov     [rdx], r8d
    add     rdx, 4
    dec     rcx
    call    tok_encode_bpe
    test    rax, rax
    js      .done
    inc     rax
    jmp     .done
.raw_enc:
    call    tok_encode_bpe
    jmp     .done

.chat_mode:
%if ARCH_GG
    cmp     qword [rel g_tok_tpl], 0    ; a llama / qwen2 GGUF file: its template
    je      .qwen_tpl
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
    call    tok_tpl_chat
    mov     rcx, [rel g_spm + SPM_ON]   ; SentencePiece: the reply's first piece
    xor     edx, edx                    ; loses its leading space (llama.cpp's detokenizer);
    cmp     qword [rel g_spm + SPM_RANK], 0 ; not gemma4's, which has no space prefix
    cmovne  rcx, rdx
    mov     [rel g_spm + SPM_STRIP], rcx
    jmp     .done
.qwen_tpl:
%endif
%ifdef QWEN35
    ; Template ids come from g_ctx (header-driven; Qwen3 legacy ids when the header fields are 0)
    lea     r15, [rel g_ctx]            ; raw_mode no longer needed
%endif
    ; Prefix: <|im_start|> user \n  (3 tokens)
%ifdef QWEN35
    mov     edx, [r15 + CTX_TOK_IM_START]
    mov     [r13 + 0], edx
    mov     edx, [r15 + CTX_TOK_USER]
    mov     [r13 + 4], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + 8], edx
%else
    mov     dword [r13 + 0], TOK_IM_START
    mov     dword [r13 + 4], TOK_USER
    mov     dword [r13 + 8], TOK_NL
%endif

    ; Encode user message into out_toks + 3
    mov     rdi, r12
    mov     rsi, rax
    lea     rdx, [r13 + 12]
    lea     rcx, [r14 - 16]
    call    tok_encode_bpe
    test    rax, rax
    js      .done                       ; TOK_TOO_LONG
    lea     rcx, [rax + 3]              ; current count

    ; Suffix: <|im_end|> \n <|im_start|> assistant \n (5 tokens)
%ifdef QWEN35
    mov     edx, [r15 + CTX_TOK_IM_END]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 4], edx
    mov     edx, [r15 + CTX_TOK_IM_START]
    mov     [r13 + rcx*4 + 8], edx
    mov     edx, [r15 + CTX_TOK_ASSISTANT]
    mov     [r13 + rcx*4 + 12], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 16], edx
%else
    mov     dword [r13 + rcx*4 + 0],  TOK_IM_END
    mov     dword [r13 + rcx*4 + 4],  TOK_NL
    mov     dword [r13 + rcx*4 + 8],  TOK_IM_START
    mov     dword [r13 + rcx*4 + 12], TOK_ASSISTANT
    mov     dword [r13 + rcx*4 + 16], TOK_NL
%endif
    add     rcx, 5

%ifdef QWEN35
    ; think_mode == 0: empty think block <think>\n\n</think>\n\n (4 tokens), both families.
    ; think_mode == 1: Qwen3.5 appends "<think>\n" (2 tokens); Qwen3 appends nothing.
    ; A template that opens no think block (CTX_TPL_THINK_NL 2): nothing either way.
    cmp     qword [r15 + CTX_TPL_THINK_NL], 2
    je      .ret_cnt
%else
    ; If think_mode == 0, append empty think block: <think>\n\n</think>\n\n (4 tokens)
%endif
    test    rbx, rbx
%ifdef QWEN35
    jnz     .think_on
    mov     edx, [r15 + CTX_TOK_THINK_START]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL2]
    mov     [r13 + rcx*4 + 4], edx
    mov     edx, [r15 + CTX_TOK_THINK_END]
    mov     [r13 + rcx*4 + 8], edx
    mov     edx, [r15 + CTX_TOK_NL2]
    mov     [r13 + rcx*4 + 12], edx
%else
    jnz     .ret_cnt
    mov     dword [r13 + rcx*4 + 0],  TOK_THINK_START
    mov     dword [r13 + rcx*4 + 4],  TOK_NL2
    mov     dword [r13 + rcx*4 + 8],  TOK_THINK_END
    mov     dword [r13 + rcx*4 + 12], TOK_NL2
%endif
    add     rcx, 4
%ifdef QWEN35
    jmp     .ret_cnt
.think_on:
    cmp     qword [r15 + CTX_TPL_THINK_NL], 0
    je      .ret_cnt
    mov     edx, [r15 + CTX_TOK_THINK_START]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 4], edx
    add     rcx, 2
%endif

.ret_cnt:
    mov     rax, rcx
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%if ARCH_GG
; ----------------------------------------------------------------------------
; int64 tok_whole(rdi bytes, rsi length) -> rax = the NORMAL token with
; exactly these bytes, or -1 (g_tok_whole, built by gguf.asm gg_whole: FNV-1a,
; linear probing, 1 + id per slot). Leaf; clobbers rcx, rdx, r8-r11.
; ----------------------------------------------------------------------------
tok_whole:
    mov     r8, [rel g_tok_whole]
    test    rsi, rsi
    jz      .none
    mov     rax, 0xcbf29ce484222325
    mov     r9, 0x100000001b3
    xor     ecx, ecx
.h:
    movzx   edx, byte [rdi + rcx]
    xor     rax, rdx
    imul    rax, r9
    inc     rcx
    cmp     rcx, rsi
    jb      .h
    mov     rdx, rax
    shr     rdx, 32
    xor     rax, rdx
    and     eax, (1 << TOK_WHOLE_BITS) - 1
    lea     r9, [rel g_ctx]
    mov     r10, [r9 + CTX_TOK_OFFS_PTR]
    mov     r11, [r9 + CTX_TOK_BYTES_PTR]
.probe:
    mov     ecx, [r8 + rax*4]
    test    ecx, ecx
    jz      .none
    dec     ecx                         ; candidate id
    mov     edx, [r10 + rcx*4]
    mov     r9d, [r10 + rcx*4 + 4]
    sub     r9, rdx
    cmp     r9, rsi
    jne     .next
    add     rdx, r11
    xor     r9d, r9d
.cmp:
    movzx   ecx, byte [rdx + r9]
    cmp     cl, [rdi + r9]
    jne     .next
    inc     r9
    cmp     r9, rsi
    jb      .cmp
    mov     eax, [r8 + rax*4]
    dec     eax
    ret
.next:
    inc     eax
    and     eax, (1 << TOK_WHOLE_BITS) - 1
    jmp     .probe
.none:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; The template of a llama / qwen2 GGUF file (arch.asm, compiled into
; g_tpl_seq by gguf.asm gg_tpl_compile).
;   tok_tpl_seq(rdi sequence 0..3, rsi out, rdx room) -> rax n: its token
;     ids as they are, its texts through tok_encode_bpe (SentencePiece: each
;     a piece with the space prefix); TOK_TOO_LONG when a text does not fit.
;     tok_tpl_items(rdi item, rsi out, rdx room, rcx items at most) -> rax n:
;     the same from any item on
;   tok_tpl_chat(rdi text, rsi length, rdx out, rcx max_toks) -> rax n: the
;     start of the conversation (when it starts at position 0, or
;     g_tpl_force says so), the user prefix, the text, the generation
;     prompt. The text gets the room left after 32 tokens for the
;     generation prompt. TOK_TOO_LONG when the text, or a sequence, does
;     not fit. SentencePiece: a text item that ends the user prefix and one
;     that starts the generation prompt are one piece with the text, as
;     llama.cpp tokenizes the rendered template (Mistral: "[INST]",
;     " text ", "[/INST]").
;   tok_tpl_close(rdi out, rsi room) -> rax n: the end of an assistant turn
; ----------------------------------------------------------------------------
tok_tpl_seq:
    imul    rdi, rdi, TPL_ITEMS * 16
    lea     rax, [rel g_tpl_seq]
    add     rdi, rax
    mov     ecx, TPL_ITEMS              ; (on into tok_tpl_items)
tok_tpl_items:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi                    ; item
    mov     r12, rsi                    ; out
    mov     r13, rdx                    ; room
    mov     rbp, rcx                    ; items left
    xor     r14d, r14d                  ; n
.item:
    test    rbp, rbp
    jz      .done
    dec     rbp
    mov     rax, [rbx]
    mov     r15, [rbx + 8]
    add     rbx, 16
    test    rax, rax
    jz      .done
    cmp     r14, r13
    jae     .done
    cmp     rax, 1
    jne     .text
    mov     [r12 + r14*4], r15d
    inc     r14
    jmp     .item
.text:
%if ARCH_GG
    cmp     rax, 3                      ; today's date (gpt-oss's system message)
    jne     .text_t
    call    tpl_date
    mov     rdi, rax
    mov     esi, 10
    jmp     .text_go
.text_t:
%endif
    movzx   esi, byte [r15]
    lea     rdi, [r15 + 1]
.text_go:
    lea     rdx, [r12 + r14*4]
    mov     rcx, r13
    sub     rcx, r14
    cmp     qword [rel g_spm + SPM_ON], 0
    je      .bpe
    mov     r8, [rel g_spm + SPM_PFX]   ; SentencePiece: a piece with the space prefix
    call    tok_spm_frag
    jmp     .text_done
.bpe:
    call    tok_encode_bpe
.text_done:
    test    rax, rax
    js      .long
    add     r14, rax
    jmp     .item
.long:
    mov     r14, rax                    ; TOK_TOO_LONG
.done:
    mov     rax, r14
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

tok_tpl_chat:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi                    ; text
    mov     r12, rsi                    ; length
    mov     r13, rdx                    ; out
    mov     r14, rcx                    ; max_toks
    xor     r15d, r15d                  ; n
    mov     rax, [rel g_tpl_force]
    test    rax, rax
    jns     .forced
    xor     eax, eax
    cmp     qword [rel g_chat_pos], 0
    sete    al
.forced:
    test    rax, rax
    jz      .prefix
    xor     edi, edi                    ; start
    mov     rsi, r13
    mov     rdx, r14
    call    tok_tpl_seq
    test    rax, rax
    js      .chat_ret
    add     r15, rax
.prefix:
    cmp     qword [rel g_spm + SPM_ON], 0
    jne     .spm
    mov     edi, 1                      ; user prefix
    lea     rsi, [r13 + r15*4]
    mov     rdx, r14
    sub     rdx, r15
    call    tok_tpl_seq
    test    rax, rax
    js      .chat_ret
    add     r15, rax
    mov     rcx, r14                    ; the text: room - 32, or nothing
    sub     rcx, r15
    sub     rcx, 32
    ja      .text_room
    xor     ecx, ecx                    ; (any text is then too long)
.text_room:
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [r13 + r15*4]
    call    tok_encode_bpe
    test    rax, rax
    js      .chat_ret
    add     r15, rax
    mov     edi, 2                      ; generation prompt
    lea     rsi, [r13 + r15*4]
    mov     rdx, r14
    sub     rdx, r15
    call    tok_tpl_seq
    test    rax, rax
    js      .chat_ret
    add     rax, r15
.chat_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.spm:                                   ; parts: prefix text, the text, suffix text
    sub     rsp, 64
    xor     eax, eax
    mov     [rsp], rax
    mov     [rsp + 8], rax
    mov     [rsp + 16], rbx
    mov     [rsp + 24], r12
    mov     [rsp + 32], rax
    mov     [rsp + 40], rax
    lea     r10, [rel g_tpl_seq + TPL_ITEMS * 16] ; the user prefix
    xor     ecx, ecx
.spm_cnt:
    mov     rax, rcx
    shl     rax, 4
    cmp     qword [r10 + rax], 0
    je      .spm_cnted
    inc     rcx
    jmp     .spm_cnt
.spm_cnted:
    test    rcx, rcx
    jz      .spm_pre
    lea     rax, [rcx - 1]
    shl     rax, 4
    cmp     qword [r10 + rax], 2
    jne     .spm_pre
    mov     rdx, [r10 + rax + 8]        ; its last item is text: into the piece
    movzx   esi, byte [rdx]
    inc     rdx
    mov     [rsp], rdx
    mov     [rsp + 8], rsi
    dec     rcx
.spm_pre:
    mov     rdi, r10
    lea     rsi, [r13 + r15*4]
    mov     rdx, r14
    sub     rdx, r15
    call    tok_tpl_items
    test    rax, rax
    js      .spm_ret
    add     r15, rax
    lea     r10, [rel g_tpl_seq + 2 * TPL_ITEMS * 16] ; the generation prompt
    cmp     qword [r10], 2
    jne     .spm_gen
    mov     rdx, [r10 + 8]              ; its first item is text: into the piece
    movzx   esi, byte [rdx]
    inc     rdx
    mov     [rsp + 32], rdx
    mov     [rsp + 40], rsi
    add     r10, 16
.spm_gen:
    mov     [rsp + 48], r10
    mov     rdi, rsp
    lea     rsi, [r13 + r15*4]
    mov     rdx, r14                    ; room - 32, or nothing
    sub     rdx, r15
    sub     rdx, 32
    ja      .spm_room
    xor     edx, edx
.spm_room:
    mov     rcx, [rel g_spm + SPM_PFX]
    call    tok_spm
    test    rax, rax
    js      .spm_ret
    add     r15, rax
    mov     rdi, [rsp + 48]
    lea     rsi, [r13 + r15*4]
    mov     rdx, r14
    sub     rdx, r15
    mov     ecx, TPL_ITEMS
    call    tok_tpl_items
    test    rax, rax
    js      .spm_ret
    add     rax, r15
.spm_ret:
    add     rsp, 64
    jmp     .chat_ret

tok_tpl_close:
    mov     rdx, rsi
    mov     rsi, rdi
    mov     edi, 3
    jmp     tok_tpl_seq

; ----------------------------------------------------------------------------
; SentencePiece (a GGUF file whose tokenizer.ggml.model is llama; tables:
; gguf.asm gg_spm_post, state: g_spm), as llama.cpp's llm_tokenizer_spm and
; aarch64/tokenizer.s tok_spm.
;
; tok_spm(rdi parts, rsi out, rdx max_toks, rcx prefix) -> rax n. parts:
; three {u64 bytes, u64 length} (length 0: none), taken one after the other
; as one piece of text: U+2581 in front of it when rcx != 0
; (add_space_prefix: a piece that follows a special token or starts the
; text) and in place of every space, at most SPM_MAX_IN bytes of the parts.
; The piece is cut into UTF-8 characters (the length its lead byte gives);
; then, as long as two neighbours make a token, the pair whose token has the
; highest score is joined (equal scores: the leftmost pair). The pairs wait
; in a binary heap keyed score << 32 | ~left; a pair whose sides have changed
; since it was pushed is dropped when it comes up. A piece that is no token
; goes out as the byte tokens of its bytes (CTX_B2T_PTR). All of it or
; nothing: TOK_TOO_LONG when the parts have more than SPM_MAX_IN bytes or
; the tokens do not fit in max_toks.
; rbx = text, rbp = symbols, r12 = heap, r13 = pairs in it (then n),
; r14 = out, r15 = max_toks; [rsp] counter, [rsp + 8] symbols / the symbol
; being written, [rsp + 16] the joined symbol
; ----------------------------------------------------------------------------
tok_spm:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    lea     r8, [rel g_spm]
    mov     rbx, [r8 + SPM_BUF]
    mov     rbp, [r8 + SPM_SYM]
    mov     r12, [r8 + SPM_HEAP]
    mov     r14, rsi
    mov     r15, rdx
    ; ---- the text: U+2581 (E2 96 81) for the prefix and each space ----
    mov     r9, [rdi + 8]               ; no text: nothing, not even the prefix
    or      r9, [rdi + 24]
    or      r9, [rdi + 40]
    jz      .zero
    xor     r9d, r9d                    ; bytes of it
    test    rcx, rcx
    jz      .text
    mov     word [rbx], 0x96E2
    mov     byte [rbx + 2], 0x81
    mov     r9d, 3
.text:
    mov     r10d, SPM_MAX_IN            ; bytes of the parts left to read
    mov     r11d, 3
    mov     r8, rdi
.part:
    mov     rsi, [r8]
    mov     rcx, [r8 + 8]
    add     r8, 16
.byte:
    test    rcx, rcx
    jz      .part_end
    test    r10, r10
    jz      .long                       ; more than SPM_MAX_IN bytes
    movzx   eax, byte [rsi]
    inc     rsi
    dec     rcx
    dec     r10
    cmp     al, ' '
    jne     .lit
    mov     word [rbx + r9], 0x96E2
    mov     byte [rbx + r9 + 2], 0x81
    add     r9, 3
    jmp     .byte
.lit:
    mov     [rbx + r9], al
    inc     r9
    jmp     .byte
.part_end:
    dec     r11d
    jnz     .part
    test    r9, r9
    jz      .zero
    ; ---- symbols {off, n, prev, next}: one per character ----
    xor     r10d, r10d                  ; offset
    xor     r11d, r11d                  ; symbols
    lea     rdx, [rel tok_u8len]
.sym:
    movzx   eax, byte [rbx + r10]
    cmp     qword [rel g_spm + SPM_RANK], 0 ; gemma4: a run of newlines that is a
    je      .sym_c                      ; token is one symbol (llama.cpp splits the
    cmp     al, 10                      ; text into newline runs and the rest)
    jne     .sym_c
    test    r10, r10
    jz      .nl_run
    cmp     byte [rbx + r10 - 1], 10    ; (only where the run starts)
    je      .sym_c
.nl_run:
    mov     rcx, r10
.nl:
    inc     rcx
    cmp     rcx, r9
    jae     .nl_end
    cmp     byte [rbx + rcx], 10
    je      .nl
.nl_end:
    sub     rcx, r10
    push    r9
    push    r10
    push    r11
    push    rdx
    push    rcx
    lea     rdi, [rbx + r10]
    mov     rsi, rcx
    call    tok_spm_find
    pop     rcx
    pop     rdx
    pop     r11
    pop     r10
    pop     r9
    test    rax, rax
    mov     eax, 1
    cmovns  eax, ecx
    jmp     .sym_n
.sym_c:
    shr     eax, 4
    movzx   eax, byte [rdx + rax]
.sym_n:
    mov     rcx, r9
    sub     rcx, r10
    cmp     rax, rcx
    cmova   rax, rcx
    mov     rsi, r11
    shl     rsi, 4
    mov     [rbp + rsi], r10d
    mov     [rbp + rsi + 4], eax
    lea     ecx, [r11 - 1]
    mov     [rbp + rsi + 8], ecx
    add     r10, rax
    lea     ecx, [r11 + 1]
    cmp     r10, r9
    jb      .sym_next
    mov     ecx, -1                     ; the last one: -1
.sym_next:
    mov     [rbp + rsi + 12], ecx
    inc     r11
    cmp     r10, r9
    jb      .sym
    mov     [rsp + 8], r11
    ; ---- every neighbour pair that is a token ----
    xor     r13d, r13d
    mov     qword [rsp], 1
.pairs:
    mov     rsi, [rsp]
    cmp     rsi, [rsp + 8]
    jae     .loop
    lea     rdi, [rsi - 1]
    call    tok_spm_pair
    inc     qword [rsp]
    jmp     .pairs
    ; ---- join the best pair until none is left ----
.loop:
    test    r13, r13
    jz      .out
    mov     rax, [r12]                  ; the top: key, right | size << 32
    mov     rdx, [r12 + 8]
    dec     r13
    mov     rsi, r13
    shl     rsi, 4
    mov     r8, [r12 + rsi]             ; the last pair sinks from the top
    mov     r9, [r12 + rsi + 8]
    xor     ecx, ecx
.sift:
    lea     r10, [rcx*2 + 1]
    cmp     r10, r13
    jae     .sift_end
    mov     rsi, r10
    shl     rsi, 4
    mov     r11, [r12 + rsi]
    lea     rdi, [r10 + 1]
    cmp     rdi, r13
    jae     .sift_c
    cmp     [r12 + rsi + 16], r11
    jbe     .sift_c
    mov     r10, rdi
    add     rsi, 16
    mov     r11, [r12 + rsi]
.sift_c:
    cmp     r11, r8
    jbe     .sift_end
    mov     rdi, rcx
    shl     rdi, 4
    mov     [r12 + rdi], r11
    mov     r11, [r12 + rsi + 8]
    mov     [r12 + rdi + 8], r11
    mov     rcx, r10
    jmp     .sift
.sift_end:
    mov     rdi, rcx
    shl     rdi, 4
    mov     [r12 + rdi], r8
    mov     [r12 + rdi + 8], r9
    mov     edi, eax                    ; left
    not     edi
    mov     esi, edx                    ; right
    shr     rdx, 32                     ; size when it was pushed
    mov     r8, rdi
    shl     r8, 4
    mov     r9, rsi
    shl     r9, 4
    mov     r10d, [rbp + r8 + 4]
    mov     r11d, [rbp + r9 + 4]
    test    r10d, r10d
    jz      .loop
    test    r11d, r11d
    jz      .loop
    lea     ecx, [r10 + r11]
    cmp     ecx, edx
    jne     .loop
    mov     [rbp + r8 + 4], ecx         ; right into left
    mov     dword [rbp + r9 + 4], 0
    mov     ecx, [rbp + r9 + 12]
    mov     [rbp + r8 + 12], ecx
    test    ecx, ecx
    js      .joined
    shl     rcx, 4
    mov     [rbp + rcx + 8], edi
.joined:
    mov     [rsp + 16], rdi
    movsxd  rax, dword [rbp + r8 + 8]   ; (prev, left), (left, next)
    mov     rsi, rdi
    mov     rdi, rax
    call    tok_spm_pair
    mov     rdi, [rsp + 16]
    mov     r8, rdi
    shl     r8, 4
    movsxd  rsi, dword [rbp + r8 + 12]
    call    tok_spm_pair
    jmp     .loop
    ; ---- each symbol: its token, or its bytes' tokens ----
.out:
    xor     r13d, r13d
    mov     qword [rsp + 8], 0
.o:
    cmp     r13, r15
    jae     .long
    mov     rax, [rsp + 8]
    shl     rax, 4
    mov     edi, [rbp + rax]
    mov     esi, [rbp + rax + 4]
    add     rdi, rbx
    call    tok_spm_find
    test    rax, rax
    js      .o_bytes
    mov     [r14 + r13*4], eax
    inc     r13
    jmp     .o_next
.o_bytes:
    mov     rax, [rsp + 8]
    shl     rax, 4
    mov     ecx, [rbp + rax]
    mov     edx, [rbp + rax + 4]
    lea     r8, [rel g_ctx]
    mov     r8, [r8 + CTX_B2T_PTR]
.ob:
    test    edx, edx
    jz      .o_next
    cmp     r13, r15
    jae     .long
    movzx   eax, byte [rbx + rcx]
    mov     eax, [r8 + rax*4]
    mov     [r14 + r13*4], eax
    inc     r13
    inc     ecx
    dec     edx
    jmp     .ob
.o_next:
    mov     rax, [rsp + 8]
    shl     rax, 4
    movsxd  rax, dword [rbp + rax + 12]
    mov     [rsp + 8], rax
    test    rax, rax
    jns     .o
    mov     rax, r13
    jmp     .ret
.zero:
    xor     eax, eax
    jmp     .ret
.long:
    mov     rax, TOK_TOO_LONG           ; all of it or nothing
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; tok_spm_pair(rdi left, rsi right): push the pair when the two symbols'
; text is a token (either index -1: nothing). tok_spm's rbx, rbp, r12, r13;
; clobbers rax, rcx, rdx, rsi, rdi, r8-r11.
tok_spm_pair:
    test    rdi, rdi
    js      .ret
    test    rsi, rsi
    js      .ret
    cmp     qword [rel g_spm + SPM_RANK], 0
    jne     .rank
    push    rdi
    push    rsi
    mov     r8, rdi
    shl     r8, 4
    mov     r9, rsi
    shl     r9, 4
    mov     eax, [rbp + r8]
    mov     ecx, [rbp + r8 + 4]
    add     ecx, [rbp + r9 + 4]
    lea     rdi, [rbx + rax]
    mov     esi, ecx
    call    tok_spm_find
    pop     rsi
    pop     rdi
    test    rax, rax
    js      .ret
    mov     rcx, [rel g_spm + SPM_KEY]
    mov     ecx, [rcx + rax*4]          ; score key
.key:
    mov     r8, rdi
    shl     r8, 4
    mov     r9, rsi
    shl     r9, 4
    mov     edx, [rbp + r8 + 4]
    add     edx, [rbp + r9 + 4]         ; size
    mov     eax, edi
    not     eax
    shl     rcx, 32
    or      rax, rcx                    ; key
    shl     rdx, 32
    mov     esi, esi
    or      rdx, rsi                    ; right | size << 32
    mov     rcx, r13                    ; a new leaf rises
    inc     r13
.up:
    test    rcx, rcx
    jz      .put
    lea     r8, [rcx - 1]
    shr     r8, 1
    mov     r9, r8
    shl     r9, 4
    cmp     rax, [r12 + r9]
    jbe     .put
    mov     r10, [r12 + r9]
    mov     r11, [r12 + r9 + 8]
    mov     rdi, rcx
    shl     rdi, 4
    mov     [r12 + rdi], r10
    mov     [r12 + rdi + 8], r11
    mov     rcx, r8
    jmp     .up
.put:
    shl     rcx, 4
    mov     [r12 + rcx], rax
    mov     [r12 + rcx + 8], rdx
.ret:
    ret
    ; gemma4: the pair's merge rank, by the two symbols' token ids (SPM_RANK,
    ; gguf.asm gg_gm_ranks); key ~rank: the lowest rank first, then the
    ; leftmost pair, as llama.cpp's BPE queue. No pair across a newline run's
    ; edge, and none where a side is no token or the two are no merge.
.rank:
    mov     r8, rdi
    shl     r8, 4
    mov     r9, rsi
    shl     r9, 4
    mov     eax, [rbp + r8]
    mov     ecx, [rbp + r9]
    movzx   eax, byte [rbx + rax]
    movzx   ecx, byte [rbx + rcx]
    cmp     eax, 10
    sete    al
    cmp     ecx, 10
    sete    cl
    cmp     al, cl
    jne     .ret
    push    rdi
    push    rsi
    mov     eax, [rbp + r8]
    mov     esi, [rbp + r8 + 4]
    lea     rdi, [rbx + rax]
    call    tok_spm_find
    test    rax, rax
    js      .r_none
    push    rax
    mov     rsi, [rsp + 8]
    shl     rsi, 4
    mov     eax, [rbp + rsi]
    mov     esi, [rbp + rsi + 4]
    lea     rdi, [rbx + rax]
    call    tok_spm_find
    pop     rdx                         ; left id
    test    rax, rax
    js      .r_none
    shl     rdx, 32                     ; hash of left << 32 | right
    or      rdx, rax
    mov     rcx, FIB_MULT_64
    imul    rcx, rdx
    shr     rcx, 64 - SPM_RBITS
    rol     rdx, 32                     ; as stored: {u32 left, u32 right}
    mov     r9, [rel g_spm + SPM_RANK]
.r_probe:
    mov     r10, rcx
    shl     r10, 4
    add     r10, r9
    mov     eax, [r10 + 8]
    test    eax, eax
    jz      .r_none
    cmp     [r10], rdx
    je      .r_found
    inc     ecx
    and     ecx, SPM_RSLOTS - 1
    jmp     .r_probe
.r_found:
    pop     rsi
    pop     rdi
    dec     eax                         ; rank
    not     eax
    mov     ecx, eax
    jmp     .key
.r_none:
    pop     rsi
    pop     rdi
    ret

; tok_spm_find(rdi bytes, rsi length) -> rax = the token with this text, or
; -1. Clobbers rcx, rdx, r8-r11.
tok_spm_find:
    test    rsi, rsi
    jz      .none
    mov     r9, [rel g_spm + SPM_HASH]
    mov     r10, [rel g_spm + SPM_TOFF]
    mov     r11, [rel g_spm + SPM_TXT]
    mov     rax, 0xcbf29ce484222325
    mov     r8, 0x100000001b3
    xor     ecx, ecx
.h:
    movzx   edx, byte [rdi + rcx]
    xor     rax, rdx
    imul    rax, r8
    inc     rcx
    cmp     rcx, rsi
    jb      .h
    mov     rdx, rax
    shr     rdx, 32
    xor     rax, rdx
    and     rax, [rel g_spm + SPM_HMASK]
.probe:
    mov     ecx, [r9 + rax*4]
    test    ecx, ecx
    jz      .none
    dec     ecx
    mov     edx, [r10 + rcx*4]
    mov     r8d, [r10 + rcx*4 + 4]
    sub     r8d, edx
    cmp     r8, rsi
    jne     .next
    add     rdx, r11
    push    rbx
    xor     r8d, r8d
.cmp:
    movzx   ebx, byte [rdx + r8]
    cmp     bl, [rdi + r8]
    jne     .ne
    inc     r8
    cmp     r8, rsi
    jb      .cmp
    pop     rbx
    mov     eax, ecx
    ret
.ne:
    pop     rbx
.next:
    inc     eax
    and     rax, [rel g_spm + SPM_HMASK]
    jmp     .probe
.none:
    mov     rax, -1
    ret

; tok_spm_frag(rdi text, rsi length, rdx out, rcx max_toks, r8 prefix) ->
; rax n: one piece of text (tok_spm). tok_spm_raw(rdi text, rsi length, rdx
; out, rcx max_toks) -> rax n: --raw, BOS (add_bos_token) and the text as a
; piece that starts the text.
tok_spm_frag:
    sub     rsp, 56
    mov     [rsp], rdi
    mov     [rsp + 8], rsi
    xor     eax, eax
    mov     [rsp + 16], rax
    mov     [rsp + 24], rax
    mov     [rsp + 32], rax
    mov     [rsp + 40], rax
    mov     rdi, rsp
    mov     rsi, rdx
    mov     rdx, rcx
    mov     rcx, r8
    call    tok_spm
    add     rsp, 56
    ret

tok_spm_raw:
    mov     r8, [rel g_spm + SPM_PFX]
    mov     rax, [rel g_spm + SPM_BOS]
    test    rax, rax
    jz      tok_spm_frag
    test    rcx, rcx
    jz      tok_spm_frag
    dec     eax
    mov     [rdx], eax
    add     rdx, 4
    dec     rcx
    sub     rsp, 8
    call    tok_spm_frag
    add     rsp, 8
    test    rax, rax
    js      .ret
    inc     rax
.ret:
    ret
%endif

; ----------------------------------------------------------------------------
; void tok_write_stdout(uint32 token_id)
; rdi = token_id -> writes raw UTF-8 token bytes directly to stdout (fd=1).
; ----------------------------------------------------------------------------
tok_write_stdout:
    lea     rax, [rel g_ctx]
    cmp     rdi, [rax + CTX_VOCAB_SIZE]
    jae     .ret
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rdi*4]          ; start offset
    mov     r8d, [rcx + rdi*4 + 4]      ; end offset
    sub     r8, rdx                     ; byte length
    jz      .ret
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, rdx                    ; buf ptr
%if ARCH_GG
    cmp     qword [rel g_spm + SPM_STRIP], 0 ; SentencePiece: the first piece of a
    je      .write                      ; reply loses its leading space
    mov     qword [rel g_spm + SPM_STRIP], 0
    cmp     byte [rsi], ' '
    jne     .write
    inc     rsi
    dec     r8
    jz      .ret
.write:
%endif
    mov     edi, 1                      ; stdout
    mov     rdx, r8                     ; len
    jmp     sys_write_all               ; tail call!
.ret:
    ret

%ifndef BARE_METAL
%if ARCH_GG
; ----------------------------------------------------------------------------
; tpl_date() -> rax = "YYYY-MM-DD" (10 bytes): the TIE_DATE environment value
; when main found one of 10 bytes (g_tie_date), else today's date in UTC
; (CLOCK_REALTIME; 1970-01-01 if the clock gives none), as the gpt-oss
; template's strftime_now("%Y-%m-%d"); aarch64/tokenizer.s tpl_date.
; civil_from_days (H. Hinnant). Clobbers rcx, rdx, rsi, rdi, r8-r11.
; ----------------------------------------------------------------------------
tpl_date:
    mov     rax, [rel g_tie_date]
    test    rax, rax
    jnz     .ret
    sub     rsp, 8
    call    sys_clock_real_s            ; seconds since 1970 (0 on failure)
    add     rsp, 8
    xor     edx, edx
    mov     ecx, 86400
    div     rcx                         ; days since 1970-01-01
    add     rax, 719468                 ; z
    xor     edx, edx
    mov     ecx, 146097
    div     rcx
    mov     r8, rax                     ; era
    mov     r9, rdx                     ; doe
    mov     rax, r9
    xor     edx, edx
    mov     ecx, 1460
    div     rcx
    mov     r10, r9
    sub     r10, rax                    ; doe - doe / 1460
    mov     rax, r9
    xor     edx, edx
    mov     ecx, 36524
    div     rcx
    add     r10, rax
    mov     rax, r9
    xor     edx, edx
    mov     ecx, 146096
    div     rcx
    sub     r10, rax
    mov     rax, r10
    xor     edx, edx
    mov     ecx, 365
    div     rcx
    mov     r10, rax                    ; yoe
    imul    r11, r8, 400
    add     r11, r10                    ; y
    imul    rax, r10, 365
    mov     rcx, r10
    shr     rcx, 2
    add     rax, rcx
    push    rax
    mov     rax, r10
    xor     edx, edx
    mov     ecx, 100
    div     rcx
    mov     rcx, rax
    pop     rax
    sub     rax, rcx
    sub     r9, rax                     ; doy
    lea     rax, [r9 + r9*4 + 2]
    xor     edx, edx
    mov     ecx, 153
    div     rcx
    mov     r10, rax                    ; mp
    imul    rax, r10, 153
    add     rax, 2
    xor     edx, edx
    mov     ecx, 5
    div     rcx
    sub     r9, rax
    inc     r9                          ; d
    lea     rsi, [r10 + 3]
    lea     rdi, [r10 - 9]
    cmp     r10, 10
    cmovae  rsi, rdi                    ; m
    cmp     rsi, 2
    ja      .ny
    inc     r11
.ny:
    lea     r8, [rel tpl_datebuf]
    mov     ecx, 10
    mov     rax, r11
    mov     edi, 3
.y:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    mov     [r8 + rdi], dl
    dec     edi
    jns     .y
    mov     byte [r8 + 4], '-'
    mov     byte [r8 + 7], '-'
    mov     rax, rsi
    xor     edx, edx
    div     rcx
    add     al, '0'
    add     dl, '0'
    mov     [r8 + 5], al
    mov     [r8 + 6], dl
    mov     rax, r9
    xor     edx, edx
    div     rcx
    add     al, '0'
    add     dl, '0'
    mov     [r8 + 8], al
    mov     [r8 + 9], dl
    mov     rax, r8
.ret:
    ret
%endif

section .data
align 8
; 1 = pre-tokenize as the reference does (the default; --no-pretok / --pretok)
g_tok_pretok:   dq 1

%if ARCH_GG
section .rodata
tok_u8len:                              ; UTF-8 length by the lead byte's top 4 bits
    db      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4
%endif

section .bss
%if ARCH_GG
alignb 8
g_tie_date:     resq 1                  ; TIE_DATE (main.asm), or 0
tpl_datebuf:    resb 16                 ; tpl_date
%endif
alignb 64
tok_work:       resd TOK_WORK_SLOTS     ; tok_bpe_piece: a piece longer than its room
%endif

section .data
align 8
; 1 + the BOS id a --raw BPE prompt starts with, 0: none (gguf.asm gg_publish:
; tekken; arch_reset clears it)
g_bpe_bos:      dq 0

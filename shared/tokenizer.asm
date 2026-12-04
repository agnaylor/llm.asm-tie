; ============================================================================
; tokenizer.asm — Pure x86-64 BPE Encoder, UTF-8 Decoder & Qwen3 Chat Template
;
; Uses the pre-built Fibonacci-hashed open-addressing merge table directly
; from the mmap'd .asmbin file (zero heap allocations, zero libc).
;
; A Llama 3 / Qwen2 GGUF file (arch.asm, default Linux build): llama-bpe's
; ignore_merges (tok_whole) and the file's chat template (tok_tpl_chat,
; tok_tpl_close: g_tpl_seq) in place of the built-in Qwen3 one.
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
extern pretok_next
%endif
global tok_write_stdout
%if ARCH_GG
global tok_tpl_close
extern g_tok_whole
extern g_tok_tpl
extern g_tpl_seq
extern g_tpl_force
extern g_chat_pos
%endif

; ----------------------------------------------------------------------------
; uint64 tok_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
; rdi = text, rsi = len, rdx = out_toks, rcx = max_toks -> rax = n_tokens
; The text cut into the pieces of the reference tokenizer's pre-tokenizer
; (pretok.asm), each encoded by itself: merges do not cross a piece. With
; --no-pretok (g_tok_pretok = 0), and in the bare-metal kernel, the text is
; one piece. All of the text or nothing: rax = TOK_TOO_LONG (-1) when its
; tokens do not fit in max_toks.
; ----------------------------------------------------------------------------
tok_encode_bpe:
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
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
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
;     ids as they are, its texts through tok_encode_bpe (TOK_TOO_LONG when
;     a text does not fit)
;   tok_tpl_chat(rdi text, rsi length, rdx out, rcx max_toks) -> rax n: the
;     start of the conversation (when it starts at position 0, or
;     g_tpl_force says so), the user prefix, the text, the generation
;     prompt. The text gets the room left after 32 tokens for the
;     generation prompt. TOK_TOO_LONG when the text, or a sequence, does
;     not fit.
;   tok_tpl_close(rdi out, rsi room) -> rax n: the end of an assistant turn
; ----------------------------------------------------------------------------
tok_tpl_seq:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    imul    rbx, rdi, TPL_ITEMS * 16
    lea     rax, [rel g_tpl_seq]
    add     rbx, rax                    ; item
    mov     r12, rsi                    ; out
    mov     r13, rdx                    ; room
    xor     r14d, r14d                  ; n
.item:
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
    movzx   esi, byte [r15]
    lea     rdi, [r15 + 1]
    lea     rdx, [r12 + r14*4]
    mov     rcx, r13
    sub     rcx, r14
    call    tok_encode_bpe
    test    rax, rax
    js      .long
    add     r14, rax
    jmp     .item
.long:
    mov     r14, rax                    ; TOK_TOO_LONG
.done:
    mov     rax, r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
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

tok_tpl_close:
    mov     rdx, rsi
    mov     rsi, rdi
    mov     edi, 3
    jmp     tok_tpl_seq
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
    mov     edi, 1                      ; stdout
    mov     rdx, r8                     ; len
    jmp     sys_write_all               ; tail call!
.ret:
    ret

%ifndef BARE_METAL
section .data
align 8
; 1 = pre-tokenize as the reference does (the default; --no-pretok / --pretok)
g_tok_pretok:   dq 1

section .bss
alignb 64
tok_work:       resd TOK_WORK_SLOTS     ; tok_bpe_piece: a piece longer than its room
%endif

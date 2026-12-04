; ============================================================================
; arch.asm -- what the model families after Qwen3 change, for GGUF files:
; Llama 3.x and SmolLM2 (general.architecture llama), Qwen2 / Qwen2.5 and
; the models built on it (qwen2: Qwen2.5, Qwen2.5-Coder,
; DeepSeek-R1-Distill-Qwen), IBM Granite 3.x (granite: llama's layout with
; four scales, which gg_granite turns into g_arch_emb, g_arch_attsc,
; g_arch_logit and the RMSNorm epsilon). The
; x86 side of aarch64/arch.s. gguf_load sets the state below for such a
; file; model_init clears it first (arch_reset), so every .asmbin and every
; Qwen3 GGUF file has it all 0 and never comes here. Default Linux build only
; (ARCH_GG): the Qwen3.5 build and the bare-metal kernel do not link it.
;
;   arch_reset       ()  the state below 0, before a model is loaded
;   arch_qk_group    (rdi q, rsi cos, rdx sin, rcx layer, r8 KV head g) in
;                    place of QK-Norm and RoPE for the heads of g: q, k, v
;                    biases (AF_QKV_BIAS; k and v follow q as the fused
;                    projection writes them), then RoPE on its q heads and k
;                    head: NeoX halves as Qwen3, or adjacent pairs
;                    (AF_ROPE_PAIRS: llama.cpp writes llama's q / k rows in
;                    the order of its own RoPE)
;   arch_qk          (rdi q, rsi cos, rdx sin, rcx layer) the same for every g
;   arch_rope_freqs  ()  divides the RoPE inverse frequencies by
;                    rope_freqs.weight (Llama 3.1+ frequency scaling), once
;                    the arena has them
;   rope_pairs       (rdi vec, rsi cos, rdx sin, rcx heads, r8 head_dim) leaf
;   arch_emb         (rdi embedding row of dim floats) times g_arch_emb, if set
;                    (Granite)
;   arch_logits      (rdi logits) times g_arch_logit, if set (Granite)
;
; The chat templates (arch_tpls) are data, the same as aarch64/arch.s: per
; template the token sequences of a conversation's start, the text before
; and after a user turn, the end of an assistant turn, and the texts of the
; two end-of-turn tokens. gg_tpl_compile (gguf.asm) finds their special
; tokens in the vocabulary by text and writes g_tpl_seq; tok_tpl_chat
; (tokenizer.asm) emits them.
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_ctx
extern g_tok_num3
extern g_tok_gpt2
extern rope_apply_avx2
extern vec_add_avx2

global arch_reset
global arch_qk
global arch_qk_group
global arch_rope_freqs
global rope_pairs
global arch_emb
global arch_logits
global g_arch_emb
global g_arch_attsc
global g_arch_logit
global arch_tpls
global g_arch_flags
global g_arch_bias
global g_arch_ropeff
global g_arch_lm
global g_tok_whole
global g_tok_tpl
global g_tpl_seq
global g_tpl_force

section .text

arch_reset:
    xor     eax, eax
    mov     [rel g_arch_flags], rax
    mov     [rel g_arch_bias], rax
    mov     [rel g_arch_ropeff], rax
    mov     [rel g_arch_lm], rax
    mov     [rel g_tok_whole], rax
    mov     [rel g_tok_tpl], rax
    mov     [rel g_tok_num3], rax
    mov     [rel g_tok_gpt2], rax
    mov     [rel g_arch_emb], rax       ; (and g_arch_attsc) no Granite scales
    mov     [rel g_arch_logit], rax
    ret

; ----------------------------------------------------------------------------
; void arch_emb(float *x): x[i] *= g_arch_emb, i < dim (a multiple of 32), when
; that is set. void arch_logits(float *z): z[i] *= g_arch_logit, i < vocab
; size (any number), when that is set. Clobber rax, rcx, ymm0, ymm1.
; ----------------------------------------------------------------------------
arch_emb:
    mov     eax, [rel g_arch_emb]
    test    eax, eax
    jz      arch_scale.ret
    lea     rcx, [rel g_ctx]
    mov     rcx, [rcx + CTX_DIM]
    jmp     arch_scale

arch_logits:
    mov     eax, [rel g_arch_logit]
    test    eax, eax
    jz      arch_scale.ret
    lea     rcx, [rel g_ctx]
    mov     rcx, [rcx + CTX_VOCAB_SIZE]
; rdi[i] *= eax (f32 bits), i < rcx: one multiply per float, as aarch64/arch.s
arch_scale:
    vmovd   xmm0, eax
    vbroadcastss ymm0, xmm0
.v8:
    cmp     rcx, 8
    jb      .v1
    vmulps  ymm1, ymm0, [rdi]
    vmovups [rdi], ymm1
    add     rdi, 32
    sub     rcx, 8
    jmp     .v8
.v1:
    test    rcx, rcx
    jz      .done
    vmulss  xmm1, xmm0, [rdi]
    vmovss  [rdi], xmm1
    add     rdi, 4
    dec     rcx
    jmp     .v1
.done:
    vzeroupper
.ret:
    ret

; ----------------------------------------------------------------------------
; void arch_qk(float *q, const float *cos, const float *sin, uint64 layer)
; q_dim floats of q, then kv_dim of k, then kv_dim of v: arch_qk_group for
; every KV head (transformer_forward).
; ----------------------------------------------------------------------------
arch_qk:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8                      ; 6 pushes + 8 + ret: 16-byte aligned
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    xor     ebp, ebp                    ; g
    lea     rbx, [rel g_ctx]
.g:
    cmp     rbp, [rbx + CTX_N_KV_HEADS]
    jae     .done
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     rcx, r15
    mov     r8,  rbp
    call    arch_qk_group
    inc     rbp
    jmp     .g
.done:
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void arch_qk_group(float *q, const float *cos, const float *sin,
;                    uint64 layer, uint64 g)
; The part of KV head g of one row (q, k, v as above): the biases of its
; query heads, of k head g and v head g (AF_QKV_BIAS), then RoPE on those
; query heads and k head g, NeoX halves as Qwen3 or adjacent pairs
; (AF_ROPE_PAIRS). Writes only those heads: rows and KV heads may run on
; pool threads side by side (transformer_forward_batch, bb_j_prep).
; [rsp] = q of the group's first head, [rsp + 8] = k head g, [rsp + 16] =
; floats of the group's query heads, [rsp + 24] = head_dim
; ----------------------------------------------------------------------------
arch_qk_group:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 40                     ; 6 pushes + 40 + ret: 16-byte aligned
    lea     rbx, [rel g_ctx]
    mov     r12, rdi                    ; q (row)
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx                    ; layer
    mov     rbp, r8                     ; g
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     r8, rax                     ; query heads per KV head
    mov     rcx, [rbx + CTX_HEAD_DIM]
    mov     [rsp + 24], rcx
    imul    r8, rcx
    mov     [rsp + 16], r8              ; their floats
    imul    r8, rbp                     ; first float of the group's q
    lea     rax, [r12 + r8*4]
    mov     [rsp], rax
    mov     rax, rcx
    imul    rax, rbp
    add     rax, [rbx + CTX_Q_DIM]      ; first float of k head g
    mov     [rsp + 32], rax
    lea     rax, [r12 + rax*4]
    mov     [rsp + 8], rax
    test    qword [rel g_arch_flags], AF_QKV_BIAS
    jz      .rope
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    imul    rax, r15
    shl     rax, 2
    add     rax, [rel g_arch_bias]
    mov     r15, rax                    ; this layer's biases, q | k | v
    mov     rdi, [rsp]                  ; q heads of g
    lea     rsi, [r15 + r8*4]
    mov     rdx, [rsp + 16]
    call    vec_add_avx2
    mov     rax, [rsp + 32]             ; k head g
    mov     rdi, [rsp + 8]
    lea     rsi, [r15 + rax*4]
    mov     rdx, [rsp + 24]
    call    vec_add_avx2
    mov     rax, [rsp + 32]             ; v head g: kv_dim floats after k head g
    add     rax, [rbx + CTX_KV_DIM]
    lea     rdi, [r12 + rax*4]
    lea     rsi, [r15 + rax*4]
    mov     rdx, [rsp + 24]
    call    vec_add_avx2
.rope:
    lea     r15, [rel rope_apply_avx2]
    test    qword [rel g_arch_flags], AF_ROPE_PAIRS
    jz      .heads
    lea     r15, [rel rope_pairs]
.heads:
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     rcx, rax
    mov     rdi, [rsp]
    mov     rsi, r13
    mov     rdx, r14
    mov     r8,  [rsp + 24]
    call    r15
    mov     rdi, [rsp + 8]
    mov     rsi, r13
    mov     rdx, r14
    mov     ecx, 1
    mov     r8,  [rsp + 24]
    call    r15
    add     rsp, 40
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void rope_pairs(float *x, const float *cos, const float *sin, uint64 heads,
;                 uint64 head_dim)
; Per head, (x[2i], x[2i+1]) turned by angle i: x0 c - x1 s, x0 s + x1 c,
; i < head_dim / 2 (a multiple of 16), the same cos / sin table as the NeoX
; halves. Two roundings per output, as rope_apply_avx2 of the AVX1 build
; and aarch64/arch.s. Leaf.
; ----------------------------------------------------------------------------
rope_pairs:
    lea     r9, [r8*4]                  ; head bytes
.head:
    test    rcx, rcx
    jz      .done
    mov     r10, rdi
    xor     eax, eax                    ; byte offset into cos / sin
.lp:
    lea     r11, [rax + rax]
    cmp     r11, r9
    jae     .next
    vmovups xmm0, [r10]                 ; a0 b0 a1 b1
    vmovups xmm1, [r10 + 16]            ; a2 b2 a3 b3
    vshufps xmm2, xmm0, xmm1, 0x88      ; a0 a1 a2 a3
    vshufps xmm3, xmm0, xmm1, 0xDD      ; b0 b1 b2 b3
    vmovups xmm4, [rsi + rax]           ; cos
    vmovups xmm5, [rdx + rax]           ; sin
    vmulps  xmm6, xmm2, xmm4            ; a c
    vmulps  xmm7, xmm3, xmm5            ; b s
    vsubps  xmm6, xmm6, xmm7
    vmulps  xmm0, xmm2, xmm5            ; a s
    vmulps  xmm1, xmm3, xmm4            ; b c
    vaddps  xmm0, xmm0, xmm1
    vunpcklps xmm1, xmm6, xmm0
    vunpckhps xmm2, xmm6, xmm0
    vmovups [r10], xmm1
    vmovups [r10 + 16], xmm2
    add     r10, 32
    add     rax, 16
    jmp     .lp
.next:
    add     rdi, r9
    dec     rcx
    jmp     .head
.done:
    ret

; ----------------------------------------------------------------------------
; void arch_rope_freqs(void): inv_freq[i] /= rope_freqs[i] (double), i <
; head_dim / 2, when the file has rope_freqs.weight. Leaf.
; ----------------------------------------------------------------------------
arch_rope_freqs:
    mov     rsi, [rel g_arch_ropeff]
    test    rsi, rsi
    jz      .done
    lea     rax, [rel g_ctx]
    mov     rdi, [rax + CTX_BUF_INV_FREQ]
    mov     rcx, [rax + CTX_HEAD_DIM]
    shr     rcx, 1
    jz      .done
.lp:
    vcvtss2sd xmm0, xmm0, [rsi]
    vmovsd  xmm1, [rdi]
    vdivsd  xmm1, xmm1, xmm0
    vmovsd  [rdi], xmm1
    add     rsi, 4
    add     rdi, 8
    dec     rcx
    jnz     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; Chat templates. A sequence is items, then 0: 'S' len text: the special
; token with that text; 'T' len text: text, BPE-encoded as a piece of its
; own (the reference tokenizer splits at special tokens first). A template:
; dq start, user prefix, user suffix (the generation prompt), end of an
; assistant turn, then the texts (len, text) of the two end-of-turn tokens
; (CTX_EOS_1, CTX_EOS_2). Index: the template kind - 1 (gg_tpl_sniff).
; ----------------------------------------------------------------------------
%macro TS 1
    db      'S', %%e - %%s
%%s: db     %1
%%e:
%endmacro
%macro TT 1
    db      'T', %%e - %%s
%%s: db     %1
%%e:
%endmacro
%macro TX 1
    db      %%e - %%s
%%s: db     %1
%%e:
%endmacro

section .rodata
align 8
arch_tpls:
    ; 1 Llama 3.1 / 3.2 / 3.3: the system header with its dates, as the
    ; template writes it with no system message (date_string default)
    dq      tl31_start, tl_pre, tl_suf, tl_close, tl_eot, tl_eos
    ; 2 Llama 3.0: begin_of_text only
    dq      tl30_start, tl_pre, tl_suf, tl_close, tl_eot, tl_eos
    ; 3 DeepSeek-R1 (distills): <bos><User>...<Assistant>
    dq      tr_start, tr_pre, tr_suf, tr_close, tr_eos, tr_eos
    ; 4 DeepSeek-R1 with "<think>\n" opening the reply (the later template)
    dq      tr_start, tr_pre, tr_suft, tr_close, tr_eos, tr_eos
    ; 5 Qwen2.5 (and -Coder): ChatML with Qwen's default system message
    dq      tq25_start, tq_pre, tq_suf, tq_close, tq_imend, tq_eot
    ; 6 ChatML without a system message
    dq      tq_none, tq_pre, tq_suf, tq_close, tq_imend, tq_eot
    ; 7 Mistral v0.3 on the ARM64 engine (aarch64/arch.s); never picked here
    ; (gg_tpl_rules has no rule 7: the x86 engine reads no SentencePiece file)
    dq      tq_none, tq_pre, tq_suf, tq_close, tq_imend, tq_eot
    ; 8 SmolLM2: ChatML with SmolLM's default system message
    dq      ts_start, tq_pre, tq_suf, tq_close, tq_imend, tq_eot
    ; 9 Granite 3.x: its default system message (no tools, no documents);
    ; a space after every <|end_of_text|>, as the file's template writes it
    dq      tg_start, tg_pre, tg_suf, tg_close, tg_eot, tg_eot

tl31_start:
    TS      "<|begin_of_text|>"
    TS      "<|start_header_id|>"
    TT      "system"
    TS      "<|end_header_id|>"
    TT      `\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n`
    TS      "<|eot_id|>"
    db      0
tl30_start:
    TS      "<|begin_of_text|>"
    db      0
tl_pre:
    TS      "<|start_header_id|>"
    TT      "user"
    TS      "<|end_header_id|>"
    TT      `\n\n`
    db      0
tl_suf:
    TS      "<|eot_id|>"
    TS      "<|start_header_id|>"
    TT      "assistant"
    TS      "<|end_header_id|>"
    TT      `\n\n`
    db      0
tl_close:
    TS      "<|eot_id|>"
    db      0
tl_eot: TX  "<|eot_id|>"
tl_eos: TX  "<|end_of_text|>"

tr_start:
    TS      "<｜begin▁of▁sentence｜>"
    db      0
tr_pre:
    TS      "<｜User｜>"
    db      0
tr_suf:
    TS      "<｜Assistant｜>"
    db      0
tr_suft:
    TS      "<｜Assistant｜>"
    TS      "<think>"
    TT      `\n`
    db      0
tr_close:
    TS      "<｜end▁of▁sentence｜>"
    db      0
tr_eos: TX  "<｜end▁of▁sentence｜>"

tq25_start:
    TS      "<|im_start|>"
    TT      `system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.`
    TS      "<|im_end|>"
    TT      `\n`
tq_none:
    db      0
tq_pre:
    TS      "<|im_start|>"
    TT      `user\n`
    db      0
tq_suf:
    TS      "<|im_end|>"
    TT      `\n`
    TS      "<|im_start|>"
    TT      `assistant\n`
    db      0
tq_close:
    TS      "<|im_end|>"
    TT      `\n`
    db      0
tq_imend: TX "<|im_end|>"
tq_eot: TX  "<|endoftext|>"

ts_start:
    TS      "<|im_start|>"
    TT      `system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face`
    TS      "<|im_end|>"
    TT      `\n`
    db      0

tg_start:
    TS      "<|start_of_role|>"
    TT      "system"
    TS      "<|end_of_role|>"
    TT      "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant."
    TS      "<|end_of_text|>"
    TT      " "
    db      0
tg_pre:
    TS      "<|start_of_role|>"
    TT      "user"
    TS      "<|end_of_role|>"
    db      0
tg_suf:
    TS      "<|end_of_text|>"
    TT      " "
    TS      "<|start_of_role|>"
    TT      "assistant"
    TS      "<|end_of_role|>"
    db      0
tg_close:
    TS      "<|end_of_text|>"
    TT      " "
    db      0
tg_eot: TX  "<|end_of_text|>"

section .data
align 8
g_tpl_force:                            ; tok_tpl_chat: -1: a conversation starts at
    dq      -1                          ; position 0; 0 / 1: the caller says (worker)

section .bss
alignb 8
g_arch_flags:   resq 1                  ; AF_*: 0 for every .asmbin and Qwen3 file
g_arch_bias:    resq 1                  ; AF_QKV_BIAS: f32 [layer][q | k | v] in the image
g_arch_ropeff:  resq 1                  ; f32 [head_dim / 2] RoPE frequency divisors, 0: none
g_arch_lm:      resq 1                  ; untied LM head (output.weight, Q8_0 rows), 0: tied
g_arch_emb:     resd 1                  ; Granite: f32 bits, embedding times this (es / rs), 0: as it is
g_arch_attsc:   resd 1                  ; Granite: f32 bits, attention scores times this, 0: 1 / sqrt(head_dim)
g_arch_logit:   resd 1                  ; Granite: f32 bits, logits times this (1 / ls), 0: as they are
                resd 1
g_tok_whole:    resq 1                  ; u32 [2^TOK_WHOLE_BITS] token bytes -> 1 + id (llama-bpe)
g_tok_tpl:      resq 1                  ; the kind (1..9, arch_tpls; 7 not here) of the file's template
                                        ; in g_tpl_seq; 0: none (Qwen3)
g_tpl_seq:      resb 4 * TPL_ITEMS * 16 ; 4 sequences of {u64 kind, u64 value}: 1 token
                                        ; id, 2 text (address of len, bytes); kind 0 ends

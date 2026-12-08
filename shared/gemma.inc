; ============================================================================
; gemma.inc -- Gemma 4 dense text models (GGUF gemma4: Gemma 4 12B, 31B), the
; default Linux build's forward pass for them; included by transformer.asm.
; The graph is llama.cpp's gemma4 one (src/models/gemma4.cpp), op for op:
;
;   x = embedding row * sqrt(dim)
;   per layer: sliding-window layers (head_dim, KV heads and RoPE table of
;   the header) or global layers (g_gm_hdg-wide heads, g_gm_kvg KV heads,
;   RoPE base g_gm_thetag with rope_freqs.weight as frequency divisors)
;     h = rmsnorm(x, attn_norm)
;     q | k | v = W h (v: the raw k rows where the layer has no attn_v)
;     q, k: per-head rmsnorm with attn_q_norm / attn_k_norm, then NeoX RoPE;
;     v: per-head rmsnorm without a weight
;     a = softmax(q k^T) v, scale 1, over positions pos - window + 1 .. pos
;         on sliding-window layers (g_att_lo), 0 .. pos on global ones
;     x = x + rmsnorm(W_o a, post_attention_norm)
;     x = x + rmsnorm(W_down (gelu_tanh(W_gate h') * W_up h'), post_ffw_norm),
;         h' = rmsnorm(x, ffn_norm)
;     x = x * layer_output_scale
;   logits = final_logit_softcapping * tanh(E rmsnorm(x) / softcapping)
;
; The KV cache, its block table, the RoPE table and the buffers model_init
; makes have the sliding-window shape (the header's). A global layer's KV
; rows lie in the same per-layer place of the same mapping (they fit:
; gguf.asm gg_header_gm) through a block table of its own row width
; (gm_tab); it gets its own RoPE table and the q, attention and score
; buffers are sized for its wider heads. g_ctx's shape fields are set at
; the top of each layer and put back on the way out, so the shared kernels
; (matmul, RMSNorm, RoPE, KV store, ga_attend) run unchanged. One token at a
; time (transformer_prefill sends a prompt here token by token); one
; sequence (no slots, no batched decode). Attention items are single heads
; on the generic path (aarch64/gemma.s does the same), so exact mode is the
; same bytes on both engines and at any thread count.
; ============================================================================

global g_gm_on
global g_gm_lt
global g_gm_hdg
global g_gm_kvg
global g_gm_win
global g_gm_softcap
global g_gm_thetag
global g_gm_ropeff
global g_gm_emb
global g_gm_embq4
global g_gm_ready
extern fast_expf_avx2

section .text

; gm_scale(rdi x, rcx n, eax f32 bits): x[i] *= that, one multiply each,
; n a multiple of 8. Clobbers ymm0, ymm1.
gm_scale:
    vmovd   xmm0, eax
    vbroadcastss ymm0, xmm0
.lp:
    test    rcx, rcx
    jz      .done
    vmulps  ymm1, ymm0, [rdi]
    vmovups [rdi], ymm1
    add     rdi, 32
    sub     rcx, 8
    jmp     .lp
.done:
    vzeroupper
    ret

; ----------------------------------------------------------------------------
; gm_gelu_mul(rdi gate, rsi up, rdx n): gate[i] = gelu_tanh(gate[i]) * up[i],
; n a multiple of 8. gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715
; x^3))) = x * sigmoid(u), u = x (k1 + k2 x^2), k1 = 2 sqrt(2/pi), k2 =
; 0.044715 k1, each step one rounding, no fused multiply-add:
;   x2 = x x; t = x2 k2; t = t + k1; u = x t; e = expf(-|u|);
;   g = (x * (u < 0 ? e : 1)) / (1 + e) * up
; expf: fast_expf_avx2 (aarch64/math.s's on ARM). The ARM engine's
; gm_gelu_mul does the same operations in the same order.
; ----------------------------------------------------------------------------
gm_gelu_mul:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    lea     rbx, [rdx*4]
    vpbroadcastd ymm8, [rel i_gm_abs]
    vpbroadcastd ymm9, [rel i_gm_sign]
    vbroadcastss ymm10, [rel f_gm_one]
    vbroadcastss ymm11, [rel f_gm_k1]
    vbroadcastss ymm12, [rel f_gm_k2]
    xor     ecx, ecx
.lp:
    cmp     rcx, rbx
    jae     .done
    vmovups ymm6, [r12 + rcx]           ; x
    vmulps  ymm7, ymm6, ymm6            ; x2
    vmulps  ymm7, ymm7, ymm12           ; x2 k2
    vaddps  ymm7, ymm7, ymm11           ; + k1
    vmulps  ymm7, ymm7, ymm6            ; u = x t
    vandps  ymm0, ymm7, ymm8            ; |u|
    vxorps  ymm0, ymm0, ymm9            ; -|u|
    call    fast_expf_avx2              ; e (clobbers ymm0-ymm5)
    vblendvps ymm1, ymm10, ymm0, ymm7   ; u < 0 ? e : 1
    vaddps  ymm0, ymm0, ymm10           ; 1 + e
    vmulps  ymm1, ymm1, ymm6            ; x * num
    vdivps  ymm1, ymm1, ymm0
    vmulps  ymm1, ymm1, [r13 + rcx]     ; * up
    vmovups [r12 + rcx], ymm1
    add     rcx, 32
    jmp     .lp
.done:
    vzeroupper
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; gm_softcap(rdi z, rsi n): z[i] = c tanh(z[i] / c), c = g_gm_softcap (llama.cpp:
; scale by 1/c, tanh, scale by c): v = z * (1/c) (1/c a float division);
; e = expf(-(|v| + |v|)); t = (1 - e) / (1 + e) with v's sign; z = t * c.
; Any n: the last n mod 8 values through an 8-float copy.
; ----------------------------------------------------------------------------
gm_softcap:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 32
    mov     r12, rdi
    mov     r13, rsi
    vmovss  xmm0, [rel f_gm_one]
    vdivss  xmm0, xmm0, [rel g_gm_softcap]
    vbroadcastss ymm11, xmm0            ; 1 / c
    vbroadcastss ymm12, [rel g_gm_softcap]
    vpbroadcastd ymm8, [rel i_gm_abs]
    vpbroadcastd ymm9, [rel i_gm_sign]
    vbroadcastss ymm10, [rel f_gm_one]
.lp:
    cmp     r13, 8
    jb      .tail
    mov     rbx, r12
    call    .eight
    add     r12, 32
    sub     r13, 8
    jmp     .lp
.tail:
    test    r13, r13
    jz      .done
    xor     ecx, ecx                    ; the rest into [rsp], zeros after it
.t_in:
    xor     eax, eax
    cmp     rcx, r13
    jae     .t_put
    mov     eax, [r12 + rcx*4]
.t_put:
    mov     [rsp + rcx*4], eax
    inc     ecx
    cmp     ecx, 8
    jb      .t_in
    mov     rbx, rsp
    call    .eight
    xor     ecx, ecx
.t_out:
    mov     eax, [rsp + rcx*4]
    mov     [r12 + rcx*4], eax
    inc     ecx
    cmp     rcx, r13
    jb      .t_out
.done:
    vzeroupper
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret
.eight:                                 ; the 8 floats at rbx, in place
    vmovups ymm6, [rbx]
    vmulps  ymm6, ymm6, ymm11           ; v = z / c
    vandps  ymm7, ymm6, ymm8            ; |v|
    vaddps  ymm0, ymm7, ymm7            ; 2 |v|
    vxorps  ymm0, ymm0, ymm9            ; -2 |v|
    call    fast_expf_avx2              ; e
    vsubps  ymm1, ymm10, ymm0           ; 1 - e
    vaddps  ymm0, ymm10, ymm0           ; 1 + e
    vdivps  ymm1, ymm1, ymm0            ; tanh |v|
    vandps  ymm2, ymm6, ymm9            ; v's sign
    vorps   ymm1, ymm1, ymm2
    vmulps  ymm1, ymm1, ymm12           ; * c
    vmovups [rbx], ymm1
    ret

; ----------------------------------------------------------------------------
; gm_setup: once per model (g_gm_ready), the global layers' buffers: q | k | v
; (q rows heads * g_gm_hdg, k and v the sliding layers' KV rows, the larger),
; the attention output, the score and chunk-merge area of ga_attend for the
; wider heads, the RoPE inverse frequencies (base g_gm_thetag over g_gm_hdg
; dims, divided by rope_freqs.weight as arch_rope_freqs does) and cos / sin,
; the block table of the global rows. -> eax = 0, or -1: no memory.
; ----------------------------------------------------------------------------
gm_setup:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel g_ctx]
    ; bytes: q | k | v, attention, scores + merge slots, inv_freq, cos, sin, table
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rel g_gm_hdg]         ; q rows
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    imul    rcx, [rbx + CTX_HEAD_DIM]   ; KV rows (the larger)
    lea     rdx, [rax + rcx*2]
    shl     rdx, 2
    add     rdx, 4095
    and     rdx, -4096
    mov     [rel gm_szq], rdx
    lea     rdx, [rax*4 + 4095]
    and     rdx, -4096
    mov     [rel gm_sza], rdx
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2                      ; scores
    mov     rcx, [rbx + CTX_MAX_SEQ]
    shr     rcx, ATT_CHUNK_SHIFT
    inc     rcx
    mov     rdx, [rel g_gm_hdg]
    lea     rdx, [rdx*4 + 64]
    imul    rcx, rdx
    imul    rcx, [rbx + CTX_N_HEADS]    ; merge slots (ga_merge, GA_OUT)
    add     rax, rcx
    add     rax, 4095
    and     rax, -4096
    mov     [rel gm_szs], rax
    mov     rax, [rel g_gm_hdg]
    shl     rax, 3                      ; inv_freq (doubles), cos, sin
    add     rax, 4095
    and     rax, -4096
    mov     [rel gm_szr], rax
    mov     rax, [rbx + CTX_KV_MAX_BLOCKS]
    lea     rax, [rax*8 + 4095]
    and     rax, -4096
    mov     [rel gm_szt], rax
    mov     rdi, [rel gm_szq]
    add     rdi, [rel gm_sza]
    add     rdi, [rel gm_szs]
    add     rdi, [rel gm_szr]
    add     rdi, [rel gm_szt]
    mov     [rel gm_bytes], rdi
    call    sys_mmap_anon
    test    rax, rax
    js      .oom
    mov     [rel gm_mem], rax
    mov     [rel gm_q], rax
    add     rax, [rel gm_szq]
    mov     [rel gm_att], rax
    add     rax, [rel gm_sza]
    mov     [rel gm_scr], rax
    add     rax, [rel gm_szs]
    mov     [rel gm_inv], rax
    mov     rcx, [rel g_gm_hdg]
    lea     rdx, [rax + rcx*4]          ; inv_freq: hdg / 2 doubles
    mov     [rel gm_cos], rdx
    lea     rdx, [rdx + rcx*2]          ; cos, sin: hdg / 2 floats each
    mov     [rel gm_sin], rdx
    add     rax, [rel gm_szr]
    mov     [rel gm_tab], rax
    mov     qword [rel gm_tab0], 0
    mov     rdi, [rel gm_inv]
    mov     rsi, [rel g_gm_hdg]
    vmovd   xmm0, [rel g_gm_thetag]
    call    init_rope_freqs
    mov     rsi, [rel g_gm_ropeff]      ; inv_freq[i] /= rope_freqs[i] (double)
    test    rsi, rsi
    jz      .no_ff
    mov     rdi, [rel gm_inv]
    mov     rcx, [rel g_gm_hdg]
    shr     rcx, 1
.ff:
    vcvtss2sd xmm0, xmm0, [rsi]
    vmovsd  xmm1, [rdi]
    vdivsd  xmm1, xmm1, xmm0
    vmovsd  [rdi], xmm1
    add     rsi, 4
    add     rdi, 8
    dec     rcx
    jnz     .ff
.no_ff:
%if PREFILL_BATCHED
    ; gemma_chunk's rows: x, xb, q | k | v, attention, gate | up, cos | sin
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2 + GM_CB_SHIFT
    mov     [rel gmc_szx], rax
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rel g_gm_hdg]
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    imul    rcx, [rbx + CTX_HEAD_DIM]
    lea     rdx, [rax + rcx*2]
    shl     rdx, 2 + GM_CB_SHIFT
    mov     [rel gmc_szq], rdx
    shl     rax, 2 + GM_CB_SHIFT
    mov     [rel gmc_sza], rax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3 + GM_CB_SHIFT
    mov     [rel gmc_szg], rax
    mov     rax, [rbx + CTX_HEAD_DIM]
    add     rax, [rel g_gm_hdg]
    shl     rax, 2 + GM_CB_SHIFT
    mov     rdi, [rel gmc_szx]
    lea     rdi, [rdi*2 + rax]
    add     rdi, [rel gmc_szq]
    add     rdi, [rel gmc_sza]
    add     rdi, [rel gmc_szg]
    mov     r12, rax
    call    sys_mmap_anon
    test    rax, rax
    js      .oom
    mov     [rel gmc_x], rax
    add     rax, [rel gmc_szx]
    mov     [rel gmc_xb], rax
    add     rax, [rel gmc_szx]
    mov     [rel gmc_qkv], rax
    add     rax, [rel gmc_szq]
    mov     [rel gmc_att], rax
    add     rax, [rel gmc_sza]
    mov     [rel gmc_gu], rax
    add     rax, [rel gmc_szg]
    mov     [rel gmc_rope], rax
%endif
    mov     dword [rel g_gm_ready], 1
    xor     eax, eax
    jmp     .ret
.oom:
    mov     eax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; gm_tab_fill: the global rows' block table over g_ctx's mapping (entry i:
; the mapping + i * KV_BLOCK_TOKENS rows of g_gm_hdg values, 32- or 16-bit),
; when the mapping is new (kv_reserve maps it on first use). Leaf.
gm_tab_fill:
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_KV_TABLE]
    mov     rdx, [rdx]                  ; the mapping
    cmp     rdx, [rel gm_tab0]
    je      .ret
    mov     [rel gm_tab0], rdx
    mov     r8, [rel g_gm_hdg]
    mov     ecx, KV_BLOCK_SHIFT + 2
    sub     ecx, [rel g_kv_f16]
    shl     r8, cl                      ; bytes of a block inside a strip
    mov     r9, [rel gm_tab]
    xor     ecx, ecx
.fill:
    cmp     rcx, [rax + CTX_KV_MAX_BLOCKS]
    jae     .ret
    mov     [r9 + rcx*8], rdx
    add     rdx, r8
    inc     rcx
    jmp     .fill
.ret:
    ret

; ----------------------------------------------------------------------------
; void gemma_forward(uint32 token, uint64 pos, int compute_logits):
; transformer_forward for a gemma4 model (its arguments and results).
; Frame: [rsp] pos, +8 compute_logits, +16 layer, +24 its gg_gm_lt entry,
; +32 head_dim, +40 KV heads, +48 q rows, +56 KV rows, +64 layer offset in a
; KV block, +72 first position attended, +80 the sliding layers' first.
; g_ctx's fields the layers change are saved in gm_save and put back.
; ----------------------------------------------------------------------------
%define GM_NSAVE 14
%macro GM_SAVE 0
    mov     rax, [rbx + CTX_HEAD_DIM]
    mov     [rel gm_save + 0], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    mov     [rel gm_save + 8], rax
    mov     rax, [rbx + CTX_Q_DIM]
    mov     [rel gm_save + 16], rax
    mov     rax, [rbx + CTX_KV_DIM]
    mov     [rel gm_save + 24], rax
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     [rel gm_save + 32], rax
    mov     rax, [rbx + CTX_KV_HEAD_BYTES]
    mov     [rel gm_save + 40], rax
    mov     rax, [rbx + CTX_BUF_Q]
    mov     [rel gm_save + 48], rax
    mov     rax, [rbx + CTX_BUF_K]
    mov     [rel gm_save + 56], rax
    mov     rax, [rbx + CTX_BUF_V]
    mov     [rel gm_save + 64], rax
    mov     rax, [rbx + CTX_BUF_ATT_OUT]
    mov     [rel gm_save + 72], rax
    mov     rax, [rbx + CTX_BUF_ATT_SCR]
    mov     [rel gm_save + 80], rax
    mov     rax, [rbx + CTX_BUF_COS]
    mov     [rel gm_save + 88], rax
    mov     rax, [rbx + CTX_BUF_SIN]
    mov     [rel gm_save + 96], rax
    mov     rax, [rel g_kv_rb]          ; bytes of a cached row (model_init's)
    mov     [rel gm_save + 104], rax
%endmacro
%macro GM_RESTORE 0
    mov     rax, [rel gm_save + 0]
    mov     [rbx + CTX_HEAD_DIM], rax
    mov     rax, [rel gm_save + 8]
    mov     [rbx + CTX_N_KV_HEADS], rax
    mov     rax, [rel gm_save + 16]
    mov     [rbx + CTX_Q_DIM], rax
    mov     rax, [rel gm_save + 24]
    mov     [rbx + CTX_KV_DIM], rax
    mov     rax, [rel gm_save + 32]
    mov     [rbx + CTX_KV_TABLE], rax
    mov     rax, [rel gm_save + 40]
    mov     [rbx + CTX_KV_HEAD_BYTES], rax
    mov     rax, [rel gm_save + 48]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rel gm_save + 56]
    mov     [rbx + CTX_BUF_K], rax
    mov     rax, [rel gm_save + 64]
    mov     [rbx + CTX_BUF_V], rax
    mov     rax, [rel gm_save + 72]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rax, [rel gm_save + 80]
    mov     [rbx + CTX_BUF_ATT_SCR], rax
    mov     rax, [rel gm_save + 88]
    mov     [rbx + CTX_BUF_COS], rax
    mov     rax, [rel gm_save + 96]
    mov     [rbx + CTX_BUF_SIN], rax
    mov     rax, [rel gm_save + 104]
    mov     [rel g_kv_rb], rax
%endmacro
%define GMS_HD  0                       ; gm_save slots read back for the sliding layers
%define GMS_KV  1
%define GMS_TAB 4
%define GMS_HB  5
%define GMS_COS 11
%define GMS_SIN 12

gemma_forward:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 104                    ; 6 pushes + 104 + ret: 16-byte aligned
    mov     [rsp], rsi
    mov     [rsp + 8], rdx
    mov     r15d, edi                   ; token
    lea     rbx, [rel g_ctx]
    cmp     dword [rel g_gm_ready], 0
    jne     .ready
    call    gm_setup
    test    eax, eax
    jnz     .oom
.ready:
    call    gm_tab_fill
    GM_SAVE
%if Q4_ON
    xor     edi, edi                    ; every matrix Q8_0
    call    matmul_set_wq4
%endif
    ; the buffers of the wider heads for every layer
    mov     rax, [rel gm_q]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rel gm_att]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rax, [rel gm_scr]
    mov     [rbx + CTX_BUF_ATT_SCR], rax

    ; embedding row * sqrt(dim)
    mov     edi, r15d
    mov     rsi, [rbx + CTX_BUF_X]
    call    gm_emb_row
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rcx, [rbx + CTX_DIM]
    mov     eax, [rel g_gm_emb]
    call    gm_scale

    ; RoPE tables at pos: the sliding layers' (g_ctx's), the global layers'
    mov     rdi, [rel gm_save + 8*GMS_COS]
    mov     rsi, [rel gm_save + 8*GMS_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rel gm_save + 8*GMS_HD]
    shr     rcx, 1
    mov     r8, [rsp]
    call    compute_rope_cs
    mov     rdi, [rel gm_cos]
    mov     rsi, [rel gm_sin]
    mov     rdx, [rel gm_inv]
    mov     rcx, [rel g_gm_hdg]
    shr     rcx, 1
    mov     r8, [rsp]
    call    compute_rope_cs
    xor     eax, eax                    ; the sliding layers' first position
    mov     rcx, [rsp]
    inc     rcx
    sub     rcx, [rel g_gm_win]
    cmovbe  rcx, rax                    ; (pos + 1 <= window: from 0)
    mov     [rsp + 80], rcx

    mov     qword [rsp + 16], 0
.layer:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done
    imul    rax, rax, GM_LT_SZ
    add     rax, [rel g_gm_lt]
    mov     r12, rax                    ; the layer's entry
    mov     [rsp + 24], rax
    ; its shape into g_ctx
    test    qword [r12 + GM_FL], GMF_SWA
    jz      .global
    mov     rax, [rel gm_save + 8*GMS_HD]
    mov     rcx, [rel gm_save + 8*GMS_KV]
    mov     rdx, [rel gm_save + 8*GMS_TAB]
    mov     rsi, [rel gm_save + 8*GMS_HB]
    mov     rdi, [rel gm_save + 8*GMS_COS]
    mov     r8, [rel gm_save + 8*GMS_SIN]
    mov     r9, [rsp + 80]
    jmp     .shape
.global:
    mov     rax, [rel g_gm_hdg]
    mov     rcx, [rel g_gm_kvg]
    mov     rdx, [rel gm_tab]
    mov     rsi, [rel gm_save + 8*GMS_HB] ; a head's strip: the sliding head's times hdg / hd
    imul    rsi, rax
    push    rax
    push    rdx
    mov     rax, rsi
    xor     edx, edx
    div     qword [rel gm_save + 8*GMS_HD]
    mov     rsi, rax
    pop     rdx
    pop     rax
    mov     rdi, [rel gm_cos]
    mov     r8, [rel gm_sin]
    xor     r9d, r9d
.shape:
    mov     [rbx + CTX_HEAD_DIM], rax
    mov     [rbx + CTX_N_KV_HEADS], rcx
    mov     [rbx + CTX_KV_TABLE], rdx
    mov     [rbx + CTX_KV_HEAD_BYTES], rsi
    lea     r10, [rax*4]                ; g_kv_rb, the layer's cached row bytes
    cmp     dword [rel g_kv_f16], 0     ; for ga_attend: 32- or 16-bit
    je      .rb_set
    shr     r10, 1
.rb_set:
    mov     [rel g_kv_rb], r10
    mov     [rbx + CTX_BUF_COS], rdi
    mov     [rbx + CTX_BUF_SIN], r8
    mov     [rsp + 72], r9
    mov     [rsp + 32], rax
    mov     [rsp + 40], rcx
    imul    rcx, rax
    mov     [rsp + 56], rcx
    mov     [rbx + CTX_KV_DIM], rcx
    imul    rax, [rbx + CTX_N_HEADS]
    mov     [rsp + 48], rax
    mov     [rbx + CTX_Q_DIM], rax
    mov     rdx, [rel gm_q]
    lea     rdx, [rdx + rax*4]
    mov     [rbx + CTX_BUF_K], rdx
    lea     rdx, [rdx + rcx*4]
    mov     [rbx + CTX_BUF_V], rdx

    ; h = rmsnorm(x, attn_norm); q | k | v = W h
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [r12 + GM_AN]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rcx, [rsp + 48]
    add     rcx, [rsp + 56]
    test    qword [r12 + GM_FL], GMF_V
    jz      .m_qk
    add     rcx, [rsp + 56]
.m_qk:
%if Q4_ON
    xor     edi, edi                    ; Q8_0 or Q4_K rows, or --fast-native's copy
    mov     rsi, [rsp + 16]
    call    gm_setwt
%endif
    mov     rdi, [r12 + GM_WQ]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_Q]
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
    mov     rdi, [rsp + 24]             ; v, head norms, RoPE, KV store, attention
    mov     rsi, [rsp]
    mov     rdx, [rsp + 16]
    call    gm_row
    ; x += rmsnorm(W_o a, post_attention_norm)
    mov     r12, [rsp + 24]
%if Q4_ON
    movzx   edi, byte [r12 + GM_WT + 1]  ; Q8_0 or Q4_K rows
    call    matmul_set_wq4
%endif
    mov     rdi, [r12 + GM_WO]
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rsp + 48]
    call    tp_matmul_q8_0
    mov     r12, [rsp + 24]
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, rdi
    mov     rdx, [r12 + GM_PA]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    ; x += rmsnorm(W_down (gelu(W_gate h') * W_up h'), post_ffw_norm)
    mov     r12, [rsp + 24]
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [r12 + GM_FN]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     r12, [rsp + 24]
%if Q4_ON
    movzx   edi, byte [r12 + GM_WT + 2]  ; Q8_0 or Q4_K rows
    call    matmul_set_wq4
%endif
    mov     rdi, [r12 + GM_WG]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_GATE]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rsi, [rbx + CTX_BUF_UP]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    gm_gelu_mul
    mov     r12, [rsp + 24]
%if Q4_ON
    mov     edi, 3                      ; Q8_0 or Q4_K rows, or --fast-native's copy
    mov     rsi, [rsp + 16]
    call    gm_setwt
%endif
    mov     rdi, [r12 + GM_WD]
    mov     rsi, [rbx + CTX_BUF_GATE]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rbx + CTX_HIDDEN_DIM]
    call    tp_matmul_q8_0
    mov     r12, [rsp + 24]
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, rdi
    mov     rdx, [r12 + GM_PF]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    ; x *= layer_output_scale
    mov     r12, [rsp + 24]
    mov     rax, [r12 + GM_OS]
    mov     eax, [rax]
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rcx, [rbx + CTX_DIM]
    call    gm_scale
    inc     qword [rsp + 16]
    jmp     .layer

.layers_done:
    GM_RESTORE
    mov     rax, [rsp + 8]
    test    rax, rax
    jz      .done
    call    gm_logits
.done:
    add     rsp, 104
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.oom:
    mov     eax, 1                      ; write(2, ...), exit(1): no memory for
    mov     edi, 2                      ; the global layers' buffers
    lea     rsi, [rel gm_e_mem]
    mov     edx, gm_e_mem_len
    syscall
    mov     eax, 60
    mov     edi, 1
    syscall

; ----------------------------------------------------------------------------
; gm_prep(rdi layer entry, rsi pos, rdx layer, rcx the row's q (k and v
; after it), r8 its RoPE cos, r9 sin): one row's work between the q | k | v
; matmul and attention, with g_ctx set to the layer's shape: v (the raw k
; rows where the layer has none), per-head RMSNorm of q, k, v, RoPE of q and
; k, K and V into the cache at pos. Reads no per-row field of g_ctx, so a
; prompt chunk runs it on the pool, a row each (gm_phase GMP_RP). Frame as
; gemma_forward's for the slots the body reads: [rsp] pos, +16 layer, +24
; entry, +32 head_dim, +40 KV heads, +56 KV rows, +64 layer offset in a KV
; block; +80 q, +88 k, +96 v, +104 cos, +112 sin.
; ----------------------------------------------------------------------------
gm_prep:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 136
    lea     rbx, [rel g_ctx]
    mov     [rsp], rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rdi
    mov     [rsp + 80], rcx
    mov     [rsp + 104], r8
    mov     [rsp + 112], r9
    mov     rax, [rbx + CTX_Q_DIM]
    lea     rcx, [rcx + rax*4]
    mov     [rsp + 88], rcx
    mov     rax, [rbx + CTX_KV_DIM]
    mov     [rsp + 56], rax
    lea     rcx, [rcx + rax*4]
    mov     [rsp + 96], rcx
    mov     rax, [rbx + CTX_HEAD_DIM]
    mov     [rsp + 32], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 40], rax
    mov     r12, [rsp + 24]
    test    qword [r12 + GM_FL], GMF_V
    jnz     .p_has_v
    mov     rsi, [rsp + 88]             ; v = the raw k rows
    mov     rdi, [rsp + 96]
    mov     rcx, [rsp + 56]
    cld
    rep     movsd
.p_has_v:
    ; per-head RMSNorm: q (attn_q_norm), k (attn_k_norm), v (no weight)
    mov     r13, [rsp + 80]
    mov     r14, [rbx + CTX_N_HEADS]
    mov     rbp, [r12 + GM_QN]
    call    gm_heads
    mov     r13, [rsp + 88]
    mov     r14, [rsp + 40]
    mov     rbp, [r12 + GM_KN]
    call    gm_heads
    mov     r13, [rsp + 96]
    mov     r14, [rsp + 40]
    lea     rbp, [rel gm_ones]
    call    gm_heads
    ; RoPE (NeoX halves) on q and k
    mov     rdi, [rsp + 80]
    mov     rsi, [rsp + 104]
    mov     rdx, [rsp + 112]
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     r8, [rsp + 32]
    call    rope_apply_avx2
    mov     rdi, [rsp + 88]
    mov     rsi, [rsp + 104]
    mov     rdx, [rsp + 112]
    mov     rcx, [rsp + 40]
    mov     r8, [rsp + 32]
    call    rope_apply_avx2

    ; K, V into the cache: dst = table[pos >> SHIFT] + layer_off + (pos & MASK) * row
    mov     rax, [rsp + 16]
    imul    rax, [rbx + CTX_KV_LAYER_BYTES]
    mov     [rsp + 64], rax
    mov     r14, [rsp + 32]
    mov     ecx, 2
    sub     ecx, [rel g_kv_f16]
    shl     r14, cl                     ; bytes of a cached row
    mov     r15, [rbx + CTX_KV_HEAD_BYTES]
    mov     rcx, [rsp]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     rdi, [rbx + CTX_KV_TABLE]
    mov     rdi, [rdi + rdx*8]
    add     rdi, rax
    and     ecx, KV_BLOCK_MASK
    imul    rcx, r14
    add     rdi, rcx                    ; K row of KV head 0
    mov     rdx, rdi
    add     rdx, [rbx + CTX_KV_V_OFF]   ; V row of KV head 0
    mov     rsi, [rsp + 88]
    mov     r8, [rsp + 96]
    mov     r12, [rsp + 40]
    cmp     dword [rel g_kv_f16], 0
    je      .p_kv_head
.p_kvh_head:                              ; --kv f16: rounded to nearest, ties to even
    xor     r9d, r9d
.p_kvh_lp:
    vmovups ymm0, [rsi + r9*2]
    vmovups ymm1, [r8 + r9*2]
    vcvtps2ph [rdi + r9], ymm0, 0
    vcvtps2ph [rdx + r9], ymm1, 0
    add     r9, 16
    cmp     r9, r14
    jb      .p_kvh_lp
    lea     rsi, [rsi + r14*2]
    lea     r8, [r8 + r14*2]
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .p_kvh_head
    jmp     .p_kv_done
.p_kv_head:
    xor     r9d, r9d
.p_kv_lp:
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    cmp     r9, r14
    jb      .p_kv_lp
    add     rsi, r14
    add     r8, r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .p_kv_head
.p_kv_done:
    vzeroupper
    vzeroupper
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; gm_row(rdi layer entry, rsi pos, rdx layer): one row's work between the
; q | k | v matmul and W_o, with g_ctx set to the layer's shape and pointing
; at the row (CTX_BUF_Q, _K, _V, _ATT_OUT, _COS, _SIN): gm_prep, then
; gm_attn.
; ----------------------------------------------------------------------------
gm_row:
    push    rdi
    push    rsi
    push    rdx
    lea     rax, [rel g_ctx]
    mov     rcx, [rax + CTX_BUF_Q]
    mov     r8, [rax + CTX_BUF_COS]
    mov     r9, [rax + CTX_BUF_SIN]
    call    gm_prep
    pop     rdx
    pop     rsi
    pop     rdi
    jmp     gm_attn

; ----------------------------------------------------------------------------
; gm_attn(rdi layer entry, rsi pos, rdx layer): attention of the row g_ctx
; points at (CTX_BUF_Q, CTX_BUF_ATT_OUT), scale 1, single-head items, over
; pos - window + 1 .. pos on a sliding-window layer (0 .. pos while pos + 1
; <= window), else 0 .. pos; its K and V already in the cache.
; ----------------------------------------------------------------------------
gm_attn:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     r12, rsi
    xor     eax, eax                    ; first position
    test    qword [rdi + GM_FL], GMF_SWA
    jz      .lo
    lea     rcx, [rsi + 1]
    sub     rcx, [rel g_gm_win]
    cmovbe  rcx, rax
    mov     rax, rcx
.lo:
    mov     [rel g_att_lo], rax
    mov     qword [rel ga_pair], 0
    mov     qword [rel g_att_gen], 1
    mov     rdi, rdx
    imul    rdi, [rbx + CTX_KV_LAYER_BYTES]
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     rdx, rax
    shl     rdx, 32
    or      rdx, 0x3F800000             ; 1.0f
    mov     rsi, r12
    mov     rcx, [rbx + CTX_N_HEADS]
    call    ga_attend
    mov     qword [rel g_att_lo], 0
    mov     qword [rel g_att_c0], 0
    mov     qword [rel g_att_gen], 0
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; gm_heads: r14 heads of r13 (the current head_dim apart), RMSNorm in place
; with the weight at rbp (gm_prep). rbx = g_ctx.
gm_heads:
    push    r12
.h_lp:
    mov     rdi, r13
    mov     rsi, r13
    mov     rdx, rbp
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rax, [rbx + CTX_HEAD_DIM]
    lea     r13, [r13 + rax*4]
    dec     r14
    jnz     .h_lp
    pop     r12
    ret

; gm_logits(rax compute_logits: 1 logits, 2 POINT: the final norm's vector
; only): from CTX_BUF_X, with g_ctx's own shape
gm_logits:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     r12, rax
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, rdi
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    cmp     r12, 2
    je      .ret
%if Q4_ON
    mov     edi, [rel g_gm_embq4]       ; the LM head: Q8_0 or Q4_K rows
%if Q6_ON
    cmp     dword [rel g_gg_embq6], 0   ; ... or, fast mode, Q6_K rows only
    je      .lm_set
    mov     edi, 3
    mov     rax, [rbx + CTX_LMHEAD_PTR]
    mov     [rel g_q6w], rax
    mov     dword [rel g_q6nq8], 1
.lm_set:
%endif
    call    matmul_set_wq4
%endif
    mov     rdi, [rbx + CTX_LMHEAD_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
    cmp     dword [rel g_gm_softcap], 0
    je      .ret
    mov     rdi, [rbx + CTX_BUF_LOGITS]
    mov     rsi, [rbx + CTX_VOCAB_SIZE]
    call    gm_softcap
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

%if Q4_ON
;
; gm_setwt(edi = GM_WT byte: 0 q|k|v, 3 ffn_down, rsi = layer; r12 = its
; entry, rbx = g_ctx): matmul_set_wq4 with the matrix's type, or, where the
; layer has --fast-native's copy (gguf.asm gg_e_qkvmix, gg_e_q6reg; GM_WT
; bytes 4, 5), the copy's: 4 = rows below q_dim + kv_dim Q4_K at g_q4mw,
; the rest Q6_K at g_q6w; 3 = Q6_K rows at g_q6w. A prompt being read takes
; the Q8_0 rows (matmul.asm matmul_q4_dispatch), as transformer.asm's
; SET_WQ4. Keeps rcx, rdx.
gm_setwt:
%if Q6_ON
    push    rcx
    push    rdx
    test    edi, edi
    jnz     .down
    cmp     byte [r12 + GM_WT + 4], 0
    je      .plain
    call    .base
    add     rax, [rel g_gg_coff + 8]
    mov     [rel g_q4mw], rax
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    mov     [rel g_q6split], rcx
    add     rax, [rel g_gg_mixa]
    mov     rdx, [rbx + CTX_DIM]
    shr     rdx, 8
    imul    rdx, rdx, 210
    imul    rdx, rcx
    sub     rax, rdx
    mov     [rel g_q6w], rax
    mov     edi, 4
    jmp     .set
.down:
    cmp     byte [r12 + GM_WT + 5], 0
    je      .plain
    call    .base
    add     rax, [rel g_gg_coff + 32]
    mov     [rel g_q6w], rax
    mov     edi, 3
.set:
    mov     dword [rel g_q6nq8], 0
    pop     rdx
    pop     rcx
    jmp     matmul_set_wq4
.base:                                  ; rax = the layer's copies (transformer.asm LAYER_PTRS)
    mov     rax, rsi
    imul    rax, [rel g_gg_cstride]
    add     rax, [rel g_gg_cdelta]
    add     rax, [rbx + CTX_LAYERS_PTR]
    ret
.plain:
    pop     rdx
    pop     rcx
%endif
    movzx   edi, byte [r12 + GM_WT + rdi]
    jmp     matmul_set_wq4
%endif

; gm_emb_row(edi token, rsi out): the embedding row of the token as float32,
; from Q8_0 rows (dequant_row_q8_0) or Q4_K rows (gm_dq4k_row). rbx = g_ctx.
gm_emb_row:
    mov     rdx, [rbx + CTX_DIM]
    mov     eax, edi
%if Q6_ON
    cmp     dword [rel g_gg_embq6], 0   ; fast mode, Q6_K rows: exact mode's
    je      .nq6                        ; values (its Q8_0 row), as transformer.asm
    mov     rdi, rdx
    shr     rdi, 8
    imul    rdi, rdi, 210               ; dim / 256 * 210 bytes
    imul    rdi, rax
    add     rdi, [rbx + CTX_EMB_PTR]
    jmp     q6_dequant_row
.nq6:
%endif
    cmp     dword [rel g_gm_embq4], 0
    jne     .q4
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdi, rdx
    shr     rdi, cl
    add     rdi, rdx                    ; Q8_0 row: dim + dim >> scale_shift bytes
    imul    rdi, rax
    add     rdi, [rbx + CTX_EMB_PTR]
    jmp     dequant_row_q8_0
.q4:
    mov     rdi, rdx
    shr     rdi, 1
    mov     rcx, rdx
    shr     rcx, 4
    add     rdi, rcx                    ; Q4_K row: dim / 2 + dim / 16 bytes
    imul    rdi, rax
    add     rdi, [rbx + CTX_EMB_PTR]
    jmp     gm_dq4k_row

; gm_dq4k_row(rdi row, rsi out, rdx K): a Q4_K row in the engine's layout
; (gguf.asm gg_q4k_row: the codes, then 16 header bytes per super-block) as
; float32, llama.cpp's dequantize_row_q4_K: (d * sc) * q - dmin * m, each
; operation rounded on its own (aarch64/gemma.inc: the same operations)
gm_dq4k_row:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r8, rdx
    shr     r8, 1
    add     r8, rdi                     ; headers
    mov     r9, rdx
    shr     r9, 8                       ; super-blocks
.sb:
    test    r9, r9
    jz      .done
    movzx   eax, word [r8]
    vmovd   xmm6, eax
    CVTPH2PS4 xmm6, xmm5                ; d
    movzx   eax, word [r8 + 2]
    vmovd   xmm7, eax
    CVTPH2PS4 xmm7, xmm5                ; dmin
    mov     r10d, [r8 + 12]             ; high bits: scale j at 2j, min j at 16 + 2j
    xor     ebx, ebx                    ; j
.j:
    movzx   eax, byte [r8 + 4 + rbx]
    mov     r11d, eax
    and     eax, 15
    shr     r11d, 4
    lea     ecx, [rbx + rbx]
    mov     edx, r10d
    shr     edx, cl
    mov     r12d, edx
    and     edx, 3
    shl     edx, 4
    or      eax, edx                    ; sc
    shr     r12d, 16
    and     r12d, 3
    shl     r12d, 4
    or      r11d, r12d                  ; m
    vcvtsi2ss xmm0, xmm0, eax
    vmulss  xmm0, xmm6, xmm0            ; d * sc
    vcvtsi2ss xmm1, xmm1, r11d
    vmulss  xmm1, xmm7, xmm1            ; dmin * m
    mov     eax, ebx
    shr     eax, 1
    shl     eax, 5
    lea     r13, [rdi + rax]            ; 32 code bytes: low nibbles j even, high j odd
    mov     ecx, ebx
    and     ecx, 1
    shl     ecx, 2
    xor     r14d, r14d
.l:
    movzx   eax, byte [r13 + r14]
    shr     eax, cl
    and     eax, 15
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm2, xmm0, xmm2
    vsubss  xmm2, xmm2, xmm1
    vmovss  [rsi], xmm2
    add     rsi, 4
    inc     r14d
    cmp     r14d, 32
    jb      .l
    inc     ebx
    cmp     ebx, 8
    jb      .j
    add     rdi, 128
    add     r8, 16
    dec     r9
    jmp     .sb
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%if PREFILL_BATCHED
; ----------------------------------------------------------------------------
; void gemma_chunk(uint32 *tokens rdi, uint64 n rsi, uint64 pos0 rdx,
;                  int compute_logits rcx): n (2 .. GM_CB) prompt tokens at
; positions pos0 .. pos0 + n - 1, each matrix read once for all n through
; the batched matmul (bb_quant, bb_matmul); everything else row by row in
; gemma_forward's order with its routines, so every row gets the bytes it
; gets one token at a time. Logits (compute_logits) of the last row only;
; its hidden state is left in CTX_BUF_X as gemma_forward leaves it.
; Frame: [rsp] pos0, +8 compute_logits, +16 layer, +24 its entry, +32
; head_dim, +40 KV heads, +48 q rows, +56 KV rows, +64 layer offset in a KV
; block, +72 n, +80 tokens, +88 row b, +96 q|k|v row bytes, +104 rope row bytes
; ----------------------------------------------------------------------------
gemma_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 120                    ; 6 pushes + 120 + ret: 16-byte aligned
    mov     [rsp], rdx
    mov     [rsp + 8], rcx
    mov     [rsp + 72], rsi
    mov     [rsp + 80], rdi
    lea     rbx, [rel g_ctx]
    cmp     dword [rel g_gm_ready], 0
    jne     .ready
    call    gm_setup
    test    eax, eax
    jnz     gemma_forward.oom
.ready:
    call    gm_tab_fill
%if Q8V_QUANT
    ; --fast / --fast-prompt with Q4_K matrices: the chunk's rows through
    ; q4kf (llama.cpp's q8_K inputs; AMX where the CPU has it) but the one
    ; whose logits are taken, as transformer_forward_batch does
    cmp     dword [rel g_q4f_on], 0
    je      .kf_no
    cmp     dword [rel g_q4kf_off], 0
    jne     .kf_no
    mov     rcx, [rbx + CTX_N_LAYERS]
    mov     rax, [rel g_gm_lt]
.kf_lt:
    test    rcx, rcx
    jz      .kf_no
    cmp     byte [rax + GM_WT + 0], 2   ; ET_Q4K
    je      .kf_on
    cmp     byte [rax + GM_WT + 1], 2   ; ET_Q4K
    je      .kf_on
    cmp     byte [rax + GM_WT + 2], 2   ; ET_Q4K
    je      .kf_on
    cmp     byte [rax + GM_WT + 3], 2   ; ET_Q4K
    je      .kf_on
    add     rax, GM_LT_SZ
    dec     rcx
    jmp     .kf_lt
.kf_on:
    mov     rsi, [rsp + 72]
    cmp     qword [rsp + 8], 0
    je      .kf_n
    dec     rsi
.kf_n:
    cmp     rsi, 2
    jb      .kf_no
    mov     edi, 1
    call    matmul_q4kf_set
.kf_no:
%endif
    GM_SAVE
%if Q4_ON
    xor     edi, edi                    ; every matrix Q8_0
    call    matmul_set_wq4
%endif
    mov     rax, [rel gm_scr]
    mov     [rbx + CTX_BUF_ATT_SCR], rax
    mov     rax, [rbx + CTX_N_HEADS]    ; a q | k | v row: q rows of the global
    imul    rax, [rel g_gm_hdg]         ; layers, KV rows of the sliding ones
    mov     rcx, [rbx + CTX_N_KV_HEADS] ; (as gm_q)
    imul    rcx, [rbx + CTX_HEAD_DIM]
    lea     rax, [rax + rcx*2]
    shl     rax, 2
    mov     [rsp + 96], rax
    mov     rax, [rbx + CTX_HEAD_DIM]
    add     rax, [rel g_gm_hdg]
    shl     rax, 2
    mov     [rsp + 104], rax            ; a row's cos | sin, sliding then global

    ; per row: embedding row * sqrt(dim), its RoPE tables
    mov     qword [rsp + 88], 0
.emb:
    mov     rdi, [rsp + 80]
    mov     rcx, [rsp + 88]
    mov     edi, [rdi + rcx*4]
    mov     rsi, [rbx + CTX_DIM]
    imul    rsi, rcx
    shl     rsi, 2
    add     rsi, [rel gmc_x]
    mov     r12, rsi
    call    gm_emb_row
    mov     rdi, r12
    mov     rcx, [rbx + CTX_DIM]
    mov     eax, [rel g_gm_emb]
    call    gm_scale
    mov     r12, [rsp + 88]
    imul    r12, [rsp + 104]
    add     r12, [rel gmc_rope]
    mov     r13, [rsp]
    add     r13, [rsp + 88]             ; its position
    mov     rcx, [rel gm_save + 8*GMS_HD]
    shr     rcx, 1
    mov     rdi, r12
    lea     rsi, [r12 + rcx*4]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     r8, r13
    call    compute_rope_cs
    mov     rax, [rel gm_save + 8*GMS_HD]
    lea     r12, [r12 + rax*4]
    mov     rcx, [rel g_gm_hdg]
    shr     rcx, 1
    mov     rdi, r12
    lea     rsi, [r12 + rcx*4]
    mov     rdx, [rel gm_inv]
    mov     r8, r13
    call    compute_rope_cs
    inc     qword [rsp + 88]
    mov     rax, [rsp + 88]
    cmp     rax, [rsp + 72]
    jb      .emb

    mov     qword [rsp + 16], 0
.layer:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done
    imul    rax, rax, GM_LT_SZ
    add     rax, [rel g_gm_lt]
    mov     r12, rax
    mov     [rsp + 24], rax
    test    qword [r12 + GM_FL], GMF_SWA
    jz      .global
    mov     rax, [rel gm_save + 8*GMS_HD]
    mov     rcx, [rel gm_save + 8*GMS_KV]
    mov     rdx, [rel gm_save + 8*GMS_TAB]
    mov     rsi, [rel gm_save + 8*GMS_HB]
    jmp     .shape
.global:
    mov     rax, [rel g_gm_hdg]
    mov     rcx, [rel g_gm_kvg]
    mov     rdx, [rel gm_tab]
    mov     rsi, [rel gm_save + 8*GMS_HB] ; as gemma_forward
    imul    rsi, rax
    push    rax
    push    rdx
    mov     rax, rsi
    xor     edx, edx
    div     qword [rel gm_save + 8*GMS_HD]
    mov     rsi, rax
    pop     rdx
    pop     rax
.shape:
    mov     [rbx + CTX_HEAD_DIM], rax
    mov     [rbx + CTX_N_KV_HEADS], rcx
    mov     [rbx + CTX_KV_TABLE], rdx
    mov     [rbx + CTX_KV_HEAD_BYTES], rsi
    lea     r10, [rax*4]                ; g_kv_rb, the layer's cached row bytes
    cmp     dword [rel g_kv_f16], 0     ; for ga_attend: 32- or 16-bit
    je      .rb_set
    shr     r10, 1
.rb_set:
    mov     [rel g_kv_rb], r10
    mov     [rsp + 32], rax
    mov     [rsp + 40], rcx
    imul    rcx, rax
    mov     [rsp + 56], rcx
    mov     [rbx + CTX_KV_DIM], rcx
    imul    rax, [rbx + CTX_N_HEADS]
    mov     [rsp + 48], rax
    mov     [rbx + CTX_Q_DIM], rax
    mov     rax, [rsp + 16]
    imul    rax, [rbx + CTX_KV_LAYER_BYTES]
    mov     [rsp + 64], rax

    ; xb_b = rmsnorm(x_b, attn_norm), quantized into slot b
    mov     r12, [rsp + 24]
    mov     rax, [r12 + GM_AN]
    mov     [rel gmp_w1], rax
    mov     edi, GMP_NQ
    mov     rsi, [rbx + CTX_DIM]
    call    .run
    ; q | k | v rows of every row
    mov     r12, [rsp + 24]
    mov     rax, [rsp + 48]
    add     rax, [rsp + 56]
    test    qword [r12 + GM_FL], GMF_V
    jz      .m_qk
    add     rax, [rsp + 56]
.m_qk:
%if Q4_ON
    movzx   edi, byte [r12 + GM_WT + 0]  ; Q8_0 or Q4_K rows
    call    matmul_set_wq4
%endif
    mov     rdi, [r12 + GM_WQ]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rel gmc_qkv]
    mov     r9, [rsp + 96]
    call    .mm

    ; per row on the pool: v, head norms, RoPE, KV store (gm_prep)
    mov     rax, [rsp + 24]
    mov     [rel gmp_ent], rax
    mov     rax, [rsp + 16]
    mov     [rel gmp_ent + 8], rax      ; layer
    mov     rax, [rsp]
    mov     [rel gmp_ent + 16], rax     ; pos0
    xor     eax, eax                    ; the row's RoPE table: a global layer's
    mov     r12, [rsp + 24]             ; after the sliding one
    test    qword [r12 + GM_FL], GMF_SWA
    jnz     .rope_s
    mov     rax, [rel gm_save + 8*GMS_HD]
    shl     rax, 2
.rope_s:
    mov     [rel gmp_ent + 24], rax
    mov     rax, [rsp + 96]
    mov     [rel gmp_ent + 32], rax     ; q | k | v row bytes
    mov     rax, [rsp + 104]
    mov     [rel gmp_ent + 40], rax     ; RoPE row bytes
    xor     esi, esi
    mov     edi, GMP_RP
    call    .run
    ; per row: attention (gm_attn), a pool job each
    mov     qword [rsp + 88], 0
.row:
    mov     rax, [rsp + 88]
    imul    rax, [rsp + 96]
    add     rax, [rel gmc_qkv]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rsp + 88]
    mov     rcx, [rbx + CTX_N_HEADS]
    imul    rcx, [rel g_gm_hdg]
    imul    rax, rcx
    shl     rax, 2
    add     rax, [rel gmc_att]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp]
    add     rsi, [rsp + 88]
    mov     rdx, [rsp + 16]
    call    gm_attn
    inc     qword [rsp + 88]
    mov     rax, [rsp + 88]
    cmp     rax, [rsp + 72]
    jb      .row

    ; x_b += rmsnorm(W_o a_b, post_attention_norm), then xb_b =
    ; rmsnorm(x_b, ffn_norm)
    mov     edi, GMP_AO
    mov     rsi, [rsp + 48]
    call    .run
    mov     r12, [rsp + 24]
%if Q4_ON
    movzx   edi, byte [r12 + GM_WT + 1]  ; Q8_0 or Q4_K rows
    call    matmul_set_wq4
%endif
    mov     rdi, [r12 + GM_WO]
    mov     rcx, [rsp + 48]
    mov     r8, [rel gmc_xb]
    mov     r9, [rbx + CTX_DIM]
    shl     r9, 2
    mov     rax, [rbx + CTX_DIM]
    call    .mm
    mov     r12, [rsp + 24]
    mov     rax, [r12 + GM_PA]
    mov     [rel gmp_w1], rax
    mov     rax, [r12 + GM_FN]
    mov     [rel gmp_w2], rax
    mov     edi, GMP_PN
    mov     rsi, [rbx + CTX_DIM]
    call    .run
    ; x_b += rmsnorm(W_down (gelu(W_gate h'_b) * W_up h'_b), post_ffw_norm),
    ; then x_b *= layer_output_scale
    mov     r12, [rsp + 24]
%if Q4_ON
    movzx   edi, byte [r12 + GM_WT + 2]  ; Q8_0 or Q4_K rows
    call    matmul_set_wq4
%endif
    mov     rdi, [r12 + GM_WG]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rel gmc_gu]
    mov     r9, [rbx + CTX_HIDDEN_DIM]
    shl     r9, 3
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    add     rax, rax
    call    .mm
    mov     edi, GMP_GE
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    call    .run
    mov     r12, [rsp + 24]
%if Q4_ON
    movzx   edi, byte [r12 + GM_WT + 3]  ; Q8_0 or Q4_K rows
    call    matmul_set_wq4
%endif
    mov     rdi, [r12 + GM_WD]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    mov     r8, [rel gmc_xb]
    mov     r9, [rbx + CTX_DIM]
    shl     r9, 2
    mov     rax, [rbx + CTX_DIM]
    call    .mm
    mov     r12, [rsp + 24]
    mov     rax, [r12 + GM_PF]
    mov     [rel gmp_w1], rax
    mov     rax, [r12 + GM_OS]
    mov     [rel gmp_w2], rax
    mov     edi, GMP_PS
    mov     rsi, [rbx + CTX_DIM]
    call    .run
    inc     qword [rsp + 16]
    jmp     .layer

.layers_done:
    GM_RESTORE
    mov     rsi, [rsp + 72]             ; the last row's x into CTX_BUF_X
    dec     rsi
    imul    rsi, [rbx + CTX_DIM]
    shl     rsi, 2
    add     rsi, [rel gmc_x]
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rcx, [rbx + CTX_DIM]
    cld
    rep     movsd
%if Q8V_QUANT
    xor     edi, edi
    xor     esi, esi
    call    matmul_q4kf_set
%endif
    mov     rax, [rsp + 8]
    add     rsp, 120
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    test    rax, rax
    jnz     gm_logits
    ret

; .run(edi op, rsi K quantized): gm_phase op on every row, across the pool
; (gm_job; BB_RUN_Q's grouping of rows where the quantized tables want it).
; Frame 16 deeper.
.run:
    sub     rsp, 8
    mov     [rel gmp_op], edi
    lea     rdi, [rel gm_job]
    mov     [rsp], rsi
    mov     rsi, [rsp + 72 + 16]
    BB_RUN_Q [rsp]
    add     rsp, 8
    ret

; .mm: bb_matmul(W rdi, K rcx, out r8, stride r9, M rax) for the chunk's rows.
; Frame 16 deeper.
.mm:
    sub     rsp, 8
    mov     rdx, [rsp + 72 + 16]
    mov     [rel bb_n], rdx
    call    bb_matmul
    mov     qword [rel bb_n], 0
    add     rsp, 8
    ret

; gm_job(i0, i1): gm_phase(gmp_op) for rows [i0, i1) (tp_run)
gm_job:
    BB_JOB_ENTER 8
.lp:
    cmp     r12, r13
    jae     .done
    mov     rdi, r12
    call    gm_phase
    inc     r12
    jmp     .lp
.done:
    BB_JOB_LEAVE 8

; gm_phase(rdi row b): one row's work between gemma_chunk's matmuls, as
; gemma_forward does it for one token (gmp_op; gmp_w1, gmp_w2 its weights):
;   GMP_NQ  xb = rmsnorm(x, w1), quantized
;   GMP_AO  the attention row quantized
;   GMP_PN  xb = rmsnorm(xb, w1); x += xb; xb = rmsnorm(x, w2), quantized
;   GMP_GE  gate = gelu(gate) * up, quantized
;   GMP_PS  xb = rmsnorm(xb, w1); x += xb; x *= *w2
;   GMP_RP  gm_prep of the row (gmp_ent)
gm_phase:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    mov     r13, [rbx + CTX_DIM]
    imul    r13, r12
    shl     r13, 2
    mov     r14, r13
    add     r13, [rel gmc_x]            ; x_b
    add     r14, [rel gmc_xb]           ; xb_b
    mov     eax, [rel gmp_op]
    cmp     eax, GMP_RP
    je      .rp
    cmp     eax, GMP_AO
    je      .ao
    cmp     eax, GMP_GE
    je      .ge
    cmp     eax, GMP_NQ
    je      .nq
    mov     rdi, r14                    ; GMP_PN, GMP_PS
    mov     rsi, r14
    mov     rdx, [rel gmp_w1]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, r13
    mov     rsi, r14
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    cmp     dword [rel gmp_op], GMP_PS
    je      .ps
.nq:
    mov     rdi, r14
    mov     rsi, r13
    mov     rdx, [rel gmp_w1]
    cmp     dword [rel gmp_op], GMP_PN
    jne     .nq_w
    mov     rdx, [rel gmp_w2]
.nq_w:
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, r14
    mov     rsi, [rbx + CTX_DIM]
    jmp     .quant
.ps:
    mov     rdi, r13
    mov     rcx, [rbx + CTX_DIM]
    mov     rax, [rel gmp_w2]
    mov     eax, [rax]
    call    gm_scale
    jmp     .ret
.rp:
    mov     rdi, [rel gmp_ent]
    mov     rdx, [rel gmp_ent + 8]
    mov     rsi, [rel gmp_ent + 16]
    add     rsi, r12
    mov     rcx, [rel gmp_ent + 32]
    imul    rcx, r12
    add     rcx, [rel gmc_qkv]
    mov     r8, [rel gmp_ent + 40]
    imul    r8, r12
    add     r8, [rel gmc_rope]
    add     r8, [rel gmp_ent + 24]
    mov     r9, [rbx + CTX_HEAD_DIM]
    shr     r9, 1
    lea     r9, [r8 + r9*4]
    call    gm_prep
    jmp     .ret
.ao:
    mov     rdi, [rbx + CTX_N_HEADS]
    imul    rdi, [rel g_gm_hdg]
    imul    rdi, r12
    shl     rdi, 2
    add     rdi, [rel gmc_att]
    mov     rsi, [rbx + CTX_Q_DIM]
    jmp     .quant
.ge:
    mov     rdi, [rbx + CTX_HIDDEN_DIM]
    imul    rdi, r12
    shl     rdi, 3
    add     rdi, [rel gmc_gu]
    mov     r15, rdi
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    lea     rsi, [rdi + rdx*4]
    call    gm_gelu_mul
    mov     rdi, r15
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
.quant:
    mov     rdx, r12
    call    bb_quant
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
%endif

section .rodata
align 32
gm_ones:    times 512 dd 1.0            ; the weight of v's RMSNorm (none: times 1)
i_gm_abs:   dd 0x7FFFFFFF
i_gm_sign:  dd 0x80000000
f_gm_one:   dd 1.0
f_gm_k1:    dd 1.5957691216057308       ; 2 sqrt(2 / pi)
f_gm_k2:    dd 0.07135481627159595      ; 0.044715 * 2 sqrt(2 / pi)
gm_e_mem:   db "error: not enough memory for the Gemma 4 global layers' buffers", 10
gm_e_mem_len equ $ - gm_e_mem

section .bss
alignb 8
g_gm_on:        resq 1                  ; 1: a gemma4 model (gguf.asm gg_publish; arch_reset clears it)
g_gm_lt:        resq 1                  ; its layers: GM_LT_SZ bytes each (constants.inc GM_*)
g_gm_hdg:       resq 1                  ; the global layers' head width and KV heads
g_gm_kvg:       resq 1
g_gm_win:       resq 1                  ; attention.sliding_window
g_gm_ropeff:    resq 1                  ; rope_freqs.weight: g_gm_hdg / 2 divisors
g_gm_softcap:   resd 1                  ; final_logit_softcapping (f32 bits), 0: none
g_gm_thetag:    resd 1                  ; rope.freq_base (f32 bits): the global layers'
g_gm_emb:       resd 1                  ; sqrt(dim) (f32 bits), the embedding's scale
g_gm_embq4:     resd 1                  ; the embedding's rows: 0 Q8_0, ET_Q4K Q4_K (gguf.asm)
g_gm_ready:     resd 1                  ; gm_setup done for this model
%if PREFILL_BATCHED
gmc_x:          resq 1                  ; gemma_chunk's rows (gm_setup)
gmc_xb:         resq 1
gmc_qkv:        resq 1
gmc_att:        resq 1
gmc_gu:         resq 1
gmc_rope:       resq 1
gmc_szx:        resq 1
gmc_szq:        resq 1
gmc_sza:        resq 1
gmc_szg:        resq 1
gmp_ent:        resq 6                  ; gm_phase GMP_RP: layer entry, layer, pos0, RoPE offset, row bytes
gmp_op:         resd 1                  ; gm_phase: the step, its weights
gmp_w1:         resq 1
gmp_w2:         resq 1
%endif
gm_save:        resq GM_NSAVE
gm_mem:         resq 1
gm_bytes:       resq 1
gm_szq:         resq 1
gm_sza:         resq 1
gm_szs:         resq 1
gm_szr:         resq 1
gm_szt:         resq 1
gm_q:           resq 1
gm_att:         resq 1
gm_scr:         resq 1
gm_inv:         resq 1
gm_cos:         resq 1
gm_sin:         resq 1
gm_tab:         resq 1
gm_tab0:        resq 1                  ; the mapping gm_tab was filled for

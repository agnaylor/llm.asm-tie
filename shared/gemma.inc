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
global g_gm_s
global g_gm_kva
global g_gm_ne
global g_gm_nk
global g_gm_nf
global g_gm_ple
global g_gm_plemb
global g_gm_plprj
global g_gm_plnrm
extern fast_expf_avx2
extern exp_f64
extern q35_rows_xp

%define GM_MAX_KX 16                    ; experts per token at most (gguf.asm GM_MAX_K)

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

; gm_vmul(rdi x, rsi w, rcx n): x[i] *= w[i], n a multiple of 8. Clobbers
; ymm0.
gm_vmul:
    test    rcx, rcx
    jz      .done
    vmovups ymm0, [rdi]
    vmulps  ymm0, ymm0, [rsi]
    vmovups [rdi], ymm0
    add     rdi, 32
    add     rsi, 32
    sub     rcx, 8
    jmp     gm_vmul
.done:
    vzeroupper
    ret

; ----------------------------------------------------------------------------
; gm_ple_fin(rdi pin, rsi tmp, edx token): the layers' per-layer inputs of a
; token (E2B, E4B), from pin = per_layer_model_proj x (layers * ple floats),
; llama.cpp's project_per_layer_inputs: per layer pin_l = rmsnorm(pin_l,
; eps / (1 / sqrtf(dim))^2) * (proj_norm / sqrtf(2)); then pin += row * (sqrtf(ple) /
; sqrtf(2)), the token's row of per_layer_token_embd (Q8_0 rows) dequantized
; into tmp. rbx = g_ctx. Thread-safe (chunk rows on the pool).
; ----------------------------------------------------------------------------
gm_ple_fin:
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, [rbx + CTX_N_LAYERS]
    imul    r14, [rel g_gm_ple]         ; layers * ple
    mov     eax, edx
    mov     rdi, r14
    shr     rdi, 4
    add     rdi, r14                    ; a Q8_0 row: K + K / 16 bytes
    imul    rdi, rax
    add     rdi, [rel g_gm_plemb]
    mov     rsi, r13
    mov     rdx, r14
    call    dequant_row_q8_0
    mov     rdi, r13
    mov     rcx, r14
    mov     eax, [rel gm_ptsc]
    call    gm_scale
    xor     r15d, r15d
.l:
    cmp     r15, r14
    jae     .add
    lea     rdi, [r12 + r15*4]
    mov     rsi, rdi
    mov     rdx, [rel gm_plw]
    mov     rcx, [rel g_gm_ple]
    vmovss  xmm0, [rel gm_peps]
    call    rmsnorm_avx2
    add     r15, [rel g_gm_ple]
    jmp     .l
.add:
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    call    vec_add_avx2
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; gm_ple_layer(rdi x, rsi pin_l, rdx xb, rcx layer entry): x += rmsnorm(W_proj
; (gelu(W_gate x) * pin_l), post_norm), llama.cpp's per-layer embedding of a
; layer, one token (gemma_forward). gm_pg the gate. rbx = g_ctx.
; ----------------------------------------------------------------------------
gm_ple_layer:
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
%if Q4_ON
    xor     edi, edi
    call    matmul_set_wq4
%endif
    mov     rdi, [r15 + GM_PG]
    mov     rsi, r12
    mov     rdx, [rel gm_pg]
    mov     rcx, [rel g_gm_ple]
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
    mov     rdi, [rel gm_pg]
    mov     rsi, r13
    mov     rdx, [rel g_gm_ple]
    call    gm_gelu_mul
    mov     rdi, [r15 + GM_PP]
    mov     rsi, [rel gm_pg]
    mov     rdx, r14
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rel g_gm_ple]
    call    tp_matmul_q8_0
    mov     rdi, r14
    mov     rsi, r14
    mov     rdx, [r15 + GM_PN]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, r12
    mov     rsi, r14
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; gm_route(rdi logits, rsi sel, rdx w, rcx lv): the experts a token takes
; (26B-A4B): the g_gm_nk largest logits (larger first; an equal logit keeps
; the lower id; NaN as -inf, -0 as +0) into sel (u32) / lv, and their weights
; w_j = e_j / S, e_j = (float)exp_f64(l_j - l_max), S their float sum in rank
; order (llama.cpp: softmax over all experts, the selected ones divided by
; their sum; the same values), into w. moe.inc's moe_route, for gemma4.
; Thread-safe (chunk rows on the pool).
; ----------------------------------------------------------------------------
gm_route:
    push    r12
    push    r13
    push    r14
    sub     rsp, 16
    mov     r13, rdx
    mov     r14, rcx
    mov     r8, rcx                     ; lv
    mov     r9, rsi                     ; sel
    mov     r10, rdi
    mov     r11, [rel g_gm_nk]
    xor     ecx, ecx                    ; e
    xor     edx, edx                    ; entries
    vxorps  xmm3, xmm3, xmm3
    vmovss  xmm4, [rel f_gm_ninf]
.tk:
    cmp     rcx, [rel g_gm_ne]
    jae     .tk_done
    vmovss  xmm0, [r10 + rcx*4]
    vucomiss xmm0, xmm0
    jnp     .tk_num
    vmovaps xmm0, xmm4                  ; NaN -> -inf
.tk_num:
    vaddss  xmm0, xmm0, xmm3            ; -0 -> +0
    cmp     rdx, r11
    jb      .tk_add
    vucomiss xmm0, [r8 + r11*4 - 4]
    jbe     .tk_next                    ; not above the last: out
    lea     rsi, [r11 - 1]
    jmp     .tk_shift
.tk_add:
    mov     rsi, rdx
    inc     rdx
.tk_shift:
    test    rsi, rsi
    jz      .tk_put
    vmovss  xmm1, [r8 + rsi*4 - 4]
    vucomiss xmm1, xmm0
    jae     .tk_put                     ; stays ahead (larger, or equal with a lower id)
    vmovss  [r8 + rsi*4], xmm1
    mov     eax, [r9 + rsi*4 - 4]
    mov     [r9 + rsi*4], eax
    dec     rsi
    jmp     .tk_shift
.tk_put:
    vmovss  [r8 + rsi*4], xmm0
    mov     [r9 + rsi*4], ecx
.tk_next:
    inc     rcx
    jmp     .tk
.tk_done:
    mov     dword [rsp], 0              ; S
    xor     r12d, r12d
.wt:
    vmovss  xmm0, [r14 + r12*4]
    vsubss  xmm0, xmm0, [r14]
    vcvtss2sd xmm0, xmm0, xmm0
    call    exp_f64
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovss  [r13 + r12*4], xmm0
    vmovss  xmm1, [rsp]
    vaddss  xmm1, xmm1, xmm0
    vmovss  [rsp], xmm1
    inc     r12
    cmp     r12, [rel g_gm_nk]
    jb      .wt
    xor     ecx, ecx
.wdiv:
    vmovss  xmm0, [r13 + rcx*4]
    vdivss  xmm0, xmm0, [rsp]
    vmovss  [r13 + rcx*4], xmm0
    inc     rcx
    cmp     rcx, [rel g_gm_nk]
    jb      .wdiv
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; gm_moe_rt(rdi layer entry, rsi x, rdx xr, rcx logits, r8 sel, r9 w; [rsp+8]
; lv, [rsp+16] xe): a token's route (26B-A4B), llama.cpp's gemma4 graph:
; xr = rmsnorm(x) * (1 / sqrtf(dim)) * ffn_gate_inp.scale; logits[e] =
; router[e] . xr (float32 dots, dot_f32_avx2); gm_route; xe = rmsnorm(x,
; pre_ffw_norm_2), the experts' input. rbx = g_ctx. Thread-safe.
; ----------------------------------------------------------------------------
gm_moe_rt:
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 32
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     [rsp], r8
    mov     [rsp + 8], r9
    mov     rax, [rsp + 32 + 48]
    mov     [rsp + 16], rax             ; lv
    mov     rax, [rsp + 32 + 56]
    mov     [rsp + 24], rax             ; xe
    mov     rdi, r14
    mov     rsi, r13
    mov     rdx, [rel gm_onesd]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, r14
    mov     rcx, [rbx + CTX_DIM]
    mov     eax, [rel gm_rdim]
    call    gm_scale
    mov     rdi, r14
    mov     rsi, [r12 + GM_RS]
    mov     rcx, [rbx + CTX_DIM]
    call    gm_vmul
    xor     ebp, ebp
.rt:
    cmp     rbp, [rel g_gm_ne]
    jae     .rt_done
    mov     rdi, rbp
    imul    rdi, [rbx + CTX_DIM]
    shl     rdi, 2
    add     rdi, [r12 + GM_RT]
    mov     rsi, r14
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    vmovss  [r15 + rbp*4], xmm0
    inc     rbp
    jmp     .rt
.rt_done:
    vzeroupper
    mov     rdi, r15
    mov     rsi, [rsp]
    mov     rdx, [rsp + 8]
    mov     rcx, [rsp + 16]
    call    gm_route
    mov     rdi, [rsp + 24]
    mov     rsi, r13
    mov     rdx, [r12 + GM_P2]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; ----------------------------------------------------------------------------
; gm_moe(rdi layer entry, rsi x): the experts of a 26B-A4B layer for one
; token, llama.cpp's gemma4 graph (gm_moe_rt's operations; llama.cpp's
; mul_mat_id: one pool job for every selected expert's gate | up rows, one
; for their down rows):
;   router logits: a pool job over the experts (gm_rt_range); gm_route;
;   xe = rmsnorm(x, pre_ffw_norm_2), quantized once; gate | up of the k
;   experts (gm_gu_range); h_j = gelu(gate_j) * up_j, each quantized;
;   the down rows of the k experts and, per output row, gm_mo = sum over j in
;   rank order of (y_j * scale[e_j]) * w_j (gm_dn_range).
; Every row is a 1-token row of matmul.asm (q35_rows_xp): the bytes of
; tp_matmul_q8_0 on the same activations. rbx = g_ctx.
; ----------------------------------------------------------------------------
gm_moe:
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     r12, rdi
    mov     r13, rsi
    mov     rdi, [rel gm_xr]
    mov     rdx, [rel gm_onesd]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, [rel gm_xr]
    mov     rcx, [rbx + CTX_DIM]
    mov     eax, [rel gm_rdim]
    call    gm_scale
    mov     rdi, [rel gm_xr]
    mov     rsi, [r12 + GM_RS]
    mov     rcx, [rbx + CTX_DIM]
    call    gm_vmul
    mov     rax, [r12 + GM_RT]
    mov     [rel gmj_rt], rax
    lea     rdi, [rel gm_rt_range]
    mov     rsi, [rel g_gm_ne]
    call    tp_run
    mov     rdi, [rel gm_lg]
    lea     rsi, [rel gm_sel]
    lea     rdx, [rel gm_w]
    lea     rcx, [rel gm_lv]
    call    gm_route
    mov     rdi, [rel gm_xe]
    mov     rsi, r13
    mov     rdx, [r12 + GM_P2]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    ; bytes of an expert's gate | up rows (2F of dim) and down rows (dim of F)
    movzx   eax, byte [r12 + GM_WT + 6]
    mov     rcx, [rbx + CTX_DIM]
    mov     r14, rcx
    shr     r14, 4
    test    eax, eax
    jz      .gu_q8
    shr     rcx, 1
.gu_q8:
    add     r14, rcx
    imul    r14, [rel g_gm_nf]
    add     r14, r14
    mov     [rel gmj_rsgu], r14
    movzx   eax, byte [r12 + GM_WT + 7]
    mov     rcx, [rel g_gm_nf]
    mov     r15, rcx
    shr     r15, 4
    test    eax, eax
    jz      .dn_q8
    shr     rcx, 1
.dn_q8:
    add     r15, rcx
    imul    r15, [rbx + CTX_DIM]
    mov     [rel gmj_rsdn], r15
    mov     rax, [r12 + GM_EGU]
    mov     [rel gmj_egu], rax
    mov     rax, [r12 + GM_EDN]
    mov     [rel gmj_edn], rax
    mov     rax, [r12 + GM_DS]
    mov     [rel gmj_ds], rax
    ; xe quantized once into record 0 (the experts' gate | up type)
    movzx   ecx, byte [r12 + GM_WT + 6]
    xor     edx, edx
    call    .xp
    mov     rdi, [rel gm_xe]
    mov     rsi, [rbx + CTX_DIM]
    mov     rax, [rel gmj_xp]
    mov     rdx, [rax]
    mov     rcx, [rax + 8]
    mov     r8, [rax + 16]
    call    quantize_x_q8_0_to
    mov     rsi, [rel g_gm_nk]
    imul    rsi, [rel g_gm_nf]
    shr     rsi, 1                      ; k * 2F / 4 row blocks
    lea     rdi, [rel gm_gu_range]
    call    tp_run
    ; h_j = gelu(gate_j) * up_j, quantized into record j + 1 (the down type)
    xor     ebp, ebp
.h:
    cmp     rbp, [rel g_gm_nk]
    jae     .h_done
    mov     rdi, [rel g_gm_nf]
    imul    rdi, rbp
    shl     rdi, 3
    add     rdi, [rel gm_hall]
    mov     r14, rdi
    mov     rdx, [rel g_gm_nf]
    lea     rsi, [rdi + rdx*4]
    call    gm_gelu_mul
    movzx   ecx, byte [r12 + GM_WT + 7]
    lea     rdx, [rbp + 1]
    call    .xp
    mov     rdi, r14
    mov     rsi, [rel g_gm_nf]
    mov     rdx, [rax]
    mov     rcx, [rax + 8]
    mov     r8, [rax + 16]
    call    quantize_x_q8_0_to
    inc     rbp
    jmp     .h
.h_done:
    mov     rsi, [rbx + CTX_DIM]
    shr     rsi, 4                      ; output row blocks of 16
    lea     rdi, [rel gm_dn_range]
    call    tp_run
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret
; .xp(edx record, ecx type) -> rax = the record: codes, scales, sums in its
; slot of gmj_xq, the type
.xp:
    mov     rax, rdx
    shl     rax, 5
    add     rax, [rel gmj_xp]
    mov     rsi, rdx
    imul    rsi, [rel gmj_xqs]
    add     rsi, [rel gmj_xq]
    mov     [rax], rsi
    mov     rdi, [rel gmj_xqk]
    add     rsi, rdi
    mov     [rax + 8], rsi
    shr     rdi, 2
    add     rsi, rdi
    mov     [rax + 16], rsi
    mov     [rax + 24], rcx
    ret

; gm_rt_range(rdi i0, rsi i1): router logits of experts [i0, i1) (gm_moe)
gm_rt_range:
    push    rbx
    push    rbp
    push    r12
    lea     rax, [rel g_ctx]
    mov     rbp, [rax + CTX_DIM]
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    cmp     rbx, r12
    jae     .done
    mov     rdi, rbx
    imul    rdi, rbp
    shl     rdi, 2
    add     rdi, [rel gmj_rt]
    mov     rsi, [rel gm_xr]
    mov     rdx, rbp
    call    dot_f32_avx2
    mov     rax, [rel gm_lg]
    vmovss  [rax + rbx*4], xmm0
    inc     rbx
    jmp     .lp
.done:
    vzeroupper
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gm_gu_range(rdi i0, rsi i1): row blocks [i0, i1) of the k experts' gate |
; up rows (gm_moe): block b is rows 4 (b mod F/2) .. + 4 of [gate F | up F]
; of the expert of rank b / (F / 2), into gm_hall + its rank's 2F floats
gm_gu_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     rbp, [rel g_gm_nf]
    shr     rbp, 1                      ; blocks per expert
.lp:
    cmp     rbx, r12
    jae     .done
    mov     rax, rbx
    xor     edx, edx
    div     rbp                         ; rax = rank, rdx = block
    mov     r13, rax
    lea     rcx, [rel gm_sel]
    mov     ecx, [rcx + rax*4]
    mov     rdi, rcx
    imul    rdi, [rel gmj_rsgu]
    add     rdi, [rel gmj_egu]
    mov     rsi, [rel gmj_xp]
    mov     rax, [rel g_gm_nf]
    imul    rax, r13
    shl     rax, 3
    add     rax, [rel gm_hall]
    lea     r8, [rdx*4]
    lea     r9, [r8 + 4]
    mov     rdx, rax
    lea     rax, [rel g_ctx]
    mov     rcx, [rax + CTX_DIM]
    call    q35_rows_xp
    inc     rbx
    jmp     .lp
.done:
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gm_dn_range(rdi i0, rsi i1): output row blocks [i0, i1) of 16 (gm_moe): the
; k experts' down rows (record j + 1) into gm_yall + rank j's dim floats, then
; gm_mo = (y_0 * scale[e_0]) * w_0 + (y_1 * scale[e_1]) * w_1 + ... (each
; product and sum rounded, rank order: gm_moe's earlier operations)
gm_dn_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    lea     rax, [rel g_ctx]
    mov     r14, [rax + CTX_DIM]
.lp:
    cmp     rbx, r12
    jae     .done
    xor     ebp, ebp                    ; rank
.ex:
    cmp     rbp, [rel g_gm_nk]
    jae     .comb
    lea     rcx, [rel gm_sel]
    mov     ecx, [rcx + rbp*4]
    mov     rdi, rcx
    imul    rdi, [rel gmj_rsdn]
    add     rdi, [rel gmj_edn]
    lea     rsi, [rbp + 1]
    shl     rsi, 5
    add     rsi, [rel gmj_xp]
    mov     rdx, r14
    imul    rdx, rbp
    shl     rdx, 2
    add     rdx, [rel gm_yall]
    mov     rcx, [rel g_gm_nf]
    mov     r8, rbx
    shl     r8, 4
    lea     r9, [r8 + 16]
    call    q35_rows_xp
    inc     rbp
    jmp     .ex
.comb:
    mov     r13, rbx
    shl     r13, 6                      ; byte offset of the block's 16 floats
    mov     r15, [rel gm_yall]
    lea     rcx, [rel gm_sel]
    mov     ecx, [rcx]
    mov     rax, [rel gmj_ds]
    vbroadcastss ymm4, [rax + rcx*4]
    vbroadcastss ymm5, [rel gm_w]
    vmulps  ymm0, ymm4, [r15 + r13]
    vmulps  ymm1, ymm4, [r15 + r13 + 32]
    vmulps  ymm0, ymm0, ymm5
    vmulps  ymm1, ymm1, ymm5
    mov     ebp, 1
.cj:
    cmp     rbp, [rel g_gm_nk]
    jae     .cst
    mov     rax, r14
    imul    rax, rbp
    lea     rdx, [r15 + rax*4]
    lea     rcx, [rel gm_sel]
    mov     ecx, [rcx + rbp*4]
    mov     rax, [rel gmj_ds]
    vbroadcastss ymm4, [rax + rcx*4]
    lea     rax, [rel gm_w]
    vbroadcastss ymm5, [rax + rbp*4]
    vmulps  ymm2, ymm4, [rdx + r13]
    vmulps  ymm3, ymm4, [rdx + r13 + 32]
    vmulps  ymm2, ymm2, ymm5
    vmulps  ymm3, ymm3, ymm5
    vaddps  ymm0, ymm0, ymm2
    vaddps  ymm1, ymm1, ymm3
    inc     rbp
    jmp     .cj
.cst:
    mov     rax, [rel gm_mo]
    vmovups [rax + r13], ymm0
    vmovups [rax + r13 + 32], ymm1
    inc     rbx
    jmp     .lp
.done:
    vzeroupper
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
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
    call    gm_kvrows                   ; KV rows (the larger kind)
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
    call    gm_kvrows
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
    call    gm_setup2
    test    eax, eax
    jnz     .oom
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

; gm_setup2 (gm_setup): the buffers of the per-layer embeddings (E2B, E4B:
; the layers' inputs, a dequantized row, the gate; proj_norm times 1 / sqrt 2,
; llama.cpp's folding) and of the experts (26B-A4B: ones for the router's
; RMSNorm, its input and logits, the experts' input, gate | up, an expert's
; output, their sum); for chunks, per row. -> eax = 0, or -1: no memory.
; rbx = g_ctx.
gm_setup2:
    push    r12
    push    r13
    push    r14
    mov     r12, [rbx + CTX_N_LAYERS]   ; floats: ple rows (layers * ple), twice, per
    imul    r12, [rel g_gm_ple]         ; chunk row, + plw + gate
%if PREFILL_BATCHED
    shl     r12, GM_CB_SHIFT
%endif
    shl     r12, 1
    mov     rax, [rel g_gm_ple]         ; gate: ple per chunk row
%if PREFILL_BATCHED
    shl     rax, GM_CB_SHIFT
%endif
    add     r12, rax
    add     r12, [rel g_gm_ple]
    xor     r13d, r13d
    cmp     qword [rel g_gm_ne], 0
    je      .sz
    mov     r13, [rbx + CTX_DIM]        ; ones, router input, experts' input, output, sum
    imul    r13, r13, 5
    add     r13, [rel g_gm_ne]          ; logits
    mov     rax, [rel g_gm_nf]
    add     r13, rax                    ; gate | up
    add     r13, rax
    mov     rax, [rel g_gm_nf]          ; decode: the k experts' gate | up and outputs,
    add     rax, rax                    ; their k + 1 quantized inputs (dim + dim / 2
    add     rax, [rbx + CTX_DIM]        ; bytes each: codes, scales, sums), 32-byte records
    imul    rax, [rel g_gm_nk]
    add     r13, rax
    mov     rax, [rbx + CTX_DIM]
    lea     rax, [rax*2 + 64]
    mov     rcx, [rel g_gm_nk]
    inc     rcx
    imul    rax, rcx
    add     r13, rax
%if PREFILL_BATCHED
    ; chunk rows (GM_CB each): router input, logits, experts' input, sel | w | lv
    ; (16 each), gate | up, an expert's output, the k outputs; counts, list
    mov     rax, [rbx + CTX_DIM]
    imul    rax, rax, 3
    add     rax, [rel g_gm_ne]
    add     rax, 48
    add     rax, [rel g_gm_nf]
    add     rax, [rel g_gm_nf]
    mov     rcx, [rbx + CTX_DIM]
    imul    rcx, [rel g_gm_nk]
    add     rax, rcx
    add     rax, 16
    shl     rax, GM_CB_SHIFT
    add     r13, rax
    mov     rax, [rel g_gm_ne]
    lea     r13, [r13 + rax*2 + 16]     ; counts, cursors
%endif
.sz:
    lea     rdi, [r12 + r13]
    test    rdi, rdi
    jz      .ok
    lea     rdi, [rdi*4 + 4096 + 4095]
    and     rdi, -4096
    call    sys_mmap_anon
    test    rax, rax
    js      .oom
    cmp     qword [rel g_gm_ple], 0
    je      .moe
    mov     rcx, [rbx + CTX_N_LAYERS]
    imul    rcx, [rel g_gm_ple]
%if PREFILL_BATCHED
    shl     rcx, GM_CB_SHIFT
%endif
    mov     [rel gm_pin], rax
    lea     rax, [rax + rcx*4]
    mov     [rel gm_ptmp], rax
    lea     rax, [rax + rcx*4]
    mov     [rel gm_plw], rax
    mov     rcx, [rel g_gm_ple]
    mov     rsi, [rel g_gm_plnrm]       ; plw = proj_norm * (1 / sqrtf(2))
    vmovss  xmm1, [rel f_gm_one]
    vmovss  xmm2, [rel f_gm_two]
    vsqrtss xmm2, xmm2, xmm2
    vdivss  xmm1, xmm1, xmm2
    xor     edx, edx
.plw:
    vmulss  xmm0, xmm1, [rsi + rdx*4]
    vmovss  [rax + rdx*4], xmm0
    inc     rdx
    cmp     rdx, rcx
    jb      .plw
    lea     rax, [rax + rcx*4]
    mov     [rel gm_pg], rax
    lea     rax, [rax + rcx*4]
    ; eps of the projection's RMSNorm: eps / (1 / sqrtf(dim))^2; the rows'
    ; scale sqrtf(ple) / sqrtf(2) (llama.cpp's float operations)
    vcvtsi2ss xmm0, xmm0, dword [rbx + CTX_DIM]
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel f_gm_one]
    vdivss  xmm1, xmm1, xmm0
    vmulss  xmm1, xmm1, xmm1
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    vdivss  xmm0, xmm0, xmm1
    vmovss  [rel gm_peps], xmm0
    vcvtsi2ss xmm0, xmm0, dword [rel g_gm_ple]
    vsqrtss xmm0, xmm0, xmm0
    vdivss  xmm0, xmm0, xmm2
    vmovss  [rel gm_ptsc], xmm0
.moe:
    cmp     qword [rel g_gm_ne], 0
    je      .ok
    mov     rcx, [rbx + CTX_DIM]
    mov     [rel gm_onesd], rax
    vmovss  xmm0, [rel f_gm_one]
    xor     edx, edx
.ones:
    vmovss  [rax + rdx*4], xmm0
    inc     rdx
    cmp     rdx, rcx
    jb      .ones
    lea     rax, [rax + rcx*4]
    mov     [rel gm_xr], rax
    lea     rax, [rax + rcx*4]
    mov     [rel gm_xe], rax
    lea     rax, [rax + rcx*4]
    mov     [rel gm_y], rax
    lea     rax, [rax + rcx*4]
    mov     [rel gm_mo], rax
    lea     rax, [rax + rcx*4]
    mov     [rel gm_lg], rax
    mov     rcx, [rel g_gm_ne]
    lea     rax, [rax + rcx*4]
    mov     [rel gm_hb], rax
    mov     rcx, [rel g_gm_nf]
    lea     rax, [rax + rcx*8]
    mov     [rel gm_hall], rax          ; decode: k gate | up, k outputs, k + 1 inputs
    mov     rcx, [rel g_gm_nf]
    shl     rcx, 3
    imul    rcx, [rel g_gm_nk]
    add     rax, rcx
    mov     [rel gm_yall], rax
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    imul    rcx, [rel g_gm_nk]
    add     rax, rcx
    mov     [rel gmj_xp], rax
    mov     rcx, [rel g_gm_nk]
    inc     rcx
    shl     rcx, 5
    add     rax, rcx
    add     rax, 63
    and     rax, -64
    mov     [rel gmj_xq], rax
    mov     rcx, [rbx + CTX_DIM]        ; a record's slot: codes (K), scales (K / 8),
    cmp     rcx, [rel g_gm_nf]          ; sums: K the larger of dim and F
    jae     .xqk
    mov     rcx, [rel g_gm_nf]
.xqk:
    add     rcx, 63
    and     rcx, -64
    mov     [rel gmj_xqk], rcx
    lea     rdx, [rcx*2]
    mov     [rel gmj_xqs], rdx
    mov     rcx, [rel g_gm_nk]
    inc     rcx
    imul    rcx, rdx
    add     rax, rcx
%if PREFILL_BATCHED
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, GM_CB_SHIFT + 2        ; bytes of dim floats per chunk row
    mov     [rel gmc_mxr], rax
    add     rax, rcx
    mov     [rel gmc_mxe], rax
    add     rax, rcx
    mov     [rel gmc_myt], rax
    add     rax, rcx
    mov     [rel gmc_mys], rax
    mov     rdx, rcx
    imul    rdx, [rel g_gm_nk]
    add     rax, rdx
    mov     [rel gmc_mlg], rax
    mov     rcx, [rel g_gm_ne]
    shl     rcx, GM_CB_SHIFT + 2
    add     rax, rcx
    mov     [rel gmc_msel], rax
    add     rax, 64 << GM_CB_SHIFT
    mov     [rel gmc_mw], rax
    add     rax, 64 << GM_CB_SHIFT
    mov     [rel gmc_mlv], rax
    add     rax, 64 << GM_CB_SHIFT
    mov     [rel gmc_mh], rax
    mov     rcx, [rel g_gm_nf]
    shl     rcx, GM_CB_SHIFT + 3
    add     rax, rcx
    mov     [rel gmc_mlst], rax
    mov     rcx, 64 << GM_CB_SHIFT
    add     rax, rcx
    mov     [rel gmc_mcnt], rax
    mov     rcx, [rel g_gm_ne]
    lea     rax, [rax + rcx*4 + 4]
    mov     [rel gmc_mcur], rax
%endif
    ; the router's input scale 1 / sqrtf(dim)
    vcvtsi2ss xmm0, xmm0, dword [rbx + CTX_DIM]
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel f_gm_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rel gm_rdim], xmm1
.ok:
    xor     eax, eax
    jmp     .ret
.oom:
    mov     eax, -1
.ret:
    pop     r14
    pop     r13
    pop     r12
    ret

; gm_kvrows -> rcx = the larger of a sliding and a global layer's KV rows
; (g_ctx's header shape: rbx = g_ctx). Keeps the other registers.
gm_kvrows:
    push    rdx
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    imul    rcx, [rbx + CTX_HEAD_DIM]
    mov     rdx, [rel g_gm_kvg]
    imul    rdx, [rel g_gm_hdg]
    cmp     rdx, rcx
    cmova   rcx, rdx
    pop     rdx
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
    cmp     qword [rel g_gm_ple], 0     ; E2B / E4B: the layers' per-layer inputs
    je      .no_ple
    mov     rdi, [rel g_gm_plprj]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rel gm_pin]
    mov     rcx, [rbx + CTX_N_LAYERS]
    imul    rcx, [rel g_gm_ple]
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
    mov     rdi, [rel gm_pin]
    mov     rsi, [rel gm_ptmp]
    mov     edx, r15d
    call    gm_ple_fin
.no_ple:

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
    cmp     qword [rsp + 8], 0          ; no logits wanted: layers from S on write
    jne     .all                        ; no KV, nothing after them is read
    cmp     rax, [rel g_gm_s]
    jae     .layers_done
.all:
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
    test    qword [r12 + GM_FL], GMF_SH ; (q alone where the layer reads another's KV)
    jnz     .m_qk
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
    mov     rcx, [r12 + GM_HID]
    add     rcx, rcx
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
    mov     r12, [rsp + 24]
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rdx, [r12 + GM_HID]
    lea     rsi, [rdi + rdx*4]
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
    mov     r8, [r12 + GM_HID]
    call    tp_matmul_q8_0
    mov     r12, [rsp + 24]
    test    qword [r12 + GM_FL], GMF_MOE ; 26B-A4B: xb = rmsnorm(xb, post_ffw_norm_1)
    jz      .no_moe                     ; + rmsnorm(experts, post_ffw_norm_2)
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, rdi
    mov     rdx, [r12 + GM_P1]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, [rsp + 24]
    mov     rsi, [rbx + CTX_BUF_X]
    call    gm_moe
    mov     r12, [rsp + 24]
    mov     rdi, [rel gm_mo]
    mov     rsi, rdi
    mov     rdx, [r12 + GM_PO2]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rel gm_mo]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    mov     r12, [rsp + 24]
.no_moe:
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
    cmp     qword [rel g_gm_ple], 0     ; E2B / E4B: x += the layer's per-layer embedding
    je      .no_pl
    mov     rsi, [rsp + 16]
    imul    rsi, [rel g_gm_ple]
    shl     rsi, 2
    add     rsi, [rel gm_pin]
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rsp + 24]
    call    gm_ple_layer
.no_pl:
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
    test    qword [r12 + GM_FL], GMF_SH ; another layer's KV: q's norm and RoPE only
    jnz     .p_q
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
    jmp     .p_k
.p_q:
    mov     r13, [rsp + 80]
    mov     r14, [rbx + CTX_N_HEADS]
    mov     rbp, [r12 + GM_QN]
    call    gm_heads
    mov     rdi, [rsp + 80]
    mov     rsi, [rsp + 104]
    mov     rdx, [rsp + 112]
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     r8, [rsp + 32]
    call    rope_apply_avx2
    jmp     .p_ret
.p_k:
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
.p_ret:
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
    mov     rdi, [rdi + GM_KVL]         ; the KV of this layer, or of the one it reads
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
    mov     [rel gmc_kfn], rsi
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
    call    gm_kvrows                   ; (as gm_q)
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
    cmp     qword [rel g_gm_ple], 0     ; E2B / E4B: per_layer_model_proj x_b for every
    je      .no_ple                     ; row, then each row's per-layer inputs
    mov     edi, GMP_XQ
    mov     rsi, [rbx + CTX_DIM]
    call    .run
    mov     rdi, [rel g_gm_plprj]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rel gm_pin]
    mov     rax, [rbx + CTX_N_LAYERS]
    imul    rax, [rel g_gm_ple]
    lea     r9, [rax*4]
    call    .mm
    mov     rax, [rsp + 80]
    mov     [rel gmp_tok], rax
    mov     edi, GMP_PF
    xor     esi, esi
    call    .run
.no_ple:

    mov     qword [rsp + 16], 0
.layer:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done
    cmp     rax, [rel g_gm_s]           ; layers from S on write no KV: only the row
    jne     .all                        ; whose logits are taken goes on, or none
    cmp     qword [rsp + 72], 1
    je      .all
    cmp     qword [rsp + 8], 0
    je      .layers_done
    call    .last_row
.all:
    mov     rax, [rsp + 16]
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
    test    qword [r12 + GM_FL], GMF_SH
    jnz     .m_qk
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
    ; attention. The first rows whose attention is one chunk from position
    ; 0 (positions below ATT_CHUNK and, on a sliding layer, the window): one
    ; pool job over their (row, head) items (gm_attr_job), each the item
    ; ga_attend runs for that row; the rest per row (gm_attn), a job each
    mov     eax, ATT_CHUNK
    mov     r12, [rsp + 24]
    test    qword [r12 + GM_FL], GMF_SWA
    jz      .ar_lim
    mov     rcx, [rel g_gm_win]
    cmp     rcx, rax
    cmovb   rax, rcx
.ar_lim:
    mov     qword [rsp + 88], 0
    sub     rax, [rsp]
    jbe     .row_chk
    cmp     rax, [rsp + 72]
    jbe     .ar_n
    mov     rax, [rsp + 72]
.ar_n:
    cmp     rax, 2
    jb      .row_chk
    mov     [rsp + 88], rax             ; the rows from here on: per row
    mov     rcx, [rsp + 96]
    mov     [rel gmr_qs], rcx
    mov     rcx, [rbx + CTX_N_HEADS]
    imul    rcx, [rel g_gm_hdg]
    shl     rcx, 2
    mov     [rel gmr_os], rcx
    mov     rcx, [rsp]
    mov     [rel gmr_pos0], rcx
    mov     rcx, [r12 + GM_KVL]
    imul    rcx, [rbx + CTX_KV_LAYER_BYTES]
    mov     [rel gmr_off], rcx
    mov     r13, rax
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    shl     rax, 32
    or      rax, 0x3F800000             ; 1.0f
    mov     [rel gmr_sc], rax
    mov     qword [rel g_att_lo], 0
    mov     qword [rel g_att_c0], 0
    mov     qword [rel ga_pair], 0
    mov     qword [rel g_att_gen], 1
    mov     qword [rbx + CTX_GA_NCHUNK], 1
    lea     rdi, [rel gm_attr_job]
    mov     rsi, r13
    imul    rsi, [rbx + CTX_N_HEADS]
    call    tp_run
    mov     qword [rel g_att_gen], 0
.row_chk:
    mov     rax, [rsp + 88]
    cmp     rax, [rsp + 72]
    jae     .row_end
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
.row_end:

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
    mov     rax, [r12 + GM_HID]         ; (rows HIDDEN_DIM * 2 apart: the widest layer's)
    mov     [rel gmp_hid], rax
    mov     rdi, [r12 + GM_WG]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rel gmc_gu]
    mov     r9, [rbx + CTX_HIDDEN_DIM]
    shl     r9, 3
    add     rax, rax
    call    .mm
    mov     edi, GMP_GE
    mov     rsi, [rel gmp_hid]
    call    .run
    mov     r12, [rsp + 24]
%if Q4_ON
    movzx   edi, byte [r12 + GM_WT + 3]  ; Q8_0 or Q4_K rows
    call    matmul_set_wq4
%endif
    mov     rdi, [r12 + GM_WD]
    mov     rcx, [rel gmp_hid]
    mov     r8, [rel gmc_xb]
    mov     r9, [rbx + CTX_DIM]
    shl     r9, 2
    mov     rax, [rbx + CTX_DIM]
    call    .mm
    mov     r12, [rsp + 24]
    test    qword [r12 + GM_FL], GMF_MOE ; 26B-A4B: each row's route on the pool, the
    jz      .no_moe                     ; experts by expert (each read once for its rows),
    mov     [rel gmp_ent], r12          ; then each row's xb = rmsnorm(xb, post_ffw_norm_1)
    mov     edi, GMP_MR                 ; + rmsnorm(sum, post_ffw_norm_2) on the pool
    xor     esi, esi
    call    .run
%if Q8V_QUANT
    xor     edi, edi                    ; (the experts on decode's kernels)
    xor     esi, esi
    call    matmul_q4kf_set
%endif
    call    .experts
%if Q8V_QUANT
    mov     rsi, [rel gmc_kfn]
    test    rsi, rsi
    jz      .kf_back
    mov     edi, 1
    call    matmul_q4kf_set
.kf_back:
%endif
    mov     r12, [rsp + 24]
    mov     rax, [r12 + GM_P1]
    mov     [rel gmp_w1], rax
    mov     rax, [r12 + GM_PO2]
    mov     [rel gmp_w2], rax
    mov     edi, GMP_MC
    xor     esi, esi
    call    .run
    mov     r12, [rsp + 24]
.no_moe:
    mov     rax, [r12 + GM_PF]
    mov     [rel gmp_w1], rax
    mov     rax, [r12 + GM_OS]
    mov     [rel gmp_w2], rax
    cmp     qword [rel g_gm_ple], 0
    jne     .ple_l
    mov     edi, GMP_PS
    mov     rsi, [rbx + CTX_DIM]
    call    .run
    inc     qword [rsp + 16]
    jmp     .layer
.ple_l:                                 ; E2B / E4B: x_b += rmsnorm(xb_b, post_ffw_norm),
    mov     edi, GMP_PA                 ; then x_b += rmsnorm(W_proj (gelu(W_gate x_b) *
    xor     esi, esi                    ; pin_b), post_norm), x_b *= layer_output_scale
    call    .run
    mov     edi, GMP_XQ
    mov     rsi, [rbx + CTX_DIM]
    call    .run
%if Q4_ON
    xor     edi, edi
    call    matmul_set_wq4
%endif
    mov     r12, [rsp + 24]
    mov     rdi, [r12 + GM_PG]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rel gm_pg]
    mov     rax, [rel g_gm_ple]
    lea     r9, [rax*4]
    call    .mm
    mov     rax, [rsp + 16]
    mov     [rel gmp_lay], rax
    mov     edi, GMP_PG
    mov     rsi, [rel g_gm_ple]
    call    .run
    mov     r12, [rsp + 24]
    mov     rdi, [r12 + GM_PP]
    mov     rcx, [rel g_gm_ple]
    mov     r8, [rel gmc_xb]
    mov     r9, [rbx + CTX_DIM]
    shl     r9, 2
    mov     rax, [rbx + CTX_DIM]
    call    .mm
    mov     r12, [rsp + 24]
    mov     rax, [r12 + GM_PN]
    mov     [rel gmp_w1], rax
    mov     edi, GMP_PL
    xor     esi, esi
    call    .run
    inc     qword [rsp + 16]
    jmp     .layer

; .experts: the experts of the layer [rsp + 24 + 8] for the chunk's rows,
; routed (GMP_MR): each expert with rows once, its rows' inputs in batch
; slots 0 .. n_e - 1: h = gelu(gate xe) * (up xe), y = (down h) * scale[e] *
; w, into the row's slot of its rank in gmc_mys (gm_moe's operations, so
; each row gets decode's bytes). Frame 8 deeper.
.experts:
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 32                     ; [rsp] gate | up bytes, +8 down bytes, +16 e, +24 n_e
    mov     r12, [rsp + 24 + 8 + 72]    ; the layer entry (frame: 5 pushes + 32 + ret)
    ; rows by expert: counts, offsets, the list of (row << 4 | rank)
    mov     rdi, [rel gmc_mcnt]
    mov     rcx, [rel g_gm_ne]
    inc     rcx
    xor     eax, eax
    rep     stosd
    mov     r8, [rel gmc_mcnt]
    mov     r9, [rel gmc_msel]
    xor     r10d, r10d                  ; b
.cnt_b:
    cmp     r10, [rsp + 72 + 8 + 72]
    jae     .cnt_done
    xor     r11d, r11d                  ; j
.cnt_j:
    mov     rax, r10
    shl     rax, 4
    add     rax, r11
    mov     eax, [r9 + rax*4]
    inc     dword [r8 + rax*4 + 4]
    inc     r11
    cmp     r11, [rel g_gm_nk]
    jb      .cnt_j
    inc     r10
    jmp     .cnt_b
.cnt_done:
    xor     ecx, ecx                    ; offsets; cursors = offsets
    mov     r11, [rel gmc_mcur]
.off:
    mov     eax, [r8 + rcx*4]
    mov     [r11 + rcx*4], eax
    add     [r8 + rcx*4 + 4], eax
    inc     rcx
    cmp     rcx, [rel g_gm_ne]
    jb      .off
    mov     rdi, [rel gmc_mlst]
    xor     r10d, r10d
.lst_b:
    cmp     r10, [rsp + 72 + 8 + 72]
    jae     .lst_done
    xor     edx, edx
.lst_j:
    mov     rax, r10
    shl     rax, 4
    add     rax, rdx
    mov     eax, [r9 + rax*4]
    mov     ecx, [r11 + rax*4]
    inc     dword [r11 + rax*4]
    mov     rax, r10
    shl     eax, 4
    or      eax, edx
    mov     [rdi + rcx*4], eax
    inc     rdx
    cmp     rdx, [rel g_gm_nk]
    jb      .lst_j
    inc     r10
    jmp     .lst_b
.lst_done:
    ; bytes of an expert's gate | up rows and of its down rows
    movzx   eax, byte [r12 + GM_WT + 6]
    mov     rcx, [rbx + CTX_DIM]
    mov     rdx, rcx
    shr     rdx, 4
    test    eax, eax
    jz      .x_gq8
    shr     rcx, 1
.x_gq8:
    add     rdx, rcx
    imul    rdx, [rel g_gm_nf]
    add     rdx, rdx
    mov     [rsp], rdx
    movzx   eax, byte [r12 + GM_WT + 7]
    mov     rcx, [rel g_gm_nf]
    mov     rdx, rcx
    shr     rdx, 4
    test    eax, eax
    jz      .x_dq8
    shr     rcx, 1
.x_dq8:
    add     rdx, rcx
    imul    rdx, [rbx + CTX_DIM]
    mov     [rsp + 8], rdx
    mov     qword [rsp + 16], 0
.x_e:
    mov     rax, [rsp + 16]
    cmp     rax, [rel g_gm_ne]
    jae     .x_done
    mov     r8, [rel gmc_mcnt]
    mov     r13d, [r8 + rax*4]          ; first list entry
    mov     ecx, [r8 + rax*4 + 4]
    sub     ecx, r13d
    jz      .x_next
    mov     [rsp + 24], rcx             ; n_e
    ; the rows' inputs into slots 0 .. n_e - 1
    xor     r14d, r14d
.x_q1:
    mov     rax, [rel gmc_mlst]
    lea     rcx, [r13 + r14]
    mov     eax, [rax + rcx*4]
    shr     eax, 4                      ; b
    imul    rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     rdi, [rel gmc_mxe]
    add     rdi, rax
    mov     rsi, [rbx + CTX_DIM]
    mov     rdx, r14
    call    bb_quant
    inc     r14
    cmp     r14, [rsp + 24]
    jb      .x_q1
%if Q4_ON
    movzx   edi, byte [r12 + GM_WT + 6]
    call    matmul_set_wq4
%endif
    mov     rdi, [rsp + 16]
    imul    rdi, [rsp]
    add     rdi, [r12 + GM_EGU]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rel gmc_mh]
    mov     r9, [rel g_gm_nf]
    shl     r9, 3
    mov     rax, [rel g_gm_nf]
    add     rax, rax
    mov     rdx, [rsp + 24]
    mov     [rel bb_n], rdx
    call    bb_matmul
    mov     qword [rel bb_n], 0
    xor     r14d, r14d
.x_h:
    mov     rdi, [rel g_gm_nf]
    imul    rdi, r14
    shl     rdi, 3
    add     rdi, [rel gmc_mh]
    mov     r15, rdi
    mov     rdx, [rel g_gm_nf]
    lea     rsi, [rdi + rdx*4]
    call    gm_gelu_mul
    mov     rdi, r15
    mov     rsi, [rel g_gm_nf]
    mov     rdx, r14
    call    bb_quant
    inc     r14
    cmp     r14, [rsp + 24]
    jb      .x_h
%if Q4_ON
    movzx   edi, byte [r12 + GM_WT + 7]
    call    matmul_set_wq4
%endif
    mov     rdi, [rsp + 16]
    imul    rdi, [rsp + 8]
    add     rdi, [r12 + GM_EDN]
    mov     rcx, [rel g_gm_nf]
    mov     r8, [rel gmc_myt]
    mov     r9, [rbx + CTX_DIM]
    shl     r9, 2
    mov     rax, [rbx + CTX_DIM]
    mov     rdx, [rsp + 24]
    mov     [rel bb_n], rdx
    call    bb_matmul
    mov     qword [rel bb_n], 0
    xor     r14d, r14d
.x_y:
    mov     r15, [rbx + CTX_DIM]
    imul    r15, r14
    shl     r15, 2
    add     r15, [rel gmc_myt]          ; y of slot i
    mov     rdi, r15
    mov     rax, [r12 + GM_DS]
    mov     rcx, [rsp + 16]
    mov     eax, [rax + rcx*4]
    mov     rcx, [rbx + CTX_DIM]
    call    gm_scale
    mov     rax, [rel gmc_mlst]
    lea     rcx, [r13 + r14]
    mov     ebp, [rax + rcx*4]          ; b << 4 | j
    mov     rax, [rel gmc_mw]
    mov     eax, [rax + rbp*4]
    mov     rdi, r15
    mov     rcx, [rbx + CTX_DIM]
    call    gm_scale
    mov     eax, ebp                    ; into slot b * k + j of gmc_mys
    shr     eax, 4
    imul    rax, [rel g_gm_nk]
    and     ebp, 15
    add     rax, rbp
    imul    rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     rdi, [rel gmc_mys]
    add     rdi, rax
    mov     rsi, r15
    mov     rcx, [rbx + CTX_DIM]
    cld
    rep     movsd
    inc     r14
    cmp     r14, [rsp + 24]
    jb      .x_y
.x_next:
    inc     qword [rsp + 16]
    jmp     .x_e
.x_done:
%if Q4_ON
    xor     edi, edi
    call    matmul_set_wq4
%endif
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; .last_row: the chunk's last row becomes its only one (x, RoPE tables, the
; per-layer inputs; pos0, n), read as the other rows' kernels read it. Frame
; 8 deeper.
.last_row:
    mov     rax, [rsp + 72 + 8]
    dec     rax
    add     [rsp + 8], rax              ; pos0
    mov     rsi, rax
    imul    rsi, [rbx + CTX_DIM]
    shl     rsi, 2
    add     rsi, [rel gmc_x]
    mov     rdi, [rel gmc_x]
    mov     rcx, [rbx + CTX_DIM]
    cld
    rep     movsd
    mov     rax, [rsp + 72 + 8]
    dec     rax
    mov     rsi, rax
    imul    rsi, [rsp + 104 + 8]
    add     rsi, [rel gmc_rope]
    mov     rdi, [rel gmc_rope]
    mov     rcx, [rsp + 104 + 8]
    rep     movsb
    cmp     qword [rel g_gm_ple], 0
    je      .lr_n
    mov     rcx, [rbx + CTX_N_LAYERS]
    imul    rcx, [rel g_gm_ple]
    mov     rsi, [rsp + 72 + 8]
    dec     rsi
    imul    rsi, rcx
    shl     rsi, 2
    add     rsi, [rel gm_pin]
    mov     rdi, [rel gm_pin]
    rep     movsd
.lr_n:
    mov     qword [rsp + 72 + 8], 1
%if Q8V_QUANT
    xor     edi, edi                    ; (the row whose logits are taken: not on q4kf)
    xor     esi, esi
    mov     [rel gmc_kfn], rsi
    call    matmul_q4kf_set
%endif
    ret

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
    mov     [rel gmc_kfn], rsi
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

; gm_attr_job(i0, i1) (tp_run): items r * heads + h of gemma_chunk's first
; rows (gmr_*): gqa_attn_ctx's item h of row r, on a copy of g_ctx with the
; row's q and output and a score buffer of its own (positions below
; ATT_CHUNK: one chunk, written straight to the output, nothing to merge)
%define GAR_SCR   (CTX_GA_SIZE + 63)
gm_attr_job:
    BB_JOB_ENTER (CTX_GA_SIZE + ATT_CHUNK * 4 + 64 + 8)
    mov     rdi, rsp
    mov     rsi, rbx
    mov     ecx, CTX_GA_SIZE
    rep movsb
.lp:
    cmp     r12, r13
    jae     .done
    mov     rax, r12
    xor     edx, edx
    div     qword [rbx + CTX_N_HEADS]
    mov     r15, rax                    ; row
    mov     r14, rdx                    ; head
    imul    rax, [rel gmr_qs]
    add     rax, [rel gmc_qkv]
    mov     [rsp + CTX_BUF_Q], rax
    mov     rax, r15
    imul    rax, [rel gmr_os]
    add     rax, [rel gmc_att]
    mov     [rsp + CTX_BUF_ATT_OUT], rax
    mov     rax, r14                    ; head h's scores at the buffer
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2
    lea     rcx, [rsp + GAR_SCR]
    and     rcx, -64
    sub     rcx, rax
    mov     [rsp + CTX_BUF_ATT_SCR], rcx
    mov     rdi, [rel gmr_off]
    mov     rsi, r15
    add     rsi, [rel gmr_pos0]
    mov     rdx, [rel gmr_sc]
    mov     rcx, r14
    lea     r8, [r14 + 1]
    mov     r9, rsp
    call    gqa_attn_ctx
    inc     r12
    jmp     .lp
.done:
    BB_JOB_LEAVE (CTX_GA_SIZE + ATT_CHUNK * 4 + 64 + 8)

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
    cmp     eax, GMP_XQ
    je      .xq
    cmp     eax, GMP_PG
    je      .pg
    cmp     eax, GMP_PF
    je      .pf
    cmp     eax, GMP_MR
    je      .mr
    cmp     eax, GMP_MC
    je      .mc
    mov     rdi, r14                    ; GMP_PN, GMP_PS, GMP_PA, GMP_PL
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
    cmp     dword [rel gmp_op], GMP_PL
    je      .ps
    cmp     dword [rel gmp_op], GMP_PA
    je      .ret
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
    mov     rdx, [rel gmp_hid]
    lea     rsi, [rdi + rdx*4]
    call    gm_gelu_mul
    mov     rdi, r15
    mov     rsi, [rel gmp_hid]
    jmp     .quant
.xq:                                    ; x quantized as it is
    mov     rdi, r13
    mov     rsi, [rbx + CTX_DIM]
    jmp     .quant
.pg:                                    ; g = gelu(g) * pin_l, quantized
    mov     rcx, [rel g_gm_ple]
    mov     rdi, rcx
    imul    rdi, r12
    shl     rdi, 2
    add     rdi, [rel gm_pg]
    mov     r15, rdi
    mov     rsi, [rbx + CTX_N_LAYERS]
    imul    rsi, r12
    add     rsi, [rel gmp_lay]
    imul    rsi, rcx
    shl     rsi, 2
    add     rsi, [rel gm_pin]
    mov     rdx, rcx
    call    gm_gelu_mul
    mov     rdi, r15
    mov     rsi, [rel g_gm_ple]
    jmp     .quant
.pf:                                    ; the row's per-layer inputs
    mov     rcx, [rbx + CTX_N_LAYERS]
    imul    rcx, [rel g_gm_ple]
    imul    rcx, r12
    shl     rcx, 2
    mov     rdi, [rel gm_pin]
    add     rdi, rcx
    mov     rsi, [rel gm_ptmp]
    add     rsi, rcx
    mov     rax, [rel gmp_tok]
    mov     edx, [rax + r12*4]
    call    gm_ple_fin
    jmp     .ret
.mr:                                    ; the row's route and experts' input
    mov     rax, [rbx + CTX_DIM]
    imul    rax, r12
    shl     rax, 2
    mov     rcx, [rel gmc_mxe]
    add     rcx, rax
    push    rcx                         ; xe
    mov     rcx, r12
    shl     rcx, 6
    mov     rdx, [rel gmc_mlv]
    add     rdx, rcx
    push    rdx                         ; lv
    mov     r9, [rel gmc_mw]
    add     r9, rcx
    mov     r8, [rel gmc_msel]
    add     r8, rcx
    mov     rcx, [rel g_gm_ne]
    imul    rcx, r12
    shl     rcx, 2
    add     rcx, [rel gmc_mlg]
    mov     rdx, [rel gmc_mxr]
    add     rdx, rax
    mov     rsi, r13
    mov     rdi, [rel gmp_ent]
    call    gm_moe_rt
    add     rsp, 16
    jmp     .ret
.mc:                                    ; xb += rmsnorm(sum of the k outputs, w2), xb
    mov     r15, [rbx + CTX_DIM]        ; = rmsnorm(xb, w1) first
    imul    r15, r12
    imul    r15, [rel g_gm_nk]
    shl     r15, 2
    add     r15, [rel gmc_mys]          ; the row's rank-0 output: the sum
    push    rbp
    mov     ebp, 1
.mc_j:
    cmp     rbp, [rel g_gm_nk]
    jae     .mc_n
    mov     rsi, [rbx + CTX_DIM]
    imul    rsi, rbp
    lea     rsi, [r15 + rsi*4]
    mov     rdi, r15
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    inc     rbp
    jmp     .mc_j
.mc_n:
    pop     rbp
    mov     rdi, r15
    mov     rsi, r15
    mov     rdx, [rel gmp_w2]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, r14
    mov     rsi, r14
    mov     rdx, [rel gmp_w1]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    jmp     .ret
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
f_gm_two:   dd 2.0
f_gm_ninf:  dd 0xFF800000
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
g_gm_s:         resq 1                  ; layers with a KV cache of their own (S; the rest: GMF_SH)
g_gm_kva:       resq 1                  ; a layer's KV place, in sliding-layer KV heads
g_gm_ne:        resq 1                  ; experts (0: none), per token, their width (26B-A4B)
g_gm_nk:        resq 1
g_gm_nf:        resq 1
g_gm_ple:       resq 1                  ; per-layer embedding width (0: none; E2B, E4B)
g_gm_plemb:     resq 1                  ; per_layer_token_embd: Q8_0 rows of layers * ple
g_gm_plprj:     resq 1                  ; per_layer_model_proj: layers * ple Q8_0 rows of dim
g_gm_plnrm:     resq 1                  ; per_layer_proj_norm [ple]
%if PREFILL_BATCHED
gmc_x:          resq 1                  ; gemma_chunk's rows (gm_setup)
gmc_xb:         resq 1
gmc_qkv:        resq 1
gmc_att:        resq 1
gmr_qs:         resq 1                  ; gm_attr_job: q | k | v row bytes, output row
gmr_os:         resq 1                  ; bytes, first position, KV layer offset,
gmr_pos0:       resq 1                  ; (gqa ratio << 32) | scale
gmr_off:        resq 1
gmr_sc:         resq 1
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
gmp_hid:        resq 1                  ; gm_phase: the layer's feed-forward width, the layer,
gmp_lay:        resq 1                  ; the chunk's tokens
gmp_tok:        resq 1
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
gm_pin:         resq 1                  ; E2B / E4B (gm_setup2): the layers' inputs (layers * ple, per row)
gm_ptmp:        resq 1                  ;   a row of per_layer_token_embd (per row)
gm_plw:         resq 1                  ;   per_layer_proj_norm / sqrtf(2)
gm_pg:          resq 1                  ;   a layer's gate (ple)
gm_peps:        resd 1                  ;   eps / (1 / sqrtf(dim))^2
gm_ptsc:        resd 1                  ;   sqrtf(ple) / sqrtf(2)
gm_rdim:        resd 1                  ; 26B-A4B: 1 / sqrtf(dim)
                resd 1
gm_onesd:       resq 1                  ;   dim ones (the router's RMSNorm has no weight)
gm_xr:          resq 1                  ;   the router's input
gm_xe:          resq 1                  ;   the experts' input
gm_y:           resq 1                  ;   an expert's output
gm_mo:          resq 1                  ;   their weighted sum
gm_lg:          resq 1                  ;   the router's logits
gm_hb:          resq 1                  ;   an expert's gate | up (2F)
gm_hall:        resq 1                  ;   decode: the k experts' gate | up, their outputs
gm_yall:        resq 1
gmj_xp:         resq 1                  ;   k + 1 records {codes, scales, sums, type} (q35_rows_xp),
gmj_xq:         resq 1                  ;   their slots, bytes of a slot's codes, of a slot
gmj_xqk:        resq 1
gmj_xqs:        resq 1
gmj_rt:         resq 1                  ;   gm_moe's jobs: the router, the experts' rows, row bytes,
gmj_egu:        resq 1                  ;   their scales
gmj_edn:        resq 1
gmj_rsgu:       resq 1
gmj_rsdn:       resq 1
gmj_ds:         resq 1
gmc_mxr:        resq 1                  ;   chunks (per row): the router's input, the experts'
gmc_mxe:        resq 1                  ;   input, an expert's output (per slot), the k outputs
gmc_myt:        resq 1                  ;   (row-major, rank order), the logits, the route
gmc_mys:        resq 1                  ;   (sel, w, lv: 16 each), gate | up (per slot), the
gmc_mlg:        resq 1                  ;   list of (row, rank) by expert, its offsets, cursors
gmc_msel:       resq 1
gmc_mw:         resq 1
gmc_mlv:        resq 1
gmc_mh:         resq 1
gmc_mlst:       resq 1
gmc_mcnt:       resq 1
gmc_mcur:       resq 1
gmc_kfn:        resq 1                  ; gemma_chunk: q4kf's token count (0: off)
gm_sel:         resd GM_MAX_KX          ;   the selected experts in rank order, their logits, weights
gm_lv:          resd GM_MAX_KX
gm_w:           resd GM_MAX_KX
gm_ws:          resd 1

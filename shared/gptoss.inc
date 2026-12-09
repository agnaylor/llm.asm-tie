; ============================================================================
; gptoss.inc -- OpenAI's gpt-oss (GGUF gpt-oss: gpt-oss-20b, gpt-oss-120b),
; text only, the default Linux build's forward pass for it; included by
; transformer.asm. The graph is llama.cpp's (src/models/openai-moe.cpp):
;
;   x = embedding row
;   per layer (sliding-window when the layer is even: llama.cpp's pattern 2)
;     h = rmsnorm(x, attn_norm)
;     q, k, v = W h + biases; NeoX RoPE of q and k with YaRN (go_setup)
;     a = softmax over the positions and the head's sink of (q k) / sqrt(hd),
;         times v: pos - window + 1 .. pos on a sliding layer, else 0 .. pos
;     x = x + (W_o a + b_o)
;     h = rmsnorm(x, post_attention_norm)
;     logits_e = router_e . h + b_e (F32); the top k (larger first, then the
;     lower id); w = softmax of their logits
;     x = x + sum_e w_e (W_down_e swiglu_oai(W_gate_e h + bg_e,
;         W_up_e h + bu_e) + bd_e), the experts in ascending id
;   logits = W_out rmsnorm(x, output_norm)
;
; swiglu_oai(g, u) = min(g, 7) / (1 + exp(-1.702 min(g, 7))) * (clamp(u,
; -7, 7) + 1). Attention: ga_attend with g_att_lo (the window), g_att_sink
; (the sinks) and single-head items on the generic path (g_att_gen). Every
; layer has the header's shape: the KV cache, its tables and model_init's
; buffers are its own. Weights: gguf.asm gg_walk_go (Q8_0 rows; the experts
; MXFP4 rows, weight type 5, matmul_mx.inc, or Q8_0 rows). One sequence;
; prompts in chunks of up to GM_CB tokens (gptoss_chunk), each row the bytes
; it gets one token at a time. aarch64/gptoss.inc does the same operations
; in the same order: exact mode is the same bytes on both engines and at any
; thread count.
; ============================================================================

global g_go_lt
global g_go_win
global g_go_yarn
global g_go_lm
global g_go_ready
global g_go_e
global g_go_k
global g_go_dump_fd
extern quantize_x_q8_0
extern matmul_q8_0_range
extern mxf4_range_xp
extern sys_write_all
extern log_f64
extern exp_f64
extern fast_expf_avx2

%define GO_ROWS 8                       ; rows per item of the experts' jobs
%define GO_NB   17                      ; go_setup's buffers:
%define GOB_INV 0                       ;   YaRN inverse frequencies (f64 [hd / 2])
%define GOB_Q   1                       ;   one row's q | k | v
%define GOB_GU  2                       ;   gate | up of the k experts (f32 [K][2F])
%define GOB_Y   3                       ;   their down outputs (f32 [K][dim])
%define GOB_CX  4                       ;   a chunk's x, xb (f32 [GM_CB][dim])
%define GOB_CXB 5
%define GOB_CQKV 6                      ;   q | k | v (f32 [GM_CB][q + 2 kv])
%define GOB_CATT 7                      ;   attention (f32 [GM_CB][q])
%define GOB_CROPE 8                     ;   cos | sin (f32 [GM_CB][hd])
%define GOB_CLG 9                       ;   router logits (f32 [GM_CB][E])
%define GOB_CSEL 10                     ;   experts (u32 [GM_CB][K]), rank order
%define GOB_CW  11                      ;   their weights (f32 [GM_CB][K])
%define GOB_CPT 12                      ;   pairs by expert: row, index in CW
%define GOB_CPW 13
%define GOB_CACC 14                     ;   the experts' sum (f32 [GM_CB][dim])
%define GOB_CGU 15                      ;   an expert's gate | up (f32 [GM_CB][2F])
%define GOB_CY  16                      ;   its down outputs (f32 [GM_CB][dim])
%define GOBUF(i) [rel go_buf + (i) * 8]

section .text

; go_rs(rdi K, esi weight type) -> rax = bytes of a row of K weights (Q8_0:
; K + K/16; MXFP4 (5): K/2 + K/32). Leaf.
go_rs:
    mov     rax, rdi
    cmp     esi, 5
    je      .mx
    shr     rax, 4
    add     rax, rdi
    ret
.mx:
    shr     rax, 1
    mov     rcx, rdi
    shr     rcx, 5
    add     rax, rcx
    ret

; ----------------------------------------------------------------------------
; go_setup: once per model (g_go_ready): the buffers (one mapping), the YaRN
; inverse frequencies and the cos / sin scale, in double, as aarch64
; go_setup, operation for operation. -> eax = 0, or -1: no memory.
;   inv_i = theta^(-2i / hd) (init_rope_freqs); with YaRN (factor f,
;   original context n, betas bf, bs; llama.cpp's ext_factor 1):
;   corr(b) = hd ln(n / (b 2 pi)) / (2 ln theta); lo = max(0, floor(corr(bf))),
;   hi = min(hd - 1, ceil(corr(bs))); t_i = clamp((i - lo) / max(0.001, hi -
;   lo), 0, 1); ramp = 1 - t; inv_i *= (1/f) (1 - ramp) + ramp; scale =
;   (float)(1 + 0.1 ln f) (ggml's mscale with attn_factor 1).
; ----------------------------------------------------------------------------
go_setup:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48                     ; [rsp] 2 ln theta, +8 lo, +16 span, +24 fs
    lea     rbx, [rel g_ctx]
    mov     r12, [rbx + CTX_HEAD_DIM]
    mov     r13, [rel g_go_k]
    mov     r14, [rbx + CTX_HIDDEN_DIM] ; F
    mov     r15, [rbx + CTX_DIM]
    lea     rax, [r12*4]                ; inv: hd / 2 doubles
    mov     [rel go_sz + GOB_INV*8], rax
    mov     rax, [rbx + CTX_Q_DIM]
    mov     rcx, [rbx + CTX_KV_DIM]
    lea     rax, [rax + rcx*2]
    shl     rax, 2
    mov     [rel go_sz + GOB_Q*8], rax
    mov     rax, r13
    imul    rax, r14
    shl     rax, 3
    mov     [rel go_sz + GOB_GU*8], rax
    mov     rax, r13
    imul    rax, r15
    shl     rax, 2
    mov     [rel go_sz + GOB_Y*8], rax
    mov     rax, r15
    shl     rax, 2 + GM_CB_SHIFT
    mov     [rel go_sz + GOB_CX*8], rax
    mov     [rel go_sz + GOB_CXB*8], rax
    mov     [rel go_sz + GOB_CACC*8], rax
    mov     [rel go_sz + GOB_CY*8], rax
    mov     rax, [rbx + CTX_Q_DIM]
    mov     rcx, [rbx + CTX_KV_DIM]
    lea     rcx, [rax + rcx*2]
    shl     rcx, 2 + GM_CB_SHIFT
    mov     [rel go_sz + GOB_CQKV*8], rcx
    shl     rax, 2 + GM_CB_SHIFT
    mov     [rel go_sz + GOB_CATT*8], rax
    mov     rax, r12
    shl     rax, 2 + GM_CB_SHIFT
    mov     [rel go_sz + GOB_CROPE*8], rax
    mov     rax, [rel g_go_e]
    shl     rax, 2 + GM_CB_SHIFT
    mov     [rel go_sz + GOB_CLG*8], rax
    mov     rax, r13
    shl     rax, 2 + GM_CB_SHIFT
    mov     [rel go_sz + GOB_CSEL*8], rax
    mov     [rel go_sz + GOB_CW*8], rax
    mov     [rel go_sz + GOB_CPT*8], rax
    mov     [rel go_sz + GOB_CPW*8], rax
    mov     rax, r14
    shl     rax, 3 + GM_CB_SHIFT
    mov     [rel go_sz + GOB_CGU*8], rax
    xor     edi, edi
    xor     ecx, ecx
    lea     rdx, [rel go_sz]
.sz:
    mov     rax, [rdx + rcx*8]
    add     rax, 4095
    and     rax, -4096
    mov     [rdx + rcx*8], rax
    add     rdi, rax
    inc     ecx
    cmp     ecx, GO_NB
    jb      .sz
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .oom
    test    rax, rax
    jz      .oom
    lea     rdx, [rel go_sz]
    lea     rsi, [rel go_buf]
    xor     ecx, ecx
.bf:
    mov     [rsi + rcx*8], rax
    add     rax, [rdx + rcx*8]
    inc     ecx
    cmp     ecx, GO_NB
    jb      .bf

    ; RoPE: theta^(-2i / hd), then YaRN's mix per frequency
    mov     rdi, GOBUF(GOB_INV)
    mov     rsi, r12
    vmovd   xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs
    vmovss  xmm0, [rel go_f1]
    cmp     qword [rel g_go_yarn], 0    ; scaling type: 0 none, 1 yarn
    je      .ms
    vcvtss2sd xmm0, xmm0, [rbx + CTX_ROPE_THETA]
    call    log_f64
    vaddsd  xmm0, xmm0, xmm0            ; 2 ln theta
    vmovsd  [rsp], xmm0
    vmovss  xmm0, [rel g_go_yarn + 24]  ; beta fast
    call    .corr
    vroundsd xmm0, xmm0, xmm0, 9        ; lo = floor
    vxorpd  xmm1, xmm1, xmm1
    vucomisd xmm0, xmm1                 ; lo < 0: 0
    jae     .lo_ok
    vmovapd xmm0, xmm1
.lo_ok:
    vmovsd  [rsp + 8], xmm0
    vmovss  xmm0, [rel g_go_yarn + 32]  ; beta slow
    call    .corr
    vroundsd xmm0, xmm0, xmm0, 10       ; hi = ceil
    lea     rax, [r12 - 1]
    vcvtsi2sd xmm1, xmm1, rax
    vucomisd xmm0, xmm1                 ; hi > hd - 1: hd - 1
    jbe     .hi_ok
    vmovapd xmm0, xmm1
.hi_ok:
    vsubsd  xmm0, xmm0, [rsp + 8]       ; span
    vmovsd  xmm1, [rel go_d001]
    vucomisd xmm0, xmm1                 ; < 0.001: 0.001
    jae     .sp_ok
    vmovapd xmm0, xmm1
.sp_ok:
    vmovsd  [rsp + 16], xmm0
    vcvtss2sd xmm1, xmm1, [rel g_go_yarn + 8] ; factor
    vmovsd  xmm0, [rel go_d1]
    vdivsd  xmm0, xmm0, xmm1            ; fs = 1 / factor
    vmovsd  [rsp + 24], xmm0
    mov     rdi, GOBUF(GOB_INV)
    mov     rcx, r12
    shr     rcx, 1
    xor     edx, edx
    vmovsd  xmm3, [rel go_d1]
    vxorpd  xmm4, xmm4, xmm4
.mix:
    vcvtsi2sd xmm0, xmm0, rdx
    vsubsd  xmm0, xmm0, [rsp + 8]
    vdivsd  xmm0, xmm0, [rsp + 16]      ; t
    vucomisd xmm0, xmm4                 ; t < 0: 0
    jae     .t0
    vmovapd xmm0, xmm4
.t0:
    vucomisd xmm0, xmm3                 ; t > 1: 1
    jbe     .t1
    vmovapd xmm0, xmm3
.t1:
    vsubsd  xmm1, xmm3, xmm0            ; ramp
    vsubsd  xmm2, xmm3, xmm1            ; 1 - ramp
    vmulsd  xmm2, xmm2, [rsp + 24]      ; fs (1 - ramp)
    vaddsd  xmm2, xmm2, xmm1            ; + ramp
    vmulsd  xmm2, xmm2, [rdi + rdx*8]
    vmovsd  [rdi + rdx*8], xmm2
    inc     rdx
    cmp     rdx, rcx
    jb      .mix
    vcvtss2sd xmm0, xmm0, [rel g_go_yarn + 8]
    call    log_f64                     ; ln factor
    vmulsd  xmm0, xmm0, [rel go_d01]
    vaddsd  xmm0, xmm0, [rel go_d1]
    vcvtsd2ss xmm0, xmm0, xmm0
.ms:
    vmovss  [rel go_ms], xmm0
    mov     dword [rel g_go_ready], 1
    xor     eax, eax
    jmp     .ret
.oom:
    mov     eax, -1
.ret:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
; corr(xmm0 beta, f32) -> xmm0 = hd ln(n / (beta 2 pi)) / (2 ln theta);
; [rsp + 8] here = 2 ln theta, r12 = hd
.corr:
    sub     rsp, 8
    vcvtss2sd xmm0, xmm0, xmm0
    vmulsd  xmm0, xmm0, [rel go_d2pi]
    mov     rax, [rel g_go_yarn + 16]   ; n
    vcvtsi2sd xmm1, xmm1, rax
    vdivsd  xmm0, xmm1, xmm0
    call    log_f64
    vcvtsi2sd xmm1, xmm1, r12
    vmulsd  xmm0, xmm1, xmm0
    vdivsd  xmm0, xmm0, [rsp + 16]
    add     rsp, 8
    ret

; go_rope(rdi cos, rsi sin, rdx pos): the YaRN tables at pos (hd / 2 each):
; compute_rope_cs on go_setup's frequencies, then both times go_ms when it
; is not 1 (one multiply each).
go_rope:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    lea     rbx, [rel g_ctx]
    mov     r8, rdx
    mov     rdx, GOBUF(GOB_INV)
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1
    call    compute_rope_cs
    vmovss  xmm0, [rel go_ms]
    vucomiss xmm0, [rel go_f1]
    je      .done
    vbroadcastss ymm0, xmm0
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 1                      ; bytes of a table
    xor     eax, eax
.lp:
    vmulps  ymm1, ymm0, [r12 + rax]
    vmulps  ymm2, ymm0, [r13 + rax]
    vmovups [r12 + rax], ymm1
    vmovups [r13 + rax], ymm2
    add     rax, 32
    cmp     rax, rcx
    jb      .lp
    vzeroupper
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; go_emb(edi token, rsi out): the token's embedding row (Q8_0) as float32.
go_emb:
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_DIM]
    mov     ecx, [rax + CTX_SCALE_SHIFT]
    mov     r8, rdx
    shr     r8, cl
    add     r8, rdx                     ; dim + dim >> scale_shift bytes
    mov     edi, edi
    imul    rdi, r8
    add     rdi, [rax + CTX_EMB_PTR]
    jmp     dequant_row_q8_0

; ----------------------------------------------------------------------------
; go_act(rdi gate, rsi up, rdx gate bias, rcx up bias, r8 n): gate[i] =
; swiglu_oai(gate[i] + bg[i], up[i] + bu[i]), n a multiple of 8: g = gate +
; bg; u = up + bu; x = (g < 7) ? g : 7; y = (u < 7) ? u : 7; y = (y > -7) ?
; y : -7; e = expf(x * -1.702); out = (x / (1 + e)) * (y + 1). No fused
; multiply-add; aarch64 go_act.
; ----------------------------------------------------------------------------
go_act:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    lea     rbx, [r8*4]
    xor     ebp, ebp
    vbroadcastss ymm8, [rel go_f7]
    vbroadcastss ymm9, [rel go_fm7]
    vbroadcastss ymm10, [rel go_fa]
    vbroadcastss ymm11, [rel go_f1]
.lp:
    cmp     rbp, rbx
    jae     .done
    vmovups ymm6, [r12 + rbp]
    vaddps  ymm6, ymm6, [r14 + rbp]     ; g
    vmovups ymm7, [r13 + rbp]
    vaddps  ymm7, ymm7, [r15 + rbp]     ; u
    vminps  ymm6, ymm6, ymm8            ; x
    vminps  ymm7, ymm7, ymm8            ; y
    vmaxps  ymm7, ymm7, ymm9
    vmulps  ymm0, ymm6, ymm10           ; x * -1.702
    call    fast_expf_avx2              ; e (clobbers ymm0-ymm5)
    vaddps  ymm0, ymm0, ymm11           ; 1 + e
    vdivps  ymm0, ymm6, ymm0            ; x / (1 + e)
    vaddps  ymm7, ymm7, ymm11           ; y + 1
    vmulps  ymm0, ymm0, ymm7
    vmovups [r12 + rbp], ymm0
    add     rbp, 32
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
; go_pick(rdi logits [E]) -> go_sel / go_w (rank order), go_ord (the slots in
; ascending expert id), the --dump-experts record: top-k by (logit
; descending, id ascending), -0 as +0, NaN as -inf; e_j = (float)exp_f64(l_j
; - l_0), S their float sum in rank order, w_j = e_j / S (llama.cpp's
; SOFTMAX_WEIGHT gating). aarch64 go_pick.
; ----------------------------------------------------------------------------
go_pick:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12, rdi
%ifdef GO_DBG
    mov     rdi, [rel g_go_dump_fd]
    mov     rsi, r12
    mov     rdx, [rel g_go_e]
    shl     rdx, 2
    call    sys_write_all
%endif
    mov     r13, [rel g_go_e]
    mov     r14, [rel g_go_k]
    lea     r15, [rel go_lv]
    lea     rbx, [rel go_sel]
    xor     r8d, r8d                    ; e
    xor     r9d, r9d                    ; entries
.e_lp:
    cmp     r8, r13
    jae     .w
    vmovss  xmm0, [r12 + r8*4]
    vucomiss xmm0, xmm0
    jnp     .num
    vmovss  xmm0, [rel go_ninf]         ; NaN -> -inf
.num:
    vxorps  xmm1, xmm1, xmm1
    vaddss  xmm0, xmm0, xmm1            ; -0 -> +0
    cmp     r9, r14
    jb      .append
    vucomiss xmm0, [r15 + r14*4 - 4]
    jbe     .next                       ; not above the last kept
    lea     r10, [r14 - 1]
    jmp     .ins
.append:
    mov     r10, r9
    inc     r9
.ins:
    test    r10, r10
    jz      .put
    vmovss  xmm1, [r15 + r10*4 - 4]
    vucomiss xmm1, xmm0
    jae     .put                        ; lv[j - 1] >= l: stays before it
    vmovss  [r15 + r10*4], xmm1
    mov     eax, [rbx + r10*4 - 4]
    mov     [rbx + r10*4], eax
    dec     r10
    jmp     .ins
.put:
    vmovss  [r15 + r10*4], xmm0
    mov     [rbx + r10*4], r8d
.next:
    inc     r8
    jmp     .e_lp
.w:
    xor     r12d, r12d
    vxorps  xmm0, xmm0, xmm0
    vmovss  [rsp], xmm0                 ; S
.w_lp:
    vmovss  xmm0, [r15 + r12*4]
    vsubss  xmm0, xmm0, [r15]
    vcvtss2sd xmm0, xmm0, xmm0
    call    exp_f64
    vcvtsd2ss xmm0, xmm0, xmm0
    lea     rax, [rel go_w]
    vmovss  [rax + r12*4], xmm0
    vaddss  xmm0, xmm0, [rsp]
    vmovss  [rsp], xmm0
    inc     r12
    cmp     r12, r14
    jb      .w_lp
    lea     rax, [rel go_w]
    xor     ecx, ecx
.d_lp:
    vmovss  xmm0, [rax + rcx*4]
    vdivss  xmm0, xmm0, [rsp]
    vmovss  [rax + rcx*4], xmm0
    inc     rcx
    cmp     rcx, r14
    jb      .d_lp
    mov     rdi, [rel g_go_dump_fd]     ; --dump-experts (test hook)
    test    rdi, rdi
    jle     .ord
    mov     rsi, rbx
    lea     rdx, [r14*4]
    call    sys_write_all
.ord:
    lea     rdi, [rel go_ord]           ; slots in ascending id
    xor     ecx, ecx
.o_lp:
    mov     r8, rcx
    mov     r9d, [rbx + rcx*4]
.o_ins:
    test    r8, r8
    jz      .o_put
    mov     r10d, [rdi + r8*4 - 4]
    cmp     [rbx + r10*4], r9d
    jbe     .o_put
    mov     [rdi + r8*4], r10d
    dec     r8
    jmp     .o_ins
.o_put:
    mov     [rdi + r8*4], ecx
    inc     rcx
    cmp     rcx, r14
    jb      .o_lp
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; go_route(rdi entry, rsi x, rdx logits out): logits_e = (router_e . x) + b_e
; (dot_f32_avx2, then one add), e < E. Then go_pick.
go_route:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    xor     r15d, r15d
    lea     rbx, [rel g_ctx]
.lp:
    mov     rdi, [rbx + CTX_DIM]
    imul    rdi, r15
    shl     rdi, 2
    add     rdi, [r12 + GO_RT]
    mov     rsi, r13
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    mov     rax, [r12 + GO_RB]
    vaddss  xmm0, xmm0, [rax + r15*4]
    vmovss  [r14 + r15*4], xmm0
    inc     r15
    cmp     r15, [rel g_go_e]
    jb      .lp
    mov     rdi, r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    jmp     go_pick

; ----------------------------------------------------------------------------
; go_moe(rdi entry): the FFN of one token, CTX_BUF_XB in (post-normed) and
; out: routes; x quantized once; one pool job for the k experts' gate | up
; rows (blocks of GO_ROWS rows, the 1-token kernel); per expert h = go_act(...)
; quantized into batch slot s; one pool job for their down rows (MXFP4:
; mxf4_range_xp on slot s), else one matmul each; out[r] = fma(w_e, y_e[r] +
; bd_e[r], ...) from 0, the experts in ascending id. aarch64 go_moe.
; ----------------------------------------------------------------------------
go_moe:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    mov     rsi, [rbx + CTX_BUF_XB]
    lea     rdx, [rel go_lg]
    call    go_route
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_DIM]
    call    quantize_x_q8_0
    movzx   edi, byte [r12 + GO_WT]
    call    matmul_set_wq4
    mov     rax, [r12 + GO_WGU]
    mov     [rel go_job + 0], rax       ; rows
    mov     rdi, [rbx + CTX_DIM]
    movzx   esi, byte [r12 + GO_WT]
    call    go_rs
    mov     [rel go_job + 8], rax       ; bytes of a row
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shr     rax, 2                      ; 2F / GO_ROWS items an expert
    mov     [rel go_job + 16], rax
    lea     rdi, [rel go_j_gu]
    imul    rsi, rax, 1
    imul    rsi, [rel g_go_k]
    call    tp_run
    ; h per expert into batch slot s
    xor     r13d, r13d
.h_lp:
    lea     rax, [rel go_sel]
    mov     r14d, [rax + r13*4]         ; e
    mov     r15, [rbx + CTX_HIDDEN_DIM]
    mov     rdi, r13
    imul    rdi, r15
    shl     rdi, 3
    add     rdi, GOBUF(GOB_GU)          ; the slot's gate
    mov     rbp, rdi
    lea     rsi, [rdi + r15*4]          ; up
    mov     rax, r14
    imul    rax, r15
    shl     rax, 2
    mov     rdx, [r12 + GO_BG]
    add     rdx, rax
    mov     rcx, [r12 + GO_BU]
    add     rcx, rax
    mov     r8, r15
    call    go_act
    mov     rdi, rbp
    mov     rsi, r15
    mov     rdx, r13
    call    bb_quant
    inc     r13
    cmp     r13, [rel g_go_k]
    jb      .h_lp
    ; down: y_e = W_down_e h_e
    movzx   edi, byte [r12 + GO_WT + 1]
    call    matmul_set_wq4
    mov     rax, [r12 + GO_WD]
    mov     [rel go_job + 0], rax
    mov     rdi, [rbx + CTX_HIDDEN_DIM]
    movzx   esi, byte [r12 + GO_WT + 1]
    call    go_rs
    mov     [rel go_job + 8], rax
    cmp     byte [r12 + GO_WT + 1], 5
    jne     .dn_q8
    mov     rax, [rbx + CTX_DIM]
    shr     rax, 3                      ; dim / GO_ROWS items an expert
    mov     [rel go_job + 16], rax
    lea     rdi, [rel go_j_dn]
    imul    rsi, rax, 1
    imul    rsi, [rel g_go_k]
    call    tp_run
    jmp     .comb
.dn_q8:                                 ; Q8_0 rows: one matmul per expert
    xor     r13d, r13d
.dq_lp:
    lea     rax, [rel go_sel]
    mov     eax, [rax + r13*4]
    imul    rax, [rel go_job + 8]
    imul    rax, [rbx + CTX_DIM]
    mov     rdi, [rel go_job + 0]
    add     rdi, rax                    ; the expert's down rows
    mov     rsi, r13
    imul    rsi, [rbx + CTX_HIDDEN_DIM]
    shl     rsi, 3
    add     rsi, GOBUF(GOB_GU)          ; h (go_act's result in the gate)
    mov     rdx, r13
    imul    rdx, [rbx + CTX_DIM]
    shl     rdx, 2
    add     rdx, GOBUF(GOB_Y)
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rbx + CTX_HIDDEN_DIM]
    call    tp_matmul_q8_0
    inc     r13
    cmp     r13, [rel g_go_k]
    jb      .dq_lp
.comb:
    ; out = the fma chain, experts in ascending id
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, GOBUF(GOB_Y)
    mov     r8, [r12 + GO_BD]
    mov     r9, [rbx + CTX_DIM]
    shl     r9, 2                       ; bytes of a row
    lea     r10, [rel go_ord]
    lea     r11, [rel go_w]
    lea     r13, [rel go_sel]
    xor     eax, eax                    ; column byte offset
.c_col:
    vxorps  xmm0, xmm0, xmm0
    xor     ecx, ecx
.c_e:
    mov     edx, [r10 + rcx*4]          ; slot
    vbroadcastss xmm1, [r11 + rdx*4]    ; its weight
    mov     r14d, [r13 + rdx*4]         ; its expert
    imul    rdx, r9
    add     rdx, rsi
    vmovups xmm2, [rdx + rax]           ; y
    imul    r14, r9
    add     r14, r8
    vaddps  xmm2, xmm2, [r14 + rax]     ; + bd
    vfmadd231ps xmm0, xmm2, xmm1
    inc     rcx
    cmp     rcx, [rel g_go_k]
    jb      .c_e
    vmovups [rdi + rax], xmm0
    add     rax, 16
    cmp     rax, r9
    jb      .c_col
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; go_j_gu(i0, i1): go_moe's gate | up items (tp_run). Item i: slot s = i /
; NB, block b = i % NB: rows [8b, 8b + 8) of [gate F | up F] of the slot's
; expert e (gate rows e F .., up rows (E + e) F ..) into go_gu[s], the
; 1-token kernel on q8_xq; one call for a run of items in one half of one
; slot.
go_j_gu:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    lea     rbx, [rel g_ctx]
    mov     r15, [rbx + CTX_HIDDEN_DIM] ; F
.lp:
    cmp     r12, r13
    jae     .done
    mov     rax, r12
    xor     edx, edx
    div     qword [rel go_job + 16]     ; rax = slot, rdx = block
    mov     rbp, rax
    lea     rcx, [rel go_sel]
    mov     r14d, [rcx + rax*4]         ; e
    lea     r8, [rdx*8]                 ; row in [gate | up]
    ; the run of items in this half of this slot: one call
    mov     rax, rbp
    imul    rax, [rel go_job + 16]      ; the slot's first item
    mov     rcx, r15
    shr     rcx, 3
    add     rcx, rax                    ; gate rows: up to its first up item
    cmp     r8, r15
    jb      .hend
    mov     rcx, rax
    add     rcx, [rel go_job + 16]      ; up rows: up to the slot's end
.hend:
    cmp     rcx, r13
    cmova   rcx, r13                    ; the run's end item
    mov     r9, rcx
    sub     r9, r12
    shl     r9, 3
    add     r9, r8                      ; its end row
    mov     r12, rcx
    mov     rdx, rbp
    imul    rdx, r15
    shl     rdx, 3
    add     rdx, GOBUF(GOB_GU)          ; go_gu[s]
    mov     rax, r14                    ; first matrix row of the half
    cmp     r8, r15
    jb      .g
    sub     r8, r15
    sub     r9, r15
    add     rax, [rel g_go_e]
    lea     rdx, [rdx + r15*4]          ; the up half
.g:
    imul    rax, r15
    imul    rax, [rel go_job + 8]
    mov     rdi, [rel go_job + 0]
    add     rdi, rax
    xor     esi, esi
    mov     rcx, [rbx + CTX_DIM]
    call    matmul_q8_0_range
    jmp     .lp
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; go_j_dn(i0, i1): go_moe's down items: slot s = i / NB, rows [8b, 8b + 8) of
; its expert's down rows into go_y[s], on batch slot s (MXFP4); one call
; for a run of items in one slot
go_j_dn:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    lea     rbx, [rel g_ctx]
.lp:
    cmp     r12, r13
    jae     .done
    mov     rax, r12
    xor     edx, edx
    div     qword [rel go_job + 16]
    mov     rbp, rax                    ; slot
    lea     r8, [rdx*8]
    lea     rcx, [rel go_sel]
    mov     eax, [rcx + rbp*4]
    imul    rax, [rbx + CTX_DIM]
    imul    rax, [rel go_job + 8]
    mov     rdi, [rel go_job + 0]
    add     rdi, rax                    ; the expert's rows
    mov     rdx, rbp
    imul    rdx, [rbx + CTX_DIM]
    shl     rdx, 2
    add     rdx, GOBUF(GOB_Y)
    mov     rsi, rbp
    mov     rcx, rbp
    inc     rcx
    imul    rcx, [rel go_job + 16]      ; the slot's end item
    cmp     rcx, r13
    cmova   rcx, r13
    mov     r9, rcx
    sub     r9, r12
    shl     r9, 3
    add     r9, r8                      ; the run's end row
    mov     r12, rcx
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    call    mxf4_range_xp
    jmp     .lp
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; go_prep(rdi entry, rsi pos, rdx layer, rcx q (k and v after it), r8 cos,
; r9 sin): one row between the q | k | v matmul and attention: the biases,
; RoPE of q and k, K and V into the cache at pos (f32 or f16, the block
; table; gemma.inc gm_prep's store). aarch64 go_prep.
; ----------------------------------------------------------------------------
go_prep:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; [rsp] pos, +8 layer, +16 q, +24 k, +32 v, +40 cos, +48 sin
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    mov     [rsp], rsi
    mov     [rsp + 8], rdx
    mov     [rsp + 16], rcx
    mov     [rsp + 40], r8
    mov     [rsp + 48], r9
    mov     rax, [rbx + CTX_Q_DIM]
    lea     rcx, [rcx + rax*4]
    mov     [rsp + 24], rcx
    mov     rax, [rbx + CTX_KV_DIM]
    lea     rcx, [rcx + rax*4]
    mov     [rsp + 32], rcx
    mov     rdi, [rsp + 16]
    mov     rsi, [r12 + GO_BQ]
    mov     rdx, [rbx + CTX_Q_DIM]
    call    vec_add_avx2
    mov     rdi, [rsp + 24]
    mov     rsi, [r12 + GO_BK]
    mov     rdx, [rbx + CTX_KV_DIM]
    call    vec_add_avx2
    mov     rdi, [rsp + 32]
    mov     rsi, [r12 + GO_BV]
    mov     rdx, [rbx + CTX_KV_DIM]
    call    vec_add_avx2
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 40]
    mov     rdx, [rsp + 48]
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     r8, [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp + 40]
    mov     rdx, [rsp + 48]
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    mov     r8, [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2
    ; K, V into the cache: dst = table[pos >> SHIFT] + layer_off + (pos & MASK) * row
    mov     rax, [rsp + 8]
    imul    rax, [rbx + CTX_KV_LAYER_BYTES]
    mov     r14, [rbx + CTX_HEAD_DIM]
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
    mov     rsi, [rsp + 24]
    mov     r8, [rsp + 32]
    mov     r12, [rbx + CTX_N_KV_HEADS]
    cmp     dword [rel g_kv_f16], 0
    je      .kv_head
.kvh_head:                              ; --kv f16: rounded to nearest, ties to even
    xor     r9d, r9d
.kvh_lp:
    vmovups ymm0, [rsi + r9*2]
    vmovups ymm1, [r8 + r9*2]
    vcvtps2ph [rdi + r9], ymm0, 0
    vcvtps2ph [rdx + r9], ymm1, 0
    add     r9, 16
    cmp     r9, r14
    jb      .kvh_lp
    lea     rsi, [rsi + r14*2]
    lea     r8, [r8 + r14*2]
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kvh_head
    jmp     .kv_done
.kv_head:
    xor     r9d, r9d
.kv_lp:
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    cmp     r9, r14
    jb      .kv_lp
    add     rsi, r14
    add     r8, r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kv_head
.kv_done:
    vzeroupper
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; go_attn(rdi entry, rsi pos, rdx layer): attention of the row g_ctx points
; at (CTX_BUF_Q, CTX_BUF_ATT_OUT), its K and V in the cache: scale 1 /
; sqrt(hd), single-head items, the layer's sinks; pos - window + 1 .. pos on
; a sliding-window layer (0 .. pos while pos + 1 <= window), else 0 .. pos.
go_attn:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     r12, rsi
    xor     eax, eax                    ; first position
    test    qword [rdi + GO_FL], GOF_SWA
    jz      .lo
    lea     rcx, [rsi + 1]
    sub     rcx, [rel g_go_win]
    cmovbe  rcx, rax
    mov     rax, rcx
.lo:
    mov     [rel g_att_lo], rax
    mov     qword [rel ga_pair], 0
    mov     qword [rel g_att_gen], 1
    mov     rax, [rdi + GO_SK]
    mov     [rel g_att_sink], rax
    mov     rdi, rdx
    imul    rdi, [rbx + CTX_KV_LAYER_BYTES]
    vcvtsi2ss xmm0, xmm0, qword [rbx + CTX_HEAD_DIM] ; 1 / sqrt(hd)
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel go_f1]
    vdivss  xmm1, xmm1, xmm0
    vmovd   ecx, xmm1
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     rdx, rax
    shl     rdx, 32
    or      rdx, rcx
    mov     rsi, r12
    mov     rcx, [rbx + CTX_N_HEADS]
    call    ga_attend
    mov     qword [rel g_att_lo], 0
    mov     qword [rel g_att_c0], 0
    mov     qword [rel g_att_gen], 0
    mov     qword [rel g_att_sink], 0
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; go_logits(rax compute_logits): x = rmsnorm(x, output_norm) in CTX_BUF_X;
; unless 2, logits = W_out x (the untied head, or the embedding)
go_logits:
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
    xor     edi, edi
    call    matmul_set_wq4
    mov     rdi, [rel g_go_lm]
    test    rdi, rdi
    jnz     .lm
    mov     rdi, [rbx + CTX_LMHEAD_PTR]
.lm:
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void gptoss_forward(uint32 token, uint64 pos, int compute_logits):
; transformer_forward for a gpt-oss model (its arguments and results).
; Frame: [rsp] pos, +8 compute_logits, +16 layer, +24 its entry, +32 the
; context's CTX_BUF_Q (put back on the way out).
; ----------------------------------------------------------------------------
gptoss_forward:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     [rsp], rsi
    mov     [rsp + 8], rdx
    mov     r15d, edi
    lea     rbx, [rel g_ctx]
    cmp     dword [rel g_go_ready], 0
    jne     .ready
    call    go_setup
    test    eax, eax
    jnz     go_oom
.ready:
    mov     rax, [rbx + CTX_BUF_Q]
    mov     [rsp + 32], rax
    mov     rax, GOBUF(GOB_Q)
    mov     [rbx + CTX_BUF_Q], rax
    mov     edi, r15d
    mov     rsi, [rbx + CTX_BUF_X]
    call    go_emb
    mov     rdi, [rbx + CTX_BUF_COS]
    mov     rsi, [rbx + CTX_BUF_SIN]
    mov     rdx, [rsp]
    call    go_rope
    mov     qword [rsp + 16], 0
.layer:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done
    imul    rax, rax, GO_LT_SZ
    add     rax, [rel g_go_lt]
    mov     r12, rax
    mov     [rsp + 24], rax
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [r12 + GO_AN]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    xor     edi, edi
    call    matmul_set_wq4
    mov     r12, [rsp + 24]
    mov     rdi, [r12 + GO_WQ]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_Q]
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp]
    mov     rdx, [rsp + 16]
    mov     rcx, [rbx + CTX_BUF_Q]
    mov     r8, [rbx + CTX_BUF_COS]
    mov     r9, [rbx + CTX_BUF_SIN]
    call    go_prep
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp]
    mov     rdx, [rsp + 16]
    call    go_attn
    xor     edi, edi
    call    matmul_set_wq4
    mov     r12, [rsp + 24]
    mov     rdi, [r12 + GO_WO]
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rbx + CTX_Q_DIM]
    call    tp_matmul_q8_0
    mov     r12, [rsp + 24]
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [r12 + GO_BO]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    mov     r12, [rsp + 24]
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [r12 + GO_PN]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, [rsp + 24]
    call    go_moe
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    inc     qword [rsp + 16]
    jmp     .layer
.layers_done:
    mov     rax, [rsp + 32]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rsp + 8]
    test    rax, rax
    jz      .done
    call    go_logits
.done:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

go_oom:
    mov     edi, 2
    lea     rsi, [rel go_e_mem]
    mov     edx, go_e_mem_len
    call    sys_write_all
    mov     eax, 60
    mov     edi, 1
    syscall

%if PREFILL_BATCHED
; ----------------------------------------------------------------------------
; void gptoss_chunk(uint32 *tokens rdi, uint64 n rsi, uint64 pos0 rdx,
;                   int compute_logits rcx): n (2 .. GM_CB) prompt tokens at
; positions pos0 .. pos0 + n - 1: each matrix once for all n through the
; batched matmul (bb_quant, bb_matmul), the experts by expert (each over the
; rows that picked it), everything else row by row with gptoss_forward's
; routines, so every row gets the bytes it gets one token at a time. Logits
; (compute_logits) of the last row only; its hidden state is left in
; CTX_BUF_X as gptoss_forward leaves it. aarch64 gptoss_chunk.
; Frame: [rsp] pos0, +8 compute_logits, +16 layer, +24 its entry, +32 n,
; +40 tokens, +48 row, +56 q | k | v row bytes, +64 CTX_BUF_Q, +72
; CTX_BUF_ATT_OUT (put back)
; ----------------------------------------------------------------------------
gptoss_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 88
    mov     [rsp], rdx
    mov     [rsp + 8], rcx
    mov     [rsp + 32], rsi
    mov     [rsp + 40], rdi
    lea     rbx, [rel g_ctx]
    cmp     dword [rel g_go_ready], 0
    jne     .ready
    call    go_setup
    test    eax, eax
    jnz     go_oom
.ready:
    mov     rax, [rbx + CTX_BUF_Q]
    mov     [rsp + 64], rax
    mov     rax, [rbx + CTX_BUF_ATT_OUT]
    mov     [rsp + 72], rax
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     [rsp + 56], rax
    ; per row: the embedding row, the RoPE tables
    xor     r12d, r12d
.emb:
    mov     rax, [rsp + 40]
    mov     edi, [rax + r12*4]
    mov     rsi, [rbx + CTX_DIM]
    imul    rsi, r12
    shl     rsi, 2
    add     rsi, GOBUF(GOB_CX)
    call    go_emb
    mov     rdi, [rbx + CTX_HEAD_DIM]
    imul    rdi, r12
    shl     rdi, 2
    add     rdi, GOBUF(GOB_CROPE)       ; cos of the row
    mov     rsi, [rbx + CTX_HEAD_DIM]
    lea     rsi, [rdi + rsi*2]          ; sin
    mov     rdx, [rsp]
    add     rdx, r12
    call    go_rope
    inc     r12
    cmp     r12, [rsp + 32]
    jb      .emb

    mov     qword [rsp + 16], 0
.layer:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done
    imul    rax, rax, GO_LT_SZ
    add     rax, [rel g_go_lt]
    mov     [rsp + 24], rax
    ; xb_b = rmsnorm(x_b, attn_norm), quantized; q | k | v of every row
    xor     r12d, r12d
.nq:
    mov     r13, [rbx + CTX_DIM]
    imul    r13, r12
    shl     r13, 2
    mov     rdi, r13
    add     rdi, GOBUF(GOB_CXB)
    mov     rsi, r13
    add     rsi, GOBUF(GOB_CX)
    mov     rax, [rsp + 24]
    mov     rdx, [rax + GO_AN]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, r13
    add     rdi, GOBUF(GOB_CXB)
    mov     rsi, [rbx + CTX_DIM]
    mov     rdx, r12
    call    bb_quant
    inc     r12
    cmp     r12, [rsp + 32]
    jb      .nq
    xor     edi, edi
    call    matmul_set_wq4
    mov     rax, [rsp + 24]
    mov     rdi, [rax + GO_WQ]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, GOBUF(GOB_CQKV)
    mov     r9, [rsp + 56]
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    call    .mm
    ; per row: biases, RoPE, K and V; then attention
    xor     r12d, r12d
.prep:
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp]
    add     rsi, r12
    mov     rdx, [rsp + 16]
    mov     rcx, [rsp + 56]
    imul    rcx, r12
    add     rcx, GOBUF(GOB_CQKV)
    mov     r8, [rbx + CTX_HEAD_DIM]
    imul    r8, r12
    shl     r8, 2
    add     r8, GOBUF(GOB_CROPE)
    mov     r9, [rbx + CTX_HEAD_DIM]
    lea     r9, [r8 + r9*2]
    call    go_prep
    inc     r12
    cmp     r12, [rsp + 32]
    jb      .prep
    xor     r12d, r12d
.att:
    mov     rax, [rsp + 56]
    imul    rax, r12
    add     rax, GOBUF(GOB_CQKV)
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rbx + CTX_Q_DIM]
    imul    rax, r12
    shl     rax, 2
    add     rax, GOBUF(GOB_CATT)
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp]
    add     rsi, r12
    mov     rdx, [rsp + 16]
    call    go_attn
    inc     r12
    cmp     r12, [rsp + 32]
    jb      .att
    mov     rax, [rsp + 64]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rsp + 72]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    ; the attention rows quantized; W_o
    xor     r12d, r12d
.aq:
    mov     rdi, [rbx + CTX_Q_DIM]
    imul    rdi, r12
    shl     rdi, 2
    add     rdi, GOBUF(GOB_CATT)
    mov     rsi, [rbx + CTX_Q_DIM]
    mov     rdx, r12
    call    bb_quant
    inc     r12
    cmp     r12, [rsp + 32]
    jb      .aq
    xor     edi, edi
    call    matmul_set_wq4
    mov     rax, [rsp + 24]
    mov     rdi, [rax + GO_WO]
    mov     rcx, [rbx + CTX_Q_DIM]
    mov     r8, GOBUF(GOB_CXB)
    mov     r9, [rbx + CTX_DIM]
    shl     r9, 2
    mov     rax, [rbx + CTX_DIM]
    call    .mm
    ; per row: xb += b_o; x += xb; xb = rmsnorm(x, post_attention_norm)
    xor     r12d, r12d
.pn:
    mov     r13, [rbx + CTX_DIM]
    imul    r13, r12
    shl     r13, 2
    mov     rdi, r13
    add     rdi, GOBUF(GOB_CXB)
    mov     rax, [rsp + 24]
    mov     rsi, [rax + GO_BO]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    mov     rdi, r13
    add     rdi, GOBUF(GOB_CX)
    mov     rsi, r13
    add     rsi, GOBUF(GOB_CXB)
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    mov     rdi, r13
    add     rdi, GOBUF(GOB_CXB)
    mov     rsi, r13
    add     rsi, GOBUF(GOB_CX)
    mov     rax, [rsp + 24]
    mov     rdx, [rax + GO_PN]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    inc     r12
    cmp     r12, [rsp + 32]
    jb      .pn
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp + 32]
    call    go_moe_chunk
    xor     r12d, r12d
.res:
    mov     r13, [rbx + CTX_DIM]
    imul    r13, r12
    shl     r13, 2
    mov     rdi, r13
    add     rdi, GOBUF(GOB_CX)
    mov     rsi, r13
    add     rsi, GOBUF(GOB_CXB)
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    inc     r12
    cmp     r12, [rsp + 32]
    jb      .res
    inc     qword [rsp + 16]
    jmp     .layer
.layers_done:
    mov     rsi, [rsp + 32]             ; the last row's x into CTX_BUF_X
    dec     rsi
    imul    rsi, [rbx + CTX_DIM]
    shl     rsi, 2
    add     rsi, GOBUF(GOB_CX)
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rcx, [rbx + CTX_DIM]
    cld
    rep     movsd
    mov     rax, [rsp + 8]
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    test    rax, rax
    jnz     go_logits
    ret

; .mm: bb_matmul(W rdi, K rcx, out r8, stride r9, M rax) for the chunk's n
; rows ([rsp + 32 + 8] here). Frame 8 deeper.
.mm:
    mov     rdx, [rsp + 32 + 8]
    mov     [rel bb_n], rdx
    sub     rsp, 8
    call    bb_matmul
    add     rsp, 8
    mov     qword [rel bb_n], 0
    ret

; ----------------------------------------------------------------------------
; go_moe_chunk(rdi entry, rsi n): the FFN of a chunk's rows (GOB_CXB in and
; out), by expert: each row routed as go_moe routes (go_route); the pairs
; grouped by expert; each expert with rows in ascending id: those rows' xb
; quantized into batch slots 0 .. m-1, one batched matmul for its gate rows
; and one for its up rows, h = go_act(...) quantized, one batched matmul for
; its down rows, acc_t = fma(w, y + bd, acc_t). Each row gets go_moe's bytes.
; Frame: [rsp] entry, +8 n, +16 e, +24 m, +32 the expert's first pair, +40 i
; ----------------------------------------------------------------------------
go_moe_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    lea     rbx, [rel g_ctx]
    mov     [rsp], rdi
    mov     [rsp + 8], rsi
    ; routes
    xor     r12d, r12d
.rt:
    mov     rdi, [rsp]
    mov     rsi, [rbx + CTX_DIM]
    imul    rsi, r12
    shl     rsi, 2
    add     rsi, GOBUF(GOB_CXB)
    mov     rdx, [rel g_go_e]
    imul    rdx, r12
    shl     rdx, 2
    add     rdx, GOBUF(GOB_CLG)
    call    go_route
    mov     rax, [rel g_go_k]
    imul    rax, r12
    shl     rax, 2
    mov     rdi, GOBUF(GOB_CSEL)
    add     rdi, rax
    mov     rsi, GOBUF(GOB_CW)
    add     rsi, rax
    lea     r8, [rel go_sel]
    lea     r9, [rel go_w]
    xor     ecx, ecx
.cp:
    mov     eax, [r8 + rcx*4]
    mov     [rdi + rcx*4], eax
    mov     eax, [r9 + rcx*4]
    mov     [rsi + rcx*4], eax
    inc     rcx
    cmp     rcx, [rel g_go_k]
    jb      .cp
    inc     r12
    cmp     r12, [rsp + 8]
    jb      .rt
    ; pairs by expert: go_cnt, go_off; CPT[p] the row, CPW[p] its index in
    ; CSEL / CW, ascending row in each group
    lea     rdi, [rel go_cnt]
    xor     eax, eax
    mov     rcx, [rel g_go_e]
    rep     stosd
    mov     r10, [rsp + 8]
    imul    r10, [rel g_go_k]           ; pairs
    mov     r8, GOBUF(GOB_CSEL)
    lea     r9, [rel go_cnt]
    xor     ecx, ecx
.cnt:
    mov     eax, [r8 + rcx*4]
    inc     dword [r9 + rax*4]
    inc     rcx
    cmp     rcx, r10
    jb      .cnt
    lea     r11, [rel go_off]
    lea     rsi, [rel go_fill]
    xor     ecx, ecx
    xor     edx, edx
.off:
    mov     [r11 + rcx*4], edx
    mov     [rsi + rcx*4], edx
    add     edx, [r9 + rcx*4]
    inc     rcx
    cmp     rcx, [rel g_go_e]
    jb      .off
    mov     r12, GOBUF(GOB_CPT)
    mov     r13, GOBUF(GOB_CPW)
    xor     ecx, ecx
.grp:
    mov     eax, [r8 + rcx*4]           ; e
    mov     edx, [rsi + rax*4]
    lea     edi, [rdx + 1]
    mov     [rsi + rax*4], edi
    push    rdx
    mov     rax, rcx
    xor     edx, edx
    div     qword [rel g_go_k]          ; the row
    pop     rdx
    mov     [r12 + rdx*4], eax
    mov     [r13 + rdx*4], ecx
    inc     rcx
    cmp     rcx, r10
    jb      .grp
    ; acc = 0
    mov     rdi, GOBUF(GOB_CACC)
    mov     rcx, [rsp + 8]
    imul    rcx, [rbx + CTX_DIM]
    xor     eax, eax
    rep     stosd
    ; each expert with rows, in ascending id
    mov     qword [rsp + 16], 0
.exp:
    mov     r14, [rsp + 16]
    lea     rax, [rel go_cnt]
    mov     eax, [rax + r14*4]
    test    eax, eax
    jz      .next
    mov     [rsp + 24], rax
    lea     rax, [rel go_off]
    mov     eax, [rax + r14*4]
    mov     [rsp + 32], rax
    ; its rows' xb into slots 0 .. m-1
    xor     r12d, r12d
.xq:
    mov     rax, [rsp + 32]
    add     rax, r12
    mov     rcx, GOBUF(GOB_CPT)
    mov     edi, [rcx + rax*4]
    imul    rdi, [rbx + CTX_DIM]
    shl     rdi, 2
    add     rdi, GOBUF(GOB_CXB)
    mov     rsi, [rbx + CTX_DIM]
    mov     rdx, r12
    call    bb_quant
    inc     r12
    cmp     r12, [rsp + 24]
    jb      .xq
    mov     rax, [rsp]
    movzx   edi, byte [rax + GO_WT]
    call    matmul_set_wq4
    mov     rdi, [rbx + CTX_DIM]
    mov     rax, [rsp]
    movzx   esi, byte [rax + GO_WT]
    call    go_rs                       ; bytes of a gate / up row
    mov     r15, rax
    mov     rax, [rsp + 16]
    imul    rax, [rbx + CTX_HIDDEN_DIM] ; gate rows: e F
    imul    rax, r15
    mov     rcx, [rsp]
    mov     rdi, [rcx + GO_WGU]
    add     rdi, rax
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, GOBUF(GOB_CGU)
    mov     r9, [rbx + CTX_HIDDEN_DIM]
    shl     r9, 3                       ; 2F floats a row
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    call    .mm
    mov     rax, [rsp + 16]
    add     rax, [rel g_go_e]           ; up rows: (E + e) F
    imul    rax, [rbx + CTX_HIDDEN_DIM]
    imul    rax, r15
    mov     rcx, [rsp]
    mov     rdi, [rcx + GO_WGU]
    add     rdi, rax
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rbx + CTX_HIDDEN_DIM]
    shl     r8, 2
    add     r8, GOBUF(GOB_CGU)
    mov     r9, [rbx + CTX_HIDDEN_DIM]
    shl     r9, 3
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    call    .mm
    ; h = go_act(gate + bg, up + bu), into slots 0 .. m-1
    xor     r12d, r12d
.act:
    mov     r15, [rbx + CTX_HIDDEN_DIM]
    mov     rdi, r12
    imul    rdi, r15
    shl     rdi, 3
    add     rdi, GOBUF(GOB_CGU)
    mov     rbp, rdi
    lea     rsi, [rdi + r15*4]
    mov     rax, [rsp + 16]
    imul    rax, r15
    shl     rax, 2
    mov     rcx, [rsp]
    mov     rdx, [rcx + GO_BG]
    add     rdx, rax
    mov     rcx, [rcx + GO_BU]
    add     rcx, rax
    mov     r8, r15
    call    go_act
    mov     rdi, rbp
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    mov     rdx, r12
    call    bb_quant
    inc     r12
    cmp     r12, [rsp + 24]
    jb      .act
    mov     rax, [rsp]
    movzx   edi, byte [rax + GO_WT + 1]
    call    matmul_set_wq4
    mov     rdi, [rbx + CTX_HIDDEN_DIM]
    mov     rax, [rsp]
    movzx   esi, byte [rax + GO_WT + 1]
    call    go_rs                       ; bytes of a down row
    mov     rcx, [rsp + 16]
    imul    rcx, [rbx + CTX_DIM]        ; rows e dim
    imul    rax, rcx
    mov     rcx, [rsp]
    mov     rdi, [rcx + GO_WD]
    add     rdi, rax
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    mov     r8, GOBUF(GOB_CY)
    mov     r9, [rbx + CTX_DIM]
    shl     r9, 2
    mov     rax, [rbx + CTX_DIM]
    call    .mm
    ; acc_t = fma(w, y + bd, acc_t)
    mov     rax, [rsp + 16]
    imul    rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     rcx, [rsp]
    mov     r14, [rcx + GO_BD]
    add     r14, rax                    ; bd of e
    mov     r15, [rbx + CTX_DIM]
    shl     r15, 2                      ; bytes of a row
    mov     r11, GOBUF(GOB_CY)
    xor     r12d, r12d
.fm:
    mov     rax, [rsp + 32]
    add     rax, r12
    mov     rcx, GOBUF(GOB_CPT)
    mov     edi, [rcx + rax*4]          ; t
    mov     rcx, GOBUF(GOB_CPW)
    mov     esi, [rcx + rax*4]
    mov     rcx, GOBUF(GOB_CW)
    vbroadcastss xmm1, [rcx + rsi*4]    ; w
    imul    rdi, r15
    add     rdi, GOBUF(GOB_CACC)        ; acc_t
    xor     eax, eax
.fm_c:
    vmovups xmm2, [r11 + rax]
    vaddps  xmm2, xmm2, [r14 + rax]
    vmovups xmm0, [rdi + rax]
    vfmadd231ps xmm0, xmm2, xmm1
    vmovups [rdi + rax], xmm0
    add     rax, 16
    cmp     rax, r15
    jb      .fm_c
    add     r11, r15
    inc     r12
    cmp     r12, [rsp + 24]
    jb      .fm
.next:
    inc     qword [rsp + 16]
    mov     rax, [rsp + 16]
    cmp     rax, [rel g_go_e]
    jb      .exp
    ; xb_t = acc_t
    mov     rdi, GOBUF(GOB_CXB)
    mov     rsi, GOBUF(GOB_CACC)
    mov     rcx, [rsp + 8]
    imul    rcx, [rbx + CTX_DIM]
    cld
    rep     movsd
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; .mm: bb_matmul(W rdi, K rcx, out r8, stride r9, M rax) for the expert's m
; rows ([rsp + 24 + 8] here)
.mm:
    mov     rdx, [rsp + 24 + 8]
    mov     [rel bb_n], rdx
    sub     rsp, 8
    call    bb_matmul
    add     rsp, 8
    mov     qword [rel bb_n], 0
    ret
%endif

section .rodata
align 8
go_d001:    dq 0.001
go_d01:     dq 0.1
go_d1:      dq 1.0
go_d2pi:    dq 6.283185307179586
go_f1:      dd 1.0
go_f7:      dd 7.0
go_fm7:     dd -7.0
go_fa:      dd -1.702
go_ninf:    dd 0xFF800000
go_e_mem:   db "error: not enough memory for the gpt-oss buffers", 10
go_e_mem_len equ $ - go_e_mem

section .bss
alignb 8
g_go_lt:        resq 1                  ; its layers: GO_LT_SZ bytes each (constants.inc GO_*)
g_go_win:       resq 1                  ; attention.sliding_window
g_go_yarn:      resq 5                  ; rope scaling type (1 yarn), factor (f32), original
                                        ; context, beta fast, beta slow (f32)
g_go_lm:        resq 1                  ; output.weight (Q8_0 rows), 0: the embedding
g_go_e:         resq 1                  ; experts, used per token (gguf.asm gg_publish)
g_go_k:         resq 1
g_go_dump_fd:   resq 1                  ; --dump-experts file, 0: none
g_go_ready:     resd 1                  ; go_setup done for this model
go_ms:          resd 1                  ; cos / sin scale (f32)
go_buf:         resq GO_NB
go_sz:          resq GO_NB
go_job:         resq 4                  ; go_moe's jobs: rows, bytes of a row, items an expert
alignb 16
go_lg:          resd 256                ; router logits of one token
go_lv:          resd 16                 ; the top-k list: logits, ids (rank order)
go_sel:         resd 16
go_w:           resd 16                 ; weights (rank order)
go_ord:         resd 16                 ; slots in ascending expert id
go_cnt:         resd 256
go_off:         resd 256
go_fill:        resd 256
section .text

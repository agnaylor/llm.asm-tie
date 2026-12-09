; ============================================================================
; moe.inc -- mixture-of-experts FFN (GGUF qwen35moe: Qwen3.6-35B-A3B) of the
; x86 Qwen3.5 build, included by transformer.asm (Linux, not bare metal).
; The arithmetic of aarch64/moe.inc, so exact mode gives the ARM engine's
; bytes on every chip and thread count.
;
;   moe_ffn(rdi = layer)    in: buf_xb = the post-attention-normed x;
;                           out: buf_xb = the FFN's output (the caller adds
;                           the residual)
;   moe_chunk               a prompt chunk's FFN by expert (q35b_chunk: the
;                           tokens park in moe_ffn), below
;
; Per token:
;   1. logits[e] = router[e] . x, one f32 dot per expert (dot_f32_avx2, the
;      fixed order of the W_a / W_b dots), a pool job split by expert only
;   2. top-k by (logit descending, expert id ascending); -0 counts as +0, NaN
;      as -inf
;   3. w_j = (float)exp_f64(l_j - l_max) / S, S their float sum in rank order
;   4. x quantized once; ONE pool job runs the selected experts' gate and up
;      rows and the shared expert's gate | up rows (row blocks of 4, each row
;      one dot); h = silu(gate) * up per expert and for the shared expert,
;      each h quantized on its own
;   5. ONE pool job over the output rows (blocks of 16): per block, each
;      selected expert's down rows (ascending expert id), the shared expert's
;      down rows, then out[r] = fma(gs, s[r], fma(w_e, y_e[r], ... fma(w_e0,
;      y_e0[r], 0))) with the experts in ascending id (not rank), the shared
;      one last, gs = (float)(1 / (1 + exp_f64(-(shg . x)))). No reduction
;      across threads: every row's dots and combine run on one thread.
; Every row is a 1-token row of matmul.asm (q35_rows_xp), whose bytes are
; those of tp_matmul_q8_0 on the same activations (aarch64: matmul_q8_0_range
; and tp_matmul_q8_0 per expert).
; Image layout (gguf.asm gg_walk35): descriptor slot 12 router f32 [E][dim],
; 13 the shared expert's gate vector f32 [dim], 14 the experts' gate rows
; (E x F, expert-major) then their up rows, 15 their down rows (E x dim rows
; of F); slots 4, 5 the shared expert (q35_lt types); q35_moe_wt: the types
; of slots 14 and 15.
; ============================================================================

%define MOE_RB          4               ; rows per item of the gate | up job
%define MOE_DB          16              ; rows per item of the down job
%define MOE_NXP         (MOE_MAX_K + 2) ; activation slots: the experts' h, the shared h, x
%define MOE_XQB         (MODEL_MAX_K + MODEL_MAX_K / 4) ; bytes of a slot: codes, scales, sums
%define MOE_MAX_E       512             ; limits (gguf.asm refuses more, as aarch64/gguf.s)
%define MOE_MAX_K       16
%define MOE_MAX_F       2048

; moe_j (written by moe_ffn before each job, read by the range functions)
%define MJ_ROUTER       0
%define MJ_SHG          8
%define MJ_EGU          16              ; the experts' gate rows, then their up rows
%define MJ_EDN          24
%define MJ_SHGU         32              ; the shared expert (slots 4, 5)
%define MJ_SHDN         40
%define MJ_DIM          48
%define MJ_E            56
%define MJ_K            64
%define MJ_F            72
%define MJ_FS           80
%define MJ_X            88
%define MJ_RSGU         96              ; bytes of a gate / up row
%define MJ_RSDN         104             ; bytes of an expert's down rows
%define MJ_NEXP         112             ; items of the experts in the gate | up job
%define MJ_KFW          120             ; moe_kfd_range: rows, output, K
%define MJ_KFO          128
%define MJ_KFK          136
%define MJ_TGU          144             ; types: experts' gate | up, down; the shared expert's
%define MJ_TDN          152
%define MJ_TSGU         160
%define MJ_TSDN         168
%define MJ_NA           176             ; moe_pj: experts with tokens (moe_act)
%define MJ_DRB          184             ; ... output rows per item of the down job
%define MJ_FGU          192             ; ... kernels with a token range: gate | up, down
%define MJ_FDN          200
%define MJ_SIZE         256
; moe_xp records (32 bytes: codes, scales, sums, weight type)
%define XP_XGU          0               ; x, the experts' gate | up type
%define XP_XSH          32              ; x, the shared expert's gate | up type
%define XP_HS           64              ; the shared expert's h
%define XP_H            96              ; slot s's h at XP_H + 32 s
%define XP_KF           (XP_H + 32 * MOE_MAX_K) ; type 3: q4kf on its token 0 (moe_kfd_range)

; MOE_KF: a prompt token that the ARM engine reads in a chunk takes its fast
; Q4_K chunk arithmetic here too (q4kf for one token, as q35_kf_prep does for
; the dense matrices): with --fast on AVX-512 VNNI, the Q4_K rows of the
; experts and of the shared expert run on inputs quantized per 256 values
%if FAST_Q8 && AVX1 == 0
%define MOE_KF 1
extern g_q35_kftok
extern g_q35f_on
extern g_q35vnni
extern g_q4kf_off
extern q4kf_quant
extern q4kf_nf
%else
%define MOE_KF 0
%endif

; MOE_PJ: on AVX-512 VNNI a prompt chunk's experts run as pool jobs over
; (expert, row block) items (moe_pj), the kernels taking the expert's pairs
; as a range of batch slots
%if FAST_Q8 && AVX1 == 0 && Q35B
%define MOE_PJ 1
extern q8f_vnni_tr
extern q4ke_tr
extern q8v_prep
extern q8f_xcs_prep
extern q8f_xcs
extern g_q8vnni
extern g_q35f_on
extern g_q35vnni
extern g_q4kf_off
extern tp_n_threads
%else
%define MOE_PJ 0
%endif

extern tp_run
extern quantize_x_q8_0_to
extern q35_rows_xp
extern sys_write_all

global q35_moe_e
global q35_moe_k
global q35_moe_f
global q35_moe_wt
global q35_tiled
global q35_moe_dump_fd

; xp record (q35_rows_xp): codes, scales, sums, weight type
%macro MOE_XP 3                         ; %1 = record address (register), %2 = slot, %3 = type (register, 32-bit)
    lea     rax, [rel moe_xq]
    lea     rax, [rax + (%2) * MOE_XQB]
    mov     [%1], rax
    add     rax, MODEL_MAX_K
    mov     [%1 + 8], rax
    add     rax, MODEL_MAX_K / 8
    mov     [%1 + 16], rax
    mov     [%1 + 24], %3
%endmacro

; %1 = bytes of a row of K = %2 weights of engine type %3 (0 Q8_0, 2 Q4_K): K (or K / 2) + K / 16
%macro MOE_RS 3
    mov     %1, %2
    cmp     %3, 2
    jne     %%q8
    shr     %1, 1
%%q8:
    push    %2
    shr     %2, 4
    add     %1, %2
    pop     %2
%endmacro

moe_ffn:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi                    ; layer
%if Q35B
    cmp     dword [rel q35b_on], 0      ; a prompt chunk: every token parks here,
    je      .one                        ; then moe_chunk runs the chunk's FFN by expert
    mov     [rel moe_bl], rdi
    mov     edi, Q35B_JMOE
    call    q35b_jpark
    jmp     .ret
.one:
%endif
    call    moe_setup
    lea     rbx, [rel g_ctx]
    lea     rbp, [rel moe_j]
%if MOE_KF
    lea     rcx, [rel moe_xp]
    mov     dword [rcx + XP_KF + 24], 3
    xor     eax, eax
    cmp     dword [rel g_q35_kftok], 0
    je      .kf_set
    cmp     dword [rel g_q35f_on], 0
    je      .kf_set
    cmp     dword [rel g_q35vnni], 0
    je      .kf_set
    cmp     dword [rel g_q4kf_off], 0
    jne     .kf_set
    mov     eax, 1
.kf_set:
    mov     [rel moe_kf], eax
%endif

    ; 1. router logits, a pool job over the experts
    mov     rax, [rbx + CTX_BUF_XB]
    mov     [rbp + MJ_X], rax
    lea     rdi, [rel moe_rt_range]
    mov     rsi, [rbp + MJ_E]
    call    tp_run

    lea     rdi, [rel moe_logit]
    call    moe_route

    ; 6a. the shared expert's gate: sigmoid(shg . x) in f64, as f32
    mov     rdi, [rbp + MJ_SHG]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbp + MJ_DIM]
    call    dot_f32_avx2
    call    moe_sig
    vmovss  [rel moe_gs], xmm0

    ; 4. x quantized once; one pool job: the selected experts' gate and up rows
    ; (into moe_gu[slot]: gate F, then up F) and the shared expert's (buf_gate,
    ; buf_up)
    lea     rax, [rel moe_xp]
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbp + MJ_DIM]
    mov     rdx, [rax + XP_XGU]
    mov     rcx, [rax + XP_XGU + 8]
    mov     r8, [rax + XP_XGU + 16]
    call    quantize_x_q8_0_to
%if MOE_KF
    ; q4kf: x as its token 0 for the Q4_K gate | up rows
    cmp     dword [rel moe_kf], 0
    je      .kf_x_done
    mov     rdi, [rbp + MJ_DIM]
    call    moe_kf_k
    test    eax, eax
    jz      .kf_x_done
    lea     rcx, [rel moe_xp]
    xor     edx, edx
    cmp     dword [rcx + XP_XGU + 24], 2
    jne     .kf_x_sh
    mov     dword [rcx + XP_XGU + 24], 3
    inc     edx
.kf_x_sh:
    cmp     dword [rcx + XP_XSH + 24], 2
    jne     .kf_x_q
    mov     dword [rcx + XP_XSH + 24], 3
    inc     edx
.kf_x_q:
    test    edx, edx
    jz      .kf_x_done
    mov     qword [rel q4kf_nf], 1
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbp + MJ_DIM]
    xor     edx, edx
    call    q4kf_quant
.kf_x_done:
%endif
    mov     rax, [rbp + MJ_K]
    imul    rax, [rbp + MJ_F]
    shr     rax, 1                      ; k * 2F / MOE_RB items
    mov     [rbp + MJ_NEXP], rax
    mov     rsi, [rbp + MJ_FS]
    shr     rsi, 1                      ; and 2 Fs / MOE_RB
    add     rsi, rax
    lea     rdi, [rel moe_gu_range]
    call    tp_run

    ; h = silu(gate) * up, each quantized on its own
    xor     r13d, r13d                  ; slot
.swiglu:
    mov     r14, [rbp + MJ_F]
    mov     rdi, r13
    imul    rdi, r14
    shl     rdi, 3
    lea     rax, [rel moe_gu]
    add     rdi, rax                    ; moe_gu + slot * 2F * 4
    mov     r15, rdi
    lea     rsi, [rdi + r14*4]
    mov     rdx, r14
    call    silu_mul_avx2
    mov     rax, r13
    shl     rax, 5
    lea     rcx, [rel moe_xp]
    lea     rax, [rcx + rax + XP_H]
    mov     rdi, r15
    mov     rsi, r14
    mov     rdx, [rax]
    mov     rcx, [rax + 8]
    mov     r8, [rax + 16]
    call    quantize_x_q8_0_to
    inc     r13
    cmp     r13, [rbp + MJ_K]
    jb      .swiglu
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rsi, [rbx + CTX_BUF_UP]
    mov     rdx, [rbp + MJ_FS]
    call    silu_mul_avx2
    lea     rax, [rel moe_xp]
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rsi, [rbp + MJ_FS]
    mov     rdx, [rax + XP_HS]
    mov     rcx, [rax + XP_HS + 8]
    mov     r8, [rax + XP_HS + 16]
    call    quantize_x_q8_0_to

%if MOE_KF
    ; q4kf: Q4_K down rows, one pool job per expert (its h as token 0) into
    ; moe_y[slot]; the down job then skips them (type 4)
    cmp     dword [rel moe_kf], 0
    je      .kf_d_done
    lea     rcx, [rel moe_xp]
    cmp     dword [rcx + XP_H + 24], 2
    jne     .kf_d_sh
    mov     rdi, [rbp + MJ_F]
    call    moe_kf_k
    test    eax, eax
    jz      .kf_d_sh
    xor     r13d, r13d                  ; slot
.kf_d_lp:
    mov     rdi, r13
    imul    rdi, [rbp + MJ_F]
    shl     rdi, 3
    lea     rax, [rel moe_gu]
    add     rdi, rax                    ; h of the slot
    mov     rsi, [rbp + MJ_F]
    lea     rax, [rel moe_sel]
    mov     eax, [rax + r13*4]
    imul    rax, [rbp + MJ_RSDN]
    add     rax, [rbp + MJ_EDN]
    mov     rdx, r13
    imul    rdx, [rbp + MJ_DIM]
    shl     rdx, 2
    lea     rcx, [rel moe_y]
    add     rdx, rcx
    mov     rcx, rax
    call    moe_kf_down
    mov     rax, r13
    shl     rax, 5
    lea     rcx, [rel moe_xp]
    mov     dword [rcx + rax + XP_H + 24], 4
    inc     r13
    cmp     r13, [rbp + MJ_K]
    jb      .kf_d_lp
.kf_d_sh:
    lea     rcx, [rel moe_xp]
    cmp     dword [rcx + XP_HS + 24], 2
    jne     .kf_d_done
    mov     rdi, [rbp + MJ_FS]
    call    moe_kf_k
    test    eax, eax
    jz      .kf_d_done
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rsi, [rbp + MJ_FS]
    mov     rdx, [rbp + MJ_K]
    imul    rdx, [rbp + MJ_DIM]
    shl     rdx, 2
    lea     rcx, [rel moe_y]
    add     rdx, rcx                    ; moe_y[k]
    mov     rcx, [rbp + MJ_SHDN]
    call    moe_kf_down
    lea     rcx, [rel moe_xp]
    mov     dword [rcx + XP_HS + 24], 4
.kf_d_done:
%endif

    ; 5. one pool job over the output rows: the experts' and the shared
    ; expert's down rows, then the fma chain into buf_xb
    mov     rsi, [rbp + MJ_DIM]
    add     rsi, MOE_DB - 1
    shr     rsi, 4                      ; / MOE_DB
    lea     rdi, [rel moe_dn_range]
    call    tp_run

.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; moe_setup(rdi = layer): moe_j's pointers, sizes and types for the layer, and
; the activation records (moe_xp)
; ----------------------------------------------------------------------------
moe_setup:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     r12, rdi                    ; layer
    imul    rax, rdi, DESC_STRIDE
    add     rax, [rbx + CTX_LAYER_TABLE]
    mov     rdx, [rbx + CTX_MMAP_BASE]
    lea     rbp, [rel moe_j]
    mov     rcx, [rax + DESC_OFFS + 12*8]
    add     rcx, rdx
    mov     [rbp + MJ_ROUTER], rcx
    mov     rcx, [rax + DESC_OFFS + 13*8]
    add     rcx, rdx
    mov     [rbp + MJ_SHG], rcx
    mov     rcx, [rax + DESC_OFFS + 14*8]
    add     rcx, rdx
    mov     [rbp + MJ_EGU], rcx
    mov     rcx, [rax + DESC_OFFS + 15*8]
    add     rcx, rdx
    mov     [rbp + MJ_EDN], rcx
    mov     rcx, [rax + DESC_OFFS + 4*8]
    add     rcx, rdx
    mov     [rbp + MJ_SHGU], rcx
    mov     rcx, [rax + DESC_OFFS + 5*8]
    add     rcx, rdx
    mov     [rbp + MJ_SHDN], rcx
    mov     rax, [rbx + CTX_DIM]
    mov     [rbp + MJ_DIM], rax
    mov     eax, [rel q35_moe_e]
    mov     [rbp + MJ_E], rax
    mov     eax, [rel q35_moe_k]
    mov     [rbp + MJ_K], rax
    mov     eax, [rel q35_moe_f]
    mov     [rbp + MJ_F], rax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    mov     [rbp + MJ_FS], rax

    ; the activation records: x on the experts' and the shared expert's gate |
    ; up types, each h on its down type
    lea     rdx, [rel q35_moe_wt]
    movzx   r13d, byte [rdx + r12*2]    ; experts' gate | up type
    movzx   r14d, byte [rdx + r12*2 + 1] ; experts' down type
    imul    rax, r12, LT_SZ
    lea     rdx, [rel q35_lt]
    movzx   r15d, byte [rdx + rax + LT_WT + 2] ; shared gate | up
    movzx   eax, byte [rdx + rax + LT_WT + 3] ; shared down
    mov     [rsp], eax
    lea     rcx, [rel moe_xp]
    MOE_XP  rcx + XP_XGU, MOE_MAX_K + 1, r13d
    MOE_XP  rcx + XP_XSH, MOE_MAX_K + 1, r15d
    mov     edx, [rsp]
    MOE_XP  rcx + XP_HS, MOE_MAX_K, edx
    mov     [rbp + MJ_TGU], r13
    mov     [rbp + MJ_TDN], r14
    mov     [rbp + MJ_TSGU], r15
    mov     [rbp + MJ_TSDN], rdx
%assign s 0
%rep MOE_MAX_K
    MOE_XP  rcx + XP_H + s*32, s, r14d
%assign s s+1
%endrep
    mov     rax, [rbp + MJ_DIM]
    MOE_RS  rcx, rax, r13d              ; bytes of a gate / up row (K = dim)
    mov     [rbp + MJ_RSGU], rcx
    mov     rax, [rbp + MJ_F]
    MOE_RS  rcx, rax, r14d              ; bytes of a down row (K = F)
    imul    rcx, [rbp + MJ_DIM]         ; an expert's down rows
    mov     [rbp + MJ_RSDN], rcx
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; moe_route(rdi = the E logits): top-k (moe_lv, moe_sel, rank order), the
; weights (moe_w), the --dump-experts record, moe_ord (slots in ascending id)
; ----------------------------------------------------------------------------
moe_route:
    push    rbp
    push    r12
    sub     rsp, 8
    lea     rbp, [rel moe_j]
    ; 2. top-k: a list in rank order, larger logit first; an equal logit never
    ; displaces an entry already there (a lower id)
    lea     r8, [rel moe_lv]
    lea     r9, [rel moe_sel]
    mov     r10, rdi                    ; logits
    mov     r11, [rbp + MJ_K]
    xor     ecx, ecx                    ; e
    xor     edx, edx                    ; entries
    vxorps  xmm3, xmm3, xmm3
    vmovss  xmm4, [rel moe_ninf]
.tk:
    cmp     rcx, [rbp + MJ_E]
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
    lea     rsi, [r11 - 1]              ; full: the last one drops out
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

    ; 3. weights: exp(l_j - l_max) in f64, as f32; S in rank order; w_j = e_j / S
    mov     dword [rel moe_s], 0
    xor     r12d, r12d
.wt:
    lea     rax, [rel moe_lv]
    vmovss  xmm0, [rax + r12*4]
    vsubss  xmm0, xmm0, [rax]
    vcvtss2sd xmm0, xmm0, xmm0
    call    exp_f64
    vcvtsd2ss xmm0, xmm0, xmm0
    lea     rax, [rel moe_w]
    vmovss  [rax + r12*4], xmm0
    vmovss  xmm1, [rel moe_s]
    vaddss  xmm1, xmm1, xmm0
    vmovss  [rel moe_s], xmm1
    inc     r12
    cmp     r12, [rbp + MJ_K]
    jb      .wt
    lea     rax, [rel moe_w]
    xor     ecx, ecx
.wdiv:
    vmovss  xmm0, [rax + rcx*4]
    vdivss  xmm0, xmm0, [rel moe_s]
    vmovss  [rax + rcx*4], xmm0
    inc     rcx
    cmp     rcx, [rbp + MJ_K]
    jb      .wdiv
    ; --dump-experts (test hook): the k ids in rank order, u32 each, per token and layer
    mov     rdi, [rel q35_moe_dump_fd]
    test    rdi, rdi
    jle     .no_dump
    lea     rsi, [rel moe_sel]
    mov     rdx, [rbp + MJ_K]
    shl     rdx, 2
    call    sys_write_all
.no_dump:
    ; the slots in ascending expert id (insertion sort of k <= 16)
    lea     r8, [rel moe_ord]
    lea     r9, [rel moe_sel]
    xor     ecx, ecx
.ord:
    mov     rsi, rcx                    ; slot rcx goes in at its place
    mov     edx, [r9 + rcx*4]
.ord_in:
    test    rsi, rsi
    jz      .ord_put
    mov     eax, [r8 + rsi*4 - 4]
    cmp     [r9 + rax*4], edx
    jbe     .ord_put
    mov     [r8 + rsi*4], eax
    dec     rsi
    jmp     .ord_in
.ord_put:
    mov     [r8 + rsi*4], ecx
    inc     rcx
    cmp     rcx, [rbp + MJ_K]
    jb      .ord
    add     rsp, 8
    pop     r12
    pop     rbp
    ret

; moe_sig(xmm0 = shg . x) -> xmm0 = (float)(1 / (1 + exp_f64(-d))), the
; shared expert's gate
moe_sig:
    sub     rsp, 8
    vcvtss2sd xmm0, xmm0, xmm0
    vxorpd  xmm0, xmm0, [rel moe_dsign]
    call    exp_f64
    vaddsd  xmm0, xmm0, [rel d_one]
    vmovsd  xmm1, [rel d_one]
    vdivsd  xmm1, xmm1, xmm0
    vcvtsd2ss xmm0, xmm1, xmm1
    add     rsp, 8
    ret

%if MOE_KF
; moe_kf_k(rdi = K) -> eax = 1 when q4kf takes K (a multiple of 256, at most
; PREFILL_MAX_K). Leaf.
moe_kf_k:
    xor     eax, eax
    test    edi, 255
    jnz     .no
    cmp     rdi, PREFILL_MAX_K
    ja      .no
    inc     eax
.no:
    ret

; moe_kf_down(rdi = h, rsi = K, rdx = out, rcx = W): out[0 .. dim) = W @ h
; on q4kf (h quantized as its token 0), one pool job (moe_kfd_range)
moe_kf_down:
    push    rbx
    lea     rbx, [rel moe_j]
    mov     [rbx + MJ_KFO], rdx
    mov     [rbx + MJ_KFW], rcx
    mov     [rbx + MJ_KFK], rsi
    mov     qword [rel q4kf_nf], 1
    xor     edx, edx
    call    q4kf_quant
    lea     rdi, [rel moe_kfd_range]
    mov     rsi, [rbx + MJ_DIM]
    add     rsi, MOE_DB - 1
    shr     rsi, 4                      ; / MOE_DB
    call    tp_run
    pop     rbx
    ret

; moe_kfd_range(rdi = i0, rsi = i1): row blocks [i0, i1) of MOE_DB rows of
; moe_kf_down's matrix
moe_kfd_range:
    push    rbx
    lea     rbx, [rel moe_j]
    mov     r8, rdi
    shl     r8, 4
    mov     r9, rsi
    shl     r9, 4
    cmp     r9, [rbx + MJ_DIM]
    jbe     .r1
    mov     r9, [rbx + MJ_DIM]
.r1:
    mov     rdi, [rbx + MJ_KFW]
    lea     rsi, [rel moe_xp + XP_KF]
    mov     rdx, [rbx + MJ_KFO]
    mov     rcx, [rbx + MJ_KFK]
    call    q35_rows_xp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; moe_rt_range(rdi = i0, rsi = i1): router logits of experts [i0, i1)
; ----------------------------------------------------------------------------
moe_rt_range:
    push    rbx
    push    rbp
    push    r12
    lea     rbp, [rel moe_j]
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    cmp     rbx, r12
    jae     .done
    mov     rdx, [rbp + MJ_DIM]
    mov     rdi, rbx
    imul    rdi, rdx
    shl     rdi, 2
    add     rdi, [rbp + MJ_ROUTER]
    mov     rsi, [rbp + MJ_X]
    call    dot_f32_avx2
    lea     rax, [rel moe_logit]
    vmovss  [rax + rbx*4], xmm0
    inc     rbx
    jmp     .lp
.done:
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; moe_gu_range(rdi = i0, rsi = i1): row blocks [i0, i1) of the gate | up job.
; Block b < MJ_NEXP: slot b / (F / 2), block bb = b % (F / 2) of [gate F | up F]
; of that slot's expert; from MJ_NEXP on: rows 4 (b - MJ_NEXP) of the shared
; expert's gate | up matrix (slot 4) into buf_gate.
; ----------------------------------------------------------------------------
moe_gu_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbp, [rel moe_j]
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    cmp     rbx, r12
    jae     .done
    mov     rax, rbx
    sub     rax, [rbp + MJ_NEXP]
    jae     .shared
    mov     rcx, [rbp + MJ_F]
    shr     rcx, 1                      ; blocks per slot
    mov     rax, rbx
    xor     edx, edx
    div     rcx                         ; rax = slot, rdx = block in the slot
    mov     r13, rax
    lea     rsi, [rel moe_sel]
    mov     r14d, [rsi + rax*4]         ; the slot's expert
    mov     r15, [rbp + MJ_F]           ; F
    imul    rax, r15
    shl     rax, 3
    lea     rsi, [rel moe_gu]
    add     rax, rsi                    ; moe_gu[slot]
    lea     r8, [rdx*4]                 ; first row in [gate F | up F]
    lea     r9, [rax + r8*4]            ; its output
    mov     rax, r14
    imul    rax, r15                    ; e * F
    cmp     r8, r15
    jb      .gate
    sub     r8, r15                     ; up rows: E x F rows further on
    mov     rcx, [rbp + MJ_E]
    imul    rcx, r15
    add     rax, rcx
.gate:
    add     r8, rax                     ; matrix row
    mov     rdx, r8
    shl     rdx, 2
    sub     r9, rdx                     ; out, as the kernel indexes it (out + r0 * 4)
    mov     rdi, [rbp + MJ_EGU]
    lea     rsi, [rel moe_xp + XP_XGU]
    mov     rdx, r9
    mov     rcx, [rbp + MJ_DIM]
    lea     r9, [r8 + MOE_RB]
    call    q35_rows_xp
    inc     rbx
    jmp     .lp
.shared:
    lea     r8, [rax*4]                 ; rows of buf_gate | buf_up
    lea     r9, [r8 + MOE_RB]
    mov     rdi, [rbp + MJ_SHGU]
    lea     rsi, [rel moe_xp + XP_XSH]
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_BUF_GATE]
    mov     rcx, [rbp + MJ_DIM]
    call    q35_rows_xp
    inc     rbx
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
; moe_dn_range(rdi = i0, rsi = i1): output row blocks [i0, i1) of MOE_DB rows:
; each selected expert's down rows (ascending expert id) into moe_y[slot],
; the shared expert's into moe_y[k], then the fma chain into buf_xb
; ----------------------------------------------------------------------------
moe_dn_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbp, [rel moe_j]
    mov     rbx, rdi
    mov     r12, rsi
.blk:
    cmp     rbx, r12
    jae     .done
    mov     r13, rbx
    shl     r13, 4                      ; r0 = block * MOE_DB
    lea     r14, [r13 + MOE_DB]
    cmp     r14, [rbp + MJ_DIM]
    jbe     .r1
    mov     r14, [rbp + MJ_DIM]
.r1:
    xor     r15d, r15d                  ; j: the slots in ascending expert id
.ex:
    cmp     r15, [rbp + MJ_K]
    jae     .sh
    lea     rax, [rel moe_ord]
    mov     eax, [rax + r15*4]          ; slot
    lea     rcx, [rel moe_sel]
    mov     ecx, [rcx + rax*4]          ; its expert
    imul    rcx, [rbp + MJ_RSDN]
    mov     rdi, [rbp + MJ_EDN]
    add     rdi, rcx                    ; the expert's down rows
    mov     rdx, rax
    imul    rdx, [rbp + MJ_DIM]
    shl     rdx, 2
    lea     rcx, [rel moe_y]
    add     rdx, rcx                    ; moe_y[slot]
    shl     rax, 5
    lea     rsi, [rel moe_xp + XP_H]
    add     rsi, rax
    mov     rcx, [rbp + MJ_F]
    mov     r8, r13
    mov     r9, r14
    call    q35_rows_xp
    inc     r15
    jmp     .ex
.sh:
    mov     rdi, [rbp + MJ_SHDN]
    lea     rsi, [rel moe_xp + XP_HS]
    mov     rdx, [rbp + MJ_K]
    imul    rdx, [rbp + MJ_DIM]
    shl     rdx, 2
    lea     rcx, [rel moe_y]
    add     rdx, rcx                    ; moe_y[k]
    mov     rcx, [rbp + MJ_FS]
    mov     r8, r13
    mov     r9, r14
    call    q35_rows_xp
    ; out[r] = fma(gs, s[r], fma(w, y[r], ...)), 8 rows a step
    mov     r8, [rbp + MJ_DIM]
    shl     r8, 2                       ; bytes of a y row
    lea     r9, [rel moe_y]
    lea     r10, [rel moe_ord]
    lea     r11, [rel moe_w]
    lea     rax, [rel g_ctx]
    mov     rdi, [rax + CTX_BUF_XB]
    mov     rsi, [rbp + MJ_K]
    mov     rdx, rsi
    imul    rdx, r8
    add     rdx, r9                     ; the shared expert's y
    vbroadcastss ymm2, [rel moe_gs]
    lea     rcx, [r13*4]                ; byte offset of the row
.row8:
    lea     rax, [r14*4]
    cmp     rcx, rax
    jae     .next
    vxorps  ymm0, ymm0, ymm0
    xor     r15d, r15d
.fma:
    mov     eax, [r10 + r15*4]          ; slot
    vbroadcastss ymm1, [r11 + rax*4]    ; its weight
    imul    rax, r8
    add     rax, r9
    vfmadd231ps ymm0, ymm1, [rax + rcx]
    inc     r15
    cmp     r15, rsi
    jb      .fma
    vfmadd231ps ymm0, ymm2, [rdx + rcx]
    vmovups [rdi + rcx], ymm0
    add     rcx, 32
    jmp     .row8
.next:
    inc     rbx
    jmp     .blk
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

%if Q35B
; ----------------------------------------------------------------------------
; moe_chunk: the FFN of a prompt chunk's tokens (q35b_chunk, every token
; parked in moe_ffn at layer moe_bl, its xb normed), by expert, as the ARM
; engine's tfb_moe:
;   a. one job: every token's router logits and shared-gate dot; then each
;      token routed as moe_ffn does (its --dump-experts record in token order)
;   b. the shared expert as a batched FFN over the tokens (q35b_bmm), down
;      into moe_bsh
;   c. the experts in ascending id, each over the tokens that picked it (in
;      ascending token order): one batched matmul for the gate rows, one for
;      the up rows (the same quantized inputs), h = silu(gate) * up, one for
;      down; acc_t = fma(w, y, acc_t)
;   d. xb_t = fma(gs_t, s_t, acc_t)
; Every dot is the batched kernel's row for that token, whose bytes are the
; 1-token row's (q35b), and acc_t takes its experts in ascending id, so each
; token gets moe_ffn's bytes.
; On AVX-512 VNNI (moe_pj) c and d take three pool jobs instead of up to five
; per expert with tokens: the pairs' x quantized into batch slots, one job over
; (expert, block of 32 gate | up rows) with h quantized per block, one over
; blocks of output rows for down and the fma chain (the same bytes). Pools of
; fewer than 4 threads, fast mode's Q4_K experts (q4kf) and more than MOE_PMAX
; pairs keep the per-expert path (moe_pj_ok).
; ----------------------------------------------------------------------------
moe_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    lea     rbp, [rel moe_j]
    mov     rdi, [rel moe_bl]
    call    moe_setup
    mov     r15, [rel q35b_n]           ; T

    ; a. router logits (items t * E + e) and shared-gate dots (T * E + t)
    mov     rsi, [rbp + MJ_E]
    inc     rsi
    imul    rsi, r15
    lea     rdi, [rel moe_brt_range]
    call    tp_run
    xor     r12d, r12d                  ; t
.route:
    mov     rdi, r12
    imul    rdi, [rbp + MJ_E]
    lea     rax, [rel moe_blog]
    lea     rdi, [rax + rdi*4]
    call    moe_route
    mov     rcx, [rbp + MJ_K]
    mov     rdx, r12
    imul    rdx, rcx
    lea     rsi, [rel moe_bsel]
    lea     rsi, [rsi + rdx*4]
    lea     rdi, [rel moe_bw]
    lea     rdi, [rdi + rdx*4]
    lea     r8, [rel moe_sel]
    lea     r9, [rel moe_w]
    xor     eax, eax
.route_cp:
    mov     edx, [r8 + rax*4]
    mov     [rsi + rax*4], edx
    mov     edx, [r9 + rax*4]
    mov     [rdi + rax*4], edx
    inc     rax
    cmp     rax, rcx
    jb      .route_cp
    lea     rax, [rel moe_bshd]
    vmovss  xmm0, [rax + r12*4]
    call    moe_sig
    lea     rax, [rel moe_bgs]
    vmovss  [rax + r12*4], xmm0
    inc     r12
    cmp     r12, r15
    jb      .route

    ; b. the shared expert: gate | up of every token's xb into its gate
    ; buffer, SwiGLU (q35b_swiglu), down into moe_bsh[t]
    xor     r12d, r12d
.sh_in:
    mov     rdi, r12
    call    moe_tbuf
    mov     rcx, rax
    add     rax, [rel q35b_off + 1*8]   ; xb
    add     rcx, [rel q35b_off + 6*8]   ; gate
    lea     rdx, [rel q35b_x]
    mov     [rdx + r12*8], rax
    lea     rdx, [rel q35b_out]
    mov     [rdx + r12*8], rcx
    inc     r12
    cmp     r12, r15
    jb      .sh_in
    mov     rdi, [rbp + MJ_TSGU]
    call    matmul_set_wq4
    mov     rdi, [rbp + MJ_SHGU]
    mov     rsi, [rbp + MJ_FS]
    add     rsi, rsi
    mov     rdx, [rbp + MJ_DIM]
    xor     ecx, ecx
    call    q35b_bmm
    lea     rdi, [rel q35b_swiglu]
    mov     rsi, r15
    call    tp_run
    xor     r12d, r12d
.sh_dn:
    lea     rdx, [rel q35b_out]
    mov     rax, [rdx + r12*8]
    lea     rdx, [rel q35b_x]
    mov     [rdx + r12*8], rax          ; h = the gate buffer
    mov     rax, r12
    imul    rax, [rbp + MJ_DIM]
    lea     rcx, [rel moe_bsh]
    lea     rax, [rcx + rax*4]
    lea     rdx, [rel q35b_out]
    mov     [rdx + r12*8], rax
    inc     r12
    cmp     r12, r15
    jb      .sh_dn
    mov     rdi, [rbp + MJ_TSDN]
    call    matmul_set_wq4
    mov     rdi, [rbp + MJ_SHDN]
    mov     rsi, [rbp + MJ_DIM]
    mov     rdx, [rbp + MJ_FS]
    xor     ecx, ecx
    call    q35b_bmm

    ; c. the pairs grouped by expert: moe_cnt[e], moe_off[e]; moe_pt[i] the
    ; token, moe_pw[i] its index in moe_bw; ascending token in each group
    mov     dword [rel q35b_qmain], 1
    lea     r8, [rel moe_cnt]
    xor     eax, eax
.cnt0:
    mov     dword [r8 + rax*4], 0
    inc     rax
    cmp     rax, [rbp + MJ_E]
    jb      .cnt0
    mov     r10, r15
    imul    r10, [rbp + MJ_K]           ; pairs
    lea     r9, [rel moe_bsel]
    xor     eax, eax
.cnt:
    mov     edx, [r9 + rax*4]
    inc     dword [r8 + rdx*4]
    inc     rax
    cmp     rax, r10
    jb      .cnt
    lea     rsi, [rel moe_off]
    lea     rdi, [rel moe_fill]
    xor     eax, eax
    xor     edx, edx
.off:
    mov     [rsi + rax*4], edx
    mov     [rdi + rax*4], edx
    add     edx, [r8 + rax*4]
    inc     rax
    cmp     rax, [rbp + MJ_E]
    jb      .off
    lea     r11, [rel moe_pt]
    lea     r8, [rel moe_pw]
    xor     ecx, ecx                    ; pair t * K + rank
.grp:
    mov     edx, [r9 + rcx*4]           ; e
    mov     esi, [rdi + rdx*4]
    lea     eax, [rsi + 1]
    mov     [rdi + rdx*4], eax
    mov     rax, rcx
    xor     edx, edx
    div     qword [rbp + MJ_K]
    mov     [r11 + rsi*4], eax          ; t
    mov     [r8 + rsi*4], ecx
    inc     rcx
    cmp     rcx, r10
    jb      .grp
%if MOE_PJ
    call    moe_pj_ok
    test    eax, eax
    jz      .per_expert
    call    moe_pj                      ; c and d as pool jobs
    mov     dword [rel q35b_qmain], 0
    xor     edi, edi
    call    matmul_set_wq4
    jmp     .ret
.per_expert:
%endif
    ; acc = 0
    mov     rcx, r15
    imul    rcx, [rbp + MJ_DIM]
    lea     rdi, [rel moe_bacc]
    xor     eax, eax
    cld
    rep stosd

    xor     r12d, r12d                  ; e
.ex:
    lea     rax, [rel moe_cnt]
    mov     r13d, [rax + r12*4]         ; n
    test    r13, r13
    jz      .ex_next
    lea     rax, [rel moe_off]
    mov     r14d, [rax + r12*4]         ; first pair
    mov     [rel q35b_n], r13
    ; inputs: the tokens' xb; outputs: moe_bgu[i] (gate F, then up F)
    xor     ecx, ecx
.ex_in:
    lea     rax, [rel moe_pt]
    lea     rdx, [r14 + rcx]
    mov     edi, [rax + rdx*4]
    push    rcx
    push    rcx
    call    moe_tbuf
    pop     rcx
    pop     rcx
    add     rax, [rel q35b_off + 1*8]
    lea     rdx, [rel q35b_x]
    mov     [rdx + rcx*8], rax
    mov     rax, rcx
    imul    rax, [rbp + MJ_F]
    lea     rdx, [rel moe_bgu]
    lea     rax, [rdx + rax*8]
    lea     rdx, [rel q35b_out]
    mov     [rdx + rcx*8], rax
    inc     rcx
    cmp     rcx, r13
    jb      .ex_in
    mov     rdi, [rbp + MJ_TGU]
    call    matmul_set_wq4
    mov     rdi, r12
    imul    rdi, [rbp + MJ_F]
    imul    rdi, [rbp + MJ_RSGU]
    add     rdi, [rbp + MJ_EGU]         ; gate rows e * F
    mov     rsi, [rbp + MJ_F]
    mov     rdx, [rbp + MJ_DIM]
    xor     ecx, ecx
    call    q35b_bmm
    mov     dword [rel q35b_noq], 1     ; up: the same inputs
    mov     rdi, r12
    add     rdi, [rbp + MJ_E]
    imul    rdi, [rbp + MJ_F]
    imul    rdi, [rbp + MJ_RSGU]
    add     rdi, [rbp + MJ_EGU]         ; up rows (E + e) * F
    mov     rsi, [rbp + MJ_F]
    mov     rdx, [rbp + MJ_DIM]
    mov     rcx, [rbp + MJ_F]
    shl     rcx, 2                      ; F floats further on
    call    q35b_bmm
    mov     dword [rel q35b_noq], 0
    ; h_i = silu(gate_i) * up_i; inputs h, outputs moe_by[i]
    xor     ecx, ecx
.ex_h:
    push    rcx
    push    rcx
    mov     rdi, rcx
    imul    rdi, [rbp + MJ_F]
    lea     rax, [rel moe_bgu]
    lea     rdi, [rax + rdi*8]
    lea     rax, [rel q35b_x]
    mov     [rax + rcx*8], rdi
    mov     rax, rcx
    imul    rax, [rbp + MJ_DIM]
    lea     rdx, [rel moe_by]
    lea     rax, [rdx + rax*4]
    lea     rdx, [rel q35b_out]
    mov     [rdx + rcx*8], rax
    mov     rdx, [rbp + MJ_F]
    lea     rsi, [rdi + rdx*4]
    call    silu_mul_avx2
    pop     rcx
    pop     rcx
    inc     rcx
    cmp     rcx, r13
    jb      .ex_h
    mov     rdi, [rbp + MJ_TDN]
    call    matmul_set_wq4
    mov     rdi, r12
    imul    rdi, [rbp + MJ_RSDN]
    add     rdi, [rbp + MJ_EDN]
    mov     rsi, [rbp + MJ_DIM]
    mov     rdx, [rbp + MJ_F]
    xor     ecx, ecx
    call    q35b_bmm
    ; acc_t = fma(w, y_i, acc_t)
    mov     r8, [rbp + MJ_DIM]
    shl     r8, 2                       ; bytes of a row
    lea     r9, [rel moe_by]
    xor     ecx, ecx
.ex_acc:
    lea     rax, [rel moe_pt]
    lea     rdx, [r14 + rcx]
    mov     esi, [rax + rdx*4]          ; t
    lea     rax, [rel moe_pw]
    mov     eax, [rax + rdx*4]
    lea     rdx, [rel moe_bw]
    vbroadcastss ymm1, [rdx + rax*4]    ; w
    imul    rsi, r8
    lea     rax, [rel moe_bacc]
    add     rsi, rax                    ; acc_t
    xor     eax, eax
.ex_row:
    vmovups ymm0, [rsi + rax]
    vfmadd231ps ymm0, ymm1, [r9 + rax]
    vmovups [rsi + rax], ymm0
    add     rax, 32
    cmp     rax, r8
    jb      .ex_row
    add     r9, r8
    inc     rcx
    cmp     rcx, r13
    jb      .ex_acc
.ex_next:
    inc     r12
    cmp     r12, [rbp + MJ_E]
    jb      .ex
    mov     [rel q35b_n], r15
    mov     dword [rel q35b_qmain], 0
    xor     edi, edi
    call    matmul_set_wq4

    ; d. xb_t = fma(gs_t, s_t, acc_t)
    mov     r8, [rbp + MJ_DIM]
    shl     r8, 2
    xor     r12d, r12d
.out:
    mov     rdi, r12
    call    moe_tbuf
    add     rax, [rel q35b_off + 1*8]   ; xb_t
    lea     rdx, [rel moe_bgs]
    vbroadcastss ymm2, [rdx + r12*4]
    mov     rsi, r12
    imul    rsi, r8
    lea     rcx, [rel moe_bacc]
    lea     rdx, [rel moe_bsh]
    add     rcx, rsi
    add     rdx, rsi
    xor     esi, esi
.out_row:
    vmovups ymm0, [rcx + rsi]
    vfmadd231ps ymm0, ymm2, [rdx + rsi]
    vmovups [rax + rsi], ymm0
    add     rsi, 32
    cmp     rsi, r8
    jb      .out_row
    inc     r12
    cmp     r12, r15
    jb      .out
.ret:
    vzeroupper
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; moe_tbuf(rdi = t) -> rax = token t's buffers (q35b). Leaf.
moe_tbuf:
    mov     rax, rdi
    imul    rax, [rel q35b_tsz]
    add     rax, [rel q35b_buf]
    ret

; moe_brt_range(rdi = i0, rsi = i1) (tp_run): items [i0, i1) of moe_chunk's
; router job: i < T * E: logit e = i % E of token t = i / E into moe_blog[i];
; else token i - T * E's shared-gate dot into moe_bshd
moe_brt_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbp, [rel moe_j]
    mov     rbx, rdi
    mov     r12, rsi
    mov     r15, [rel q35b_n]
    imul    r15, [rbp + MJ_E]           ; T * E
.lp:
    cmp     rbx, r12
    jae     .done
    mov     rax, rbx
    cmp     rax, r15
    jae     .shg
    xor     edx, edx
    div     qword [rbp + MJ_E]          ; rax = t, rdx = e
    mov     r13, rdx
    mov     rdi, rax
    call    moe_tbuf
    mov     rsi, rax
    add     rsi, [rel q35b_off + 1*8]
    mov     rdx, [rbp + MJ_DIM]
    mov     rdi, r13
    imul    rdi, rdx
    shl     rdi, 2
    add     rdi, [rbp + MJ_ROUTER]
    call    dot_f32_avx2
    lea     rax, [rel moe_blog]
    vmovss  [rax + rbx*4], xmm0
    inc     rbx
    jmp     .lp
.shg:
    sub     rax, r15
    mov     r13, rax
    mov     rdi, rax
    call    moe_tbuf
    mov     rsi, rax
    add     rsi, [rel q35b_off + 1*8]
    mov     rdi, [rbp + MJ_SHG]
    mov     rdx, [rbp + MJ_DIM]
    call    dot_f32_avx2
    lea     rax, [rel moe_bshd]
    vmovss  [rax + r13*4], xmm0
    inc     rbx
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

%if MOE_PJ
; ----------------------------------------------------------------------------
; moe_pj_ok -> eax = 1 when moe_pj takes the chunk's experts: a pool of
; MOE_PJ_MIN threads or more (with fewer the dispatches it saves are worth
; less than the per-expert path's kernels: on Sapphire Rapids it read prompts
; 2-10% slower at 1 and 2 threads, as fast at 4), AVX-512 VNNI, at
; most MOE_PMAX pairs, dim a multiple of 128, and both expert matrices on a
; kernel that takes a range of batch slots (moe_pj_t). Fast mode's Q4_K chunks
; (q4kf: inputs quantized per 256, tables per 16 tokens) stay per expert.
; ----------------------------------------------------------------------------
%define MOE_PJ_MIN      4
moe_pj_ok:
    push    rbx
    lea     rbx, [rel moe_j]
    xor     eax, eax
    cmp     qword [rel tp_n_threads], MOE_PJ_MIN
    jb      .ret
    cmp     dword [rel g_q8vnni], 0
    je      .ret
    mov     rcx, [rel q35b_n]
    imul    rcx, [rbx + MJ_K]
    cmp     rcx, MOE_PMAX
    ja      .ret
    test    qword [rbx + MJ_DIM], 127
    jnz     .ret
    mov     rdi, [rbx + MJ_DIM]
    mov     rsi, [rbx + MJ_TGU]
    call    moe_pj_t
    test    eax, eax
    jz      .ret
    mov     rdi, [rbx + MJ_F]
    mov     rsi, [rbx + MJ_TDN]
    call    moe_pj_t
.ret:
    pop     rbx
    ret

; moe_pj_t(rdi = K, rsi = type) -> eax = 1: Q8_0 with K a multiple of 128
; (q8f_vnni_tr), or Q4_K with K a multiple of 256 that q35b_bmm would not
; read on q4kf (q4ke_tr). Leaf.
moe_pj_t:
    xor     eax, eax
    test    rsi, rsi
    jnz     .q4k
    test    edi, 127
    jnz     .no
    inc     eax
    ret
.q4k:
    cmp     rsi, 2
    jne     .no
    test    edi, 255
    jnz     .no
    cmp     dword [rel g_q35f_on], 0
    je      .yes
    cmp     dword [rel g_q35vnni], 0
    je      .yes
    cmp     dword [rel g_q4kf_off], 0
    jne     .yes
    cmp     rdi, PREFILL_MAX_K
    jbe     .no
.yes:
    mov     eax, 1
.no:
    ret

; ----------------------------------------------------------------------------
; moe_pj: steps c and d of moe_chunk (the pairs grouped by expert: moe_cnt,
; moe_off, moe_pt, moe_pw) as three pool jobs:
;   1. each pair's x quantized into batch slot MOE_SX + pair (moe_pq_range)
;   2. (expert with tokens, block of 32 gate | up rows): the block's gate and
;      up rows on the expert's pairs (one kernel call each, the pairs a range
;      of slots), h = silu(gate) * up of the block quantized as that block of
;      slot MOE_SH + pair (moe_pgu_range)
;   3. blocks of R output rows (R = 64, halved down to 16 while dim / R
;      gives fewer than 4 items a thread): acc_t = 0, then for each expert
;      with tokens in ascending id its R down rows on its pairs' h and
;      acc_t = fma(w, y, acc_t); then xb_t = fma(gs_t, s_t, acc_t)
;      (moe_pdn_range)
; Each row is the batched kernel's row for that slot, whose bytes are the
; 1-token row's; a block of 32 quantizes on its own, so h's codes are the
; whole vector's; acc_t takes its experts in ascending id from 0: each token
; gets moe_ffn's bytes, whatever the thread count or R.
; ----------------------------------------------------------------------------
moe_pj:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbp, [rel moe_j]
    ; the experts with tokens, in ascending id
    lea     r8, [rel moe_cnt]
    lea     r9, [rel moe_act]
    xor     eax, eax
    xor     ecx, ecx
.act:
    cmp     dword [r8 + rax*4], 0
    je      .act_n
    mov     [r9 + rcx*4], eax
    inc     rcx
.act_n:
    inc     rax
    cmp     rax, [rbp + MJ_E]
    jb      .act
    mov     [rbp + MJ_NA], rcx
    lea     rax, [rel q8f_vnni_tr]
    lea     rdx, [rel q4ke_tr]
    cmp     qword [rbp + MJ_TGU], 0
    cmovne  rax, rdx
    mov     [rbp + MJ_FGU], rax
    lea     rax, [rel q8f_vnni_tr]
    cmp     qword [rbp + MJ_TDN], 0
    cmovne  rax, rdx
    mov     [rbp + MJ_FDN], rax

    ; 1. x of each pair into its slot
    mov     rsi, [rel q35b_n]
    imul    rsi, [rbp + MJ_K]
    lea     rdi, [rel moe_pq_range]
    call    tp_run

    ; 2. gate | up (moe_pgu[pair]: gate F, then up F) and h
    mov     rax, [rbp + MJ_F]
    shl     rax, 3
    mov     [rel q8b_out_stride], rax
    mov     rsi, [rbp + MJ_F]
    shr     rsi, 5
    imul    rsi, [rbp + MJ_NA]
    lea     rdi, [rel moe_pgu_range]
    call    tp_run

    ; 3. down, the fma chain, the shared expert
    mov     rcx, [rel tp_n_threads]
    shl     rcx, 2                      ; at least 4 items a thread
    mov     r8d, 64
.r:
    cmp     r8, 16
    jbe     .r_ok
    mov     rax, [rbp + MJ_DIM]
    xor     edx, edx
    div     r8
    test    rdx, rdx
    jnz     .r_half
    cmp     rax, rcx
    jae     .r_ok
.r_half:
    shr     r8, 1
    jmp     .r
.r_ok:
    mov     [rbp + MJ_DRB], r8
    mov     rax, [rbp + MJ_DIM]
    shl     rax, 2
    mov     [rel q8b_out_stride], rax
    mov     rax, [rbp + MJ_DIM]
    xor     edx, edx
    div     r8
    mov     rsi, rax
    lea     rdi, [rel moe_pdn_range]
    call    tp_run
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; moe_slot(rdi = batch slot) -> rax its codes, rdx its block scales, rcx its
; block sums, r8 its blocks' xc totals. Leaf.
moe_slot:
    imul    rax, rdi, Q8B_XQ_STRIDE
    lea     rdx, [rel q8b_xq]
    add     rax, rdx
    imul    r8, rdi, Q8B_XS_STRIDE
    lea     rdx, [rel q8b_xs]
    add     rdx, r8
    lea     rcx, [rel q8b_xsum]
    add     rcx, r8
    lea     r9, [rel q8f_xcs]
    add     r8, r9
    ret

; moe_pq_range(rdi = i0, rsi = i1) (tp_run): pairs [i0, i1): the token's xb
; quantized into slot MOE_SX + pair (codes, scales, block sums), and for Q8_0
; gate | up rows the blocks' xc totals (q8v_prep, q8f_xcs_prep), as
; q8v_quant writes them
moe_pq_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r14, rsp
    sub     rsp, 2 * MOE_BDIM
    and     rsp, -64                    ; xc, se of the vector
    lea     rbp, [rel moe_j]
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    cmp     rbx, r12
    jae     .done
    lea     rax, [rel moe_pt]
    mov     edi, [rax + rbx*4]
    call    moe_tbuf
    add     rax, [rel q35b_off + 1*8]
    mov     r15, rax                    ; xb of the pair's token
    lea     r13, [rbx + MOE_SX]
    mov     rdi, r13
    call    moe_slot
    mov     rdi, r15
    mov     rsi, [rbp + MJ_DIM]
    mov     r8, rcx
    mov     rcx, rdx
    mov     rdx, rax
    call    quantize_x_q8_0_to
    cmp     qword [rbp + MJ_TGU], 0
    jne     .next
    mov     rdi, r13
    call    moe_slot
    push    r8
    push    r8
    mov     rdi, rax
    mov     rsi, rdx
    lea     rdx, [rsp + 16]
    lea     rcx, [rsp + 16 + MOE_BDIM]
    mov     r8, [rbp + MJ_DIM]
    call    q8v_prep
    pop     rsi
    pop     rsi                         ; xc totals
    mov     rdi, rsp
    mov     rdx, [rbp + MJ_DIM]
    call    q8f_xcs_prep
.next:
    inc     rbx
    jmp     .lp
.done:
    mov     rsp, r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; moe_pgu_range(rdi = i0, rsi = i1) (tp_run): items [i0, i1) of moe_pj's job
; 2. Item i: expert e = moe_act[i / (F / 32)], block b = i % (F / 32): its
; gate rows [32 b, 32 b + 32) and its up rows the same, on its pairs' slots
; [MOE_SX + off, MOE_SX + off + n), into moe_pgu[pair]; then per pair h =
; silu(gate) * up of the block quantized as block b of slot MOE_SH + pair
; (and its xc total for Q8_0 down rows)
%define PG_TR           0               ; the pairs' slots: t0 | t1 << 32
%define PG_P1           8               ; pair end
%define PG_SP           16
%define PG_TMP          64              ; an h block's xc (32 B), se (32 B)
%define PG_FRAME        128
moe_pgu_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, PG_FRAME
    and     rsp, -64
    mov     [rsp + PG_SP], rax
    lea     rbp, [rel moe_j]
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    cmp     rbx, r12
    jae     .done
    mov     rcx, [rbp + MJ_F]
    shr     rcx, 5                      ; blocks an expert
    mov     rax, rbx
    xor     edx, edx
    div     rcx
    mov     r14, rdx                    ; b
    lea     rcx, [rel moe_act]
    mov     r13d, [rcx + rax*4]         ; e
    lea     rcx, [rel moe_off]
    mov     r15d, [rcx + r13*4]         ; first pair
    lea     rcx, [rel moe_cnt]
    mov     eax, [rcx + r13*4]
    add     rax, r15
    mov     [rsp + PG_P1], rax
    lea     rcx, [r15 + MOE_SX]
    add     rax, MOE_SX
    shl     rax, 32
    or      rax, rcx
    mov     [rsp + PG_TR], rax
    ; gate rows e F + 32 b ..; the kernel writes slot s, row r at out + s * 8F
    ; + r * 4: out = moe_pgu - MOE_SX * 8F - e F * 4 puts them at moe_pgu[s -
    ; MOE_SX] + (r - e F) * 4
    mov     rax, [rbp + MJ_F]
    imul    rax, r13                    ; e F
    mov     r8, r14
    shl     r8, 5
    add     r8, rax
    lea     r9, [r8 + 32]
    lea     rdx, [rel moe_pgu]
    shl     rax, 2
    sub     rdx, rax
    mov     rax, [rbp + MJ_F]
    shl     rax, 3
    imul    rax, rax, MOE_SX
    sub     rdx, rax
    mov     rdi, [rbp + MJ_EGU]
    mov     rsi, [rsp + PG_TR]
    mov     rcx, [rbp + MJ_DIM]
    call    [rbp + MJ_FGU]
    ; up rows (E + e) F + 32 b .., F floats on
    mov     rax, [rbp + MJ_E]
    add     rax, r13
    imul    rax, [rbp + MJ_F]           ; (E + e) F
    mov     r8, r14
    shl     r8, 5
    add     r8, rax
    lea     r9, [r8 + 32]
    lea     rdx, [rel moe_pgu]
    shl     rax, 2
    sub     rdx, rax
    mov     rax, [rbp + MJ_F]
    lea     rdx, [rdx + rax*4]
    shl     rax, 3
    imul    rax, rax, MOE_SX
    sub     rdx, rax
    mov     rdi, [rbp + MJ_EGU]
    mov     rsi, [rsp + PG_TR]
    mov     rcx, [rbp + MJ_DIM]
    call    [rbp + MJ_FGU]
.h:
    cmp     r15, [rsp + PG_P1]
    jae     .next
    call    .hblk                       ; rdi = the pair's gate of block b
    mov     rsi, [rbp + MJ_F]
    lea     rsi, [rdi + rsi*4]          ; its up
    mov     edx, 32
    call    silu_mul_avx2
    lea     rdi, [r15 + MOE_SH]
    call    moe_slot
    mov     r9, r14
    shl     r9, 5
    add     rax, r9                     ; codes of block b
    lea     rdx, [rdx + r14*4]          ; its scale
    lea     rcx, [rcx + r14*4]          ; its sum
    mov     r8, rcx
    mov     rcx, rdx
    mov     rdx, rax
    call    .hblk
    mov     esi, 32
    call    quantize_x_q8_0_to
    cmp     qword [rbp + MJ_TDN], 0
    jne     .h_next
    lea     rdi, [r15 + MOE_SH]
    call    moe_slot
    mov     r9, r14
    shl     r9, 5
    lea     rdi, [rax + r9]             ; codes of block b
    lea     rsi, [rdx + r14*4]          ; its scale
    lea     rdx, [rsp + PG_TMP]
    lea     rcx, [rsp + PG_TMP + 32]
    mov     r8d, 32
    call    q8v_prep
    lea     rdi, [r15 + MOE_SH]
    call    moe_slot
    lea     rsi, [r8 + r14*4]           ; its xc total
    lea     rdi, [rsp + PG_TMP]
    mov     edx, 32
    call    q8f_xcs_prep
.h_next:
    inc     r15
    jmp     .h
.next:
    inc     rbx
    jmp     .lp
.done:
    vzeroupper
    mov     rsp, [rsp + PG_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
; .hblk -> rdi = moe_pgu[r15] + 32 r14 floats (pair r15's gate of block r14)
.hblk:
    mov     rdi, r15
    imul    rdi, [rbp + MJ_F]
    lea     r9, [rel moe_pgu]
    lea     rdi, [r9 + rdi*8]
    mov     r9, r14
    shl     r9, 7
    add     rdi, r9
    ret

; moe_pdn_range(rdi = i0, rsi = i1) (tp_run): output row blocks [i0, i1) of
; MJ_DRB rows: acc_t = 0 on them; for each expert with tokens in ascending id
; its down rows of the block on its pairs' h (slots MOE_SH + off ..) into
; moe_py[pair], then acc_t = fma(w, y, acc_t) for each of its pairs; then
; xb_t = fma(gs_t, s_t, acc_t). moe_ffn's fma chain, row for row.
%define PD_C0           0               ; byte offset of the block's first row
%define PD_A            8               ; index in moe_act
%define PD_P1           16              ; pair end
%define PD_SP           24
%define PD_FRAME        64
moe_pdn_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, PD_FRAME
    and     rsp, -64
    mov     [rsp + PD_SP], rax
    lea     rbp, [rel moe_j]
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    cmp     rbx, r12
    jae     .done
    mov     r13, rbx
    imul    r13, [rbp + MJ_DRB]         ; r0
    lea     rax, [r13*4]
    mov     [rsp + PD_C0], rax
    ; acc_t = 0 on the block's rows
    mov     r8, [rbp + MJ_DRB]
    shl     r8, 2
    xor     ecx, ecx
.z:
    cmp     rcx, [rel q35b_n]
    jae     .z_done
    mov     rdi, rcx
    imul    rdi, [rbp + MJ_DIM]
    lea     rax, [rel moe_bacc]
    lea     rdi, [rax + rdi*4]
    add     rdi, [rsp + PD_C0]
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.z8:
    vmovups [rdi + rax], ymm0
    add     rax, 32
    cmp     rax, r8
    jb      .z8
    inc     rcx
    jmp     .z
.z_done:
    mov     qword [rsp + PD_A], 0
.ex:
    mov     rax, [rsp + PD_A]
    cmp     rax, [rbp + MJ_NA]
    jae     .out
    lea     rcx, [rel moe_act]
    mov     r14d, [rcx + rax*4]         ; e
    lea     rcx, [rel moe_off]
    mov     r15d, [rcx + r14*4]         ; first pair
    lea     rcx, [rel moe_cnt]
    mov     eax, [rcx + r14*4]
    add     rax, r15
    mov     [rsp + PD_P1], rax
    lea     rsi, [rax + MOE_SH]
    shl     rsi, 32
    lea     rcx, [r15 + MOE_SH]
    or      rsi, rcx                    ; the pairs' h slots
    mov     rdi, r14
    imul    rdi, [rbp + MJ_RSDN]
    add     rdi, [rbp + MJ_EDN]         ; the expert's down rows
    mov     rax, [rbp + MJ_DIM]
    shl     rax, 2
    imul    rax, rax, MOE_SH
    lea     rdx, [rel moe_py]
    sub     rdx, rax                    ; slot s, row r at moe_py[s - MOE_SH] + r * 4
    mov     rcx, [rbp + MJ_F]
    mov     r8, r13
    mov     r9, r13
    add     r9, [rbp + MJ_DRB]
    call    [rbp + MJ_FDN]
.acc:
    cmp     r15, [rsp + PD_P1]
    jae     .ex_next
    lea     rax, [rel moe_pw]
    mov     eax, [rax + r15*4]
    lea     rcx, [rel moe_bw]
    vbroadcastss ymm1, [rcx + rax*4]    ; w
    lea     rax, [rel moe_pt]
    mov     eax, [rax + r15*4]          ; t
    imul    rax, [rbp + MJ_DIM]
    lea     rcx, [rel moe_bacc]
    lea     rdi, [rcx + rax*4]
    add     rdi, [rsp + PD_C0]          ; acc_t
    mov     rax, r15
    imul    rax, [rbp + MJ_DIM]
    lea     rcx, [rel moe_py]
    lea     rsi, [rcx + rax*4]
    add     rsi, [rsp + PD_C0]          ; y
    mov     rdx, [rbp + MJ_DRB]
    shl     rdx, 2
    xor     eax, eax
.acc8:
    vmovups ymm0, [rdi + rax]
    vfmadd231ps ymm0, ymm1, [rsi + rax]
    vmovups [rdi + rax], ymm0
    add     rax, 32
    cmp     rax, rdx
    jb      .acc8
    inc     r15
    jmp     .acc
.ex_next:
    inc     qword [rsp + PD_A]
    jmp     .ex
.out:
    ; xb_t = fma(gs_t, s_t, acc_t)
    xor     r15d, r15d
.o:
    cmp     r15, [rel q35b_n]
    jae     .next
    mov     rdi, r15
    call    moe_tbuf
    add     rax, [rel q35b_off + 1*8]
    add     rax, [rsp + PD_C0]          ; xb_t at the block
    lea     rcx, [rel moe_bgs]
    vbroadcastss ymm2, [rcx + r15*4]
    mov     rsi, r15
    imul    rsi, [rbp + MJ_DIM]
    shl     rsi, 2
    add     rsi, [rsp + PD_C0]
    lea     rcx, [rel moe_bacc]
    add     rcx, rsi
    lea     rdx, [rel moe_bsh]
    add     rdx, rsi
    mov     r8, [rbp + MJ_DRB]
    shl     r8, 2
    xor     esi, esi
.o8:
    vmovups ymm0, [rcx + rsi]
    vfmadd231ps ymm0, ymm2, [rdx + rsi]
    vmovups [rax + rsi], ymm0
    add     rsi, 32
    cmp     rsi, r8
    jb      .o8
    inc     r15
    jmp     .o
.next:
    inc     rbx
    jmp     .lp
.done:
    vzeroupper
    mov     rsp, [rsp + PD_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif
%endif

section .data
align 8
moe_dsign:      dq 0x8000000000000000
moe_ninf:       dd 0xFF800000

section .bss
alignb 8
q35_moe_e:      resd 1                  ; experts per layer (0: a dense FFN)
q35_moe_k:      resd 1                  ; experts per token
q35_moe_f:      resd 1                  ; width of an expert
q35_tiled:      resd 1                  ; 1: value head h reads key head h % Hk (GGUF)
alignb 8
q35_moe_dump_fd: resq 1                 ; --dump-experts file, 0: none
q35_moe_wt:     resb 2 * MODEL_MAX_LAYERS ; per layer: types of slots 14, 15 (0 Q8_0, 2 Q4_K)
alignb 64
moe_j:          resb MJ_SIZE
moe_xp:         resb XP_KF + 32
moe_kf:         resd 1                  ; 1: this token's Q4_K rows on q4kf (MOE_KF)
moe_logit:      resd MOE_MAX_E
moe_lv:         resd MOE_MAX_K          ; the top-k list: logits, slots' experts (rank order)
moe_sel:        resd MOE_MAX_K
moe_w:          resd MOE_MAX_K          ; weights (rank order)
moe_ord:        resd MOE_MAX_K          ; slots in ascending expert id
moe_s:          resd 1
moe_gs:         resd 1                  ; the shared expert's gate
alignb 64
moe_gu:         resb 4 * 2 * MOE_MAX_F * MOE_MAX_K
moe_y:          resb 4 * MODEL_MAX_K * (MOE_MAX_K + 1)
moe_xq:         resb MOE_NXP * MOE_XQB  ; activation slots (32-byte aligned codes)

%if Q35B
alignb 8
moe_bl:         resq 1                  ; moe_chunk: the layer
moe_blog:       resd PREFILL_BATCH_MAX * MOE_MAX_E ; router logits per token
moe_bshd:       resd PREFILL_BATCH_MAX  ; shared-gate dots, then the gates
moe_bgs:        resd PREFILL_BATCH_MAX
moe_bsel:       resd PREFILL_BATCH_MAX * MOE_MAX_K ; routes: ids, weights (rank order)
moe_bw:         resd PREFILL_BATCH_MAX * MOE_MAX_K
moe_pt:         resd PREFILL_BATCH_MAX * MOE_MAX_K ; pairs by expert: token, index in moe_bw
moe_pw:         resd PREFILL_BATCH_MAX * MOE_MAX_K
moe_cnt:        resd MOE_MAX_E
moe_off:        resd MOE_MAX_E
moe_fill:       resd MOE_MAX_E
alignb 64
moe_bacc:       resb 4 * MOE_BDIM * PREFILL_BATCH_MAX ; the experts' sums
moe_bsh:        resb 4 * MOE_BDIM * PREFILL_BATCH_MAX ; the shared expert's outputs
moe_by:         resb 4 * MOE_BDIM * PREFILL_BATCH_MAX ; an expert's down outputs
moe_bgu:        resb 4 * 2 * MOE_MAX_F * PREFILL_BATCH_MAX ; an expert's gate | up outputs
%if MOE_PJ
moe_act:        resd MOE_MAX_E          ; moe_pj: the experts with tokens, ascending
alignb 64
moe_pgu:        resb 4 * 2 * MOE_MAX_F * MOE_PMAX ; ... per pair: gate F, then up F
moe_py:         resb 4 * MOE_BDIM * MOE_PMAX    ; ... per pair: its expert's down rows
%endif
%endif

section .text

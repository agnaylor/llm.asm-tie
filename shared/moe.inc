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
%define MOE_MAX_E       256             ; limits (gguf.asm refuses more, as aarch64/gguf.s)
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
%define MJ_SIZE         192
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
%endif

section .text

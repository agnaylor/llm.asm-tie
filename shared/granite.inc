; ============================================================================
; granite.inc -- Granite 4.0-H (GGUF granitehybrid: micro, 1b, 350m), the
; Mamba-2 layers of the default Linux build; included by transformer.asm.
; The x86 side of aarch64/transformer.s mamba2_layer, ssm_conv_one,
; ssm_post_one and mamba_heads_range, operation for operation, so exact mode
; gives the ARM engine's bytes.
;
; The image (gguf.asm gg_walk) has every layer in the .asmbin layout: the
; norms, q | k | v and attn_output (unwritten in a Mamba-2 layer), the FFN,
; then a Mamba-2 layer's own tensors at the addresses of g_gh_lt. The
; attention layers and every layer's FFN run in transformer_forward as a
; granite file's do (no RoPE: AF_NO_ROPE); a Mamba-2 layer calls gh_mamba
; between its input norm and the residual add:
;
;   [z | xBC | dt] = W_in xb
;   xBC = silu(conv4(xBC) + conv_b)              (the layer's 3-row history)
;   per head h (a pool job; heads are independent): g = h / (H / G),
;     in f64: v = dt_h + dt_bias_h; sp = v > 20 ? v : log(1 + exp(v));
;             dt = (float)sp; dA = (float)exp((double)dt * A_h)
;     ssm_scan_head(S[ord][h], x_h, B_g, C_g, y_h, P, N, dA, dt, D_h)
;   z = rmsnorm per group of inner / G (silu(z) * y) * norm_w  (the file's eps)
;   xb = W_out z
;
; The state S [n_ssm][H][N][P] f32 and the conv history [n_ssm][3][C] are
; one mapping (gh_setup, once per model), cleared at position 0. One
; sequence: prompts go through transformer_forward token by token, which is
; what the ARM engine's prompt chunks equal byte for byte.
; ============================================================================

extern g_gh_on
extern g_gh_lt
extern g_gh_nssm
extern g_gh_ready
extern g_gh_h
extern g_gh_p
extern g_gh_n
extern g_gh_g
extern g_gh_inner
extern g_gh_c
extern g_gh_gsize
extern g_gh_eps
extern conv4_step_avx2
extern conv4_step_ld
extern ssm_scan_head
extern exp_f64
extern log_f64
extern tp_run

section .text

; gh_setup: once per model (g_gh_ready): state, conv history, projection
; output [inner + C + H], y [inner], ones [C]. -> eax = 0, or -1: no memory.
gh_setup:
    push    rbx
    mov     rax, [rel g_gh_nssm]
    imul    rax, [rel g_gh_h]
    imul    rax, [rel g_gh_p]
    imul    rax, [rel g_gh_n]
    shl     rax, 2                      ; state
    mov     rcx, [rel g_gh_nssm]
    imul    rcx, [rel g_gh_c]
    imul    rcx, rcx, 12                ; conv history: 3 rows
    add     rax, rcx
    add     rax, 63
    and     rax, -64
    mov     [rel gh_zbytes], rax        ; cleared at position 0
    mov     rbx, rax
    mov     rax, [rel g_gh_inner]
    add     rax, [rel g_gh_c]
    add     rax, [rel g_gh_h]
    lea     rax, [rax*4 + 63]
    and     rax, -64
    mov     [rel gh_szp], rax           ; a projection row
    imul    rax, rax, PREFILL_BATCH_MAX
    add     rbx, rax
    mov     rax, [rel g_gh_inner]
    shl     rax, 2                      ; a y row (inner * 4: a multiple of 128)
    imul    rax, rax, PREFILL_BATCH_MAX
    add     rbx, rax
    mov     rax, [rel g_gh_c]
    shl     rax, 2
    add     rbx, rax                    ; ones
    mov     rdi, rbx
    mov     [rel gh_bytes], rbx
    call    sys_mmap_anon
    test    rax, rax
    js      .oom
    mov     [rel gh_mem], rax
    mov     [rel gh_state], rax
    mov     rcx, [rel g_gh_nssm]
    imul    rcx, [rel g_gh_h]
    imul    rcx, [rel g_gh_p]
    imul    rcx, [rel g_gh_n]
    lea     rcx, [rax + rcx*4]
    mov     [rel gh_conv], rcx
    add     rax, [rel gh_zbytes]
    mov     [rel gh_proj], rax          ; PREFILL_BATCH_MAX rows of each: a prompt
    mov     rcx, [rel gh_szp]           ; chunk's tokens (row 0: one token)
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rel gh_y], rax
    mov     rcx, [rel g_gh_inner]
    shl     rcx, 2
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rel gh_ones], rax
    mov     rcx, [rel g_gh_c]
    mov     edx, 0x3F800000             ; 1.0
.one:
    mov     [rax], edx
    add     rax, 4
    dec     rcx
    jnz     .one
    mov     dword [rel g_gh_ready], 1
    xor     eax, eax
    pop     rbx
    ret
.oom:
    mov     eax, -1
    pop     rbx
    ret

; gh_begin(rsi = pos): before a token (transformer_forward): the buffers once
; per model, the state cleared at position 0. Keeps rdi, rsi, rdx.
gh_begin:
    push    rdi
    push    rsi
    push    rdx
    cmp     dword [rel g_gh_ready], 0
    jne     .ready
    call    gh_setup
    test    eax, eax
    jnz     .oom
.ready:
    cmp     qword [rsp + 8], 0
    jne     .ret
    mov     rdi, [rel gh_state]
    mov     rcx, [rel gh_zbytes]
    shr     rcx, 3
    xor     eax, eax
    rep     stosq
.ret:
    pop     rdx
    pop     rsi
    pop     rdi
    ret
.oom:
    mov     eax, 1                      ; write(2, ...), exit(1)
    mov     edi, 2
    lea     rsi, [rel gh_e_mem]
    mov     edx, gh_e_mem_len
    syscall
    mov     eax, 60
    mov     edi, 1
    syscall

; ----------------------------------------------------------------------------
; gh_mamba(rdi = the layer's g_gh_lt entry): the Mamba-2 mixer of one token.
; In: buf_xb = the normed input. Out: buf_xb = W_out z (the caller adds the
; residual).
; ----------------------------------------------------------------------------
gh_mamba:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
%if Q4_ON
    movzx   edi, byte [r12 + GHL_WT]
    call    matmul_set_wq4
%endif
    mov     rdi, [r12 + GHL_WIN]        ; [z | xBC | dt] = W_in xb
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rel gh_proj]
    mov     rcx, [rel g_gh_inner]
    add     rcx, [rel g_gh_c]
    add     rcx, [rel g_gh_h]
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0

    ; xBC = silu(conv4(xBC) + b), the layer's history
    mov     r13, [rel gh_proj]
    mov     rax, [rel g_gh_inner]
    lea     r13, [r13 + rax*4]          ; xBC
    mov     r14, [rel g_gh_c]
    mov     eax, [r12 + GHL_ORD]
    imul    rax, r14
    imul    rax, rax, 12
    mov     rsi, [rel gh_conv]
    add     rsi, rax
    mov     rdi, r13
    mov     rdx, [r12 + GHL_CONV]
    mov     rcx, r14
    call    conv4_step_avx2
    mov     rdi, r13
    mov     rsi, [r12 + GHL_CB]
    mov     rdx, r14
    call    vec_add_avx2
    mov     rdi, r13
    mov     rsi, [rel gh_ones]
    mov     rdx, r14
    call    silu_mul_avx2

    ; the heads on the pool
    mov     [rel gh_job], r12
    mov     qword [rel gh_bn], 1
    lea     rdi, [rel gh_heads_range]
    mov     rsi, [rel g_gh_h]
    call    tp_run

    ; z = silu(z) * y, then RMSNorm per group, times the norm weights
    mov     rdi, [rel gh_proj]
    mov     rsi, [rel gh_y]
    mov     rdx, [rel g_gh_inner]
    call    silu_mul_avx2
    mov     r13, [rel gh_proj]
    mov     r14, [r12 + GHL_NORM]
    mov     r15, [rel g_gh_g]
.grp:
    mov     rdi, r13
    mov     rsi, r13
    mov     rdx, r14
    mov     rcx, [rel g_gh_gsize]
    vmovd   xmm0, [rel g_gh_eps]
    call    rmsnorm_avx2
    mov     rax, [rel g_gh_gsize]
    lea     r13, [r13 + rax*4]
    lea     r14, [r14 + rax*4]
    dec     r15
    jnz     .grp

%if Q4_ON
    movzx   edi, byte [r12 + GHL_WT + 1]
    call    matmul_set_wq4
%endif
    mov     rdi, [r12 + GHL_WOUT]       ; xb = W_out z
    mov     rsi, [rel gh_proj]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rel g_gh_inner]
    call    tp_matmul_q8_0
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; gh_heads_range(rdi = h0, rsi = h1): heads h0 .. h1 - 1 of the layer in
; gh_job (thread-safe: each head has its own state, x, y). The f64 steps of
; aarch64/transformer.s mamba_heads_range, then ssm_scan_head.
; Frame: [rsp] dt (f32), [rsp + 4] dA (f32).
; ----------------------------------------------------------------------------
gh_heads_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes + 24 + ret: 16-byte aligned
    mov     r12, rdi                    ; h
    mov     r13, rsi                    ; h1
    mov     rbx, [rel gh_job]
.head:
    cmp     r12, r13
    jae     .done
    xor     ebp, ebp                    ; token: each head runs a chunk's in order
.tok:
    mov     r14, [rel gh_szp]
    imul    r14, rbp
    add     r14, [rel gh_proj]
    mov     rax, [rel g_gh_inner]
    lea     r14, [r14 + rax*4]          ; the token's xBC
    mov     r15, rax
    imul    r15, rbp
    shl     r15, 2
    add     r15, [rel gh_y]             ; the token's y
    mov     rax, [rel g_gh_c]           ; dt: the projection's row inner + C + h
    lea     rax, [r14 + rax*4]
    vcvtss2sd xmm0, xmm0, [rax + r12*4]
    mov     rax, [rbx + GHL_DTB]
    vcvtss2sd xmm1, xmm1, [rax + r12*4]
    vaddsd  xmm0, xmm0, xmm1
    vucomisd xmm0, [rel gh_d20]
    ja      .sp                         ; softplus(v) = v (false on NaN)
    vmovsd  xmm1, [rel gh_dm110]        ; below -110: log(1 + exp(v)) is 0 in f64
    vucomisd xmm1, xmm0                 ; (exp_f64 has no range below about -708)
    ja      .sp0
    call    exp_f64
    vaddsd  xmm0, xmm0, [rel gh_d1]
    call    log_f64
    jmp     .sp
.sp0:
    vxorpd  xmm0, xmm0, xmm0
.sp:
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovss  [rsp], xmm0                 ; dt
    vcvtss2sd xmm0, xmm0, xmm0
    mov     rax, [rbx + GHL_A]
    vcvtss2sd xmm1, xmm1, [rax + r12*4]
    vmulsd  xmm0, xmm0, xmm1
    vmovsd  xmm1, [rel gh_dm110]        ; dA: below -110, exp is 0 in f32
    vucomisd xmm1, xmm0
    ja      .da0
    call    exp_f64
    jmp     .da
.da0:
    vxorpd  xmm0, xmm0, xmm0
.da:
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovss  [rsp + 4], xmm0             ; dA

    mov     r9, [rel g_gh_p]            ; P
    mov     r10, [rel g_gh_n]           ; N
    mov     eax, [rbx + GHL_ORD]
    imul    rax, [rel g_gh_h]
    add     rax, r12                    ; ord * H + h
    imul    rax, r9
    imul    rax, r10
    mov     rdi, [rel gh_state]
    lea     rdi, [rdi + rax*4]          ; S
    mov     rax, r12
    imul    rax, r9
    lea     rsi, [r14 + rax*4]          ; x_h
    lea     r8, [r15 + rax*4]           ; y_h
    mov     rax, [rel g_gh_h]
    xor     edx, edx
    div     qword [rel g_gh_g]          ; heads per group
    mov     rcx, rax
    mov     rax, r12
    xor     edx, edx
    div     rcx                         ; g
    imul    rax, r10
    mov     rdx, [rel g_gh_inner]
    add     rax, rdx
    lea     rdx, [r14 + rax*4]          ; B_g
    mov     rax, [rel g_gh_g]
    imul    rax, r10
    lea     rcx, [rdx + rax*4]          ; C_g = B_g + G * N
    vmovss  xmm0, [rsp + 4]
    vmovss  xmm1, [rsp]
    mov     rax, [rbx + GHL_D]
    vmovss  xmm2, [rax + r12*4]
    call    ssm_scan_head
    inc     rbp
    cmp     rbp, [rel gh_bn]
    jb      .tok
    inc     r12
    jmp     .head
.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if PREFILL_BATCHED
; ----------------------------------------------------------------------------
; gh_chunk(rdi = the layer's g_gh_lt entry): a Mamba-2 layer for the bb_n
; tokens of a prompt chunk (transformer_forward_batch, their normed inputs
; quantized in the batch slots). W_in as one batched matmul; the conv, a pool
; job over 32-channel slices, each slice's tokens in order; the heads, each
; over the tokens in order; per token the gated norm, z quantized; W_out as
; one batched matmul into BXB. Each token gets the bytes of gh_mamba.
; ----------------------------------------------------------------------------
gh_chunk:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    mov     [rel gh_job], rdi
    mov     rax, [rel bb_n]
    mov     [rel gh_bn], rax
%if Q4_ON
    movzx   edi, byte [r12 + GHL_WT]
    call    matmul_set_wq4
%endif
    mov     rdi, [r12 + GHL_WIN]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rel gh_proj]
    mov     r9, [rel gh_szp]
    mov     rax, [rel g_gh_inner]
    add     rax, [rel g_gh_c]
    add     rax, [rel g_gh_h]
    call    bb_matmul
    lea     rdi, [rel gh_conv_range]
    mov     rsi, [rel g_gh_c]
    shr     rsi, 5
    call    tp_run
    lea     rdi, [rel gh_heads_range]
    mov     rsi, [rel g_gh_h]
    call    tp_run
    lea     rdi, [rel gh_j_post]
    mov     rsi, [rel bb_n]
    BB_RUN_Q [rel g_gh_inner]
%if Q4_ON
    movzx   edi, byte [r12 + GHL_WT + 1]
    call    matmul_set_wq4
%endif
    mov     rdi, [r12 + GHL_WOUT]
    mov     rcx, [rel g_gh_inner]
    mov     r8, [rbx + CTX_BB_XB]
    mov     r9, [rbx + CTX_DIM]
    shl     r9, 2
    mov     rax, [rbx + CTX_DIM]
    call    bb_matmul
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; gh_conv_range(rdi = s0, rsi = s1): channels 32 s0 .. 32 s1 of the conv, its
; bias and SiLU, for the chunk's tokens in order (gh_conv_one's operations,
; channel by channel)
gh_conv_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, [rel gh_job]
    shl     rdi, 7
    mov     r12, rdi                    ; first channel byte
    shl     rsi, 7
    sub     rsi, rdi
    shr     rsi, 2
    mov     r13, rsi                    ; channels
    test    r13, r13
    jz      .done
    xor     ebp, ebp                    ; token
.tok:
    cmp     rbp, [rel gh_bn]
    jae     .done
    mov     r14, [rel gh_szp]
    imul    r14, rbp
    add     r14, [rel gh_proj]
    mov     rax, [rel g_gh_inner]
    lea     r14, [r14 + rax*4]
    add     r14, r12                    ; the slice of the token's xBC
    mov     r15, [rel g_gh_c]
    mov     eax, [rbx + GHL_ORD]
    imul    rax, r15
    imul    rax, rax, 12
    mov     rsi, [rel gh_conv]
    add     rsi, rax
    add     rsi, r12                    ; the slice of the history
    mov     rdi, r14
    mov     rdx, [rbx + GHL_CONV]
    add     rdx, r12
    mov     rcx, r13
    mov     r8, r15                     ; rows of C channels
    call    conv4_step_ld
    mov     rdi, r14
    mov     rsi, [rbx + GHL_CB]
    add     rsi, r12
    mov     rdx, r13
    call    vec_add_avx2
    mov     rdi, r14
    mov     rsi, [rel gh_ones]
    mov     rdx, r13
    call    silu_mul_avx2
    inc     rbp
    jmp     .tok
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gh_j_post(rdi = b0, rsi = b1): per token z = silu(z) * y, the gated norm per
; group, then z quantized into the token's batch slot (bb_quant)
gh_j_post:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     rbx, [rel gh_job]
.tok:
    cmp     r12, r13
    jae     .done
    mov     r14, [rel gh_szp]
    imul    r14, r12
    add     r14, [rel gh_proj]          ; z
    mov     rsi, [rel g_gh_inner]
    imul    rsi, r12
    shl     rsi, 2
    add     rsi, [rel gh_y]
    mov     rdi, r14
    mov     rdx, [rel g_gh_inner]
    call    silu_mul_avx2
    mov     rbp, r14
    mov     r15, [rbx + GHL_NORM]
    mov     rax, [rel g_gh_g]
    mov     [rsp], rax
.grp:
    mov     rdi, rbp
    mov     rsi, rbp
    mov     rdx, r15
    mov     rcx, [rel g_gh_gsize]
    vmovd   xmm0, [rel g_gh_eps]
    call    rmsnorm_avx2
    mov     rax, [rel g_gh_gsize]
    lea     rbp, [rbp + rax*4]
    lea     r15, [r15 + rax*4]
    dec     qword [rsp]
    jnz     .grp
    mov     rdi, r14
    mov     rsi, [rel g_gh_inner]
    mov     rdx, r12
    call    bb_quant
    inc     r12
    jmp     .tok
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

section .rodata
align 8
gh_d20:     dq 20.0
gh_d1:      dq 1.0
gh_dm110:   dq -110.0
gh_e_mem:   db "error: not enough memory for the Mamba-2 state", 10
gh_e_mem_len equ $ - gh_e_mem

section .bss
alignb 8
gh_mem:         resq 1
gh_bytes:       resq 1
gh_zbytes:      resq 1
gh_szp:         resq 1
gh_state:       resq 1
gh_conv:        resq 1
gh_proj:        resq 1
gh_y:           resq 1
gh_ones:        resq 1
gh_job:         resq 1                  ; gh_mamba / gh_chunk -> the jobs: the layer's entry
gh_bn:          resq 1                  ; ... and the tokens (1, or a prompt chunk's)

section .text

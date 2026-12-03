; ============================================================================
; matmul_fast.inc — fast mode (--fast) Q8_0 kernels, included by matmul.asm
; (Q8V builds: Linux, not AVX1, not Qwen3.5).
;
; Fast mode uses the ARM fast build's arithmetic (aarch64/DESIGN.md, "Exact
; and fast kernels", family A5), so its output has the ARM fast build's bytes.
; Per row and token:
;   T_b   = sum of the block's 32 products w * x, exact (integer)
;   s_b   = fl(ws_b * xs_b)                         (the exact mode's s_b)
;   F[q] += float(T_b) * s_b   (fused), b = 4g + q, for whole 128-byte groups
;   t    += float(T_b) * s_b   (fused), the tail blocks in order (t starts at 0)
;   out   = ((F0 + F1) + (F2 + F3)) + t             (t added even when 0)
; Products are the true signed ones (also for a weight byte -128): the u8
; operand of vpdpbusd is w + 128 (w ^ 0x80) and the accumulator starts at
; xc = -128 * (sum of the 4 x bytes) (q8v_prep); AMX's tdpbssd is s8 x s8.
; Every kernel here runs this per-row sequence, so they give identical bytes
; to each other at any thread count and partitioning.
;
; Kernels:
;   q8f_row     one row, one token, any K (multiple of 32): the reference
;               sequence, also used for rows and tokens the others leave
;   q8f_range   1 token (decode): rows four at a time when K is a multiple
;               of 128 (block totals of 4 rows reduced together), else q8f_row
;   q8f_batch_range  q8b_n tokens: AMX tiles of 16 rows x 16 tokens where
;               the CPU has AMX-INT8 (Sapphire Rapids), else 1 row x 4 tokens
;               at a time with VNNI; leftovers through q8f_row
; ============================================================================

; ----------------------------------------------------------------------------
; Q8F_ROW: one row against one token -> xmm0.
; In: rax = weights, r8 = the row's block scales (fp16 if g_fp16_scales, else
; fp32), r11 = xq, rbp = xs, r12 = xc, r13 = K & ~127, r15 = K.
; Clobbers rbx, rcx, r9, ymm0..ymm11; needs ymm14 = 0x80 bytes.
; ----------------------------------------------------------------------------
%macro Q8F_BLK 2                        ; %1 = ymm acc (0..3), %2 = byte offset expr
    vpxor   ymm8, ymm14, [rax + %2]
    vmovdqu ymm%1, [r12 + %2]
    vpdpbusd ymm%1, ymm8, [r11 + %2]
%endmacro

%macro Q8F_ROW 0
    vxorps  xmm10, xmm10, xmm10         ; F
    vxorps  xmm11, xmm11, xmm11         ; t
    xor     ebx, ebx                    ; byte offset
    xor     r9d, r9d                    ; block index
%%grp:
    cmp     rbx, r13
    jae     %%tail
    Q8F_BLK 0, rbx
    Q8F_BLK 1, rbx + 32
    Q8F_BLK 2, rbx + 64
    Q8F_BLK 3, rbx + 96
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vphaddd ymm0, ymm0, ymm2            ; per half: [T0 T1 T2 T3] partials
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1            ; [T0 T1 T2 T3]
    vcvtdq2ps xmm0, xmm0
    cmp     dword [rel g_fp16_scales], 0
    je      %%s32
    vcvtph2ps xmm2, qword [r8 + r9*2]
    jmp     %%s
%%s32:
    vmovups xmm2, [r8 + r9*4]
%%s:
    vmulps  xmm2, xmm2, [rbp + r9*4]    ; ws * xs
    vfmadd231ps xmm10, xmm0, xmm2
    add     rbx, 128
    add     r9, 4
    jmp     %%grp
%%tail:
    cmp     rbx, r15
    jae     %%red
    Q8F_BLK 0, rbx
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xB1
    vpaddd  xmm0, xmm0, xmm1
    vcvtdq2ps xmm0, xmm0
    cmp     dword [rel g_fp16_scales], 0
    je      %%t32
    movzx   ecx, word [r8 + r9*2]
    vmovd   xmm2, ecx
    vcvtph2ps xmm2, xmm2
    jmp     %%t
%%t32:
    vmovss  xmm2, [r8 + r9*4]
%%t:
    vmulss  xmm2, xmm2, [rbp + r9*4]
    vfmadd231ss xmm11, xmm0, xmm2
    add     rbx, 32
    inc     r9
    jmp     %%tail
%%red:
    vhaddps xmm0, xmm10, xmm10          ; F0+F1, F2+F3
    vhaddps xmm0, xmm0, xmm0            ; (F0+F1)+(F2+F3)
    vaddss  xmm0, xmm0, xmm11           ; + t
%endmacro

; void q8f_row1(W row rdi, out rsi, K rdx, xq rcx, xs r8, xc r9): one row
q8f_row1:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r14, rsi
    mov     rax, rdi
    mov     r15, rdx
    mov     r13, rdx
    and     r13, -128
    mov     r11, rcx
    mov     rbp, r8
    mov     r12, r9
    lea     r8, [rax + r15]             ; scales after the row's weights
    vpbroadcastb ymm14, [rel q8v_x80]
    Q8F_ROW
    vmovss  [r14], xmm0
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q8f_range: matmul_q8_0_range in fast mode (1 token: q8_xq, q8_xs, q8v_xc1).
; In: rdi = W, rdx = out, rcx = K, r8 = r0, r9 = r1.
; ----------------------------------------------------------------------------
q8f_range:
    test    ecx, 127
    jz      q8f_range4
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    ; [rsp] row stride, [rsp + 8] rows left, [rsp + 16] row ptr
    mov     rax, r9
    sub     rax, r8
    jle     .exit
    mov     [rsp + 8], rax
    mov     r15, rcx
    mov     r13, rcx
    and     r13, -128
    mov     rax, rcx
    shr     rax, 3
    cmp     dword [rel g_fp16_scales], 0
    je      .st
    shr     rax, 1
.st:
    add     rax, rcx
    mov     [rsp], rax
    lea     r14, [rdx + r8*4]
    imul    r8, rax
    add     r8, rdi
    mov     [rsp + 16], r8
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    lea     r12, [rel q8v_xc1]
    vpbroadcastb ymm14, [rel q8v_x80]
.row:
    mov     rax, [rsp + 16]
    lea     r8, [rax + r15]
    Q8F_ROW
    vmovss  [r14], xmm0
    add     r14, 4
    mov     rax, [rsp]
    add     [rsp + 16], rax
    dec     qword [rsp + 8]
    jnz     .row
.exit:
    vzeroupper
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Q8F_RED16 a0,b0,a1,b1,a2,b2,a3,b3, t0,t1,t2,t3: block totals of 4 items
; (a = vpdpbusd lanes of blocks 0 and 1 of a 128-byte group, b = blocks 2 and
; 3; 8 lanes per block) -> zmm a0 with lane 4i + q = T(item i, block q).
; Integer adds only (exact). Clobbers all inputs and t0..t3.
; ----------------------------------------------------------------------------
%macro Q8F_RED16 12
    ; per item: [b0 lanes 0-3 | b1 0-3 | b2 0-3 | b3 0-3] + the 4-7 halves
    vshufi32x4 zmm%9,  zmm%1, zmm%2, 0x88
    vshufi32x4 zmm%10, zmm%1, zmm%2, 0xDD
    vpaddd  zmm%1, zmm%9, zmm%10
    vshufi32x4 zmm%9,  zmm%3, zmm%4, 0x88
    vshufi32x4 zmm%10, zmm%3, zmm%4, 0xDD
    vpaddd  zmm%3, zmm%9, zmm%10
    vshufi32x4 zmm%9,  zmm%5, zmm%6, 0x88
    vshufi32x4 zmm%10, zmm%5, zmm%6, 0xDD
    vpaddd  zmm%5, zmm%9, zmm%10
    vshufi32x4 zmm%9,  zmm%7, zmm%8, 0x88
    vshufi32x4 zmm%10, zmm%7, zmm%8, 0xDD
    vpaddd  zmm%7, zmm%9, zmm%10
    ; items 0,1 and 2,3: 2 lanes per block and item
    vshufps zmm%9,  zmm%1, zmm%3, 0x88
    vshufps zmm%10, zmm%1, zmm%3, 0xDD
    vpaddd  zmm%1, zmm%9, zmm%10
    vshufps zmm%11, zmm%5, zmm%7, 0x88
    vshufps zmm%12, zmm%5, zmm%7, 0xDD
    vpaddd  zmm%5, zmm%11, zmm%12
    ; quarter q: [T(0,q) T(1,q) T(2,q) T(3,q)]
    vshufps zmm%9,  zmm%1, zmm%5, 0x88
    vshufps zmm%10, zmm%1, zmm%5, 0xDD
    vpaddd  zmm%1, zmm%9, zmm%10
    ; -> lane 4i + q
    vpermd  zmm%1, zmm28, zmm%1
%endmacro

%macro Q8F_R4ROW 3                      ; %1 = row reg, %2/%3 = acc zmm a/b
    vpxord  zmm26, zmm31, [%1 + rcx]
    vpxord  zmm27, zmm31, [%1 + rcx + 64]
    vmovdqa32 zmm%2, [r12 + rcx]
    vmovdqa32 zmm%3, [r12 + rcx + 64]
    vpdpbusd zmm%2, zmm26, zmm24
    vpdpbusd zmm%3, zmm27, zmm25
%endmacro

; ----------------------------------------------------------------------------
; q8f_range4: 1 token, K a multiple of 128, rows four at a time (the rest
; through Q8F_ROW). Per pass the 4 rows' block totals of a group come from
; one Q8F_RED16; F of row i is lanes 4i..4i+3 of zmm0; s = ws * xs with ws of
; the 4 rows and xs repeated per row; the row result
; ((F0+F1)+(F2+F3)) + 0.0 per 4 lanes.
; In: rdi = W, rdx = out, rcx = K, r8 = r0, r9 = r1.
; ----------------------------------------------------------------------------
q8f_range4:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    ; [rsp] row stride, [rsp + 8] rows left, [rsp + 16] row ptr
    mov     rax, r9
    sub     rax, r8
    jle     .exit
    mov     [rsp + 8], rax
    mov     r15, rcx
    mov     r13, rcx
    and     r13, -128
    mov     rax, rcx
    shr     rax, 3
    cmp     dword [rel g_fp16_scales], 0
    je      .st
    shr     rax, 1
.st:
    add     rax, rcx
    mov     [rsp], rax
    lea     r14, [rdx + r8*4]
    imul    r8, rax
    add     r8, rdi
    mov     [rsp + 16], r8
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    lea     r12, [rel q8v_xc1]
    vpbroadcastb zmm31, [rel q8v_x80]
    vmovdqu32 zmm28, [rel q8f_tr]       ; [q][i] -> [i][q]
    vmovdqu32 zmm29, [rel q8f_pick]     ; lanes 0, 4, 8, 12
.pass:
    cmp     qword [rsp + 8], 4
    jb      .rest
    mov     rax, [rsp + 16]             ; rows rax, rbx, rsi, rdi
    mov     r10, [rsp]
    lea     rbx, [rax + r10]
    lea     rsi, [rbx + r10]
    lea     rdi, [rsi + r10]
    lea     r8, [rax + r15]             ; their block scales
    lea     r9, [rbx + r15]
    lea     r10, [rsi + r15]
    lea     r13, [rdi + r15]
    vpxord  zmm0, zmm0, zmm0            ; F, lanes [row][q]
    xor     ecx, ecx                    ; byte offset
    xor     edx, edx                    ; block index
.g:
    vmovdqu8 zmm24, [r11 + rcx]         ; x blocks 0,1
    vmovdqu8 zmm25, [r11 + rcx + 64]    ; x blocks 2,3
    Q8F_R4ROW rax, 8, 9
    Q8F_R4ROW rbx, 10, 11
    Q8F_R4ROW rsi, 12, 13
    Q8F_R4ROW rdi, 14, 15
    Q8F_RED16 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19
    vcvtdq2ps zmm8, zmm8                ; [row][q]
    ; ws of the 4 rows, [row][q]
    cmp     dword [rel g_fp16_scales], 0
    je      .w32
    vmovq   xmm1, [r8 + rdx*2]
    vpinsrq xmm1, xmm1, [r9 + rdx*2], 1
    vmovq   xmm2, [r10 + rdx*2]
    vpinsrq xmm2, xmm2, [r13 + rdx*2], 1
    vinserti128 ymm1, ymm1, xmm2, 1
    vcvtph2ps zmm1, ymm1
    jmp     .w
.w32:
    vmovups xmm1, [r8 + rdx*4]
    vinsertf32x4 zmm1, zmm1, [r9 + rdx*4], 1
    vinsertf32x4 zmm1, zmm1, [r10 + rdx*4], 2
    vinsertf32x4 zmm1, zmm1, [r13 + rdx*4], 3
.w:
    vbroadcastf32x4 zmm2, [rbp + rdx*4] ; xs of the 4 blocks, per row
    vmulps  zmm1, zmm1, zmm2            ; ws * xs
    vfmadd231ps zmm0, zmm8, zmm1
    add     rcx, 128
    add     rdx, 4
    cmp     rcx, r15
    jb      .g
    ; per row: ((F0+F1)+(F2+F3)) + 0.0
    vpermilps zmm1, zmm0, 0xB1          ; [F1 F0 F3 F2]
    vaddps  zmm0, zmm0, zmm1            ; [F0+F1 . F2+F3 .]
    vpermilps zmm1, zmm0, 0x4E
    vaddps  zmm0, zmm0, zmm1            ; lane 4i: (F0+F1)+(F2+F3)
    vpermd  zmm0, zmm29, zmm0
    vxorps  xmm1, xmm1, xmm1
    vaddps  xmm0, xmm0, xmm1            ; + t (= +0.0)
    vmovups [r14], xmm0
    add     r14, 16
    mov     rax, [rsp]
    shl     rax, 2
    add     [rsp + 16], rax
    sub     qword [rsp + 8], 4
    jmp     .pass
.rest:
    cmp     qword [rsp + 8], 0
    je      .exit
    mov     r13, r15
    and     r13, -128
    vpbroadcastb ymm14, [rel q8v_x80]
.row:
    mov     rax, [rsp + 16]
    lea     r8, [rax + r15]
    Q8F_ROW
    vmovss  [r14], xmm0
    add     r14, 4
    mov     rax, [rsp]
    add     [rsp + 16], rax
    dec     qword [rsp + 8]
    jnz     .row
.exit:
    vzeroupper
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q8f_vnni_range: q8f_batch_range without AMX, K a multiple of 128: per row,
; tokens four at a time (block totals from one Q8F_RED16 per group, F of token
; t in lanes 4t..4t+3; s = ws (the row's, per token) * xs (the token's)),
; leftover tokens through Q8F_ROW. In: rdi = W, rdx = out, rcx = K, r8 = r0,
; r9 = r1.
; ----------------------------------------------------------------------------
%macro Q8F_V4TOK 3                      ; %1 = token, %2/%3 = acc zmm a/b
    vmovdqa32 zmm%2, [r12 + rcx + %1*Q8V_STRIDE]
    vmovdqa32 zmm%3, [r12 + rcx + %1*Q8V_STRIDE + 64]
    vpdpbusd zmm%2, zmm26, [r11 + rcx + %1*Q8B_XQ_STRIDE]
    vpdpbusd zmm%3, zmm27, [r11 + rcx + %1*Q8B_XQ_STRIDE + 64]
%endmacro

q8f_vnni_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72
    ; [rsp] row stride, [rsp + 8] rows left, [rsp + 16] row ptr,
    ; [rsp + 24] out of the row (token 0), [rsp + 32] token, [rsp + 40] out
    mov     rax, r9
    sub     rax, r8
    jle     .exit
    mov     [rsp + 8], rax
    mov     r15, rcx
    mov     rax, rcx
    shr     rax, 3
    cmp     dword [rel g_fp16_scales], 0
    je      .st
    shr     rax, 1
.st:
    add     rax, rcx
    mov     [rsp], rax
    lea     rdx, [rdx + r8*4]
    mov     [rsp + 24], rdx
    imul    r8, rax
    add     r8, rdi
    mov     [rsp + 16], r8
    vpbroadcastb zmm31, [rel q8v_x80]
    vmovdqu32 zmm28, [rel q8f_tr]
    vmovdqu32 zmm29, [rel q8f_pick]
.row:
    mov     qword [rsp + 32], 0
    mov     rax, [rsp + 24]
    mov     [rsp + 40], rax
.tg:
    mov     rax, [rel q8b_n]
    sub     rax, [rsp + 32]
    cmp     rax, 4
    jb      .tok_rest
    mov     rax, [rsp + 32]
    imul    r11, rax, Q8B_XQ_STRIDE
    lea     rcx, [rel q8b_xq]
    add     r11, rcx
    imul    r12, rax, Q8V_STRIDE
    lea     rcx, [rel q8v_xc]
    add     r12, rcx
    imul    rbp, rax, Q8B_XS_STRIDE
    lea     rcx, [rel q8b_xs]
    add     rbp, rcx
    mov     rax, [rsp + 16]
    lea     r8, [rax + r15]             ; row scales
    vpxord  zmm0, zmm0, zmm0            ; F, lanes [token][q]
    xor     ecx, ecx
    xor     edx, edx
    mov     r9, [rsp]
    lea     r9, [rax + r9*2]            ; two rows ahead: prefetch
.g:
    prefetcht0 [r9 + rcx]
    prefetcht0 [r9 + rcx + 64]
    vpxord  zmm26, zmm31, [rax + rcx]
    vpxord  zmm27, zmm31, [rax + rcx + 64]
    Q8F_V4TOK 0, 8, 9
    Q8F_V4TOK 1, 10, 11
    Q8F_V4TOK 2, 12, 13
    Q8F_V4TOK 3, 14, 15
    Q8F_RED16 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19
    vcvtdq2ps zmm8, zmm8
    cmp     dword [rel g_fp16_scales], 0
    je      .w32
    vcvtph2ps xmm1, qword [r8 + rdx*2]
    vshuff32x4 zmm1, zmm1, zmm1, 0      ; the row's ws, per token
    jmp     .w
.w32:
    vbroadcastf32x4 zmm1, [r8 + rdx*4]
.w:
    vmovups xmm2, [rbp + rdx*4]         ; xs of the 4 tokens
    vinsertf32x4 zmm2, zmm2, [rbp + rdx*4 + Q8B_XS_STRIDE], 1
    vinsertf32x4 zmm2, zmm2, [rbp + rdx*4 + 2*Q8B_XS_STRIDE], 2
    vinsertf32x4 zmm2, zmm2, [rbp + rdx*4 + 3*Q8B_XS_STRIDE], 3
    vmulps  zmm1, zmm1, zmm2            ; ws * xs
    vfmadd231ps zmm0, zmm8, zmm1
    add     rcx, 128
    add     rdx, 4
    cmp     rcx, r15
    jb      .g
    vpermilps zmm1, zmm0, 0xB1
    vaddps  zmm0, zmm0, zmm1
    vpermilps zmm1, zmm0, 0x4E
    vaddps  zmm0, zmm0, zmm1
    vpermd  zmm0, zmm29, zmm0
    vxorps  xmm1, xmm1, xmm1
    vaddps  xmm0, xmm0, xmm1            ; + t (= +0.0)
    mov     rdi, [rsp + 40]
    mov     rsi, [rel q8b_out_stride]
    vmovss  [rdi], xmm0
    add     rdi, rsi
    vextractps [rdi], xmm0, 1
    add     rdi, rsi
    vextractps [rdi], xmm0, 2
    add     rdi, rsi
    vextractps [rdi], xmm0, 3
    add     rdi, rsi
    mov     [rsp + 40], rdi
    add     qword [rsp + 32], 4
    jmp     .tg
.tok_rest:
    test    rax, rax
    jz      .row_next
    mov     rax, [rsp + 32]
    imul    r11, rax, Q8B_XQ_STRIDE
    lea     rcx, [rel q8b_xq]
    add     r11, rcx
    imul    r12, rax, Q8V_STRIDE
    lea     rcx, [rel q8v_xc]
    add     r12, rcx
    imul    rbp, rax, Q8B_XS_STRIDE
    lea     rcx, [rel q8b_xs]
    add     rbp, rcx
    mov     r13, r15
    and     r13, -128
    vpbroadcastb ymm14, [rel q8v_x80]
.tr:
    mov     rax, [rsp + 16]
    lea     r8, [rax + r15]
    Q8F_ROW
    mov     rdi, [rsp + 40]
    vmovss  [rdi], xmm0
    add     rdi, [rel q8b_out_stride]
    mov     [rsp + 40], rdi
    add     r11, Q8B_XQ_STRIDE
    add     rbp, Q8B_XS_STRIDE
    add     r12, Q8V_STRIDE
    inc     qword [rsp + 32]
    mov     rax, [rsp + 32]
    cmp     rax, [rel q8b_n]
    jb      .tr
.row_next:
    add     qword [rsp + 24], 4
    mov     rax, [rsp]
    add     [rsp + 16], rax
    dec     qword [rsp + 8]
    jnz     .row
.exit:
    vzeroupper
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q8f_batch_range: matmul_q8_0_batch_range in fast mode (q8b_n tokens: their
; q8b_xq, q8b_xs and q8v_xc slots). In: rdi = W, rdx = out, rcx = K,
; r8 = r0, r9 = r1.
; ----------------------------------------------------------------------------
q8f_batch_range:
    cmp     dword [rel g_q8amx], 0
    jne     q8f_amx_range
    test    ecx, 127
    jz      q8f_vnni_range
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    ; [rsp] row stride, [rsp + 8] rows left, [rsp + 16] row ptr,
    ; [rsp + 24] out of the row (token 0), [rsp + 32] token
    mov     rax, r9
    sub     rax, r8
    jle     .exit
    mov     [rsp + 8], rax
    mov     r15, rcx
    mov     r13, rcx
    and     r13, -128
    mov     rax, rcx
    shr     rax, 3
    cmp     dword [rel g_fp16_scales], 0
    je      .st
    shr     rax, 1
.st:
    add     rax, rcx
    mov     [rsp], rax
    lea     rdx, [rdx + r8*4]
    mov     [rsp + 24], rdx
    imul    r8, rax
    add     r8, rdi
    mov     [rsp + 16], r8
    vpbroadcastb ymm14, [rel q8v_x80]
.row:
    mov     qword [rsp + 32], 0
    lea     r11, [rel q8b_xq]
    lea     rbp, [rel q8b_xs]
    lea     r12, [rel q8v_xc]
    mov     r14, [rsp + 24]
.tok:
    mov     rax, [rsp + 16]
    lea     r8, [rax + r15]
    Q8F_ROW
    vmovss  [r14], xmm0
    add     r14, [rel q8b_out_stride]
    add     r11, Q8B_XQ_STRIDE
    add     rbp, Q8B_XS_STRIDE
    add     r12, Q8V_STRIDE
    inc     qword [rsp + 32]
    mov     rax, [rsp + 32]
    cmp     rax, [rel q8b_n]
    jb      .tok
    add     qword [rsp + 24], 4
    mov     rax, [rsp]
    add     [rsp + 16], rax
    dec     qword [rsp + 8]
    jnz     .row
.exit:
    vzeroupper
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint32 q8f_amx_init(void): 1 when the fast batched kernel can use AMX-INT8:
; CPUID.(7,0):EDX AMX-TILE(24) and AMX-INT8(25), the tile data state granted
; to this process (arch_prctl ARCH_REQ_XCOMP_PERM) and enabled in XCR0.
; ----------------------------------------------------------------------------
%define SYS_arch_prctl      158
%define ARCH_REQ_XCOMP_PERM 0x1023
%define XFEATURE_XTILEDATA  18
q8f_amx_init:
    push    rbx
    xor     eax, eax
    cpuid
    cmp     eax, 0x1D                   ; leaf 0x1D: tile palette
    jb      .no
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    and     edx, 3 << 24
    cmp     edx, 3 << 24
    jne     .no
    mov     edi, ARCH_REQ_XCOMP_PERM
    mov     esi, XFEATURE_XTILEDATA
    mov     eax, SYS_arch_prctl
    syscall
    test    rax, rax
    jnz     .no
    xor     ecx, ecx
    xgetbv
    and     eax, 3 << 17                ; XTILECFG, XTILEDATA
    cmp     eax, 3 << 17
    jne     .no
    mov     eax, 1
    pop     rbx
    ret
.no:
    xor     eax, eax
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q8f_amx_prep(slot n rdi, xq rsi, xs rdx, K rcx): token n's codes and block
; scales into its 16-token group's AMX tables: q8f_b (per block b: 8 rows of
; 64 bytes, row i = bytes 4i..4i+3 of the block for tokens 0..15, the B tile
; of tdpbssd) and q8f_s (per block: the 16 tokens' scales).
; ----------------------------------------------------------------------------
q8f_amx_prep:
    mov     rax, rdi
    shr     rax, 4                      ; group
    and     edi, 15                     ; token in the group
    imul    r8, rax, Q8F_BG_STRIDE
    lea     r9, [rel q8f_b]
    add     r8, r9
    lea     r8, [r8 + rdi*4]            ; group B tables + 4 * token
    imul    r9, rax, Q8F_SG_STRIDE
    lea     r10, [rel q8f_s]
    add     r9, r10
    lea     r9, [r9 + rdi*4]
    xor     eax, eax                    ; 4-byte group i
    shr     rcx, 2
.b:
    mov     r10d, [rsi + rax*4]
    mov     r11, rax
    shr     r11, 3
    shl     r11, 9                      ; (i / 8) * 512
    mov     edi, eax
    and     edi, 7
    shl     edi, 6                      ; (i % 8) * 64
    add     r11, rdi
    mov     [r8 + r11], r10d
    inc     rax
    cmp     rax, rcx
    jb      .b
    shr     rcx, 3                      ; blocks
    xor     eax, eax
.s:
    mov     r10d, [rdx + rax*4]
    mov     r11, rax
    shl     r11, 6
    mov     [r9 + r11], r10d
    inc     rax
    cmp     rax, rcx
    jb      .s
    ret

; ----------------------------------------------------------------------------
; q8f_amx_range: q8f_batch_range on AMX-INT8. Tiles of up to 16 rows x 16
; tokens; per 32-byte block b: C = A(16 rows x 32 B of weights) . B(the group's
; block b table) by tdpbssd from 0: C[r][n] is T_b exact. Then per row, over
; the 16 tokens: F[b%4] (or t for a tail block) = fma(float(T_b), s_b, ·),
; F and t in the frame, and finally ((F0+F1)+(F2+F3))+t.
; In: rdi = W, rdx = out, rcx = K, r8 = r0, r9 = r1.
; ----------------------------------------------------------------------------
%define QA_CFG    0                     ; 64 B tile config
%define QA_LOC    64                    ; locals
%define QA_SW     256                   ; row scales, 16 rows x 16 blocks f32
%define QA_F      (256 + 1024)          ; 16 rows x 5 accumulators x 64 B
%define QA_C      (256 + 1024 + 5120)   ; C tile stores of a chunk, 16 blocks x 1 KiB
%define QA_FRAME  (256 + 1024 + 5120 + 16384)
; locals: +0 W row tile, +8 rows in tile m, +16 out of the tile's first row,
; +24 row stride, +32 rows left, +40 token group, +48 tokens in it, +56 nb,
; +64 nb of whole groups (4 * (K / 128)), +72 block chunk start, +80 scale
; area of row 0, +88 out stride, +96 configured m, +104 blocks in the chunk
q8f_amx_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbp, rsp
    sub     rsp, QA_FRAME + 64
    and     rsp, -64
    mov     rax, r9
    sub     rax, r8
    jle     .exit
    mov     [rsp + QA_LOC + 32], rax
    mov     r15, rcx                    ; K
    mov     rax, rcx
    shr     rax, 5
    mov     [rsp + QA_LOC + 56], rax    ; nb
    mov     rax, rcx
    shr     rax, 7
    shl     rax, 2
    mov     [rsp + QA_LOC + 64], rax
    mov     rax, rcx
    shr     rax, 3
    cmp     dword [rel g_fp16_scales], 0
    je      .st
    shr     rax, 1
.st:
    add     rax, rcx
    mov     [rsp + QA_LOC + 24], rax
    lea     rdx, [rdx + r8*4]
    mov     [rsp + QA_LOC + 16], rdx
    imul    r8, rax
    add     r8, rdi
    mov     [rsp + QA_LOC + 0], r8
    mov     rax, [rel q8b_out_stride]
    mov     [rsp + QA_LOC + 88], rax
    mov     qword [rsp + QA_LOC + 96], 0
.tile:
    mov     rax, [rsp + QA_LOC + 32]
    test    rax, rax
    jz      .done
    cmp     rax, 16
    jbe     .m
    mov     eax, 16
.m:
    mov     [rsp + QA_LOC + 8], rax
    cmp     rax, [rsp + QA_LOC + 96]
    je      .cfg_ok
    ; tile config (m rows)
    mov     [rsp + QA_LOC + 96], rax
    vpxord  zmm0, zmm0, zmm0
    vmovdqu64 [rsp + QA_CFG], zmm0
    mov     byte [rsp + QA_CFG], 1
    mov     word [rsp + QA_CFG + 16], 64    ; tmm0..3: C, m x 64 B
    mov     word [rsp + QA_CFG + 18], 64
    mov     word [rsp + QA_CFG + 20], 64
    mov     word [rsp + QA_CFG + 22], 64
    mov     word [rsp + QA_CFG + 24], 32    ; tmm4, 5: A, m x 32 B
    mov     word [rsp + QA_CFG + 26], 32
    mov     word [rsp + QA_CFG + 28], 64    ; tmm6, 7: B, 8 x 64 B
    mov     word [rsp + QA_CFG + 30], 64
    mov     [rsp + QA_CFG + 48], al
    mov     [rsp + QA_CFG + 49], al
    mov     [rsp + QA_CFG + 50], al
    mov     [rsp + QA_CFG + 51], al
    mov     [rsp + QA_CFG + 52], al
    mov     [rsp + QA_CFG + 53], al
    mov     byte [rsp + QA_CFG + 54], 8
    mov     byte [rsp + QA_CFG + 55], 8
    ldtilecfg [rsp + QA_CFG]
.cfg_ok:
    mov     qword [rsp + QA_LOC + 40], 0
.grp:
    mov     rax, [rel q8b_n]
    mov     rcx, [rsp + QA_LOC + 40]
    shl     rcx, 4
    sub     rax, rcx
    jbe     .tile_next
    cmp     rax, 16
    jbe     .nt
    mov     eax, 16
.nt:
    mov     [rsp + QA_LOC + 48], rax
    ; zero the accumulators of m rows
    vpxord  zmm0, zmm0, zmm0
    mov     rcx, [rsp + QA_LOC + 8]
    imul    rcx, rcx, 5
    lea     rdi, [rsp + QA_F]
.zf:
    vmovaps [rdi], zmm0
    add     rdi, 64
    dec     rcx
    jnz     .zf
    ; group tables
    mov     rax, [rsp + QA_LOC + 40]
    imul    r12, rax, Q8F_BG_STRIDE
    lea     rcx, [rel q8f_b]
    add     r12, rcx                    ; B tables of the group
    imul    r13, rax, Q8F_SG_STRIDE
    lea     rcx, [rel q8f_s]
    add     r13, rcx                    ; scales of the group
    mov     qword [rsp + QA_LOC + 72], 0
.chunk:
    mov     rax, [rsp + QA_LOC + 72]
    cmp     rax, [rsp + QA_LOC + 56]
    jae     .reduce
    ; row scales of blocks [c, c + 16) for the m rows -> QA_SW (masked: no
    ; read past the last block)
    mov     rcx, [rsp + QA_LOC + 56]
    sub     rcx, rax
    cmp     rcx, 16
    jbe     .kc
    mov     ecx, 16
.kc:
    mov     edx, 1
    shl     edx, cl
    dec     edx
    kmovw   k2, edx
    mov     rsi, [rsp + QA_LOC + 0]
    add     rsi, r15                    ; scale area of row 0
    xor     edi, edi                    ; row
    lea     r8, [rsp + QA_SW]
.cv:
    cmp     dword [rel g_fp16_scales], 0
    je      .cv32
    vcvtph2ps zmm0{k2}{z}, [rsi + rax*2]
    jmp     .cvs
.cv32:
    vmovups zmm0{k2}{z}, [rsi + rax*4]
.cvs:
    vmovaps [r8], zmm0
    add     r8, 64
    add     rsi, [rsp + QA_LOC + 24]
    inc     rdi
    cmp     rdi, [rsp + QA_LOC + 8]
    jb      .cv
    ; a chunk of whole 128-byte groups only: 4 C tiles at a time, then per
    ; row its F0..F3 in registers over the chunk's blocks
    lea     rbx, [rax + rcx]            ; chunk end
    cmp     rbx, [rsp + QA_LOC + 64]
    ja      .slow
    mov     [rsp + QA_LOC + 104], rcx   ; blocks in the chunk (a multiple of 4)
    mov     r14, rax                    ; b
    mov     r10, [rsp + QA_LOC + 24]    ; A stride
    mov     r11d, 64
    lea     rdi, [rsp + QA_C]           ; C store of the block
.t4:
    cmp     r14, rbx
    jae     .t4_done
    tilezero tmm0
    tilezero tmm1
    tilezero tmm2
    tilezero tmm3
%assign qa_q 0
%rep 4
%assign qa_ta 4 + (qa_q & 1)
%assign qa_tb 6 + (qa_q & 1)
    lea     rax, [r14 + qa_q]
    mov     rsi, rax
    shl     rax, 5
    add     rax, [rsp + QA_LOC + 0]
    tileloadd tmm%[qa_ta], [rax + r10]
    shl     rsi, 9
    add     rsi, r12
    tileloadd tmm%[qa_tb], [rsi + r11]
    tdpbssd tmm%[qa_q], tmm%[qa_ta], tmm%[qa_tb]
%assign qa_q qa_q + 1
%endrep
    tilestored [rdi + r11], tmm0
    add     rdi, 1024
    tilestored [rdi + r11], tmm1
    add     rdi, 1024
    tilestored [rdi + r11], tmm2
    add     rdi, 1024
    tilestored [rdi + r11], tmm3
    add     rdi, 1024
    add     r14, 4
    jmp     .t4
.t4_done:
    ; xs of the chunk's blocks -> zmm16 + j
    mov     rax, [rsp + QA_LOC + 72]
    shl     rax, 6
    add     rax, r13
    mov     rcx, [rsp + QA_LOC + 104]
%assign qa_j 0
%rep 16
%if (qa_j & 3) == 0
    cmp     rcx, qa_j
    jbe     .xs_done
%endif
%assign qa_x 16 + qa_j
    vmovups zmm%[qa_x], [rax + qa_j*64]
%assign qa_j qa_j + 1
%endrep
.xs_done:
    lea     rsi, [rsp + QA_F]           ; F of row 0
    lea     r8, [rsp + QA_C]            ; C of row 0, block 0 of the chunk
    lea     rdi, [rsp + QA_SW]          ; ws of row 0
    mov     rdx, [rsp + QA_LOC + 8]     ; rows
.fr:
    vmovaps zmm0, [rsi]
    vmovaps zmm1, [rsi + 64]
    vmovaps zmm2, [rsi + 128]
    vmovaps zmm3, [rsi + 192]
%assign qa_j 0
%rep 16
%if (qa_j & 3) == 0
    cmp     rcx, qa_j
    jbe     .fr_end
%endif
%assign qa_f (qa_j & 3)
%assign qa_t 4 + qa_f
%assign qa_s 8 + qa_f
%assign qa_x 16 + qa_j
    vcvtdq2ps zmm%[qa_t], [r8 + qa_j*1024]
    vmulps  zmm%[qa_s], zmm%[qa_x], [rdi + qa_j*4]{1to16}   ; xs * ws
    vfmadd231ps zmm%[qa_f], zmm%[qa_t], zmm%[qa_s]
%assign qa_j qa_j + 1
%endrep
.fr_end:
    vmovaps [rsi], zmm0
    vmovaps [rsi + 64], zmm1
    vmovaps [rsi + 128], zmm2
    vmovaps [rsi + 192], zmm3
    add     rsi, 320
    add     r8, 64
    add     rdi, 64
    dec     rdx
    jnz     .fr
    jmp     .chunk_next
.slow:
    ; blocks of the chunk
    mov     r14, rax                    ; b
    lea     rbx, [rax + rcx]            ; chunk end
    mov     r10, [rsp + QA_LOC + 24]    ; A stride
    mov     r11d, 64
.blk:
    cmp     r14, rbx
    jae     .chunk_next
    tilezero tmm0
    mov     rax, r14
    shl     rax, 5
    add     rax, [rsp + QA_LOC + 0]
    tileloadd tmm4, [rax + r10]
    mov     rax, r14
    shl     rax, 9
    add     rax, r12
    tileloadd tmm6, [rax + r11]
    tdpbssd tmm0, tmm4, tmm6
    lea     rax, [rsp + QA_C]
    tilestored [rax + r11], tmm0
    mov     rax, r14
    shl     rax, 6
    vmovups zmm1, [r13 + rax]           ; xs of the 16 tokens
    ; accumulator slot: b % 4 for whole groups, 4 (t) for tail blocks
    mov     rdx, r14
    and     edx, 3
    cmp     r14, [rsp + QA_LOC + 64]
    jb      .q
    mov     edx, 4
.q:
    shl     edx, 6
    lea     rsi, [rsp + QA_F + rdx]     ; F slot of row 0
    mov     rax, r14
    sub     rax, [rsp + QA_LOC + 72]
    lea     rdi, [rsp + QA_SW + rax*4]  ; ws of row 0
    lea     r8, [rsp + QA_C]
    mov     rcx, [rsp + QA_LOC + 8]
.r:
    vcvtdq2ps zmm2, [r8]
    vmulps  zmm3, zmm1, [rdi]{1to16}    ; xs * ws
    vmovaps zmm4, [rsi]
    vfmadd231ps zmm4, zmm2, zmm3
    vmovaps [rsi], zmm4
    add     r8, 64
    add     rdi, 64
    add     rsi, 320
    dec     rcx
    jnz     .r
    inc     r14
    jmp     .blk
.chunk_next:
    add     qword [rsp + QA_LOC + 72], 16
    jmp     .chunk
.reduce:
    ; per row: ((F0+F1)+(F2+F3))+t over the tokens of the group, stored
    lea     rsi, [rsp + QA_F]
    mov     r8, [rsp + QA_LOC + 16]     ; out of row 0, token 0 of the tile
    mov     rax, [rsp + QA_LOC + 40]
    shl     rax, 4
    imul    rax, [rsp + QA_LOC + 88]
    add     r8, rax                     ; + group's first token
    mov     rcx, [rsp + QA_LOC + 8]
.red:
    vmovaps zmm0, [rsi]
    vaddps  zmm0, zmm0, [rsi + 64]      ; F0 + F1
    vmovaps zmm1, [rsi + 128]
    vaddps  zmm1, zmm1, [rsi + 192]     ; F2 + F3
    vaddps  zmm0, zmm0, zmm1
    vaddps  zmm0, zmm0, [rsi + 256]     ; + t
    vmovaps [rsp + QA_C], zmm0
    xor     edx, edx
    mov     rdi, r8
.stn:
    mov     eax, [rsp + QA_C + rdx*4]
    mov     [rdi], eax
    add     rdi, [rsp + QA_LOC + 88]
    inc     rdx
    cmp     rdx, [rsp + QA_LOC + 48]
    jb      .stn
    add     r8, 4
    add     rsi, 320
    dec     rcx
    jnz     .red
    inc     qword [rsp + QA_LOC + 40]
    jmp     .grp
.tile_next:
    mov     rax, [rsp + QA_LOC + 8]
    sub     [rsp + QA_LOC + 32], rax
    lea     rcx, [rax*4]
    add     [rsp + QA_LOC + 16], rcx
    imul    rax, [rsp + QA_LOC + 24]
    add     [rsp + QA_LOC + 0], rax
    jmp     .tile
.done:
    tilerelease
.exit:
    vzeroupper
    mov     rsp, rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

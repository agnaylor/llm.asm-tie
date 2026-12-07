; ============================================================================
; matmul_q6k.inc -- Q6_K rows with --fast-native, included by matmul.asm
; (Q8V builds: Linux, AVX-512 VNNI at run time, not Qwen3.5).
;
; With --fast-native the loader keeps a Q6_K matrix's rows as the file has them
; (K / 256 blocks of 210 bytes: ql[128], qh[64], 16 int8 scales, fp16 d),
; 6.56 bits a weight where exact mode reads the 8.5-bit rows they widen to,
; and g_q6w points at them for the matmul that g_wq4 = 3 announces.
;
; One token (generating): the Q6_K arithmetic against the Q8_0 activations.
; With q the 6-bit code and sc_j the scale of the 16 weights j, per row and
; 32-weight block b of super-block s (b = 8s + i):
;   T_b   = sum of x * sc_j * (q - 32) over the block, exact (integer)
;   F[b % 4] += float(T_b) * fl(d_s * xs_b)     (fused, in order of b)
;   out   = ((F0 + F1) + (F2 + F3)) + 0
; the order of the Q8_0 rows (docs/VERIFICATION.md) with ws_b = d_s, so any
; split of rows over threads gives the same bytes, and the ARM engine's
; kernels give them too.
;
; While a prompt is read (q8_prompt: every prompt token, in chunks or one at
; a time) the matmul reads the Q8_0 rows the loader also keeps (exact mode's:
; gguf.asm gg_int_q8) with --fast-prompt's arithmetic; generating (one
; token, or several sequences' tokens in a batch) reads the Q6_K copy. The LM
; head and a tied embedding are Q6_K rows only (in a prompt too): an
; embedding row is widened as the loader would (q6c_rows) when it is looked up.
; ============================================================================


; ----------------------------------------------------------------------------
; q6v_range(W rdi, (unused), out rdx, K rcx, r0 r8, r1 r9): 1 token (q8_xq,
; q8_xs). q6v_range_b: the same on batch slot rsi's activations.
; ----------------------------------------------------------------------------
q6v_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    jmp     q6v_body
q6v_range_b:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    imul    r13, rsi, Q8B_XS_STRIDE
    imul    r11, rsi, Q8B_XQ_STRIDE
    lea     rax, [rel q8b_xq]
    add     r11, rax
    lea     rbp, [rel q8b_xs]
    add     rbp, r13
q6v_body:
    mov     rdi, [rel g_q6w]            ; the Q6_K rows (the group's copy, or the LM head)
    ; S16 on the stack: the sum of each 16 activation codes, a word each
    mov     r15, rsp
    mov     rax, rcx
    shr     rax, 3                      ; K / 16 words
    add     rax, 64
    sub     rsp, rax
    and     rsp, -64
    vpbroadcastb zmm16, [rel q8_one8]
    vmovdqu32 zmm17, [rel q6v_i4]
    xor     eax, eax                    ; xq offset
    xor     r10d, r10d                  ; S16 offset
.s16:
    vpxord  zmm0, zmm0, zmm0
    vpdpbusd zmm0, zmm16, [r11 + rax]   ; sums of 4 (64 codes)
    vpshufd zmm1, zmm0, 0x4E
    vpaddd  zmm0, zmm0, zmm1
    vpshufd zmm1, zmm0, 0xB1
    vpaddd  zmm0, zmm0, zmm1            ; the sum of 16 in each dword of a lane
    vpermd  zmm0, zmm17, zmm0           ; lanes' sums in dwords 0 .. 3
    vpmovdw ymm0, zmm0
    vmovq   [rsp + r10], xmm0
    add     rax, 64
    add     r10, 8
    cmp     rax, rcx
    jb      .s16
    mov     r12, rcx
    shr     r12, 8                      ; super-blocks per row
    imul    r13, r12, 210               ; row bytes
    mov     rax, r8
    imul    rax, r13
    add     rdi, rax                    ; row r0
    vpbroadcastb zmm16, [rel q4_mask0f]
    vpbroadcastb zmm17, [rel q6_mask30]
    vmovdqu16 zmm18, [rel q6v_shl]
    vmovdqu16 zmm19, [rel q6v_shr]
    vmovdqu16 zmm21, [rel q6v_iw]
    vmovdqu16 zmm22, [rel q6v_iw + 64]
    vmovdqu16 zmm23, [rel q6v_iw + 128]
    vmovdqu16 zmm24, [rel q6v_iw + 192]
    vmovdqu32 zmm25, [rel q6v_it]
.row:
    cmp     r8, r9
    jae     .done
    vxorps  xmm10, xmm10, xmm10         ; F0..F3
    mov     rsi, rdi                    ; super-block
    mov     r10, r11                    ; xq
    mov     rbx, rbp                    ; xs
    mov     rcx, rsp                    ; S16
    mov     r14, r12
.sb:
    vpmovsxbw ymm26, [rsi + 192]        ; sc[0..15] as words
    vpbroadcastw xmm27, [rsi + 208]
    vcvtph2ps ymm27, xmm27              ; d, 8 lanes
    vpmaddwd ymm28, ymm26, [rcx]        ; per block: sum of sc_j * S16_j
    vpslld  ymm28, ymm28, 5             ; times 32
%assign h 0
%rep 2
    vmovdqu8 zmm0, [rsi + 64*h]         ; ql
    vbroadcasti64x4 zmm1, [rsi + 128 + 32*h] ; qh, in both halves
    vpandd  zmm2, zmm0, zmm16
    vpsllvw zmm3, zmm1, zmm18
    vpternlogd zmm2, zmm3, zmm17, 0xF8  ; q of weights 128h + 0 .. 63
    vpsrlw  zmm4, zmm0, 4
    vpandd  zmm4, zmm4, zmm16
    vpsrlvw zmm5, zmm1, zmm19
    vpternlogd zmm4, zmm5, zmm17, 0xF8  ; q of weights 128h + 64 .. 127
%assign c 0
%rep 2
%if c == 0
%define QR zmm2
%else
%define QR zmm4
%endif
%if 2*h + c == 0
%define ACC zmm8
%define IDX zmm21
%elif 2*h + c == 1
%define ACC zmm9
%define IDX zmm22
%elif 2*h + c == 2
%define ACC zmm11
%define IDX zmm23
%else
%define ACC zmm12
%define IDX zmm24
%endif
    vpmaddubsw zmm6, QR, [r10 + 128*h + 64*c] ; pairs of q * x
    vpermw  zmm7, IDX, zmm26            ; sc of each pair
    vpmaddwd ACC, zmm6, zmm7            ; 4-weight totals times sc
%assign c c+1
%endrep
%assign h h+1
%endrep
    ; zmm8: blocks 0, 1 (lanes 0-7, 8-15), zmm9: 2, 3, zmm11: 4, 5, zmm12: 6, 7
    vshufi32x4 zmm13, zmm8, zmm9, 0x88
    vshufi32x4 zmm14, zmm8, zmm9, 0xDD
    vpaddd  zmm13, zmm13, zmm14         ; 128-bit lane i: block i (4 parts)
    vshufi32x4 zmm14, zmm11, zmm12, 0x88
    vshufi32x4 zmm15, zmm11, zmm12, 0xDD
    vpaddd  zmm14, zmm14, zmm15         ; lane i: block 4 + i
    vpunpckldq zmm15, zmm13, zmm14
    vpunpckhdq zmm13, zmm13, zmm14
    vpaddd  zmm13, zmm13, zmm15
    vpshufd zmm14, zmm13, 0x4E
    vpaddd  zmm13, zmm13, zmm14         ; lane 4i: block i, 4i + 1: block 4 + i
    vpermd  zmm13, zmm25, zmm13         ; blocks 0 .. 7: sum of sc * q * x
    vpsubd  ymm13, ymm13, ymm28         ; T_b: sum of sc * (q - 32) * x
    vcvtdq2ps ymm13, ymm13
    vmulps  ymm14, ymm27, [rbx]         ; fl(d * xs_b)
    vfmadd231ps xmm10, xmm13, xmm14     ; blocks 8s .. 8s + 3
    vextractf128 xmm13, ymm13, 1
    vextractf128 xmm14, ymm14, 1
    vfmadd231ps xmm10, xmm13, xmm14     ; blocks 8s + 4 .. 8s + 7
    add     rsi, 210
    add     r10, 256
    add     rbx, 32
    add     rcx, 32
    dec     r14
    jnz     .sb
    vhaddps xmm0, xmm10, xmm10          ; F0 + F1, F2 + F3
    vhaddps xmm0, xmm0, xmm0            ; (F0 + F1) + (F2 + F3)
    vxorps  xmm1, xmm1, xmm1
    vaddss  xmm0, xmm0, xmm1            ; + t (0)
    vmovss  [rdx + r8*4], xmm0
    add     rdi, r13
    inc     r8
    jmp     .row
.done:
    mov     rsp, r15
    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q6c_rows(src rdi, dst rsi, K rdx, rows rcx): Q6_K rows -> the Q8_0 rows of
; the loader (gguf.asm gg_int_q8): per 32 weights v = sc * (q - 32), m =
; max |v|, q8 = sign(v) * floor((254 |v| + m) / (2 m)), scale fp16(fl(fl(d *
; m) / 127)); m = 0: zeros. The quotient is fl(|v| * A + C) rounded down,
; with A = fl(254 r), C = fl(m r + 2^-15), r = fl(1 / (2 m)): exact for every
; |v| <= m <= 4096 (checked for all of them). dst rows: K int8, K / 32 fp16.
; A super-block at a time: its 8 blocks' v in zmm0-7, |v| in zmm8-15, the 8
; maxima and their constants in one vector each.
; ----------------------------------------------------------------------------
q6c_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 136                    ; +0 ql codes 64..127 of a half, +64 A[8], +96 C[8]
    test    rcx, rcx
    jz      .ret
    mov     r12, rdx                    ; K
    mov     r13, rcx                    ; rows
    vpbroadcastb zmm24, [rel q4_mask0f]
    vpbroadcastb zmm25, [rel q6_mask30]
    vmovdqu16 zmm26, [rel q6v_shl]
    vmovdqu16 zmm27, [rel q6v_shr]
    vpbroadcastw zmm28, [rel q6c_w32]
    vpbroadcastd zmm29, [rel q6c_abs]
    vmovdqu32 zmm30, [rel q6c_im]
    lea     rbx, [rel q6c_iw]
.row:
    mov     r14, r12
    shr     r14, 8                      ; super-blocks
    mov     r15, rsi                    ; codes out
    lea     rbp, [rsi + r12]            ; scales out
.sb:
    vpmovsxbw ymm31, [rdi + 192]        ; sc as words
    ; v of blocks 0..7 -> zmm0..7, |v| -> zmm8..15
%assign h 0
%rep 2
    vmovdqu8 zmm16, [rdi + 64*h]
    vbroadcasti64x4 zmm17, [rdi + 128 + 32*h]
    vpandd  zmm18, zmm16, zmm24
    vpsllvw zmm19, zmm17, zmm26
    vpternlogd zmm18, zmm19, zmm25, 0xF8 ; weights 128h + 0 .. 63
    vpsrlw  zmm20, zmm16, 4
    vpandd  zmm20, zmm20, zmm24
    vpsrlvw zmm21, zmm17, zmm27
    vpternlogd zmm20, zmm21, zmm25, 0xF8 ; weights 128h + 64 .. 127
    vextracti64x4 ymm19, zmm18, 1
    vextracti64x4 ymm21, zmm20, 1
%assign c 0
%rep 4
%assign b 4*h + c
%if c == 0
    vpmovzxbw zmm %+ b, ymm18
%elif c == 1
    vpmovzxbw zmm %+ b, ymm19
%elif c == 2
    vpmovzxbw zmm %+ b, ymm20
%else
    vpmovzxbw zmm %+ b, ymm21
%endif
    vpsubw  zmm %+ b, zmm %+ b, zmm28   ; q - 32
    vmovdqu16 zmm22, [rbx + 64*b]
    vpermw  zmm22, zmm22, zmm31         ; sc of each weight
    vpmullw zmm %+ b, zmm %+ b, zmm22   ; v
%assign ab b + 8
    vpabsw  zmm %+ ab, zmm %+ b
%assign c c+1
%endrep
%assign h h+1
%endrep
    ; maxima: pairs of blocks into 256-bit halves, then 128-bit lanes
%assign k 0
%rep 4
%assign rd 16 + k
%assign ra 8 + 2*k
%assign rb 9 + 2*k
    vshufi64x2 zmm %+ rd, zmm %+ ra, zmm %+ rb, 0x44
    vshufi64x2 zmm22, zmm %+ ra, zmm %+ rb, 0xEE
    vpmaxuw zmm %+ rd, zmm %+ rd, zmm22 ; halves: blocks 2k, 2k + 1
%assign k k+1
%endrep
    vshufi32x4 zmm20, zmm16, zmm17, 0x88
    vshufi32x4 zmm22, zmm16, zmm17, 0xDD
    vpmaxuw zmm20, zmm20, zmm22         ; lane i: block i (8 words)
    vshufi32x4 zmm21, zmm18, zmm19, 0x88
    vshufi32x4 zmm22, zmm18, zmm19, 0xDD
    vpmaxuw zmm21, zmm21, zmm22         ; lane i: block 4 + i
    vpunpcklqdq zmm22, zmm20, zmm21
    vpunpckhqdq zmm23, zmm20, zmm21
    vpmaxuw zmm22, zmm22, zmm23         ; lane i: block i (4 words), block 4 + i (4)
    vpshufd zmm23, zmm22, 0xB1
    vpmaxuw zmm22, zmm22, zmm23
    vpsrld  zmm23, zmm22, 16
    vpmaxuw zmm22, zmm22, zmm23         ; word 0 of dword 0 / 2 of lane i
    vpermd  zmm22, zmm30, zmm22
    vpandd  ymm22, ymm22, [rel q6c_ffff] ; m of blocks 0 .. 7
    ; constants of the 8 blocks
    vptestnmd k1, ymm22, ymm22          ; m = 0
    vcvtdq2ps ymm23, ymm22              ; m
    movzx   eax, word [rdi + 208]
    vmovd   xmm16, eax
    vcvtph2ps xmm16, xmm16
    vbroadcastss ymm16, xmm16           ; d
    vmulps  ymm17, ymm16, ymm23         ; fl(d * m)
    vdivps  ymm17, ymm17, [rel q6c_127x8]
    vcvtps2ph xmm17, ymm17, 0           ; round to nearest even
    vpxord  xmm18, xmm18, xmm18
    vmovdqu16 xmm17{k1}, xmm18          ; m = 0: scale 0
    vmovdqu16 [rbp], xmm17
    vaddps  ymm18, ymm23, ymm23         ; 2 m
    vbroadcastss ymm19, [rel q6c_one]
    vdivps  ymm19, ymm19, ymm18         ; r
    vmulps  ymm20, ymm19, [rel q6c_254x8] ; A
    vbroadcastss ymm21, [rel q6c_b15]
    vfmadd213ps ymm19, ymm23, ymm21     ; C = fl(m r + 2^-15)
    vxorps  ymm18, ymm18, ymm18
    vmovaps ymm20{k1}, ymm18            ; m = 0: A = C = 0
    vmovaps ymm19{k1}, ymm18
    vmovups [rsp + 64], ymm20
    vmovups [rsp + 96], ymm19
    ; q8 of each block
    vpbroadcastd zmm23, [rel q6c_sgn]
%assign b 0
%rep 8
    vbroadcastss zmm20, [rsp + 64 + 4*b]
    vbroadcastss zmm21, [rsp + 96 + 4*b]
    vpmovsxwd zmm16, ymm %+ b
    vextracti64x4 ymm17, zmm %+ b, 1
    vpmovsxwd zmm17, ymm17
    vcvtdq2ps zmm16, zmm16              ; v
    vcvtdq2ps zmm17, zmm17
    vandps  zmm18, zmm16, zmm29         ; |v|
    vandps  zmm19, zmm17, zmm29
    vfmadd213ps zmm18, zmm20, zmm21     ; |v| A + C
    vfmadd213ps zmm19, zmm20, zmm21
    vpternlogd zmm18, zmm16, zmm23, 0xF8 ; sign of v
    vpternlogd zmm19, zmm17, zmm23, 0xF8
    vcvttps2dq zmm18, zmm18
    vcvttps2dq zmm19, zmm19
    vpmovdb [r15 + 32*b], zmm18
    vpmovdb [r15 + 32*b + 16], zmm19
%assign b b+1
%endrep
    add     r15, 256
    add     rbp, 16
    add     rdi, 210
    dec     r14
    jnz     .sb
    add     rsi, r12
    mov     rax, r12
    shr     rax, 4
    add     rsi, rax                    ; next dst row
    dec     r13
    jnz     .row
.ret:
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
; q6_dequant_row(row rdi, out rsi, K rdx): the float32 values of a Q6_K row's
; Q8_0 widening (q6c_rows, then dequant_row_q8_0): the embedding rows exact
; mode reads. Leaf apart from those two; 272 bytes of stack per 256.
; ----------------------------------------------------------------------------
q6_dequant_row:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 288
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
.sb:
    test    r13, r13
    jz      .ret
    mov     rdi, rbx
    mov     rsi, rsp
    mov     edx, 256
    mov     ecx, 1
    call    q6c_rows
    mov     rdi, rsp
    mov     rsi, r12
    mov     edx, 256
    call    dequant_row_q8_0
    add     rbx, 210
    add     r12, 1024
    sub     r13, 256
    jmp     .sb
.ret:
    vzeroupper
    add     rsp, 288
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q6_batch_range(W rdi, (unused), out rdx, K rcx, r0 r8, r1 r9): q8b_n tokens
; against a Q6_K matrix: W is its Q8_0 rows (exact mode's), g_q6w its Q6_K
; rows. While a prompt is read (g_q4f_on) every token goes through the Q8_0
; batched kernels on W; otherwise every token gets q6v_range_b, a tile of
; Q6C_TILE rows at a time. A matrix with no Q8_0 rows (g_q6nq8: the LM head)
; takes q6v_range_b only.
; ----------------------------------------------------------------------------
%define Q6C_TILE 16
q6_batch_range:
    cmp     dword [rel g_q4f_on], 0     ; a prompt being read (q8_prompt): every
    je      .gen                        ; token on the Q8_0 rows, as --fast-prompt
    cmp     dword [rel g_q6nq8], 0      ; reads them (not the LM head: no Q8_0 rows)
    je      q8_batch_rows
.gen:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; [rsp] first token of q6v_range_b, [rsp + 8] token
    mov     rbx, rdi                    ; W (Q8_0)
    mov     rbp, rdx                    ; out (token 0)
    mov     r12, rcx                    ; K
    mov     r13, r8                     ; tile start
    mov     r14, r9                     ; r1
    mov     qword [rsp], 0
.tile:
    cmp     r13, r14
    jae     .done
    lea     r15, [r13 + Q6C_TILE]
    cmp     r15, r14
    cmova   r15, r14                    ; tile end
    mov     rax, [rsp]
    mov     [rsp + 8], rax
.tok:
    mov     rsi, [rsp + 8]
    cmp     rsi, [rel q8b_n]
    jae     .next
    mov     rdx, rsi
    imul    rdx, [rel q8b_out_stride]
    add     rdx, rbp
    mov     rcx, r12
    mov     r8, r13
    mov     r9, r15
    call    q6v_range_b
    inc     qword [rsp + 8]
    jmp     .tok
.next:
    mov     r13, r15
    jmp     .tile
.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; g_wq4 = 4 (--fast-native): a q|k|v group whose q and k are Q4_K and v is
; Q6_K in the file. Generating reads a copy of it (gguf.asm gg_e_qkvmix):
; rows below g_q6split are Q4_K rows at g_q4mw (the exact Q4_K kernel's
; arithmetic, matmul_q4k_range), the others Q6_K rows (q6v_range; row r at
; g_q6w + r * row bytes). Every row is one kernel's, whole: any split of
; rows over threads gives the same bytes, and the ARM engine's kernels give
; them too (aarch64/q6k.inc q6m_dispatch).
; q6m_range(W rdi, (unused), out rdx, K rcx, r0 r8, r1 r9): 1 token.
; ----------------------------------------------------------------------------
q6m_range:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdx                    ; out
    mov     r13, rcx                    ; K
    mov     r14, r8                     ; r0
    mov     r15, r9                     ; r1
    mov     rbx, [rel g_q6split]
    cmp     r14, rbx
    jae     .v
    mov     r9, r15
    cmp     r9, rbx
    cmova   r9, rbx
    mov     rdi, [rel g_q4mw]
    mov     rdx, r12
    mov     rcx, r13
    mov     r8, r14
    call    matmul_q4k_range
.v:
    cmp     r15, rbx
    jbe     .done
    mov     r8, r14
    cmp     r8, rbx
    cmovb   r8, rbx
    mov     r9, r15
    mov     rdx, r12
    mov     rcx, r13
    call    q6v_range
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q6m_batch_range(W rdi, (unused), out rdx, K rcx, r0 r8, r1 r9): q8b_n
; tokens, as q6_batch_range: W is the group's Q8_0 rows (exact mode's), read
; while a prompt is read (g_q4f_on); otherwise every token gets the 1-token
; arithmetic of q6m_range (matmul_q4k_range_b, q6v_range_b) a tile of
; Q6C_TILE rows at a time.
; ----------------------------------------------------------------------------
q6m_batch_range:
    cmp     dword [rel g_q4f_on], 0     ; a prompt being read: the Q8_0 rows (q6_batch_range)
    je      .gen
    jmp     q8_batch_rows
.gen:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; [rsp] first 1-token token, [rsp + 8] token
    mov     rbx, rdi
    mov     rbp, rdx                    ; out (token 0)
    mov     r12, rcx                    ; K
    mov     r13, r8                     ; tile start
    mov     r14, r9                     ; r1
    mov     qword [rsp], 0
.tile:
    cmp     r13, r14
    jae     .done
    lea     r15, [r13 + Q6C_TILE]
    cmp     r15, r14
    cmova   r15, r14                    ; tile end
    mov     rax, [rel g_q6split]        ; tiles do not cross the split
    cmp     r13, rax
    jae     .t1
    cmp     r15, rax
    cmova   r15, rax
.t1:
    mov     rax, [rsp]
    mov     [rsp + 8], rax
.tok:
    mov     rsi, [rsp + 8]
    cmp     rsi, [rel q8b_n]
    jae     .next
    mov     rdx, rsi
    imul    rdx, [rel q8b_out_stride]
    add     rdx, rbp
    mov     rcx, r12
    mov     r8, r13
    mov     r9, r15
    cmp     r13, [rel g_q6split]
    jae     .q6
    mov     rdi, [rel g_q4mw]
    call    matmul_q4k_range_b
    jmp     .tok_next
.q6:
    call    q6v_range_b
.tok_next:
    inc     qword [rsp + 8]
    jmp     .tok
.next:
    mov     r13, r15
    jmp     .tile
.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

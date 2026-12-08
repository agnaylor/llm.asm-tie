; ============================================================================
; matmul_q4kf2.inc -- q4kf on AVX2 (q4kf2): fast prompt chunks against Q4_K
; matrices on CPUs without AVX-512 VNNI, included by matmul.asm after
; matmul_q4kfa.inc. Section Q8X_TEXT, so no existing code moves.
;
; The same integers and float steps per (row, token) as q4kf_batch_range
; (matmul_q4kf.inc) and aarch64/q4kb.inc, so the same bytes:
;   T_j = sum of sub-block j's codes times the token's activation codes,
;   I = sum_j sc_j T_j, M = sum_j m_j S_j (exact integers), then per
;   super-block F += float(I) * fl(d xs), F -= float(M) * fl(dmin xs), each a
;   fused multiply-add, from F = 0, super-blocks in order.
; Here a dword lane holds a row (8 rows a pass), as q4kf's: per 4 weights
; vpmaddubsw (codes 0..15 times codes in [-127, 127]: at most 3810 a word)
; and 8 of them summed in words (at most 30480), then vpmaddwd by the
; sub-block's scale paired in both words gives sc_j T_j exactly. Tokens one
; at a time against the super-block's transposed codes (2 KiB, built once
; per 8 rows and super-block). llama.cpp's AVX2 Q4_K kernel takes the same
; vpmaddubsw / vpmaddwd steps, a row and a token at a time.
;
; q4kf2_quant is q4kf_quant on AVX2: the same codes, S and xs.
; ============================================================================

section Q8X_TEXT

%define F2_F        0                   ; 128 tokens x 32 B: F, lane i = row i
%define F2_C        4096                ; 8 sub-blocks x 8 quads x 32 B: codes
%define F2_SC       6144                ; 8 x 32: sc_j | sc_j << 16
%define F2_MP       6400                ; 4 x 32: m_2p | m_2p+1 << 16
%define F2_D        6528                ; d as float
%define F2_DM       6560                ; dmin as float
%define F2_DH       6592                ; 8 x fp16 d
%define F2_DMH      6608                ; 8 x fp16 dmin
%define F2_OFF      6624                ; 8 x 8: row i's offset, min(i, rows - 1) * stride
%define F2_W        6688
%define F2_OUT      6696
%define F2_K        6704
%define F2_STRIDE   6712
%define F2_R1       6720
%define F2_ROW      6728                ; block start
%define F2_SB       6736                ; super-block
%define F2_NF       6744                ; tokens
%define F2_ROWS     6752                ; rows of the block
%define F2_BASE     6760                ; the block's first row
%define F2_SP       6768                ; caller's rsp
%define F2_FRAME    (6776 + 32)

; F2_SUB j: I (ymm15) += sc_j T_j of the 8 rows for the token at rsi
%macro F2_SUB 1
    vmovdqa     ymm13, [rsp + F2_C + (8 * %1) * 32]
    vpbroadcastd ymm12, [rsi + 32 * %1]
    vpmaddubsw  ymm14, ymm13, ymm12
    vmovdqa     ymm11, [rsp + F2_C + (8 * %1 + 1) * 32]
    vpbroadcastd ymm10, [rsi + 32 * %1 + 4]
    vpmaddubsw  ymm9, ymm11, ymm10
%assign f2_q 2
%rep 3
    vmovdqa     ymm13, [rsp + F2_C + (8 * %1 + f2_q) * 32]
    vpbroadcastd ymm12, [rsi + 32 * %1 + 4 * f2_q]
    vpmaddubsw  ymm13, ymm13, ymm12
    vpaddw      ymm14, ymm14, ymm13
    vmovdqa     ymm11, [rsp + F2_C + (8 * %1 + f2_q + 1) * 32]
    vpbroadcastd ymm10, [rsi + 32 * %1 + 4 * f2_q + 4]
    vpmaddubsw  ymm11, ymm11, ymm10
    vpaddw      ymm9, ymm9, ymm11
%assign f2_q f2_q + 2
%endrep
    vpaddw      ymm14, ymm14, ymm9
    vpmaddwd    ymm14, ymm14, [rsp + F2_SC + 32 * %1]
    vpaddd      ymm15, ymm15, ymm14
%endmacro

; F2_SUB4 j: I_t (ymm8 + t) += sc_j T_j of the 8 rows for the 4 tokens at
; rsi + t * Q4KF_XQS, the sub-block's codes loaded once (ymm0..7)
%macro F2_SUB4 1
%assign f2_q 0
%rep 8
    vmovdqa     ymm%[f2_q], [rsp + F2_C + (8 * %1 + f2_q) * 32]
%assign f2_q f2_q + 1
%endrep
%assign f2_t 0
%rep 4
%assign f2_r 8 + f2_t
    vpbroadcastd ymm15, [rsi + f2_t * Q4KF_XQS + 32 * %1]
    vpmaddubsw  ymm12, ymm0, ymm15
%assign f2_q 1
%rep 7
    vpbroadcastd ymm15, [rsi + f2_t * Q4KF_XQS + 32 * %1 + 4 * f2_q]
    vpmaddubsw  ymm13, ymm%[f2_q], ymm15
    vpaddw      ymm12, ymm12, ymm13
%assign f2_q f2_q + 1
%endrep
    vpmaddwd    ymm12, ymm12, [rsp + F2_SC + 32 * %1]
    vpaddd      ymm%[f2_r], ymm%[f2_r], ymm12
%assign f2_t f2_t + 1
%endrep
%endmacro

; F2_FIN I, t: the token r12 + t's F (at r11 + 32 t) += float(I) fl(d xs) -
; float(M) fl(dmin xs); clobbers ymm12..15 (I in ymm8 .. 11 or ymm15)
%macro F2_FIN 2
    lea     rax, [r12 + %2]
    mov     rcx, rax
    shr     rax, 4
    and     ecx, 15
    imul    rdx, rax, Q4KF_SG
    lea     rdx, [rdx + rcx * 4]
    add     rdx, r13                    ; the token's S pairs
    imul    rax, rax, Q4KF_XG
    lea     rax, [rax + rcx * 4]
    add     rax, r14                    ; its xs
    vpbroadcastd ymm12, [rdx]
    vpmaddwd    ymm13, ymm12, [rsp + F2_MP]
    vpbroadcastd ymm12, [rdx + 64]
    vpmaddwd    ymm12, ymm12, [rsp + F2_MP + 32]
    vpaddd      ymm13, ymm13, ymm12
    vpbroadcastd ymm12, [rdx + 128]
    vpmaddwd    ymm12, ymm12, [rsp + F2_MP + 64]
    vpaddd      ymm13, ymm13, ymm12
    vpbroadcastd ymm12, [rdx + 192]
    vpmaddwd    ymm12, ymm12, [rsp + F2_MP + 96]
    vpaddd      ymm13, ymm13, ymm12
    vbroadcastss ymm12, [rax]
    vmulps      ymm14, ymm12, [rsp + F2_D]      ; fl(d * xs)
    vmulps      ymm12, ymm12, [rsp + F2_DM]     ; fl(dmin * xs)
    vcvtdq2ps   %1, %1
    vcvtdq2ps   ymm13, ymm13
    vmovaps     ymm15, [r11 + 32 * %2]
    vfmadd231ps ymm15, %1, ymm14
    vfnmadd231ps ymm15, ymm13, ymm12
    vmovaps     [r11 + 32 * %2], ymm15
%endmacro

; ----------------------------------------------------------------------------
; q4kf2_batch_range(W rdi, (unused), out rdx, K rcx, r0 r8, r1 r9): rows
; [r0, r1) for tokens [0, q4kf_nf), out + t * q8b_out_stride (K a multiple
; of 256; the activations from q4kf2_quant / q4kf_quant)
; ----------------------------------------------------------------------------
q4kf2_batch_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, F2_FRAME
    and     rsp, -32
    mov     [rsp + F2_SP], rax
    mov     [rsp + F2_W], rdi
    mov     [rsp + F2_OUT], rdx
    mov     [rsp + F2_K], rcx
    mov     [rsp + F2_R1], r9
    mov     [rsp + F2_ROW], r8
    mov     rax, rcx
    shr     rax, 1
    mov     rbx, rcx
    shr     rbx, 4
    add     rax, rbx
    mov     [rsp + F2_STRIDE], rax      ; row stride = K/2 + K/16
    mov     rax, [rel q4kf_nf]
    mov     [rsp + F2_NF], rax
    test    rax, rax
    jz      .done

.block:
    mov     rax, [rsp + F2_ROW]
    mov     rcx, [rsp + F2_R1]
    sub     rcx, rax
    jbe     .done
    cmp     rcx, 8
    jbe     .rows
    mov     ecx, 8
.rows:
    mov     [rsp + F2_ROWS], rcx
    mov     r8, [rsp + F2_STRIDE]
    xor     edx, edx
    xor     r9d, r9d
.off:
    mov     [rsp + F2_OFF + 8 * r9], rdx
    inc     r9
    cmp     r9, rcx
    jae     .off_last
    add     rdx, r8
.off_last:
    cmp     r9, 8
    jb      .off
    imul    rax, r8
    add     rax, [rsp + F2_W]
    mov     [rsp + F2_BASE], rax
    vpxor   ymm0, ymm0, ymm0
    mov     rcx, [rsp + F2_NF]
    lea     rdi, [rsp + F2_F]
.zf:
    vmovdqa [rdi], ymm0
    add     rdi, 32
    dec     rcx
    jnz     .zf
    mov     qword [rsp + F2_SB], 0

.sb:
    ; the 8 rows' headers: d, dmin, sc_j | sc_j << 16, m pairs
    mov     rbx, [rsp + F2_K]
    shr     rbx, 1
    add     rbx, [rsp + F2_BASE]
    mov     rax, [rsp + F2_SB]
    shl     rax, 4
    add     rbx, rax                    ; row 0's header of this super-block
%assign f2_i 0
%rep 8
    mov     rax, [rsp + F2_OFF + 8 * f2_i]
    lea     r13, [rbx + rax]
    movzx   eax, word [r13]
    mov     [rsp + F2_DH + 2 * f2_i], ax
    movzx   eax, word [r13 + 2]
    mov     [rsp + F2_DMH + 2 * f2_i], ax
    mov     r14d, [r13 + 12]            ; high bits: sc j at 2j, m j at 16 + 2j
%assign f2_j 0
%rep 8
    movzx   eax, byte [r13 + 4 + f2_j]
    mov     ecx, eax
    and     eax, 15
    shr     ecx, 4
    mov     edx, r14d
    shr     edx, 2 * f2_j
    and     edx, 3
    shl     edx, 4
    or      eax, edx                    ; sc_j
    mov     edx, r14d
    shr     edx, 16 + 2 * f2_j
    and     edx, 3
    shl     edx, 4
    or      ecx, edx                    ; m_j
    mov     edx, eax
    shl     edx, 16
    or      eax, edx
    mov     [rsp + F2_SC + 32 * f2_j + 4 * f2_i], eax
    mov     [rsp + F2_MP + 32 * (f2_j / 2) + 4 * f2_i + 2 * (f2_j % 2)], cx
%assign f2_j f2_j + 1
%endrep
%assign f2_i f2_i + 1
%endrep
    vmovdqu     xmm0, [rsp + F2_DH]
    vcvtph2ps   ymm0, xmm0
    vmovaps     [rsp + F2_D], ymm0
    vmovdqu     xmm0, [rsp + F2_DMH]
    vcvtph2ps   ymm0, xmm0
    vmovaps     [rsp + F2_DM], ymm0

    ; the codes: per pair p of sub-blocks the 8 rows' 32 code bytes,
    ; transposed (quad q of row i in lane i), low nibbles (sub-block 2p) and
    ; high (2p + 1)
    mov     rbx, [rsp + F2_SB]
    shl     rbx, 7
    add     rbx, [rsp + F2_BASE]        ; row 0's codes of this super-block
    xor     r12d, r12d                  ; p
.pair:
%assign f2_i 0
%rep 8
    mov     rax, [rsp + F2_OFF + 8 * f2_i]
    vmovdqu ymm%[f2_i], [rbx + rax]
%assign f2_i f2_i + 1
%endrep
    vpunpckldq  ymm8, ymm0, ymm1
    vpunpckhdq  ymm9, ymm0, ymm1
    vpunpckldq  ymm10, ymm2, ymm3
    vpunpckhdq  ymm11, ymm2, ymm3
    vpunpckldq  ymm12, ymm4, ymm5
    vpunpckhdq  ymm13, ymm4, ymm5
    vpunpckldq  ymm14, ymm6, ymm7
    vpunpckhdq  ymm15, ymm6, ymm7
    vpunpcklqdq ymm0, ymm8, ymm10       ; quads 0 | 4 of rows 0..3
    vpunpckhqdq ymm1, ymm8, ymm10       ; 1 | 5
    vpunpcklqdq ymm2, ymm9, ymm11       ; 2 | 6
    vpunpckhqdq ymm3, ymm9, ymm11       ; 3 | 7
    vpunpcklqdq ymm4, ymm12, ymm14      ; rows 4..7
    vpunpckhqdq ymm5, ymm12, ymm14
    vpunpcklqdq ymm6, ymm13, ymm15
    vpunpckhqdq ymm7, ymm13, ymm15
    vperm2i128  ymm8, ymm0, ymm4, 0x20  ; quad 0
    vperm2i128  ymm12, ymm0, ymm4, 0x31 ; quad 4
    vperm2i128  ymm9, ymm1, ymm5, 0x20  ; quad 1
    vperm2i128  ymm13, ymm1, ymm5, 0x31 ; quad 5
    vperm2i128  ymm10, ymm2, ymm6, 0x20 ; quad 2
    vperm2i128  ymm14, ymm2, ymm6, 0x31 ; quad 6
    vperm2i128  ymm11, ymm3, ymm7, 0x20 ; quad 3
    vperm2i128  ymm15, ymm3, ymm7, 0x31 ; quad 7
    vmovdqa     ymm7, [rel q4kf2_m0f]
    mov     rax, r12
    shl     rax, 9                      ; 2p sub-blocks x 256 B
    lea     rdi, [rsp + F2_C + rax]
%assign f2_q 0
%rep 8
%assign f2_r 8 + f2_q
    vpand       ymm0, ymm%[f2_r], ymm7
    vpsrlw      ymm1, ymm%[f2_r], 4
    vpand       ymm1, ymm1, ymm7
    vmovdqa     [rdi + 32 * f2_q], ymm0
    vmovdqa     [rdi + 256 + 32 * f2_q], ymm1
%assign f2_q f2_q + 1
%endrep
    add     rbx, 32
    inc     r12d
    cmp     r12d, 4
    jb      .pair

    ; the tokens
    mov     rax, [rsp + F2_SB]
    lea     rsi, [rel q4kf_xq]
    mov     rdx, rax
    shl     rdx, 8
    add     rsi, rdx                    ; token 0's codes of this super-block
    lea     r13, [rel q4kf_s]
    add     r13, rdx                    ; + sb * 256
    lea     r14, [rel q4kf_xs]
    shl     rax, 6
    add     r14, rax                    ; + sb * 64
    lea     r11, [rsp + F2_F]
    xor     r12d, r12d                  ; token
.tok4:
    lea     rax, [r12 + 4]
    cmp     rax, [rsp + F2_NF]
    ja      .tok
    vpxor       ymm8, ymm8, ymm8
    vpxor       ymm9, ymm9, ymm9
    vpxor       ymm10, ymm10, ymm10
    vpxor       ymm11, ymm11, ymm11
    F2_SUB4     0
    F2_SUB4     1
    F2_SUB4     2
    F2_SUB4     3
    F2_SUB4     4
    F2_SUB4     5
    F2_SUB4     6
    F2_SUB4     7
    F2_FIN      ymm8, 0
    F2_FIN      ymm9, 1
    F2_FIN      ymm10, 2
    F2_FIN      ymm11, 3
    add     rsi, 4 * Q4KF_XQS
    add     r11, 128
    add     r12, 4
    jmp     .tok4
.tok:
    cmp     r12, [rsp + F2_NF]
    jae     .sb_next
    vpxor       ymm15, ymm15, ymm15
    F2_SUB      0
    F2_SUB      1
    F2_SUB      2
    F2_SUB      3
    F2_SUB      4
    F2_SUB      5
    F2_SUB      6
    F2_SUB      7
    ; M = sum_j m_j S_j; F += float(I) fl(d xs) - float(M) fl(dmin xs)
    mov     rax, r12
    shr     rax, 4
    imul    rax, rax, Q4KF_SG
    mov     rcx, r12
    and     ecx, 15
    lea     rax, [rax + rcx * 4]
    lea     r8, [r13 + rax]             ; the token's S pairs
    mov     rax, r12
    shr     rax, 4
    imul    rax, rax, Q4KF_XG
    lea     rax, [rax + rcx * 4]
    lea     r9, [r14 + rax]             ; its xs
    vpbroadcastd ymm12, [r8]
    vpmaddwd    ymm11, ymm12, [rsp + F2_MP]
    vpbroadcastd ymm12, [r8 + 64]
    vpmaddwd    ymm12, ymm12, [rsp + F2_MP + 32]
    vpaddd      ymm11, ymm11, ymm12
    vpbroadcastd ymm12, [r8 + 128]
    vpmaddwd    ymm12, ymm12, [rsp + F2_MP + 64]
    vpaddd      ymm11, ymm11, ymm12
    vpbroadcastd ymm12, [r8 + 192]
    vpmaddwd    ymm12, ymm12, [rsp + F2_MP + 96]
    vpaddd      ymm11, ymm11, ymm12
    vbroadcastss ymm12, [r9]
    vmulps      ymm10, ymm12, [rsp + F2_D]      ; fl(d * xs)
    vmulps      ymm9, ymm12, [rsp + F2_DM]      ; fl(dmin * xs)
    vcvtdq2ps   ymm15, ymm15
    vcvtdq2ps   ymm11, ymm11
    vmovaps     ymm8, [r11]
    vfmadd231ps ymm8, ymm15, ymm10
    vfnmadd231ps ymm8, ymm11, ymm9
    vmovaps     [r11], ymm8
    add     rsi, Q4KF_XQS
    add     r11, 32
    inc     r12
    jmp     .tok

.sb_next:
    inc     qword [rsp + F2_SB]
    mov     rax, [rsp + F2_SB]
    shl     rax, 8
    cmp     rax, [rsp + F2_K]
    jb      .sb

    ; the block's rows of every token
    mov     rax, [rsp + F2_ROWS]
    shl     rax, 2
    lea     rcx, [rel q4kf2_mask]
    neg     rax
    vmovdqu ymm1, [rcx + 32 + rax]      ; lanes below rows: all ones
    mov     r8, [rsp + F2_OUT]
    mov     rdx, [rsp + F2_ROW]
    lea     r8, [r8 + rdx * 4]
    mov     r9, [rel q8b_out_stride]
    lea     rdx, [rsp + F2_F]
    mov     rcx, [rsp + F2_NF]
.st:
    vmovaps     ymm0, [rdx]
    vmaskmovps  [r8], ymm1, ymm0
    add     r8, r9
    add     rdx, 32
    dec     rcx
    jnz     .st
    add     qword [rsp + F2_ROW], 8
    jmp     .block

.done:
    vzeroupper
    mov     rsp, [rsp + F2_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_batch_range with g_q4kf_on, no VNNI: tokens [0, q4kf_nf) on q4kf2, the
; rest on q4b_avx2's exact rows (from q4kf_nf: q4b_t0)
q4kf2_split:
    push    rdi
    push    rdx
    push    rcx
    push    r8
    push    r9
    cmp     qword [rel q4kf_nf], 0
    je      .rest
    call    q4kf2_batch_range
.rest:
    pop     r9
    pop     r8
    pop     rcx
    pop     rdx
    pop     rdi
    mov     rax, [rel q4kf_nf]
    cmp     rax, [rel q8b_n]
    jb      q4b_avx2
    ret

; q4b_any: q4_batch_range's AVX2 path. Q4_K with q4kf on (no VNNI, K a
; multiple of 256): q4kf2_split; else q4b_avx2
q4b_any:
    cmp     dword [rel g_wq4], 2
    jne     q4b_avx2
    cmp     dword [rel g_q4kf_on], 0
    je      q4b_avx2
    test    ecx, 255
    jnz     q4b_avx2
    jmp     q4kf2_split

; q4kf_quant_any: q4kf_quant (AVX-512) where the VNNI kernels run, else
; q4kf2_quant
q4kf_quant_any:
    cmp     dword [rel g_q8vnni], 0
    jne     q4kf_quant
    jmp     q4kf2_quant

; ----------------------------------------------------------------------------
; void q4kf2_quant(const float *x, uint64 K, uint64 b): q4kf_quant on AVX2,
; the same codes, S and xs. Thread-safe for distinct b.
; ----------------------------------------------------------------------------
q4kf2_quant:
    test    esi, 255
    jnz     .ret
    push    rbx
    push    r12
    imul    rax, rdx, Q4KF_XQS
    lea     r8, [rel q4kf_xq]
    add     r8, rax                     ; codes
    mov     rax, rdx
    shr     rax, 4
    and     edx, 15
    imul    r9, rax, Q4KF_SG
    lea     rcx, [rel q4kf_s]
    add     r9, rcx
    lea     r9, [r9 + rdx * 4]          ; S, this token's lane
    imul    r10, rax, Q4KF_XG
    lea     rcx, [rel q4kf_xs]
    add     r10, rcx
    lea     r10, [r10 + rdx * 4]        ; xs, this token's lane
    vbroadcastss ymm13, [rel q4kf_abs]
    vpbroadcastd ymm14, [rel q4kf_m127]
    vpbroadcastd ymm15, [rel q4kf_p127]
    vmovdqu     ymm12, [rel q4kf2_perm]
    xor     r11d, r11d                  ; offset in x (bytes)
.sb:
    vandps      ymm0, ymm13, [rdi + r11]
%assign f2_i 1
%rep 31
    vandps      ymm1, ymm13, [rdi + r11 + 32 * f2_i]
    vmaxps      ymm0, ymm0, ymm1
%assign f2_i f2_i + 1
%endrep
    vextractf128 xmm1, ymm0, 1
    vmaxps      xmm0, xmm0, xmm1
    vmovhlps    xmm1, xmm1, xmm0
    vmaxps      xmm0, xmm0, xmm1
    vmovshdup   xmm1, xmm0
    vmaxss      xmm0, xmm0, xmm1            ; max |x|
    vmulss      xmm1, xmm0, [rel q4kf_inv127]
    vmovss      [r10], xmm1                 ; xs
    vxorps      xmm2, xmm2, xmm2
    vucomiss    xmm0, xmm2
    jbe         .idv
    vmovss      xmm2, [rel q4kf_f127]
    vdivss      xmm2, xmm2, xmm0            ; 127 / max
.idv:
    vbroadcastss ymm2, xmm2
    xor     ebx, ebx                        ; sub-block
.blk:
    vmulps      ymm3, ymm2, [rdi + r11]
    vmulps      ymm4, ymm2, [rdi + r11 + 32]
    vmulps      ymm5, ymm2, [rdi + r11 + 64]
    vmulps      ymm6, ymm2, [rdi + r11 + 96]
    vcvtps2dq   ymm3, ymm3
    vcvtps2dq   ymm4, ymm4
    vcvtps2dq   ymm5, ymm5
    vcvtps2dq   ymm6, ymm6
    vpmaxsd     ymm3, ymm3, ymm14
    vpmaxsd     ymm4, ymm4, ymm14
    vpmaxsd     ymm5, ymm5, ymm14
    vpmaxsd     ymm6, ymm6, ymm14
    vpminsd     ymm3, ymm3, ymm15
    vpminsd     ymm4, ymm4, ymm15
    vpminsd     ymm5, ymm5, ymm15
    vpminsd     ymm6, ymm6, ymm15
    vpaddd      ymm7, ymm3, ymm4
    vpaddd      ymm8, ymm5, ymm6
    vpaddd      ymm7, ymm7, ymm8
    vextracti128 xmm8, ymm7, 1
    vpaddd      xmm7, xmm7, xmm8
    vpshufd     xmm8, xmm7, 0x4E
    vpaddd      xmm7, xmm7, xmm8
    vpshufd     xmm8, xmm7, 0xB1
    vpaddd      xmm7, xmm7, xmm8
    vmovd       eax, xmm7                   ; S_j
    vpackssdw   ymm3, ymm3, ymm4            ; words: 0-3 8-11 | 4-7 12-15
    vpackssdw   ymm5, ymm5, ymm6            ; 16-19 24-27 | 20-23 28-31
    vpacksswb   ymm3, ymm3, ymm5            ; bytes: 0-3 8-11 16-19 24-27 | 4-7 ...
    vpermd      ymm3, ymm12, ymm3           ; 0 .. 31 in order
    mov         rcx, r11
    shr         rcx, 2
    vmovdqu     [r8 + rcx], ymm3
    mov         ecx, ebx
    shr         ecx, 1
    shl         ecx, 6                      ; p * 64
    mov         r12d, ebx
    and         r12d, 1
    lea         rcx, [rcx + r12 * 2]
    mov         [r9 + rcx], ax
    add         r11, 128
    inc         ebx
    cmp         ebx, 8
    jb          .blk
    add         r9, 256
    add         r10, 64
    mov         rax, rsi
    shl         rax, 2
    cmp         r11, rax
    jb          .sb
    vzeroupper
    pop     r12
    pop     rbx
.ret:
    ret

section .rodata
align 32
q4kf2_m0f:  times 32 db 0x0F
q4kf2_perm: dd 0, 4, 1, 5, 2, 6, 3, 7
q4kf2_mask: times 8 dd -1
            times 8 dd 0

section .text

section Q8X_TEXT
; ----------------------------------------------------------------------------
; q6v2_range / q6v2_range_b: q6v_range / q6v_range_b (matmul_q6k.inc) on AVX2,
; for --fast-native without AVX-512 VNNI: the same integers T_b and the same
; fused steps in the same order, so the same bytes. Per 32-weight block,
; vpmaddubsw of the 6-bit codes (at most 63) with the activation codes
; (2 x 63 x 127 = 16002 a word), vpmaddwd by the two 16-weight scales.
; ----------------------------------------------------------------------------
q6v_any:
    cmp     dword [rel g_q8vnni], 0
    jne     q6v_range
    jmp     q6v2_range
q6v_b_any:
    cmp     dword [rel g_q8vnni], 0
    jne     q6v_range_b
    jmp     q6v2_range_b

q6v2_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    jmp     q6v2_body
q6v2_range_b:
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
q6v2_body:
    mov     rdi, [rel g_q6w]            ; the Q6_K rows
    ; S16 on the stack: the sum of each 16 activation codes, a word each;
    ; [rsp] 32 B: the super-block's scales as words
    mov     r15, rsp
    mov     rax, rcx
    shr     rax, 3                      ; K / 16 words
    add     rax, 96
    sub     rsp, rax
    and     rsp, -32
    vpbroadcastb ymm15, [rel q8_one8]
    vpcmpeqw ymm14, ymm14, ymm14
    vpsrlw  ymm14, ymm14, 15            ; words of 1
    xor     eax, eax                    ; xq offset
    lea     r10, [rsp + 32]             ; S16
.s16:
    vpmaddubsw ymm0, ymm15, [r11 + rax] ; pairs
    vpmaddwd ymm0, ymm0, ymm14          ; sums of 4
    vphaddd ymm0, ymm0, ymm0
    vphaddd ymm0, ymm0, ymm0            ; lane i: the sum of its 16 in dword 0
    vmovd   ebx, xmm0
    mov     [r10], bx
    vextracti128 xmm0, ymm0, 1
    vmovd   ebx, xmm0
    mov     [r10 + 2], bx
    add     rax, 32
    add     r10, 4
    cmp     rax, rcx
    jb      .s16
    mov     r12, rcx
    shr     r12, 8                      ; super-blocks per row
    imul    r13, r12, 210               ; row bytes
    mov     rax, r8
    imul    rax, r13
    add     rdi, rax                    ; row r0
.row:
    cmp     r8, r9
    jae     .done
    vxorps  xmm10, xmm10, xmm10         ; F0..F3
    mov     rsi, rdi                    ; super-block
    mov     r10, r11                    ; xq
    mov     rbx, rbp                    ; xs
    lea     rcx, [rsp + 32]             ; S16
    mov     r14, r12
.sb:
    vpmovsxbw ymm6, [rsi + 192]         ; sc[0..15] as words
    vmovdqa [rsp], ymm6
    vpmaddwd ymm9, ymm6, [rcx]          ; per block: sum of sc_j * S16_j
    vpslld  ymm9, ymm9, 5               ; times 32
%assign h 0
%rep 2
    vmovdqu ymm0, [rsi + 64*h]          ; ql of weights 128h + 0 .. 31
    vmovdqu ymm1, [rsi + 64*h + 32]     ; ... 32 .. 63
    vmovdqu ymm2, [rsi + 128 + 32*h]    ; qh
%assign c 0
%rep 4
%if c == 0
    vpand   ymm3, ymm0, [rel q4kf2_m0f]
    vpsllw  ymm4, ymm2, 4
%elif c == 1
    vpand   ymm3, ymm1, [rel q4kf2_m0f]
    vpsllw  ymm4, ymm2, 2
%elif c == 2
    vpsrlw  ymm3, ymm0, 4
    vpand   ymm3, ymm3, [rel q4kf2_m0f]
    vmovdqa ymm4, ymm2
%else
    vpsrlw  ymm3, ymm1, 4
    vpand   ymm3, ymm3, [rel q4kf2_m0f]
    vpsrlw  ymm4, ymm2, 2
%endif
    vpand   ymm4, ymm4, [rel q6v2_m30]
    vpor    ymm3, ymm3, ymm4            ; q of block 4h + c
    vpmaddubsw ymm3, ymm3, [r10 + 128*h + 32*c] ; pairs of q * x
%assign b 4*h + c
    vpbroadcastw xmm4, [rsp + 4*b]
    vpbroadcastw xmm5, [rsp + 4*b + 2]
    vinserti128 ymm4, ymm4, xmm5, 1     ; sc_2b (weights 0-15), sc_2b+1
%if c == 0
    vpmaddwd ymm6, ymm3, ymm4
%elif c == 1
    vpmaddwd ymm7, ymm3, ymm4
%elif c == 2
    vpmaddwd ymm11, ymm3, ymm4
%else
    vpmaddwd ymm12, ymm3, ymm4
%endif
%assign c c+1
%endrep
    ; ymm6, 7, 11, 12: blocks 4h .. 4h + 3, 8 partial totals each
    vphaddd ymm0, ymm6, ymm7
    vphaddd ymm2, ymm11, ymm12
    vphaddd ymm0, ymm0, ymm2            ; lane 0 / 1: blocks' first / second halves
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm %+ h, xmm0, xmm1        ; T' of blocks 4h .. 4h + 3
%if h == 0
    vmovdqa xmm8, xmm0
%endif
%assign h h+1
%endrep
    ; xmm8: blocks 0 .. 3, xmm1: blocks 4 .. 7
    vinserti128 ymm13, ymm8, xmm1, 1
    vpsubd  ymm13, ymm13, ymm9          ; T_b: sum of sc * (q - 32) * x
    vcvtdq2ps ymm13, ymm13
    vpbroadcastw xmm7, [rsi + 208]
    vcvtph2ps ymm7, xmm7                ; d
    vmulps  ymm14, ymm7, [rbx]          ; fl(d * xs_b)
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

section .rodata
align 32
q6v2_m30:   times 32 db 0x30

section .text

section Q8X_TEXT
; ----------------------------------------------------------------------------
; q6c2_rows: q6c_rows (matmul_q6k.inc: Q6_K rows -> the loader's Q8_0 rows)
; on AVX2, the same operations: v = sc * (q - 32), m = max |v| per 32, scale
; fp16(fl(fl(d m) / 127)), q8 = sign(v) trunc(fl(|v| A + C)) with r =
; fl(1 / (2 m)), A = fl(254 r), C = fl(m r + 2^-15) (fused); m = 0: zeros.
; Frame: [rsp] 256 B of v (words) per block pair... see below.
; ----------------------------------------------------------------------------
q6c_any:
    cmp     dword [rel g_q8vnni], 0
    jne     q6c_rows
    jmp     q6c2_rows

%define Q6C2_V      0                   ; 8 blocks x 64 B: v as words
%define Q6C2_SC     512                 ; 16 scales as words
%define Q6C2_M      544                 ; 8 x dd m
%define Q6C2_A      576                 ; 8 x dd A
%define Q6C2_C      608                 ; 8 x dd C
%define Q6C2_FRAME  (640 + 32)

q6c2_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15, rsp
    sub     rsp, Q6C2_FRAME
    and     rsp, -32
    test    rcx, rcx
    jz      .ret
    mov     r12, rdx                    ; K
    mov     r13, rcx                    ; rows
.row:
    mov     r14, r12
    shr     r14, 8                      ; super-blocks
    mov     rbx, rsi                    ; codes out
    lea     rbp, [rsi + r12]            ; scales out
.sb:
    vpmovsxbw ymm6, [rdi + 192]
    vmovdqa [rsp + Q6C2_SC], ymm6
    vpcmpeqw ymm7, ymm7, ymm7
    vpsrlw  ymm7, ymm7, 15
    vpsllw  ymm7, ymm7, 5               ; words of 32
%assign h 0
%rep 2
    vmovdqu ymm0, [rdi + 64*h]
    vmovdqu ymm1, [rdi + 64*h + 32]
    vmovdqu ymm2, [rdi + 128 + 32*h]
%assign c 0
%rep 4
%assign b 4*h + c
%if c == 0
    vpand   ymm3, ymm0, [rel q4kf2_m0f]
    vpsllw  ymm4, ymm2, 4
%elif c == 1
    vpand   ymm3, ymm1, [rel q4kf2_m0f]
    vpsllw  ymm4, ymm2, 2
%elif c == 2
    vpsrlw  ymm3, ymm0, 4
    vpand   ymm3, ymm3, [rel q4kf2_m0f]
    vmovdqa ymm4, ymm2
%else
    vpsrlw  ymm3, ymm1, 4
    vpand   ymm3, ymm3, [rel q4kf2_m0f]
    vpsrlw  ymm4, ymm2, 2
%endif
    vpand   ymm4, ymm4, [rel q6v2_m30]
    vpor    ymm3, ymm3, ymm4            ; q of block b
    vpmovzxbw ymm4, xmm3                ; weights 0 .. 15
    vextracti128 xmm3, ymm3, 1
    vpmovzxbw ymm5, xmm3                ; 16 .. 31
    vpsubw  ymm4, ymm4, ymm7
    vpsubw  ymm5, ymm5, ymm7            ; q - 32
    vpbroadcastw ymm3, [rsp + Q6C2_SC + 4*b]
    vpmullw ymm4, ymm4, ymm3            ; v
    vpbroadcastw ymm3, [rsp + Q6C2_SC + 4*b + 2]
    vpmullw ymm5, ymm5, ymm3
    vmovdqa [rsp + Q6C2_V + 64*b], ymm4
    vmovdqa [rsp + Q6C2_V + 64*b + 32], ymm5
    vpabsw  ymm4, ymm4
    vpabsw  ymm5, ymm5
    vpmaxuw ymm4, ymm4, ymm5
    vextracti128 xmm5, ymm4, 1
    vpmaxuw xmm4, xmm4, xmm5
    vpshufd xmm5, xmm4, 0x4E
    vpmaxuw xmm4, xmm4, xmm5
    vpshufd xmm5, xmm4, 0xB1
    vpmaxuw xmm4, xmm4, xmm5
    vpsrld  xmm5, xmm4, 16
    vpmaxuw xmm4, xmm4, xmm5
    vmovd   eax, xmm4
    movzx   eax, ax
    mov     [rsp + Q6C2_M + 4*b], eax   ; m
%assign c c+1
%endrep
%assign h h+1
%endrep
    ; the 8 blocks' scales and constants
    vmovdqa ymm0, [rsp + Q6C2_M]
    vpxor   ymm1, ymm1, ymm1
    vpcmpeqd ymm2, ymm0, ymm1           ; m = 0
    vcvtdq2ps ymm3, ymm0                ; m
    movzx   eax, word [rdi + 208]
    vmovd   xmm4, eax
    vcvtph2ps xmm4, xmm4
    vbroadcastss ymm4, xmm4             ; d
    vmulps  ymm5, ymm4, ymm3            ; fl(d * m)
    vdivps  ymm5, ymm5, [rel q6c_127x8]
    vcvtps2ph xmm5, ymm5, 0             ; round to nearest even
    vpackssdw xmm6, xmm2, xmm2          ; (the mask as words: lanes 0..3)
    vextracti128 xmm7, ymm2, 1
    vpackssdw xmm7, xmm7, xmm7
    vpunpcklqdq xmm6, xmm6, xmm7        ; 8 words of the m = 0 mask
    vpandn  xmm5, xmm6, xmm5            ; m = 0: scale 0
    vmovdqu [rbp], xmm5
    vaddps  ymm6, ymm3, ymm3            ; 2 m
    vbroadcastss ymm7, [rel q6c_one]
    vdivps  ymm7, ymm7, ymm6            ; r
    vmulps  ymm8, ymm7, [rel q6c_254x8] ; A
    vbroadcastss ymm9, [rel q6c_b15]
    vfmadd213ps ymm7, ymm3, ymm9        ; C = fl(m r + 2^-15)
    vandnps ymm8, ymm2, ymm8            ; m = 0: A = C = 0
    vandnps ymm7, ymm2, ymm7
    vmovaps [rsp + Q6C2_A], ymm8
    vmovaps [rsp + Q6C2_C], ymm7
    ; q8 of each block
    vbroadcastss ymm14, [rel q6c_abs]
    vbroadcastss ymm15, [rel q6c_sgn]
    vmovdqu ymm13, [rel q4kf2_perm]
%assign b 0
%rep 8
    vbroadcastss ymm10, [rsp + Q6C2_A + 4*b]
    vbroadcastss ymm11, [rsp + Q6C2_C + 4*b]
%assign g 0
%rep 4
    vpmovsxwd ymm %+ g, [rsp + Q6C2_V + 64*b + 16*g]
    vcvtdq2ps ymm %+ g, ymm %+ g        ; v
    vandps  ymm4, ymm %+ g, ymm14       ; |v|
    vfmadd213ps ymm4, ymm10, ymm11      ; |v| A + C
    vandps  ymm5, ymm %+ g, ymm15
    vorps   ymm4, ymm4, ymm5            ; sign of v
    vcvttps2dq ymm %+ g, ymm4
%assign g g+1
%endrep
    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm13, ymm0
    vmovdqu [rbx + 32*b], ymm0
%assign b b+1
%endrep
    add     rbx, 256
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
    mov     rsp, r15
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .text

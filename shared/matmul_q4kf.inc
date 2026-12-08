; ============================================================================
; matmul_q4kf.inc -- fast prompt chunks against Q4_K matrices on AVX-512 VNNI
; (q4kf), included by matmul.asm inside %if Q8V after matmul_q4kv.inc.
;
; While g_q4kf_on is set (transformer_prefill with --fast or --fast-prompt,
; no --no-q4k-batch, matmul_q4kf_set), q8v_quant also quantizes the chunk's
; first q4kf_nf inputs with one scale per 256 values (q4kf_quant, the shape
; of llama.cpp's q8_K and of the ARM fast build's q4kb), and q4_batch_range
; sends Q4_K matrices to q4kf_batch_range for those tokens. The rest of the
; chunk (the prompt's last token, whose logits are taken) goes through the
; exact kernel, q4kv_batch_range, from token q4k_tstart = q4kf_nf.
;
; Per (row, token), as aarch64/q4kb.inc:
;   row = sum over super-blocks of
;         float(sum_j sc_j * T_j) * fl(d * xs)       (fused multiply-add)
;       - float(sum_j m_j * S_j)  * fl(dmin * xs)    (fused multiply-subtract)
; T_j = sum of sub-block j's unsigned codes times the activation codes,
; S_j = sum of its activation codes, xs = the super-block's activation scale.
; The integer sums are exact (|sum sc T| <= 8 * 63 * 32 * 15 * 127 < 2^31),
; so their order does not matter; every (row, token) runs the same float
; operations, so the bytes do not depend on the tile, the thread count or
; the chunk. They differ from the exact kernels' (other activation scales),
; as llama.cpp's do.
;
; Activations, q4kf_quant (codes = round(x * fl(127 / max|x|)), clamped to
; [-127, 127]; xs = fl(max|x| * fl(1/127)); 0 codes and xs 0 when max is 0):
;   q4kf_xq + t * Q8B_XQ_STRIDE: the K codes of token t
;   q4kf_s + (t / 16) * Q4KF_SG + sb * 256 + p * 64 + (t % 16) * 4:
;       int16 S_2p, S_2p+1 of super-block sb (p = 0..3)
;   q4kf_xs + (t / 16) * Q4KF_XG + sb * 64 + (t % 16) * 4: xs
;
; In: rdi = W, rdx = out (token 0), rcx = K, r8 = r0, r9 = r1.
; ============================================================================

%define Q4KF_XQS        Q8B_XQ_STRIDE
%define Q4KF_SG         PREFILL_MAX_K                   ; per 16 tokens: K/256 x 256 B
%define Q4KF_XG         ((PREFILL_MAX_K / 256) * 64)    ; per 16 tokens: K/256 x 64 B

; frame (64-byte aligned): F and I of the pass's 16 tokens (16 rows each), the
; super-block's decoded scales, the group's transposed codes, the block's row
; offsets, scalars
%define QR_F        0                   ; 16 x 64: F, lane r = row r
%define QR_I        1024                ; 16 x 64: sum_j sc_j T_j of the super-block
%define QR_SC       2048                ; 8 x 64: sc_j as int32
%define QR_MP       2560                ; 4 x 64: (m_2p, m_2p+1) as int16 pairs
%define QR_D        2816                ; d as float
%define QR_DM       2880                ; dmin as float
%define QR_T        2944                ; 8 x 64: the group's codes, row r in lane r
%define QR_OFF      3456                ; 16 x 8: row i's offset, min(i, rows - 1) * stride
%define QR_W        3584
%define QR_OUT      3592
%define QR_K        3600
%define QR_STRIDE   3608
%define QR_R1       3616
%define QR_ROW      3624                ; block start
%define QR_T0       3632
%define QR_SBN      3640                ; super-blocks left
%define QR_SP       3648                ; caller's rsp
%define QR_FRAME    (3648 + 8 + 64)

; QR_LOAD: the 32 code bytes at r13 of the block's 16 rows, transposed so that
; dword lane r of [rsp + QR_T + 64 q] holds dword q of row r
%macro QR_LOAD 0
%assign qr_i 0
%rep 8
    mov         r8, [rsp + QR_OFF + 8 * qr_i]
    mov         r9, [rsp + QR_OFF + 8 * qr_i + 64]
    vmovdqu     ymm%[qr_i], [r13 + r8]
    vinserti64x4 zmm%[qr_i], zmm%[qr_i], [r13 + r9], 1
%assign qr_i qr_i + 1
%endrep
    ; per 128-bit chunk: rows 2k, 2k+1 interleaved, then rows 4k .. 4k+3
%assign qr_i 0
%rep 4
%assign qr_a 2 * qr_i
%assign qr_b 2 * qr_i + 1
%assign qr_c 8 + 2 * qr_i
%assign qr_d 9 + 2 * qr_i
    vpunpckldq  zmm%[qr_c], zmm%[qr_a], zmm%[qr_b]
    vpunpckhdq  zmm%[qr_d], zmm%[qr_a], zmm%[qr_b]
%assign qr_i qr_i + 1
%endrep
    vpunpcklqdq zmm0, zmm8, zmm10
    vpunpckhqdq zmm1, zmm8, zmm10
    vpunpcklqdq zmm2, zmm9, zmm11
    vpunpckhqdq zmm3, zmm9, zmm11
    vpunpcklqdq zmm4, zmm12, zmm14
    vpunpckhqdq zmm5, zmm12, zmm14
    vpunpcklqdq zmm6, zmm13, zmm15
    vpunpckhqdq zmm7, zmm13, zmm15
    ; zmm i (rows 0-3 | 8-11) and zmm 4 + i (rows 4-7 | 12-15) hold dwords i
    ; and 4 + i: interleave their chunks
%assign qr_i 0
%rep 4
%assign qr_b 4 + qr_i
    vmovdqa64   zmm8, zmm%[qr_i]
    vpermt2q    zmm8, zmm25, zmm%[qr_b]
    vpermt2q    zmm%[qr_i], zmm26, zmm%[qr_b]
    vmovdqa32   [rsp + QR_T + 64 * qr_i], zmm8
    vmovdqa32   [rsp + QR_T + 64 * qr_i + 256], zmm%[qr_i]
%assign qr_i qr_i + 1
%endrep
%endmacro

; QR_SUB s: sub-block 2g + s (low nibbles for s = 0, high for 1) of the 16
; rows against the pass's 16 tokens (activations at rsi + 32 s):
; I_t += sc * T_t, sc at r10 + 64 s
%macro QR_SUB 1
%assign qr_q 0
%rep 8
%assign qr_w 16 + qr_q
%if %1
    vpsrlw      zmm%[qr_w], [rsp + QR_T + 64 * qr_q], 4
    vpandd      zmm%[qr_w], zmm%[qr_w], zmm24
%else
    vpandd      zmm%[qr_w], zmm24, [rsp + QR_T + 64 * qr_q]
%endif
%assign qr_q qr_q + 1
%endrep
%assign qr_t 0
%rep 16
    vpxord      zmm%[qr_t], zmm%[qr_t], zmm%[qr_t]
%assign qr_t qr_t + 1
%endrep
%assign qr_q 0
%rep 8
%assign qr_w 16 + qr_q
%assign qr_t 0
%rep 16
    vpdpbusd    zmm%[qr_t], zmm%[qr_w], [rsi + qr_t * Q4KF_XQS + 32 * %1 + 4 * qr_q]{1to16}
%assign qr_t qr_t + 1
%endrep
%assign qr_q qr_q + 1
%endrep
%assign qr_t 0
%rep 16
    vpmulld     zmm%[qr_t], zmm%[qr_t], [r10 + 64 * %1]
    vpaddd      zmm%[qr_t], zmm%[qr_t], [rsp + QR_I + 64 * qr_t]
    vmovdqa32   [rsp + QR_I + 64 * qr_t], zmm%[qr_t]
%assign qr_t qr_t + 1
%endrep
%endmacro

; QR_SCALES: sc_j (to QR_SC) and m pairs (to QR_MP) of the 16 rows from the
; header bytes 4..7 (zmm1), 8..11 (zmm2) and the high bits (zmm3)
%macro QR_SCALES 0
%assign qr_j 0
%rep 8
%if qr_j < 4
    vpsrld      zmm4, zmm1, 8 * qr_j
%else
    vpsrld      zmm4, zmm2, 8 * (qr_j - 4)
%endif
    vpsrld      zmm5, zmm4, 4
    vpandd      zmm4, zmm4, zmm28               ; sc_lo
    vpandd      zmm5, zmm5, zmm28               ; m_lo
    vpsrld      zmm6, zmm3, 2 * qr_j
    vpsrld      zmm7, zmm3, 16 + 2 * qr_j
    vpandd      zmm6, zmm6, zmm29
    vpandd      zmm7, zmm7, zmm29
    vpslld      zmm6, zmm6, 4
    vpslld      zmm7, zmm7, 4
    vpord       zmm4, zmm4, zmm6                ; sc_j
    vpord       zmm5, zmm5, zmm7                ; m_j
    vmovdqa32   [rsp + QR_SC + 64 * qr_j], zmm4
%if qr_j % 2 == 0
    vmovdqa32   zmm16, zmm5
%else
    vpslld      zmm5, zmm5, 16
    vpord       zmm16, zmm16, zmm5
    vmovdqa32   [rsp + QR_MP + 32 * (qr_j - 1)], zmm16
%endif
%assign qr_j qr_j + 1
%endrep
%endmacro

; QR_FIN: per token, M = sum_j m_j S_j, F += I * fl(d xs) - M * fl(dmin xs)
%macro QR_FIN 0
    vmovdqa32   zmm16, [rsp + QR_MP]
    vmovdqa32   zmm17, [rsp + QR_MP + 64]
    vmovdqa32   zmm18, [rsp + QR_MP + 128]
    vmovdqa32   zmm19, [rsp + QR_MP + 192]
    vmovaps     zmm20, [rsp + QR_D]
    vmovaps     zmm21, [rsp + QR_DM]
    vpxord      zmm22, zmm22, zmm22
%assign qr_t 0
%rep 16
    vpxord      zmm0, zmm0, zmm0
    vpdpwssd    zmm0, zmm16, [r15 + 4 * qr_t]{1to16}
    vpdpwssd    zmm0, zmm17, [r15 + 64 + 4 * qr_t]{1to16}
    vpdpwssd    zmm0, zmm18, [r15 + 128 + 4 * qr_t]{1to16}
    vpdpwssd    zmm0, zmm19, [r15 + 192 + 4 * qr_t]{1to16}
    vmulps      zmm1, zmm20, [rbp + 4 * qr_t]{1to16}    ; fl(d * xs)
    vmulps      zmm2, zmm21, [rbp + 4 * qr_t]{1to16}    ; fl(dmin * xs)
    vcvtdq2ps   zmm3, [rsp + QR_I + 64 * qr_t]
    vcvtdq2ps   zmm0, zmm0
    vmovaps     zmm4, [rsp + QR_F + 64 * qr_t]
    vfmadd231ps zmm4, zmm3, zmm1
    vfnmadd231ps zmm4, zmm0, zmm2
    vmovaps     [rsp + QR_F + 64 * qr_t], zmm4
    vmovdqa32   [rsp + QR_I + 64 * qr_t], zmm22
%assign qr_t qr_t + 1
%endrep
%endmacro

; ----------------------------------------------------------------------------
; Kernel: 16 rows (one per dword lane) against 16 tokens at a time. Per group
; of 64 weights (sub-blocks 2g, 2g+1) the 16 rows' code bytes are transposed
; once so that lane r holds row r's 4 codes at k .. k+3; per token vpdpbusd
; with the token's 4 activation codes broadcast gives T_j of all 16 rows with
; no reduction across lanes, then I += sc_j * T_j (int32, exact). Per
; super-block the min sums come from 4 vpdpwssd (m pairs of the rows x the
; token's S pair), then one conversion and fused multiply-add / -subtract
; each, the same integers and float steps per (row, token) as aarch64/q4kb.inc.
; In: rdi = W, rdx = out (token 0), rcx = K, r8 = r0, r9 = r1.
; ----------------------------------------------------------------------------
q4kf_batch_range:
%if Q8V
    cmp     dword [rel g_q8amx], 0
    je      .vnni
    cmp     qword [rel q4kf_nf], 16
    jae     q4kfa_range                 ; AMX-INT8, 16 tokens or more: the same bytes
.vnni:
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, QR_FRAME
    and     rsp, -64
    mov     [rsp + QR_SP], rax
    mov     [rsp + QR_W], rdi
    mov     [rsp + QR_OUT], rdx
    mov     [rsp + QR_K], rcx
    mov     rax, rcx
    shr     rax, 1
    mov     rbx, rcx
    shr     rbx, 4
    add     rax, rbx
    mov     [rsp + QR_STRIDE], rax      ; row stride = K/2 + K/16
    mov     [rsp + QR_R1], r9
    mov     [rsp + QR_ROW], r8

    vpbroadcastb zmm24, [rel q4_mask0f]
    vmovdqu64   zmm25, [rel q4kf_plo]
    vmovdqu64   zmm26, [rel q4kf_phi]
    vpbroadcastd zmm27, eax
    vpmulld     zmm27, zmm27, [rel q4kf_iota] ; gather index of row r: r * stride
    vpbroadcastd zmm28, [rel q4kf_dw15]
    vpbroadcastd zmm29, [rel q4k_dw3]

.block:
    mov     rax, [rsp + QR_ROW]
    mov     rcx, [rsp + QR_R1]
    sub     rcx, rax
    jbe     .done
    cmp     rcx, 16
    jbe     .rows
    mov     ecx, 16
.rows:
    ; row mask and clamped row offsets (no load past the block's last row)
    mov     edx, 1
    shl     edx, cl
    dec     edx
    kmovw   k1, edx
    mov     r8, [rsp + QR_STRIDE]
    xor     edx, edx                    ; offset
    xor     r9d, r9d                    ; i
.off:
    mov     [rsp + QR_OFF + 8 * r9], rdx
    inc     r9
    cmp     r9, rcx
    jae     .off_last
    add     rdx, r8
.off_last:
    cmp     r9, 16
    jb      .off
    imul    rax, r8
    add     rax, [rsp + QR_W]
    mov     rbx, rax                    ; block's codes
    mov     qword [rsp + QR_T0], 0

.pass:
    mov     rax, [rsp + QR_T0]
    cmp     rax, [rel q4kf_nf]
    jae     .block_next
    vpxord  zmm0, zmm0, zmm0
%assign qr_t 0
%rep 16
    vmovdqa32   [rsp + QR_F + 64 * qr_t], zmm0
    vmovdqa32   [rsp + QR_I + 64 * qr_t], zmm0
%assign qr_t qr_t + 1
%endrep
    mov     r13, rbx                    ; codes of group 0
    imul    rsi, rax, Q4KF_XQS
    lea     rcx, [rel q4kf_xq]
    add     rsi, rcx                    ; token t0's codes
    mov     r14, [rsp + QR_K]
    mov     rcx, r14
    shr     r14, 1
    add     r14, rbx                    ; super-block headers
    shr     rcx, 8
    mov     [rsp + QR_SBN], rcx
    mov     rcx, rax
    shr     rcx, 4
    mov     rdx, rax
    and     edx, 15
    imul    r15, rcx, Q4KF_SG
    lea     r15, [r15 + rdx * 4]
    lea     r8, [rel q4kf_s]
    add     r15, r8                     ; S of tokens t0.. (pair p at + 64 p)
    imul    rbp, rcx, Q4KF_XG
    lea     rbp, [rbp + rdx * 4]
    lea     r8, [rel q4kf_xs]
    add     rbp, r8                     ; xs of tokens t0..

.sb:
    ; the 16 rows' header: d|dmin, sc/m low bits, high bits
    vpxord      zmm0, zmm0, zmm0
    vpxord      zmm1, zmm1, zmm1
    vpxord      zmm2, zmm2, zmm2
    vpxord      zmm3, zmm3, zmm3
    kmovw       k2, k1
    vpgatherdd  zmm0{k2}, [r14 + zmm27]
    kmovw       k2, k1
    vpgatherdd  zmm1{k2}, [r14 + zmm27 + 4]
    kmovw       k2, k1
    vpgatherdd  zmm2{k2}, [r14 + zmm27 + 8]
    kmovw       k2, k1
    vpgatherdd  zmm3{k2}, [r14 + zmm27 + 12]
    vpmovdw     ymm4, zmm0
    vcvtph2ps   zmm4, ymm4
    vmovaps     [rsp + QR_D], zmm4
    vpsrld      zmm0, zmm0, 16
    vpmovdw     ymm4, zmm0
    vcvtph2ps   zmm4, ymm4
    vmovaps     [rsp + QR_DM], zmm4
    QR_SCALES

    lea     r10, [rsp + QR_SC]
    mov     ecx, 4
.group:
    QR_LOAD
    QR_SUB  0
    QR_SUB  1
    add     r13, 32
    add     rsi, 64
    add     r10, 128
    dec     ecx
    jnz     .group

    ; per token: M = sum_j m_j S_j, F += I * fl(d xs) - M * fl(dmin xs)
    vmovdqa32   zmm16, [rsp + QR_MP]
    vmovdqa32   zmm17, [rsp + QR_MP + 64]
    vmovdqa32   zmm18, [rsp + QR_MP + 128]
    vmovdqa32   zmm19, [rsp + QR_MP + 192]
    vmovaps     zmm20, [rsp + QR_D]
    vmovaps     zmm21, [rsp + QR_DM]
    vpxord      zmm22, zmm22, zmm22
    QR_FIN

    add     r14, 16
    add     r15, 256
    add     rbp, 64
    dec     qword [rsp + QR_SBN]
    jnz     .sb

    ; store tokens t0 .. min(t0 + 16, nf) - 1 of the block's rows
    mov     rcx, [rel q4kf_nf]
    mov     rax, [rsp + QR_T0]
    sub     rcx, rax
    cmp     rcx, 16
    jbe     .ntok
    mov     ecx, 16
.ntok:
    imul    rax, [rel q8b_out_stride]
    add     rax, [rsp + QR_OUT]
    mov     rdx, [rsp + QR_ROW]
    lea     rax, [rax + rdx * 4]
    lea     rdx, [rsp + QR_F]
.st:
    vmovaps     zmm0, [rdx]
    vmovups     [rax]{k1}, zmm0
    add     rax, [rel q8b_out_stride]
    add     rdx, 64
    dec     ecx
    jnz     .st
    add     qword [rsp + QR_T0], 16
    jmp     .pass
.block_next:
    add     qword [rsp + QR_ROW], 16
    jmp     .block
.done:
    vzeroupper
    mov     rsp, [rsp + QR_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if Q8V
; q4_batch_range with g_q4kf_on: tokens [0, q4kf_nf) here, the rest with the
; exact kernel (it starts at q4k_tstart = q4kf_nf).
q4kf_split:
    push    rdi
    push    rdx
    push    rcx
    push    r8
    push    r9
    cmp     qword [rel q4kf_nf], 0
    je      .rest
    call    q4kf_batch_range
.rest:
    pop     r9
    pop     r8
    pop     rcx
    pop     rdx
    pop     rdi
    mov     rax, [rel q4kf_nf]
    cmp     rax, [rel q8b_n]
    jb      q4kv_batch_range
    ret

%endif

; ----------------------------------------------------------------------------
; void q4kf_quant(const float *x, uint64 K, uint64 b): token b's q4kf inputs
; (K a multiple of 256; else nothing). Thread-safe for distinct b.
; ----------------------------------------------------------------------------
q4kf_quant:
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
    vpbroadcastd zmm28, [rel q4kf_abs]
    vpbroadcastd zmm29, [rel q4kf_m127]
    vpbroadcastd zmm30, [rel q4kf_p127]
    xor     r11d, r11d                  ; offset in x (bytes)
.sb:
    vandps      zmm0, zmm28, [rdi + r11]
%assign q4kf_i 1
%rep 15
    vandps      zmm1, zmm28, [rdi + r11 + 64 * q4kf_i]
    vmaxps      zmm0, zmm0, zmm1
%assign q4kf_i q4kf_i + 1
%endrep
    vextractf64x4 ymm1, zmm0, 1
    vmaxps      ymm0, ymm0, ymm1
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
    vbroadcastss zmm2, xmm2
    xor     ebx, ebx                        ; sub-block
.blk:
    vmulps      zmm3, zmm2, [rdi + r11]
    vmulps      zmm4, zmm2, [rdi + r11 + 64]
    vcvtps2dq   zmm3, zmm3
    vcvtps2dq   zmm4, zmm4
    vpmaxsd     zmm3, zmm3, zmm29
    vpmaxsd     zmm4, zmm4, zmm29
    vpminsd     zmm3, zmm3, zmm30
    vpminsd     zmm4, zmm4, zmm30
    mov         rax, r11
    shr         rax, 2
    vpmovdb     [r8 + rax], zmm3
    vpmovdb     [r8 + rax + 16], zmm4
    vpaddd      zmm3, zmm3, zmm4
    vextracti64x4 ymm4, zmm3, 1
    vpaddd      ymm3, ymm3, ymm4
    vextracti128 xmm4, ymm3, 1
    vpaddd      xmm3, xmm3, xmm4
    vpshufd     xmm4, xmm3, 0x4E
    vpaddd      xmm3, xmm3, xmm4
    vpshufd     xmm4, xmm3, 0xB1
    vpaddd      xmm3, xmm3, xmm4
    vmovd       eax, xmm3                   ; S_j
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

%if Q8V
; ----------------------------------------------------------------------------
; uint32 matmul_q4kf_set(uint32 on, uint64 nf): q4kf for the first nf tokens
; of the following chunks (on = 1, and the CPU has the VNNI kernels or fast
; mode is on without them: q4kf2), off
; with on = 0. Returns whether it is on. Main thread, between pool jobs.
; ----------------------------------------------------------------------------
matmul_q4kf_set:
    xor     eax, eax
    test    edi, edi
    jz      .set
    mov     eax, [rel g_q4kf_ok]        ; the VNNI kernels, or fast mode on AVX2 (q4kf2)
.set:
    mov     [rel g_q4kf_on], eax
    xor     ecx, ecx
    test    eax, eax
    cmovnz  rcx, rsi
    mov     [rel q4kf_nf], rcx
    mov     [rel q4k_tstart], rcx
    ret
%endif

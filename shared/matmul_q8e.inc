; ----------------------------------------------------------------------------
; q8e_batch_range: q8v_batch_range on Intel CPUs (g_cpu_intel), K a multiple
; of 128. Per (row, token) ROWDOT's operations in ROWDOT's order, as q8v:
;   acc[b % 4][q] += float(T_bq) * fl(sw_b * sx_b)   (fused), blocks b in
;     order, T_bq = the sum of the 4 products of block b's bytes 4q..4q+3,
;     exact
;   e_q = (acc0[q] + acc1[q]) + (acc2[q] + acc3[q]),
;   out = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7)).
; 16 rows (one per dword lane) against up to 8 tokens at a time, the
; accumulators of the 8 tokens in the frame. Per 32-weight block the rows'
; bytes are transposed once (lane r = row r's 4 bytes at k .. k+3, as w + 128
; for vpdpbusd); per token and block one vmulps gives fl(sw_b * sx_b) of the
; 16 rows, and per lane q a vpdpbusd from the bits of 1.5 * 2^23 with the
; token's 4 codes broadcast gives 1.5 * 2^23 + sum((w + 128) * x); subtracting
; q8e_c (1.5 * 2^23 - xc, as a float, written by q8v_quant) leaves
; float(T_bq) exactly (|T| <= 4 * 128 * 127). Rows that hold a -128 byte
; (where ROWDOT's vpsignb differs from the true product) are computed again
; with ROWDOT after each pass (q8v_fix).
; In: rdi = W, rdx = out (token 0), rcx = K, r8 = r0, r9 = r1.
; ----------------------------------------------------------------------------
%define Q8E_TG          8
%define Q8E_AS          (Q8E_TG * 8 * 64)
%define Q8E_QS          (Q8E_TG * 64)
%define Q8E_ACC         0
%define Q8E_WS          (4 * Q8E_AS)            ; 4 x 64: sw of the group's blocks
%define Q8E_OFF         (Q8E_WS + 256)          ; 16 x 8: row offsets (clamped)
%define Q8E_W           (Q8E_OFF + 128)
%define Q8E_OUT         (Q8E_W + 8)
%define Q8E_K           (Q8E_W + 16)
%define Q8E_STRIDE      (Q8E_W + 24)
%define Q8E_R1          (Q8E_W + 32)
%define Q8E_ROW         (Q8E_W + 40)
%define Q8E_T0          (Q8E_W + 48)
%define Q8E_NT          (Q8E_W + 56)
%define Q8E_FIX         (Q8E_W + 64)            ; rows of the block that hold -128
%define Q8E_NR          (Q8E_W + 72)            ; rows in the block
%define Q8E_SP          (Q8E_W + 80)
%define Q8E_FRAME       (Q8E_W + 88 + 64)       ; about 17 KB

; Q8E_BLK blk: block blk of the group (bytes at r13 + rax + 32 blk) of the 16
; rows against the pass's tokens; accumulator a = blk.
%macro Q8E_BLK 1
%assign qe_i 0
%rep 8
    mov         r8, [rsp + Q8E_OFF + 8 * qe_i]
    mov         r9, [rsp + Q8E_OFF + 8 * qe_i + 64]
    add         r8, rax
    add         r9, rax
    vmovdqu     ymm%[qe_i], [r13 + r8 + 32 * %1]
    vinserti64x4 zmm%[qe_i], zmm%[qe_i], [r13 + r9 + 32 * %1], 1
%assign qe_i qe_i + 1
%endrep
%assign qe_i 0
%rep 4
%assign qe_a 2 * qe_i
%assign qe_b 2 * qe_i + 1
%assign qe_c 8 + 2 * qe_i
%assign qe_d 9 + 2 * qe_i
    vpunpckldq  zmm%[qe_c], zmm%[qe_a], zmm%[qe_b]
    vpunpckhdq  zmm%[qe_d], zmm%[qe_a], zmm%[qe_b]
%assign qe_i qe_i + 1
%endrep
    vpunpcklqdq zmm0, zmm8, zmm10
    vpunpckhqdq zmm1, zmm8, zmm10
    vpunpcklqdq zmm2, zmm9, zmm11
    vpunpckhqdq zmm3, zmm9, zmm11
    vpunpcklqdq zmm4, zmm12, zmm14
    vpunpckhqdq zmm5, zmm12, zmm14
    vpunpcklqdq zmm6, zmm13, zmm15
    vpunpckhqdq zmm7, zmm13, zmm15
%assign qe_i 0
%rep 4
%assign qe_b 4 + qe_i
%assign qe_c 16 + qe_i
%assign qe_d 20 + qe_i
    vmovdqa64   zmm%[qe_c], zmm%[qe_i]
    vpermt2q    zmm%[qe_c], zmm25, zmm%[qe_b]
    vpermt2q    zmm%[qe_i], zmm26, zmm%[qe_b]
    vpxord      zmm%[qe_c], zmm%[qe_c], zmm27   ; w + 128 as u8
    vpxord      zmm%[qe_d], zmm%[qe_i], zmm27
%assign qe_i qe_i + 1
%endrep
    vmovaps     zmm24, [rsp + Q8E_WS + 64 * %1]
    push        rdi
    push        rbx
    push        rsi
    push        r10
    push        rcx
%%tok:
    vmulps      zmm28, zmm24, [rbx + 4 * %1]{1to16}     ; fl(sw * sx)
%assign qe_q 0
%rep 8
%assign qe_w 16 + qe_q
%assign qe_tt qe_q
%assign qe_aa 8 + qe_q
    vmovdqa32   zmm%[qe_tt], zmm31
    vpdpbusd    zmm%[qe_tt], zmm%[qe_w], [rdi + 32 * %1 + 4 * qe_q]{1to16}
    vsubps      zmm%[qe_tt], zmm%[qe_tt], [rsi + 32 * %1 + 4 * qe_q]{1to16}
    vmovaps     zmm%[qe_aa], [r10 + Q8E_QS * qe_q]
    vfmadd231ps zmm%[qe_aa], zmm%[qe_tt], zmm28
    vmovaps     [r10 + Q8E_QS * qe_q], zmm%[qe_aa]
%assign qe_q qe_q + 1
%endrep
    add         rdi, Q8B_XQ_STRIDE
    add         rsi, Q8V_STRIDE
    add         rbx, Q8B_XS_STRIDE
    add         r10, 64
    dec         rcx
    jnz         %%tok
    pop         rcx
    pop         r10
    pop         rsi
    pop         rbx
    pop         rdi
    add         r10, Q8E_AS
%endmacro

q8e_batch_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, Q8E_FRAME
    and     rsp, -64
    mov     [rsp + Q8E_SP], rax
    mov     [rsp + Q8E_W], rdi
    mov     [rsp + Q8E_OUT], rdx
    mov     [rsp + Q8E_K], rcx
    mov     rax, rcx
    shr     rax, 3
    cmp     dword [rel g_fp16_scales], 0
    je      .st
    shr     rax, 1
.st:
    add     rax, rcx
    mov     [rsp + Q8E_STRIDE], rax     ; K + K/8 (fp32 scales) or K + K/16 (fp16)
    mov     [rsp + Q8E_R1], r9
    mov     [rsp + Q8E_ROW], r8

.block:
    vmovdqu64   zmm25, [rel q4kf_plo]
    vmovdqu64   zmm26, [rel q4kf_phi]
    vpbroadcastb zmm27, [rel q8v_x80]
    vpbroadcastd zmm31, [rel q4e_magic]
    mov     eax, [rsp + Q8E_STRIDE]
    vpbroadcastd zmm29, eax
    vpmulld     zmm29, zmm29, [rel q4kf_iota]   ; gather index of row r: r * stride
    mov     rax, [rsp + Q8E_ROW]
    mov     rcx, [rsp + Q8E_R1]
    sub     rcx, rax
    jbe     .done
    cmp     rcx, 16
    jbe     .rows
    mov     ecx, 16
.rows:
    mov     [rsp + Q8E_NR], rcx
    mov     edx, 1
    shl     edx, cl
    dec     edx
    kmovw   k1, edx
    mov     r8, [rsp + Q8E_STRIDE]
    xor     edx, edx
    xor     r9d, r9d
.off:
    mov     [rsp + Q8E_OFF + 8 * r9], rdx
    inc     r9
    cmp     r9, rcx
    jae     .off_last
    add     rdx, r8
.off_last:
    cmp     r9, 16
    jb      .off
    imul    rax, r8
    add     rax, [rsp + Q8E_W]
    mov     r13, rax                    ; the block's first row

    ; rows that hold a -128 byte
    xor     r12d, r12d                  ; mask
    xor     r9d, r9d                    ; row
.scan_r:
    mov     r10, r9
    imul    r10, [rsp + Q8E_STRIDE]
    add     r10, r13
    xor     r11d, r11d
    kxorq   k3, k3, k3
.scan_k:
    vpcmpeqb    k2, zmm27, [r10 + r11]
    korq        k3, k3, k2
    add     r11, 64
    cmp     r11, [rsp + Q8E_K]
    jb      .scan_k
    kortestq k3, k3
    jz      .scan_n
    bts     r12d, r9d
.scan_n:
    inc     r9
    cmp     r9, [rsp + Q8E_NR]
    jb      .scan_r
    mov     [rsp + Q8E_FIX], r12
    mov     qword [rsp + Q8E_T0], 0

.pass:
    mov     rax, [rsp + Q8E_T0]
    mov     rcx, [rel q8b_n]
    sub     rcx, rax
    jbe     .block_next
    cmp     rcx, Q8E_TG
    jbe     .nt
    mov     ecx, Q8E_TG
.nt:
    mov     [rsp + Q8E_NT], rcx
    vpxord  zmm0, zmm0, zmm0
%assign qe_t 0
%rep (4 * Q8E_AS) / 64
    vmovaps [rsp + Q8E_ACC + 64 * qe_t], zmm0
%assign qe_t qe_t + 1
%endrep
    mov     rax, [rsp + Q8E_T0]
    imul    rdi, rax, Q8B_XQ_STRIDE
    lea     rcx, [rel q8b_xq]
    add     rdi, rcx                    ; token t0's codes
    imul    rsi, rax, Q8V_STRIDE
    lea     rcx, [rel q8e_c]
    add     rsi, rcx                    ; its 1.5 * 2^23 - xc
    imul    rbx, rax, Q8B_XS_STRIDE
    lea     rcx, [rel q8b_xs]
    add     rbx, rcx                    ; its block scales
    mov     r14, [rsp + Q8E_K]
    add     r14, r13                    ; the rows' block scales
    xor     eax, eax                    ; byte offset of the group
    mov     rcx, [rsp + Q8E_NT]

.group:
    ; sw of the group's 4 blocks for the 16 rows
    cmp     dword [rel g_fp16_scales], 0
    je      .ws32
    vpxord      zmm0, zmm0, zmm0
    vpxord      zmm1, zmm1, zmm1
    kmovw       k2, k1
    vpgatherdd  zmm0{k2}, [r14 + zmm29]
    kmovw       k2, k1
    vpgatherdd  zmm1{k2}, [r14 + zmm29 + 4]
    vpmovdw     ymm2, zmm0
    vcvtph2ps   zmm2, ymm2
    vmovaps     [rsp + Q8E_WS], zmm2
    vpsrld      zmm0, zmm0, 16
    vpmovdw     ymm2, zmm0
    vcvtph2ps   zmm2, ymm2
    vmovaps     [rsp + Q8E_WS + 64], zmm2
    vpmovdw     ymm2, zmm1
    vcvtph2ps   zmm2, ymm2
    vmovaps     [rsp + Q8E_WS + 128], zmm2
    vpsrld      zmm1, zmm1, 16
    vpmovdw     ymm2, zmm1
    vcvtph2ps   zmm2, ymm2
    vmovaps     [rsp + Q8E_WS + 192], zmm2
    add     r14, 8
    jmp     .blocks
.ws32:
%assign qe_q 0
%rep 4
    vpxord      zmm0, zmm0, zmm0
    kmovw       k2, k1
    vpgatherdd  zmm0{k2}, [r14 + zmm29 + 4 * qe_q]
    vmovaps     [rsp + Q8E_WS + 64 * qe_q], zmm0
%assign qe_q qe_q + 1
%endrep
    add     r14, 16
.blocks:
    lea     r10, [rsp + Q8E_ACC]
    Q8E_BLK 0
    Q8E_BLK 1
    Q8E_BLK 2
    Q8E_BLK 3
    add     rax, 128
    add     rdi, 128
    add     rsi, 128
    add     rbx, 16
    cmp     rax, [rsp + Q8E_K]
    jb      .group

    ; out = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7)),
    ; e_q = (acc0 + acc1) + (acc2 + acc3)
    mov     rax, [rsp + Q8E_T0]
    imul    rax, [rel q8b_out_stride]
    add     rax, [rsp + Q8E_OUT]
    mov     rdx, [rsp + Q8E_ROW]
    lea     rax, [rax + rdx * 4]
    lea     r10, [rsp + Q8E_ACC]
    mov     rcx, [rsp + Q8E_NT]
.red:
%assign qe_q 0
%rep 8
    vmovaps     zmm%[qe_q], [r10 + Q8E_QS * qe_q]
    vaddps      zmm%[qe_q], zmm%[qe_q], [r10 + Q8E_AS + Q8E_QS * qe_q]
    vmovaps     zmm8, [r10 + 2 * Q8E_AS + Q8E_QS * qe_q]
    vaddps      zmm8, zmm8, [r10 + 3 * Q8E_AS + Q8E_QS * qe_q]
    vaddps      zmm%[qe_q], zmm%[qe_q], zmm8
%assign qe_q qe_q + 1
%endrep
    vaddps      zmm0, zmm0, zmm1
    vaddps      zmm2, zmm2, zmm3
    vaddps      zmm0, zmm0, zmm2
    vaddps      zmm4, zmm4, zmm5
    vaddps      zmm6, zmm6, zmm7
    vaddps      zmm4, zmm4, zmm6
    vaddps      zmm0, zmm0, zmm4
    vmovups     [rax]{k1}, zmm0
    add     rax, [rel q8b_out_stride]
    add     r10, 64
    dec     rcx
    jnz     .red

    ; rows with a -128 byte: ROWDOT for this pass's tokens
    mov     r12, [rsp + Q8E_FIX]
.fix:
    test    r12, r12
    jz      .fix_done
    bsf     r15, r12
    btr     r12, r15
    mov     rdi, r15
    imul    rdi, [rsp + Q8E_STRIDE]
    add     rdi, r13                    ; the row
    mov     rsi, [rsp + Q8E_T0]
    mov     rdx, rsi
    imul    rdx, [rel q8b_out_stride]
    add     rdx, [rsp + Q8E_OUT]
    mov     rax, [rsp + Q8E_ROW]
    add     rax, r15
    lea     rdx, [rdx + rax * 4]        ; its out at token t0
    mov     rcx, [rsp + Q8E_NT]
    mov     r8, [rsp + Q8E_K]
    call    q8v_fix
    jmp     .fix
.fix_done:
    vmovdqu64   zmm25, [rel q4kf_plo]   ; (q8v_fix keeps zmm16..31; reload anyway)
    vmovdqu64   zmm26, [rel q4kf_phi]
    vpbroadcastb zmm27, [rel q8v_x80]
    vpbroadcastd zmm31, [rel q4e_magic]
    add     qword [rsp + Q8E_T0], Q8E_TG
    jmp     .pass
.block_next:
    add     qword [rsp + Q8E_ROW], 16
    jmp     .block
.done:
    vzeroupper
    mov     rsp, [rsp + Q8E_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void q8e_prep(const int32 *xc, float *dst, uint64 K): dst = 1.5 * 2^23 - xc
; per 4 bytes of the token (the xc row's layout), for q8e_batch_range
q8e_prep:
    vbroadcastss zmm1, [rel q4e_magic]  ; as a float: 12582912.0
    xor     eax, eax
.lp:
    vcvtdq2ps zmm0, [rdi + rax]
    vsubps  zmm0, zmm1, zmm0
    vmovups [rsi + rax], zmm0
    add     rax, 64
    cmp     rax, rdx
    jb      .lp
    vzeroupper
    ret

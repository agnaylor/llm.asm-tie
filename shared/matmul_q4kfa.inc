; ============================================================================
; matmul_q4kfa.inc -- q4kf_batch_range on AMX-INT8 (q4kfa_range), included
; after matmul_q4kf.inc. The same integers and float steps per (row, token)
; as q4kf_batch_range, so the same bytes.
;
; The weights are the B tiles: per super-block, the tile's 16 rows' codes are
; transposed (QR_LOAD) and multiplied by their sub-block scales, sc_j * code
; (<= 945) split into a low byte and a high byte, 8 B tiles of 64 weights.
; The activations are the A tiles, read in place from q4kf_xq (one row per
; token). tdpbsud then gives, per token and row, the super-block's
;   I = sum_j sc_j * T_j = C_lo + 256 * C_hi
; with tokens in the rows of C and weight rows in its lanes, as q4kf_batch_range
; holds them: the min sums (vpdpwssd) and the two fused steps are QR_FIN's.
; The prepared tiles serve up to KF_G groups of 16 tokens (their F in the
; frame); two groups go through the tile unit at a time.
; In: rdi = W, rdx = out (token 0), rcx = K, r8 = r0, r9 = r1; tokens
; [0, q4kf_nf).
; ============================================================================

%define KF_G        8                   ; token groups per pass
; frame: QR_SC .. QR_SP as in q4kf_batch_range (QR_LOAD, QR_SCALES), and
%define KF_C0       0                   ; C tiles of group a: lo, hi (2 KiB)
%define KF_C1       3776                ; C tiles of group b (2 KiB)
%define KF_F        5888                ; KF_G x 16 tokens x 64 B
%define KF_B        (KF_F + KF_G * 1024) ; 4 x (B lo, B hi) x 1 KiB
%define KF_CFG      (KF_B + 8192)
%define KF_LOC      (KF_CFG + 64)
; locals: +0 first group of the pass, +8 groups in the pass, +16 groups of
; the call, +24 super-block, +32 block's codes, +40 pair's group a, +48 b
%define KF_FRAME    (KF_LOC + 64)

; KF_PS e, o, scw, dst: the products of the code words e (codes 0, 2 of each
; dword) and o (codes 1, 3) with scw (sc | sc << 16 per dword), low bytes to
; [dst], high bytes to [dst + 1024]. zmm31: 0x00FF00FF. Clobbers zmm14, 15.
%macro KF_PS 4
    vpmullw     %1, %1, %3
    vpmullw     %2, %2, %3
    vpsllw      zmm14, %2, 8
    vpternlogd  zmm14, %1, zmm31, 0xF8      ; (o << 8) | (e & 0xFF): low bytes
    vpsrlw      zmm15, %1, 8
    vpternlogd  zmm15, %2, zmm31, 0xF4      ; (e >> 8) | (o & 0xFF00): high bytes
    vmovdqa32   [%4], zmm14
    vmovdqa32   [%4 + 1024], zmm15
%endmacro

; KF_FIN c, f: F of a group's tokens (rcx of them; f = F of token 0, c = its
; C tiles) += I * fl(d xs) - M * fl(dmin xs); r15 = the group's S, rbp = its
; xs, of this super-block. zmm16..19 m pairs, zmm20 d, zmm21 dmin.
%macro KF_FIN 2
    lea     r10, [rsp + %1]
    lea     r11, [rsp + %2]
    mov     r12, r15
    mov     r13, rbp
%%t:
    vpxord      zmm0, zmm0, zmm0
    vpdpwssd    zmm0, zmm16, [r12]{1to16}
    vpdpwssd    zmm0, zmm17, [r12 + 64]{1to16}
    vpdpwssd    zmm0, zmm18, [r12 + 128]{1to16}
    vpdpwssd    zmm0, zmm19, [r12 + 192]{1to16}
    vmulps      zmm1, zmm20, [r13]{1to16}       ; fl(d * xs)
    vmulps      zmm2, zmm21, [r13]{1to16}       ; fl(dmin * xs)
    vpslld      zmm3, [r10 + 1024], 8
    vpaddd      zmm3, zmm3, [r10]               ; I = C_lo + 256 C_hi
    vcvtdq2ps   zmm3, zmm3
    vcvtdq2ps   zmm0, zmm0
    vmovaps     zmm4, [r11]
    vfmadd231ps zmm4, zmm3, zmm1
    vfnmadd231ps zmm4, zmm0, zmm2
    vmovaps     [r11], zmm4
    add     r10, 64
    add     r11, 64
    add     r12, 4
    add     r13, 4
    dec     rcx
    jnz     %%t
%endmacro

q4kfa_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, KF_FRAME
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
    mov     rcx, [rel q4kf_nf]
    add     rcx, 15
    shr     rcx, 4
    mov     [rsp + KF_LOC + 16], rcx    ; groups

    vpxord  zmm0, zmm0, zmm0
    vmovdqu64 [rsp + KF_CFG], zmm0
    mov     byte [rsp + KF_CFG], 1
%assign kf_i 0
%rep 8
    mov     word [rsp + KF_CFG + 16 + 2 * kf_i], 64
    mov     byte [rsp + KF_CFG + 48 + kf_i], 16
%assign kf_i kf_i + 1
%endrep
    ldtilecfg [rsp + KF_CFG]            ; tmm0..3 C, 4, 5 A, 6, 7 B: 16 x 64 B

    vpbroadcastb zmm24, [rel q4_mask0f]
    vmovdqu64   zmm25, [rel q4kf_plo]
    vmovdqu64   zmm26, [rel q4kf_phi]
    vpbroadcastd zmm27, eax
    vpmulld     zmm27, zmm27, [rel q4kf_iota] ; gather index of row r: r * stride
    vpbroadcastd zmm28, [rel q4kf_dw15]
    vpbroadcastd zmm29, [rel q4k_dw3]
    vpbroadcastd zmm30, [rel q4kfa_w0f]
    vpbroadcastd zmm31, [rel q4kfa_wff]

.block:
    mov     rax, [rsp + QR_ROW]
    mov     rcx, [rsp + QR_R1]
    sub     rcx, rax
    jbe     .done
    cmp     rcx, 16
    jbe     .rows
    mov     ecx, 16
.rows:
    mov     edx, 1
    shl     edx, cl
    dec     edx
    kmovw   k1, edx
    mov     r8, [rsp + QR_STRIDE]
    xor     edx, edx
    xor     r9d, r9d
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
    mov     [rsp + KF_LOC + 32], rax    ; block's codes
    mov     qword [rsp + KF_LOC + 0], 0

.pass:
    mov     rax, [rsp + KF_LOC + 0]
    mov     rcx, [rsp + KF_LOC + 16]
    sub     rcx, rax
    jbe     .block_next
    cmp     rcx, KF_G
    jbe     .np
    mov     ecx, KF_G
.np:
    mov     [rsp + KF_LOC + 8], rcx
    shl     rcx, 4                      ; F of the pass: 16 x 64 B per group
    lea     rdi, [rsp + KF_F]
    vpxord  zmm0, zmm0, zmm0
.zf:
    vmovaps [rdi], zmm0
    add     rdi, 64
    dec     rcx
    jnz     .zf
    mov     qword [rsp + KF_LOC + 24], 0
    mov     r14, [rsp + KF_LOC + 32]
    mov     rax, [rsp + QR_K]
    shr     rax, 1
    add     r14, rax                    ; super-block headers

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

    ; B tiles: sc_j * code of the 16 rows, 64 weights (sub-blocks 2g, 2g+1)
    ; per pair of tiles
    mov     r13, [rsp + KF_LOC + 24]
    shl     r13, 7
    add     r13, [rsp + KF_LOC + 32]    ; codes of the super-block, group 0
    xor     ebx, ebx                    ; g
.bg:
    QR_LOAD
    mov     rax, rbx
    shl     rax, 7
    vmovdqa32   zmm22, [rsp + QR_SC + rax]
    vpslld      zmm0, zmm22, 16
    vpord       zmm22, zmm22, zmm0          ; sc_2g | sc_2g << 16
    vmovdqa32   zmm23, [rsp + QR_SC + rax + 64]
    vpslld      zmm0, zmm23, 16
    vpord       zmm23, zmm23, zmm0          ; sc_2g+1 | sc_2g+1 << 16
    mov     rax, rbx
    shl     rax, 11
    lea     rdi, [rsp + KF_B + rax]     ; B lo of this g (B hi + 1024)
%assign kf_q 0
%rep 8
    vmovdqa32   zmm8, [rsp + QR_T + 64 * kf_q]
    vpandd      zmm0, zmm8, zmm30           ; low nibbles: codes 0, 2
    vpsrlw      zmm1, zmm8, 8
    vpandd      zmm1, zmm1, zmm30           ; codes 1, 3
    vpsrlw      zmm2, zmm8, 4
    vpandd      zmm2, zmm2, zmm30           ; high nibbles: codes 0, 2
    vpsrlw      zmm3, zmm8, 12              ; codes 1, 3
    KF_PS       zmm0, zmm1, zmm22, rdi + 64 * kf_q
    KF_PS       zmm2, zmm3, zmm23, rdi + 64 * (8 + kf_q)
%assign kf_q kf_q + 1
%endrep
    add     r13, 32
    inc     ebx
    cmp     ebx, 4
    jb      .bg

    vmovdqa32   zmm16, [rsp + QR_MP]
    vmovdqa32   zmm17, [rsp + QR_MP + 64]
    vmovdqa32   zmm18, [rsp + QR_MP + 128]
    vmovdqa32   zmm19, [rsp + QR_MP + 192]
    vmovaps     zmm20, [rsp + QR_D]
    vmovaps     zmm21, [rsp + QR_DM]

    mov     rax, [rsp + KF_LOC + 0]
    mov     [rsp + KF_LOC + 40], rax    ; group a of the first pair
.pair:
    mov     rax, [rsp + KF_LOC + 40]
    mov     rdx, [rsp + KF_LOC + 0]
    add     rdx, [rsp + KF_LOC + 8]     ; end of the pass
    cmp     rax, rdx
    jae     .sb_next
    lea     rcx, [rax + 1]
    cmp     rcx, rdx
    jb      .b_ok
    mov     rcx, rax                    ; odd group out: b = a, not kept
.b_ok:
    mov     [rsp + KF_LOC + 48], rcx
    ; A tiles: tokens 16 a .. and 16 b .. of q4kf_xq, this super-block
    mov     r8, Q4KF_XQS
    mov     r9, [rsp + KF_LOC + 24]
    shl     r9, 8
    lea     r10, [rel q4kf_xq]
    add     r9, r10                     ; token 0's codes of the super-block
    imul    rdi, rax, 16 * Q4KF_XQS
    add     rdi, r9                     ; A of group a
    imul    rsi, rcx, 16 * Q4KF_XQS
    add     rsi, r9                     ; A of group b
    lea     rdx, [rsp + KF_B]
    lea     r10, [rsp + KF_B + 1024]
    mov     r9d, 64
    tilezero tmm0
    tilezero tmm1
    tilezero tmm2
    tilezero tmm3
%assign kf_g 0
%rep 4
    tileloadd   tmm4, [rdi + 1*r8 + 64 * kf_g]
    tileloadd   tmm5, [rsi + 1*r8 + 64 * kf_g]
    tileloadd   tmm6, [rdx + 1*r9 + 2048 * kf_g]
    tileloadd   tmm7, [r10 + 1*r9 + 2048 * kf_g]
    tdpbsud     tmm0, tmm4, tmm6
    tdpbsud     tmm1, tmm4, tmm7
    tdpbsud     tmm2, tmm5, tmm6
    tdpbsud     tmm3, tmm5, tmm7
%assign kf_g kf_g + 1
%endrep
    lea     rdi, [rsp + KF_C0]
    lea     rsi, [rsp + KF_C0 + 1024]
    tilestored  [rdi + 1*r9], tmm0
    tilestored  [rsi + 1*r9], tmm1
    lea     rdi, [rsp + KF_C1]
    lea     rsi, [rsp + KF_C1 + 1024]
    tilestored  [rdi + 1*r9], tmm2
    tilestored  [rsi + 1*r9], tmm3

    ; group a: F += ..., its tokens below q4kf_nf
    mov     rax, [rsp + KF_LOC + 40]
    call    .grp_ptrs
    KF_FIN  KF_C0, KF_F + rbx
    mov     rax, [rsp + KF_LOC + 48]
    cmp     rax, [rsp + KF_LOC + 40]
    je      .pair_next
    call    .grp_ptrs
    KF_FIN  KF_C1, KF_F + rbx
.pair_next:
    add     qword [rsp + KF_LOC + 40], 2
    jmp     .pair

.sb_next:
    add     r14, 16
    inc     qword [rsp + KF_LOC + 24]
    mov     rax, [rsp + KF_LOC + 24]
    shl     rax, 8
    cmp     rax, [rsp + QR_K]
    jb      .sb

    ; store the pass's tokens of the block's rows
    mov     r8, [rsp + KF_LOC + 0]
    shl     r8, 4                       ; first token
    mov     rcx, [rsp + KF_LOC + 8]
    shl     rcx, 4
    add     rcx, r8
    cmp     rcx, [rel q4kf_nf]
    jbe     .ntok
    mov     rcx, [rel q4kf_nf]
.ntok:
    sub     rcx, r8                     ; tokens of the pass
    mov     r9, [rel q8b_out_stride]
    imul    r8, r9
    add     r8, [rsp + QR_OUT]
    mov     rdx, [rsp + QR_ROW]
    lea     r8, [r8 + rdx * 4]
    lea     rdx, [rsp + KF_F]
.st:
    vmovaps     zmm0, [rdx]
    vmovups     [r8]{k1}, zmm0
    add     r8, r9
    add     rdx, 64
    dec     rcx
    jnz     .st
    add     qword [rsp + KF_LOC + 0], KF_G
    jmp     .pass
.block_next:
    add     qword [rsp + QR_ROW], 16
    jmp     .block
.done:
    tilerelease
    vzeroupper
    mov     rsp, [rsp + QR_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; .grp_ptrs: group rax of this super-block: rcx = its tokens below q4kf_nf,
; r15 = its S, rbp = its xs, rbx = its F offset in the pass (bytes). The
; frame is 8 bytes deeper while here (the return address).
.grp_ptrs:
    mov     rcx, rax
    shl     rcx, 4
    mov     rdx, [rel q4kf_nf]
    sub     rdx, rcx
    mov     ecx, 16
    cmp     rdx, rcx
    cmovb   rcx, rdx
    mov     rdx, [rsp + 8 + KF_LOC + 24] ; super-block
    imul    r15, rax, Q4KF_SG
    mov     r10, rdx
    shl     r10, 8
    add     r15, r10                    ; + sb * 256
    lea     r10, [rel q4kf_s]
    add     r15, r10
    imul    rbp, rax, Q4KF_XG
    shl     rdx, 6
    add     rbp, rdx                    ; + sb * 64
    lea     r10, [rel q4kf_xs]
    add     rbp, r10
    mov     rbx, rax
    sub     rbx, [rsp + 8 + KF_LOC + 0]
    shl     rbx, 10
    ret

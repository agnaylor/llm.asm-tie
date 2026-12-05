; ============================================================================
; matmul_q4ka.inc -- q4kv_batch_range on AMX-INT8 (q4ka_range), included by
; matmul.asm after matmul_q4kv.inc. The same bytes as q4ke_batch_range: per
; row, token and sub-block j the integer total T_j = sum(code * x) (exact on
; any instruction set), then
;   F[j % 4] += float(T_j) * fl(fl(sc_j * d) * xs_j)
;   G[j % 4] += fl(m_j * dmin) * xsum_j
; in order of j, and out = ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3)).
;
; Tiles of up to 16 rows x 16 tokens (a group of q8f_amx_prep's tables: q8f_b
; codes, q8f_s scales, q8f_m block sums). The rows' scales are decoded once
; per tile (the first KA_HCN super-blocks; past those, per group). Per half
; super-block (4 sub-blocks) the rows' codes are unpacked to bytes (A tiles,
; 16 rows x 32 B per sub-block), 4 tdpbssd give T_j of the 16 rows x 16
; tokens, stored, and each row runs its float steps over the half with its
; F0..3 and G0..3 in registers. Half super-blocks keep the frame at 15 KB
; plus the scales, read 1 KB per super-block: the two hyperthreads of a core
; share its 48 KB L1. The 16 x 16 result is transposed so that each token's
; rows leave in one masked store.
; In: rdi = W, rdx = out (token 0), rcx = K, r8 = r0, r9 = r1. First token
; q4k_tstart.
; ============================================================================

%define KA_CFG    0                     ; 64 B tile config
%define KA_LOC    64                    ; 192 B locals
%define KA_IDX    256                   ; row r's offset r * stride (gathers)
%define KA_HS     320                   ; a super-block's scales past KA_HCN (layout of KA_HC)
%define KA_FG     1344                  ; 16 rows x 8 x 64 B: F0..F3, G0..G3
%define KA_A      9536                  ; 4 sub-blocks x 16 rows x 32 B codes (half a super-block)
%define KA_C      11584                 ; 4 x 1 KiB C stores
%define KA_HC     15680                 ; per super-block s < KA_HCN, decoded once per tile:
                                        ; +1024 s: 8 x 64 fl(sc_j * d) [j][row], then 8 x 64 fl(m_j * dmin)
%define KA_HCN    16
%define KA_FRAME  (KA_HC + KA_HCN * 1024)
; locals: +0 W of the tile's row 0, +8 rows in the tile m, +16 out of the
; tile's row 0 (token 0), +24 row stride, +32 rows left, +40 group, +48 first
; token of the group to store, +56 tokens of the group, +64 super-blocks,
; +72 super-block, +80 out stride, +88 configured m, +104 K, +112 group's
; q8f_m table, +120 1 once the tile's first group ran (KA_HC filled), +128
; the super-block's scales (KA_HC or KA_HS), +136 half (0, 1)

; KA_HDR: decode super-block +72's scales of the tile's rows to [r11]
; (fl(sc_j * d)) and [r11 + 512] (fl(m_j * dmin)). k1 = the tile's rows.
%macro KA_HDR 0
    mov         r14, [rsp + KA_LOC + 104]
    shr         r14, 1
    add         r14, [rsp + KA_LOC + 0]
    mov         rax, [rsp + KA_LOC + 72]
    shl         rax, 4
    add         r14, rax                        ; header of the super-block, row 0
    vmovdqa32   zmm29, [rsp + KA_IDX]
    vpxord      zmm0, zmm0, zmm0
    vpxord      zmm1, zmm1, zmm1
    vpxord      zmm2, zmm2, zmm2
    vpxord      zmm3, zmm3, zmm3
    kmovw       k2, k1
    vpgatherdd  zmm0{k2}, [r14 + zmm29]
    kmovw       k2, k1
    vpgatherdd  zmm1{k2}, [r14 + zmm29 + 4]
    kmovw       k2, k1
    vpgatherdd  zmm2{k2}, [r14 + zmm29 + 8]
    kmovw       k2, k1
    vpgatherdd  zmm3{k2}, [r14 + zmm29 + 12]
    vpmovdw     ymm4, zmm0
    vcvtph2ps   zmm30, ymm4                     ; d
    vpsrld      zmm0, zmm0, 16
    vpmovdw     ymm4, zmm0
    vcvtph2ps   zmm31, ymm4                     ; dmin
    vpbroadcastd zmm8, [rel q4kf_dw15]
    vpbroadcastd zmm9, [rel q4k_dw3]
%assign ka_j 0
%rep 8
%if ka_j < 4
    vpsrld      zmm4, zmm1, 8 * ka_j
%else
    vpsrld      zmm4, zmm2, 8 * (ka_j - 4)
%endif
    vpsrld      zmm5, zmm4, 4
    vpandd      zmm4, zmm4, zmm8                ; sc_lo
    vpandd      zmm5, zmm5, zmm8                ; m_lo
    vpsrld      zmm6, zmm3, 2 * ka_j
    vpsrld      zmm7, zmm3, 16 + 2 * ka_j
    vpandd      zmm6, zmm6, zmm9
    vpandd      zmm7, zmm7, zmm9
    vpslld      zmm6, zmm6, 4
    vpslld      zmm7, zmm7, 4
    vpord       zmm4, zmm4, zmm6                ; sc_j
    vpord       zmm5, zmm5, zmm7                ; m_j
    vcvtdq2ps   zmm4, zmm4
    vcvtdq2ps   zmm5, zmm5
    vmulps      zmm4, zmm4, zmm30               ; fl(sc_j * d)
    vmulps      zmm5, zmm5, zmm31               ; fl(m_j * dmin)
    vmovaps     [r11 + 64 * ka_j], zmm4
    vmovaps     [r11 + 512 + 64 * ka_j], zmm5
%assign ka_j ka_j + 1
%endrep
%endmacro

; KA_UNPACK: half +136 of super-block +72's codes of the tile's m rows as
; bytes: sub-block 2g (low nibbles of the half's group g) and 2g + 1 (high
; nibbles) to KA_A + sub-block * 512 + row * 32; two rows per 64 B store.
%macro KA_UNPACK 0
    mov         rsi, [rsp + KA_LOC + 72]
    shl         rsi, 7
    add         rsi, [rsp + KA_LOC + 0]         ; codes of the super-block, row 0
    mov         rax, [rsp + KA_LOC + 136]
    shl         rax, 6
    add         rsi, rax                        ; the half's two groups
    lea         rdi, [rsp + KA_A]
    mov         rcx, [rsp + KA_LOC + 8]
    vpbroadcastb zmm27, [rel q4_mask0f]
    mov         rdx, [rsp + KA_LOC + 24]       ; row stride
    shr         rcx, 1
    jz          %%one
%%pair:                                         ; rows r, r + 1
    vmovdqu64   zmm0, [rsi]
    vmovdqu64   zmm4, [rsi + rdx]
    vpsrlw      zmm2, zmm0, 4
    vpsrlw      zmm6, zmm4, 4
    vpandd      zmm0, zmm0, zmm27
    vpandd      zmm2, zmm2, zmm27
    vpandd      zmm4, zmm4, zmm27
    vpandd      zmm6, zmm6, zmm27
    vshufi64x2  zmm8, zmm0, zmm4, 0x44          ; sub-block 0: group 0 low of r | r + 1
    vshufi64x2  zmm9, zmm0, zmm4, 0xEE          ; 2: group 1 low
    vshufi64x2  zmm10, zmm2, zmm6, 0x44         ; 1: group 0 high
    vshufi64x2  zmm11, zmm2, zmm6, 0xEE         ; 3: group 1 high
    vmovdqu64   [rdi + 0 * 512], zmm8
    vmovdqu64   [rdi + 2 * 512], zmm9
    vmovdqu64   [rdi + 1 * 512], zmm10
    vmovdqu64   [rdi + 3 * 512], zmm11
    lea         rsi, [rsi + 2 * rdx]
    add         rdi, 64
    dec         rcx
    jnz         %%pair
%%one:
    test        qword [rsp + KA_LOC + 8], 1
    jz          %%done
    vmovdqu64   zmm0, [rsi]                     ; the odd last row
    vpsrlw      zmm2, zmm0, 4
    vpandd      zmm0, zmm0, zmm27
    vpandd      zmm2, zmm2, zmm27
    vmovdqu     [rdi + 0 * 512], ymm0
    vextracti64x4 [rdi + 2 * 512], zmm0, 1
    vmovdqu     [rdi + 1 * 512], ymm2
    vextracti64x4 [rdi + 3 * 512], zmm2, 1
%%done:
%endmacro

q4ka_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbp, rsp
    sub     rsp, KA_FRAME + 64
    and     rsp, -64
    mov     rax, r9
    sub     rax, r8
    jle     .exit
    mov     [rsp + KA_LOC + 32], rax
    mov     [rsp + KA_LOC + 104], rcx   ; K
    mov     rax, rcx
    shr     rax, 8
    mov     [rsp + KA_LOC + 64], rax    ; super-blocks
    mov     rax, rcx
    shr     rax, 1
    shr     rcx, 4
    add     rax, rcx
    mov     [rsp + KA_LOC + 24], rax    ; row stride K/2 + K/16
    vpbroadcastd zmm0, eax
    vpmulld zmm0, zmm0, [rel q4kf_iota]
    vmovdqa32 [rsp + KA_IDX], zmm0
    lea     rdx, [rdx + r8*4]
    mov     [rsp + KA_LOC + 16], rdx
    imul    r8, rax
    add     r8, rdi
    mov     [rsp + KA_LOC + 0], r8
    mov     rax, [rel q8b_out_stride]
    mov     [rsp + KA_LOC + 80], rax
    mov     qword [rsp + KA_LOC + 88], 0
.tile:
    mov     rax, [rsp + KA_LOC + 32]
    test    rax, rax
    jz      .done
    cmp     rax, 16
    jbe     .m
    mov     eax, 16
.m:
    mov     [rsp + KA_LOC + 8], rax
    mov     ecx, eax
    mov     edx, 1
    shl     edx, cl
    dec     edx
    kmovw   k1, edx                     ; the tile's rows
    cmp     rax, [rsp + KA_LOC + 88]
    je      .cfg_ok
    mov     [rsp + KA_LOC + 88], rax
    vpxord  zmm0, zmm0, zmm0
    vmovdqu64 [rsp + KA_CFG], zmm0
    mov     byte [rsp + KA_CFG], 1
    mov     word [rsp + KA_CFG + 16], 64    ; tmm0..3: C, m x 64 B
    mov     word [rsp + KA_CFG + 18], 64
    mov     word [rsp + KA_CFG + 20], 64
    mov     word [rsp + KA_CFG + 22], 64
    mov     word [rsp + KA_CFG + 24], 32    ; tmm4, 5: A, m x 32 B
    mov     word [rsp + KA_CFG + 26], 32
    mov     word [rsp + KA_CFG + 28], 64    ; tmm6, 7: B, 8 x 64 B
    mov     word [rsp + KA_CFG + 30], 64
    mov     [rsp + KA_CFG + 48], al
    mov     [rsp + KA_CFG + 49], al
    mov     [rsp + KA_CFG + 50], al
    mov     [rsp + KA_CFG + 51], al
    mov     [rsp + KA_CFG + 52], al
    mov     [rsp + KA_CFG + 53], al
    mov     byte [rsp + KA_CFG + 54], 8
    mov     byte [rsp + KA_CFG + 55], 8
    ldtilecfg [rsp + KA_CFG]
.cfg_ok:
    mov     qword [rsp + KA_LOC + 120], 0
    mov     rax, [rel q4k_tstart]
    shr     rax, 4
    mov     [rsp + KA_LOC + 40], rax
.grp:
    mov     rax, [rsp + KA_LOC + 40]
    shl     rax, 4                      ; the group's first token
    mov     rcx, [rel q8b_n]
    sub     rcx, rax
    jbe     .tile_next
    cmp     rcx, 16
    jbe     .nt
    mov     ecx, 16
.nt:
    mov     [rsp + KA_LOC + 56], rcx
    mov     rdx, [rel q4k_tstart]
    sub     rdx, rax
    jge     .lo
    xor     edx, edx
.lo:
    mov     [rsp + KA_LOC + 48], rdx    ; tokens before q4k_tstart: not stored
    ; zero F, G of the m rows
    vpxord  zmm0, zmm0, zmm0
    mov     rcx, [rsp + KA_LOC + 8]
    shl     rcx, 3
    lea     rdi, [rsp + KA_FG]
.zf:
    vmovaps [rdi], zmm0
    add     rdi, 64
    dec     rcx
    jnz     .zf
    mov     rax, [rsp + KA_LOC + 40]
    imul    r12, rax, Q8F_BG_STRIDE
    lea     rcx, [rel q8f_b]
    add     r12, rcx                    ; B tables of the group
    imul    r13, rax, Q8F_SG_STRIDE
    lea     rcx, [rel q8f_m]
    add     rcx, r13
    mov     [rsp + KA_LOC + 112], rcx   ; block sums of the group
    lea     rcx, [rel q8f_s]
    add     r13, rcx                    ; scales of the group
    mov     qword [rsp + KA_LOC + 72], 0
.chunk:
    mov     rax, [rsp + KA_LOC + 72]
    cmp     rax, [rsp + KA_LOC + 64]
    jae     .reduce
    cmp     rax, KA_HCN
    jae     .hs
    shl     rax, 10
    lea     r11, [rsp + KA_HC + rax]
    mov     [rsp + KA_LOC + 128], r11
    cmp     qword [rsp + KA_LOC + 120], 0
    jne     .hdone                      ; decoded by the tile's first group
    jmp     .hdr
.hs:
    lea     r11, [rsp + KA_HS]
    mov     [rsp + KA_LOC + 128], r11
.hdr:
    KA_HDR
.hdone:
    mov     qword [rsp + KA_LOC + 136], 0
.half:
    KA_UNPACK
    ; T_j of the half's 4 sub-blocks
    mov     r15, [rsp + KA_LOC + 72]
    shl     r15, 1
    add     r15, [rsp + KA_LOC + 136]
    shl     r15, 2                      ; first sub-block of the half
    mov     r10d, 32                    ; A stride
    mov     r11d, 64
    tilezero tmm0
    tilezero tmm1
    tilezero tmm2
    tilezero tmm3
%assign ka_q 0
%rep 4
%assign ka_ta 4 + (ka_q & 1)
%assign ka_tb 6 + (ka_q & 1)
    lea     rax, [rsp + KA_A + ka_q*512]
    tileloadd tmm%[ka_ta], [rax + r10]
    lea     rsi, [r15 + ka_q]
    shl     rsi, 9
    add     rsi, r12
    tileloadd tmm%[ka_tb], [rsi + r11]
    tdpbssd tmm%[ka_q], tmm%[ka_ta], tmm%[ka_tb]
%assign ka_q ka_q + 1
%endrep
    lea     rdi, [rsp + KA_C]
    tilestored [rdi + r11], tmm0
    tilestored [rdi + r11 + 1024], tmm1
    tilestored [rdi + r11 + 2048], tmm2
    tilestored [rdi + r11 + 3072], tmm3
    ; xs of the 4 sub-blocks -> zmm16 + j; r9 = their block sums
    mov     rax, r15
    shl     rax, 6
    lea     r8, [r13 + rax]
    mov     r9, [rsp + KA_LOC + 112]
    add     r9, rax
%assign ka_j 0
%rep 4
%assign ka_x 16 + ka_j
    vmovups zmm%[ka_x], [r8 + ka_j*64]
%assign ka_j ka_j + 1
%endrep
    lea     rsi, [rsp + KA_FG]          ; F, G of row 0
    lea     r8, [rsp + KA_C]            ; C of row 0
    mov     rdi, [rsp + KA_LOC + 136]
    shl     rdi, 8
    add     rdi, [rsp + KA_LOC + 128]   ; the half's scales, row 0
    mov     rdx, [rsp + KA_LOC + 8]
.fr:
%assign ka_i 0
%rep 8
    vmovaps zmm%[ka_i], [rsi + ka_i*64]
%assign ka_i ka_i + 1
%endrep
%assign ka_j 0
%rep 4
%assign ka_f ka_j
%assign ka_g 4 + ka_f
%assign ka_t 8 + ka_f
%assign ka_s 12 + ka_f
%assign ka_x 16 + ka_j
    vcvtdq2ps zmm%[ka_t], [r8 + ka_j*1024]
    vmulps  zmm%[ka_s], zmm%[ka_x], [rdi + ka_j*64]{1to16}           ; fl(fl(sc_j * d) * xs_j)
    vfmadd231ps zmm%[ka_f], zmm%[ka_t], zmm%[ka_s]                  ; F[j % 4] += float(T_j) * S_j
    vmovups zmm%[ka_t], [r9 + ka_j*64]                              ; xsum_j of the tokens
    vfmadd231ps zmm%[ka_g], zmm%[ka_t], [rdi + 512 + ka_j*64]{1to16} ; G[j % 4] += fl(m_j * dmin) * xsum_j
%assign ka_j ka_j + 1
%endrep
%assign ka_i 0
%rep 8
    vmovaps [rsi + ka_i*64], zmm%[ka_i]
%assign ka_i ka_i + 1
%endrep
    add     rsi, 512
    add     r8, 64
    add     rdi, 4
    dec     rdx
    jnz     .fr
    inc     qword [rsp + KA_LOC + 136]
    cmp     qword [rsp + KA_LOC + 136], 2
    jb      .half
    inc     qword [rsp + KA_LOC + 72]
    jmp     .chunk
.reduce:
    ; per row: ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3)) over the 16
    ; tokens to row r of KA_C, transposed, one masked store per token
    lea     rsi, [rsp + KA_FG]
    lea     rdi, [rsp + KA_C]
    mov     rcx, [rsp + KA_LOC + 8]
.red:
    vmovaps zmm0, [rsi]
    vaddps  zmm0, zmm0, [rsi + 64]
    vmovaps zmm1, [rsi + 128]
    vaddps  zmm1, zmm1, [rsi + 192]
    vaddps  zmm0, zmm0, zmm1            ; (F0 + F1) + (F2 + F3)
    vmovaps zmm2, [rsi + 256]
    vaddps  zmm2, zmm2, [rsi + 320]
    vmovaps zmm3, [rsi + 384]
    vaddps  zmm3, zmm3, [rsi + 448]
    vaddps  zmm2, zmm2, zmm3            ; (G0 + G1) + (G2 + G3)
    vsubps  zmm0, zmm0, zmm2
    vmovaps [rdi], zmm0
    add     rsi, 512
    add     rdi, 64
    dec     rcx
    jnz     .red
    T16X16 rsp + KA_C
    mov     rcx, [rsp + KA_LOC + 8]
    mov     edx, 1
    shl     edx, cl
    dec     edx
    kmovw   k3, edx                     ; the tile's m rows
    mov     r9, [rsp + KA_LOC + 80]
    mov     r8, [rsp + KA_LOC + 40]
    shl     r8, 4
    add     r8, [rsp + KA_LOC + 48]     ; first token stored
    imul    r8, r9
    add     r8, [rsp + KA_LOC + 16]
    mov     rax, [rsp + KA_LOC + 48]
    shl     rax, 6
    lea     rsi, [rsp + KA_C + rax]
    mov     rcx, [rsp + KA_LOC + 56]
    sub     rcx, [rsp + KA_LOC + 48]
    jle     .grp_next
.stn:
    vmovaps zmm0, [rsi]
    vmovups [r8]{k3}, zmm0
    add     rsi, 64
    add     r8, r9
    dec     rcx
    jnz     .stn
.grp_next:
    mov     qword [rsp + KA_LOC + 120], 1
    inc     qword [rsp + KA_LOC + 40]
    jmp     .grp
.tile_next:
    mov     rax, [rsp + KA_LOC + 8]
    sub     [rsp + KA_LOC + 32], rax
    lea     rcx, [rax*4]
    add     [rsp + KA_LOC + 16], rcx
    imul    rax, [rsp + KA_LOC + 24]
    add     [rsp + KA_LOC + 0], rax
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

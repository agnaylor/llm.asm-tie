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
; Kernel: one row against 16 tokens at a time. Per group of 64 weights
; (sub-blocks 2g, 2g+1: the 32 packed bytes' low and high nibbles), the
; codes are unpacked once; per token vpmaddubsw (codes x activation codes:
; pairs <= 2 * 15 * 127, no saturation) and vpdpwssd with the sub-block
; scales as int16 accumulate sc_j * (code x activation) in 16 int32 lanes.
; Per super-block the 16 tokens' lanes are reduced to one zmm (token t in
; lane t), the min sums come from 4 vpdpwssd on the S table (lane t =
; token t), then one conversion and fused multiply-add / -subtract each.
; In: rdi = W, rdx = out (token 0), rcx = K, r8 = r0, r9 = r1.
; ============================================================================

%define Q4KF_RB         16
%define Q4KF_XQS        Q8B_XQ_STRIDE
%define Q4KF_SG         PREFILL_MAX_K                   ; per 16 tokens: K/256 x 256 B
%define Q4KF_XG         ((PREFILL_MAX_K / 256) * 64)    ; per 16 tokens: K/256 x 64 B
; frame: 0 W, 8 out, 16 K, 24 row stride, 32 r1, 40 block start, 48 block end,
;        56 t0, 64 row, 72 m pairs (16 bytes)
%define Q4KF_FRAME      88

; Q4KF_TOK t, op: token t of the current group (rsi + 64 * g in r10)
%macro Q4KF_TOK 2
    vpmaddubsw  zmm18, zmm16, [rax + r10 + %1 * Q4KF_XQS]
    %2          zmm%1, zmm18, zmm17
%endmacro

; Q4KF_GRP g, idx, op: unpack group g, its scale pattern, the 16 tokens
%macro Q4KF_GRP 3
    vmovdqu8    ymm16, [rbx + rbp + 32 * %1]
    vpsrlw      ymm19, ymm16, 4
    vpandd      ymm16, ymm16, ymm21
    vpandd      ymm19, ymm19, ymm21
    vinserti64x4 zmm16, zmm16, ymm19, 1
    vpermd      zmm17, %2, zmm30
    lea         r10, [rsi + 64 * %1]
%assign %%t 0
%rep 16
    Q4KF_TOK %%t, %3
%assign %%t %%t + 1
%endrep
%endmacro

%macro Q4KF_H1 2
    vpunpckldq  zmm16, zmm%1, zmm%2
    vpunpckhdq  zmm%1, zmm%1, zmm%2
    vpaddd      zmm%1, zmm%1, zmm16
%endmacro
%macro Q4KF_H2 2
    vpunpcklqdq zmm16, zmm%1, zmm%2
    vpunpckhqdq zmm%1, zmm%1, zmm%2
    vpaddd      zmm%1, zmm%1, zmm16
%endmacro

q4kf_batch_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, Q4KF_FRAME
    mov     [rsp], rdi
    mov     [rsp + 8], rdx
    mov     [rsp + 16], rcx
    mov     rax, rcx
    shr     rax, 1
    mov     rbx, rcx
    shr     rbx, 4
    add     rax, rbx
    mov     [rsp + 24], rax             ; row stride = K/2 + K/16
    mov     [rsp + 32], r9
    mov     [rsp + 40], r8

    vpbroadcastb zmm21, [rel q4_mask0f]
    vmovdqu32   zmm22, [rel q4kv_idx]
    vmovdqu32   zmm23, [rel q4kv_idx + 64]
    vmovdqu32   zmm24, [rel q4kv_idx + 128]
    vmovdqu32   zmm25, [rel q4kv_idx + 192]
    mov     rax, [rel q8b_out_stride]
    shr     rax, 2
    vpbroadcastd zmm20, eax
    vpmulld zmm20, zmm20, [rel q4kf_iota] ; scatter index of token t: t * stride / 4

.block:
    mov     rax, [rsp + 40]
    cmp     rax, [rsp + 32]
    jae     .done
    lea     rcx, [rax + Q4KF_RB]
    cmp     rcx, [rsp + 32]
    cmova   rcx, [rsp + 32]
    mov     [rsp + 48], rcx             ; block end
    mov     qword [rsp + 56], 0         ; t0

.group:
    mov     rax, [rsp + 56]
    cmp     rax, [rel q4kf_nf]
    jae     .block_next
    mov     rax, [rsp + 40]
    mov     [rsp + 64], rax             ; row = block start

.row:
    mov     rax, [rsp + 64]
    cmp     rax, [rsp + 48]
    jae     .group_next
    imul    rax, [rsp + 24]
    mov     rbx, [rsp]
    add     rbx, rax                    ; row codes
    mov     r12, [rsp + 16]             ; K
    mov     r11, r12
    shr     r11, 1
    add     r11, rbx                    ; super-block headers
    mov     r15, [rsp + 56]             ; t0 (a multiple of 16)
    imul    rax, r15, Q4KF_XQS
    lea     rcx, [rel q4kf_xq]
    add     rax, rcx                    ; token t0's codes
    mov     r13, r15
    shr     r13, 4
    imul    rdx, r13, Q4KF_SG
    lea     rcx, [rel q4kf_s]
    add     rdx, rcx                    ; the 16 tokens' S table
    imul    r8, r13, Q4KF_XG
    lea     rcx, [rel q4kf_xs]
    add     r8, rcx                     ; their xs

    vpxord  zmm31, zmm31, zmm31         ; F
    xor     esi, esi                    ; activation offset: 0, 256, ...
    xor     ebp, ebp                    ; packed offset: 0, 128, ...
    xor     r9d, r9d                    ; header offset: 0, 16, ...
    xor     ecx, ecx                    ; S offset: 0, 256, ...  (xs: / 4)

align 16
.sb:
    vpmovzxbd   ymm26, qword [r11 + r9 + 4]     ; 8 x (sc_lo | m_lo << 4)
    vpbroadcastd ymm27, dword [r11 + r9 + 12]   ; high bits
    vpsrlvd     ymm28, ymm27, [rel q4k_sh_sc]
    vpsrlvd     ymm27, ymm27, [rel q4k_sh_m]
    vpandd      ymm28, ymm28, [rel q4k_dw3]
    vpandd      ymm27, ymm27, [rel q4k_dw3]
    vpslld      ymm28, ymm28, 4
    vpslld      ymm27, ymm27, 4
    vpandd      ymm29, ymm26, ymm21             ; sc_lo
    vpsrld      ymm26, ymm26, 4                 ; m_lo
    vpord       ymm29, ymm29, ymm28             ; sc_j
    vpord       ymm26, ymm26, ymm27             ; m_j
    vpslld      ymm30, ymm29, 16
    vpord       ymm30, ymm30, ymm29             ; sc_j in both int16 halves
    vpmovdw     [rsp + 72], ymm26               ; m_j as int16: pairs (m_2p, m_2p+1)

    Q4KF_GRP 0, zmm22, vpmaddwd
    Q4KF_GRP 1, zmm23, vpdpwssd
    Q4KF_GRP 2, zmm24, vpdpwssd
    Q4KF_GRP 3, zmm25, vpdpwssd

    ; I: token t's 16 lanes summed into lane t. Per 128-bit chunk, a pair
    ; (a, b) -> [a0+a2, b0+b2, a1+a3, b1+b3], two pairs -> [a, b, c, d]
    Q4KF_H1 0, 1
    Q4KF_H1 2, 3
    Q4KF_H1 4, 5
    Q4KF_H1 6, 7
    Q4KF_H1 8, 9
    Q4KF_H1 10, 11
    Q4KF_H1 12, 13
    Q4KF_H1 14, 15
    Q4KF_H2 0, 2                                ; per chunk: tokens 0..3
    Q4KF_H2 4, 6                                ; 4..7
    Q4KF_H2 8, 10                               ; 8..11
    Q4KF_H2 12, 14                              ; 12..15
    vshufi32x4  zmm16, zmm0, zmm4, 0x44
    vshufi32x4  zmm17, zmm0, zmm4, 0xEE
    vpaddd      zmm16, zmm16, zmm17
    vshufi32x4  zmm18, zmm8, zmm12, 0x44
    vshufi32x4  zmm19, zmm8, zmm12, 0xEE
    vpaddd      zmm18, zmm18, zmm19
    vshufi32x4  zmm0, zmm16, zmm18, 0x88
    vshufi32x4  zmm1, zmm16, zmm18, 0xDD
    vpaddd      zmm0, zmm0, zmm1                ; I, lane t = token t

    ; M: lane t = sum_j m_j * S_j of token t
    vpxord      zmm1, zmm1, zmm1
    vmovdqu32   zmm2, [rdx + rcx]
    vpdpwssd    zmm1, zmm2, [rsp + 72]{1to16}
    vmovdqu32   zmm2, [rdx + rcx + 64]
    vpdpwssd    zmm1, zmm2, [rsp + 76]{1to16}
    vmovdqu32   zmm2, [rdx + rcx + 128]
    vpdpwssd    zmm1, zmm2, [rsp + 80]{1to16}
    vmovdqu32   zmm2, [rdx + rcx + 192]
    vpdpwssd    zmm1, zmm2, [rsp + 84]{1to16}

    vmovd       xmm2, dword [r11 + r9]          ; d, dmin (fp16)
    vcvtph2ps   xmm2, xmm2
    vbroadcastss zmm3, xmm2                     ; d
    vmovshdup   xmm2, xmm2
    vbroadcastss zmm2, xmm2                     ; dmin
    mov         r14, rcx
    shr         r14, 2
    vmulps      zmm3, zmm3, [r8 + r14]          ; fl(d * xs)
    vmulps      zmm2, zmm2, [r8 + r14]          ; fl(dmin * xs)
    vcvtdq2ps   zmm0, zmm0
    vcvtdq2ps   zmm1, zmm1
    vfmadd231ps zmm31, zmm0, zmm3
    vfnmadd231ps zmm31, zmm1, zmm2

    add     rsi, 256
    add     rbp, 128
    add     r9, 16
    add     rcx, 256
    cmp     rsi, r12
    jb      .sb

    ; store tokens t0 .. min(t0 + 16, nf) - 1 of this row
    mov     rcx, [rel q4kf_nf]
    sub     rcx, r15
    mov     eax, 0xFFFF
    cmp     rcx, 16
    jae     .mask
    mov     eax, 1
    shl     eax, cl
    dec     eax
.mask:
    kmovw   k1, eax
    mov     rax, r15
    imul    rax, [rel q8b_out_stride]
    add     rax, [rsp + 8]
    mov     rcx, [rsp + 64]
    lea     rax, [rax + rcx * 4]
    vscatterdps [rax + zmm20 * 4]{k1}, zmm31

    inc     qword [rsp + 64]
    jmp     .row
.group_next:
    add     qword [rsp + 56], 16
    jmp     .group
.block_next:
    mov     rax, [rsp + 48]
    mov     [rsp + 40], rax
    jmp     .block
.done:
    vzeroupper
    add     rsp, Q4KF_FRAME
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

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

; ----------------------------------------------------------------------------
; uint32 matmul_q4kf_set(uint32 on, uint64 nf): q4kf for the first nf tokens
; of the following chunks (on = 1, and the CPU has the VNNI kernels), off
; with on = 0. Returns whether it is on. Main thread, between pool jobs.
; ----------------------------------------------------------------------------
matmul_q4kf_set:
    xor     eax, eax
    test    edi, edi
    jz      .set
    mov     eax, [rel g_q8vnni]
.set:
    mov     [rel g_q4kf_on], eax
    xor     ecx, ecx
    test    eax, eax
    cmovnz  rcx, rsi
    mov     [rel q4kf_nf], rcx
    mov     [rel q4k_tstart], rcx
    ret

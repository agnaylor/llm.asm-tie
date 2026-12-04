; ============================================================================
; matmul_q4kv.inc -- AVX-512 VNNI batched prefill against a Q4_K matrix
; (q4kv_batch_range), included by matmul.asm inside %if Q8V.
;
; Taken by q4_batch_range while g_wq4 == 2, g_q8vnni != 0 and K % 256 == 0.
; Per (row, token) it runs the floating-point operations of the 1-token
; kernel (matmul_q4k_range) in that kernel's order, so every output has its
; bytes:
;   - the 8 int32 lane dots of a 32-weight sub-block (4 products each) are
;     the same integers: vpdpbusd of the 4-bit codes (u8, 0..15) with x (s8)
;     equals vpmaddubsw + vpmaddwd, and nothing saturates (15 * 128 * 2).
;   - one zmm holds two sub-blocks' 8 lanes: accumulator A of a token is
;     [acc0 | acc1] of the 1-token kernel and B is [acc2 | acc3]. A group's
;     codes zmm is [low nibbles | high nibbles] of its 32 packed bytes, the
;     same sub-block pair the 1-token kernel feeds to acc0/acc1 (or
;     acc2/acc3), against the 64 activation bytes of that pair.
;   - the sub-block scale S_j = fl(fl(d * sc_j) * xs_j): fl(d * sc_j) per
;     row as there, xs_j from q8v_se (the block's sx in each of its 8 lanes,
;     written by q8v_quant), so the product is the same float per lane; the
;     min term acc += fl(dmin * m_j) * xsum_j as there; the same reduction
;     ((acc0 + acc1) + (acc2 + acc3)) - min, two vhaddps, high half last.
; Each group's codes are unpacked once for 4 tokens. Rows run in blocks of
; Q4KV_RB, token groups of 4 inside a block (activations stay in L1/L2, the
; block's rows in L2). A token group past q8b_n reads the next batch slots
; (inside the buffers: PREFILL_BATCH_MAX is a multiple of 4) and does not
; store them. The first token is q4k_tstart (0, or q4kf_nf while q4kf reads
; the tokens before it, matmul_q4kf.inc).
; In: rdi = W, rdx = out (token 0), rcx = K, r8 = r0, r9 = r1.
; ============================================================================

%define Q4KV_RB         16
%define Q4KV_XQS        Q8B_XQ_STRIDE
%define Q4KV_SES        Q8V_STRIDE
%define Q4KV_XSS        Q8B_XS_STRIDE
; frame: 0 W, 8 out, 16 K, 24 row stride, 32 r1, 40 block start, 48 block end,
;        56 t0, 64 row
%define Q4KV_FRAME      72

; Q4KV_TOK t, g, acc: one token's sub-block pair of group g
%macro Q4KV_TOK 3
    vpxord      zmm14, zmm14, zmm14
    vpdpbusd    zmm14, zmm12, [rax + rsi + 64 * %2 + %1 * Q4KV_XQS]
    vcvtdq2ps   zmm14, zmm14
    vmulps      zmm15, zmm13, [rdx + rsi + 64 * %2 + %1 * Q4KV_SES]
    vfmadd231ps %3, zmm14, zmm15
%endmacro

; Q4KV_GRP g, idx, acc0..acc3: unpack group g's codes, its scale pattern,
; then the 4 tokens
%macro Q4KV_GRP 6
    vmovdqu     ymm12, [rbx + r10 + 32 * %1]
    vpsrlw      ymm23, ymm12, 4
    vpandd      ymm12, ymm12, ymm22
    vpandd      ymm23, ymm23, ymm22
    vinserti64x4 zmm12, zmm12, ymm23, 1
    vpermps     zmm13, %2, zmm16
    Q4KV_TOK 0, %1, %3
    Q4KV_TOK 1, %1, %4
    Q4KV_TOK 2, %1, %5
    Q4KV_TOK 3, %1, %6
%endmacro

; Q4KV_STORE t, A, B, ya, yb, ym: reduce token t and store it if t0 + t < n
%macro Q4KV_STORE 6
    mov         rax, [rsp + 56]
    add         rax, %1
    cmp         rax, [rel q8b_n]
    jae         %%skip
    vextractf64x4 ymm14, %2, 1
    vaddps      ymm14, %4, ymm14
    vextractf64x4 ymm15, %3, 1
    vaddps      ymm15, %5, ymm15
    vaddps      ymm14, ymm14, ymm15
    vsubps      ymm14, ymm14, %6
    vhaddps     ymm14, ymm14, ymm14
    vhaddps     ymm14, ymm14, ymm14
    vextractf128 xmm15, ymm14, 1
    vaddss      xmm14, xmm14, xmm15
    imul        rax, [rel q8b_out_stride]
    add         rax, [rsp + 8]
    mov         rcx, [rsp + 64]
    vmovss      [rax + rcx * 4], xmm14
%%skip:
%endmacro

q4kv_batch_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, Q4KV_FRAME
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

    vpbroadcastb zmm22, [rel q4_mask0f]
    vmovdqu32   zmm18, [rel q4kv_idx]
    vmovdqu32   zmm19, [rel q4kv_idx + 64]
    vmovdqu32   zmm20, [rel q4kv_idx + 128]
    vmovdqu32   zmm21, [rel q4kv_idx + 192]

.block:
    mov     rax, [rsp + 40]
    cmp     rax, [rsp + 32]
    jae     .done
    lea     rcx, [rax + Q4KV_RB]
    cmp     rcx, [rsp + 32]
    cmova   rcx, [rsp + 32]
    mov     [rsp + 48], rcx             ; block end
    mov     rax, [rel q4k_tstart]
    mov     [rsp + 56], rax             ; t0: 0, or q4kf's first token after it

.group:
    mov     rax, [rsp + 56]
    cmp     rax, [rel q8b_n]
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
    mov     r15, [rsp + 56]             ; t0
    imul    rax, r15, Q4KV_XQS
    lea     rcx, [rel q8b_xq]
    add     rax, rcx                    ; token t0's codes
    imul    rdx, r15, Q4KV_SES
    lea     rcx, [rel q8v_se]
    add     rdx, rcx                    ; its se row
    imul    r8, r15, Q4KV_XSS
    lea     rcx, [rel q8b_xsum]
    add     r8, rcx                     ; its block sums

    vpxord  zmm0, zmm0, zmm0
    vpxord  zmm1, zmm1, zmm1
    vpxord  zmm2, zmm2, zmm2
    vpxord  zmm3, zmm3, zmm3
    vpxord  zmm4, zmm4, zmm4
    vpxord  zmm5, zmm5, zmm5
    vpxord  zmm6, zmm6, zmm6
    vpxord  zmm7, zmm7, zmm7
    vpxord  zmm8, zmm8, zmm8
    vpxord  zmm9, zmm9, zmm9
    vpxord  zmm10, zmm10, zmm10
    vpxord  zmm11, zmm11, zmm11
    xor     esi, esi                    ; activation offset: 0, 256, ...
    xor     r10d, r10d                  ; packed offset: 0, 128, ...
    xor     r9d, r9d                    ; header offset: 0, 16, ...
    xor     ecx, ecx                    ; xsum offset: 0, 32, ...

align 16
.sb:
    vmovd       xmm24, dword [r11 + r9]         ; d, dmin (fp16)
    vcvtph2ps   xmm24, xmm24
    vpmovzxbd   ymm25, qword [r11 + r9 + 4]     ; 8 x (sc_lo | m_lo << 4)
    vpbroadcastd ymm26, dword [r11 + r9 + 12]   ; high bits
    vpsrlvd     ymm27, ymm26, [rel q4k_sh_sc]
    vpsrlvd     ymm26, ymm26, [rel q4k_sh_m]
    vpandd      ymm27, ymm27, [rel q4k_dw3]
    vpandd      ymm26, ymm26, [rel q4k_dw3]
    vpslld      ymm27, ymm27, 4
    vpslld      ymm26, ymm26, 4
    vpandd      ymm28, ymm25, ymm22             ; sc_lo
    vpsrld      ymm29, ymm25, 4                 ; m_lo
    vpord       ymm28, ymm28, ymm27             ; sc_j
    vpord       ymm29, ymm29, ymm26             ; m_j
    vcvtdq2ps   ymm28, ymm28
    vcvtdq2ps   ymm29, ymm29
    vbroadcastss ymm30, xmm24                   ; d
    vmovshdup   xmm31, xmm24
    vbroadcastss ymm31, xmm31                   ; dmin
    vmulps      ymm16, ymm28, ymm30             ; fl(sc_j * d)
    vmulps      ymm17, ymm29, ymm31             ; fl(m_j * dmin)
    vfmadd231ps ymm8, ymm17, [r8 + rcx]
    vfmadd231ps ymm9, ymm17, [r8 + rcx + Q4KV_XSS]
    vfmadd231ps ymm10, ymm17, [r8 + rcx + 2 * Q4KV_XSS]
    vfmadd231ps ymm11, ymm17, [r8 + rcx + 3 * Q4KV_XSS]

    Q4KV_GRP 0, zmm18, zmm0, zmm1, zmm2, zmm3
    Q4KV_GRP 1, zmm19, zmm4, zmm5, zmm6, zmm7
    Q4KV_GRP 2, zmm20, zmm0, zmm1, zmm2, zmm3
    Q4KV_GRP 3, zmm21, zmm4, zmm5, zmm6, zmm7

    add     rsi, 256
    add     r10, 128
    add     r9, 16
    add     rcx, 32
    cmp     rsi, r12
    jb      .sb

    Q4KV_STORE 0, zmm0, zmm4, ymm0, ymm4, ymm8
    Q4KV_STORE 1, zmm1, zmm5, ymm1, ymm5, ymm9
    Q4KV_STORE 2, zmm2, zmm6, ymm2, ymm6, ymm10
    Q4KV_STORE 3, zmm3, zmm7, ymm3, ymm7, ymm11

    inc     qword [rsp + 64]
    jmp     .row
.group_next:
    add     qword [rsp + 56], 4
    jmp     .group
.block_next:
    mov     rax, [rsp + 48]
    mov     [rsp + 40], rax
    jmp     .block
.done:
    vzeroupper
    add     rsp, Q4KV_FRAME
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; matmul_q4kv.inc -- AVX-512 VNNI batched prefill against a Q4_K matrix
; (q4kv_batch_range), included by matmul.asm inside %if Q8V.
;
; Taken by q4_batch_range while g_wq4 == 2, g_q8vnni != 0 and K % 256 == 0.
; Per (row, token) it runs the floating-point operations of the 1-token
; kernel (matmul_q4k_range) in that kernel's order, so every output has its
; bytes. The 1-token kernel keeps 4 accumulators of 8 lanes (acc0..acc3) and
; a min accumulator of 8 lanes; per super-block:
;   min[j]     += fl(m_j * dmin) * xsum_j          (fused), j = 0..7
;   acc[j%4][q] += float(T_jq) * fl(fl(sc_j * d) * xs_j)   (fused),
;     j = 0..7 in order, q = 0..7: T_jq the sum of the 4 products of
;     sub-block j's codes 4q..4q+3 (u8, 0..15) and the activation codes
;     (s8), exact
; and at the end e_q = ((acc0[q] + acc1[q]) + (acc2[q] + acc3[q])) - min[q],
; out = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7)).
;
; Kernel (q4ke_batch_range, taken on Intel CPUs; q4kvr_batch_range below
; elsewhere): 16 rows (one per dword lane) against up to 8 tokens at a time,
; the accumulators of the 8 tokens in the frame (about 22 KB, so that the
; frames of two SMT siblings fit one 48 KB L1; 16 tokens lost 19% at 16
; threads on c7i). Per super-block the 16
; rows' scales are decoded once (fl(sc_j * d), fl(m_j * dmin) as floats);
; per group of 64 weights the rows' code bytes are transposed once so that
; lane r holds row r's 4 bytes at k .. k+3, then per token and sub-block one
; vmulps gives fl(fl(sc_j * d) * xs_j) of the 16 rows and per lane q one
; vpdpbusd with the token's 4 activation codes broadcast gives T_jq of all
; 16 rows (from 1.5 * 2^23, see .sb). The first token is q4k_tstart (0, or q4kf_nf while q4kf reads
; the tokens before it, matmul_q4kf.inc).
; In: rdi = W, rdx = out (token 0), rcx = K, r8 = r0, r9 = r1.
; ============================================================================

%define Q4KV_XQS        Q8B_XQ_STRIDE
%define Q4KV_XSS        Q8B_XS_STRIDE
%define Q4E_TG          8                       ; tokens per pass (two SMT siblings' frames fit one L1)
%define Q4E_AS          (Q4E_TG * 64)           ; F / G stride of a
; frame (64-byte aligned)
%define Q4E_ACC         0                       ; F[a][t]: a * Q4E_AS + t * 64
%define Q4E_MIN         (4 * Q4E_AS)            ; G[a][t]: a * Q4E_AS + t * 64
%define Q4E_DSC         (Q4E_MIN + 4 * Q4E_AS)  ; 8 x 64: fl(sc_j * d) of the 16 rows
%define Q4E_DM          (Q4E_DSC + 512)         ; 8 x 64: fl(m_j * dmin)
%define Q4E_T           (Q4E_DM + 512)          ; 8 x 64: the group's codes, row r in lane r
%define Q4E_OFF         (Q4E_T + 512)           ; 16 x 8: row i's offset, min(i, rows - 1) * stride
%define Q4E_W           (Q4E_OFF + 128)
%define Q4E_OUT         (Q4E_W + 8)
%define Q4E_K           (Q4E_W + 16)
%define Q4E_STRIDE      (Q4E_W + 24)
%define Q4E_R1          (Q4E_W + 32)
%define Q4E_ROW         (Q4E_W + 40)            ; block start
%define Q4E_T0          (Q4E_W + 48)            ; first token of the pass
%define Q4E_NT          (Q4E_W + 56)            ; its tokens
%define Q4E_SB          (Q4E_W + 64)            ; super-block offset in the row's codes (K/2 units)
%define Q4E_SP          (Q4E_W + 72)
%define Q4E_TMODE       (Q4E_W + 80)            ; 1: the block's headers are in Q4E_TAB
%define Q4E_TR          (Q4E_W + 88)            ; Qwen3.5 build: t0 | t1 << 32
%define Q4E_TAB         (Q4E_W + 192)           ; (64-aligned) per super-block 512 B fl(sc_j * d), 512 B fl(m_j * dmin)
%ifdef BARE_METAL
%define Q4E_TB          0                       ; (32 KB AP stacks: decode per pass)
%else
%define Q4E_TB          65536                   ; K <= 16384
%endif
%define Q4E_FRAME       (Q4E_TAB + Q4E_TB)      ; about 22 KB + the table

; Q4E_LOAD: the 32 code bytes at r13 + rax of the block's 16 rows, transposed:
; dword lane r of [rsp + Q4E_T + 64 q] = dword q of row r. Clobbers zmm0..15,
; r8, r9.
%macro Q4E_LOAD 0
%assign qe_i 0
%rep 8
    mov         r8, [rsp + Q4E_OFF + 8 * qe_i]
    mov         r9, [rsp + Q4E_OFF + 8 * qe_i + 64]
    add         r8, rax
    add         r9, rax
    vmovdqu     ymm%[qe_i], [r13 + r8]
    vinserti64x4 zmm%[qe_i], zmm%[qe_i], [r13 + r9], 1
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
    vmovdqa64   zmm8, zmm%[qe_i]
    vpermt2q    zmm8, zmm25, zmm%[qe_b]
    vpermt2q    zmm%[qe_i], zmm26, zmm%[qe_b]
    vmovdqa32   [rsp + Q4E_T + 64 * qe_i], zmm8
    vmovdqa32   [rsp + Q4E_T + 64 * qe_i + 256], zmm%[qe_i]
%assign qe_i qe_i + 1
%endrep
%endmacro

; Q4E_SUB s, a: sub-block j = 2g + s (low nibbles for s = 0, high for 1),
; accumulator a = j % 4, against the pass's tokens. In: rdi = codes of token
; t0 at the group (x + 256 sb + 64 g), rbx = xs of token t0 at the group's
; first sub-block ((8 sb + 2g) * 4), r10 = ACC + a * Q4E_AS, r11 = j * 64,
; rcx = tokens. Codes in zmm16..23, fl(sc_j * d) in zmm24.
%macro Q4E_SUB 2
%assign qe_q 0
%rep 8
%assign qe_w 16 + qe_q
%if %1
    vpsrlw      zmm%[qe_w], [rsp + Q4E_T + 64 * qe_q], 4
    vpandd      zmm%[qe_w], zmm%[qe_w], zmm27
%else
    vpandd      zmm%[qe_w], zmm27, [rsp + Q4E_T + 64 * qe_q]
%endif
%assign qe_q qe_q + 1
%endrep
    vmovaps     zmm24, [rbp + r11]
    push        rdi
    push        rbx
    push        r10
    push        rcx
%%tok:
    vmulps      zmm28, zmm24, [rbx + 4 * %1]{1to16}     ; fl(fl(sc_j * d) * xs_j)
    vmovdqa32   zmm0, zmm31
    vpxord      zmm1, zmm1, zmm1
%assign qe_q 0
%rep 8
%assign qe_w 16 + qe_q
%assign qe_tt qe_q / 4
    vpdpbusd    zmm%[qe_tt], zmm%[qe_w], [rdi + 32 * %1 + 4 * qe_q]{1to16}
%assign qe_q qe_q + 1
%endrep
    vpaddd      zmm0, zmm0, zmm1                        ; the block's total T, exact
    vsubps      zmm0, zmm0, zmm31                       ; float(T), exact
    vmovaps     zmm8, [r10]
    vfmadd231ps zmm8, zmm0, zmm28                       ; F[j % 4] += float(T) * S_j
    vmovaps     [r10], zmm8
    add         rdi, Q4KV_XQS
    add         rbx, Q4KV_XSS
    add         r10, 64
    dec         rcx
    jnz         %%tok
    pop         rcx
    pop         r10
    pop         rbx
    pop         rdi
%endmacro

; Q4E_HDR: super-block r15's header of the block at r13 decoded into [rbp]
; (8 x 64 B fl(sc_j * d), then 8 x 64 B fl(m_j * dmin)). Clobbers zmm0..9,
; zmm30, zmm31, k2, r14, rax.
%macro Q4E_HDR 0
    ; the 16 rows' header: d|dmin, sc/m low bits, high bits
    mov     r14, [rsp + Q4E_K]
    shr     r14, 1
    add     r14, r13
    mov     rax, r15
    shl     rax, 4
    add     r14, rax                    ; header of super-block sb, row 0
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
%assign qe_j 0
%rep 8
%if qe_j < 4
    vpsrld      zmm4, zmm1, 8 * qe_j
%else
    vpsrld      zmm4, zmm2, 8 * (qe_j - 4)
%endif
    vpsrld      zmm5, zmm4, 4
    vpandd      zmm4, zmm4, zmm8                ; sc_lo
    vpandd      zmm5, zmm5, zmm8                ; m_lo
    vpsrld      zmm6, zmm3, 2 * qe_j
    vpsrld      zmm7, zmm3, 16 + 2 * qe_j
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
    vmovaps     [rbp + 64 * qe_j], zmm4
    vmovaps     [rbp + 512 + 64 * qe_j], zmm5
%assign qe_j qe_j + 1
%endrep
%endmacro

%if Q4KF35
q4ke_batch_range:
    mov     rsi, [rel q8b_n]
    shl     rsi, 32
    or      rsi, [rel q4k_tstart]       ; tokens [q4k_tstart, q8b_n)
; q4ke_tr: q4ke_batch_range on tokens [t0, t1) of the batch slots, rsi = t0 |
; t1 << 32 (moe.inc's pool jobs)
q4ke_tr:
%else
q4ke_batch_range:
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, Q4E_FRAME
    and     rsp, -64
    mov     [rsp + Q4E_SP], rax
%if Q4KF35
    mov     [rsp + Q4E_TR], rsi
%endif
    mov     [rsp + Q4E_W], rdi
    mov     [rsp + Q4E_OUT], rdx
    mov     [rsp + Q4E_K], rcx
    mov     rax, rcx
    shr     rax, 1
    mov     rbx, rcx
    shr     rbx, 4
    add     rax, rbx
    mov     [rsp + Q4E_STRIDE], rax     ; row stride = K/2 + K/16
    mov     [rsp + Q4E_R1], r9
    mov     [rsp + Q4E_ROW], r8
    vmovdqu64   zmm25, [rel q4kf_plo]
    vmovdqu64   zmm26, [rel q4kf_phi]
    vpbroadcastb zmm27, [rel q4_mask0f]
    vpbroadcastd zmm29, eax
    vpmulld     zmm29, zmm29, [rel q4kf_iota]   ; gather index of row r: r * stride

.block:
    mov     rax, [rsp + Q4E_ROW]
    mov     rcx, [rsp + Q4E_R1]
    sub     rcx, rax
    jbe     .done
    cmp     rcx, 16
    jbe     .rows
    mov     ecx, 16
.rows:
    mov     edx, 1
    shl     edx, cl
    dec     edx
    kmovw   k1, edx                     ; the block's rows
    mov     r8, [rsp + Q4E_STRIDE]
    xor     edx, edx
    xor     r9d, r9d
.off:
    mov     [rsp + Q4E_OFF + 8 * r9], rdx
    inc     r9
    cmp     r9, rcx
    jae     .off_last
    add     rdx, r8
.off_last:
    cmp     r9, 16
    jb      .off
    imul    rax, r8
    add     rax, [rsp + Q4E_W]
    mov     r13, rax                    ; the block's first row
    ; the block's headers once for all its passes (K <= Q4E_TB / 4)
    mov     qword [rsp + Q4E_TMODE], 0
    mov     rax, [rsp + Q4E_K]
    cmp     rax, Q4E_TB / 4
    ja      .tab_done
    mov     qword [rsp + Q4E_TMODE], 1
    xor     r15d, r15d
    lea     rbp, [rsp + Q4E_TAB]
.tab:
    Q4E_HDR
    add     rbp, 1024
    inc     r15
    mov     rax, r15
    shl     rax, 8
    cmp     rax, [rsp + Q4E_K]
    jb      .tab
.tab_done:
%if Q4KF35
    mov     eax, [rsp + Q4E_TR]
%else
    mov     rax, [rel q4k_tstart]
%endif
    mov     [rsp + Q4E_T0], rax

.pass:
    mov     rax, [rsp + Q4E_T0]
%if Q4KF35
    mov     ecx, [rsp + Q4E_TR + 4]
%else
    mov     rcx, [rel q8b_n]
%endif
    sub     rcx, rax
    jbe     .block_next
    cmp     rcx, Q4E_TG
    jbe     .nt
    mov     ecx, Q4E_TG
.nt:
    mov     [rsp + Q4E_NT], rcx
    vpxord  zmm0, zmm0, zmm0
%assign qe_t 0
%rep (Q4E_MIN + 4 * Q4E_AS) / 64          ; F and G
    vmovaps [rsp + Q4E_ACC + 64 * qe_t], zmm0
%assign qe_t qe_t + 1
%endrep
    mov     qword [rsp + Q4E_SB], 0
    xor     r15d, r15d                  ; super-block index

.sb:
    mov     rbp, [rsp + Q4E_TMODE]
    test    rbp, rbp
    jz      .hdr_pass
    mov     rbp, r15
    shl     rbp, 10
    lea     rbp, [rsp + Q4E_TAB + rbp]           ; the block's table
    jmp     .hdr_done
.hdr_pass:
    lea     rbp, [rsp + Q4E_DSC]
    Q4E_HDR
.hdr_done:

    ; G[j % 4][t] += fl(m_j * dmin) * xsum_j, j = 0..7 in order
    mov     rax, [rsp + Q4E_T0]
    imul    rbx, rax, Q4KV_XSS
    lea     rcx, [rel q8b_xsum]
    add     rbx, rcx
    lea     rbx, [rbx + r15 * 8]
    lea     rbx, [rbx + r15 * 8]
    lea     rbx, [rbx + r15 * 8]
    lea     rbx, [rbx + r15 * 8]        ; + sb * 32
    lea     r10, [rsp + Q4E_MIN]
    mov     rcx, [rsp + Q4E_NT]
%assign qe_j 0
%rep 8
%assign qe_r 16 + qe_j
    vmovaps     zmm%[qe_r], [rbp + 512 + 64 * qe_j]
%assign qe_j qe_j + 1
%endrep
.min_t:
%assign qe_j 0
%rep 8
%assign qe_r 16 + qe_j
    vmovaps     zmm0, [r10 + Q4E_AS * (qe_j % 4)]
    vfmadd231ps zmm0, zmm%[qe_r], [rbx + 4 * qe_j]{1to16}
    vmovaps     [r10 + Q4E_AS * (qe_j % 4)], zmm0
%assign qe_j qe_j + 1
%endrep
    add     rbx, Q4KV_XSS
    add     r10, 64
    dec     rcx
    jnz     .min_t

    ; the 4 groups of 64 weights. Each lane total starts at the bits of
    ; 1.5 * 2^23 (q4e_magic), so as a float it is 1.5 * 2^23 + T exactly
    ; (|T| <= 4 * 15 * 128 < 2^22) and one vsubps gives float(T): the
    ; vcvtdq2ps it replaces would share port 0 with vpdpbusd.
    vpbroadcastd zmm31, [rel q4e_magic]
    mov     rax, [rsp + Q4E_T0]
    imul    rdi, rax, Q4KV_XQS
    lea     rcx, [rel q8b_xq]
    add     rdi, rcx
    mov     rcx, r15
    shl     rcx, 8
    add     rdi, rcx                    ; token t0's codes at the super-block
    imul    rbx, rax, Q4KV_XSS
    lea     rcx, [rel q8b_xs]
    add     rbx, rcx
    lea     rbx, [rbx + r15 * 8]
    lea     rbx, [rbx + r15 * 8]
    lea     rbx, [rbx + r15 * 8]
    lea     rbx, [rbx + r15 * 8]        ; its xs at the super-block
    mov     rax, [rsp + Q4E_SB]         ; packed offset of the super-block
    mov     rcx, [rsp + Q4E_NT]
    xor     r11d, r11d                  ; j * 64
    xor     r12d, r12d                  ; g
.group:
    Q4E_LOAD
    lea     r10, [rsp + Q4E_ACC]
    test    r12d, 1
    jz      .even
    add     r10, 2 * Q4E_AS
.even:
    Q4E_SUB 0, 0
    add     r10, Q4E_AS
    add     r11, 64
    Q4E_SUB 1, 0
    add     r11, 64
    add     rax, 32
    add     rdi, 64
    add     rbx, 8
    inc     r12d
    cmp     r12d, 4
    jb      .group

    add     qword [rsp + Q4E_SB], 128
    inc     r15
    mov     rax, r15
    shl     rax, 8
    cmp     rax, [rsp + Q4E_K]
    jb      .sb

    ; out = ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3))
    mov     rax, [rsp + Q4E_T0]
    imul    rax, [rel q8b_out_stride]
    add     rax, [rsp + Q4E_OUT]
    mov     rdx, [rsp + Q4E_ROW]
    lea     rax, [rax + rdx * 4]
    lea     r10, [rsp + Q4E_ACC]
    mov     rcx, [rsp + Q4E_NT]
.red:
    vmovaps     zmm0, [r10]
    vaddps      zmm0, zmm0, [r10 + Q4E_AS]
    vmovaps     zmm1, [r10 + 2 * Q4E_AS]
    vaddps      zmm1, zmm1, [r10 + 3 * Q4E_AS]
    vaddps      zmm0, zmm0, zmm1                        ; (F0 + F1) + (F2 + F3)
    vmovaps     zmm2, [r10 + Q4E_MIN]
    vaddps      zmm2, zmm2, [r10 + Q4E_MIN + Q4E_AS]
    vmovaps     zmm3, [r10 + Q4E_MIN + 2 * Q4E_AS]
    vaddps      zmm3, zmm3, [r10 + Q4E_MIN + 3 * Q4E_AS]
    vaddps      zmm2, zmm2, zmm3                        ; (G0 + G1) + (G2 + G3)
    vsubps      zmm0, zmm0, zmm2
    vmovups     [rax]{k1}, zmm0
    add     rax, [rel q8b_out_stride]
    add     r10, 64
    dec     rcx
    jnz     .red
    add     qword [rsp + Q4E_T0], Q4E_TG
    jmp     .pass
.block_next:
    add     qword [rsp + Q4E_ROW], 16
    jmp     .block
.done:
    vzeroupper
    mov     rsp, [rsp + Q4E_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4kv_batch_range: q4ka_range (AMX, matmul_q4ka.inc) for 16 tokens or more
; where the CPU has AMX-INT8, else the rows-in-lanes kernel. The same bytes.
q4kv_batch_range:
    cmp     dword [rel g_q8amx], 0
    je      q4ke_batch_range
    cmp     rcx, Q8F_AMX_MIN_K
    jbe     q4ke_batch_range
    mov     rax, [rel q8b_n]
    sub     rax, [rel q4k_tstart]
    cmp     rax, 16
    jae     q4ka_range                  ; AMX (q8f_amx_prep filled the tables)
    jmp     q4ke_batch_range            ; under 16 tokens

; ----------------------------------------------------------------------------
; q4kvr_batch_range: the same operations with one row at a time against 4
; tokens, the accumulators in registers (the rows-in-lanes kernel above keeps
; them in the frame, and 512-bit stores run at half rate on Zen 4, where this
; one is faster). Each group's codes are unpacked once for 4 tokens. Rows run
; in blocks of Q4KV_RB, token groups of 4 inside a block (activations stay in
; L1/L2, the block's rows in L2). A token group past q8b_n reads the next
; batch slots (inside the buffers: PREFILL_BATCH_MAX is a multiple of 4) and
; does not store them. One zmm holds two sub-blocks' 8 lanes: accumulator A
; of a token is [acc0 | acc1] of the 1-token kernel and B is [acc2 | acc3].
; The sub-block scale comes from q8v_se (the block's sx in each of its 8
; lanes, written by q8v_quant).
; In: rdi = W, rdx = out (token 0), rcx = K, r8 = r0, r9 = r1.
; ----------------------------------------------------------------------------
%define Q4KV_SES        Q8V_STRIDE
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

q4kvr_batch_range:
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

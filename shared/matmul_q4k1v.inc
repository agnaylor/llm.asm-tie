; ============================================================================
; matmul_q4k1v.inc -- AVX-512 VNNI 1-token rows of a Q4_K matrix (q4k1v_body),
; included by matmul.asm inside %if Q8V (section Q8X_TEXT).
;
; Entered from q4k_range_body while g_q4kv1 != 0, with that body's registers:
; rdi = W, rdx = out (row 0), rcx = K, r8 = r0, r9 = r1, r11 = activation
; codes, rbp = their block scales, r13 = block sums (rbx, rbp, r12..r15
; pushed). Rows are taken four at a time; the (r1 - r0) % 4 rows left go to
; the AVX2 body (q4k_range_a5) on return, so every row's arithmetic is the
; same whatever the range.
;
; Each row gets the float steps of the AVX2 body in its order (Q4_K in
; docs/VERIFICATION.md "What exact means"): per super-block
;   S_j = fl(fl(float(sc_j) * d) * xs_j), M_j = fl(float(m_j) * dmin),
;   F[i] += float(T_i) * S_i, then F[i] += float(T_4+i) * S_4+i   (fused)
;   G[i] += M_i * xsum_i,     then G[i] += M_4+i * xsum_4+i       (fused)
; and at the end ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3)).
; Lane layout: 128-bit lane r holds row r, dword i of it F[i] / G[i], so one
; zmm carries the four rows' accumulators and one instruction does the step
; above for all of them. T_j, the integer total of the 32 products of
; sub-block j's codes (u8, 0..15) and activation codes (s8), comes from
; vpdpbusd: lane r of the code register holds 16 code bytes of row r, the
; activation register the matching 16 activation bytes in every lane, so
; dword i of lane r collects 4 of row r's products; the four dwords are then
; added (exact) into T_j.
; ============================================================================

; Q4K1V_LD z, off, amd: 16 code bytes at off of rows 0..3 (rax + {0, 1, 2,
; 3} * stride) into the lanes of zmm z. amd = 1 (not Intel): rows 0, 1 and
; 2, 3 meet in ymm halves first (zmm z + 4 a scratch), two 256-bit inserts
; and one 512-bit one, where three 512-bit inserts kept Zen 4's shuffle pipes
; the busiest of the loop (1-thread decode 4 to 6% faster there).
%macro Q4K1V_LD 3
%if %3
%assign q1_t %1 + 4
    vmovdqu      xmm%1, [rax + %2]
    vinserti128  ymm%1, ymm%1, [rax + r10 + %2], 1
    vmovdqu      xmm%[q1_t], [rax + r10*2 + %2]
    vinserti128  ymm%[q1_t], ymm%[q1_t], [rax + r12 + %2], 1
    vinserti64x4 zmm%1, zmm%1, ymm%[q1_t], 1
%else
    vmovdqu      xmm%1, [rax + %2]
    vinserti32x4 zmm%1, zmm%1, [rax + r10 + %2], 1
    vinserti32x4 zmm%1, zmm%1, [rax + r10*2 + %2], 2
    vinserti32x4 zmm%1, zmm%1, [rax + r12 + %2], 3
%endif
%endmacro

; Q4K1V_GRP g, a, amd: the 64-weight group g of the super-block (32 code bytes per
; row at rax + 32g; activation codes at rcx + 64g): sub-block 2g's partial
; totals into zmm a, sub-block 2g+1's into zmm a+1. Clobbers zmm8..15
; (zmm12, 13 as Q4K1V_LD's scratch before their broadcasts).
%macro Q4K1V_GRP 3
%assign q1_b %2 + 1
    Q4K1V_LD     8, 32 * %1, %3
    Q4K1V_LD     9, 32 * %1 + 16, %3
    vpsrlw       zmm10, zmm8, 4
    vpsrlw       zmm11, zmm9, 4
    vpandd       zmm8, zmm8, zmm31              ; low nibbles: sub-block 2g, weights 0..15
    vpandd       zmm9, zmm9, zmm31              ; ... weights 16..31
    vpandd       zmm10, zmm10, zmm31            ; high nibbles: sub-block 2g+1
    vpandd       zmm11, zmm11, zmm31
    vbroadcasti32x4 zmm12, [rcx + 64 * %1]
    vbroadcasti32x4 zmm13, [rcx + 64 * %1 + 16]
    vbroadcasti32x4 zmm14, [rcx + 64 * %1 + 32]
    vbroadcasti32x4 zmm15, [rcx + 64 * %1 + 48]
    vpxord       zmm%2, zmm%2, zmm%2
    vpxord       zmm%[q1_b], zmm%[q1_b], zmm%[q1_b]
    vpdpbusd     zmm%2, zmm8, zmm12
    vpdpbusd     zmm%[q1_b], zmm10, zmm14
    vpdpbusd     zmm%2, zmm9, zmm13
    vpdpbusd     zmm%[q1_b], zmm11, zmm15
%endmacro

; Q4K1V_RED s: zmm0..3 (sub-blocks 4h..4h+3, four partial dwords per row)
; -> dword i of lane r = T_4h+i of row r, exact; F += float(T) * S (zmm s)
%macro Q4K1V_RED 1
    vpunpckldq   zmm4, zmm0, zmm1
    vpunpckhdq   zmm5, zmm0, zmm1
    vpaddd       zmm4, zmm4, zmm5
    vpunpckldq   zmm5, zmm2, zmm3
    vpunpckhdq   zmm6, zmm2, zmm3
    vpaddd       zmm5, zmm5, zmm6
    vpunpcklqdq  zmm6, zmm4, zmm5
    vpunpckhqdq  zmm7, zmm4, zmm5
    vpaddd       zmm6, zmm6, zmm7
    vcvtdq2ps    zmm6, zmm6
    vfmadd231ps  zmm20, zmm6, zmm%1             ; F[i] += float(T_4h+i) * S_4h+i
%endmacro

; Q4K1V_SC h, s, b, sh, mh: S_4h+i of the four rows into zmm s, and G[i] += M_4h+i *
; xsum_4h+i. In: zmm0 = the rows' headers, zmm2 = d, zmm3 = dmin, zmm4 = the
; high-bits dword, zmm b / sh / mh the byte selector and the sc / m shifts
; for h. Clobbers zmm5..9.
%macro Q4K1V_SC 5
    vpshufb      zmm5, zmm0, zmm%3   ; dword i: sc_lo | m_lo << 4 of j = 4h+i
    vpsrlvd      zmm6, zmm4, zmm%4   ; sc_hi of j at bits 0..1
    vpsrlvd      zmm7, zmm4, zmm%5   ; m_hi
    vpandd       zmm6, zmm6, zmm22
    vpandd       zmm7, zmm7, zmm22
    vpslld       zmm6, zmm6, 4
    vpslld       zmm7, zmm7, 4
    vpandd       zmm8, zmm5, zmm23              ; sc_lo
    vpsrld       zmm5, zmm5, 4                  ; m_lo
    vpord        zmm8, zmm8, zmm6               ; sc_j (0..63)
    vpord        zmm5, zmm5, zmm7               ; m_j  (0..63)
    vcvtdq2ps    zmm8, zmm8
    vcvtdq2ps    zmm5, zmm5
    vmulps       zmm8, zmm8, zmm2               ; fl(sc_j * d)
    vbroadcastf32x4 zmm9, [rbp + rdx + 16 * %1]
    vmulps       zmm%2, zmm8, zmm9              ; S_j = fl(fl(sc_j * d) * xs_j)
    vmulps       zmm5, zmm5, zmm3               ; M_j = fl(m_j * dmin)
    vbroadcastf32x4 zmm9, [r13 + rdx + 16 * %1]
    vfmadd231ps  zmm21, zmm5, zmm9              ; G[i] += M_j * xsum_j
%endmacro

; Q4K1V_LOOP amd: the row groups; amd = 1 off Intel (Q4K1V_LD, the
; prefetch), 0 on Intel: Sapphire Rapids keeps the code it was measured with
%macro Q4K1V_LOOP 1
align 16
%%grp:                                   ; rdi = row 0 of the four, r9 = rows left
    vpxord  zmm20, zmm20, zmm20         ; F, lane r = row r
    vpxord  zmm21, zmm21, zmm21         ; G
    mov     rax, rdi                    ; codes
    mov     rbx, [rsp + 8]
    add     rbx, rdi                    ; headers
    lea     r14, [rdi + r10*4]          ; the next four rows (prefetch)
    cmp     r9, 4
    jne     %%pfn
    mov     r14, rdi                    ; last four: not the rows past r1 (another thread's)
%%pfn:
    mov     rcx, r11                    ; activation codes
    xor     edx, edx                    ; xs / xsum offset: 0, 32, ...
    mov     r8, r15

align 16
%%sb:
    ; the next four rows' bytes in order, 4 * 144 per super-block: their
    ; codes and headers as one forward stream. Left to the hardware, the four
    ; row streams made Zen 4 decode 40% slower than the AVX2 body. Not Intel:
    ; non-temporal, the bytes being read once (Zen 4: level at 1 thread, 2 to
    ; 3% faster at 4; on Sapphire Rapids it made decode 30% slower).
%assign q1_p 0
%rep 9
%if %1
    prefetchnta [r14 + q1_p]
%else
    prefetcht0 [r14 + q1_p]
%endif
%assign q1_p q1_p + 64
%endrep
    add     r14, 576
%if %1
    vmovdqu      xmm0, [rbx]            ; the four rows' super-block headers
    vinserti128  ymm0, ymm0, [rbx + r10], 1
    vmovdqu      xmm1, [rbx + r10*2]
    vinserti128  ymm1, ymm1, [rbx + r12], 1
    vinserti64x4 zmm0, zmm0, ymm1, 1
%else
    vmovdqu      xmm0, [rbx]            ; the four rows' super-block headers
    vinserti32x4 zmm0, zmm0, [rbx + r10], 1
    vinserti32x4 zmm0, zmm0, [rbx + r10*2], 2
    vinserti32x4 zmm0, zmm0, [rbx + r12], 3
%endif
    vpermw       zmm1, zmm30, zmm0      ; words 0..15: d of lane k / 4; 16..31: dmin
    vcvtph2ps    zmm2, ymm1             ; d
    vextracti64x4 ymm1, zmm1, 1
    vcvtph2ps    zmm3, ymm1             ; dmin
    vpshufd      zmm4, zmm0, 0xFF       ; the high-bits dword
    Q4K1V_SC     0, 16, 29, 27, 25
    Q4K1V_SC     1, 17, 28, 26, 24

    Q4K1V_GRP    0, 0, %1
    Q4K1V_GRP    1, 2, %1
    Q4K1V_RED    16                     ; sub-blocks 0..3
    Q4K1V_GRP    2, 0, %1
    Q4K1V_GRP    3, 2, %1
    Q4K1V_RED    17                     ; sub-blocks 4..7

    add     rax, 128
    add     rbx, 16
    add     rcx, 256
    add     rdx, 32
    dec     r8
    jnz     %%sb

    vpermilps zmm0, zmm20, 0xB1         ; F1 F0 F3 F2
    vaddps  zmm0, zmm0, zmm20           ; F0+F1, ., F2+F3, .
    vpermilps zmm1, zmm0, 0x4E
    vaddps  zmm0, zmm0, zmm1            ; (F0+F1)+(F2+F3)
    vpermilps zmm2, zmm21, 0xB1
    vaddps  zmm2, zmm2, zmm21
    vpermilps zmm1, zmm2, 0x4E
    vaddps  zmm2, zmm2, zmm1            ; (G0+G1)+(G2+G3)
    vsubps  zmm0, zmm0, zmm2
    vpermps zmm0, zmm19, zmm0           ; dword 0 of each lane
    vmovups [rsi], xmm0
    add     rsi, 16
    lea     rdi, [rdi + r10*4]
    sub     r9, 4
    jnz     %%grp
%endmacro

align 16
q4k1v_body:
    mov     rax, r9
    sub     rax, r8
    cmp     rax, 4
    jb      q4k_range_a5                ; fewer than 4 rows: the AVX2 body
    push    rdi
    push    rdx
    push    rcx
    push    r9
    mov     r10, rcx
    shr     r10, 4
    mov     r14, rcx
    shr     r14, 1                      ; K/2: the headers' offset in a row
    add     r10, r14                    ; row stride K/2 + K/16
    push    r14
    lea     r12, [r10 + r10*2]          ; 3 strides
    shr     rcx, 8
    mov     r15, rcx                    ; super-blocks per row
    and     rax, -4
    mov     r9, rax                     ; rows taken here, a multiple of 4
    lea     rsi, [rdx + r8*4]           ; out
    mov     rax, r8
    imul    rax, r10
    add     rdi, rax                    ; row r0
    add     r8, r9                      ; the AVX2 body's first row
    push    r8
    vpbroadcastb zmm31, [rel q4_mask0f]
    vmovdqu16 zmm30, [rel q4k1v_widx]
    vbroadcasti32x4 zmm29, [rel q4k1v_b0]
    vbroadcasti32x4 zmm28, [rel q4k1v_b1]
    vbroadcasti32x4 zmm27, [rel q4k1v_s0]
    vbroadcasti32x4 zmm26, [rel q4k1v_s1]
    vbroadcasti32x4 zmm25, [rel q4k1v_m0]
    vbroadcasti32x4 zmm24, [rel q4k1v_m1]
    vpbroadcastd zmm23, [rel q4kf_dw15]
    vpbroadcastd zmm22, [rel q4k_dw3]
    vmovdqu32 zmm19, [rel q4k1v_pick]

    cmp     dword [rel g_cpu_intel], 0
    jne     .intel
    Q4K1V_LOOP 1
    jmp     .rows_done
.intel:
    Q4K1V_LOOP 0
.rows_done:

    pop     r8
    pop     r14
    pop     r9
    pop     rcx
    pop     rdx
    pop     rdi
    vzeroupper
    jmp     q4k_range_a5

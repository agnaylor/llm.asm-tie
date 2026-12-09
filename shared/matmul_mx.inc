; ============================================================================
; matmul_mx.inc -- MXFP4 weights (GGUF type 39, gpt-oss's experts), included
; by matmul.asm. Weight type 5 (matmul_set_wq4; g_wq4 = 5).
;
; Row layout (gguf.asm gg_e_mx: the file's blocks, codes and scale bytes
; apart), K values per row, K % 32 == 0:
;   [K/32 blocks of 16 code bytes][K/32 E8M0 scale bytes], stride K/2 + K/32.
;   Block b's byte j holds weight 32b+j in its low nibble and 32b+16+j in its
;   high nibble (the GGUF block's order). w = v(code) * d, with v the doubled
;   E2M1 values {0, 1, 2, 3, 4, 6, 8, 12, -0, -1, .., -12} and d = 2^(e - 128)
;   for the scale byte e (llama.cpp's GGML_E8M0_TO_FP32_HALF: the float32
;   with bits (e - 1) << 23, or 0x00200000 << e for e < 2), exact in float32
;   for every e.
;
; Arithmetic: A5 (docs/VERIFICATION.md), as the Q4_0 rows: per block the
; exact int total T_b = sum v(code) * xq; per 128-weight group F.lane[b % 4]
; += float(T_b) * fl(d_b * xs_b) (fused), tail blocks into t (fused, in
; order); row = ((F0 + F1) + (F2 + F3)) + t. One kernel for every mode, the
; bytes of aarch64/mx.inc.
;
;   mxf4_range       (rdi W, rdx out, rcx K, r8 r0, r9 r1) on q8_xq / q8_xs
;                    (mxf4_vrange on AVX-512 VNNI)
;   mxf4_batch_range the same rows for each token b < q8b_n of the batch
;                    slots, out + b * q8b_out_stride (mxf4_tile_range: a
;                    tile of rows decoded once for every token)
; ============================================================================

%define MXB_MAXK 8192                  ; mxf4_tile_range / mxf4_vrange: buffers on the stack
%define MXV_PF   6144                  ; 1-token rows: prefetch distance in the row stream (bytes)

; MXA5_PAIR codes, lanesA, lanesB, act: two blocks (32 code bytes in ymm
; codes, lane 0 the first block's) against the activations at r11 + act
; (64 int8) -> 8 int32 lanes per block, exact. ymm13 = the value table in
; both lanes, ymm14 = 0x0F bytes, ymm15 = 1 words. Clobbers ymm4, ymm5,
; ymm8, ymm9.
%macro MXA5_PAIR 4
    vpsrlw     ymm8, %1, 4
    vpand      ymm9, %1, ymm14          ; low nibbles: weights +0 .. +15 of each block
    vpand      ymm8, ymm8, ymm14        ; high: +16 .. +31
    vperm2i128 ymm4, ymm9, ymm8, 0x20   ; the first block's 32 codes in order
    vperm2i128 ymm5, ymm9, ymm8, 0x31   ; the second's
    vpshufb    ymm4, ymm13, ymm4        ; their values, int8 in [-12, 12]
    vpshufb    ymm5, ymm13, ymm5
    vmovdqu    ymm8, [r11 + %4]
    vmovdqu    ymm9, [r11 + %4 + 32]
    vpsignb    ymm4, ymm4, ymm8
    vpsignb    ymm5, ymm5, ymm9
    vpabsb     ymm8, ymm8
    vpabsb     ymm9, ymm9
    vpmaddubsw %2, ymm8, ymm4
    vpmaddubsw %3, ymm9, ymm5
    vpmaddwd   %2, %2, ymm15
    vpmaddwd   %3, %3, ymm15
%endmacro

; mxf4_row: one row. rax = its codes, rcx = K / 2 (its scale bytes at rax +
; rcx), r13 = K & ~127, r15 = K, r11 / rbp = the activations' codes /
; scales -> xmm0 = the row's result. Needs ymm13-15 as MXA5_PAIR. Clobbers
; rbx, rdi, r8-r10, r12, ymm0-ymm11.
mxf4_row:
    lea     r8, [rax + rcx]             ; scale bytes
    vxorps  xmm10, xmm10, xmm10         ; F0..F3
    vxorps  xmm11, xmm11, xmm11         ; t
    xor     ebx, ebx                    ; activation offset
    xor     r9d, r9d                    ; block
    xor     r10d, r10d                  ; code offset
    test    r13, r13
    jz      .tail
align 16
.blk4:
    prefetcht0 [rax + r10 + MXV_PF]     ; the stream of rows ahead
    vmovdqu ymm6, [rax + r10]           ; blocks b, b + 1
    vmovdqu ymm7, [rax + r10 + 32]      ; b + 2, b + 3
    MXA5_PAIR ymm6, ymm0, ymm1, rbx
    MXA5_PAIR ymm7, ymm2, ymm3, rbx + 64
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vphaddd ymm0, ymm0, ymm2
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1            ; [T0 T1 T2 T3]
    vcvtdq2ps xmm0, xmm0
    vpmovzxbd xmm2, [r8 + r9]           ; 4 scale bytes e
    vpslld  xmm3, xmm2, 23
    vpsubd  xmm3, xmm3, [rel mx_c800000] ; (e - 1) << 23
    vmovdqa xmm4, [rel mx_c200000]
    vpsllvd xmm4, xmm4, xmm2            ; 0x00200000 << e
    vpcmpgtd xmm5, xmm2, [rel mx_c1]    ; e >= 2
    vblendvps xmm2, xmm4, xmm3, xmm5    ; d
    vmulps  xmm2, xmm2, [rbp + r9*4]    ; d * xs
    vfmadd231ps xmm10, xmm0, xmm2
    add     rbx, 128
    add     r9, 4
    add     r10, 64
    cmp     rbx, r13
    jb      .blk4
.tail:                                  ; up to three blocks into t, in order
    cmp     rbx, r15
    jae     .red
    vmovdqu xmm6, [rax + r10]
    vpsrlw  xmm8, xmm6, 4
    vpand   xmm9, xmm6, xmm14
    vpand   xmm8, xmm8, xmm14
    vinserti128 ymm4, ymm9, xmm8, 1
    vpshufb ymm4, ymm13, ymm4
    vmovdqu ymm8, [r11 + rbx]
    vpsignb ymm4, ymm4, ymm8
    vpabsb  ymm8, ymm8
    vpmaddubsw ymm0, ymm8, ymm4
    vpmaddwd ymm0, ymm0, ymm15
    vextracti128 xmm8, ymm0, 1
    vpaddd  xmm8, xmm8, xmm0
    vpshufd xmm9, xmm8, 0x4E
    vpaddd  xmm8, xmm8, xmm9
    vpshufd xmm9, xmm8, 0xB1
    vpaddd  xmm8, xmm8, xmm9
    vcvtdq2ps xmm8, xmm8                ; T
    movzx   r12d, byte [r8 + r9]        ; e
    mov     edi, r12d
    shl     edi, 23
    sub     edi, 0x800000               ; (e - 1) << 23
    cmp     r12d, 2
    jae     .d
    mov     edi, 0x200000               ; e 0: 2^-128, e 1: 2^-127
    test    r12d, r12d
    jz      .d
    mov     edi, 0x400000
.d:
    vmovd   xmm9, edi
    vmulss  xmm9, xmm9, [rbp + r9*4]
    vfmadd231ss xmm11, xmm8, xmm9
    add     rbx, 32
    inc     r9
    add     r10, 16
    jmp     .tail
.red:
    vhaddps xmm0, xmm10, xmm10          ; F0+F1, F2+F3
    vhaddps xmm0, xmm0, xmm0            ; (F0+F1)+(F2+F3)
    vaddss  xmm0, xmm0, xmm11           ; + t
    ret


; the kernels' setup: ymm13-15, rcx = K / 2, r13 = K & ~127, r15 = K, r14 =
; the row stride, rax = row r0 (rdi = W, r8 = r0)
%macro MX_SETUP 0
    vbroadcasti128 ymm13, [rel mx_kv]
    vpbroadcastb ymm14, [rel q4_mask0f]
    vpbroadcastw ymm15, [rel q8_one16]
    mov     r15, rcx
    mov     r13, rcx
    and     r13, -128
    mov     r14, rcx
    shr     r14, 5
    shr     rcx, 1
    add     r14, rcx                    ; K / 2 + K / 32
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
%endmacro

; ----------------------------------------------------------------------------
; void mxf4_range(const void *W, (unused), float *out, uint64 K, uint64 r0,
;                 uint64 r1): rows [r0, r1) on q8_xq / q8_xs. Per-row results
; do not depend on the partition.
; ----------------------------------------------------------------------------
mxf4_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     rsi, r9
    sub     rsi, r8                     ; rows left
    jle     .exit
    lea     rdx, [rdx + r8*4]
    MX_SETUP
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
.go:
    mov     [rsp], rdx
    mov     [rsp + 8], rsi
%if Q8V
    cmp     dword [rel g_q8vnni], 0
    je      .row
    cmp     r15, MXB_MAXK
    jbe     mxf4_vrange
%endif
.row:
    prefetcht0 [rax + r14]              ; the next row's first lines
    prefetcht0 [rax + r14 + 64]
    mov     [rsp + 16], rax
    call    mxf4_row
    mov     rdx, [rsp]
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     [rsp], rdx
    mov     rax, [rsp + 16]
    add     rax, r14
    dec     qword [rsp + 8]
    jnz     .row
.exit:
    vzeroupper
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void mxf4_range_xp(const void *W, uint64 slot, float *out, uint64 K,
;                    uint64 r0, uint64 r1): mxf4_range on batch slot rsi's
; activations (q8b_xq / q8b_xs: gptoss.inc's experts, each on its own h).
; ----------------------------------------------------------------------------
global mxf4_range_xp
mxf4_range_xp:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    imul    rbp, rsi, Q8B_XS_STRIDE
    imul    r11, rsi, Q8B_XQ_STRIDE
    lea     rax, [rel q8b_xq]
    add     r11, rax
    lea     rax, [rel q8b_xs]
    add     rbp, rax
    mov     rsi, r9
    sub     rsi, r8
    jle     mxf4_range.exit
    lea     rdx, [rdx + r8*4]
    MX_SETUP
    jmp     mxf4_range.go

; ----------------------------------------------------------------------------
; void mxf4_batch_range(const void *W, (unused), float *out, uint64 K,
;                       uint64 r0, uint64 r1): rows [r0, r1) for each token
; b < q8b_n (q8b_xq / q8b_xs slot b), out + b * q8b_out_stride + r * 4; each
; the bytes of mxf4_range on that token alone.
; ----------------------------------------------------------------------------
mxf4_batch_range:
    cmp     rcx, MXB_MAXK
    jbe     mxf4_tile_range
mxf4_batch_wide:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     rsi, r9
    sub     rsi, r8
    jle     .exit
    lea     rdx, [rdx + r8*4]
    MX_SETUP
    mov     [rsp], rdx                  ; out of the row, token 0
    mov     [rsp + 8], rsi
.row:
    mov     [rsp + 16], rax
    mov     qword [rsp + 24], 0         ; token
.tok:
    mov     r11, [rsp + 24]
    imul    rbp, r11, Q8B_XS_STRIDE
    imul    r11, r11, Q8B_XQ_STRIDE
    lea     rdi, [rel q8b_xq]
    add     r11, rdi
    lea     rdi, [rel q8b_xs]
    add     rbp, rdi
    mov     rax, [rsp + 16]
    call    mxf4_row
    mov     rdx, [rsp + 24]
    imul    rdx, [rel q8b_out_stride]
    add     rdx, [rsp]
    vmovss  [rdx], xmm0
    inc     qword [rsp + 24]
    mov     rdx, [rsp + 24]
    cmp     rdx, [rel q8b_n]
    jb      .tok
    add     qword [rsp], 4
    mov     rax, [rsp + 16]
    add     rax, r14
    dec     qword [rsp + 8]
    jnz     .row
.exit:
    vzeroupper
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; mxf4_tile_range: mxf4_batch_range for K <= MXB_MAXK. Tiles of MXT_ROWS rows:
; each row is decoded once into a buffer on the stack (mx_dec: K int8 values
; in order, then K/32 float32 d, then K/32 int32 128 * sum of the block's
; values), then every token runs mx_dot on each row of the tile. mx_dot takes
; the token's codes as u = x + 128 (x ^ 0x80, a byte in [1, 255]): the block's
; lanes sum (x + 128) * v exactly (vpmaddubsw pairs are at most 2 * 255 * 12,
; or vpdpbusd on AVX-512 VNNI), and T_b = that - 128 * sum(v), the exact
; integer total. Then the float steps of mxf4_row, in its order: the bytes of
; mxf4_range on each token alone.
; Frame (rbp): +0 out of the tile's first row, token 0; +8 rows left; +16 the
; tile's first row; +24 rows in the tile; +32 token; +40 decoded row bytes;
; +48 row in the tile; +56 the caller's rsp; +64 K / 8; +72 mx_dot entry.
; The tile buffer from rbp + 128.
; ----------------------------------------------------------------------------
%define MXT_ROWS 8
mxf4_tile_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rsi, r9
    sub     rsi, r8
    jle     .ret
    lea     rdx, [rdx + r8*4]
    MX_SETUP
    vbroadcasti128 ymm13, [rel mx_kv]
    vpbroadcastb ymm12, [rel mx_c80]
    vpbroadcastb ymm9, [rel mx_c01]
    mov     r10, r15
    shr     r10, 2
    add     r10, r15
    add     r10, 63
    and     r10, -64                    ; decoded row bytes
    mov     r11, rsp
    mov     r12, r10
    shl     r12, 3                      ; MXT_ROWS rows
    sub     rsp, r12
    sub     rsp, 128
    and     rsp, -64
    mov     rbp, rsp
    mov     [rbp + 56], r11
    mov     [rbp + 40], r10
    mov     [rbp], rdx
    mov     [rbp + 8], rsi
    mov     [rbp + 16], rax
    mov     r10, r15
    shr     r10, 3
    mov     [rbp + 64], r10
    lea     r10, [rel mx_dot2]
%if Q8V
    cmp     dword [rel g_q8vnni], 0
    je      .fn
    lea     r10, [rel mx_dotv]
.fn:
%endif
    mov     [rbp + 72], r10
.tile:
    mov     rsi, [rbp + 8]
    mov     r10, MXT_ROWS
    cmp     rsi, r10
    cmovb   r10, rsi
    mov     [rbp + 24], r10
    xor     esi, esi
.dec:                                   ; decode the tile's rows
    mov     [rbp + 48], rsi
    mov     rax, rsi
    imul    rax, r14
    add     rax, [rbp + 16]
    mov     rdi, rsi
    imul    rdi, [rbp + 40]
    lea     rdi, [rbp + 128 + rdi]
    call    mx_dec
    mov     rsi, [rbp + 48]
    inc     rsi
    cmp     rsi, [rbp + 24]
    jb      .dec
    mov     qword [rbp + 32], 0
.tok:
    mov     r11, [rbp + 32]
    imul    r12, r11, Q8B_XS_STRIDE
    imul    r11, r11, Q8B_XQ_STRIDE
    lea     rdi, [rel q8b_xq]
    add     r11, rdi
    lea     rdi, [rel q8b_xs]
    add     r12, rdi
    mov     qword [rbp + 48], 0
.trow:
    mov     rsi, [rbp + 48]
    imul    rsi, [rbp + 40]
    lea     rsi, [rbp + 128 + rsi]
    lea     r8, [rsi + r15]             ; the row's d
    mov     r10, r8
    add     r10, [rbp + 64]             ; its 128 * sums
    call    [rbp + 72]
    mov     rdx, [rbp + 32]
    imul    rdx, [rel q8b_out_stride]
    add     rdx, [rbp]
    mov     rsi, [rbp + 48]
    vmovss  [rdx + rsi*4], xmm0
    inc     rsi
    mov     [rbp + 48], rsi
    cmp     rsi, [rbp + 24]
    jb      .trow
    mov     rdx, [rbp + 32]
    inc     rdx
    mov     [rbp + 32], rdx
    cmp     rdx, [rel q8b_n]
    jb      .tok
    mov     r10, [rbp + 24]
    lea     rdx, [r10*4]
    add     [rbp], rdx
    mov     rax, r10
    imul    rax, r14
    add     [rbp + 16], rax
    sub     [rbp + 8], r10
    jnz     .tile
    mov     rsp, [rbp + 56]
.ret:
    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; mx_dec: the row at rax into rdi (mxf4_tile_range's layout). rcx = K / 2,
; r13 = K & ~127, r15 = K, ymm13 = the value table, ymm14 = 0x0F bytes,
; ymm15 = 1 words, ymm9 = 1 bytes. Clobbers rbx, rdx, r8-r12, ymm0-ymm7.
mx_dec:
    lea     r8, [rax + rcx]             ; scale bytes
    lea     r10, [rdi + r15]            ; d
    mov     rdx, r15
    shr     rdx, 3
    add     rdx, r10                    ; 128 * sums
    xor     ebx, ebx
    xor     r9d, r9d
    xor     r11d, r11d
    test    r13, r13
    jz      .tail
.g:
%assign j 0
%rep 4
    vmovdqu xmm6, [rax + r11 + 16*j]
    vpsrlw  xmm7, xmm6, 4
    vpand   xmm6, xmm6, xmm14
    vpand   xmm7, xmm7, xmm14
    vinserti128 ymm6, ymm6, xmm7, 1
    vpshufb ymm6, ymm13, ymm6           ; the block's 32 values in order
    vmovdqu [rdi + rbx + 32*j], ymm6
    vpmaddubsw ymm %+ j, ymm9, ymm6
    vpmaddwd ymm %+ j, ymm %+ j, ymm15
%assign j j+1
%endrep
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vphaddd ymm0, ymm0, ymm2
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpslld  xmm0, xmm0, 7
    vmovdqu [rdx + r9*4], xmm0
    vpmovzxbd xmm2, [r8 + r9]
    vpslld  xmm3, xmm2, 23
    vpsubd  xmm3, xmm3, [rel mx_c800000]
    vmovdqa xmm4, [rel mx_c200000]
    vpsllvd xmm4, xmm4, xmm2
    vpcmpgtd xmm5, xmm2, [rel mx_c1]
    vblendvps xmm2, xmm4, xmm3, xmm5    ; d, as mxf4_row
    vmovdqu [r10 + r9*4], xmm2
    add     rbx, 128
    add     r9, 4
    add     r11, 64
    cmp     rbx, r13
    jb      .g
.tail:
    cmp     rbx, r15
    jae     .done
    vmovdqu xmm6, [rax + r11]
    vpsrlw  xmm7, xmm6, 4
    vpand   xmm6, xmm6, xmm14
    vpand   xmm7, xmm7, xmm14
    vinserti128 ymm6, ymm6, xmm7, 1
    vpshufb ymm6, ymm13, ymm6
    vmovdqu [rdi + rbx], ymm6
    vpmaddubsw ymm0, ymm9, ymm6
    vpmaddwd ymm0, ymm0, ymm15
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xB1
    vpaddd  xmm0, xmm0, xmm1
    vpslld  xmm0, xmm0, 7
    vmovd   [rdx + r9*4], xmm0
    movzx   r12d, byte [r8 + r9]
    mov     esi, r12d
    shl     esi, 23
    sub     esi, 0x800000
    cmp     r12d, 2
    jae     .d
    mov     esi, 0x200000
    test    r12d, r12d
    jz      .d
    mov     esi, 0x400000
.d:
    mov     [r10 + r9*4], esi
    add     rbx, 32
    inc     r9
    add     r11, 16
    jmp     .tail
.done:
    ret

; mx_dot2 / mx_dotv: one decoded row (rsi; r10 its 128 * sums, d at
; r8) against one token (r11 codes, r12 scales) -> xmm0, the bytes of
; mxf4_row. r13 = K & ~127, r15 = K, ymm12 = 0x80 bytes, ymm15 = 1 words.
; Clobbers rbx, r9, ymm0-ymm5, ymm10, ymm11. mx_dot2: AVX2; mx_dotv: AVX-512
; VNNI (vpdpbusd, EVEX).
%macro MX_DOT 1
    vxorps  xmm10, xmm10, xmm10         ; F0..F3
    vxorps  xmm11, xmm11, xmm11         ; t
    xor     ebx, ebx
    xor     r9d, r9d
    test    r13, r13
    jz      %%tail
%%g:
%assign j 0
%rep 4
    vpxor   ymm4, ymm12, [r11 + rbx + 32*j]     ; x + 128
%if %1
    vpxor   ymm %+ j, ymm %+ j, ymm %+ j
    vpdpbusd ymm %+ j, ymm4, [rsi + rbx + 32*j]
%else
    vpmaddubsw ymm %+ j, ymm4, [rsi + rbx + 32*j]
    vpmaddwd ymm %+ j, ymm %+ j, ymm15
%endif
%assign j j+1
%endrep
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vphaddd ymm0, ymm0, ymm2
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpsubd  xmm0, xmm0, [r10 + r9*4]    ; [T0 T1 T2 T3]
    vcvtdq2ps xmm0, xmm0
    vmovups xmm2, [r8 + r9*4]         ; d
    vmulps  xmm2, xmm2, [r12 + r9*4]    ; d * xs
    vfmadd231ps xmm10, xmm0, xmm2
    add     rbx, 128
    add     r9, 4
    cmp     rbx, r13
    jb      %%g
%%tail:
    cmp     rbx, r15
    jae     %%red
    vpxor   ymm4, ymm12, [r11 + rbx]
%if %1
    vpxor   ymm0, ymm0, ymm0
    vpdpbusd ymm0, ymm4, [rsi + rbx]
%else
    vpmaddubsw ymm0, ymm4, [rsi + rbx]
    vpmaddwd ymm0, ymm0, ymm15
%endif
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xB1
    vpaddd  xmm0, xmm0, xmm1
    vmovd   xmm1, [r10 + r9*4]
    vpsubd  xmm0, xmm0, xmm1
    vcvtdq2ps xmm0, xmm0                ; T
    vmovss  xmm2, [r8 + r9*4]
    vmulss  xmm2, xmm2, [r12 + r9*4]
    vfmadd231ss xmm11, xmm0, xmm2
    add     rbx, 32
    inc     r9
    jmp     %%tail
%%red:
    vhaddps xmm0, xmm10, xmm10
    vhaddps xmm0, xmm0, xmm0
    vaddss  xmm0, xmm0, xmm11
    ret
%endmacro

mx_dot2:
    MX_DOT 0
%if Q8V
mx_dotv:
    MX_DOT 1

; ----------------------------------------------------------------------------
; mxf4_vrange (AVX-512 VNNI, K <= MXB_MAXK): mxf4_range's rows from its .go
; (rax row r0, [rsp] out, [rsp + 8] rows, r11 / rbp the activations). The
; token's codes are copied once, in each 128-weight group, as the low-nibble
; halves of its four blocks then the high-nibble halves (so a group's 64 code
; bytes need no lane moves), with 12 * the sum of each block's codes; each
; row then takes (v + 12) as u8 against x (vpdpbusd, zmm), T_b = that - 12 *
; sum(x), the exact integer total, and the float steps of mxf4_row in its
; order: its bytes.
; ----------------------------------------------------------------------------
mxf4_vrange:
    mov     r12, rsp
    mov     r8, r15
    shr     r8, 3
    add     r8, r15
    add     r8, 64 + 63
    sub     rsp, r8
    and     rsp, -64
    mov     r8, [r12]
    mov     [rsp], r8                   ; out
    mov     r8, [r12 + 8]
    mov     [rsp + 8], r8               ; rows left
    mov     [rsp + 24], r12
    lea     rsi, [rsp + 64]             ; the copied codes
    lea     rdi, [rsi + r15]            ; 12 * sums
    vbroadcasti32x4 zmm13, [rel mx_kv12]
    vpbroadcastb zmm14, [rel q4_mask0f]
    vmovdqu32 zmm12, [rel mx_pidx]
    vpbroadcastb ymm9, [rel mx_c01]
    xor     r8d, r8d
    xor     r9d, r9d
    test    r13, r13
    jz      .pt
.pg:
%assign j 0
%rep 4
    vmovdqu xmm4, [r11 + r8 + 32*j]
    vmovdqu [rsi + r8 + 16*j], xmm4
    vmovdqu xmm4, [r11 + r8 + 32*j + 16]
    vmovdqu [rsi + r8 + 64 + 16*j], xmm4
    vpmaddubsw ymm %+ j, ymm9, [r11 + r8 + 32*j]
    vpmaddwd ymm %+ j, ymm %+ j, ymm15
%assign j j+1
%endrep
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vphaddd ymm0, ymm0, ymm2
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpmulld xmm0, xmm0, [rel mx_c12]
    vmovdqu [rdi + r9*4], xmm0
    add     r8, 128
    add     r9, 4
    cmp     r8, r13
    jb      .pg
.pt:
    cmp     r8, r15
    jae     .rows
    vpmaddubsw ymm0, ymm9, [r11 + r8]
    vpmaddwd ymm0, ymm0, ymm15
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xB1
    vpaddd  xmm0, xmm0, xmm1
    vpmulld xmm0, xmm0, [rel mx_c12]
    vmovd   [rdi + r9*4], xmm0
    add     r8, 32
    inc     r9
    jmp     .pt
.rows:
    prefetcht0 [rax + r14]
    prefetcht0 [rax + r14 + 64]
    mov     [rsp + 16], rax
    call    mxv_row
    mov     rdx, [rsp]
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     [rsp], rdx
    mov     rax, [rsp + 16]
    add     rax, r14
    dec     qword [rsp + 8]
    jnz     .rows
    mov     rsp, [rsp + 24]
    jmp     mxf4_range.exit

; mxv_row: one row (rax; rcx = K / 2, r13, r15 as mxf4_row) against the
; copied codes (rsi), their 12 * sums (rdi), r11 / rbp the codes / scales ->
; xmm0. zmm12 = mx_pidx, zmm13 = mx_kv12 in every lane, zmm14 = 0x0F bytes.
; Clobbers rbx, r8-r10, r12, zmm0-zmm7, xmm10, xmm11.
mxv_row:
    lea     r8, [rax + rcx]             ; scale bytes
    vxorps  xmm10, xmm10, xmm10
    vxorps  xmm11, xmm11, xmm11
    xor     ebx, ebx
    xor     r9d, r9d
    xor     r10d, r10d
    test    r13, r13
    jz      .tail
.g:
    prefetcht0 [rax + r10 + MXV_PF]     ; the stream of rows ahead
    vmovdqu64 zmm6, [rax + r10]         ; blocks b .. b + 3, one a lane
    vpsrlw  zmm7, zmm6, 4
    vpandq  zmm6, zmm6, zmm14
    vpandq  zmm7, zmm7, zmm14
    vpshufb zmm6, zmm13, zmm6           ; v + 12 of weights +0 .. +15
    vpshufb zmm7, zmm13, zmm7           ; of +16 .. +31
    vpxor   xmm0, xmm0, xmm0
    vpdpbusd zmm0, zmm6, [rsi + rbx]
    vpdpbusd zmm0, zmm7, [rsi + rbx + 64]
    vpshufd zmm1, zmm0, 0x4E
    vpaddd  zmm0, zmm0, zmm1
    vpshufd zmm1, zmm0, 0xB1
    vpaddd  zmm0, zmm0, zmm1
    vpermd  zmm0, zmm12, zmm0
    vpsubd  xmm0, xmm0, [rdi + r9*4]    ; [T0 T1 T2 T3]
    vcvtdq2ps xmm0, xmm0
    vpmovzxbd xmm2, [r8 + r9]
    vpslld  xmm3, xmm2, 23
    vpsubd  xmm3, xmm3, [rel mx_c800000]
    vmovdqa xmm4, [rel mx_c200000]
    vpsllvd xmm4, xmm4, xmm2
    vpcmpgtd xmm5, xmm2, [rel mx_c1]
    vblendvps xmm2, xmm4, xmm3, xmm5    ; d
    vmulps  xmm2, xmm2, [rbp + r9*4]    ; d * xs
    vfmadd231ps xmm10, xmm0, xmm2
    add     rbx, 128
    add     r9, 4
    add     r10, 64
    cmp     rbx, r13
    jb      .g
.tail:
    cmp     rbx, r15
    jae     .red
    vmovdqu xmm6, [rax + r10]
    vpsrlw  xmm7, xmm6, 4
    vpand   xmm6, xmm6, xmm14
    vpand   xmm7, xmm7, xmm14
    vinserti128 ymm6, ymm6, xmm7, 1
    vpshufb ymm6, ymm13, ymm6
    vpxor   xmm0, xmm0, xmm0
    vpdpbusd ymm0, ymm6, [r11 + rbx]
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xB1
    vpaddd  xmm0, xmm0, xmm1
    vmovd   xmm1, [rdi + r9*4]
    vpsubd  xmm0, xmm0, xmm1
    vcvtdq2ps xmm0, xmm0                ; T
    movzx   r12d, byte [r8 + r9]
    mov     edx, r12d
    shl     edx, 23
    sub     edx, 0x800000
    cmp     r12d, 2
    jae     .d
    mov     edx, 0x200000
    test    r12d, r12d
    jz      .d
    mov     edx, 0x400000
.d:
    vmovd   xmm2, edx
    vmulss  xmm2, xmm2, [rbp + r9*4]
    vfmadd231ss xmm11, xmm0, xmm2
    add     rbx, 32
    inc     r9
    add     r10, 16
    jmp     .tail
.red:
    vhaddps xmm0, xmm10, xmm10
    vhaddps xmm0, xmm0, xmm0
    vaddss  xmm0, xmm0, xmm11
    ret
%endif

section .rodata
align 16
mx_c80:     db 0x80
mx_c01:     db 1
align 16
mx_kv:      db 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
mx_c800000: times 4 dd 0x00800000
mx_c200000: times 4 dd 0x00200000
mx_c1:      times 4 dd 1
mx_c12:     times 4 dd 12
mx_kv12:    db 12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0
align 64
mx_pidx:    dd 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12
section .text

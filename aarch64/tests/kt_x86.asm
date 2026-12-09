; ============================================================================
; kt_x86.asm -- golden-vector kernel driver for the x86-64 originals.
; Static, zero libc. Reads a blob of test records from stdin, runs each one
; through the x86 kernel and writes each record's output region to stdout.
;
; Record layout (all little-endian, every record 64-byte aligned):
;   +0   u64 op          kernel selector (see jump table)
;   +8   u64 rec_len     total bytes of this record (multiple of 64)
;   +16  u64 out_off     offset (from record start) of the output region
;   +24  u64 out_len     bytes of output region written to stdout after the call
;   +32  u64 a[12]       per-op arguments: values, float bits, or offsets of
;                        arrays inside the record ("P" = pointer = rec + a[i])
; The A64 driver (kt_a64.s) implements the identical protocol.
; Exit codes: 0 ok, 2 bad op, 4 input too large.
; ============================================================================

bits 64
default rel

%include "constants.inc"

%define IN_MAX      (96 * 1024 * 1024)

%define R_OUTOFF    16
%define R_OUTLEN    24
%define A0          32
%define A1          40
%define A2          48
%define A3          56
%define A4          64
%define A5          72
%define A6          80
%define A7          88

extern sys_write_all, sys_exit_group, sys_openat_ro, sys_openat_wr, sys_close
extern sys_fstat, sys_mmap_file, sys_mmap_anon, sys_munmap, sys_clock_ns
extern str_len, str_eq, parse_u64, parse_f32, write_cstr, write_u64, write_f64_2dp
extern fast_expf_avx2, fast_expf_scalar, fast_sincos_f64, fast_sincosf
extern log_f64, exp_f64, init_rope_freqs, compute_rope_cs, rope_apply_avx2
extern rmsnorm_avx2, softmax_avx2, silu_mul_avx2, vec_add_avx2, argmax_f32
extern sample_top_p
extern sigmoid_mul_avx2, scale_f32_avx2, conv4_step_avx2, deltanet_head_avx2   ; math.asm, -DQWEN35
extern ssm_scan_head
extern matmul_set_fp16, quantize_x_q8_0, dequant_row_q8_0, matmul_q8_0_range
extern matmul_set_wq4, dequant_row_q4_0
extern dot_f32_avx2, saxpy_f32_avx2
; file-local in matmul.asm; made visible only in the test copy via objcopy
extern q8_xq, q8_xs, q8_xsum, g_fp16_scales

; P reg, field : reg = rec + [rec + field]
%macro P 2
    mov     %1, [r12 + %2]
    add     %1, r12
%endmacro
; OUTP reg : reg = rec + out_off
%macro OUTP 1
    mov     %1, [r12 + R_OUTOFF]
    add     %1, r12
%endmacro

section .text
global _start

_start:
    and     rsp, -16
    lea     rbx, [rel inbuf]
    xor     r13d, r13d                  ; total bytes read
.rd:
    xor     edi, edi
    lea     rsi, [rbx + r13]
    mov     rdx, IN_MAX
    sub     rdx, r13
    jz      L_too_big
    mov     eax, SYS_read
    syscall
    cmp     rax, -4
    je      .rd
    test    rax, rax
    jle     .rd_done
    add     r13, rax
    jmp     .rd
.rd_done:
    mov     r14, rbx
    lea     r15, [rbx + r13]
rec_loop:
    cmp     r14, r15
    jae     L_end
    mov     r12, r14
    mov     rax, [r12]
    cmp     rax, NOPS
    jae     L_bad
    lea     rcx, [rel jt]
    jmp     [rcx + rax*8]
L_after:
    mov     rdx, [r12 + R_OUTLEN]
    test    rdx, rdx
    jz      L_next
    mov     edi, 1
    OUTP    rsi
    call    sys_write_all
L_next:
    add     r14, [r12 + 8]
    jmp     rec_loop
L_end:
    xor     edi, edi
    call    sys_exit_group
L_bad:
    mov     edi, 2
    call    sys_exit_group
L_too_big:
    mov     edi, 4
    call    sys_exit_group

; ---------------------------------------------------------------- math ----
h_expf8:
    P       rax, A0
    vmovups ymm0, [rax]
    call    fast_expf_avx2
    OUTP    rax
    vmovups [rax], ymm0
    jmp     L_after
h_expf1:
    vmovss  xmm0, [r12 + A0]
    call    fast_expf_scalar
    OUTP    rax
    vmovss  [rax], xmm0
    jmp     L_after
h_sincos64:
    vmovsd  xmm0, [r12 + A0]
    call    fast_sincos_f64
    OUTP    rax
    vmovsd  [rax], xmm0
    vmovsd  [rax + 8], xmm1
    jmp     L_after
h_sincosf:
    vmovss  xmm0, [r12 + A0]
    call    fast_sincosf
    OUTP    rax
    vmovss  [rax], xmm0
    vmovss  [rax + 4], xmm1
    jmp     L_after
h_log64:
    vmovsd  xmm0, [r12 + A0]
    call    log_f64
    OUTP    rax
    vmovsd  [rax], xmm0
    jmp     L_after
h_exp64:
    vmovsd  xmm0, [r12 + A0]
    call    exp_f64
    OUTP    rax
    vmovsd  [rax], xmm0
    jmp     L_after
h_initrope:
    OUTP    rdi
    mov     rsi, [r12 + A0]
    vmovss  xmm0, [r12 + A1]
    call    init_rope_freqs
    jmp     L_after
h_ropecs:
    OUTP    rdi
    P       rsi, A3
    P       rdx, A0
    mov     rcx, [r12 + A1]
    mov     r8, [r12 + A2]
    call    compute_rope_cs
    jmp     L_after
h_ropeapply:
    OUTP    rdi
    P       rsi, A0
    P       rdx, A1
    mov     rcx, [r12 + A2]
    mov     r8, [r12 + A3]
    call    rope_apply_avx2
    jmp     L_after
h_rms:
    OUTP    rdi
    P       rsi, A0
    P       rdx, A1
    mov     rcx, [r12 + A2]
    vmovss  xmm0, [r12 + A3]
    call    rmsnorm_avx2
    jmp     L_after
h_softmax:
    OUTP    rdi
    mov     rsi, [r12 + A0]
    call    softmax_avx2
    jmp     L_after
h_silu:
    OUTP    rdi
    P       rsi, A0
    mov     rdx, [r12 + A1]
    call    silu_mul_avx2
    jmp     L_after
h_vecadd:
    OUTP    rdi
    P       rsi, A0
    mov     rdx, [r12 + A1]
    call    vec_add_avx2
    jmp     L_after
h_sigmul:
    OUTP    rdi
    P       rsi, A0
    mov     rdx, [r12 + A1]
    call    sigmoid_mul_avx2
    jmp     L_after
h_scalef:
    OUTP    rdi
    mov     rsi, [r12 + A0]
    vmovss  xmm0, [r12 + A1]
    call    scale_f32_avx2
    jmp     L_after
h_conv4:                                ; output: x [n], then the 3 history rows
    OUTP    rdi
    P       rsi, A0
    P       rdx, A1
    mov     rcx, [r12 + A2]
    call    conv4_step_avx2
    jmp     L_after
h_dnhead:                               ; output: S [128][128], o [128], delta scratch [128]
    OUTP    rdi
    P       rsi, A0
    P       rdx, A1
    P       rcx, A2
    lea     r8, [rdi + 65536]
    lea     r9, [rdi + 65536 + 512]
    vmovss  xmm0, [r12 + A3]
    vmovss  xmm1, [r12 + A4]
    call    deltanet_head_avx2
    jmp     L_after
h_ssmscan:                              ; output: S [N][P], then y [P]
    OUTP    rdi
    P       rsi, A0
    P       rdx, A1
    P       rcx, A2
    mov     r9, [r12 + A3]
    mov     r10, [r12 + A4]
    lea     r8, [r9*4]
    imul    r8, r10
    add     r8, rdi
    vmovss  xmm0, [r12 + A5]
    vmovss  xmm1, [r12 + A6]
    vmovss  xmm2, [r12 + A7]
    call    ssm_scan_head
    jmp     L_after
h_argmax:
    P       rdi, A0
    mov     rsi, [r12 + A1]
    call    argmax_f32
    OUTP    rcx
    mov     [rcx], rax
    jmp     L_after
h_sample:
    P       rdi, A0
    OUTP    rsi
    add     rsi, 16
    mov     rdx, [r12 + A1]
    vmovss  xmm0, [r12 + A2]
    vmovss  xmm1, [r12 + A3]
    OUTP    rcx
    add     rcx, 8
    call    sample_top_p
    OUTP    rcx
    mov     [rcx], rax
    jmp     L_after

; -------------------------------------------------------------- matmul ----
h_setfp16:
    mov     rdi, [r12 + A0]
    call    matmul_set_fp16
    mov     eax, [rel g_fp16_scales]
    OUTP    rcx
    mov     [rcx], eax
    jmp     L_after
h_quant:
    P       rdi, A0
    mov     rsi, [r12 + A1]
    call    quantize_x_q8_0
    OUTP    rdi
    lea     rsi, [rel q8_xq]
    mov     rcx, [r12 + A1]
    rep movsb
    lea     rsi, [rel q8_xs]
    mov     rcx, [r12 + A1]
    shr     rcx, 3                      ; (K/32)*4
    rep movsb
    jmp     L_after
h_dequant:
    mov     rdi, [r12 + A0]
    call    matmul_set_fp16
    P       rdi, A1
    OUTP    rsi
    mov     rdx, [r12 + A2]
    call    dequant_row_q8_0
    jmp     L_after
h_matmul:
    mov     rdi, [r12 + A0]
    call    matmul_set_fp16
    P       rdi, A2
    mov     rsi, [r12 + A3]
    call    quantize_x_q8_0
    P       rdi, A1
    P       rsi, A2
    OUTP    rdx
    mov     rcx, [r12 + A3]
    mov     r8, [r12 + A4]
    mov     r9, [r12 + A5]
    call    matmul_q8_0_range
    jmp     L_after
; op 22: quantize, output xq (K), xs (K/8 bytes), xsum (K/8 bytes)
h_quant4:
    P       rdi, A0
    mov     rsi, [r12 + A1]
    call    quantize_x_q8_0
    OUTP    rdi
    lea     rsi, [rel q8_xq]
    mov     rcx, [r12 + A1]
    rep movsb
    lea     rsi, [rel q8_xs]
    mov     rcx, [r12 + A1]
    shr     rcx, 3
    rep movsb
    lea     rsi, [rel q8_xsum]
    mov     rcx, [r12 + A1]
    shr     rcx, 3
    rep movsb
    jmp     L_after
; op 23: dequant_row_q4_0(row = P a0, out, K = a1)
h_dequant4:
    P       rdi, A0
    OUTP    rsi
    mov     rdx, [r12 + A1]
    call    dequant_row_q4_0
    jmp     L_after
; op 24: Q4 matmul: a0 = wtype (1 Q4_0, 2 Q4_K), a1 = W, a2 = x, a3 = K,
; a4 = r0, a5 = r1 (fp16 scales)
h_matmul4:
    mov     edi, 1
    call    matmul_set_fp16
    P       rdi, A2
    mov     rsi, [r12 + A3]
    call    quantize_x_q8_0
    mov     rdi, [r12 + A0]
    call    matmul_set_wq4
    P       rdi, A1
    P       rsi, A2
    OUTP    rdx
    mov     rcx, [r12 + A3]
    mov     r8, [r12 + A4]
    mov     r9, [r12 + A5]
    call    matmul_q8_0_range
    xor     edi, edi
    call    matmul_set_wq4
    jmp     L_after
h_dot:
    P       rdi, A0
    P       rsi, A1
    mov     rdx, [r12 + A2]
    call    dot_f32_avx2
    OUTP    rax
    vmovss  [rax], xmm0
    jmp     L_after
h_saxpy:
    OUTP    rdi
    P       rsi, A0
    mov     rdx, [r12 + A1]
    vmovss  xmm0, [r12 + A2]
    call    saxpy_f32_avx2
    jmp     L_after

; ------------------------------------------------------------ syscalls ----
h_strlen:
    P       rdi, A0
    call    str_len
    OUTP    rcx
    mov     [rcx], rax
    jmp     L_after
h_streq:
    P       rdi, A0
    P       rsi, A1
    call    str_eq
    OUTP    rcx
    mov     [rcx], rax
    jmp     L_after
h_parseu64:
    P       rdi, A0
    call    parse_u64
    OUTP    rcx
    mov     [rcx], rax
    jmp     L_after
h_parsef32:
    P       rdi, A0
    call    parse_f32
    OUTP    rax
    vmovss  [rax], xmm0
    jmp     L_after
h_writeu64:
    mov     edi, 1
    mov     rsi, [r12 + A0]
    call    write_u64
    jmp     L_after
h_writef64:
    mov     edi, 1
    vmovsd  xmm0, [r12 + A0]
    call    write_f64_2dp
    jmp     L_after
h_writecstr:
    mov     edi, 1
    P       rsi, A0
    call    write_cstr
    jmp     L_after
h_file:
    ; write file, read it back via fstat + mmap, anon mmap, clock
    P       rdi, A0                     ; path
    call    sys_openat_wr
    mov     rbx, rax
    mov     edi, ebx
    P       rsi, A1
    mov     rdx, [r12 + A2]
    call    sys_write_all
    mov     edi, ebx
    call    sys_close
    P       rdi, A0
    call    sys_openat_ro
    mov     rbx, rax
    mov     edi, ebx
    lea     rsi, [rel statbuf]
    call    sys_fstat
    mov     rax, [rel statbuf + STAT_ST_SIZE]
    mov     [rel tmpq], rax
    mov     edi, 1
    lea     rsi, [rel tmpq]
    mov     edx, 8
    call    sys_write_all
    mov     rdi, [rel tmpq]
    mov     esi, ebx
    call    sys_mmap_file
    mov     r13, rax
    mov     edi, 1
    mov     rsi, r13
    mov     rdx, [rel tmpq]
    call    sys_write_all
    mov     rdi, r13
    mov     rsi, [rel tmpq]
    call    sys_munmap
    mov     edi, ebx
    call    sys_close
    mov     edi, 65536
    call    sys_mmap_anon
    mov     r13, rax
    xor     eax, eax
    xor     ecx, ecx
.zlp:
    or      rax, [r13 + rcx]
    add     rcx, 8
    cmp     rcx, 65536
    jb      .zlp
    mov     [r13 + 4096], rax           ; touch it
    mov     [rel tmpq], rax
    mov     edi, 1
    lea     rsi, [rel tmpq]
    mov     edx, 8
    call    sys_write_all
    mov     rdi, r13
    mov     esi, 65536
    call    sys_munmap
    call    sys_clock_ns
    mov     rbx, rax
    call    sys_clock_ns
    xor     ecx, ecx
    test    rbx, rbx
    jz      .clk
    cmp     rax, rbx
    jb      .clk
    mov     ecx, 1
.clk:
    mov     [rel tmpq], rcx
    mov     edi, 1
    lea     rsi, [rel tmpq]
    mov     edx, 8
    call    sys_write_all
    jmp     L_after

section .rodata
align 8
jt:
    dq bad_ent, h_expf8, h_expf1, h_sincos64, h_sincosf, h_log64, h_exp64  ; 0-6
    dq h_initrope, h_ropecs, h_ropeapply, h_rms, h_softmax, h_silu          ; 7-12
    dq h_vecadd, h_argmax, h_sample, h_setfp16, h_quant, h_dequant          ; 13-18
    dq h_matmul, h_dot, h_saxpy                                             ; 19-21
    dq h_sigmul, h_scalef, h_conv4, h_dnhead                                ; 22-25
    dq h_quant4, h_dequant4, h_matmul4, h_ssmscan                           ; 26-29
    dq h_strlen, h_streq, h_parseu64, h_parsef32, h_writeu64, h_writef64    ; 30-35
    dq h_writecstr, h_file                                                  ; 36-37
NOPS equ ($ - jt) / 8

section .text
bad_ent:
    mov     edi, 2
    call    sys_exit_group

section .bss
alignb 64
inbuf:   resb IN_MAX
alignb 64
statbuf: resb 256
tmpq:    resq 1

; ============================================================================
; test_q8f.asm — Zero-libc test driver for the fast-mode Q8_0 kernels
; (shared/matmul_fast.inc). Driven by scripts/test_q8f.py.
;
; stdin : u64 M, u64 K, u64 n (tokens, 1..PREFILL_BATCH_MAX), u64 fp16 (1: v2
;         fp16 scales, 0: v1 fp32), u64 split (row where a 2nd call starts),
;         u64 mode (matmul_isa_init: 0 auto (AMX where there is), 2 VNNI),
;         u64 reps, n * K f32 x, M rows of Q8_0
; stdout: i64 matmul_isa_init(mode, fast = 1) (negative: no fast mode, end),
;         then n * M f32 each of: q8f_row1 per row and token (reference),
;         the batched kernel (matmul_q8_0_batch_range, two calls split at
;         split), the 1-token kernel (quantize_x_q8_0 + matmul_q8_0_range,
;         two calls) per token; reps > 0: u64 ns of the fast batched, the
;         exact batched, the fast 1-token and the exact 1-token kernel over all
;         M rows (fastest of reps; batched n tokens, 1-token token 0)
; Limits: K <= 16384, n * M <= 2^18, M * row stride <= 2^25.
; ============================================================================

bits 64
default rel

%include "constants.inc"

%define MAX_OUT  (1 << 18)
%define MAX_W    (1 << 25)
%define XQS      (PREFILL_MAX_K + 64)               ; = Q8B_XQ_STRIDE
%define XSS      ((PREFILL_MAX_K / 32) * 4 + 64)    ; = Q8B_XS_STRIDE

extern sys_write_all
extern sys_exit_group
extern sys_clock_ns
extern matmul_isa_init
extern matmul_set_fp16
extern quantize_x_q8_0
extern matmul_q8_0_range
extern matmul_q8_0_batch_range
extern q8v_quant
extern q8f_row1
extern q8b_n
extern q8b_out_stride
extern q8b_xq
extern q8b_xs
extern q8v_xc

section .text
global _start

read_all:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    test    r12, r12
    jz      .done
    xor     edi, edi
    mov     rsi, rbx
    mov     rdx, r12
    mov     eax, SYS_read
    syscall
    cmp     rax, -4
    je      .lp
    test    rax, rax
    jle     .done
    add     rbx, rax
    sub     r12, rax
    jmp     .lp
.done:
    pop     r12
    pop     rbx
    ret

; isa(fast=rdi): matmul_isa_init(mode, fast)
isa:
    mov     rsi, rdi
    mov     rdi, [rel hdr + 40]
    test    rsi, rsi
    jnz     .c
    xor     edi, edi                    ; exact: automatic VNNI kernels
.c:
    jmp     matmul_isa_init

quant_all:
    push    rbx
    xor     ebx, ebx
.lp:
    cmp     rbx, [rel hdr + 16]
    jae     .done
    mov     rdi, rbx
    imul    rdi, [rel hdr + 8]
    lea     rax, [rel xbuf]
    lea     rdi, [rax + rdi*4]
    mov     rsi, [rel hdr + 8]
    mov     rdx, rbx
    call    q8v_quant
    inc     rbx
    jmp     .lp
.done:
    pop     rbx
    ret

; batch(out=rdi, r0=rsi, r1=rdx)
batch:
    mov     rax, [rel hdr + 16]
    mov     [rel q8b_n], rax
    mov     rax, [rel hdr]
    shl     rax, 2
    mov     [rel q8b_out_stride], rax
    mov     r8, rsi
    mov     r9, rdx
    mov     rdx, rdi
    lea     rdi, [rel wbuf]
    xor     esi, esi
    mov     rcx, [rel hdr + 8]
    call    matmul_q8_0_batch_range
    mov     qword [rel q8b_n], 0
    ret

; one(out=rdi, token=rsi, r0=rdx, r1=rcx): quantize token, 1-token matmul
one:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     rdi, r12
    imul    rdi, [rel hdr + 8]
    lea     rax, [rel xbuf]
    lea     rdi, [rax + rdi*4]
    mov     rsi, [rel hdr + 8]
    call    quantize_x_q8_0
    lea     rdi, [rel wbuf]
    xor     esi, esi
    mov     rdx, r12
    imul    rdx, [rel hdr]
    lea     rdx, [rbx + rdx*4]
    mov     rcx, [rel hdr + 8]
    mov     r8, r13
    mov     r9, r14
    call    matmul_q8_0_range
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; bench_b / bench_1 -> rax fastest ns
bench_b:
    push    rbx
    push    r12
    push    r13
    mov     r12, -1
    mov     rbx, [rel hdr + 48]
.lp:
    test    rbx, rbx
    jz      .done
    call    sys_clock_ns
    mov     r13, rax
    lea     rdi, [rel outt]
    xor     esi, esi
    mov     rdx, [rel hdr]
    call    batch
    call    sys_clock_ns
    sub     rax, r13
    cmp     rax, r12
    cmovb   r12, rax
    dec     rbx
    jmp     .lp
.done:
    mov     rax, r12
    pop     r13
    pop     r12
    pop     rbx
    ret

bench_1:
    push    rbx
    push    r12
    push    r13
    lea     rdi, [rel xbuf]
    mov     rsi, [rel hdr + 8]
    call    quantize_x_q8_0
    mov     r12, -1
    mov     rbx, [rel hdr + 48]
.lp:
    test    rbx, rbx
    jz      .done
    call    sys_clock_ns
    mov     r13, rax
    lea     rdi, [rel wbuf]
    xor     esi, esi
    lea     rdx, [rel outt]
    mov     rcx, [rel hdr + 8]
    xor     r8d, r8d
    mov     r9, [rel hdr]
    call    matmul_q8_0_range
    call    sys_clock_ns
    sub     rax, r13
    cmp     rax, r12
    cmovb   r12, rax
    dec     rbx
    jmp     .lp
.done:
    mov     rax, r12
    pop     r13
    pop     r12
    pop     rbx
    ret

_start:
    and     rsp, -16
    lea     rdi, [rel hdr]
    mov     esi, 56
    call    read_all
    mov     r12, [rel hdr]              ; M
    mov     r13, [rel hdr + 8]          ; K
    lea     rdi, [rel xbuf]
    mov     rsi, r13
    imul    rsi, [rel hdr + 16]
    shl     rsi, 2
    call    read_all
    mov     rax, r13
    shr     rax, 3
    cmp     qword [rel hdr + 24], 0
    je      .rs
    shr     rax, 1
.rs:
    add     rax, r13
    mov     [rel rstride], rax
    imul    rax, r12
    mov     rsi, rax
    lea     rdi, [rel wbuf]
    call    read_all
    mov     rdi, [rel hdr + 24]
    call    matmul_set_fp16

    mov     edi, 1
    call    isa
    movsxd  rax, eax
    mov     [rel isar], rax
    test    rax, rax
    js      .write_isa

    call    quant_all
    ; reference: q8f_row1 per token and row
    xor     ebx, ebx                    ; token
.rt:
    cmp     rbx, [rel hdr + 16]
    jae     .rt_done
    xor     r14d, r14d                  ; row
.rr:
    cmp     r14, r12
    jae     .rt_next
    mov     rdi, r14
    imul    rdi, [rel rstride]
    lea     rax, [rel wbuf]
    add     rdi, rax
    mov     rsi, rbx
    imul    rsi, r12
    add     rsi, r14
    lea     rax, [rel outg]
    lea     rsi, [rax + rsi*4]
    mov     rdx, r13
    imul    rcx, rbx, XQS
    lea     rax, [rel q8b_xq]
    add     rcx, rax
    imul    r8, rbx, XSS
    lea     rax, [rel q8b_xs]
    add     r8, rax
    imul    r9, rbx, (PREFILL_MAX_K + 64)
    lea     rax, [rel q8v_xc]
    add     r9, rax
    call    q8f_row1
    inc     r14
    jmp     .rr
.rt_next:
    inc     rbx
    jmp     .rt
.rt_done:
    ; batched, two calls
    lea     rdi, [rel outb]
    xor     esi, esi
    mov     rdx, [rel hdr + 32]
    call    batch
    lea     rdi, [rel outb]
    mov     rsi, [rel hdr + 32]
    mov     rdx, r12
    call    batch
    ; 1-token, two calls per token
    xor     ebx, ebx
.ot:
    cmp     rbx, [rel hdr + 16]
    jae     .ot_done
    lea     rdi, [rel outd]
    mov     rsi, rbx
    xor     edx, edx
    mov     rcx, [rel hdr + 32]
    call    one
    lea     rdi, [rel outd]
    mov     rsi, rbx
    mov     rdx, [rel hdr + 32]
    mov     rcx, r12
    call    one
    inc     rbx
    jmp     .ot
.ot_done:
    xor     eax, eax
    mov     [rel tm], rax
    mov     [rel tm + 8], rax
    mov     [rel tm + 16], rax
    mov     [rel tm + 24], rax
    cmp     qword [rel hdr + 48], 0
    je      .write
    call    quant_all
    call    bench_b
    mov     [rel tm], rax
    call    bench_1
    mov     [rel tm + 16], rax
    xor     edi, edi
    call    isa                         ; exact
    call    quant_all
    call    bench_b
    mov     [rel tm + 8], rax
    call    bench_1
    mov     [rel tm + 24], rax

.write:
    mov     edi, 1
    lea     rsi, [rel isar]
    mov     edx, 8
    call    sys_write_all
    mov     rbx, r12
    imul    rbx, [rel hdr + 16]
    shl     rbx, 2
    mov     edi, 1
    lea     rsi, [rel outg]
    mov     rdx, rbx
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel outb]
    mov     rdx, rbx
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel outd]
    mov     rdx, rbx
    call    sys_write_all
    cmp     qword [rel hdr + 48], 0
    je      .exit
    mov     edi, 1
    lea     rsi, [rel tm]
    mov     edx, 32
    call    sys_write_all
.exit:
    xor     edi, edi
    call    sys_exit_group
.write_isa:
    mov     edi, 1
    lea     rsi, [rel isar]
    mov     edx, 8
    call    sys_write_all
    jmp     .exit

section .bss
alignb 64
hdr:     resq 7
isar:    resq 1
rstride: resq 1
tm:      resq 4
alignb 64
xbuf:    resd PREFILL_BATCH_MAX * 16384
alignb 64
outg:    resd MAX_OUT
outb:    resd MAX_OUT
outd:    resd MAX_OUT
outt:    resd MAX_OUT
alignb 64
wbuf:    resb MAX_W

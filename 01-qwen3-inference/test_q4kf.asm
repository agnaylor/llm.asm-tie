; ============================================================================
; test_q4kf.asm — Zero-libc test driver for the fast Q4_K prompt kernel
; (q4kf, shared/matmul_q4kf.inc). Driven by scripts/test_q4kf.py, which
; checks its outputs against a reference of the same arithmetic.
;
; stdin : u64 M, u64 K, u64 n (tokens, 1..PREFILL_BATCH_MAX), u64 nf (tokens
;         through q4kf, 0..n), u64 split (row where a 2nd call starts),
;         u64 reps, n * K f32 x, M Q4_K rows (asm layout, stride K/2 + K/16)
; stdout: u64 on (1: q4kf ran: the VNNI kernels, or q4kf2: nf bit 33), then n * M f32
;         of the batched call (tokens < nf: q4kf; the rest: the exact
;         kernel) and n * M f32 of the exact 1-token kernel per token; then,
;         reps > 0: u64 ns of the exact batched kernel and of q4kf (fastest
;         of reps calls over all M rows, all n tokens)
; Limits: K <= 16384, n * M <= 2^18, M * row stride <= 2^25.
; ============================================================================

bits 64
default rel

%include "constants.inc"

%define MAX_OUT  (1 << 18)
%define MAX_W    (1 << 25)

extern sys_write_all
extern sys_exit_group
extern sys_clock_ns
extern matmul_isa_init
extern matmul_set_fp16
extern matmul_set_wq4
extern matmul_q4kf_set
extern quantize_x_q8_0
extern matmul_q8_0_range
extern matmul_q8_0_batch_range
extern q8v_quant
extern q8b_n
extern q8b_out_stride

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

; quant_all: every token into its batch slot (q8v_quant, as bb_quant)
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

; both(out=rdi): rows 0..split and split..M
both:
    push    rbx
    mov     rbx, rdi
    xor     esi, esi
    mov     rdx, [rel hdr + 32]
    call    batch
    mov     rdi, rbx
    mov     rsi, [rel hdr + 32]
    mov     rdx, [rel hdr]
    call    batch
    pop     rbx
    ret

; bench -> rax = fastest ns of reps full calls
bench:
    push    rbx
    push    r12
    push    r13
    mov     r12, -1
    mov     rbx, [rel hdr + 40]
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

; one_all(out=rdi): quantize_x_q8_0 + matmul_q8_0_range (all rows) per token
one_all:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    xor     ebx, ebx
.lp:
    cmp     rbx, [rel hdr + 16]
    jae     .done
    mov     rdi, rbx
    imul    rdi, [rel hdr + 8]
    lea     rax, [rel xbuf]
    lea     rdi, [rax + rdi*4]
    mov     rsi, [rel hdr + 8]
    call    quantize_x_q8_0
    lea     rdi, [rel wbuf]
    xor     esi, esi
    mov     rdx, rbx
    imul    rdx, [rel hdr]
    lea     rdx, [r12 + rdx*4]
    mov     rcx, [rel hdr + 8]
    xor     r8d, r8d
    mov     r9, [rel hdr]
    call    matmul_q8_0_range
    inc     rbx
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

_start:
    and     rsp, -16
    lea     rdi, [rel hdr]
    mov     esi, 48
    call    read_all
    mov     r12, [rel hdr]              ; M
    mov     r13, [rel hdr + 8]          ; K
    lea     rdi, [rel xbuf]
    mov     rsi, r13
    imul    rsi, [rel hdr + 16]
    shl     rsi, 2
    call    read_all
    mov     rax, r13
    shr     rax, 4
    mov     rcx, r13
    shr     rcx, 1
    add     rax, rcx                    ; K/2 codes + K/16 headers
    imul    rax, r12
    mov     rsi, rax
    lea     rdi, [rel wbuf]
    call    read_all

    mov     edi, 1
    call    matmul_set_fp16
    mov     edi, 2
    call    matmul_set_wq4
    mov     rax, [rel hdr + 24]
    mov     edx, eax
    mov     [rel hdr + 24], rdx         ; nf (bit 32: the engine's default
    shr     rax, 32                     ; kernels, AMX where the CPU has it;
    xor     esi, esi                    ; bit 33: AVX2 with fast mode, q4kf2)
    test    eax, 2
    jnz     .avx2
    and     eax, 1
    mov     edi, 2                      ; both VNNI kernels, any vendor
    test    eax, eax
    jz      .mode
    xor     edi, edi
    jmp     .mode
.avx2:
    mov     edi, 1                      ; --kernel avx2
    mov     esi, 2                      ; --fast-prompt: q4kf2
.mode:
    call    matmul_isa_init

    ; batched: q4kf for tokens < nf, the exact kernel for the rest
    mov     edi, 1
    mov     rsi, [rel hdr + 24]
    call    matmul_q4kf_set
    mov     [rel on], rax
    call    quant_all
    lea     rdi, [rel outa]
    call    both

    ; exact 1-token kernel per token
    xor     edi, edi
    xor     esi, esi
    call    matmul_q4kf_set
    lea     rdi, [rel outc]
    call    one_all

    xor     eax, eax
    mov     [rel tm], rax
    mov     [rel tm + 8], rax
    cmp     qword [rel hdr + 40], 0
    je      .write
    xor     edi, edi
    xor     esi, esi
    call    matmul_q4kf_set
    call    quant_all
    call    bench
    mov     [rel tm], rax
    mov     edi, 1
    mov     rsi, [rel hdr + 16]
    call    matmul_q4kf_set
    call    quant_all
    call    bench
    mov     [rel tm + 8], rax
    xor     edi, edi
    xor     esi, esi
    call    matmul_q4kf_set

.write:
    mov     edi, 1
    lea     rsi, [rel on]
    mov     edx, 8
    call    sys_write_all
    mov     rbx, r12
    imul    rbx, [rel hdr + 16]
    shl     rbx, 2
    mov     edi, 1
    lea     rsi, [rel outa]
    mov     rdx, rbx
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel outc]
    mov     rdx, rbx
    call    sys_write_all
    cmp     qword [rel hdr + 40], 0
    je      .exit
    mov     edi, 1
    lea     rsi, [rel tm]
    mov     edx, 16
    call    sys_write_all
.exit:
    xor     edi, edi
    call    sys_exit_group

section .bss
alignb 64
hdr:     resq 6
on:      resq 1
tm:      resq 2
alignb 64
xbuf:    resd PREFILL_BATCH_MAX * 16384
alignb 64
outa:    resd MAX_OUT
outc:    resd MAX_OUT
outt:    resd MAX_OUT
alignb 64
wbuf:    resb MAX_W

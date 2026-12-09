; ============================================================================
; test_q8b.asm — Zero-libc test driver for the batched Q8_0 matmul: the
; AVX2 kernel (matmul_q8_0_batch_range with g_q8vnni = 0), the AVX-512 VNNI
; kernel (q8v_batch_range, where the CPU has it) and the 1-token kernels
; (matmul_q8_0_range: AVX2, and q8v_range where the CPU has VNNI) per token. Driven by scripts/test_q8b.py, which
; compares the three byte for byte.
;
; stdin : u64 M, u64 K, u64 n (tokens, 1..PREFILL_BATCH_MAX), u64 fp16 (3: Q4_0 weights; 2: Q4_K weights, asm layout;
;         1: v2 fp16 scales, 0: v1 fp32), u64 split (row where a 2nd call starts), u64 reps,
;         n * K f32 x, M rows (row stride K + K/16 or K + K/8; Q4: K/2 + K/16)
; stdout: u64 vnni (1: the VNNI kernels ran), then n * M f32 each of
;         AVX2 batch, VNNI batch, 1-token AVX2 kernel, 1-token VNNI kernel
;         (the AVX2 outputs again without VNNI); then, reps > 0: u64 ns of
;         the AVX2 and VNNI batched kernels (fastest of reps calls over all
;         M rows, n tokens) and of the AVX2 and VNNI 1-token kernels (all M
;         rows, token 0)
; Limits: K <= MODEL_MAX_K (32768), n * M <= 2^18, M * row stride <= 2^25.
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
extern quantize_x_q8_0
extern matmul_q8_0_range
extern matmul_q8_0_batch_range
extern q8v_quant
extern q8b_n
extern q8b_out_stride

section .text
global _start

; read_all(buf=rdi, len=rsi) from stdin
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

; batch(out=rdi, r0=rsi, r1=rdx): matmul_q8_0_batch_range over rows r0..r1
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

; one_all(out=rdi): quantize_x_q8_0 + matmul_q8_0_range per token, rows
; 0..split and split..M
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
    mov     r13, rdx
    mov     rcx, [rel hdr + 8]
    xor     r8d, r8d
    mov     r9, [rel hdr + 32]          ; rows 0..split, then split..M
    call    matmul_q8_0_range
    lea     rdi, [rel wbuf]
    xor     esi, esi
    mov     rdx, r13
    mov     rcx, [rel hdr + 8]
    mov     r8, [rel hdr + 32]
    mov     r9, [rel hdr]
    call    matmul_q8_0_range
    inc     rbx
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; bench1 -> rax = fastest ns of reps 1-token calls over all rows (token 0)
bench1:
    push    rbx
    push    r12
    push    r13
    lea     rdi, [rel xbuf]
    mov     rsi, [rel hdr + 8]
    call    quantize_x_q8_0
    mov     r12, -1
    mov     rbx, [rel hdr + 40]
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
    shr     rax, 3
    movzx   ecx, byte [rel hdr + 24]
    test    ecx, ecx
    jz      .rs
    shr     rax, 1
    cmp     ecx, 2
    jb      .rs
    mov     rcx, r13                    ; Q4_K: K/2 codes + K/16 headers; Q4_0: + K/32 scales
    shr     rcx, 1
    add     rax, rcx
    jmp     .rs2
.rs:
    add     rax, r13
.rs2:
    mov     [rel rstride], rax
    imul    rax, r12
    mov     rsi, rax
    lea     rdi, [rel wbuf]
    call    read_all

    mov     rax, [rel hdr + 24]
    mov     rcx, rax
    shr     rcx, 8
    and     ecx, 1
    mov     [rel amxf], rcx             ; fp16 bit 8: batched kernels in mode 0 (AMX where present)
    movzx   eax, al
    mov     [rel hdr + 24], rax
    mov     rdi, rax
    xor     eax, eax
    cmp     rdi, 2
    jb      .wt
    mov     eax, 2                      ; Q4_K weights (asm layout)
    je      .wt4
    mov     eax, 1                      ; 3: Q4_0
.wt4:
    mov     edi, 1
.wt:
    push    rax
    call    matmul_set_fp16
    pop     rdi
    push    rdi
    call    matmul_set_wq4
    pop     rdi
    mov     edi, 2                      ; both VNNI kernels, any vendor
    xor     esi, esi                    ; exact mode
    call    matmul_isa_init
    mov     [rel vnni], rax

    ; AVX2 batch
    mov     edi, 1
    xor     esi, esi                    ; exact mode
    call    matmul_isa_init
    call    quant_all
    lea     rdi, [rel outa]
    call    both

    ; VNNI batch (the AVX2 kernel again where there is no VNNI)
    call    batch_mode
    xor     esi, esi                    ; exact mode
    call    matmul_isa_init
    call    quant_all
    lea     rdi, [rel outb]
    call    both

    ; 1-token kernel per token: AVX2, then VNNI (AVX2 again without it)
    mov     edi, 1
    xor     esi, esi                    ; exact mode
    call    matmul_isa_init
    lea     rdi, [rel outc]
    call    one_all
    mov     edi, 2                      ; both VNNI kernels, any vendor
    xor     esi, esi                    ; exact mode
    call    matmul_isa_init
    lea     rdi, [rel outd]
    call    one_all

    xor     eax, eax
    mov     [rel tm], rax
    mov     [rel tm + 8], rax
    mov     [rel tm + 16], rax
    mov     [rel tm + 24], rax
    cmp     qword [rel hdr + 40], 0
    je      .write
    mov     edi, 1
    xor     esi, esi                    ; exact mode
    call    matmul_isa_init
    call    quant_all
    call    bench
    mov     [rel tm], rax
    call    bench1
    mov     [rel tm + 16], rax
    call    batch_mode
    xor     esi, esi                    ; exact mode
    call    matmul_isa_init
    call    quant_all
    call    bench
    mov     [rel tm + 8], rax
    call    bench1
    mov     [rel tm + 24], rax

.write:
    mov     edi, 1
    lea     rsi, [rel vnni]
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
    lea     rsi, [rel outb]
    mov     rdx, rbx
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel outc]
    mov     rdx, rbx
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel outd]
    mov     rdx, rbx
    call    sys_write_all
    cmp     qword [rel hdr + 40], 0
    je      .exit
    mov     edi, 1
    lea     rsi, [rel tm]
    mov     edx, 32
    call    sys_write_all
.exit:
    xor     edi, edi
    call    sys_exit_group

; edi = the batched kernels' matmul_isa_init mode: 2 (both VNNI kernels), or
; 0 (the engine's default, AMX where the CPU has it) with amxf
batch_mode:
    mov     edi, 2
    cmp     qword [rel amxf], 0
    je      .r
    xor     edi, edi
.r:
    ret

section .bss
alignb 64
hdr:     resq 6
amxf:    resq 1
vnni:    resq 1
rstride: resq 1
tm:      resq 4
alignb 64
xbuf:    resd PREFILL_BATCH_MAX * MODEL_MAX_K
alignb 64
outa:    resd MAX_OUT
outb:    resd MAX_OUT
outc:    resd MAX_OUT
outd:    resd MAX_OUT
outt:    resd MAX_OUT
alignb 64
wbuf:    resb MAX_W

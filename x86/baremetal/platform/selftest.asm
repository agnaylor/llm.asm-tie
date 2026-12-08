; ============================================================================
; selftest.asm -- faults on purpose, to show that the memory protection of
; mmu.asm holds. Only in the test image (BM_SELFTEST, make
; test-baremetal-wx-x86); the release images do not contain it. The x86
; counterpart of aarch64/baremetal/platform/selftest.s, same cases:
;   none, write_text, write_rodata, exec_data, exec_heap, exec_stack,
;   stack_overflow, stack_overflow_cpu, siphash, no_page_tables, plus
;   no_nx: mmu_init acts as if the CPU had no NX (mmu.asm)
; Each prints "selftest: NAME at ADDRESS" first; the fault's report follows.
; ============================================================================

%include "bm.inc"

extern kputs, kputu, kputx, plat_exit, plat_alloc, plat_cpu_start, k_streq, siphash24

section .text
global selftest_run

; selftest_run(rdi = name)
selftest_run:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    lea     rbx, [rel st_table]
.l: mov     rsi, [rbx]
    test    rsi, rsi
    jz      .unknown
    mov     rdi, r12
    call    k_streq
    test    eax, eax
    jnz     .hit
    add     rbx, 16
    jmp     .l
.hit:
    call    [rbx + 8]
    pop     r13
    pop     r12
    pop     rbx
    ret
.unknown:
    KPUTS   `selftest: unknown case\n`
    mov     edi, 2
    call    plat_exit

; st_say(rdi = name, rsi = address): "selftest: NAME at ADDRESS\n" -> rax = address
st_say:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    KPUTS   "selftest: "
    mov     rdi, rbx
    call    kputs
    KPUTS   " at "
    mov     rdi, r12
    call    kputx
    KPUTS   `\n`
    mov     rax, r12
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

st_nothing:
    ret

st_none:
    sub     rsp, 24
    mov     rax, [rel selftest_run]     ; read code
    mov     rax, [rel st_ro]            ; read constants
    mov     [rel st_buf], rax           ; write bss
    mov     [rsp], rax                  ; write stack
    mov     edi, 4096                   ; write heap
    call    plat_alloc
    test    rax, rax
    jz      .p
    mov     qword [rax], 1
.p: KPUTS   `selftest: none passed\n`
    add     rsp, 24
    ret

st_write_text:
    sub     rsp, 8
    lea     rdi, [rel n_write_text]
    lea     rsi, [rel selftest_run]
    call    st_say
    mov     byte [rax], 0
    jmp     st_survived

st_write_rodata:
    sub     rsp, 8
    lea     rdi, [rel n_write_rodata]
    lea     rsi, [rel st_ro]
    call    st_say
    mov     byte [rax], 0
    jmp     st_survived

; st_exec(rax = buffer): put a RET there and call it
st_exec:
    mov     byte [rax], 0xC3
    call    rax
    jmp     st_survived

st_exec_data:
    sub     rsp, 8
    lea     rdi, [rel n_exec_data]
    lea     rsi, [rel st_buf]
    call    st_say
    jmp     st_exec

st_exec_heap:
    sub     rsp, 8
    mov     edi, 4096
    call    plat_alloc
    mov     rsi, rax
    lea     rdi, [rel n_exec_heap]
    call    st_say
    jmp     st_exec

st_exec_stack:
    sub     rsp, 72
    lea     rsi, [rsp + 16]
    lea     rdi, [rel n_exec_stack]
    call    st_say
    jmp     st_exec

st_overflow:
    sub     rsp, 8
    lea     rdi, [rel n_overflow]
    mov     rsi, rsp
    call    st_say
    jmp     st_recurse

st_overflow_cpu:
    sub     rsp, 8
    lea     rdi, [rel st_overflow_core]
    xor     esi, esi
    call    plat_cpu_start
    test    rax, rax
    js      .none
.w: pause                               ; the other core's fault stops the machine
    jmp     .w
.none:
    KPUTS   `selftest: no second core\n`
    mov     edi, 2
    call    plat_exit

st_overflow_core:
    sub     rsp, 8
    lea     rdi, [rel n_overflow_cpu]
    mov     rsi, rsp
    call    st_say
    jmp     st_recurse

; a frame of 1 KiB per call, written, for ever
st_recurse:
    sub     rsp, 1024
    mov     qword [rsp], 0
    call    st_recurse
    add     rsp, 1024
    ret

; SipHash-2-4 of the reference vectors: "siphash LEN HASH" for 0..63 bytes
st_siphash:
    push    rbx
    push    r12
    sub     rsp, 8
    xor     ebx, ebx
.l: lea     rdi, [rel st_sipkey]
    lea     rsi, [rel st_sipmsg]
    mov     rdx, rbx
    call    siphash24
    mov     r12, rax
    KPUTS   "siphash "
    mov     rdi, rbx
    call    kputu
    KPUTS   " "
    mov     rdi, r12
    call    kputx
    KPUTS   `\n`
    inc     ebx
    cmp     ebx, 64
    jb      .l
    xor     edi, edi
    call    plat_exit

st_survived:
    KPUTS   `selftest: no fault\n`
    mov     edi, 3
    call    plat_exit

section .rodata
align 8
st_ro:          dq 0x5354524f
n_none:         db "none", 0
n_write_text:   db "write_text", 0
n_write_rodata: db "write_rodata", 0
n_exec_data:    db "exec_data", 0
n_exec_heap:    db "exec_heap", 0
n_exec_stack:   db "exec_stack", 0
n_overflow:     db "stack_overflow", 0
n_overflow_cpu: db "stack_overflow_cpu", 0
n_siphash:      db "siphash", 0
n_nopt:         db "no_page_tables", 0
n_nonx:         db "no_nx", 0
align 8
st_sipkey:
%assign i 0
%rep 16
    db      i
%assign i i + 1
%endrep
st_sipmsg:
%assign i 0
%rep 64
    db      i
%assign i i + 1
%endrep

section .data
align 8
st_table:
    dq      n_none, st_none
    dq      n_write_text, st_write_text
    dq      n_write_rodata, st_write_rodata
    dq      n_exec_data, st_exec_data
    dq      n_exec_heap, st_exec_heap
    dq      n_exec_stack, st_exec_stack
    dq      n_overflow, st_overflow
    dq      n_overflow_cpu, st_overflow_cpu
    dq      n_siphash, st_siphash
    dq      n_nopt, st_nothing
    dq      n_nonx, st_nothing
    dq      0, 0

section .bss
alignb 64
st_buf:         resb 64

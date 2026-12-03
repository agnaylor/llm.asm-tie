; ============================================================================
; echo.asm -- a model-free engine: the smallest implementation of the engine
; interface (docs/BAREMETAL.md), written directly against the platform
; services. It answers with the last message in upper case, 16 bytes per
; "token". The conversion runs through plat_parallel_for, so booting this
; engine exercises the platform and the core pool without any model.
; Same behaviour as aarch64/baremetal/engine/echo.s. Build with BM_ENGINE=echo.
; ============================================================================

%include "bm.inc"

%define PIECE           16
%define CHUNK           256             ; bytes per parallel-for index
%define BUF_SIZE        262144
%define CHECK_N         1000

extern plat_alloc, plat_parallel_for, plat_ncpus, kputs, kputu

section .text
global engine_load, engine_init, engine_info, engine_generate

; engine_load(rdi = plat_env) -> LOAD_WHOLE: no model here; a payload file,
; if there is one, arrives whole in ENV_PAYLOAD as before.
engine_load:
    mov     eax, LOAD_WHOLE
    ret

; engine_init(rdi = plat_env) -> 0. Checks the pool: CHECK_N indices, each
; adding its number to one sum, must give CHECK_N * (CHECK_N - 1) / 2; and
; every worker that took part is counted.
engine_init:
    sub     rsp, 8
    mov     edi, BUF_SIZE
    call    plat_alloc
    test    rax, rax
    jz      .fail
    mov     [rel g_buf], rax
    mov     qword [rel g_sum], 0
    lea     rdi, [rel check_fn]
    xor     esi, esi
    mov     edx, CHECK_N
    call    plat_parallel_for
    cmp     qword [rel g_sum], CHECK_N * (CHECK_N - 1) / 2
    jne     .fail
    KPUTS   "echo: pool check passed, "
    popcnt  rdi, [rel g_workers]
    call    kputu
    KPUTS   " of "
    call    plat_ncpus
    mov     rdi, rax
    call    kputu
    KPUTS   `\x20cores took part\n`
    xor     eax, eax
    jmp     .ret
.fail:
    mov     rax, -1
.ret:
    add     rsp, 8
    ret

; (arg, index, worker); each index takes a little while, so that every
; core of the pool gets some
check_fn:
    lock add [rel g_sum], rsi
    lock bts qword [rel g_workers], rdx
    mov     ecx, 200
.w: pause
    dec     ecx
    jnz     .w
    ret

engine_info:
    push    rbx
    mov     rbx, rdi
    lea     rax, [rel s_name]
    mov     [rbx + EI_NAME], rax
    mov     qword [rbx + EI_CTX], BUF_SIZE
    mov     qword [rbx + EI_MAX_TOKENS], 32768
    call    plat_ncpus
    mov     [rbx + EI_THREADS], rax
    pop     rbx
    ret

; engine_generate(rdi = gen_req) -> GEN_*
engine_generate:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    mov     rbx, rdi
    mov     rcx, [rbx + GR_NMSG]
    test    rcx, rcx
    jnz     .have
    mov     qword [rbx + GR_ERRMSG], 0
    mov     eax, GEN_BAD_REQUEST
    jmp     .ret
.have:
    dec     rcx
    imul    rcx, rcx, MSG_SIZE
    add     rcx, [rbx + GR_MSGS]
    mov     r12, [rcx + MSG_TEXT]       ; last message
    mov     r13, [rcx + MSG_LEN]
    cmp     r13, BUF_SIZE
    jbe     .fits
    mov     eax, GEN_TOO_LONG
    jmp     .ret
.fits:
    mov     [rel g_src], r12
    mov     [rel g_len], r13
    lea     rdi, [rel upper_fn]
    xor     esi, esi
    lea     rdx, [r13 + CHUNK - 1]
    shr     rdx, 8
    call    plat_parallel_for
    mov     r14, [rel g_buf]
    xor     r15d, r15d                  ; bytes emitted
    xor     ebp, ebp                    ; pieces
.l: mov     qword [rsp], GS_STOP
    cmp     r15, r13
    jae     .done
    mov     qword [rsp], GS_LENGTH
    cmp     rbp, [rbx + GR_MAX_TOKENS]
    jae     .done
    mov     rax, [rbx + GR_POLL]
    test    rax, rax
    jz      .emit
    mov     rdi, [rbx + GR_CTX]
    call    rax
    test    rax, rax
    jnz     .cancel
.emit:
    mov     rdx, r13
    sub     rdx, r15
    mov     eax, PIECE
    cmp     rdx, rax
    cmova   rdx, rax
    mov     r12, rdx
    mov     rdi, [rbx + GR_CTX]
    lea     rsi, [r14 + r15]
    call    [rbx + GR_EMIT]
    add     r15, r12
    inc     rbp
    test    rax, rax
    jz      .l
.cancel:
    mov     qword [rsp], GS_CANCELLED
.done:
    mov     rax, [rsp]
    mov     [rbx + GR_STOP], rax
    mov     [rbx + GR_NPROMPT], r13
    mov     [rbx + GR_NGEN], rbp
    mov     qword [rbx + GR_PREFILL_NS], 0
    mov     qword [rbx + GR_DECODE_NS], 0
    mov     eax, GEN_OK
.ret:
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; (arg, index, worker): upper-case CHUNK bytes of the source into the buffer
upper_fn:
    mov     r8, [rel g_src]
    mov     r9, [rel g_len]
    mov     r10, [rel g_buf]
    mov     rcx, rsi
    shl     rcx, 8
    lea     rdx, [rcx + CHUNK]
    cmp     rdx, r9
    cmova   rdx, r9
.l: cmp     rcx, rdx
    jae     .e
    movzx   eax, byte [r8 + rcx]
    lea     esi, [rax - 'a']
    cmp     esi, 25
    ja      .s
    sub     eax, 32
.s: mov     [r10 + rcx], al
    inc     rcx
    jmp     .l
.e: ret

section .rodata
s_name: db "echo", 0

section .bss
alignb 8
g_buf:  resq 1
global g_workers
g_workers: resq 1                       ; bit per worker id that ran a piece
g_sum:  resq 1
g_src:  resq 1
g_len:  resq 1

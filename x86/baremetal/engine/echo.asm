; ============================================================================
; echo.asm -- a model-free engine: the smallest implementation of the engine
; interface (docs/BAREMETAL.md), written directly against the platform
; services. It answers with the last message in upper case, 16 bytes per
; "token", one piece per engine_step for each of its slots= requests at
; once. The conversion runs through plat_parallel_for, so booting this
; engine exercises the platform and the core pool without any model.
; Same behaviour as aarch64/baremetal/engine/echo.s. Build with BM_ENGINE=echo.
; ============================================================================

%include "bm.inc"

%define PIECE           16
%define CHUNK           256             ; bytes per parallel-for index
%define BUF_SIZE        262144
%define CHECK_N         1000
%define DEF_SLOTS       4
; a slot: its request, the upper-cased text, how much of it is out
%define ES_REQ          0
%define ES_LEN          8
%define ES_SENT         16
%define ES_PIECES       24
%define ES_CANCEL       32
%define ES_BUF          40              ; BUF_SIZE bytes
%define ES_SIZE         48

extern plat_alloc, plat_parallel_for, plat_ncpus, kputs, kputu

section .text
global engine_load, engine_init, engine_info, engine_generate
global engine_slots, engine_start, engine_cancel, engine_step

; engine_load(rdi = plat_env) -> LOAD_WHOLE: no model here; a payload file,
; if there is one, arrives whole in ENV_PAYLOAD as before.
engine_load:
    mov     eax, LOAD_WHOLE
    ret

; engine_init(rdi = plat_env) -> 0. Checks the pool: CHECK_N indices, each
; adding its number to one sum, must give CHECK_N * (CHECK_N - 1) / 2; and
; every worker that took part is counted.
engine_init:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, [rdi + ENV_SLOTS]      ; slots=: requests at once
    mov     eax, DEF_SLOTS
    test    rbx, rbx
    cmovz   rbx, rax
    mov     [rel g_nslots], rbx
    lea     r12, [rel g_es]             ; a buffer for each
.buf:
    mov     edi, BUF_SIZE
    call    plat_alloc
    test    rax, rax
    jz      .fail
    mov     [r12 + ES_BUF], rax
    add     r12, ES_SIZE
    dec     rbx
    jnz     .buf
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
    pop     r12
    pop     rbx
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
    mov     rax, [rel g_nslots]
    mov     [rbx + EI_SLOTS], rax
    pop     rbx
    ret

; engine_slots() -> rax = requests at once (slots=, default 4)
engine_slots:
    mov     rax, [rel g_nslots]
    ret

; engine_start(rdi = gen_req, rsi = slot) -> 0, GEN_BAD_REQUEST,
; GEN_TOO_LONG. The last message is upper-cased into the slot's buffer now;
; engine_step emits it a piece at a time.
engine_start:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     dword [rbx + GR_DONE], 0
    mov     dword [rbx + GR_STATUS], 0
    mov     qword [rbx + GR_ERRMSG], 0
    imul    r14, rsi, ES_SIZE
    lea     rax, [rel g_es]
    add     r14, rax                    ; the slot
    mov     rcx, [rbx + GR_NMSG]
    test    rcx, rcx
    jnz     .have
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
    mov     rax, [r14 + ES_BUF]
    mov     [rel g_buf], rax
    lea     rdi, [rel upper_fn]
    xor     esi, esi
    lea     rdx, [r13 + CHUNK - 1]
    shr     rdx, 8
    call    plat_parallel_for
    mov     [r14 + ES_LEN], r13
    xor     eax, eax
    mov     [r14 + ES_SENT], rax
    mov     [r14 + ES_PIECES], rax
    mov     [r14 + ES_CANCEL], rax
    mov     [r14 + ES_REQ], rbx
.ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; engine_cancel(rdi = slot)
engine_cancel:
    cmp     rdi, MAX_SLOTS
    jae     .r
    imul    rdi, rdi, ES_SIZE
    lea     rax, [rel g_es]
    mov     qword [rax + rdi + ES_CANCEL], 1
.r: ret

; engine_step() -> rax = 1 while a request runs, 0 when none does: each
; running request gets one piece (or ends: all sent, max_tokens, cancelled,
; or its receiver wants no more)
engine_step:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    lea     r14, [rel g_es]
    xor     r15d, r15d                  ; slot
    mov     qword [rsp], 0              ; still running
.slot:
    mov     rbx, [r14 + ES_REQ]
    test    rbx, rbx
    jz      .next
    mov     r12, [r14 + ES_SENT]
    mov     rbp, [r14 + ES_PIECES]
    mov     r13, [r14 + ES_LEN]
    mov     eax, GS_CANCELLED
    cmp     qword [r14 + ES_CANCEL], 0
    jne     .end
    mov     eax, GS_STOP
    cmp     r12, r13
    jae     .end
    mov     eax, GS_LENGTH
    cmp     rbp, [rbx + GR_MAX_TOKENS]
    jae     .end
    mov     rdx, r13
    sub     rdx, r12
    mov     eax, PIECE
    cmp     rdx, rax
    cmova   rdx, rax
    add     [r14 + ES_SENT], rdx
    inc     qword [r14 + ES_PIECES]
    mov     rdi, [rbx + GR_CTX]
    mov     rsi, [r14 + ES_BUF]
    add     rsi, r12
    call    [rbx + GR_EMIT]
    test    rax, rax
    jnz     .cancelled
    mov     qword [rsp], 1
    jmp     .next
.cancelled:
    mov     rbp, [r14 + ES_PIECES]
    mov     eax, GS_CANCELLED
.end:
    mov     [rbx + GR_STOP], rax
    mov     [rbx + GR_NPROMPT], r13
    mov     [rbx + GR_NGEN], rbp
    mov     qword [rbx + GR_PREFILL_NS], 0
    mov     qword [rbx + GR_DECODE_NS], 0
    mov     dword [rbx + GR_STATUS], 0
    mov     dword [rbx + GR_DONE], 1
    mov     qword [r14 + ES_REQ], 0
.next:
    add     r14, ES_SIZE
    inc     r15d
    cmp     r15d, MAX_SLOTS
    jb      .slot
    mov     rax, [rsp]
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; engine_generate(rdi = gen_req) -> GEN_*: one request in slot 0, to its end
; (the console); GR_POLL between pieces, nonzero cancels
engine_generate:
    push    rbx
    mov     rbx, rdi
    xor     esi, esi
    call    engine_start
    test    rax, rax
    jnz     .ret
.l: cmp     dword [rbx + GR_DONE], 0
    jne     .ok
    mov     rax, [rbx + GR_POLL]
    test    rax, rax
    jz      .step
    mov     rdi, [rbx + GR_CTX]
    call    rax
    test    rax, rax
    jz      .step
    xor     edi, edi
    call    engine_cancel
.step:
    call    engine_step
    jmp     .l
.ok:
    xor     eax, eax
.ret:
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
g_nslots: resq 1
g_es:   resb MAX_SLOTS * ES_SIZE

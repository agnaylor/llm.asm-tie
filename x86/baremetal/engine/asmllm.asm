; ============================================================================
; asmllm.asm -- engine interface (docs/BAREMETAL.md) for the asm-llm inference
; engine of 01-qwen3-inference and shared/. The x86 counterpart of
; aarch64/baremetal/engine/asmllm.s.
;
; The engine objects are linked in unchanged and run as a guest program
; (linux_abi.asm) in worker mode: `asm-llm -m FILE [-t N] [-c N] --worker`.
; The model file is read whole into memory by the platform (LOAD_WHOLE); the
; guest's mmap of it is that memory, and the engine converts it at load as
; it does on Linux (the ARM image has a loader that reads it into its kernel
; layouts instead; not done here).
; This file is the other end of the worker protocol: engine_generate renders
; the chat template into a GENERATE frame, resumes the guest and turns its
; TOKEN / DONE / ERROR frames into the callbacks and results of the
; interface. The template is the one of server/template.go: Qwen3 token ids,
; or for a v3 model (Qwen3.5) the ids its READY frame carries.
; ============================================================================

%include "bm.inc"

%define W_MAX_PAYLOAD   65536
%define WT_GENERATE     0x01
%define WT_CANCEL       0x02
%define WT_READY        0x81
%define WT_TOKEN        0x82
%define WT_DONE         0x83
%define WT_ERROR        0x84
%define WF_RESET        1
%define WF_THINK        2
%define WF_SEED         4
%define SEG_TOKENS      1
%define SEG_TEXT        2
%define WE_PROMPT_LEN   8
%define RX_SIZE         W_MAX_PAYLOAD + 4096
%define MAX_ARGS        32

; template table (g_tmpl, u32 each); T_SYSTEM = 0: send "system" as text
%define T_IM_START      0
%define T_IM_END        4
%define T_THINK_START   8
%define T_THINK_END     12
%define T_USER          16
%define T_ASSISTANT     20
%define T_NL            24
%define T_NL2           28
%define T_SYSTEM        32
%define T_THINK_NL      36              ; thinking: the prompt ends in <think> \n
%define READY_V3        76              ; READY payload of a v3 model

; Qwen3 template tokens (as server/template.go)
%define TOK_IM_START    151644
%define TOK_IM_END      151645
%define TOK_THINK_START 151667
%define TOK_THINK_END   151668
%define TOK_NL          198
%define TOK_NL2         271
%define TOK_SYSTEM      8948
%define TOK_USER        872
%define TOK_ASSISTANT   77091

extern la_start, la_resume, la_add_file, g_la_exit_code, k_memcpy

section .text
global engine_load, engine_init, engine_info, engine_generate
global guest_stdin, guest_stdout, guest_poll

; ARG reg: append to g_argv (rbx = g_argv, r12 = count)
%macro  ARG 1
    mov     [rbx + r12 * 8], %1
    inc     r12
%endmacro

; ----------------------------------------------------------------------------
; build_argv(rdi = plat_env): the engine's command line, once:
; asm-llm -m NAME [-t N] [-c N] --worker [engine= words]. g_argc = its length.
; ----------------------------------------------------------------------------
build_argv:
    cmp     qword [rel g_argc], 0
    jne     .r
    push    rbx
    push    r12
    push    r13
    mov     r13, rdi
    lea     rbx, [rel g_argv]
    xor     r12d, r12d
    lea     rax, [rel s_arg0]
    ARG     rax
    lea     rax, [rel s_m]
    ARG     rax
    mov     rax, [r13 + ENV_NAME]
    ARG     rax
    mov     rdi, [r13 + ENV_THREADS]
    test    rdi, rdi
    jz      .ctx
    lea     rsi, [rel g_num_t]
    call    fmt_u
    lea     rax, [rel s_t]
    ARG     rax
    lea     rax, [rel g_num_t]
    ARG     rax
.ctx:
    mov     rdi, [r13 + ENV_CTX]
    test    rdi, rdi
    jz      .worker
    lea     rsi, [rel g_num_c]
    call    fmt_u
    lea     rax, [rel s_c]
    ARG     rax
    lea     rax, [rel g_num_c]
    ARG     rax
.worker:
    lea     rax, [rel s_worker]
    ARG     rax
    ; engine= words are appended as further arguments (split in place)
    mov     rsi, [r13 + ENV_OPTIONS]
    test    rsi, rsi
    jz      .done
.blank:
    movzx   eax, byte [rsi]
    test    eax, eax
    jz      .done
    cmp     eax, ' '
    jne     .word
    inc     rsi
    jmp     .blank
.word:
    cmp     r12, MAX_ARGS - 1
    jae     .done
    ARG     rsi
.in:
    movzx   eax, byte [rsi]
    test    eax, eax
    jz      .done
    cmp     eax, ' '
    je      .cut
    inc     rsi
    jmp     .in
.cut:
    mov     byte [rsi], 0
    inc     rsi
    jmp     .blank
.done:
    mov     qword [rbx + r12 * 8], 0
    mov     [rel g_argc], r12
    pop     r13
    pop     r12
    pop     rbx
.r: ret

; engine_load(rdi = plat_env) -> LOAD_WHOLE: the file once in memory; the
; engine maps it and converts what it must at load, as on Linux
engine_load:
    mov     eax, LOAD_WHOLE
    ret

; ----------------------------------------------------------------------------
; engine_init(rdi = plat_env) -> rax = 0, or negative (-1 - the engine's exit
; code)
; ----------------------------------------------------------------------------
engine_init:
    push    rbx
    mov     rbx, rdi
    mov     rsi, [rbx + ENV_PAYLOAD]
    test    rsi, rsi
    jz      .argv
    mov     rdi, [rbx + ENV_NAME]
    mov     rdx, [rbx + ENV_PAYLOAD_LEN]
    call    la_add_file
.argv:
    mov     rdi, rbx
    call    build_argv
    mov     rdi, [rel g_argc]
    lea     rsi, [rel g_argv]
    call    la_start
    test    rax, rax
    js      .fail
    call    la_resume                   ; loads the model, sends READY
    test    rax, rax
    jnz     .exited
    cmp     qword [rel g_have_ready], 0
    je      .exited
    ; template ids: Qwen3's, or the ones a v3 model's READY frame carries
    lea     rdi, [rel g_tmpl]
    lea     rsi, [rel qwen3_tmpl]
    mov     edx, 40
    call    k_memcpy
    cmp     qword [rel g_ready_len], READY_V3
    jb      .ok
    lea     rdi, [rel g_tmpl]           ; u32 9..16: the eight ids, 18: think newline
    lea     rsi, [rel g_ready + 36]
    mov     edx, 32
    call    k_memcpy
    mov     dword [rel g_tmpl + T_SYSTEM], 0
    mov     eax, [rel g_ready + 72]
    mov     [rel g_tmpl + T_THINK_NL], eax
.ok:
    xor     eax, eax
    pop     rbx
    ret
.exited:
    mov     rax, [rel g_la_exit_code]
    not     rax                         ; -1 - code
    pop     rbx
    ret
.fail:
    mov     rax, -1
    pop     rbx
    ret

; fmt_u(rdi = value, rsi = buffer of 24 bytes): decimal, NUL-terminated
fmt_u:
    lea     r8, [rsi + 23]
    mov     byte [r8], 0
    mov     rax, rdi
    mov     ecx, 10
.d: xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     r8
    mov     [r8], dl
    test    rax, rax
    jnz     .d
.m: mov     al, [r8]                    ; move to the front
    mov     [rsi], al
    inc     r8
    inc     rsi
    test    al, al
    jnz     .m
    ret

; ----------------------------------------------------------------------------
; engine_info(rdi = struct engine_info *)
; ----------------------------------------------------------------------------
engine_info:
    lea     rax, [rel s_model_id]
    lea     rcx, [rel s_model_id_v3]
    cmp     qword [rel g_ready_len], READY_V3
    cmovae  rax, rcx
    mov     [rdi + EI_NAME], rax
    mov     eax, [rel g_ready + 8]      ; READY payload: max_seq, max_gen, pool threads
    mov     [rdi + EI_CTX], rax
    mov     eax, [rel g_ready + 16]
    mov     [rdi + EI_MAX_TOKENS], rax
    mov     eax, [rel g_ready + 32]
    mov     [rdi + EI_THREADS], rax
    ret

; ----------------------------------------------------------------------------
; engine_generate(rdi = gen_req) -> rax = GEN_* status, negative if the engine
; is gone. Prompt layout (Qwen3 template):
;   <|im_start|>{role}\n{content}<|im_end|>\n   per message
;   <|im_start|>assistant\n  and, unless thinking is on, <think>\n\n</think>\n\n
; Earlier assistant messages keep only the text after their last </think>.
; rbx = request, rbp = g_tx, r12 = write pointer, r13 = payload end,
; r14 = open TOKENS segment or 0, r15 = segments; on the stack the messages
; left and the next message
; ----------------------------------------------------------------------------
%macro  TOK 1
    mov     eax, [rel g_tmpl + %1]
    call    add_tok
    jc      .too_long
%endmacro
%define EG_LEFT         0
%define EG_MSG          8
engine_generate:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     rbx, rdi
    mov     qword [rbx + GR_ERRMSG], 0
    lea     rbp, [rel g_tx]
    lea     r12, [rbp + 8 + 32]
    lea     r13, [rbp + 8 + W_MAX_PAYLOAD]
    xor     r14d, r14d
    xor     r15d, r15d
    mov     rax, [rbx + GR_NMSG]
    mov     [rsp + EG_LEFT], rax
    mov     rax, [rbx + GR_MSGS]
    mov     [rsp + EG_MSG], rax
.msg:
    cmp     qword [rsp + EG_LEFT], 0
    je      .msgs_done
    TOK     T_IM_START
    mov     rcx, [rsp + EG_MSG]
    mov     rcx, [rcx + MSG_ROLE]
    mov     eax, [rel g_tmpl + T_USER]
    cmp     rcx, ROLE_USER
    je      .role
    mov     eax, [rel g_tmpl + T_ASSISTANT]
    cmp     rcx, ROLE_ASSISTANT
    je      .role
    mov     eax, [rel g_tmpl + T_SYSTEM]
    test    eax, eax
    jnz     .role
    xor     r14d, r14d                  ; no id for "system": the role name as text
    lea     rax, [r12 + 8 + 6]
    cmp     rax, r13
    ja      .too_long
    mov     dword [r12], SEG_TEXT
    mov     dword [r12 + 4], 6
    mov     dword [r12 + 8], 'syst'
    mov     word [r12 + 12], 'em'
    add     r12, 14
    inc     r15
    jmp     .role_nl
.role:
    call    add_tok
    jc      .too_long
.role_nl:
    TOK     T_NL
    mov     rcx, [rsp + EG_MSG]
    mov     rsi, [rcx + MSG_TEXT]       ; text, length
    mov     rdx, [rcx + MSG_LEN]
    cmp     qword [rcx + MSG_ROLE], ROLE_ASSISTANT
    jne     .text
    ; keep what follows the last "</think>", without leading newlines
    cmp     rdx, 8
    jb      .text
    lea     rcx, [rdx - 8]              ; candidate offset, from the end
    mov     rax, '</think>'
.find:
    cmp     [rsi + rcx], rax
    je      .found
    test    rcx, rcx
    jz      .text
    dec     rcx
    jmp     .find
.found:
    add     rcx, 8
    add     rsi, rcx
    sub     rdx, rcx
.nl:
    test    rdx, rdx
    jz      .text
    cmp     byte [rsi], `\n`
    jne     .text
    inc     rsi
    dec     rdx
    jmp     .nl
.text:
    test    rdx, rdx
    jz      .end
    xor     r14d, r14d                  ; close the TOKENS segment
    lea     rax, [r12 + 8 + rdx]
    cmp     rax, r13
    ja      .too_long
    mov     dword [r12], SEG_TEXT
    mov     [r12 + 4], edx
    inc     r15
    lea     rdi, [r12 + 8]
    call    k_memcpy
    mov     r12, rax
.end:
    TOK     T_IM_END
    TOK     T_NL
    add     qword [rsp + EG_MSG], MSG_SIZE
    dec     qword [rsp + EG_LEFT]
    jmp     .msg
.msgs_done:
    TOK     T_IM_START
    TOK     T_ASSISTANT
    TOK     T_NL
    test    qword [rbx + GR_FLAGS], 1
    jnz     .think
    TOK     T_THINK_START
    TOK     T_NL2
    TOK     T_THINK_END
    TOK     T_NL2
    jmp     .frame
.think:
    cmp     dword [rel g_tmpl + T_THINK_NL], 0 ; Qwen3.5 opens the block itself
    je      .frame
    TOK     T_THINK_START
    TOK     T_NL
.frame:
    ; frame header and the fixed part of the request
    mov     rax, r12
    sub     rax, rbp
    sub     eax, 8
    mov     [rbp], eax                  ; payload length
    mov     dword [rbp + 4], 1 | (WT_GENERATE << 8) ; version 1, GENERATE
    mov     eax, WF_RESET | WF_SEED
    test    qword [rbx + GR_FLAGS], 1
    jz      .flags
    or      eax, WF_THINK
.flags:
    mov     [rbp + 8], eax
    mov     rax, [rbx + GR_MAX_TOKENS]
    mov     [rbp + 12], eax
    mov     rax, [rbx + GR_TEMP]        ; temperature, top_p
    mov     [rbp + 16], rax
    mov     rax, [rbx + GR_SEED]
    mov     [rbp + 24], rax
    mov     [rbp + 32], r15d
    mov     dword [rbp + 36], 0
    mov     rax, r12
    sub     rax, rbp
    mov     [rel g_tx_len], rax
    xor     eax, eax
    mov     [rel g_tx_pos], rax
    mov     [rel g_done], rax
    mov     [rel g_err], rax
    mov     [rel g_cancel], rax
    mov     [rel g_req], rbx
    call    la_resume
    mov     qword [rel g_req], 0
    test    rax, rax
    jz      .answered
    mov     rax, -1                     ; the engine exited
    jmp     .ret
.answered:
    cmp     qword [rel g_done], 0
    je      .error
    mov     eax, GEN_OK
    jmp     .ret
.error:
    cmp     qword [rel g_err], WE_PROMPT_LEN
    je      .too_long
    lea     rax, [rel g_errmsg]
    mov     [rbx + GR_ERRMSG], rax
    mov     eax, GEN_BAD_REQUEST
    jmp     .ret
.too_long:
    mov     eax, GEN_TOO_LONG
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; add_tok(eax = token): append to the open TOKENS segment (start one if
; needed); CF = 1 if the payload is full. Uses r12 - r15 of engine_generate.
add_tok:
    test    r14, r14
    jnz     .put
    lea     rcx, [r12 + 12]
    cmp     rcx, r13
    ja      .full
    mov     r14, r12
    mov     dword [r12], SEG_TOKENS
    mov     dword [r12 + 4], 0
    add     r12, 8
    inc     r15
.put:
    lea     rcx, [r12 + 4]
    cmp     rcx, r13
    ja      .full
    mov     [r12], eax
    add     r12, 4
    inc     dword [r14 + 4]
    clc
    ret
.full:
    stc
    ret

; ----------------------------------------------------------------------------
; guest_stdin(rdi = buf, rsi = n) -> rax = bytes copied, or -1: nothing queued
; ----------------------------------------------------------------------------
guest_stdin:
    mov     rax, [rel g_tx_len]
    mov     rcx, [rel g_tx_pos]
    sub     rax, rcx
    ja      .some
    mov     rax, -1
    ret
.some:
    cmp     rsi, rax
    jae     .n
    mov     rax, rsi
.n: lea     rdx, [rcx + rax]
    mov     [rel g_tx_pos], rdx
    lea     rsi, [rel g_tx]
    add     rsi, rcx
    mov     rcx, rax
    rep     movsb
    ret

; guest_poll() -> rax = 1 once when the request should stop (a CANCEL frame
; is queued)
guest_poll:
    sub     rsp, 8
    mov     rcx, [rel g_req]
    test    rcx, rcx
    jz      .no
    mov     rax, [rel g_cancel]
    cmp     rax, 2
    je      .no                         ; already sent
    test    rax, rax
    jnz     .cancel
    mov     rax, [rcx + GR_POLL]
    test    rax, rax
    jz      .no
    mov     rdi, [rcx + GR_CTX]
    call    rax
    test    rax, rax
    jz      .no
.cancel:
    mov     qword [rel g_cancel], 2
    mov     rax, (1 | (WT_CANCEL << 8)) << 32
    mov     [rel g_tx], rax             ; length 0, version 1, CANCEL
    mov     qword [rel g_tx_len], 8
    mov     qword [rel g_tx_pos], 0
    mov     eax, 1
    add     rsp, 8
    ret
.no:
    xor     eax, eax
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; guest_stdout(rdi = buf, rsi = n): collect bytes, act on every complete frame
; rbx = g_rx, r12 = bytes held, r13 = start of the current frame,
; r14 = payload, r15d = payload length
; ----------------------------------------------------------------------------
guest_stdout:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     rbx, [rel g_rx]
    mov     r12, [rel g_rx_len]
    lea     rax, [r12 + rsi]
    cmp     rax, RX_SIZE
    ja      .ret                        ; cannot happen with a sane guest
    mov     rdx, rsi
    mov     rsi, rdi
    lea     rdi, [rbx + r12]
    add     r12, rdx
    call    k_memcpy
    xor     r13d, r13d
.frame:
    mov     rax, r12
    sub     rax, r13
    cmp     rax, 8
    jb      .tail
    lea     r14, [rbx + r13]            ; frame
    mov     r15d, [r14]                 ; payload length
    lea     rcx, [r15 + 8]
    cmp     rax, rcx
    jb      .tail
    movzx   eax, byte [r14 + 5]
    add     r14, 8                      ; payload
    add     r13, rcx
    cmp     eax, WT_TOKEN
    je      .token
    cmp     eax, WT_DONE
    je      .done
    cmp     eax, WT_ERROR
    je      .error
    cmp     eax, WT_READY
    jne     .frame
    mov     edx, READY_V3               ; 36 bytes, or 76 from a v3 model
    cmp     r15, rdx
    cmovb   rdx, r15
    mov     [rel g_ready_len], rdx
    lea     rdi, [rel g_ready]
    mov     rsi, r14
    call    k_memcpy
    mov     qword [rel g_have_ready], 1
    jmp     .frame
.token:
    mov     rcx, [rel g_req]
    test    rcx, rcx
    jz      .frame
    mov     rax, [rcx + GR_EMIT]
    test    rax, rax
    jz      .frame
    mov     rdi, [rcx + GR_CTX]
    lea     rsi, [r14 + 8]
    mov     edx, [r14 + 4]
    call    rax
    test    rax, rax
    jz      .frame
    cmp     qword [rel g_cancel], 0
    jne     .frame
    mov     qword [rel g_cancel], 1
    jmp     .frame
.done:
    mov     rcx, [rel g_req]
    test    rcx, rcx
    jz      .frame
    mov     eax, [r14]                  ; 1 EOS, 2 max, 3 ctx full, 4 cancelled
    mov     edx, GS_STOP
    cmp     eax, 1
    je      .stop
    mov     edx, GS_CANCELLED
    cmp     eax, 4
    jae     .stop
    mov     edx, GS_LENGTH
.stop:
    mov     [rcx + GR_STOP], rdx
    mov     eax, [r14 + 8]
    mov     [rcx + GR_NPROMPT], rax
    mov     eax, [r14 + 12]
    mov     [rcx + GR_NGEN], rax
    mov     rax, [r14 + 16]
    mov     [rcx + GR_PREFILL_NS], rax
    mov     rax, [r14 + 24]
    mov     [rcx + GR_DECODE_NS], rax
    mov     qword [rel g_done], 1
    jmp     .frame
.error:
    mov     eax, [r14]
    mov     [rel g_err], rax
    mov     edx, [r14 + 4]
    mov     eax, 127
    cmp     edx, eax
    cmovae  edx, eax
    lea     rdi, [rel g_errmsg]
    mov     byte [rdi + rdx], 0
    lea     rsi, [r14 + 8]
    call    k_memcpy
    jmp     .frame
.tail:
    ; keep the incomplete tail at the front
    mov     rdx, r12
    sub     rdx, r13
    mov     [rel g_rx_len], rdx
    test    r13, r13
    jz      .ret
    mov     rdi, rbx
    lea     rsi, [rbx + r13]
    call    k_memcpy                    ; forward copy: overlap is safe
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
s_arg0:         db "asm-llm", 0
s_m:            db "-m", 0
s_t:            db "-t", 0
s_c:            db "-c", 0
s_worker:       db "--worker", 0
s_model_id:     db "qwen3", 0
s_model_id_v3:  db "qwen3.5", 0
align 4
qwen3_tmpl:     dd TOK_IM_START, TOK_IM_END, TOK_THINK_START, TOK_THINK_END
                dd TOK_USER, TOK_ASSISTANT, TOK_NL, TOK_NL2, TOK_SYSTEM, 0

section .bss
alignb 16
g_argv:         resq MAX_ARGS
g_argc:         resq 1
g_num_t:        resb 24
g_num_c:        resb 24
g_ready:        resb 80
g_ready_len:    resq 1
g_tmpl:         resb 40
g_have_ready:   resq 1
g_req:          resq 1
g_done:         resq 1
g_err:          resq 1
g_cancel:       resq 1
g_tx_len:       resq 1
g_tx_pos:       resq 1
g_rx_len:       resq 1
g_errmsg:       resb 128
g_tx:           resb 8 + W_MAX_PAYLOAD + 8
g_rx:           resb RX_SIZE

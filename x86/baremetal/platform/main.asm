; ============================================================================
; main.asm -- what the machine does once the platform is up: start the
; engine, then serve HTTP (default) or fall back to the serial console.
; Talks to the payload only through the engine interface (docs/BAREMETAL.md).
; The x86 counterpart of aarch64/baremetal/platform/main.s. Server mode
; brings the network card up (net.asm) and serves HTTP (http.asm); without
; a card it falls back to the console as the ARM image does. Before serving,
; md_token settles the bearer token (metadata.asm).
; ============================================================================

%include "bm.inc"

%define LINE_MAX        4096

extern net_start, http_serve, md_token, g_power_console, power_poll, power_expired
extern kputs, kputu, kwrite, kputc, con_readline, plat_exit, plat_ncpus, plat_mem_total
extern boot_mark, boot_mem_mark, boot_print, k_strlen, k_atou
extern engine_init, engine_info, engine_generate
%ifdef BM_SELFTEST
extern selftest_run
%endif
extern g_cfg, g_payload, g_payload_len, g_load, g_mmu_fw, g_x2apic, g_tsc_hz

section .text
global plat_main, env_fill, cfg_num, g_engine_info

plat_main:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    KPUTS   "platform: x86-64, "
    call    plat_ncpus
    mov     rdi, rax
    call    kputu
    KPUTS   " cpus, "
    call    plat_mem_total
    shr     rax, 20
    mov     rdi, rax
    call    kputu
    KPUTS   " MiB free, payload "
    mov     rdi, [rel g_payload_len]
    call    kputu
    KPUTS   " bytes, loaded "
    mov     rdi, [rel g_load + LOAD_MEM]
    call    kputu
    KPUTS   ` bytes\n`
    cmp     qword [rel g_mmu_fw], 0
    je      .pt_ok
    KPUTS   `warning: no memory for page tables, using the firmware's\n`
.pt_ok:
    lea     r12, [rel g_cfg]
%ifdef BM_SELFTEST
    mov     rdi, [r12 + CFG_SELFTEST]
    test    rdi, rdi
    jz      .no_st
    call    selftest_run
.no_st:
%endif
    lea     r13, [rel g_env]            ; filled before engine_load (env_fill)
    mov     rax, [rel g_payload]
    mov     [r13 + ENV_PAYLOAD], rax
    mov     rax, [rel g_payload_len]
    mov     [r13 + ENV_PAYLOAD_LEN], rax
    xor     eax, eax                    ; the load step is over
    mov     [r13 + ENV_READ], rax
    mov     [r13 + ENV_ALLOC], rax
    mov     [r13 + ENV_FREE], rax
    cmp     qword [rel g_load + LOAD_FAILED], 0
    je      .init
    mov     rdi, [r13 + ENV_ERRMSG]     ; said on the firmware's console already
    test    rdi, rdi
    jz      .lf
    call    kputs
.lf:
    KPUTS   `engine_load failed\n`
    mov     edi, 2
    call    plat_exit
.init:
    mov     edi, MEM_ENGINE0
    call    boot_mem_mark
    mov     rdi, r13
    call    engine_init
    mov     r14, rax
    mov     edi, MEM_ENGINE1
    call    boot_mem_mark
    mov     edi, BOOT_ENGINE
    call    boot_mark
    test    r14, r14
    jz      .info
    KPUTS   `engine_init failed\n`
    mov     edi, 2
    call    plat_exit
.info:
    lea     r14, [rel g_engine_info]
    mov     rdi, r14
    call    engine_info
    mov     rax, [r12 + CFG_NAME]       ; name= overrides the model id
    test    rax, rax
    jz      .say
    mov     [r14 + EI_NAME], rax
.say:
    KPUTS   "engine: "
    mov     rdi, [r14 + EI_NAME]
    call    kputs
    KPUTS   ", context "
    mov     rdi, [r14 + EI_CTX]
    call    kputu
    KPUTS   ", threads "
    mov     rdi, [r14 + EI_THREADS]
    call    kputu
    KPUTS   `\n`

    mov     rax, [r12 + CFG_MODE]
    cmp     byte [rax], 's'
    jne     .console
    call    net_start
    test    rax, rax
    jnz     .no_net
    call    md_token                    ; TIE_TOKEN from the cloud's user data
    mov     qword [rel g_power_console], 1 ; Ctrl-D asks for a stop
    call    http_serve                  ; does not return
.no_net:
    KPUTS   `no network: serial console\n`
    xor     edi, edi
    call    boot_print

.console:
    lea     r14, [rel g_req]
    lea     r15, [rel g_msg]
    mov     qword [r14 + GR_NMSG], 1
    mov     [r14 + GR_MSGS], r15
    mov     qword [r15 + MSG_ROLE], ROLE_USER
    mov     rdi, [r12 + CFG_MAXTOK]
    call    cfg_num
    test    rax, rax
    jnz     .mt
    mov     eax, 128
.mt:
    mov     [r14 + GR_MAX_TOKENS], rax
    mov     dword [r14 + GR_TEMP], 0    ; temperature 0, top_p 0.95
    mov     dword [r14 + GR_TOP_P], 0x3F733333
    mov     qword [r14 + GR_SEED], 42
    mov     qword [r14 + GR_FLAGS], 0
    lea     rax, [rel console_poll]
    mov     [r14 + GR_POLL], rax
    mov     qword [r14 + GR_CTX], 0
    mov     rbx, [r12 + CFG_PROMPT]
    test    rbx, rbx
    jz      .repl
    ; one prompt, raw bytes between two marker lines, then exit
    mov     rdi, rbx
    call    k_strlen
    mov     [r15 + MSG_TEXT], rbx
    mov     [r15 + MSG_LEN], rax
    lea     rax, [rel emit_raw]
    mov     [r14 + GR_EMIT], rax
    KPUTS   `[generate]\n`
    mov     rdi, r14
    call    engine_generate
    mov     rbx, rax
    call    print_done
    mov     rdi, rbx
    call    plat_exit

.repl:
    lea     rax, [rel emit_text]
    mov     [r14 + GR_EMIT], rax
    KPUTS   `one prompt per line, Ctrl-D to stop\n`
.prompt:
    KPUTS   "> "
    lea     rdi, [rel g_line]
    mov     esi, LINE_MAX
    call    con_readline
    test    rax, rax
    js      .eof
    jz      .prompt
    lea     rcx, [rel g_line]
    mov     [r15 + MSG_TEXT], rcx
    mov     [r15 + MSG_LEN], rax
    mov     rdi, r14
    call    engine_generate
    mov     rbx, rax
    call    print_done
    test    rbx, rbx
    jns     .prompt
.eof:
    xor     edi, edi
    call    plat_exit

; "[done status=S stop=R prompt=P completion=C]"; rbx = status, r14 = request
print_done:
    sub     rsp, 8
    KPUTS   `\n[done status=`
    mov     rdi, rbx
    test    rbx, rbx
    jns     .pos
    KPUTS   "-"
    mov     rdi, rbx
    neg     rdi
.pos:
    call    kputu
    KPUTS   " stop="
    mov     rdi, [r14 + GR_STOP]
    call    kputu
    KPUTS   " prompt="
    mov     rdi, [r14 + GR_NPROMPT]
    call    kputu
    KPUTS   " completion="
    mov     rdi, [r14 + GR_NGEN]
    call    kputu
    KPUTS   `]\n`
    add     rsp, 8
    ret

; poll callback of the console: a stop request cuts the answer short after
; stop_ms
console_poll:
    sub     rsp, 8
    call    power_poll
    test    rax, rax
    jz      .r
    call    power_expired
.r: add     rsp, 8
    ret

; emit callbacks of the console: (ctx, bytes, n) -> 0
emit_raw:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rsi
    lea     r12, [rsi + rdx]
.l: cmp     rbx, r12
    jae     .e
    movzx   edi, byte [rbx]
    inc     rbx
    call    kputc
    jmp     .l
.e: xor     eax, eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
emit_text:
    sub     rsp, 8
    mov     rdi, rsi
    mov     rsi, rdx
    call    kwrite
    xor     eax, eax
    add     rsp, 8
    ret

; env_fill() -> rax = g_env with what LLM.CFG says (name, threads, context,
; engine options). Called by efi.asm before engine_load.
env_fill:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_cfg]
    lea     r12, [rel g_env]
    mov     rax, [rbx + CFG_MODEL]
    mov     [r12 + ENV_NAME], rax
    mov     rdi, [rbx + CFG_THREADS]
    call    cfg_num
    mov     [r12 + ENV_THREADS], rax
    mov     rdi, [rbx + CFG_CTX]
    call    cfg_num
    mov     [r12 + ENV_CTX], rax
    mov     rax, [rbx + CFG_ENGINE]
    mov     [r12 + ENV_OPTIONS], rax
    mov     rdi, [rbx + CFG_SLOTS]
    call    cfg_num
    mov     ecx, MAX_SLOTS
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [r12 + ENV_SLOTS], rax
    mov     rax, r12
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; cfg_num(rdi = decimal string or 0) -> rax = value (0 if absent)
cfg_num:
    xor     eax, eax
    test    rdi, rdi
    jz      .r
    jmp     k_atou
.r: ret

section .bss
alignb 16
g_env:          resb ENV_SIZE
g_engine_info:  resb EI_SIZE
g_req:          resb GR_SIZE
g_msg:          resb MSG_SIZE
g_line:         resb LINE_MAX

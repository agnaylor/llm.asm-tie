; ============================================================================
; boot.asm -- how long the boot took and what the memory went to.
;
; boot_mark(index) records, once, the TSC ticks since efi_entry at a
; milestone (the TSC frequency is known only after clock_init, so ticks are
; kept and turned into milliseconds when printed). Same milestones and line
; format as aarch64/baremetal/platform/boot.s; the JSON of
; /v1/internal/boot comes with the HTTP server.
; ============================================================================

%include "bm.inc"

extern kputs, kputu, clock_ms, plat_mem_total, g_mem_used, g_load, g_payload_len

section .text
global boot_mark, boot_mem_mark, boot_print, g_boot_t0, g_boot_load_tsc, g_boot_ticks

; boot_mark(edi = BOOT_* index): first call per index wins. Clobbers rax, rcx, rdx.
boot_mark:
    lea     rcx, [rel g_boot_ticks]
    cmp     qword [rcx + rdi * 8], 0
    jne     .r
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, [rel g_boot_t0]
    jnz     .s
    inc     rax                         ; 0 means "not reached"
.s: mov     [rcx + rdi * 8], rax
.r: ret

; boot_mem_mark(edi = MEM_* index): remember the bytes allocated so far
boot_mem_mark:
    mov     rax, [rel g_mem_used]
    lea     rcx, [rel g_boot_mem]
    mov     [rcx + rdi * 8], rax
    ret

; boot_print(edi = 0: boot summary; 1: first-request line)
boot_print:
    push    rbx
    push    r12
    push    r13
    test    edi, edi
    jnz     .first
    KPUTS   "boot ms since entry:"
    xor     ebx, ebx
.l: lea     rax, [rel g_boot_ticks]
    mov     r12, [rax + rbx * 8]
    test    r12, r12
    jz      .n
    KPUTS   " "
    lea     rax, [rel boot_names]
    mov     rdi, [rax + rbx * 8]
    call    kputs
    KPUTS   " "
    mov     rdi, r12
    call    clock_ms
    mov     rdi, rax
    call    kputu
.n: inc     ebx
    cmp     ebx, BOOT_FIRST_REQ
    jb      .l
    KPUTS   `\nmodel read: `
    lea     r13, [rel g_load]
    mov     rdi, [r13 + LOAD_READ]
    call    kputu
    KPUTS   " of "
    mov     rdi, [r13 + LOAD_FILE]
    call    kputu
    KPUTS   " bytes in "
    mov     rdi, [r13 + LOAD_TICKS]
    call    clock_ms
    mov     rdi, rax
    call    kputu
    KPUTS   ` ms\nmemory bytes: payload `
    mov     rdi, [rel g_payload_len]
    call    kputu
    KPUTS   ", loaded "
    mov     rdi, [r13 + LOAD_MEM]
    call    kputu
    lea     r12, [rel g_boot_mem]
    KPUTS   ", page tables "
    mov     rdi, [r12 + MEM_PT * 8]
    call    kputu
    KPUTS   ", engine "
    mov     rdi, [r12 + MEM_ENGINE1 * 8]
    sub     rdi, [r12 + MEM_ENGINE0 * 8]
    call    kputu
    KPUTS   ", in use besides payload and loaded "
    mov     rdi, [rel g_mem_used]
    call    kputu
    KPUTS   ", free "
    call    plat_mem_total
    sub     rax, [rel g_mem_used]
    mov     rdi, rax
    call    kputu
    KPUTS   `\n`
    jmp     .ret
.first:
    KPUTS   "first request ms since entry: received "
    mov     rdi, [rel g_boot_ticks + BOOT_FIRST_REQ * 8]
    call    clock_ms
    mov     rdi, rax
    call    kputu
    KPUTS   ", first token "
    mov     rdi, [rel g_boot_ticks + BOOT_FIRST_TOKEN * 8]
    call    clock_ms
    mov     rdi, rax
    call    kputu
    KPUTS   ", done "
    mov     rdi, [rel g_boot_ticks + BOOT_FIRST_DONE * 8]
    call    clock_ms
    mov     rdi, rax
    call    kputu
    KPUTS   `\n`
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
n_model:        db "model_loaded", 0
n_ebs:          db "exit_boot_services", 0
n_plat:         db "platform_up", 0
n_engine:       db "engine_ready", 0
n_nic:          db "nic_up", 0
n_dhcp:         db "address_bound", 0
n_listen:       db "listening", 0
n_req:          db "first_request", 0
n_tok:          db "first_token", 0
n_done:         db "first_done", 0

section .data
align 8
boot_names:     dq n_model, n_ebs, n_plat, n_engine, n_nic, n_dhcp, n_listen, n_req, n_tok, n_done

section .bss
alignb 8
g_boot_t0:      resq 1                  ; TSC at efi_entry
g_boot_load_tsc: resq 1                 ; TSC when the payload read began
g_boot_ticks:   resq BOOT_COUNT
g_boot_mem:     resq MEM_COUNT

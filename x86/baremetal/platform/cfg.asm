; ============================================================================
; cfg.asm -- \LLM.CFG: "key=value" lines, '#' comments. Values stay in the
; file buffer (NUL-terminated in place); g_cfg holds one pointer per known
; key. The keys and their meaning are those of aarch64/baremetal/platform/
; cfg.s (docs/BAREMETAL.md, "LLM.CFG"), plus two of this platform:
;
;   clock=auto|cpuid|hv|hpet|pmtimer|pit   where the TSC frequency comes
;                         from (clock.asm); auto takes the first that works
;   x2apic=1              switch the local APIC to x2APIC mode before the
;                         other cores are started (tests the x2APIC path on
;                         machines whose firmware leaves xAPIC mode on)
; ============================================================================

%include "bm.inc"

extern k_streq, k_strlen

section .text
global cfg_parse, cfg_defaults

; cfg_parse(rdi = buffer, rsi = length); the buffer has room for one more byte
cfg_parse:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi                    ; cursor
    lea     r12, [rdi + rsi]            ; end
    mov     byte [r12], 0
.line:
    cmp     rbx, r12
    jae     .done
    mov     r13, rbx                    ; line start
.eol:
    cmp     rbx, r12
    jae     .eol_found
    mov     al, [rbx]
    cmp     al, 10
    je      .eol_found
    cmp     al, 13
    je      .eol_found
    inc     rbx
    jmp     .eol
.eol_found:
    cmp     rbx, r12
    jae     .term_done
    mov     byte [rbx], 0
    inc     rbx
.term_done:
    mov     al, [r13]
    test    al, al
    jz      .line
    cmp     al, '#'
    je      .line
    mov     r14, r13                    ; find '='
.eq:
    mov     al, [r14]
    test    al, al
    jz      .line
    cmp     al, '='
    je      .eq_found
    inc     r14
    jmp     .eq
.eq_found:
    mov     byte [r14], 0
    inc     r14                         ; r13 = key, r14 = value
    lea     r15, [rel cfg_keys]
    xor     ebp, ebp
.key:
    cmp     ebp, CFG_COUNT
    jae     .line
    mov     rdi, r13
    mov     rsi, r15
    call    k_streq
    test    eax, eax
    jnz     .hit
    mov     rdi, r15
    call    k_strlen
    lea     r15, [r15 + rax + 1]
    inc     ebp
    jmp     .key
.hit:
    lea     rax, [rel g_cfg]
    mov     [rax + rbp * 8], r14
    jmp     .line
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

cfg_defaults:
    lea     rcx, [rel g_cfg]
    cmp     qword [rcx + CFG_MODEL], 0
    jne     .m
    lea     rax, [rel s_def_model]
    mov     [rcx + CFG_MODEL], rax
.m: cmp     qword [rcx + CFG_MODE], 0
    jne     .p
    lea     rax, [rel s_def_mode]
    mov     [rcx + CFG_MODE], rax
.p: cmp     qword [rcx + CFG_PORT], 0
    jne     .r
    lea     rax, [rel s_def_port]
    mov     [rcx + CFG_PORT], rax
.r: ret

section .rodata
cfg_keys:                               ; order = CFG_* offsets
    db      "mode", 0
    db      "model", 0
    db      "threads", 0
    db      "ctx", 0
    db      "port", 0
    db      "token", 0
    db      "name", 0
    db      "prompt", 0
    db      "engine", 0
    db      "onexit", 0
    db      "ip", 0
    db      "gw", 0
    db      "max_tokens", 0
    db      "trace", 0
    db      "uart", 0
    db      "power", 0
    db      "stop_ms", 0
    db      "sleep_button", 0
    db      "gvnic", 0
    db      "metadata", 0
    db      "metadata_addr", 0
    db      "clock", 0
    db      "x2apic", 0
    db      "slots", 0
    db      "queue", 0
    db      "allow_unprotected_memory", 0
    db      "tcp_peer_conns", 0
    db      "allow_unprotected_tcp", 0
%ifdef BM_SELFTEST
    db      "selftest", 0
%endif
s_def_model:    db "MODEL.BIN", 0
s_def_mode:     db "server", 0
s_def_port:     db "8080", 0

section .bss
alignb 8
global g_cfg
g_cfg:  resq    CFG_COUNT

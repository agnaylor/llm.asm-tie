; ============================================================================
; power.asm -- the stop request of the machine's owner, as far as phase 3
; goes: the interface of aarch64/baremetal/platform/power.s with no power
; button behind it yet (the ACPI fixed power button in PM1 status, and the
; Hyper-V shutdown channel, come with phase 5).
;
; Two things ask for a stop meanwhile: POST /v1/internal/poweroff or
; /v1/internal/reboot (power_request, from http.asm), and Ctrl-D on the
; serial console, which the console prompt and the phase 2 server loop also
; take as "power off". The rest is ARM's: after a request the TCP layer
; refuses new connections, the request in flight ends (cut short at
; stop_ms, default 2000), and power_off() powers off or resets.
; ============================================================================

%include "bm.inc"

%define POLL_NS         5000000
%define DEF_STOP_MS     2000
%define LATE_NS         1000000000
%define WHY_CONSOLE     1               ; g_power_why
%define WHY_HTTP_OFF    3
%define WHY_HTTP_RESET  4

extern plat_clock_ns, plat_exit, con_getc, cfg_num, kputs, ob_s, ob_u, g_cfg

section .text
global power_poll, power_request, power_expired, power_late, power_off
global power_json, g_power_at, g_power_cut

; power_poll() -> rax = 1 once a stop has been requested. Looks at the
; console at most every POLL_NS.
power_poll:
    cmp     qword [rel g_power_at], 0
    jne     .yes
    sub     rsp, 8
    call    plat_clock_ns
    mov     rcx, rax
    sub     rcx, [rel g_power_last]
    cmp     rcx, POLL_NS
    jb      .no
    mov     [rel g_power_last], rax
    call    con_getc
    cmp     rax, 4                      ; Ctrl-D
    jne     .no
    mov     edi, WHY_CONSOLE
    call    power_hit
    add     rsp, 8
.yes:
    mov     eax, 1
    ret
.no:
    add     rsp, 8
    xor     eax, eax
    ret

; power_hit(edi = WHY_*): note the request and when
power_hit:
    push    rbx
    mov     ebx, edi
    mov     rdi, [rel g_cfg + CFG_STOP_MS]
    mov     eax, DEF_STOP_MS
    test    rdi, rdi
    jz      .g
    call    cfg_num
.g: imul    rax, rax, 1000000
    mov     [rel g_power_grace], rax
    mov     [rel g_power_why], rbx
    xor     eax, eax
    cmp     ebx, WHY_HTTP_RESET
    sete    al
    mov     [rel g_power_reset], rax
    KPUTS   "power: stop requested ("
    lea     rax, [rel why_names]
    mov     rdi, [rax + rbx * 8]
    call    kputs
    KPUTS   `)\n`
    call    plat_clock_ns
    test    rax, rax
    jnz     .s
    inc     rax
.s: mov     [rel g_power_at], rax
    pop     rbx
    ret

; power_request(edi = 0: power off, 1: reboot): asked for by software (HTTP)
power_request:
    cmp     qword [rel g_power_at], 0
    jne     .r
    cmp     edi, 0
    mov     edi, WHY_HTTP_OFF
    je      power_hit
    mov     edi, WHY_HTTP_RESET
    jmp     power_hit
.r: ret

; power_json(): append {"source":..,..} to the HTTP body buffer (http.asm ob_*):
; no source yet, and the request if there has been one
power_json:
    sub     rsp, 8
    lea     rdi, [rel s_j_src]
    call    ob_s
    mov     rdi, [rel g_power_grace]
    test    rdi, rdi
    jnz     .g
    mov     rdi, [rel g_cfg + CFG_STOP_MS]
    mov     eax, DEF_STOP_MS
    test    rdi, rdi
    jz      .d
    call    cfg_num
.d: mov     rdi, rax
    jmp     .u
.g: mov     rax, rdi
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    mov     rdi, rax
.u: call    ob_u
    lea     rdi, [rel s_j_req]
    call    ob_s
    lea     rax, [rel why_names]
    mov     rcx, [rel g_power_why]
    mov     rdi, [rax + rcx * 8]
    call    ob_s
    lea     rdi, [rel s_j_act]
    call    ob_s
    lea     rdi, [rel s_a_none]
    cmp     qword [rel g_power_at], 0
    je      .a
    lea     rdi, [rel s_a_off]
    cmp     qword [rel g_power_reset], 0
    je      .a
    lea     rdi, [rel s_a_reset]
.a: call    ob_s
    lea     rdi, [rel s_j_end]
    call    ob_s
    add     rsp, 8
    ret

; power_expired() -> rax = 1 if a stop was requested more than stop_ms ago
power_expired:
    cmp     qword [rel g_power_at], 0
    je      .no
    sub     rsp, 8
    call    plat_clock_ns
    add     rsp, 8
    sub     rax, [rel g_power_at]
    cmp     rax, [rel g_power_grace]
    setae   al
    movzx   eax, al
    ret
.no:
    xor     eax, eax
    ret

; power_late() -> rax = 1 if a stop was requested more than stop_ms + LATE_NS
; ago: a send that still waits for its client gives up
power_late:
    sub     rsp, 8
    call    power_poll
    test    rax, rax
    jz      .r
    call    plat_clock_ns
    sub     rax, [rel g_power_at]
    mov     rcx, [rel g_power_grace]
    add     rcx, LATE_NS
    cmp     rax, rcx
    setae   al
    movzx   eax, al
.r: add     rsp, 8
    ret

; power_off(): plat_exit(0) with onexit= set from the request: a reboot
; request resets, anything else powers off. Does not return.
power_off:
    and     rsp, -16
    lea     rax, [rel s_reboot]
    lea     rcx, [rel s_poweroff]
    cmp     qword [rel g_power_reset], 0
    cmove   rax, rcx
    mov     [rel g_cfg + CFG_ONEXIT], rax
    cmp     qword [rel g_power_reset], 0
    jne     .reset
    KPUTS   `power: off\n`
    jmp     .x
.reset:
    KPUTS   `power: reset\n`
.x: xor     edi, edi
    call    plat_exit

section .rodata
s_poweroff:     db "poweroff", 0
s_reboot:       db "reboot", 0
s_w_none:       db "none", 0
s_w_console:    db "console", 0
s_w_http:       db "HTTP", 0
s_a_none:       db "none", 0
s_a_off:        db "poweroff", 0
s_a_reset:      db "reset", 0
s_j_src:        db `{"source":"none","stop_ms":`, 0
s_j_req:        db `,"request":"`, 0
s_j_act:        db `","action":"`, 0
s_j_end:        db `"}`, 0

section .data
align 8
why_names:      dq s_w_none, s_w_console, s_w_none, s_w_http, s_w_http

section .bss
alignb 8
g_power_why:    resq 1                  ; WHY_* of the request
g_power_reset:  resq 1                  ; 1: reset instead of power off
g_power_last:   resq 1                  ; last look at the console (ns)
g_power_grace:  resq 1                  ; stop_ms in ns, set by the request
g_power_at:     resq 1                  ; when the stop was requested (0: not)
g_power_cut:    resq 1                  ; 1: the stop cut a generation short
